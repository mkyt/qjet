// NemoChonk runner (see model.h): the KV pages of the sequences, parking, the prefix cache, the sampler's state.
//
// A checkpoint is a token prefix: its KV pages (shared by reference; the last, partial one is copied before a restored
// sequence writes into it) and the GDP layers' state after it in a pinned host slot.
#include <algorithm>
#include <cstring>
#include <sstream>

#include "model.h"

namespace q27 {

void NemoChonkModel::drop_pages(Seq& s) {
  for (auto& p : s.pages)
    if (p) pool_.unref(p), p = 0;
  s.pos = 0;
  s.ids.clear();
  s.plan.clear(), s.spans.clear();
  s.pend = 0, s.last = -1;
}

void NemoChonkModel::reset() {
  sync();
  drop_pages(seq_);
  plan_.ready = false;
  Q27_CUDA(cudaMemsetAsync(slot_at(seq_.slot), 0, state_bytes(), s_));
}

void NemoChonkModel::upload_table(const Seq& s, int from_page) {
  Q27_CUDA(cudaMemcpyAsync(pt_ + size_t(s.slot) * size_t(pages_) + from_page, s.pages.data() + from_page, size_t(pages_ - from_page) * 4,
                           cudaMemcpyHostToDevice, s_));
  sync();
}

int NemoChonkModel::alloc_page() {
  for (;;) {
    const int p = pool_.alloc();
    if (p >= 0) return p;
    if (!evict_checkpoint()) return -1;
  }
}

void NemoChonkModel::ensure_pages(Seq& s, int end) {
  const int last = (end - 1) / kPageTokens;
  int first = pages_;
  for (int lp = s.pos / kPageTokens; lp <= last; lp++) {
    if (s.pages[size_t(lp)]) continue;
    const int p = alloc_page();
    if (p < 0) {
      if (first < pages_) upload_table(s, first);
      throw KvFull("nemochonk: the KV pool is out of pages");
    }
    s.pages[size_t(lp)] = p, first = std::min(first, lp);
  }
  if (first < pages_) upload_table(s, first);
}

// ---------------------------------------------------------------- parking

// (A sequence keeps its slot: parking exchanges the host's records only.)

int NemoChonkModel::seq_park() {
  int a = 0;
  while (a < park_slots() && areas_[size_t(a)].used) a++;
  Q27_CHECK(a < park_slots(), "seq_park: no free parking area");
  seq_.plan.clear();
  std::swap(areas_[size_t(a)].seq, seq_);
  areas_[size_t(a)].used = true;
  reset();
  return a;
}

void NemoChonkModel::seq_unpark(int a) {
  Q27_CHECK(a >= 0 && a < park_slots() && areas_[size_t(a)].used, "seq_unpark: no such parked sequence");
  reset();
  std::swap(areas_[size_t(a)].seq, seq_);
  areas_[size_t(a)].used = false;
}

void NemoChonkModel::seq_swap(int a) {
  Q27_CHECK(a >= 0 && a < park_slots() && areas_[size_t(a)].used, "seq_swap: no such parked sequence");
  plan_.ready = false;
  seq_.plan.clear();
  std::swap(areas_[size_t(a)].seq, seq_);
}

void NemoChonkModel::seq_drop(int a) {
  Q27_CHECK(a >= 0 && a < park_slots() && areas_[size_t(a)].used, "seq_drop: no such parked sequence");
  sync();
  plan_.ready = false;
  drop_pages(areas_[size_t(a)].seq);
  areas_[size_t(a)].used = false;
}

void NemoChonkModel::seq_suspend(int a) {
  Q27_CHECK(a >= 0 && a < park_slots() && areas_[size_t(a)].used, "seq_suspend: no such parked sequence");
  save_checkpoint(areas_[size_t(a)].seq);
  seq_drop(a);
}

// ---------------------------------------------------------------- prefix cache

namespace {
constexpr int kFewSlots = 12;
constexpr size_t kSlotRoom = size_t(3) << 29;
}  // namespace

int NemoChonkModel::cache_grow(int n) {
  int added = 0;
  while (added < n && int(slot_mem_.size()) < max_slots_) {
    // (the experts took what there was: fewer checkpoints, not an error; past a few, memory is left for the server)
    void* m = host_alloc_optional(state_bytes(), cudaHostAllocDefault, "another prefix cache slot (STATE_HOST_CACHE)",
                                  int(slot_mem_.size()) < kFewSlots ? 0 : kSlotRoom);
    if (!m) {
      max_slots_ = int(slot_mem_.size());
      break;
    }
    slot_mem_.push_back(static_cast<float*>(m));
    slot_used_.push_back(false);
    added++;
  }
  return added;
}

int NemoChonkModel::take_slot() {
  for (int pass = 0; pass < 2; pass++) {
    for (size_t i = 0; i < slot_used_.size(); i++)
      if (!slot_used_[i]) return slot_used_[i] = true, int(i);
    if (pass || !cache_grow(1)) break;
  }
  return -1;
}

bool NemoChonkModel::evict_checkpoint() {
  if (ckpts_.empty()) return false;
  auto it = std::min_element(ckpts_.begin(), ckpts_.end(),
                             [](const Checkpoint& a, const Checkpoint& b) { return a.last_use < b.last_use; });
  for (int p : it->pages) pool_.unref(p);
  if (it->slot >= 0) slot_used_[size_t(it->slot)] = false;
  ckpts_.erase(it);
  cstats_.evicted++;
  return true;
}

void NemoChonkModel::save_checkpoint(Seq& s) {
  if (max_slots_ <= 0 || s.pos <= 0 || has_checkpoint(s, nullptr, s.pos)) return;
  const int slot = claim_slot();
  if (slot < 0) return;
  if (mtp_) flush_pending(s);  // (one hidden row left: the last position's)
  Q27_CUDA(cudaMemcpyAsync(slot_mem_[size_t(slot)], slot_at(s.slot), state_bytes(), cudaMemcpyDeviceToHost, s_));
  sync();
  add_checkpoint(s, nullptr, s.pos, slot);
}

bool NemoChonkModel::has_checkpoint(const Seq& s, const int32_t* more, int pos) {
  const int own = std::min(s.pos, pos);
  for (Checkpoint& c : ckpts_)
    if (c.pos() == pos && std::equal(c.ids.begin(), c.ids.begin() + own, s.ids.begin()) &&
        std::equal(c.ids.begin() + own, c.ids.end(), more)) {
      c.last_use = ++use_clock_;
      return true;
    }
  return false;
}

int NemoChonkModel::claim_slot() {
  const int slot = take_slot();
  return slot < 0 && evict_checkpoint() ? take_slot() : slot;
}

void NemoChonkModel::add_checkpoint(const Seq& s, const int32_t* more, int pos, int slot) {
  const int own = std::min(s.pos, pos);
  Checkpoint c;
  c.ids.assign(s.ids.begin(), s.ids.begin() + own);
  c.ids.insert(c.ids.end(), more, more + (pos - own));
  c.pages.assign(s.pages.begin(), s.pages.begin() + (pos + kPageTokens - 1) / kPageTokens);
  for (int p : c.pages) pool_.ref(p);
  c.slot = slot;
  c.last_use = ++use_clock_;
  ckpts_.push_back(std::move(c));
  cstats_.saved++;
}

std::vector<NemoChonkModel::Mark> NemoChonkModel::marks(const int32_t* ids, int n) {
  std::vector<Mark> m;
  for (int p : seq_.plan)
    if (p > seq_.pos && p < seq_.pos + n && !has_checkpoint(seq_, ids, p))
      if (const int slot = claim_slot(); slot >= 0) m.push_back({p - seq_.pos, slot});
  return m;
}

int NemoChonkModel::prefix_begin(const int32_t* ids, int n, const int32_t* at, int nat) {
  reset();
  if (max_slots_ <= 0) return 0;
  cstats_.lookups++;
  cstats_.prompt_tokens += n;
  int best = -1;
  for (int i = 0; i < int(ckpts_.size()); i++) {
    const Checkpoint& c = ckpts_[size_t(i)];
    if (c.pos() <= n - 1 && (best < 0 || c.pos() > ckpts_[size_t(best)].pos()) &&
        std::equal(c.ids.begin(), c.ids.end(), ids))
      best = i;
  }
  int cached = 0;
  if (best >= 0) {
    Checkpoint& c = ckpts_[size_t(best)];
    const int P = c.pos();
    c.last_use = ++use_clock_;
    // (everything out of the checkpoint first: the partial page's copy below may evict it)
    Q27_CUDA(cudaMemcpyAsync(slot_at(seq_.slot), slot_mem_[size_t(c.slot)], state_bytes(), cudaMemcpyHostToDevice, s_));
    sync();
    for (size_t lp = 0; lp < c.pages.size(); lp++) pool_.ref(c.pages[lp]), seq_.pages[lp] = c.pages[lp];
    seq_.ids = c.ids;
    seq_.pos = P;
    seq_.pend = mtp_ ? 1 : 0;
    if (P % kPageTokens) {
      const size_t lp = size_t(P / kPageTokens);
      const int src = seq_.pages[lp], dst = alloc_page();
      if (dst < 0) {
        reset();
        throw KvFull("nemochonk: the KV pool is out of pages");
      }
      for (int l = 0; l < mqas_; l++) {
        uint8_t* base = kv_of(l);
        Q27_CUDA(cudaMemcpyAsync(base + int64_t(dst) * kvl_.bytes, base + int64_t(src) * kvl_.bytes, size_t(kvl_.bytes),
                                 cudaMemcpyDeviceToDevice, s_));
      }
      pool_.unref(src);
      seq_.pages[lp] = dst;
    }
    upload_table(seq_);
    cached = P;
    cstats_.hits++;
    cstats_.cached_tokens += P;
  }
  // The checkpoints of the prefill that follows, rounded down to multiples of 64: the plan cuts the prompt's chunks
  // there, and nearby positions then cut at the same place (as the other models').
  std::vector<int32_t> plan;
  for (int i = 0; i < nat; i++)
    if (const int32_t p = at[i] / kPageTokens * kPageTokens; p > cached && p < n) plan.push_back(p);
  std::vector<int32_t> fixed = plan;
  fixed.push_back(cached), fixed.push_back(n);
  const int I = opt_.checkpoint_interval;
  for (int k = 0, m = (n - 1) / I * I; k < 4 && m > cached; k++, m -= I)
    if (std::all_of(fixed.begin(), fixed.end(), [&](int32_t q) { return std::abs(q - m) > 64; })) plan.push_back(m);
  std::sort(plan.begin(), plan.end());
  plan.erase(std::unique(plan.begin(), plan.end()), plan.end());
  seq_.plan = std::move(plan);
  return cached;
}

int NemoChonkModel::ckpt_pages() const {
  std::vector<int> refs(size_t(pool_.pages()), 0);
  for (const Checkpoint& c : ckpts_)
    for (int p : c.pages) refs[size_t(p)]++;
  int n = 0;
  for (int p = 1; p < pool_.pages(); p++) n += refs[size_t(p)] && refs[size_t(p)] == pool_.refs(p);
  return n;
}

void NemoChonkModel::cache_stats(int64_t* out) const {
  const int64_t v[12] = {cstats_.lookups,  cstats_.hits,    cstats_.prompt_tokens, cstats_.cached_tokens,
                         cstats_.saved,    cstats_.evicted, int64_t(ckpts_.size()), pool_.free_pages(),
                         ckpt_pages(),     pool_.pages() - 1, 0,                    int64_t(slot_mem_.size())};
  memcpy(out, v, sizeof v);
}

// ---------------------------------------------------------------- reports, sampler state

std::string NemoChonkModel::memory_report() const {
  std::map<std::string, size_t> groups;
  size_t weights = 0, rest = 0;
  for (auto& [what, bytes] : items_) {
    const bool named = what.find('.') == std::string::npos;  // (a tensor's name has dots)
    groups[named ? what : "dense weights"] += bytes;
    (named ? rest : weights) += bytes;
  }
  std::ostringstream o;
  o << "pool\tweights\t0\t" << weights + groups["routed experts"] << "\n";
  o << "item\tweights\tdense weights\t" << weights << "\n";
  o << "item\tweights\trouted experts\t" << groups["routed experts"] << "\n";
  o << "pool\tkv\t0\t" << groups["KV cache"] << "\n";
  o << "item\tkv\tKV cache\t" << groups["KV cache"] << "\n";
  o << "pool\tactivations\t0\t" << rest - groups["routed experts"] - groups["KV cache"] << "\n";
  for (auto& [what, bytes] : groups)
    if (what != "dense weights" && what != "routed experts" && what != "KV cache")
      o << "item\tactivations\t" << what << "\t" << bytes << "\n";
  const size_t emb = size_t(M::kVocab) * M::kHidden * 2;
  o << "pool\thost weights\t1\t" << expert_ram_ + emb << "\n";
  o << "item\thost weights\trouted experts\t" << expert_ram_ << "\n";
  o << "item\thost weights\ttoken embedding\t" << emb << "\n";
  const size_t slots = slot_mem_.size() * state_bytes();
  o << "pool\tstate cache\t1\t" << slots << "\n";
  if (slots) o << "item\tstate cache\tprefix cache states (STATE_HOST_CACHE)\t" << slots << "\n";
  o << "slots\t" << slot_mem_.size() << "\t" << state_bytes() << "\n";
  o << "kvpage\t" << size_t(mqas_) * size_t(kvl_.bytes) << "\n";
  return o.str();
}

void NemoChonkModel::device_memory(int64_t* out) const {
  size_t fr = 0, tot = 0;
  Q27_CUDA(cudaMemGetInfo(&fr, &tot));
  // (the budget as split_experts has it: what it leaves is NEMOCHONK_VRAM_MARGIN_GIB)
  const char *mg = getenv("NEMOCHONK_VRAM_MARGIN_GIB"), *vb = getenv("VRAM_BUDGET_GIB");
  double budget = double(free_at_start_) - (mg && *mg ? atof(mg) : 0.6) * 1073741824.0;
  if (vb && *vb) budget = std::min(budget, atof(vb) * 1073741824.0);
  out[0] = int64_t(fr), out[1] = int64_t(tot), out[2] = int64_t(free_at_start_), out[3] = int64_t(std::max(0.0, budget));
}

void NemoChonkModel::penalty_init(const int32_t* ids, int n) {
  for (int i = 0; i < n; i++) Q27_CHECK(ids[i] >= 0 && ids[i] < M::kVocab, "penalty_init: token id out of range");
  uint32_t* pen = pen_ + size_t(seq_.slot) * M::kVocab;
  Q27_CUDA(cudaMemsetAsync(pen, 0, size_t(M::kVocab) * 4, s_));
  for (int i = 0; i < n; i += chunk_) {
    const int c = std::min(chunk_, n - i);
    Q27_CUDA(cudaMemcpyAsync(ids_d_, ids + i, size_t(c) * 4, cudaMemcpyHostToDevice, s_));
    count_tokens(pen, ids_d_, c, 1, s_);
  }
  sync();
}

void NemoChonkModel::bias_set(const int32_t* ids, const float* vals, int n, int eos_before) {
  Q27_CHECK(n >= 0 && n <= kMaxBias, "bias_set: at most 300 entries");
  for (int i = 0; i < n; i++) Q27_CHECK(ids[i] >= 0 && ids[i] < M::kVocab, "bias_set: token id out of range");
  BiasList b;
  memset(&b, 0, sizeof b);
  b.n = n;
  std::copy(ids, ids + n, b.ids);
  std::copy(vals, vals + n, b.vals);
  b.eos[0] = b.eos[1] = M::kEos;
  b.eos_before = std::max(0, eos_before);
  Q27_CUDA(cudaMemcpyAsync(bias_ + seq_.slot, &b, sizeof b, cudaMemcpyHostToDevice, s_));
  sync();
}

}  // namespace q27
