// NemoChonk runner (see model.h): the KV pages of the sequences, parking, the prefix cache, the sampler's state.
//
// A checkpoint is a token prefix: its KV pages (shared by reference; the last, partial one is copied before a restored
// sequence writes into it) and the GDP layers' state after it in a pinned host slot.
#include <algorithm>
#include <cstring>
#include <sstream>

#include "model.h"

namespace q27 {

void NemoChonkModel::set_pos() {
  Q27_CUDA(cudaMemcpyAsync(pos_d_, &seq_.pos, 4, cudaMemcpyHostToDevice, s_));
  sync();
}

void NemoChonkModel::drop_pages(Seq& s) {
  for (auto& p : s.pages)
    if (p) pool_.unref(p), p = 0;
  s.pos = 0;
  s.ids.clear();
  s.plan.clear();
}

void NemoChonkModel::reset() {
  sync();
  drop_pages(seq_);
  Q27_CUDA(cudaMemsetAsync(conv_, 0, state_bytes(), s_));
  set_pos();
}

void NemoChonkModel::upload_table(int from_page) {
  Q27_CUDA(cudaMemcpyAsync(pt_ + from_page, seq_.pages.data() + from_page, size_t(pages_ - from_page) * 4,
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

void NemoChonkModel::ensure_pages(int end) {
  const int last = (end - 1) / kPageTokens;
  int first = pages_;
  for (int lp = seq_.pos / kPageTokens; lp <= last; lp++) {
    if (seq_.pages[size_t(lp)]) continue;
    const int p = alloc_page();
    if (p < 0) {
      if (first < pages_) upload_table(first);
      throw KvFull("nemochonk: the KV pool is out of pages");
    }
    seq_.pages[size_t(lp)] = p, first = std::min(first, lp);
  }
  if (first < pages_) upload_table(first);
}

// ---------------------------------------------------------------- parking

void NemoChonkModel::park_rows(int a) {
  swap_bytes(pen_, pen_ + size_t(1 + a) * M::kVocab, size_t(M::kVocab) * 4, s_);
  swap_bytes(bias_, bias_ + 1 + a, sizeof(BiasList), s_);
}

int NemoChonkModel::seq_park() {
  int a = 0;
  while (a < park_slots() && areas_[size_t(a)].used) a++;
  Q27_CHECK(a < park_slots(), "seq_park: no free parking area");
  sync();
  Area& A = areas_[size_t(a)];
  seq_.plan.clear();
  std::swap(A.seq, seq_);
  A.used = true;
  park_rows(a);
  Q27_CUDA(cudaMemcpyAsync(A.state, conv_, state_bytes(), cudaMemcpyDeviceToDevice, s_));
  reset();
  return a;
}

void NemoChonkModel::seq_unpark(int a) {
  Q27_CHECK(a >= 0 && a < park_slots() && areas_[size_t(a)].used, "seq_unpark: no such parked sequence");
  reset();
  Area& A = areas_[size_t(a)];
  std::swap(A.seq, seq_);  // (the area gets the reset sequence: no pages)
  A.used = false;
  park_rows(a);
  Q27_CUDA(cudaMemcpyAsync(conv_, A.state, state_bytes(), cudaMemcpyDeviceToDevice, s_));
  upload_table();
  set_pos();
}

void NemoChonkModel::seq_swap(int a) {
  Q27_CHECK(a >= 0 && a < park_slots() && areas_[size_t(a)].used, "seq_swap: no such parked sequence");
  sync();
  Area& A = areas_[size_t(a)];
  seq_.plan.clear();
  std::swap(A.seq, seq_);
  park_rows(a);
  swap_bytes(conv_, A.state, state_bytes(), s_);
  upload_table();
  set_pos();
}

void NemoChonkModel::seq_drop(int a) {
  Q27_CHECK(a >= 0 && a < park_slots() && areas_[size_t(a)].used, "seq_drop: no such parked sequence");
  sync();
  drop_pages(areas_[size_t(a)].seq);
  areas_[size_t(a)].used = false;
}

void NemoChonkModel::seq_suspend(int a) {
  Q27_CHECK(a >= 0 && a < park_slots() && areas_[size_t(a)].used, "seq_suspend: no such parked sequence");
  save_checkpoint(areas_[size_t(a)].seq, areas_[size_t(a)].state);
  seq_drop(a);
}

// ---------------------------------------------------------------- prefix cache

int NemoChonkModel::cache_grow(int n) {
  int added = 0;
  while (added < n && int(slot_mem_.size()) < max_slots_) {
    host_ram_check(state_bytes(), "a prefix cache slot (STATE_HOST_CACHE)");
    float* m = nullptr;
    Q27_CUDA(cudaHostAlloc(reinterpret_cast<void**>(&m), state_bytes(), cudaHostAllocDefault));
    slot_mem_.push_back(m);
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

void NemoChonkModel::save_checkpoint(const Seq& s, const float* state) {
  if (max_slots_ <= 0 || s.pos <= 0) return;
  for (Checkpoint& c : ckpts_)
    if (c.pos() == s.pos && std::equal(c.ids.begin(), c.ids.end(), s.ids.begin())) {
      c.last_use = ++use_clock_;
      return;
    }
  int slot = take_slot();
  if (slot < 0) {
    if (!evict_checkpoint()) return;
    slot = take_slot();
    if (slot < 0) return;
  }
  Checkpoint c;
  c.ids.assign(s.ids.begin(), s.ids.begin() + s.pos);
  c.pages.assign(s.pages.begin(), s.pages.begin() + (s.pos + kPageTokens - 1) / kPageTokens);
  for (int p : c.pages) pool_.ref(p);
  c.slot = slot;
  c.last_use = ++use_clock_;
  Q27_CUDA(cudaMemcpyAsync(slot_mem_[size_t(slot)], state ? state : conv_, state_bytes(), cudaMemcpyDeviceToHost, s_));
  sync();
  ckpts_.push_back(std::move(c));
  cstats_.saved++;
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
    Q27_CUDA(cudaMemcpyAsync(conv_, slot_mem_[size_t(c.slot)], state_bytes(), cudaMemcpyHostToDevice, s_));
    sync();
    for (size_t lp = 0; lp < c.pages.size(); lp++) pool_.ref(c.pages[lp]), seq_.pages[lp] = c.pages[lp];
    seq_.ids = c.ids;
    seq_.pos = P;
    if (P % kPageTokens) {
      const size_t lp = size_t(P / kPageTokens);
      const int src = seq_.pages[lp], dst = alloc_page();
      if (dst < 0) {
        reset();
        throw KvFull("nemochonk: the KV pool is out of pages");
      }
      for (int l = 0; l < mqas_; l++) {
        uint8_t* base = kv_ + int64_t(l) * pool_.pages() * nc::kPageBytes;
        Q27_CUDA(cudaMemcpyAsync(base + int64_t(dst) * nc::kPageBytes, base + int64_t(src) * nc::kPageBytes, nc::kPageBytes,
                                 cudaMemcpyDeviceToDevice, s_));
      }
      pool_.unref(src);
      seq_.pages[lp] = dst;
    }
    upload_table();
    set_pos();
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
  o << "kvpage\t" << size_t(mqas_) * nc::kPageBytes << "\n";
  return o.str();
}

void NemoChonkModel::device_memory(int64_t* out) const {
  size_t fr = 0, tot = 0;
  Q27_CUDA(cudaMemGetInfo(&fr, &tot));
  out[0] = int64_t(fr), out[1] = int64_t(tot), out[2] = out[3] = int64_t(free_at_start_);
}

void NemoChonkModel::penalty_init(const int32_t* ids, int n) {
  for (int i = 0; i < n; i++) Q27_CHECK(ids[i] >= 0 && ids[i] < M::kVocab, "penalty_init: token id out of range");
  Q27_CUDA(cudaMemsetAsync(pen_, 0, size_t(M::kVocab) * 4, s_));
  for (int i = 0; i < n; i += chunk_) {
    const int c = std::min(chunk_, n - i);
    Q27_CUDA(cudaMemcpyAsync(ids_d_, ids + i, size_t(c) * 4, cudaMemcpyHostToDevice, s_));
    count_tokens(pen_, ids_d_, c, 1, s_);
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
  Q27_CUDA(cudaMemcpyAsync(bias_, &b, sizeof b, cudaMemcpyHostToDevice, s_));
  sync();
}

}  // namespace q27
