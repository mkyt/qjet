// NemoChonk runner (see model.h): the KV pages of the sequences, parking, the prefix cache, the sampler's state.
//
// A checkpoint is a token prefix: its KV pages (shared by reference; the last, partial one is copied before a restored
// sequence writes into it) and the GDP layers' state after it in a pinned host slot. When the pool runs out, the pages only
// checkpoints hold move to host memory (QJET_KV_RAM_GIB) before checkpoints are dropped.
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

PagePlanes NemoChonkModel::kv_planes() const {
  PagePlanes k;
  for (int l = 0; l < mqas_; l++) k.push_back({reinterpret_cast<char*>(kv_of(l)), size_t(kvl_.bytes)});
  return k;
}

bool NemoChonkModel::make_room() {
  return ckpts_.make_room(pool_, ckpt_slots_, [this](const PagePairs& p) { copy_host_pages(pool_, kv_planes(), p, true, s_); });
}

int NemoChonkModel::alloc_page() {
  int p;
  while ((p = pool_.alloc()) < 0 && make_room()) {}
  return p;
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

void NemoChonkModel::save_checkpoint(Seq& s) {
  if (ckpt_slots_.max() <= 0 || s.pos <= 0 || has_checkpoint(s, nullptr, s.pos)) return;
  const int slot = ckpts_.take_slot(pool_, ckpt_slots_);
  if (slot < 0) return;
  if (mtp_) flush_pending(s);  // (one hidden row left: the last position's)
  Q27_CUDA(cudaMemcpyAsync(ckpt_slots_[slot], slot_at(s.slot), state_bytes(), cudaMemcpyDeviceToHost, s_));
  sync();
  add_checkpoint(s, nullptr, s.pos, slot);
}

bool NemoChonkModel::has_checkpoint(const Seq& s, const int32_t* more, int pos) {
  const int own = std::min(s.pos, pos);
  return ckpts_.same(s.ids.data(), own, more, pos - own, [](const Checkpoint&) { return true; }) != nullptr;
}

void NemoChonkModel::add_checkpoint(const Seq& s, const int32_t* more, int pos, int slot) {
  const int own = std::min(s.pos, pos);
  Checkpoint c;
  c.ids.assign(s.ids.begin(), s.ids.begin() + own);
  c.ids.insert(c.ids.end(), more, more + (pos - own));
  c.pages.assign(s.pages.begin(), s.pages.begin() + (pos + kPageTokens - 1) / kPageTokens);
  for (int p : c.pages) pool_.ref(p);
  c.slot = slot;
  ckpts_.add(std::move(c));
}

std::vector<NemoChonkModel::Mark> NemoChonkModel::marks(const int32_t* ids, int n) {
  std::vector<Mark> m;
  for (int p : seq_.plan)
    if (p > seq_.pos && p < seq_.pos + n && !has_checkpoint(seq_, ids, p))
      if (const int slot = ckpts_.take_slot(pool_, ckpt_slots_); slot >= 0) m.push_back({p - seq_.pos, slot});
  return m;
}

int NemoChonkModel::prefix_begin(const int32_t* ids, int n, const int32_t* at, int nat) {
  reset();
  if (ckpt_slots_.max() <= 0) return 0;
  ckpts_.stats.lookups++;
  ckpts_.stats.prompt_tokens += n;
  int cached = 0;
  Checkpoint* best = ckpts_.longest(ids, n);
  if (disk_) {
    auto any = [](const DiskEntry&) { return true; };
    if (const DiskEntry* e = disk_->longest(ids, n, (best ? best->pos() : 0) + DiskCache::kMinGain, any)) {
      disk_->load(*e, ckpts_, pool_, ckpt_slots_, [](Checkpoint&, const std::vector<char>&) {},
                  [this] { return ckpts_.take_slot(pool_, ckpt_slots_); }, [this] { return make_room(); });
      best = ckpts_.longest(ids, n);  // (it, or without room for it one that is left)
    }
  }
  if (best) {
    Checkpoint& c = *best;
    const int P = c.pos();
    ckpts_.touch(c);
    // (everything out of the checkpoint first: making room for pages below may evict it)
    Q27_CUDA(cudaMemcpyAsync(slot_at(seq_.slot), ckpt_slots_[c.slot], state_bytes(), cudaMemcpyHostToDevice, s_));
    sync();
    seq_.ids = c.ids;
    seq_.pos = P;
    seq_.pend = mtp_ ? 1 : 0;
    std::vector<int32_t> pages;
    const PagePlanes planes = kv_planes();
    if (!ckpts_.restore(pool_, c.pages, size_t(P / kPageTokens), pages, [this] { return alloc_page(); },
                        [&](int to, int from) { copy_kv_page(planes, to, from, s_); },
                        [&](const PagePairs& p) { copy_host_pages(pool_, planes, p, false, s_); })) {
      reset();
      throw KvFull("nemochonk: the KV pool is out of pages");
    }
    std::copy(pages.begin(), pages.end(), seq_.pages.begin());
    upload_table(seq_);
    cached = P;
    ckpts_.stats.hits++;
    ckpts_.stats.cached_tokens += P;
  }
  seq_.plan = checkpoint_plan(at, nat, cached, n, opt_.checkpoint_interval);
  return cached;
}

int NemoChonkModel::cache_disk(const std::string& path, double gib) {
  disk_.reset();
  if (ckpt_slots_.max() <= 0 || gib <= 0) return 0;
  const PagePlanes planes = kv_planes();
  const size_t page = kv_page_bytes(planes);
  disk_ = std::make_unique<DiskCache>(path, gib, disk_io(pool_, page, state_bytes(), [=, this](int p, char* host, bool to_host) {
    copy_kv_run(planes, page, p, 1, host, to_host, s_);
  }, [this] { sync(); }));
  return disk_->size();
}

int NemoChonkModel::cache_disk_save(double seconds) {
  if (!disk_) return 0;
  return disk_->save(ckpts_, ckpt_slots_, seconds, [](const Checkpoint&) { return std::vector<char>(); });
}

void NemoChonkModel::cache_stats(int64_t* out) const {
  ckpts_.report(out, pool_, 0, ckpt_slots_.size());  // (0: a parked sequence keeps its own pages)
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
  const size_t slots = size_t(ckpt_slots_.max()) * state_bytes();
  o << "pool\tstate cache\t1\t" << slots << "\n";
  if (slots) o << "item\tstate cache\tprefix cache states (STATE_HOST_CACHE)\t" << slots << "\n";
  o << host_pages_report(pool_);
  o << "slots\t" << ckpt_slots_.max() << "\t" << state_bytes() << "\n";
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
