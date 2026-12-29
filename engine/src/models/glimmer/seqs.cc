// Muse Glimmer 1.5 30B runner (see model.h): the KV pages of the sequences, parking, the prefix cache, sampling.
//
// The global layers keep a sequence's KV from position 0 (pages shared by reference with the checkpoints); the
// sliding layers only the window the next query reads (positions > pos - kWindow), so their pages behind it go back
// to the pool after every chunk and a checkpoint copies its window (at most kWindowPages pages of every sliding
// layer) to a pinned host slot.
#include <algorithm>
#include <cstdlib>
#include <cstring>

#include "common.h"
#include "kernels.h"
#include "model.h"

namespace q27 {

using namespace glimmer;

namespace {

// The first logical page of the sliding window of a sequence at pos (the keys a query at pos or later reads).
int window_page0(int pos) { return std::max(0, pos - (Glimmer30B::kWindow - 1)) / kPageTokens; }

}  // namespace

GlimmerModel::Seq GlimmerModel::new_seq() const {
  Seq s;
  s.gp.assign(size_t(max_pages_), 0);
  s.sp.assign(size_t(max_pages_), 0);
  return s;
}

void GlimmerModel::set_pos_dev() {
  chained_ = false;  // (the sequence moved: a draft launched ahead is another position's)
  set_int(pos_dev_, seq_.pos, s_);  // (the value in the launch: no host sync, PU-22)
}

void GlimmerModel::reset() {
  sync();
  drop_pages(seq_);
  seq_.plan.clear();
  set_pos_dev();
}

void GlimmerModel::drop_pages(Seq& s) {
  for (auto& p : s.gp)
    if (p) gpool_.unref(p), p = 0;
  for (auto& p : s.sp)
    if (p) spool_.unref(p), p = 0;
  s.pos = 0;
  s.ids.clear();
  s.plan.clear();
  s.spans.clear();
}

void GlimmerModel::upload_tables(int from_page) {
  const size_t n = size_t(max_pages_ - from_page) * 4;
  Q27_CUDA(cudaMemcpyAsync(gpt_ + from_page, seq_.gp.data() + from_page, n, cudaMemcpyHostToDevice, s_));
  Q27_CUDA(cudaMemcpyAsync(spt_ + from_page, seq_.sp.data() + from_page, n, cudaMemcpyHostToDevice, s_));
}

int GlimmerModel::alloc_page(bool global) {
  PagePool& pool = global ? gpool_ : spool_;
  for (;;) {
    const int p = pool.alloc();
    if (p >= 0) return p;
    if (!global || !ckpts_.evict(gpool_, ckpt_slots_)) return -1;  // (the checkpoints hold global pages only)
  }
}

int GlimmerModel::add_pages(Seq& s, int end) {
  const int last = (end - 1) / kPageTokens;
  Q27_CHECK(last < max_pages_, "sequence longer than max_tokens");
  int changed = max_pages_;
  for (int lp = 0; lp <= last; lp++) {
    if (s.gp[lp]) continue;
    const int p = alloc_page(true);
    if (p < 0) throw KvFull("glimmer: the KV pool is out of pages (global layers)");
    s.gp[lp] = p, changed = std::min(changed, lp);
  }
  for (int lp = window_page0(s.pos); lp <= last; lp++) {
    if (s.sp[lp]) continue;
    const int p = alloc_page(false);
    if (p < 0) throw KvFull("glimmer: the KV pool is out of pages (sliding layers)");
    s.sp[lp] = p, changed = std::min(changed, lp);
  }
  return changed;
}

void GlimmerModel::ensure_pages(int end) {
  const int changed = add_pages(seq_, end);
  if (changed < max_pages_) upload_tables(changed);
}

void GlimmerModel::release_behind(Seq& s) {
  for (int lp = window_page0(s.pos) - 1; lp >= 0 && s.sp[lp]; lp--) spool_.unref(s.sp[lp]), s.sp[lp] = 0;
}

void GlimmerModel::copy_global_page(int dst, int src) {
  for (int i = 0; i < M::kLayers; i++) {
    if (!M::is_global(i)) continue;
    for (auto [plane, bytes] : {std::pair(kv_k_[i], gkpage_bytes_), std::pair(kv_v_[i], gvpage_bytes_)})
      Q27_CUDA(cudaMemcpyAsync(plane + size_t(dst) * bytes, plane + size_t(src) * bytes, bytes,
                               cudaMemcpyDeviceToDevice, s_));
  }
}

void GlimmerModel::window_copy(const std::vector<int32_t>& sp, int sp0, int n, char* slot, bool to_slot) {
  if (n <= 0) return;
  const size_t bytes = size_t(2 * M::kSwaLayers) * n * spage_bytes_;
  Q27_CUDA(cudaMemcpyAsync(pages_dev_, sp.data() + sp0, size_t(n) * 4, cudaMemcpyHostToDevice, s_));
  if (to_slot) {
    copy_pages(splanes_, 2 * M::kSwaLayers, pages_dev_, n, spage_bytes_, stage_, true, s_);
    Q27_CUDA(cudaMemcpyAsync(slot, stage_, bytes, cudaMemcpyDeviceToHost, s_));
  } else {
    Q27_CUDA(cudaMemcpyAsync(stage_, slot, bytes, cudaMemcpyHostToDevice, s_));
    copy_pages(splanes_, 2 * M::kSwaLayers, pages_dev_, n, spage_bytes_, stage_, false, s_);
  }
  sync();  // (pageable page lists; the slot may be reused)
}

// A checkpoint's drafter ring (the last ring_bytes_ of its slot): the draft context of the positions before it, from
// the drafter (area < 0) or parking area area's copy (K, then V, as ring_copy keeps it).
void GlimmerModel::ring_slot(char* slot, bool to_slot, int area) {
  if (!draft_) return;
  const size_t half = ring_bytes_ / 2;
  char* r = slot + slot_bytes_ - ring_bytes_;
  if (area >= 0) {
    Q27_CUDA(cudaMemcpyAsync(r, act_.at<char>(areas_[size_t(area)].ring), ring_bytes_, cudaMemcpyDeviceToHost, s_));
    sync();
    return;
  }
  char* k = static_cast<char*>(draft_->ring_k());
  char* v = static_cast<char*>(draft_->ring_v());
  const cudaMemcpyKind kind = to_slot ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice;
  Q27_CUDA(cudaMemcpyAsync(to_slot ? r : k, to_slot ? k : r, half, kind, s_));
  Q27_CUDA(cudaMemcpyAsync(to_slot ? r + half : v, to_slot ? v : r + half, half, kind, s_));
  sync();  // (the slot may be reused)
}

// ---------------------------------------------------------------- parking

void GlimmerModel::park_rows(int a) {
  swap_bytes(pen_, pen_ + size_t(1 + a) * M::kVocab, size_t(M::kVocab) * 4, s_);
  swap_bytes(bias_, bias_ + 1 + a, sizeof(BiasList), s_);
}

int GlimmerModel::seq_park() {
  int a = 0;
  while (a < park_slots() && areas_[a].used) a++;
  Q27_CHECK(a < park_slots(), "seq_park: no free parking area");
  sync();
  seq_.plan.clear();
  std::swap(areas_[a].seq, seq_);
  areas_[a].used = true;
  park_rows(a);
  ring_copy(a, 0);
  reset();
  return a;
}

void GlimmerModel::seq_unpark(int a) {
  Q27_CHECK(a >= 0 && a < park_slots() && areas_[a].used, "seq_unpark: no such parked sequence");
  reset();
  std::swap(areas_[a].seq, seq_);  // (the area gets the reset sequence: no pages)
  areas_[a].used = false;
  park_rows(a);
  ring_copy(a, 1);
  upload_tables(0);
  set_pos_dev();
}

void GlimmerModel::seq_swap(int a) {
  Q27_CHECK(a >= 0 && a < park_slots() && areas_[a].used, "seq_swap: no such parked sequence");
  sync();
  seq_.plan.clear();
  std::swap(areas_[a].seq, seq_);
  park_rows(a);
  ring_copy(a, 2);
  upload_tables(0);
  set_pos_dev();
}

void GlimmerModel::seq_drop(int a) {
  Q27_CHECK(a >= 0 && a < park_slots() && areas_[a].used, "seq_drop: no such parked sequence");
  sync();
  drop_pages(areas_[a].seq);
  areas_[a].used = false;
}

void GlimmerModel::seq_suspend(int a) {
  Q27_CHECK(a >= 0 && a < park_slots() && areas_[a].used, "seq_suspend: no such parked sequence");
  save_checkpoint(areas_[a].seq, a);
  seq_drop(a);
}

// ---------------------------------------------------------------- prefix cache

void GlimmerModel::save_checkpoint(const Seq& s, int area) {
  if (!cache_on_ || s.pos <= 0) return;
  if (ckpts_.same(s.ids, s.pos)) return;
  const int slot = ckpts_.take_slot(gpool_, ckpt_slots_);
  if (slot < 0) return;
  Ckpt c;
  c.ids.assign(s.ids.begin(), s.ids.begin() + s.pos);
  const int np = (s.pos + kPageTokens - 1) / kPageTokens;
  c.pages.assign(s.gp.begin(), s.gp.begin() + np);
  for (int p : c.pages) gpool_.ref(p);
  c.slot = slot;
  c.sp0 = window_page0(s.pos);
  c.nsp = (s.pos - 1) / kPageTokens - c.sp0 + 1;
  window_copy(s.sp, c.sp0, c.nsp, ckpt_slots_[slot], true);
  ring_slot(ckpt_slots_[slot], true, area);
  ckpts_.add(std::move(c));
}

void GlimmerModel::checkpoint() {
  sync();
  save_checkpoint(seq_);
}

int GlimmerModel::prefix_begin(const int32_t* ids, int n, const int32_t* at, int nat) {
  reset();
  if (!cache_on_) return 0;
  ckpts_.stats.lookups++;
  ckpts_.stats.prompt_tokens += n;
  int cached = 0;
  Ckpt* best = ckpts_.longest(ids, n);
  if (disk_) {
    auto any = [](const DiskEntry&) { return true; };
    if (const DiskEntry* e = disk_->longest(ids, n, (best ? best->pos() : 0) + DiskCache::kMinGain, any)) {
      disk_->load(*e, ckpts_, gpool_, ckpt_slots_, [](Ckpt& c, const std::vector<char>&) {
        c.sp0 = window_page0(c.pos());
        c.nsp = (c.pos() - 1) / kPageTokens - c.sp0 + 1;
      });
      best = ckpts_.longest(ids, n);  // (it, or without room for it one that is left)
    }
  }
  if (best) {
    Ckpt& c = *best;
    const int P = c.pos();
    // The sliding window first (the copy of the partial global page below may evict this checkpoint).
    for (int lp = c.sp0; lp < c.sp0 + c.nsp; lp++) {
      const int p = alloc_page(false);
      if (p < 0) {
        reset();
        throw KvFull("glimmer: the KV pool is out of pages (sliding layers)");
      }
      seq_.sp[lp] = p;
    }
    window_copy(seq_.sp, c.sp0, c.nsp, ckpt_slots_[c.slot], false);
    ring_slot(ckpt_slots_[c.slot], false);
    for (size_t lp = 0; lp < c.pages.size(); lp++) gpool_.ref(c.pages[lp]), seq_.gp[lp] = c.pages[lp];
    seq_.ids = c.ids;
    seq_.pos = P;
    ckpts_.touch(c);
    if (P % kPageTokens) {  // (the restored sequence writes into its last page: a copy of its own)
      const int lp = P / kPageTokens, src = seq_.gp[size_t(lp)];
      const int q = alloc_page(true);
      if (q < 0) {
        reset();
        throw KvFull("glimmer: the KV pool is out of pages (global layers)");
      }
      copy_global_page(q, src);
      gpool_.unref(src);
      seq_.gp[size_t(lp)] = q;
    }
    upload_tables(0);
    set_pos_dev();
    cached = P;
    ckpts_.stats.hits++;
    ckpts_.stats.cached_tokens += P;
  }
  seq_.plan = checkpoint_plan(at, nat, cached, n, opt_.checkpoint_interval);
  return cached;
}

int GlimmerModel::cache_disk(const std::string& path, double gib) {
  disk_.reset();
  if (!cache_on_ || gib <= 0) return 0;
  DiskCache::Io io;
  io.page_bytes = (gkpage_bytes_ + gvpage_bytes_) * M::kGlobalLayers;
  io.slot_bytes = slot_bytes_;
  io.page = [this](int p, char* host, bool to_host) {
    for (int i = 0; i < M::kLayers; i++) {
      if (!M::is_global(i)) continue;
      for (auto [plane, bytes] : {std::pair(kv_k_[i], gkpage_bytes_), std::pair(kv_v_[i], gvpage_bytes_)}) {
        char* d = reinterpret_cast<char*>(plane) + size_t(p) * bytes;
        if (to_host) Q27_CUDA(cudaMemcpyAsync(host, d, bytes, cudaMemcpyDeviceToHost, s_));
        else Q27_CUDA(cudaMemcpyAsync(d, host, bytes, cudaMemcpyHostToDevice, s_));
        host += bytes;
      }
    }
  };
  io.sync = [this] { sync(); };
  disk_ = std::make_unique<DiskCache>(path, gib, std::move(io));
  return disk_->size();
}

int GlimmerModel::cache_disk_save(double seconds) {
  if (!disk_) return 0;
  return disk_->save(ckpts_, ckpt_slots_, seconds, [](const Ckpt&) { return std::vector<char>(); },
                     [](const Ckpt& c) { return c.pages; });
}

void GlimmerModel::cache_stats(int64_t* out) const {
  // (park_pages 0: a parked sequence keeps its own pages, and the sliding pool has room for all)
  ckpts_.report(out, gpool_, 0, ckpt_slots_.size());
}

// ---------------------------------------------------------------- sampling

int32_t GlimmerModel::forward_sample(const int32_t* ids, int n, const Sampling& smp) {
  Q27_CHECK(n >= 1, "forward_sample: no tokens");
  prompt_end_ = seq_.pos + n;
  int T = 0;
  for (int c0 = 0; c0 < n; c0 += T) {
    T = chunk_cut(std::min(opt_.prefill_chunk, n - c0));
    run(ids + c0, T);
  }
  logits(x_ + size_t(T - 1) * M::kHidden, 1);
  const LaneRows lr = LaneRows::one(1);
  if (smp.biased) {
    BiasLanes bl;
    bl.list[0] = bias_, bl.pos[0] = pos_dev_;
    bias_logits(logits_, M::kVocab, bl, lr, s_);
  }
  if (smp.masked) {
    Q27_CUDA(cudaMemcpyAsync(mask_dev_, mask_host_, size_t(kMaskWords) * 4, cudaMemcpyHostToDevice, s_));
    mask_logits(logits_, M::kVocab, mask_dev_, kMaskWords, lr, 1u, s_);
  }
  const uint64_t key = sample_key(smp.seed, seq_.pos);
  Q27_CUDA(cudaMemcpyAsync(skey_, &key, 8, cudaMemcpyHostToDevice, s_));
  Penalty pen;
  pen.counts = pen_, pen.presence = smp.presence, pen.frequency = smp.frequency;
  LogprobSink lps;
  if (smp.logprobs >= 0) lps.n = std::min(smp.logprobs, kMaxTopLogprobs), lps.tv = lpv_, lps.ti = lpi_, lps.out = lp_dev_;
  const int top_k = smp.top_k >= 1 && smp.top_k <= 64 ? smp.top_k : 64;
  sample(logits_, 1, M::kVocab, smp.temperature, top_k, smp.top_p, skey_, sampled_, s_, smp.min_p, pen, lps);
  int32_t tok = -1;
  Q27_CUDA(cudaMemcpyAsync(&tok, sampled_, 4, cudaMemcpyDeviceToHost, s_));
  if (smp.logprobs >= 0) Q27_CUDA(cudaMemcpyAsync(lp_, lp_dev_, sizeof(Logprobs), cudaMemcpyDeviceToHost, s_));
  sync();
  last_lp_[0] = Logprobs{};
  if (smp.logprobs >= 0) last_lp_[0] = *lp_;
  return tok;
}

void GlimmerModel::penalty_init(const int32_t* ids, int n) {
  for (int i = 0; i < n; i++) Q27_CHECK(ids[i] >= 0 && ids[i] < M::kVocab, "penalty_init: token id out of range");
  Q27_CUDA(cudaMemsetAsync(pen_, 0, size_t(M::kVocab) * 4, s_));
  const int R = std::max(opt_.prefill_chunk, 64);
  for (int c0 = 0; c0 < n; c0 += R) {
    const int c = std::min(R, n - c0);
    Q27_CUDA(cudaMemcpyAsync(ids_, ids + c0, size_t(c) * 4, cudaMemcpyHostToDevice, s_));
    count_tokens(pen_, ids_, c, 1, s_);
  }
  sync();
}

void GlimmerModel::bias_set(const int32_t* ids, const float* vals, int n, int eos_before) {
  Q27_CHECK(n >= 0 && n <= kMaxBias, "bias_set: at most 300 entries");
  for (int i = 0; i < n; i++) Q27_CHECK(ids[i] >= 0 && ids[i] < M::kVocab, "bias_set: token id out of range");
  BiasList b;
  memset(&b, 0, sizeof b);
  b.n = n;
  std::copy(ids, ids + n, b.ids);
  std::copy(vals, vals + n, b.vals);
  b.eos[0] = M::kEos[0], b.eos[1] = M::kEos[1];
  b.eos_before = std::max(0, eos_before);
  Q27_CUDA(cudaMemcpyAsync(bias_, &b, sizeof b, cudaMemcpyHostToDevice, s_));
  sync();
}

}  // namespace q27
