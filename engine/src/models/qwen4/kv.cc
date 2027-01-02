// The KV pool of Qwen4: its pages (shared with checkpoints, reference counted), growing into VRAM the experts lend or into
// host RAM, and the host pages staged for prefill.
#include "model.h"

#include <algorithm>
#include <cstring>

#include "dims.h"
#include "memory.h"

namespace q27 {

size_t Qwen4Model::kv_upto(size_t a) const {
  return kvr_cap_ ? size_t(kvr_lo_) * kv_bpp_[a] : SIZE_MAX;
}

bool Qwen4Model::kv_grow(bool lend) {
  if (!kv_vmm_ || pool_pages_ >= kv_cap_pages_) return false;
  const int to = std::min(kv_cap_pages_, pool_pages_ + kKvUnit);
  size_t need = 0;
  for (size_t a = 0; a < kv_va_.size(); a++) {
    const size_t c = kv_va_[a]->chunk();
    for (size_t i = 0; i < (size_t(to) * kv_bpp_[a] + c - 1) / c; i++) need += kv_va_[a]->mapped(i) ? 0 : c;
  }
  const size_t lent0 = ex_lent_;
  for (;;) {
    size_t fr = 0, tot = 0;
    Q27_CUDA(cudaMemGetInfo(&fr, &tot));
    if (fr >= need + vram_keep_) break;
    if (!lend || (!ex_stage_lend() && !ex_lend_chunk())) return false;
  }
  for (size_t a = 0; a < kv_va_.size(); a++) kv_va_[a]->resize(size_t(to) * kv_bpp_[a], kv_upto(a));
  for (int p = pool_pages_; p < to; p++) free_pages_.insert(p);
  log("qwen4: KV pool %d -> %d pages (%d tokens)%s, %.2f GiB of experts in RAM lent", pool_pages_, to,
      to * qw4::kPageTokens, ex_lent_ > lent0 ? " with VRAM from the experts" : "", ex_lent_ / 1073741824.0);
  pool_pages_ = to, kv_grows_++;
  return true;
}

void Qwen4Model::kv_compact() {
  const int n = kv_vmm_ ? kv_pages_total() : pool_pages_;
  std::vector<int> cref(size_t(n), 0);  // (references from checkpoints)
  for (const Ckpt& c : ckpts_)
    for (int p : c.h.pt) cref[size_t(p)]++;
  std::vector<int> to(size_t(n), -1);
  std::vector<int> from;  // (host pages from the top, then the pool's above where it started)
  for (int p = kvr_lo_ + kvr_pages_ - 1; p >= kvr_lo_ && kvr_pages_; p--) from.push_back(p);
  for (int p = pool_pages_ - 1; p >= kv_base_pages_; p--) from.push_back(p);
  int moved = 0;
  for (int p : from) {
    if (!page_refs_[p] || page_refs_[p] != cref[size_t(p)]) continue;
    const auto q = free_pages_.begin();
    if (q == free_pages_.end() || *q >= p) break;
    const int d = *q;
    free_pages_.erase(q);
    page_copy(d, p);  // (on s_; kv_shrink synchronizes before it unmaps)
    page_refs_[d] = page_refs_[p], page_refs_[p] = 0;
    free_pages_.insert(p);
    to[size_t(p)] = d, moved++;
  }
  if (!moved) return;
  for (Ckpt& c : ckpts_)
    for (int& p : c.h.pt)
      if (to[size_t(p)] >= 0) p = to[size_t(p)];
}

bool Qwen4Model::kv_ram_more() {
  if (kvr_pages_ >= kvr_cap_) return false;
  const int lo = kvr_lo_ + kvr_pages_, hi = lo + kvr_unit_;
  auto first = [&](size_t a) { return size_t(lo) * kv_bpp_[a] / kv_va_[a]->chunk(); };
  try {
    for (size_t a = 0; a < kv_va_.size(); a++)
      if (kv_host_[a]) kv_va_[a]->map(first(a), true, size_t(kvr_unit_) * kv_bpp_[a] / kv_va_[a]->chunk());
  } catch (const std::exception& e) {  // (out of pinned host memory: the unit back)
    for (size_t a = 0; a < kv_va_.size(); a++)
      if (kv_host_[a] && kv_va_[a]->mapped(first(a))) kv_va_[a]->unmap(first(a));
    log("qwen4: no more KV pages in host RAM: %s", e.what());
    kvr_cap_ = kvr_pages_;
    return false;
  }
  for (int p = lo; p < hi; p++) free_pages_.insert(free_pages_.end(), p);
  kvr_pages_ += kvr_unit_;
  log("qwen4: KV pages in host RAM %d -> %d (%d tokens)", kvr_pages_ - kvr_unit_, kvr_pages_,
      kvr_pages_ * qw4::kPageTokens);
  return true;
}

void Qwen4Model::kvs_prepare(int T) {
  stage_on_ = false, kvs_pref_ = nullptr;
  if (!kvs_cap_ || T <= kMoeVecMax || spec_ || lanes_on_) return;  // (few rows, a verify: no staging)
  kvs_host_.clear();
  for (size_t i = 0; i < pt_.size(); i++) {
    pt_stage_h_[i] = pt_[i];
    if (pt_[i] >= kvr_lo_) kvs_host_.push_back(int(i));
  }
  if (kvs_host_.empty()) return;
  kvs_all_ = int(kvs_host_.size()) <= kvs_cap_;
  if (kvs_all_) {  // (the same table for every layer: made once)
    kvs_runs_.clear(), kvs_new_.clear();
    int next = kvs_lo_;
    const int first_new = pos_ / qw4::kPageTokens;  // (the page of the forward's first position on: written by it)
    for (int i : kvs_host_) {
      const int p = pt_[size_t(i)];
      auto& runs = i < first_new ? kvs_runs_ : kvs_new_;
      if (!runs.empty() && runs.back()[0] + runs.back()[2] == p) runs.back()[2]++;
      else runs.push_back({p, next, 1});
      pt_stage_h_[size_t(i)] = next++;
    }
    Q27_CUDA(cudaMemcpyAsync(pt_stage_d_, pt_stage_h_, pt_.size() * sizeof(int), cudaMemcpyHostToDevice, s_));
  }
  stage_on_ = true;
}

void Qwen4Model::kvs_copy(State& S, int T) {
  const size_t kb = qw4::kPageTokens * M::kKvHeads * kv_row_bytes<M>(kv_type_, true),
               vb = qw4::kPageTokens * M::kKvHeads * kv_row_bytes<M>(kv_type_, false);
  if (!kvs_all_) {  // the host pages this layer's rows select most; the others read over PCIe
    const size_t n = pt_.size();
    Q27_CUDA(cudaMemsetAsync(kvs_hits_d_, 0, n * sizeof(int), s_));
    qw4::qsa_page_hits(sel_, nsel_, T, kvs_hits_d_, s_);
    Q27_CUDA(cudaMemcpyAsync(kvs_hits_h_, kvs_hits_d_, n * sizeof(int), cudaMemcpyDeviceToHost, s_));
    Q27_CUDA(cudaStreamSynchronize(s_));  // (also: the previous layer's table upload is done with pt_stage_h_)
    std::vector<int> pick(kvs_host_);
    std::partial_sort(pick.begin(), pick.begin() + kvs_cap_, pick.end(),
                      [&](int a, int b) { return kvs_hits_h_[a] > kvs_hits_h_[b]; });
    pick.resize(size_t(kvs_cap_));
    std::sort(pick.begin(), pick.end());
    kvs_runs_.clear();
    for (int i : kvs_host_) pt_stage_h_[size_t(i)] = pt_[size_t(i)];
    int next = kvs_lo_, staged = 0;
    for (int i : pick) {
      if (!kvs_hits_h_[i]) continue;  // (no row reads it: left in host memory)
      const int p = pt_[size_t(i)];
      if (!kvs_runs_.empty() && kvs_runs_.back()[0] + kvs_runs_.back()[2] == p &&
          kvs_runs_.back()[1] + kvs_runs_.back()[2] == next)
        kvs_runs_.back()[2]++;
      else
        kvs_runs_.push_back({p, next, 1});
      pt_stage_h_[size_t(i)] = next++, staged++;
    }
    kvs_staged_ += staged, kvs_direct_ += int64_t(kvs_host_.size()) - staged;
    Q27_CUDA(cudaMemcpyAsync(pt_stage_d_, pt_stage_h_, n * sizeof(int), cudaMemcpyHostToDevice, s_));
  }
  auto copy = [&](const std::vector<std::array<int, 3>>& runs, cudaStream_t s) {
    for (const auto& r : runs) {
      Q27_CUDA(cudaMemcpyAsync(S.kc + size_t(r[1]) * kb, S.kc + size_t(r[0]) * kb, size_t(r[2]) * kb,
                               cudaMemcpyDeviceToDevice, s));
      Q27_CUDA(cudaMemcpyAsync(S.vc + size_t(r[1]) * vb, S.vc + size_t(r[0]) * vb, size_t(r[2]) * vb,
                               cudaMemcpyDeviceToDevice, s));
    }
  };
  if (!kvs_all_) {
    copy(kvs_runs_, s_);
    return;
  }
  if (kvs_pref_ == &S) Q27_CUDA(cudaStreamWaitEvent(s_, ev_sready_, 0));
  else copy(kvs_runs_, s_);
  kvs_pref_ = nullptr;
  copy(kvs_new_, s_);  // (after the layer's kv_store: on s_)
}

void Qwen4Model::kvs_prefetch(const State& S) {
  if (!stage_on_ || !kvs_all_ || kvs_runs_.empty()) return;
  flush_conv_commit();
  Q27_CUDA(cudaEventRecord(ev_sfree_, s_));  // (the range's last reader, the previous attention, is on s_)
  Q27_CUDA(cudaStreamWaitEvent(ss_, ev_sfree_, 0));
  const size_t kb = qw4::kPageTokens * M::kKvHeads * kv_row_bytes<M>(kv_type_, true),
               vb = qw4::kPageTokens * M::kKvHeads * kv_row_bytes<M>(kv_type_, false);
  for (const auto& r : kvs_runs_) {
    Q27_CUDA(cudaMemcpyAsync(S.kc + size_t(r[1]) * kb, S.kc + size_t(r[0]) * kb, size_t(r[2]) * kb,
                             cudaMemcpyDeviceToDevice, ss_));
    Q27_CUDA(cudaMemcpyAsync(S.vc + size_t(r[1]) * vb, S.vc + size_t(r[0]) * vb, size_t(r[2]) * vb,
                             cudaMemcpyDeviceToDevice, ss_));
  }
  Q27_CUDA(cudaEventRecord(ev_sready_, ss_));
  kvs_pref_ = &S;
}

void Qwen4Model::kv_shrink() {
  if (!kv_vmm_) return;
  if (((ex_lent_ > 0 || ex_stage_lent_) && pool_pages_ > kv_base_pages_) || kvr_pages_) kv_compact();
  bool synced = false;
  auto sync = [&] {
    if (!synced) Q27_CUDA(cudaDeviceSynchronize());
    synced = true;
  };
  const int pool0 = pool_pages_, kvr0 = kvr_pages_;
  const size_t lent0 = ex_lent_;
  while (kvr_pages_ > 0) {  // (the top unit of host pages back when it is free)
    const int lo = kvr_lo_ + kvr_pages_ - kvr_unit_;
    const auto top = free_pages_.lower_bound(lo);
    if (int(std::distance(top, free_pages_.end())) != kvr_unit_) break;
    sync();
    free_pages_.erase(top, free_pages_.end());
    for (size_t a = 0; a < kv_va_.size(); a++)
      if (kv_host_[a]) kv_va_[a]->unmap(size_t(lo) * kv_bpp_[a] / kv_va_[a]->chunk());
    kvr_pages_ -= kvr_unit_;
  }
  while (pool_pages_ > kv_base_pages_) {  // (the top unit back when it is free and another unit's worth is)
    const int lo = kv_base_pages_ + (pool_pages_ - kv_base_pages_ - 1) / kKvUnit * kKvUnit, n = pool_pages_ - lo;
    const auto top = free_pages_.lower_bound(lo), end = free_pages_.lower_bound(pool_pages_);
    if (int(std::distance(free_pages_.begin(), top)) < kKvUnit) break;
    if (int(std::distance(top, end)) != n) break;
    sync();
    free_pages_.erase(top, end);
    for (size_t a = 0; a < kv_va_.size(); a++) kv_va_[a]->resize(size_t(lo) * kv_bpp_[a], kv_upto(a));
    pool_pages_ = lo, kv_shrinks_++;
  }
  if (kvr_pages_ != kvr0)
    log("qwen4: KV pages in host RAM %d -> %d", kvr0, kvr_pages_);
  while (ex_lent_ > 0 && ex_reclaim_chunk()) {
  }
  if (!ex_lent_) ex_stage_reclaim();
  if (pool_pages_ != pool0 || ex_lent_ != lent0)
    log("qwen4: KV pool %d -> %d pages, %.2f GiB of experts lent", pool0, pool_pages_, ex_lent_ / 1073741824.0);
}

int Qwen4Model::page_alloc() {
  while (free_pages_.empty())
    if (!kv_more()) throw KvFull("qwen4: the KV pool is out of pages");
  const int p = *free_pages_.begin();
  free_pages_.erase(free_pages_.begin());
  page_refs_[p] = 1;
  return p;
}

void Qwen4Model::page_unref(int p) {
  Q27_CHECK(page_refs_[p] > 0, "qwen4: page reference count below zero");
  if (--page_refs_[p] == 0) free_pages_.insert(p);
}

bool Qwen4Model::kv_more() {
  if (kvh_budget_ && evict_one(true, false)) return true;
  if (kv_grow(false)) return true;
  if (evict_one()) return true;
  return kv_grow(true) || kv_ram_more();
}

void Qwen4Model::page_copy(int dst, int src) {
  constexpr size_t P = qw4::kPageTokens;
  const size_t kb = M::kKvHeads * kv_row_bytes<M>(kv_type_, true), vb = M::kKvHeads * kv_row_bytes<M>(kv_type_, false),
               rb = M::kIdxDim * qw4::idx_raw_bytes(idx_type_), pb = M::kIdxDim * qw4::idx_pooled_bytes(idx_type_);
  auto cp = [&](void* base, size_t bytes) {  // (bytes: one page's)
    char* b = static_cast<char*>(base);
    Q27_CUDA(cudaMemcpyAsync(b + dst * bytes, b + src * bytes, bytes, cudaMemcpyDeviceToDevice, s_));
  };
  auto layer = [&](State& S) {
    cp(S.kc, P * kb);
    cp(S.vc, P * vb);
    cp(S.idx_raw, P * rb);
    cp(S.idx_pooled, P / M::kGroup * pb);
  };
  for (int i = 0; i < M::kLayers; i++)
    if (M::is_attn(i)) layer(st_[i]);
  if (mtp_) layer(mtp_st_);
}

void Qwen4Model::page_xfer(int p, char* host, bool to_host) {
  constexpr size_t P = qw4::kPageTokens;
  const size_t kb = M::kKvHeads * kv_row_bytes<M>(kv_type_, true), vb = M::kKvHeads * kv_row_bytes<M>(kv_type_, false),
               rb = M::kIdxDim * qw4::idx_raw_bytes(idx_type_), pb = M::kIdxDim * qw4::idx_pooled_bytes(idx_type_);
  size_t off = 0;
  auto cp = [&](void* base, size_t bytes) {  // (bytes: one page's)
    char* d = static_cast<char*>(base) + size_t(p) * bytes;
    if (to_host)
      Q27_CUDA(cudaMemcpyAsync(host + off, d, bytes, cudaMemcpyDeviceToHost, s_));
    else
      Q27_CUDA(cudaMemcpyAsync(d, host + off, bytes, cudaMemcpyHostToDevice, s_));
    off += bytes;
  };
  auto layer = [&](State& S) {
    cp(S.kc, P * kb);
    cp(S.vc, P * vb);
    cp(S.idx_raw, P * rb);
    cp(S.idx_pooled, P / M::kGroup * pb);
  };
  for (int i = 0; i < M::kLayers; i++)
    if (M::is_attn(i)) layer(st_[i]);
  if (mtp_) layer(mtp_st_);
  Q27_CHECK(off == kvh_page_bytes_, "qwen4: KV page bytes");
}

bool Qwen4Model::kvh_take(int n, std::vector<int>& out) {
  while (int(kvh_free_.size()) < n) {
    const size_t chunk = size_t(kKvhChunk) * kvh_page_bytes_;
    if ((kvh_chunks_.size() + 1) * chunk > kvh_budget_) return false;
    char* m = static_cast<char*>(
        host_alloc_optional(chunk, cudaHostAllocDefault, "more checkpoint KV pages (QJET_KV_RAM_GIB)"));
    if (!m) {  // (the checkpoints beyond are dropped, as past the budget)
      kvh_budget_ = kvh_chunks_.size() * chunk;
      return false;
    }
    const int base = int(kvh_chunks_.size()) * kKvhChunk;
    kvh_chunks_.push_back(m);
    for (int i = kKvhChunk - 1; i >= 0; i--) kvh_free_.push_back(base + i);
  }
  out.assign(kvh_free_.end() - n, kvh_free_.end());
  kvh_free_.resize(kvh_free_.size() - size_t(n));
  return true;
}

void Qwen4Model::ensure_pages(int end) {
  const int n = (std::min(end + 2 * kSpecMax, max_tokens_) + qw4::kPageTokens - 1) / qw4::kPageTokens;
  const int n0 = int(pt_.size());
  if (n <= n0) return;
  while (int(free_pages_.size()) < n - n0)
    if (!kv_more()) throw KvFull("qwen4: the KV pool is out of pages");
  for (int i = n0; i < n; i++) pt_.push_back(page_alloc());
  // (only entries past the ones queued copies read: a copy still in flight sees its own range unchanged)
  memcpy(pt_host_ + n0, pt_.data() + n0, size_t(n - n0) * sizeof(int));
  Q27_CUDA(cudaMemcpyAsync(pt_d_ + n0, pt_host_ + n0, size_t(n - n0) * sizeof(int), cudaMemcpyHostToDevice, s_));
}

void Qwen4Model::release_pages() {
  for (auto it = pt_.rbegin(); it != pt_.rend(); ++it) page_unref(*it);
  pt_.clear();
}

}  // namespace q27
