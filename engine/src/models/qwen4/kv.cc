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
  pool_.add(pool_pages_, to);
  log("qwen4: KV pool %d -> %d pages (%d tokens)%s, %.2f GiB of experts in RAM lent", pool_pages_, to,
      to * qw4::kPageTokens, ex_lent_ > lent0 ? " with VRAM from the experts" : "", ex_lent_ / 1073741824.0);
  pool_pages_ = to, kv_grows_++;
  return true;
}

void Qwen4Model::kv_compact() {
  const PagePlanes planes = kv_planes();
  const std::vector<int32_t> own = ckpts_.own_list(pool_);
  PagePairs moved;
  for (auto p = own.rbegin(); p != own.rend() && *p >= kv_base_pages_; ++p) {  // (host pages from the top, then the pool's)
    const int q = pool_.alloc();
    if (q < 0) break;
    if (q > *p) {
      pool_.unref(q);
      break;
    }
    copy_kv_page(planes, q, *p, s_);  // (kv_shrink synchronizes before it unmaps)
    moved.push_back({*p, q});
  }
  ckpts_.replace(pool_, moved);
  for (const auto& m : moved) pool_.unref(m.second);  // (the checkpoints hold it now)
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
  pool_.add(lo, hi);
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
    if (pool_.free_inside(lo, lo + kvr_unit_) != kvr_unit_) break;
    sync();
    pool_.remove(lo, lo + kvr_unit_);
    for (size_t a = 0; a < kv_va_.size(); a++)
      if (kv_host_[a]) kv_va_[a]->unmap(size_t(lo) * kv_bpp_[a] / kv_va_[a]->chunk());
    kvr_pages_ -= kvr_unit_;
  }
  while (pool_pages_ > kv_base_pages_) {  // (the top unit back when it is free and another unit's worth is)
    const int lo = kv_base_pages_ + (pool_pages_ - kv_base_pages_ - 1) / kKvUnit * kKvUnit, n = pool_pages_ - lo;
    if (pool_.free_inside(0, lo) < kKvUnit || pool_.free_inside(lo, pool_pages_) != n) break;
    sync();
    pool_.remove(lo, pool_pages_);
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

PagePlanes Qwen4Model::kv_planes() const {
  constexpr size_t P = qw4::kPageTokens;
  const size_t kb = P * M::kKvHeads * kv_row_bytes<M>(kv_type_, true), vb = P * M::kKvHeads * kv_row_bytes<M>(kv_type_, false),
               rb = P * M::kIdxDim * qw4::idx_raw_bytes(idx_type_),
               pb = P / M::kGroup * M::kIdxDim * qw4::idx_pooled_bytes(idx_type_);
  PagePlanes planes;
  auto layer = [&](const State& S) {
    for (const auto& [base, bytes] : {std::pair<void*, size_t>{S.kc, kb}, {S.vc, vb}, {S.idx_raw, rb}, {S.idx_pooled, pb}})
      planes.push_back({static_cast<char*>(base), bytes});
  };
  for (int i = 0; i < M::kLayers; i++)
    if (M::is_attn(i)) layer(st_[i]);
  if (mtp_) layer(mtp_st_);
  return planes;
}

void Qwen4Model::pages_host(const PagePairs& pages, bool to_host) {
  copy_host_pages(pool_, kv_planes(), pages, to_host, s_, kvr_cap_ ? kvr_lo_ : -1);
}

int Qwen4Model::alloc_page() {
  int p;
  while ((p = pool_.alloc()) < 0 && kv_more()) {}
  return p;
}

bool Qwen4Model::kv_more() {
  if (ckpts_.to_host(pool_, pool_.host_chunk(), [this](const PagePairs& p) { pages_host(p, true); })) return true;
  if (kv_grow(false)) return true;
  Q27_CUDA(cudaStreamSynchronize(s_));  // (a restore reading the pages or the slot of the one dropped: done)
  if (ckpts_.evict_page(pool_, ckpt_slots_)) return true;
  return kv_grow(true) || kv_ram_more();
}

void Qwen4Model::ensure_pages(int end) {
  const int n = (std::min(end + 2 * kSpecMax, max_tokens_) + qw4::kPageTokens - 1) / qw4::kPageTokens;
  const int n0 = int(pt_.size());
  if (n <= n0) return;
  while (pool_.free_pages() < n - n0)
    if (!kv_more()) throw KvFull("qwen4: the KV pool is out of pages");
  for (int i = n0; i < n; i++) pt_.push_back(pool_.alloc());
  // (only entries past the ones queued copies read: a copy still in flight sees its own range unchanged)
  memcpy(pt_host_ + n0, pt_.data() + n0, size_t(n - n0) * sizeof(int));
  Q27_CUDA(cudaMemcpyAsync(pt_d_ + n0, pt_host_ + n0, size_t(n - n0) * sizeof(int), cudaMemcpyHostToDevice, s_));
}

void Qwen4Model::release_pages() {
  for (int p : pt_) pool_.unref(p);
  pt_.clear();
}

}  // namespace q27
