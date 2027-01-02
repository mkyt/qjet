// Where Qwen4's routed experts are: in VRAM or in host RAM (QWEN4_EXPERTS_RAM_GIB), swapped by use, staged through VRAM
// for prefill, and the VRAM they lend to the KV pool and take back (QWEN4_EXPERTS_LEND).
#include "model.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <tuple>

#include "dims.h"
#include "memory.h"
#include "safetensors.h"

namespace q27 {

namespace {

constexpr float kExpertFreq[Qwen4_35B_A3B::kLayers][Qwen4_35B_A3B::kExperts] = {
#include "expert_freq.inc"
};
const char* const kExpertMats[3] = {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"};

}  // namespace

void Qwen4Model::plan_experts(const SafeTensors& f) {
  const char* env = getenv("QWEN4_EXPERTS_RAM_GIB");
  const double gib = env && *env ? atof(env) : 0.0;
  const char* le = getenv("QWEN4_EXPERTS_LEND");
  const double lend = le && *le ? atof(le) : 0.0;
  if (lend > 0) {
    lend_on_ = VmmArea::supported();
    if (!lend_on_) log("qwen4: QWEN4_EXPERTS_LEND needs CUDA virtual memory management, missing here: no lending");
  }
  if (gib <= 0 && !lend_on_) return;
  constexpr int L = M::kLayers, E = M::kExperts;
  std::vector<int64_t> eb(L, 0);  // one expert's bytes (gate + up + down) per layer
  for (int i = 0; i < L; i++)
    for (int m = 0; m < 3; m++) {
      const char* n = kExpertMats[m];
      const TensorInfo& info = f.info("blk." + std::to_string(i) + "." + n);
      Q27_CHECK(info.ggml >= 0 && gg_supported(info.ggml) && info.shape.size() == 3 && info.shape[0] == E,
                std::string(n) + ": expected [256][rows][cols] of a supported GGUF block type");
      ex_eb_[i][m] = gg_tiled_bytes(GgType(info.ggml), info.shape[1], info.shape[2]);
      eb[i] += ex_eb_[i][m];
    }
  std::vector<std::tuple<float, int, int>> order;  // (frequency, layer, expert): the least used first
  for (int i = 0; i < L; i++)
    for (int e = 0; e < E; e++) order.emplace_back(kExpertFreq[i][e], i, e);
  std::sort(order.begin(), order.end());
  const size_t want = size_t(gib * 1073741824.0);
  size_t bytes = 0;
  int n = 0;
  double share = 0;
  ex_ram_.assign(size_t(L) * E, 0);
  for (const auto& [fr, i, e] : order) {
    if (bytes >= want) break;
    ex_ram_[size_t(i) * E + e] = 1, bytes += size_t(eb[i]), n++, share += fr;
  }
  if (bytes) {
    host_ram_check(bytes, "QWEN4_EXPERTS_RAM_GIB");
    Q27_CUDA(cudaHostAlloc(&ex_host_, bytes, cudaHostAllocMapped | cudaHostAllocPortable));
    ex_host_bytes_ = bytes;
  }
  Q27_CUDA(cudaHostAlloc(reinterpret_cast<void**>(&ex_tab_h_), size_t(L) * 3 * E * sizeof(void*), cudaHostAllocDefault));
  memset(ex_tab_h_, 0, size_t(L) * 3 * E * sizeof(void*));
  const char* ad = getenv("QWEN4_EXPERTS_ADAPT");
  ex_home_ = lend_on_ && bytes == 0;  // (lending only: the file's layout, tables only where something is lent)
  ex_adapt_ = !(ad && *ad == '0');
  if (ad && strchr(ad, ':')) {  // every:swaps for both, or the speculative single sequence's then the rest's
    int v[4];
    const int n = sscanf(ad, "%d:%d:%d:%d", &v[0], &v[1], &v[2], &v[3]);
    Q27_CHECK(n == 2 || n == 4, "QWEN4_EXPERTS_ADAPT: 0, 1, every:swaps or every:swaps:every:swaps");
    for (int m = 0; m < 2; m++)
      ex_every_[m] = std::max(1, v[n == 4 ? 2 * m : 0]), ex_max_swaps_[m] = std::max(0, v[n == 4 ? 2 * m + 1 : 1]);
  }
  if (ex_adapt_)
    log("qwen4: experts swapped every %d steps, at most %d at a time (speculative, one sequence); %d, %d (others)",
        ex_every_[0], ex_max_swaps_[0], ex_every_[1], ex_max_swaps_[1]);
  if (ex_adapt_ || ex_home_) {  // (ex_stage_: the swaps' and ex_home_tables' bounce buffer)
    if (ex_adapt_) {
      ex_cnt_ = dalloc_t<uint32_t>(size_t(L) * E);
      Q27_CUDA(cudaMemset(ex_cnt_, 0, size_t(L) * E * 4));
      Q27_CUDA(cudaHostAlloc(reinterpret_cast<void**>(&ex_cnt_h_), size_t(L) * E * 4, cudaHostAllocDefault));
      ex_score_.assign(size_t(L) * E, 0.f);
    }
    int64_t mx = 0;
    for (int i = 0; i < L; i++)
      for (const char* nm : kExpertMats) {
        const TensorInfo& info = f.info("blk." + std::to_string(i) + "." + nm);
        mx = std::max(mx, gg_tiled_bytes(GgType(info.ggml), info.shape[1], info.shape[2]));
      }
    ex_stage_ = static_cast<uint8_t*>(dalloc(size_t(mx)));
    const char* sa = getenv("QWEN4_EXPERTS_SWAP_ASYNC");
    ex_async_ = ex_adapt_ && n > 0 && !lend_on_ && !(sa && *sa == '0');
    if (ex_async_) {  // (a spare slot a layer, as large as one of its experts)
      size_t tot = 0;
      for (int i = 0; i < L; i++)
        for (int m = 0; m < 3; m++) tot += (size_t(ex_eb_[i][m]) + 255) / 256 * 256;
      uint8_t* p = static_cast<uint8_t*>(dalloc(tot));
      ex_pend_.assign(L, ExPend{});
      for (int i = 0; i < L; i++) {
        for (int m = 0; m < 3; m++) ex_pend_[size_t(i)].sp[m] = p, p += (size_t(ex_eb_[i][m]) + 255) / 256 * 256;
        Q27_CUDA(cudaEventCreateWithFlags(&ex_pend_[size_t(i)].ev, cudaEventDisableTiming));
        Q27_CUDA(cudaEventCreateWithFlags(&ex_pend_[size_t(i)].free_ev, cudaEventDisableTiming));
      }
      Q27_CUDA(cudaStreamCreateWithFlags(&sx_, cudaStreamNonBlocking));
      Q27_CUDA(cudaEventCreateWithFlags(&ex_cnt_ev_, cudaEventDisableTiming));
      for (auto* t : {&ex_tabup_h_, &ex_ptabup_h_})
        Q27_CUDA(cudaHostAlloc(reinterpret_cast<void**>(t), size_t(L) * 3 * E * sizeof(void*), cudaHostAllocDefault));
      log("qwen4: experts swapped beside the steps (%.0f MiB of spare slots)", tot / 1048576.0);
    }
  }
  ex_nram_ = n;
  if (n)
    log("qwen4: %d of %d experts (%.2f GiB) in pinned host memory (QWEN4_EXPERTS_RAM_GIB), %.2f%% of the "
        "calibration's assignments",
        n, L * E, bytes / 1073741824.0, 100.0 * share / L);
  if (ex_home_) {
    lend_max_ = size_t(lend * 1073741824.0);
    ex_perm_.assign(size_t(L) * E, 0), ex_orig_.assign(size_t(L) * E, 0);
    for (int i = 0; i < L; i++) {
      std::vector<int> by(E);
      for (int e = 0; e < E; e++) by[size_t(e)] = e;
      std::stable_sort(by.begin(), by.end(), [&](int a, int b) { return kExpertFreq[i][a] > kExpertFreq[i][b]; });
      for (int n = 0; n < E; n++) ex_orig_[size_t(i) * E + n] = by[size_t(n)], ex_perm_[size_t(i) * E + by[size_t(n)]] = n;
      ex_perm_d_.push_back(dalloc_t<int32_t>(E));
      Q27_CUDA(cudaMemcpy(ex_perm_d_.back(), &ex_perm_[size_t(i) * E], E * 4, cudaMemcpyHostToDevice));
    }
    ex_mbase_.assign(size_t(L) * 3, 0);
    size_t off = 0;
    for (int i = 0; i < L; i++)
      for (int m = 0; m < 3; m++) ex_mbase_[size_t(i) * 3 + m] = off, off += (size_t(ex_eb_[i][m]) * E + 255) / 256 * 256;
    ex_va_ = std::make_unique<VmmArea>();
    ex_va_->reserve(off, kExPage);
    ex_va_->resize(off);
    ex_page_mats_.assign(ex_va_->chunks(), {});
    for (int i = 0; i < L; i++)
      for (int e = 0; e < E; e++)
        for (int m = 0; m < 3; m++) {
          const size_t b = ex_mbase_[size_t(i) * 3 + m] + size_t(e) * size_t(ex_eb_[i][m]);
          for (size_t p = b / kExPage; p <= (b + size_t(ex_eb_[i][m]) - 1) / kExPage; p++)
            ex_page_mats_[p].push_back((i * E + e) * 3 + m);
        }
    ex_occ_.resize(size_t(L) * E * 3);
    for (size_t k = 0; k < ex_occ_.size(); k++) ex_occ_[k] = int(k);
    ex_where_ = ex_occ_;
    ex_lnram_.assign(L, 0);
    ex_ltab_.assign(L, 0);
    ex_hfree_.assign(size_t(L) * 3, {});
    log("qwen4: the KV pool may take up to %.2f GiB from the experts (QWEN4_EXPERTS_LEND), in pages of %zu MiB "
        "(the experts in their own layout: no table while nothing is lent)",
        lend, kExPage >> 20);
  } else if (lend_on_) {  // the VRAM experts packed into chunks, the least used first (order: by the calibration)
    lend_max_ = size_t(lend * 1073741824.0);
    std::vector<int> vram;
    for (const auto& [fr, i, e] : order)
      if (!ex_ram_[size_t(i) * E + e]) vram.push_back(i * E + e);
    std::vector<char> placed(vram.size(), 0);
    ex_vslot_.assign(size_t(L) * E, 0);
    ex_chunk_items_.assign(1, {});
    size_t off = 0, waste = 0;
    for (size_t next = 0; next < vram.size();) {
      bool put = false;  // (first fit among the next unplaced ones: the layers' expert sizes differ)
      for (size_t j = next, seen = 0; j < vram.size() && seen < 256; j++) {
        if (placed[j]) continue;
        seen++;
        const size_t b = size_t(eb[vram[j] / E]);
        if (off + b > kExChunk) continue;
        ex_vslot_[vram[j]] = (ex_chunk_items_.size() - 1) * kExChunk + off;
        ex_chunk_items_.back().push_back(vram[j]);
        off += b, placed[j] = 1, put = true;
        break;
      }
      if (!put) waste += kExChunk - off, off = 0, ex_chunk_items_.emplace_back();
      while (next < vram.size() && placed[next]) next++;
    }
    ex_va_ = std::make_unique<VmmArea>();
    ex_va_->reserve(ex_chunk_items_.size() * kExChunk, kExChunk);
    for (size_t k = 0; k < ex_chunk_items_.size(); k++) ex_va_->map(k);
    ex_hfree_.assign(size_t(L) * 3, {});
    log("qwen4: the KV pool may take up to %.2f GiB from the experts (QWEN4_EXPERTS_LEND); %zu experts in VRAM in "
        "%zu chunks of %zu MiB (%.0f MiB unused at the chunks' ends)",
        lend, vram.size(), ex_chunk_items_.size(), kExChunk >> 20, waste / 1048576.0);
  }
}

bool Qwen4Model::load_experts(const SafeTensors& f, int i, Layer& L) {
  constexpr int E = M::kExperts;
  if (ex_ram_.empty() || i >= M::kLayers) return false;
  const uint8_t* ram = &ex_ram_[size_t(i) * E];
  const int nram = int(std::count(ram, ram + E, uint8_t(1)));
  if (nram == 0 && !lend_on_) return false;
  LinearGg* const ls[3] = {&L.gate_e, &L.up_e, &L.down_e};
  std::vector<const uint8_t*> tab(3 * E);
  if (ex_hbase_.empty()) ex_hbase_.assign(M::kLayers, nullptr), ex_hlen_.assign(M::kLayers, 0);
  if (nram) ex_hbase_[i] = ex_host_ + ex_host_used_;  // (the layer's experts in RAM follow one another from here)
  int64_t moff = 0;  // (lending: matrix m's offset in an expert's slot)
  for (int m = 0; m < 3; m++) {
    const std::string name = "blk." + std::to_string(i) + "." + kExpertMats[m];
    const TensorInfo& info = f.info(name);
    const int64_t rows = info.shape[0] * info.shape[1], cols = info.shape[2];
    LinearGg& l = *ls[m];
    l.type = GgType(info.ggml), l.out = int(rows), l.in = int(cols);
    Q27_CHECK(rows % (16 * E) == 0 && cols % 256 == 0, name + ": rows per expert a multiple of 16, columns of 256");
    const int64_t eb = gg_tiled_bytes(l.type, rows / E, cols);
    Q27_CHECK(eb * E == gg_tiled_bytes(l.type, rows, cols), name + ": experts not contiguous when tiled");
    ex_eb_[i][m] = eb;
    if (ex_scratch_bytes_ < size_t(eb * E)) {
      if (ex_scratch_) Q27_CUDA(cudaFree(ex_scratch_));
      ex_scratch_bytes_ = size_t(eb * E);
      Q27_CUDA(cudaMalloc(&ex_scratch_, ex_scratch_bytes_));
    }
    tile_rows(f, name, rows, cols, info.row_bytes, l.type, rows, ex_scratch_);  // (synchronized)
    if (ex_home_) {  // (the whole tensor at its place; the table points into it for when the layer reads it)
      uint8_t* home = ex_va_->base() + ex_mbase_[size_t(i) * 3 + m];
      for (int e = 0; e < E; e++)  // (expert e at its new number's place)
        Q27_CUDA(cudaMemcpyAsync(home + int64_t(ex_perm_[size_t(i) * E + e]) * eb, ex_scratch_ + int64_t(e) * eb,
                                 size_t(eb), cudaMemcpyDeviceToDevice, s_));
      Q27_CUDA(cudaStreamSynchronize(s_));
      l.w = home;
      for (int e = 0; e < E; e++) tab[size_t(m) * E + e] = home + int64_t(e) * eb;
      continue;
    }
    dtag(kPoolWeights, "routed experts");
    uint8_t* dev = lend_on_ ? nullptr : static_cast<uint8_t*>(dalloc(size_t(E - nram) * size_t(eb)));
    dtag(kPoolWeights, "main model");
    l.w = lend_on_ ? ex_va_->base() : dev;
    int j = 0;
    for (int e = 0; e < E; e++) {
      const uint8_t* src = ex_scratch_ + int64_t(e) * eb;
      if (ram[e]) {
        Q27_CHECK(ex_host_used_ + size_t(eb) <= ex_host_bytes_, "qwen4: the experts' host memory");
        uint8_t* dst = ex_host_ + ex_host_used_;
        ex_host_used_ += size_t(eb);
        Q27_CUDA(cudaMemcpy(dst, src, size_t(eb), cudaMemcpyDeviceToHost));
        void* dp = nullptr;
        Q27_CUDA(cudaHostGetDevicePointer(&dp, dst, 0));
        tab[size_t(m) * E + e] = static_cast<const uint8_t*>(dp);
      } else {
        uint8_t* dst = lend_on_ ? ex_va_->base() + ex_vslot_[size_t(i) * E + e] + moff : dev + int64_t(j++) * eb;
        Q27_CUDA(cudaMemcpy(dst, src, size_t(eb), cudaMemcpyDeviceToDevice));
        tab[size_t(m) * E + e] = dst;
      }
    }
    moff += eb;
  }
  auto* t = dalloc_t<const uint8_t*>(tab.size());
  Q27_CUDA(cudaMemcpy(t, tab.data(), tab.size() * sizeof(tab[0]), cudaMemcpyHostToDevice));
  memcpy(ex_tab_h_ + size_t(i) * 3 * E, tab.data(), tab.size() * sizeof(tab[0]));
  if (nram) ex_hlen_[i] = size_t(ex_host_ + ex_host_used_ - ex_hbase_[i]);
  L.etab = t;
  return true;
}

// After the layers: the staging buffers of the layers with experts in RAM and their pointer tables.
void Qwen4Model::ex_stage_init() {
  if (ex_host_) {
    if (const char* st = getenv("QWEN4_EXPERTS_STAGE"); st && *st) ex_stage_min_ = atoi(st);
    ex_stage_on_ = ex_stage_min_ != 0;
  }
  if (ex_stage_on_) {
    size_t mx = 0;
    ex_k_.assign(M::kLayers, -1);
    for (int i = 0; i < M::kLayers; i++)
      if (ex_hbase_[i]) ex_k_[i] = int(ex_order_.size()), ex_order_.push_back(i), mx = std::max(mx, ex_hlen_[i]);
    size_t sum = 0;
    for (int i : ex_order_) sum += ex_hlen_[i];
    if (ex_stage_min_ < 0) ex_stage_min_ = std::max(64, int(8.0 * sum / ex_order_.size() / 1048576.0));
    dtag(kPoolAct, "expert staging (QWEN4_EXPERTS_STAGE)");
    if (lend_on_) {
      const size_t half = (mx + 255) / 256 * 256;
      ex_sva_ = std::make_unique<VmmArea>();
      ex_sva_->reserve(2 * half, size_t(2) << 20);
      ex_sva_->resize(2 * half);
      ex_sbuf_[0] = ex_sva_->base(), ex_sbuf_[1] = ex_sva_->base() + half;
    } else {
      for (auto& b : ex_sbuf_) b = static_cast<uint8_t*>(dalloc(mx));
    }
    ex_ptab_.assign(M::kLayers, nullptr);
    for (int i : ex_order_) {
      ex_ptab_[i] = dalloc_t<const uint8_t*>(size_t(3) * M::kExperts);
      ex_ptab_upload(i);
    }
    dtag(kPoolWeights, "main model");
    Q27_CUDA(cudaStreamSynchronize(s_));
    Q27_CUDA(cudaStreamCreateWithFlags(&sc_, cudaStreamNonBlocking));
    for (int j = 0; j < 2; j++) {
      Q27_CUDA(cudaEventCreateWithFlags(&ev_copied_[j], cudaEventDisableTiming));
      Q27_CUDA(cudaEventCreateWithFlags(&ev_used_[j], cudaEventDisableTiming));
      Q27_CUDA(cudaEventRecord(ev_used_[j], s_));
    }
    log("qwen4: forwards of %d+ tokens stage the experts in RAM of %zu layers through 2 x %.0f MiB of VRAM",
        ex_stage_min_, ex_order_.size(), mx / 1048576.0);
  }
}

void Qwen4Model::ex_ptab_upload(int i) {
  constexpr int E = M::kExperts;
  static thread_local std::vector<const uint8_t*> pt;  // (pageable: the copy is synchronous with the host)
  pt.assign(ex_tab_h_ + size_t(i) * 3 * E, ex_tab_h_ + size_t(i + 1) * 3 * E);
  uint8_t* buf = ex_sbuf_[ex_k_[i] % 2];
  for (auto& p : pt)
    if (p >= ex_hbase_[i] && p < ex_hbase_[i] + ex_hlen_[i]) p = buf + (p - ex_hbase_[i]);
  Q27_CUDA(cudaMemcpyAsync(const_cast<const uint8_t**>(ex_ptab_[i]), pt.data(), pt.size() * sizeof(void*),
                           cudaMemcpyHostToDevice, s_));
  Q27_CUDA(cudaStreamSynchronize(s_));
}

void Qwen4Model::ex_stage_issue(int k) {
  const int i = ex_order_[k], b = k % 2;
  Q27_CUDA(cudaStreamWaitEvent(sc_, ev_used_[b], 0));  // (the layer that used the buffer before is done with it)
  Q27_CUDA(cudaMemcpyAsync(ex_sbuf_[b], ex_hbase_[i], ex_hlen_[i], cudaMemcpyHostToDevice, sc_));
  Q27_CUDA(cudaEventRecord(ev_copied_[b], sc_));
  ex_staged_ = k;
}

void Qwen4Model::ex_table_upload(int i) {
  constexpr size_t n = size_t(3) * M::kExperts;
  const uint8_t** t = ex_tabup_h_ + size_t(i) * n;
  std::copy(ex_tab_h_ + size_t(i) * n, ex_tab_h_ + size_t(i + 1) * n, t);
  Q27_CUDA(cudaMemcpyAsync(const_cast<const uint8_t**>(layers_[i].etab), t, n * sizeof(void*), cudaMemcpyHostToDevice,
                           s_));
  if (ex_stage_on_ && ex_k_[i] >= 0) {  // (as ex_ptab_upload: the experts in RAM at their staging buffer offsets)
    const uint8_t** pt = ex_ptabup_h_ + size_t(i) * n;
    uint8_t* buf = ex_sbuf_[ex_k_[i] % 2];
    for (size_t k = 0; k < n; k++)
      pt[k] = t[k] >= ex_hbase_[i] && t[k] < ex_hbase_[i] + ex_hlen_[i] ? buf + (t[k] - ex_hbase_[i]) : t[k];
    Q27_CUDA(
        cudaMemcpyAsync(const_cast<const uint8_t**>(ex_ptab_[i]), pt, n * sizeof(void*), cudaMemcpyHostToDevice, s_));
  }
}

void Qwen4Model::ex_count_issue() {
  constexpr size_t n = size_t(M::kLayers) * M::kExperts;
  if (!ex_adapt_ || !ex_nram_ || ex_cnt_pending_) return;
  Q27_CUDA(cudaMemcpyAsync(ex_cnt_h_, ex_cnt_, n * 4, cudaMemcpyDeviceToHost, s_));
  Q27_CUDA(cudaMemsetAsync(ex_cnt_, 0, n * 4, s_));
  Q27_CUDA(cudaEventRecord(ex_cnt_ev_, s_));
  ex_cnt_pending_ = true;
}

void Qwen4Model::ex_async_progress() {
  constexpr int E = M::kExperts;
  for (int i = 0; i < M::kLayers; i++) {
    ExPend& p = ex_pend_[size_t(i)];
    if (!p.phase) continue;
    const cudaError_t q = cudaEventQuery(p.ev);
    if (q == cudaErrorNotReady) continue;
    Q27_CUDA(q);
    const uint8_t** tab = ex_tab_h_ + size_t(i) * 3 * E;
    if (p.phase == 1) {  // (the hot expert is in the spare slot: the steps read it there; its host memory is free)
      for (int m = 0; m < 3; m++) tab[m * E + p.hot] = p.sp[m];
      ex_ram_[size_t(i) * E + p.hot] = 0;
      ex_table_upload(i);
      Q27_CUDA(cudaEventRecord(p.free_ev, s_));  // (the steps before no longer read the hot one's host memory)
      Q27_CUDA(cudaStreamWaitEvent(sx_, p.free_ev, 0));
      for (int m = 0; m < 3; m++)
        Q27_CUDA(cudaMemcpyAsync(const_cast<uint8_t*>(p.rh[m]), p.vc[m], size_t(ex_eb_[i][m]), cudaMemcpyDefault, sx_));
      Q27_CUDA(cudaEventRecord(p.ev, sx_));
      p.phase = 2;
    } else {  // (the cold expert is in host memory: the steps read it there; its VRAM is the next spare)
      for (int m = 0; m < 3; m++) tab[m * E + p.cold] = p.rh[m], p.sp[m] = const_cast<uint8_t*>(p.vc[m]);
      ex_ram_[size_t(i) * E + p.cold] = 1;
      ex_table_upload(i);
      Q27_CUDA(cudaEventRecord(p.free_ev, s_));
      p.free_rec = true, p.phase = 0, ex_swaps_++;
    }
  }
}

void Qwen4Model::ex_async_finish() {
  for (int k = 0; k < 2; k++) {
    Q27_CUDA(cudaStreamSynchronize(sx_));
    ex_async_progress();
  }
  Q27_CUDA(cudaStreamSynchronize(s_));
}

void Qwen4Model::ex_adapt(int mode) {
  constexpr int L = M::kLayers, E = M::kExperts;
  ex_step_nram_ = -1;
  if (!ex_adapt_ || !ex_nram_) return;
  if (ex_async_) ex_async_progress();
  if (++ex_tick_ % ex_every_[mode]) return;
  if (ex_cnt_pending_) {  // (copied by ex_count_issue; the swaps beside the steps keep no pinned copy in flight)
    Q27_CUDA(cudaEventSynchronize(ex_cnt_ev_));
    ex_cnt_pending_ = false;
  } else {
    Q27_CUDA(cudaMemcpyAsync(ex_cnt_h_, ex_cnt_, size_t(L) * E * 4, cudaMemcpyDeviceToHost, s_));
    Q27_CUDA(cudaMemsetAsync(ex_cnt_, 0, size_t(L) * E * 4, s_));
    Q27_CUDA(cudaStreamSynchronize(s_));  // (and every earlier copy of a round: the mirror may change)
  }
  if (ex_home_) return ex_home_adapt(mode);
  struct Swap {
    float gain;
    int layer, hot, cold;
  };
  std::vector<Swap> cand;
  ex_step_nram_ = 0;
  for (int i = 0; i < L; i++) {
    if (!layers_[i].etab) continue;
    float* sc = &ex_score_[size_t(i) * E];
    const uint8_t* ram = &ex_ram_[size_t(i) * E];
    const uint32_t* c = ex_cnt_h_ + size_t(i) * E;
    const bool busy = ex_async_ && ex_pend_[size_t(i)].phase;  // (counted, no new swap)
    int hot = -1, cold = -1;
    for (int e = 0; e < E; e++) {
      ex_seen_ += c[e];
      if (ram[e]) ex_seen_ram_ += c[e], ex_step_nram_ += c[e] > 0;
      sc[e] = sc[e] * kAdaptDecay + float(c[e]);
      if (ram[e] && (hot < 0 || sc[e] > sc[hot])) hot = e;
      if (!ram[e] && (cold < 0 || sc[e] < sc[cold])) cold = e;
    }
    // (a margin, so two experts of about the same use do not swap back and forth)
    if (!busy && hot >= 0 && cold >= 0 && sc[hot] >= 2.f && sc[hot] > 1.5f * sc[cold] + 1.f)
      cand.push_back({sc[hot] - sc[cold], i, hot, cold});
  }
  std::sort(cand.begin(), cand.end(), [](const Swap& a, const Swap& b) { return a.gain > b.gain; });
  if (int(cand.size()) > ex_max_swaps_[mode]) cand.resize(size_t(ex_max_swaps_[mode]));
  for (const Swap& w : cand) {
    const uint8_t** tab = ex_tab_h_ + size_t(w.layer) * 3 * E;
    if (ex_async_) {  // (phase 1: the hot expert into the spare slot)
      ExPend& p = ex_pend_[size_t(w.layer)];
      if (p.free_rec) Q27_CUDA(cudaStreamWaitEvent(sx_, p.free_ev, 0));
      for (int m = 0; m < 3; m++) {
        p.rh[m] = tab[m * E + w.hot], p.vc[m] = tab[m * E + w.cold];
        Q27_CUDA(cudaMemcpyAsync(p.sp[m], p.rh[m], size_t(ex_eb_[w.layer][m]), cudaMemcpyDefault, sx_));
      }
      Q27_CUDA(cudaEventRecord(p.ev, sx_));
      p.phase = 1, p.hot = w.hot, p.cold = w.cold;
      continue;
    }
    for (int m = 0; m < 3; m++) {
      const size_t eb = size_t(ex_eb_[w.layer][m]);
      uint8_t* v = const_cast<uint8_t*>(tab[m * E + w.cold]);  // VRAM
      uint8_t* r = const_cast<uint8_t*>(tab[m * E + w.hot]);   // mapped host memory
      Q27_CUDA(cudaMemcpyAsync(ex_stage_, v, eb, cudaMemcpyDeviceToDevice, s_));
      Q27_CUDA(cudaMemcpyAsync(v, r, eb, cudaMemcpyDefault, s_));
      Q27_CUDA(cudaMemcpyAsync(r, ex_stage_, eb, cudaMemcpyDefault, s_));
      tab[m * E + w.hot] = v, tab[m * E + w.cold] = r;
    }
    ex_ram_[size_t(w.layer) * E + w.hot] = 0, ex_ram_[size_t(w.layer) * E + w.cold] = 1;
    if (lend_on_) {  // (the hot expert now has the cold one's slot)
      auto& items = ex_chunk_items_[size_t(tab[w.hot] - ex_va_->base()) / kExChunk];
      *std::find(items.begin(), items.end(), w.layer * E + w.cold) = w.layer * E + w.hot;
    }
    Q27_CUDA(cudaMemcpyAsync(const_cast<const uint8_t**>(layers_[w.layer].etab), tab, size_t(3) * E * sizeof(void*),
                             cudaMemcpyHostToDevice, s_));
    if (ex_stage_on_ && ex_k_[w.layer] >= 0) ex_ptab_upload(w.layer);
    ex_swaps_++;
  }
}

float Qwen4Model::ex_key(int id) const {
  const float f = kExpertFreq[id / M::kExperts][ex_orig_.empty() ? id % M::kExperts : ex_orig_[size_t(id)]];
  return (ex_score_.empty() ? 0.f : ex_score_[size_t(id)]) + 1000.f * f;
}

void Qwen4Model::ex_tab_upload(int i) {
  constexpr int E = M::kExperts;
  Q27_CUDA(cudaMemcpyAsync(const_cast<const uint8_t**>(layers_[i].etab), ex_tab_h_ + size_t(i) * 3 * E,
                           size_t(3) * E * sizeof(void*), cudaMemcpyHostToDevice, s_));
  if (ex_stage_on_ && ex_k_[i] >= 0) ex_ptab_upload(i);  // (synchronizes)
  Q27_CUDA(cudaStreamSynchronize(s_));
}

uint8_t* Qwen4Model::ex_host_place(int i, int m) {
  auto& fl = ex_hfree_[size_t(i) * 3 + m];
  if (!fl.empty()) {
    uint8_t* p = fl.back();
    fl.pop_back();
    return p;
  }
  const size_t b = size_t(ex_eb_[i][m]);
  if (ex_hextra_.empty() || ex_hextra_used_ + b > kExChunk) {
    uint8_t* c = nullptr;
    Q27_CUDA(cudaHostAlloc(reinterpret_cast<void**>(&c), kExChunk, cudaHostAllocMapped | cudaHostAllocPortable));
    ex_hextra_.push_back(c);
    ex_hextra_used_ = 0;
  }
  uint8_t* p = ex_hextra_.back() + ex_hextra_used_;
  ex_hextra_used_ += b;
  return p;
}

bool Qwen4Model::ex_stage_lend() {
  if (!ex_sva_ || ex_stage_lent_) return false;
  Q27_CUDA(cudaDeviceSynchronize());  // (no copy into the buffers in flight)
  const size_t b = ex_sva_->mapped_bytes();
  ex_sva_->resize(0);
  ex_stage_lent_ = true, ex_staged_ = -1;
  log("qwen4: the prefill staging buffers (%.0f MiB) lent to the KV pool", b / 1048576.0);
  return true;
}

void Qwen4Model::ex_stage_reclaim() {
  if (!ex_stage_lent_) return;
  const size_t want = ex_sva_->chunks() * ex_sva_->chunk();
  size_t fr = 0, tot = 0;
  Q27_CUDA(cudaMemGetInfo(&fr, &tot));
  if (fr < want + vram_keep_) return;
  ex_sva_->resize(want);
  ex_stage_lent_ = false;
  log("qwen4: the prefill staging buffers (%.0f MiB) back from the KV pool", want / 1048576.0);
}

uint8_t* Qwen4Model::ex_home(int slot) const {
  const int i = slot / 3 / M::kExperts, e = slot / 3 % M::kExperts, m = slot % 3;
  return ex_va_->base() + ex_mbase_[size_t(i) * 3 + m] + size_t(e) * size_t(ex_eb_[i][m]);
}

bool Qwen4Model::ex_home_tables() {
  constexpr int E = M::kExperts;
  bool changed = false;
  for (int i = 0; i < M::kLayers; i++) {
    const bool want = ex_lnram_[size_t(i)] > 0;
    if (!want && ex_ltab_[size_t(i)]) {  // every matrix of the layer in a slot: each back into its own (cycles)
      bool moved = false;
      for (int m = 0; m < 3; m++) {
        const size_t eb = size_t(ex_eb_[i][m]);
        for (int e = 0; e < E; e++) {
          const int s = (i * E + e) * 3 + m;
          while (ex_occ_[size_t(s)] != s) {  // (the occupant x of s goes home to slot x, x's occupant comes to s)
            const int x = ex_occ_[size_t(s)], y = ex_occ_[size_t(x)];
            Q27_CUDA(cudaMemcpyAsync(ex_stage_, ex_home(x), eb, cudaMemcpyDeviceToDevice, s_));
            Q27_CUDA(cudaMemcpyAsync(ex_home(x), ex_home(s), eb, cudaMemcpyDeviceToDevice, s_));
            Q27_CUDA(cudaMemcpyAsync(ex_home(s), ex_stage_, eb, cudaMemcpyDeviceToDevice, s_));
            ex_occ_[size_t(x)] = x, ex_where_[size_t(x)] = x, ex_occ_[size_t(s)] = y, ex_where_[size_t(y)] = s;
            moved = true;
          }
        }
        for (int e = 0; e < E; e++) ex_tab_h_[size_t(i) * 3 * E + size_t(m) * E + e] = ex_home((i * E + e) * 3 + m);
      }
      if (moved) ex_tab_upload(i);  // (synchronizes)
    }
    if (ex_ltab_[size_t(i)] != char(want)) ex_ltab_[size_t(i)] = char(want), changed = true;
  }
  return changed;
}

bool Qwen4Model::ex_home_lend() {
  constexpr int E = M::kExperts;
  const size_t want = kExChunk / kExPage;
  if (ex_lent_ + kExChunk > lend_max_) return false;
  std::vector<std::pair<float, int>> cand;  // mapped pages by the use of their occupants
  for (size_t p = 0; p < ex_page_mats_.size(); p++) {
    if (!ex_va_->mapped(p)) continue;
    float s = 0;
    for (int slot : ex_page_mats_[p])
      if (ex_occ_[size_t(slot)] >= 0) s += ex_key(ex_occ_[size_t(slot)] / 3);
    cand.emplace_back(s, int(p));
  }
  if (cand.size() < want) return false;
  std::partial_sort(cand.begin(), cand.begin() + ptrdiff_t(want), cand.end());
  try {  // (the occupants of the pages, about a chunk and their ends, and the end of the last host chunk)
    host_ram_check(3 * kExChunk, "QWEN4_EXPERTS_LEND");
  } catch (const std::exception& e) {
    log("qwen4: no expert lent to the KV: %s", e.what());
    return false;
  }
  Q27_CUDA(cudaDeviceSynchronize());  // (no work in flight reads the pages)
  const bool first = ex_nram_ == 0;
  std::vector<char> touched(M::kLayers, 0);
  for (size_t k = 0; k < want; k++)
    for (int slot : ex_page_mats_[size_t(cand[k].second)]) {
      const int mat = ex_occ_[size_t(slot)];
      if (mat < 0) continue;
      const int i = mat / 3 / E, e = mat / 3 % E, m = mat % 3;
      uint8_t* h = ex_host_place(i, m);  // (mapped pinned memory: the same address on both sides, UVA)
      Q27_CUDA(cudaMemcpy(h, ex_home(slot), size_t(ex_eb_[i][m]), cudaMemcpyDeviceToHost));
      ex_tab_h_[size_t(i) * 3 * E + size_t(m) * E + e] = h;
      ex_occ_[size_t(slot)] = -1, ex_where_[size_t(mat)] = -1, touched[size_t(i)] = 1;
      ex_lnram_[size_t(i)]++, ex_nram_++;
    }
  for (int i = 0; i < M::kLayers; i++)
    if (touched[size_t(i)]) ex_tab_upload(i);
  for (size_t k = 0; k < want; k++) ex_va_->unmap(size_t(cand[k].second));
  if (first && ex_cnt_) Q27_CUDA(cudaMemset(ex_cnt_, 0, size_t(M::kLayers) * E * 4));
  if (ex_home_tables() || first) graphs_drop();  // (a layer reads its table now; the steps count the routing)
  ex_lent_ += want * kExPage, ex_lends_++;
  return true;
}

bool Qwen4Model::ex_home_reclaim() {
  constexpr int E = M::kExperts;
  std::vector<std::pair<float, int>> cand;  // unmapped pages, those whose owners are in host memory and used first
  for (size_t p = 0; p < ex_page_mats_.size(); p++) {
    if (ex_va_->mapped(p)) continue;
    float s = 0;
    for (int slot : ex_page_mats_[p])
      if (ex_where_[size_t(slot)] < 0) s -= ex_key(slot / 3);
    cand.emplace_back(s, int(p));
  }
  if (cand.empty()) return false;
  size_t fr = 0, tot = 0;
  Q27_CUDA(cudaMemGetInfo(&fr, &tot));
  const size_t n = std::min(cand.size(), std::min(kExChunk, fr > vram_keep_ ? fr - vram_keep_ : 0) / kExPage);
  if (!n) return false;
  std::partial_sort(cand.begin(), cand.begin() + ptrdiff_t(n), cand.end());
  Q27_CUDA(cudaDeviceSynchronize());
  for (size_t k = 0; k < n; k++) ex_va_->map(size_t(cand[k].second));
  std::vector<char> touched(M::kLayers, 0);
  for (size_t k = 0; k < n; k++)
    for (int slot : ex_page_mats_[size_t(cand[k].second)]) {
      if (ex_occ_[size_t(slot)] >= 0) continue;
      const int i = slot / 3 / E, m = slot % 3;
      const size_t b = size_t(ex_home(slot) - ex_va_->base()), eb = size_t(ex_eb_[i][m]);
      bool all = true;  // (every page the slot spans is mapped)
      for (size_t p = b / kExPage; p <= (b + eb - 1) / kExPage && all; p++) all = ex_va_->mapped(p);
      if (!all) continue;
      int mat = ex_where_[size_t(slot)] < 0 ? slot : -1;  // the owner, else the tensor's hottest in host memory
      for (int e = 0; e < E && mat != slot; e++) {
        const int c = (i * E + e) * 3 + m;
        if (ex_where_[size_t(c)] < 0 && (mat < 0 || ex_key(c / 3) > ex_key(mat / 3))) mat = c;
      }
      if (mat < 0) continue;
      const int e = mat / 3 % E;
      const uint8_t*& t = ex_tab_h_[size_t(i) * 3 * E + size_t(m) * E + e];
      uint8_t* h = const_cast<uint8_t*>(t);
      Q27_CUDA(cudaMemcpy(ex_home(slot), h, eb, cudaMemcpyDefault));
      ex_hfree_[size_t(i) * 3 + m].push_back(h);
      t = ex_home(slot);
      ex_occ_[size_t(slot)] = mat, ex_where_[size_t(mat)] = slot, touched[size_t(i)] = 1;
      ex_lnram_[size_t(i)]--, ex_nram_--;
    }
  for (int i = 0; i < M::kLayers; i++)
    if (touched[size_t(i)]) ex_tab_upload(i);
  if (ex_home_tables() || !ex_nram_) graphs_drop();  // (a layer reads its experts directly again; no counting)
  ex_lent_ -= n * kExPage, ex_reclaims_++;
  return true;
}

void Qwen4Model::ex_home_adapt(int mode) {
  constexpr int L = M::kLayers, E = M::kExperts;
  struct Swap {
    float gain;
    int hot, cold;  // matrices: in host memory, in a slot
  };
  std::vector<Swap> cand;
  for (int i = 0; i < L; i++) {
    float* sc = &ex_score_[size_t(i) * E];
    const uint32_t* c = ex_cnt_h_ + size_t(i) * E;
    for (int e = 0; e < E; e++) {
      ex_seen_ += c[e];
      int r = 0;
      for (int m = 0; m < 3; m++) r += ex_where_[size_t((i * E + e) * 3 + m)] < 0;
      ex_seen_ram_ += c[e] * r / 3;
      sc[e] = sc[e] * kAdaptDecay + float(c[e]);
    }
    if (!ex_lnram_[size_t(i)]) continue;
    for (int m = 0; m < 3; m++) {
      int hot = -1, cold = -1;
      for (int e = 0; e < E; e++) {
        const bool ram = ex_where_[size_t((i * E + e) * 3 + m)] < 0;
        if (ram && (hot < 0 || sc[e] > sc[hot])) hot = e;
        if (!ram && (cold < 0 || sc[e] < sc[cold])) cold = e;
      }
      if (hot >= 0 && cold >= 0 && sc[hot] >= 2.f && sc[hot] > 1.5f * sc[cold] + 1.f)
        cand.push_back({sc[hot] - sc[cold], (i * E + hot) * 3 + m, (i * E + cold) * 3 + m});
    }
  }
  std::sort(cand.begin(), cand.end(), [](const Swap& a, const Swap& b) { return a.gain > b.gain; });
  if (int(cand.size()) > 3 * ex_max_swaps_[mode]) cand.resize(size_t(3 * ex_max_swaps_[mode]));  // (3 a expert)
  std::vector<char> touched(L, 0);
  for (const Swap& w : cand) {
    const int i = w.hot / 3 / E, m = w.hot % 3, slot = ex_where_[size_t(w.cold)];
    const size_t eb = size_t(ex_eb_[i][m]);
    const uint8_t** tab = ex_tab_h_ + size_t(i) * 3 * E + size_t(m) * E;
    uint8_t* v = ex_home(slot);
    uint8_t* r = const_cast<uint8_t*>(tab[w.hot / 3 % E]);  // mapped host memory
    Q27_CUDA(cudaMemcpyAsync(ex_stage_, v, eb, cudaMemcpyDeviceToDevice, s_));
    Q27_CUDA(cudaMemcpyAsync(v, r, eb, cudaMemcpyDefault, s_));
    Q27_CUDA(cudaMemcpyAsync(r, ex_stage_, eb, cudaMemcpyDefault, s_));
    tab[w.hot / 3 % E] = v, tab[w.cold / 3 % E] = r;
    ex_occ_[size_t(slot)] = w.hot, ex_where_[size_t(w.hot)] = slot, ex_where_[size_t(w.cold)] = -1;
    touched[size_t(i)] = 1, ex_swaps_++;
  }
  for (int i = 0; i < L; i++)
    if (touched[size_t(i)])
      Q27_CUDA(cudaMemcpyAsync(const_cast<const uint8_t**>(layers_[i].etab), ex_tab_h_ + size_t(i) * 3 * E,
                               size_t(3) * E * sizeof(void*), cudaMemcpyHostToDevice, s_));
}

bool Qwen4Model::ex_lend_chunk() {
  constexpr int E = M::kExperts;
  if (ex_home_) return lend_on_ && ex_home_lend();
  if (!lend_on_ || ex_lent_ + kExChunk > lend_max_) return false;
  int best = -1;
  float bk = 0;
  for (size_t k = 0; k < ex_chunk_items_.size(); k++) {
    if (!ex_va_->mapped(k) || ex_chunk_items_[k].empty()) continue;
    float s = 0;
    for (int id : ex_chunk_items_[k]) s += ex_key(id);
    if (best < 0 || s < bk) best = int(k), bk = s;
  }
  if (best < 0) return false;
  try {  // (at most two more host chunks: the experts of one chunk, and the end of the last one)
    host_ram_check(2 * kExChunk, "QWEN4_EXPERTS_LEND");
  } catch (const std::exception& e) {
    log("qwen4: no expert lent to the KV: %s", e.what());
    return false;
  }
  Q27_CUDA(cudaDeviceSynchronize());  // (no work in flight reads the chunk)
  if (ex_cnt_ && !ex_nram_) {  // (the first expert in RAM: the graphs now count the routing)
    Q27_CUDA(cudaMemset(ex_cnt_, 0, size_t(M::kLayers) * E * 4));
    graphs_drop();
  }
  std::vector<char> touched(M::kLayers, 0);
  for (int id : ex_chunk_items_[size_t(best)]) {
    const int i = id / E, e = id % E;
    const uint8_t** tab = ex_tab_h_ + size_t(i) * 3 * E;
    for (int m = 0; m < 3; m++) {
      uint8_t* h = ex_host_place(i, m);
      Q27_CUDA(cudaMemcpy(h, tab[m * E + e], size_t(ex_eb_[i][m]), cudaMemcpyDeviceToHost));
      void* dp = nullptr;
      Q27_CUDA(cudaHostGetDevicePointer(&dp, h, 0));
      tab[m * E + e] = static_cast<const uint8_t*>(dp);
    }
    ex_ram_[size_t(id)] = 1, touched[size_t(i)] = 1, ex_nram_++;
  }
  ex_chunk_items_[size_t(best)].clear();
  for (int i = 0; i < M::kLayers; i++)
    if (touched[size_t(i)]) ex_tab_upload(i);
  ex_va_->unmap(size_t(best));
  ex_lent_ += kExChunk, ex_lends_++;
  return true;
}

bool Qwen4Model::ex_reclaim_chunk() {
  constexpr int E = M::kExperts;
  if (ex_home_) return ex_home_reclaim();
  int k = -1;
  for (size_t c = 0; c < ex_chunk_items_.size() && k < 0; c++)
    if (!ex_va_->mapped(c)) k = int(c);
  if (k < 0) return false;
  size_t fr = 0, tot = 0;
  Q27_CUDA(cudaMemGetInfo(&fr, &tot));
  if (fr < kExChunk + vram_keep_) return false;
  std::vector<std::pair<float, int>> cand;  // the experts in RAM, the most used first
  for (int id = 0; id < M::kLayers * E; id++)
    if (ex_ram_[size_t(id)]) cand.emplace_back(-ex_key(id), id);
  std::sort(cand.begin(), cand.end());
  Q27_CUDA(cudaDeviceSynchronize());
  ex_va_->map(size_t(k));
  std::vector<char> touched(M::kLayers, 0);
  size_t off = 0;
  for (const auto& [nk, id] : cand) {
    const int i = id / E, e = id % E;
    const size_t sb = size_t(ex_eb_[i][0] + ex_eb_[i][1] + ex_eb_[i][2]);
    if (off + sb > kExChunk) continue;
    uint8_t* slot = ex_va_->base() + size_t(k) * kExChunk + off;
    off += sb;
    const uint8_t** tab = ex_tab_h_ + size_t(i) * 3 * E;
    size_t mo = 0;
    for (int m = 0; m < 3; m++) {
      uint8_t* h = const_cast<uint8_t*>(tab[m * E + e]);
      Q27_CUDA(cudaMemcpy(slot + mo, h, size_t(ex_eb_[i][m]), cudaMemcpyDefault));
      ex_hfree_[size_t(i) * 3 + m].push_back(h);
      tab[m * E + e] = slot + mo;
      mo += size_t(ex_eb_[i][m]);
    }
    ex_ram_[size_t(id)] = 0, touched[size_t(i)] = 1, ex_nram_--;
    ex_chunk_items_[size_t(k)].push_back(id);
  }
  for (int i = 0; i < M::kLayers; i++)
    if (touched[size_t(i)]) ex_tab_upload(i);
  if (!ex_nram_) graphs_drop();  // (none in RAM any more: no counting)
  ex_lent_ -= kExChunk, ex_reclaims_++;
  return true;
}

void Qwen4Model::route_stats_dump() {
  if (!rstat_) return;
  Q27_CUDA(cudaStreamSynchronize(s_));
  const size_t nc = size_t(2) * M::kLayers * M::kExperts, nu = size_t(M::kLayers) * (batch_rows_ + 1) * 2;
  std::vector<uint32_t> c(nc);
  std::vector<unsigned long long> u(nu);
  Q27_CUDA(cudaMemcpy(c.data(), rstat_, nc * 4, cudaMemcpyDeviceToHost));
  Q27_CUDA(cudaMemcpy(u.data(), runi_, nu * 8, cudaMemcpyDeviceToHost));
  if (std::all_of(c.begin(), c.end(), [](uint32_t v) { return v == 0; })) return;
  if (!ex_orig_.empty()) {  // (counted by the new numbers: back to the original ones)
    std::vector<uint32_t> o(c.size());
    for (size_t k = 0; k < c.size(); k++) {
      const size_t li = k / M::kExperts % M::kLayers;
      o[(k / M::kExperts) * M::kExperts + size_t(ex_orig_[li * M::kExperts + k % M::kExperts])] = c[k];
    }
    c.swap(o);
  }
  std::ofstream o(rstat_path_, std::ios::app);
  o << "{\"counts\":[";
  for (size_t i = 0; i < nc; i++) o << (i ? "," : "") << c[i];
  o << "],\"union\":[";
  for (size_t i = 0; i < nu; i++) o << (i ? "," : "") << u[i];
  o << "]}\n";
  Q27_CUDA(cudaMemset(rstat_, 0, nc * 4));
  Q27_CUDA(cudaMemset(runi_, 0, nu * 8));
}

}  // namespace q27
