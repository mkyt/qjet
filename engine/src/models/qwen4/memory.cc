// The device and host buffers of the Qwen4 runner: the fixed ones, then the context's in what is left; what they take.
#include "model.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <numeric>

#include "dims.h"
#include "kernels.h"
#include "memory.h"

namespace q27 {

template <class Mt>
size_t gdn_chunk_ws_bytes(int T);

// The buffers that do not depend on max_tokens first, then the context's (KV, the indexer's keys, the selection's
// work area) in what is left: max_tokens is lowered to fit with MAX_TOKENS_FIT=1, else a context that does not fit
// fails (beyond the free memory WSL2 / WDDM would move memory to system RAM without an error).
void Qwen4Model::alloc_buffers() {
  const int C = chunk_;
  dtag(kPoolAct, "work buffers");
  st_.resize(M::kLayers);
  int gl = 0;
  for (int i = 0; i < M::kLayers; i++)
    if (!M::is_attn(i)) st_[i].gi = gl++;
  if (const char* e = getenv("QWEN4_BATCH_ROWS"); e && *e) {
    int requested = kMaxBatchRows;
    if (std::strcmp(e, "auto") == 0) {
      const char* batch = getenv("QWEN4_BATCH_MTP");
      auto_mtp_ = mtp_ && (!batch || atoi(batch) != 0);
      if (auto_mtp_) requested = std::max(kMaxBatchRows, nlanes_ * (qw4::MtpWidth::kMaxDepth + 1));
    } else {
      char* end = nullptr;
      const long value = std::strtol(e, &end, 10);
      Q27_CHECK(!*end && value >= 64 && value <= 128, "QWEN4_BATCH_ROWS must be auto or 64..128");
      requested = int(value);
    }
    const int usable = std::min({requested, C, nlanes_ * kLaneSlot});
    batch_rows_ = std::max(kMaxBatchRows, usable);
    log("qwen4: batched verification up to %d rows%s", usable, auto_mtp_ ? " (adaptive MTP)" : "");
  }
  if (mtp_) {
    const int R = std::max(C, int(kSpecMax));
    mtp_hin_ = dalloc_t<float>(size_t(R) * kHD);
    mtp_hv_ = dalloc_t<float>(size_t(kSpecMax) * kHD);
    const int packed = nlanes_ > 1 ? batch_rows_ : 1;
    mtp_hprev_ = dalloc_t<float>(size_t(packed) * kHD);
    mtp_tok_d_ = dalloc_t<int32_t>(R);
    mtp_chain_d_ = dalloc_t<int32_t>(packed);
    mtp_out_d_ = dalloc_t<int32_t>(std::max(packed, int(kSpecMax)));
    mtp_pos_d_ = dalloc_t<int>(nlanes_);
  }
  // A batched step has at most kLaneSlot rows per lane. Single steps can use kSpecMax.
  vrows_ = std::min(batch_rows_, int(kSpecMax) * nlanes_);
  const int GL = M::kGdnLayers, V = vrows_;
  dtag(kPoolState, "GDN and n-gram state");
  for (int c = 0; c < 2; c++) {
    conv_all_[c] = dalloc_t<float>(GL * kConvSt);
    ssm_all_[c] = dalloc_t<uint8_t>(GL * ssm_layer_bytes());
    ple_hist_[c] = dalloc_t<float>(size_t(kHD) * M::kPleHist);
    ple_prev_[c] = dalloc_t<int32_t>(2);
  }
  vraw_ = dalloc_t<float>(size_t(GL) * V * M::kConvDim);
  vq_ = dalloc_t<float>(size_t(GL) * V * M::kKHeads * M::kKDim);
  const int vcopies = nlanes_ > 1 ? 2 : 1;
  for (int b = 0; b < vcopies; b++) {
    vk_[b] = dalloc_t<float>(size_t(GL) * V * M::kKHeads * M::kKDim);
    vv_[b] = dalloc_t<float>(size_t(GL) * V * M::kVHeads * M::kVDim);
    vg_[b] = dalloc_t<float>(size_t(GL) * V * M::kVHeads);
    vb_[b] = dalloc_t<float>(size_t(GL) * V * M::kVHeads);
  }
  if (vcopies == 1) vk_[1] = vk_[0], vv_[1] = vv_[0], vg_[1] = vg_[0], vb_[1] = vb_[0];
  dtag(kPoolAct, "draft buffers");
  if (dflash_) df_alloc();
  dtag(kPoolAct, "work buffers");
  pos_d_ = dalloc_t<int>(1);
  pos_last_d_ = dalloc_t<int>(1);
  zeros_ = dalloc_t<int32_t>(batch_rows_);
  Q27_CUDA(cudaMemset(zeros_, 0, batch_rows_ * 4));
  io_ids_ = std::max(C, int(kSpecMax));
  Q27_CUDA(cudaHostAlloc(&h_io_, (size_t(io_ids_) + 2 * kSpecMax * 64 + 2 + kSpecMax) * 4, cudaHostAllocDefault));

  ids_d_ = dalloc_t<int32_t>(C);
  x_ = dalloc_t<float>(size_t(C) * kD);
  h_ = dalloc_t<float>(size_t(C) * kHD);
  h2_ = dalloc_t<float>(kHD);
  rinv_ = dalloc_t<float>(size_t(C) * M::kHc);
  lo_ = dalloc_t<float>(size_t(C) * M::kHcDownPad);
  act_ = dalloc_t<float>(size_t(C) * M::kHcRank);
  gate8_ = dalloc_t<float>(size_t(C) * kHD);
  y_ = dalloc_t<float>(size_t(C) * kD);
  xq_ = dalloc_t<int8_t>(size_t(C) * kHD);
  xds_ = dalloc_t<float2>(size_t(C) * kHD / 32);
  // skinny_gg's split partials: the largest over the projections (64 rows) that split K (one split writes the output
  // directly: the LM head's 248,320 rows, 61 MiB of partials, need none).
  const int shapes[][2] = {{M::kHcDownPad, kHD}, {kHD, M::kHcRank}, {kGdnIn, kD}, {kD, 4096}, {kQkv, kD},
                           {2 * M::kSharedInter, kD}, {kD, 512}, {M::kHcRank, kHD}, {M::kVocab, kD}};
  for (const auto& sh : shapes)
    if (const int sp = gg_splits(sh[0], sh[1]); sp > 1)
      skinny_ws_bytes_ = std::max(skinny_ws_bytes_, size_t(sp) * 64 * sh[0] * 4);
  // (gemm_gg_split: up to an SM count of 128 x 128 fp32 partials, about 10.6 MB on an RTX 5090; it runs unsplit when
  // they do not fit)
  skinny_ws_bytes_ = std::max({skinny_ws_bytes_, size_t(12) << 20, size_t(device_sms()) * 128 * 128 * 4});
  skinny_ws_ = dalloc(skinny_ws_bytes_);

  // The n-gram layer, a GDN, an attention and a MoE sub-layer never run beside each other, and what one leaves to the
  // next is in the buffers above and below: their own buffers share one allocation (each group from its start).
  const size_t A = size_t(C) * M::kExpertsUsed;  // routed assignments
  // (8 K splits: of the indexer's rows; of the few rows whose n-gram projections are not on tensor cores)
  lin_ws_bytes_[1] = size_t(C) * 8 * 288 * 4;
  lin_ws_bytes_[0] = std::max(std::min(lin_ws_bytes_[1], size_t(kTcRows) * 8 * kHD * 4), qw4::moe_router_ws_bytes(64));
  std::vector<std::pair<void**, size_t>> parts;  // a buffer's pointer, its offset
  size_t at = 0, most = 0;
  auto group = [&] { at = 0; };
  auto take = [&](auto*& p, size_t n) {
    parts.push_back({reinterpret_cast<void**>(&p), at});
    at += (n * sizeof(*p) + 255) / 256 * 256, most = std::max(most, at);
  };
  group();  // GDN
  take(qkvz_, size_t(C) * kGdnIn);
  take(gq_, size_t(C) * M::kKHeads * M::kKDim);
  take(gk_, size_t(C) * M::kKHeads * M::kKDim);
  take(gv_, size_t(C) * M::kVHeads * M::kVDim);
  take(gg_, size_t(C) * M::kVHeads);
  take(gbeta_, size_t(C) * M::kVHeads);
  take(go_, size_t(C) * M::kVHeads * M::kVDim);
  take(chunk_ws_, gdn_chunk_ws_bytes<M>(C));
  group();  // attention (with lin_ws_[1], attn_q_ and attn_qs_)
  take(qg_, size_t(C) * kQkv);
  take(qn_, size_t(C) * M::kHeads * M::kHeadDim);
  take(kn_, size_t(C) * M::kKvHeads * M::kHeadDim);
  take(idxk_, size_t(C) * M::kIdxDim);
  take(idxq_, size_t(C) * M::kIdxHeads * M::kIdxDim);
  take(idxqn_, size_t(C) * M::kIdxHeads * M::kIdxDim);
  take(attn_ws_, std::max(qw4::qsa_attention_ws_bytes(C, nlanes_ > 1 ? vrows_ : int(kSpecMax)),
                          qw4::top1_logsoftmax_ws_bytes(kSpecMax)) / 4);
  take(lin_ws_[1], lin_ws_bytes_[1] / 4);
  take(sel_, size_t(C) * M::kSelGroups);
  take(nsel_, size_t(C));
  take(attn_q_, size_t(C) * M::kHeads * M::kHeadDim);
  take(attn_qs_, size_t(C) * M::kHeads * M::kHeadDim / 128);
  group();  // MoE
  take(shg_, size_t(C) * 2 * M::kSharedInter);
  take(eg_, A * M::kExpertInter);
  take(eu_, A * M::kExpertInter);
  take(ey_, A * kD);
  take(exq_, A * kD);
  take(exds_, A * kD / 32);
  take(ehq_, A * M::kExpertInter);
  take(ehds_, A * M::kExpertInter / 32);
  group();  // n-grams (xn_: also the MTP's input, before its sub-layers)
  take(xn_, size_t(C) * kHD);
  take(pquery_, size_t(C) * kHD);
  take(pkeys_, size_t(C) * kHD);
  take(pval_, size_t(C) * kD);
  uint8_t* base = static_cast<uint8_t*>(dalloc(most));
  for (const auto& [p, o] : parts) *p = base + o;
  lin_ws_[0] = static_cast<float*>(dalloc(lin_ws_bytes_[0]));

  if (const char* e = getenv("QWEN4_MOE_FP4_TERMS"); e && *e) {
    moe_fp4_terms_ = atoi(e);
    Q27_CHECK(moe_fp4_terms_ == 1 || moe_fp4_terms_ == 2, "QWEN4_MOE_FP4_TERMS: 1 or 2");
  }
  rlog_ = dalloc_t<float>(size_t(C) * kRouterPad);
  ew_ = dalloc_t<float>(A);
  eids_ = dalloc_t<int32_t>(A);
  emap_ = dalloc_t<int32_t>(A);
  eslot_ = dalloc_t<int32_t>(A);
  if (const char* e = getenv("QWEN4_ROUTE_STATS"); e && *e) {
    rstat_path_ = e;
    const size_t nc = size_t(2) * M::kLayers * M::kExperts, nu = size_t(M::kLayers) * (batch_rows_ + 1) * 2;
    rstat_ = dalloc_t<uint32_t>(nc);
    runi_ = dalloc_t<unsigned long long>(nu);
    Q27_CUDA(cudaMemset(rstat_, 0, nc * 4));
    Q27_CUDA(cudaMemset(runi_, 0, nu * 8));
  }
  sh_ = dalloc_t<float>(size_t(C) * kD);
  ym_ = dalloc_t<float>(kD);
  shq_ = dalloc_t<int8_t>(size_t(batch_rows_) * M::kSharedInter);
  shds_ = dalloc_t<float2>(size_t(batch_rows_) * M::kSharedInter / 32);
  guess_.x = dalloc_t<float>(size_t(kGuessRows) * kD), guess_.q = dalloc_t<int8_t>(size_t(kGuessRows) * kD);
  guess_.ds = dalloc_t<float2>(size_t(kGuessRows) * kD / 32), guess_.lo = dalloc_t<float>(size_t(kGuessRows) * M::kHcDownPad);
  guess_.logits = dalloc_t<float>(size_t(kGuessRows) * kRouterPad), guess_.w = dalloc_t<float>(64);
  guess_.now = dalloc_t<int>(1);
  guess_.ids = dalloc_t<int32_t>(64), guess_.ws = dalloc_t<uint8_t>(qw4::hc_read_ws_bytes(kGuessRows));
  guess_.lin_ws = static_cast<float*>(dalloc(lin_ws_bytes_[0]));
  etiles_ = dalloc_t<int4>(std::max({gg_moe_tiles(int(A), M::kExperts),
                                     gg_moe_fp4_tiles(moe_fp4_terms_, int(A), M::kExperts),
                                     gg_moe_tiles16(batch_rows_ * M::kExpertsUsed, M::kExperts),
                                     gg_moe_vec_tiles(batch_rows_ * M::kExpertsUsed, M::kExperts)}));

  prow_ = dalloc_t<int32_t>(size_t(C) * M::kPleHeads);
  if (!table_path_.empty()) {
    const int n = C * M::kPleHeads;
    ple_io_ = std::make_unique<PleIo>(table_path_, table_offset_, M::kPleRows, int(table_row_bytes_), n, ple_ids_);
    table_ = ple_io_->stage_dev();
    table_bytes_ = ple_io_->host_bytes();
    std::vector<int32_t> iota(static_cast<size_t>(n));
    for (int i = 0; i < n; i++) iota[size_t(i)] = i;
    iota_d_ = dalloc_t<int32_t>(size_t(n));
    Q27_CUDA(cudaMemcpy(iota_d_, iota.data(), size_t(n) * 4, cudaMemcpyHostToDevice));
    ple_seq_d_ = dalloc_t<unsigned>(1);
    Q27_CUDA(cudaMemset(ple_seq_d_, 0, 4));
    log("qwen4: n-gram table read from %s (%s)", table_path_.c_str(), ple_io_->describe().c_str());
  }
  pemb_ = dalloc_t<float>(size_t(C) * kD);
  xbf_ = dalloc_t<bf16>(size_t(C) * kD);
  pkey_ = dalloc_t<float>(size_t(vrows_) * kHD);  // (a verify's: its commit reads them)
  pscore_ = dalloc_t<float>(size_t(C) * M::kHc);
  pkn_ = dalloc_t<float>(size_t(vrows_) * kHD), pvalv_ = dalloc_t<float>(size_t(vrows_) * kD);
  ple_ws_ = static_cast<float*>(dalloc(lin_ws_bytes_[0]));

  logits_ = dalloc_t<float>(size_t(batch_rows_) * M::kVocab);
  top_i_ = dalloc_t<int32_t>(size_t(batch_rows_) * 64);
  top_l_ = dalloc_t<float>(size_t(batch_rows_) * 64);
  spec_out_d_ = dalloc_t<int32_t>(1 + kSpecMax);
  mask_dev_ = dalloc_t<uint32_t>(size_t(kMaskRows) * kMaskWords);
  Q27_CUDA(cudaHostAlloc(&mask_host_, size_t(kMaskRows) * kMaskWords * 4, cudaHostAllocDefault));
  memset(mask_host_, 0xFF, size_t(kMaskRows) * kMaskWords * 4);
  alloc_context();
  counts_d_ = dalloc_t<uint32_t>(M::kVocab);
  Q27_CUDA(cudaMemset(counts_d_, 0, size_t(M::kVocab) * 4));
  bias_ids_d_ = dalloc_t<int32_t>(kMaxBias);
  bias_vals_d_ = dalloc_t<float>(kMaxBias);
  eos_d_ = dalloc_t<int32_t>(2);
  Q27_CUDA(cudaMemcpy(eos_d_, kEos, sizeof kEos, cudaMemcpyHostToDevice));
  lp_d_ = dalloc_t<Logprobs>(1);
  Q27_CUDA(cudaHostAlloc(&lp_h_, sizeof(Logprobs), cudaHostAllocDefault));
  size_t fr = 0, tot = 0;
  Q27_CUDA(cudaMemGetInfo(&fr, &tot));
  static const char* kKvNames[] = {"fp16", "fp8", "nvfp4", "fp8k_nvfp4v"};
  static const char* kIdxNames[] = {"fp32", "bf16", "fp8"};
  log("qwen4: ready, max_tokens %d, KV %s, indexer keys %s, prefill chunk %d, %.2f GiB of VRAM free", max_tokens_,
      kKvNames[int(kv_type_)], kIdxNames[int(idx_type_)], chunk_, fr / 1073741824.0);
  bulk_init();
}

namespace {

// Device bytes of the context of L tokens: per attention layer (and the MTP's) the K / V, the indexer's keys and
// their pooled groups; the selection's work area for chunks of C.
size_t context_bytes(int L, int C, bool mtp, KvType kv, qw4::IdxType it) {
  using M = Qwen4_35B_A3B;
  const size_t layer = size_t(L) * M::kKvHeads * (kv_row_bytes<M>(kv, true) + kv_row_bytes<M>(kv, false)) +
                       size_t(L) * M::kIdxDim * qw4::idx_raw_bytes(it) +
                       size_t(L / M::kGroup) * M::kIdxDim * qw4::idx_pooled_bytes(it);
  return layer * (M::kAttnLayers + (mtp ? 1 : 0)) + qw4::qsa_select_ws_bytes(C, L);
}

}  // namespace

void Qwen4Model::alloc_context() {
  alloc_areas();
  if (ckpt_slots_.max()) kvh_budget_ = kv_ram_budget();
  size_t fr = 0, tot = 0;
  Q27_CUDA(cudaMemGetInfo(&fr, &tot));
  const char* m = getenv("WDDM_MARGIN_GIB");
  // the display driver's margin, and room for the CUDA graphs and the kernels' lazy work areas
  const double margin = (m && *m ? atof(m) : 0.6) + 0.5;
  const size_t avail = fr > size_t(margin * 1073741824.0) ? fr - size_t(margin * 1073741824.0) : 0;
  constexpr size_t P = qw4::kPageTokens;
  const size_t bpp[4] = {P * M::kKvHeads * kv_row_bytes<M>(kv_type_, true), P * M::kKvHeads * kv_row_bytes<M>(kv_type_, false),
                         P * M::kIdxDim * qw4::idx_raw_bytes(idx_type_),
                         P / M::kGroup * M::kIdxDim * qw4::idx_pooled_bytes(idx_type_)};  // (kc, vc, idx_raw, idx_pooled)
  const size_t layers = size_t(M::kAttnLayers + (mtp_ ? 1 : 0));
  const size_t page_bytes = (bpp[0] + bpp[1] + bpp[2] + bpp[3]) * layers;
  const char* kr = getenv("QWEN4_KV_RAM_GIB");
  const double kv_ram = kr && *kr ? atof(kr) : 0.0;
  kv_vmm_ = lend_on_ || (kv_ram > 0 && VmmArea::supported());
  if (kv_ram > 0 && !kv_vmm_)
    log("qwen4: QWEN4_KV_RAM_GIB needs CUDA virtual memory management, missing here: the KV stays in VRAM");
  if (kv_vmm_) {  // the pool starts at what fits (MAX_TOKENS at most), may grow by lending (kv_grow), then into RAM
    constexpr size_t kGran = size_t(2) << 20;
    const size_t ws = qw4::qsa_select_ws_bytes(std::max(chunk_, vrows_), max_tokens_);
    const size_t slack = size_t(4 * layers) * kGran;  // (each array: whole 2 MiB chunks)
    size_t room = avail > ws + slack ? avail - ws - slack : 0;
    int fit = int(room / page_bytes);
    if (kv_ram > 0) {  // (all of it: MAX_TOKENS or more sequences than the VRAM holds)
      size_t u = 1024;  // (a unit of host pages: whole chunks of every array, one host allocation an array)
      for (size_t b : bpp) u = std::lcm(u, kGran / std::gcd(kGran, b));
      kvr_unit_ = int(u);
      const size_t hpage = (bpp[0] + bpp[1] + bpp[2]) * layers, ppage = bpp[3] * layers;
      kvr_cap_ = int(size_t(kv_ram * 1073741824.0) / hpage / u * u);
      // the staging range: QWEN4_KV_STAGE_MIB (default: as many pages as one sequence may have in host memory),
      // whole chunks of the K and V arrays
      size_t su = 1;
      for (int k = 0; k < 2; k++) su = std::lcm(su, kGran / std::gcd(kGran, bpp[k]));
      const char* se = getenv("QWEN4_KV_STAGE_MIB");
      const size_t one = size_t(max_tokens_ + 2 * kSpecMax) / P + 1;  // (the most host pages one sequence has)
      const size_t want = se && *se ? size_t(atof(se) * 1048576.0) / (bpp[0] + bpp[1]) : one;
      kvs_cap_ = int(std::min(size_t(kvr_cap_), (want + su - 1) / su * su));
      if (!kvr_cap_) log("qwen4: QWEN4_KV_RAM_GIB is less than one unit of host pages (%.2f GiB): none", u * hpage / 1073741824.0);
      const size_t take = size_t(kvr_cap_) * ppage + size_t(kvs_cap_) * (bpp[0] + bpp[1]) + slack;  // (pooled, staging)
      room = room > take ? room - take : 0;
      fit = int(room / page_bytes);
    }
    kv_base_pages_ = std::min(fit, max_tokens_ / int(P));
    kv_cap_pages_ = fit + int(lend_max_ / page_bytes);
    if (kvr_cap_) kvr_lo_ = (kv_cap_pages_ + kvr_unit_ - 1) / kvr_unit_ * kvr_unit_, kvs_lo_ = kvr_lo_ + kvr_cap_;
    if ((kv_cap_pages_ + kvr_cap_) * int(P) < max_tokens_) {
      const char* fit_env = getenv("MAX_TOKENS_FIT");
      const int L = (kv_cap_pages_ + kvr_cap_) * int(P) / 1024 * 1024;
      Q27_CHECK(fit_env && *fit_env == '1' && L >= std::max(1024, chunk_),
                "not enough VRAM: a context of " + std::to_string(max_tokens_) + " tokens needs more than the " +
                    std::to_string((kv_cap_pages_ + kvr_cap_) * int(P)) +
                    " the free VRAM, QWEN4_EXPERTS_LEND and QWEN4_KV_RAM_GIB give (MAX_TOKENS_FIT=1 lowers MAX_TOKENS)");
      log("qwen4: max_tokens %d is more than the free VRAM, QWEN4_EXPERTS_LEND and QWEN4_KV_RAM_GIB hold: lowered to "
          "%d (MAX_TOKENS_FIT)", max_tokens_, L);
      max_tokens_ = L;
    }
    Q27_CHECK(kv_base_pages_ >= 1, "not enough VRAM for the KV pool");
    vram_keep_ = size_t((m && *m ? atof(m) : 0.6) * 1073741824.0);
    log("qwen4: KV pool %d pages (%d tokens), growing to %d (%d tokens) with VRAM from the experts, %d (%d tokens, "
        "%.2f GiB) in host RAM, a prefill staging range of %d pages (%.0f MiB)", kv_base_pages_, kv_base_pages_ * int(P),
        kv_cap_pages_, kv_cap_pages_ * int(P), kvr_cap_, kvr_cap_ * int(P),
        double(kvr_cap_) * double((bpp[0] + bpp[1] + bpp[2]) * layers) / 1073741824.0, kvs_cap_,
        double(kvs_cap_) * double(bpp[0] + bpp[1]) / 1048576.0);
  } else if (context_bytes(max_tokens_, chunk_, mtp_, kv_type_, idx_type_) > avail) {
    const char* fit_env = getenv("MAX_TOKENS_FIT");
    const bool fit = fit_env && *fit_env == '1';
    int L = max_tokens_ / 1024 * 1024;
    while (L >= 1024 && context_bytes(L, chunk_, mtp_, kv_type_, idx_type_) > avail) L -= 1024;
    Q27_CHECK(fit && L >= std::max(1024, chunk_),
              "not enough VRAM: a context of " + std::to_string(max_tokens_) + " tokens needs " +
                  std::to_string(context_bytes(max_tokens_, chunk_, mtp_, kv_type_, idx_type_) >> 20) + " MiB, " +
                  std::to_string(avail >> 20) + " MiB are free (MAX_TOKENS_FIT=1 lowers MAX_TOKENS)");
    log("qwen4: max_tokens %d does not fit the free VRAM: lowered to %d (MAX_TOKENS_FIT)", max_tokens_, L);
    max_tokens_ = L;
  }
  const int L = max_tokens_;  // (a multiple of kPageTokens)
  pool_pages_ = kv_vmm_ ? kv_base_pages_ : L / qw4::kPageTokens;
  const size_t cells = size_t(pool_pages_) * qw4::kPageTokens;
  VmmArea* stage_owner[2] = {nullptr, nullptr};  // (the first layer's K and V arrays own the staging memory)
  auto arr = [&](size_t per_page, size_t bytes, int kind) -> void* {  // kind: 0 K, 1 V, 2 raw, 3 pooled keys
    if (!kv_vmm_) return dalloc(bytes);
    auto a = std::make_unique<VmmArea>();
    a->reserve(size_t(kv_pages_total()) * per_page, size_t(2) << 20);
    a->resize(size_t(pool_pages_) * per_page, kvr_cap_ ? size_t(kvr_lo_) * per_page : SIZE_MAX);
    const size_t c = a->chunk();
    if (kvr_cap_ && kind == 3)  // (the pooled keys of the host pages: VRAM, all at load)
      for (size_t i = size_t(kvr_lo_) * per_page / c; i < size_t(kvs_lo_) * per_page / c; i++) a->map(i);
    if (kvs_cap_ && kind < 2) {  // No staging range when QWEN4_KV_STAGE_MIB=0.
      const size_t i = size_t(kvs_lo_) * per_page / c;
      if (!stage_owner[kind]) a->map(i, false, size_t(kvs_cap_) * per_page / c), stage_owner[kind] = a.get();
      else a->alias(i, *stage_owner[kind], i);
    }
    const bool host = kind < 3;
    kv_va_.push_back(std::move(a));
    kv_bpp_.push_back(per_page);
    kv_host_.push_back(host);
    return kv_va_.back()->base();
  };
  dtag(kPoolKv, "K / V and indexer keys");
  auto alloc_state = [&](State& S) {
    S.kc = static_cast<uint8_t*>(arr(bpp[0], cells * M::kKvHeads * kv_row_bytes<M>(kv_type_, true), 0));
    S.vc = static_cast<uint8_t*>(arr(bpp[1], cells * M::kKvHeads * kv_row_bytes<M>(kv_type_, false), 1));
    S.idx_raw = arr(bpp[2], cells * M::kIdxDim * qw4::idx_raw_bytes(idx_type_), 2);
    S.idx_pooled = arr(bpp[3], cells / M::kGroup * M::kIdxDim * qw4::idx_pooled_bytes(idx_type_), 3);
  };
  for (int i = 0; i < M::kLayers; i++)
    if (M::is_attn(i)) alloc_state(st_[i]);
  if (mtp_) alloc_state(mtp_st_);
  dtag(kPoolAct, "work buffers");
  sel_ws_ = static_cast<float*>(dalloc(qw4::qsa_select_ws_bytes(std::max(chunk_, vrows_), L)));
  const int tab = L / qw4::kPageTokens;
  pt_d_ = dalloc_t<int>(tab);
  Q27_CUDA(cudaHostAlloc(&pt_host_, size_t(tab) * sizeof(int), cudaHostAllocDefault));
  host_allocs_.push_back(pt_host_);
  if (kvr_cap_) {
    pt_stage_d_ = dalloc_t<int>(tab);
    Q27_CUDA(cudaHostAlloc(&pt_stage_h_, size_t(tab) * sizeof(int), cudaHostAllocDefault));
    host_allocs_.push_back(pt_stage_h_);
    kvs_hits_d_ = dalloc_t<int>(tab);
    Q27_CUDA(cudaHostAlloc(&kvs_hits_h_, size_t(tab) * sizeof(int), cudaHostAllocDefault));
    host_allocs_.push_back(kvs_hits_h_);
  }
  free_pages_.clear();
  for (int p = 0; p < pool_pages_; p++) free_pages_.insert(free_pages_.end(), p);
  kvh_page_bytes_ = page_bytes;
  page_refs_.assign(kv_vmm_ ? kv_pages_total() : pool_pages_, 0);
  pt_.clear();
}

void Qwen4Model::cache_stats(int64_t* out) const {
  // lookups, hits, prompt tokens, cached tokens, saved, evicted, checkpoints, free KV pages, pages only checkpoints
  // hold, pool pages, KV pages of a parking area, state slots (the paged KV pool, 64 tokens a page); then
  // (QJET_KV_RAM_GIB) checkpoint pages in host RAM, checkpoints moved there, brought back; then (QWEN4_EXPERTS_LEND)
  // the pages the pool has now, the MiB of experts and of prefill staging buffers lent to it. With lending the pool's
  // pages and the free ones count the pages it can still grow by (QWEN4_KV_RAM_GIB: and the host pages, which the
  // pages it has now include once mapped).
  const int64_t grow = kv_vmm_ ? kv_cap_pages_ - pool_pages_ + kvr_cap_ - kvr_pages_ : 0;
  const CacheStats& st = ckpts_.stats;
  const int64_t v[18] = {st.lookups, st.hits, st.prompt_tokens, st.cached_tokens, st.saved, st.evicted, ckpt_count(), int64_t(free_pages_.size()) + grow, ckpt_pages(),
                         pool_pages_ + kvr_pages_ + grow, 0,
                         ckpt_slots_.size(),
                         int64_t(kvh_chunks_.size()) * kKvhChunk - int64_t(kvh_free_.size()), kvh_moved_, kvh_back_,
                         pool_pages_ + kvr_pages_, int64_t(ex_lent_ >> 20),
                         ex_stage_lent_ ? int64_t((ex_sva_->chunks() * ex_sva_->chunk()) >> 20) : 0};
  memcpy(out, v, sizeof v);
}

std::string Qwen4Model::memory_report() const {
  // The pools as the 27B reports them (weights, kv, state, activations on the device; host pools), so the stats UI
  // breaks the KV pool down the same way. With QWEN4_EXPERTS_LEND the routed experts are those in VRAM with nothing
  // lent and the KV pool the chunks mapped now (the stats UI follows both with cache_stats' pool_mapped_pages and
  // experts_lent_mib); "kvpage" is one KV page's bytes.
  std::vector<std::map<std::string, size_t>> dev(dmem_, dmem_ + kPools);
  if (ex_va_) dev[kPoolWeights]["routed experts"] += ex_va_->mapped_bytes() + ex_lent_;
  size_t kv = 0;
  for (const auto& a : kv_va_) kv += a->mapped_bytes();
  if (kv) dev[kPoolKv]["K / V and indexer keys"] += kv;
  if (ex_sva_) dev[kPoolAct]["expert staging (QWEN4_EXPERTS_STAGE)"] += ex_sva_->chunks() * ex_sva_->chunk();
  static const char* kNames[kPools] = {"weights", "kv", "state", "activations"};
  std::string r;
  auto pool = [&](const char* name, bool host, const std::vector<std::pair<std::string, size_t>>& items) {
    size_t sum = 0;
    for (const auto& it : items) sum += it.second;
    r += std::string("pool\t") + name + "\t" + (host ? "1" : "0") + "\t" + std::to_string(sum) + "\n";
    for (const auto& [what, bytes] : items)
      if (bytes) r += std::string("item\t") + name + "\t" + what + "\t" + std::to_string(bytes) + "\n";
  };
  for (int p = 0; p < kPools; p++) pool(kNames[p], false, {dev[p].begin(), dev[p].end()});
  size_t hextra = ex_hextra_.size() * kExChunk;
  pool("host weights", true,
       {{ple_io_ ? "n-gram rows read from the file (pinned)" : "n-gram table (pinned)", table_bytes_},
        {"experts in host RAM (pinned)", ex_host_bytes_ + hextra}});
  pool("state cache", true, {{"prefix cache checkpoints (STATE_HOST_CACHE)", size_t(ckpt_slots_.max()) * area_bytes_}});
  size_t kvr = 0;
  for (const auto& a : kv_va_) kvr += a->host_bytes();
  if (kvh_budget_ || kvr)
    pool("KV in host RAM", true, {{"checkpoint KV pages (QJET_KV_RAM_GIB)", kvh_budget_},
                                  {"QSA K / V pages (QWEN4_KV_RAM_GIB)", kvr}});
  r += "slots\t" + std::to_string(ckpt_slots_.max()) + "\t" + std::to_string(area_bytes_) + "\n";
  r += "kvpage\t" + std::to_string(kvh_page_bytes_) + "\n";
  return r;
}

void Qwen4Model::device_memory(int64_t* out) const {
  size_t fr = 0, tot = 0;
  Q27_CUDA(cudaMemGetInfo(&fr, &tot));
  const char* m = getenv("WDDM_MARGIN_GIB");
  const double budget = double(free_at_start_) - (m && *m ? atof(m) : 0.6) * 1073741824.0;
  out[0] = int64_t(fr), out[1] = int64_t(tot), out[2] = int64_t(free_at_start_), out[3] = int64_t(std::max(0.0, budget));
}

size_t Qwen4Model::vmm_bytes() const {
  size_t b = (ex_va_ ? ex_va_->mapped_bytes() : 0) + (ex_sva_ ? ex_sva_->mapped_bytes() : 0);
  for (const auto& a : kv_va_) b += a->mapped_bytes();
  return b;
}

}  // namespace q27
