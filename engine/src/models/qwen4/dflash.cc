// DFlash 2 drafting of the Qwen4 runner (model.h, Qwen4Model::dflash_draft): RadixArk's Qwen4-35B-A3B-Dflash2. Its layers
// are src/drafter's (Draft::backbone); here is what is Qwen4's own: the context (from the target's taps, BF16 projections
// rounded to Q8_0 at load, beside the verify on a second stream), the embedding and the candidates from the target's GGUF
// head (over a window of the vocabulary), the greedy walk with its confidences, and the draft launched behind a step.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

#include "fs.h"
#include "model.h"
#include "safetensors.h"
#include "spec.h"  // (topk_rows)

namespace q27 {

namespace {

using M = Qwen4_35B_A3B;
using DF = Qwen4DFlash2;
constexpr int kD = M::kHidden;

float bf16_bits_to_f32(uint16_t h) {
  const uint32_t u = uint32_t(h) << 16;
  float f;
  memcpy(&f, &u, 4);
  return f;
}

// BF16 rows [rows][cols] -> GGUF Q8_0 blocks (an f16 scale max|x| / 127 and 32 int8 values each), as llama.cpp rounds.
std::vector<uint8_t> to_q8_0(const std::vector<uint16_t>& v, int64_t rows, int64_t cols) {
  const int64_t nb = cols / 32;
  std::vector<uint8_t> out(size_t(rows * nb * 34));
  for (int64_t r = 0; r < rows; r++)
    for (int64_t b = 0; b < nb; b++) {
      float x[32], amax = 0.f;
      for (int j = 0; j < 32; j++) {
        x[j] = bf16_bits_to_f32(v[size_t(r * cols + b * 32 + j)]);
        amax = std::max(amax, std::fabs(x[j]));
      }
      const float d = amax / 127.f, id = d > 0.f ? 1.f / d : 0.f;
      uint8_t* o = out.data() + (r * nb + b) * 34;
      const __half h = __float2half(d);
      memcpy(o, &h, 2);
      for (int j = 0; j < 32; j++) o[2 + j] = uint8_t(int8_t(std::lrintf(x[j] * id)));
    }
  return out;
}

}  // namespace

void Qwen4Model::load_dflash(const std::string& dir) {
  SafeTensors f(dir);
  const Json& c = f.config();
  Q27_CHECK(c.has("architectures") && c["architectures"][0].as_str() == "DFlash2DraftModel" && c.has("dflash_config"),
            dir + ": not a DFlash2DraftModel");
  // The layers and the selector's matrices (and the check of the dimensions): src/drafter.
  const int dl = std::min(nlanes_, kDfLanes);
  draft_ = std::make_unique<Draft>(dir, draft_w_, draft_a_, draft_h_, DF::kBlock, dl, false);
  draft_w_.commit_at(dalloc(draft_w_.size()));
  dtag(kPoolAct, "draft buffers");
  draft_a_.commit_at(dalloc(draft_a_.size()));
  draft_->bind();
  draft_->load(s_);
  draft_->reset(s_);
  // (the skinny products' partials behind their counters, which must be zero before every call and are after it)
  draft_ws_bytes_ = size_t(dl > 2 ? 12 : 6) << 20;
  draft_ws_ = dalloc(draft_ws_bytes_);
  Q27_CUDA(cudaMemset(draft_ws_, 0, draft_ws_bytes_));
  dtag(kPoolWeights, "draft model");

  // What makes its context, Q8_0.
  auto info = [&](const std::string& n, int64_t rows, int64_t cols) -> const TensorInfo& {
    const TensorInfo& t = f.info(n);
    Q27_CHECK(t.dtype == "BF16" && t.numel() == rows * cols, n + ": expected BF16 of the expected size");
    return t;
  };
  // BF16 tensors stacked along the rows (host)
  auto host_cat = [&](const std::vector<std::string>& names, int64_t cols, int64_t& rows) {
    std::vector<std::pair<std::string, int64_t>> parts;
    rows = 0;
    for (const auto& n : names) {
      const int64_t r = f.info(n).numel() / cols;
      info(n, r, cols);
      parts.push_back({n, r});
      rows += r;
    }
    std::vector<uint16_t> v(size_t(rows * cols));
    int64_t at = 0;
    for (const auto& [n, r] : parts) {
      f.read(n, v.data() + at * cols);
      at += r;
    }
    return v;
  };
  auto q8_cat = [&](const std::vector<std::string>& names, int64_t cols, LinearGg& l) {
    int64_t rows = 0;
    const std::vector<uint16_t> v = host_cat(names, cols, rows);
    const std::vector<uint8_t> q = to_q8_0(v, rows, cols);
    tile_host(q.data(), rows, cols, cols / 32 * 34, GgType::kQ8_0, l);
  };
  auto f32 = [&](const std::string& n, int64_t count) -> const float* {
    info(n, count, 1);
    std::vector<uint16_t> h(count);
    f.read(n, h.data());
    std::vector<float> v(count);
    for (int64_t i = 0; i < count; i++) v[i] = bf16_bits_to_f32(h[i]);
    float* p = dalloc_t<float>(count);
    Q27_CUDA(cudaMemcpy(p, v.data(), count * 4, cudaMemcpyHostToDevice));
    return p;
  };
  q8_cat({"fc.weight"}, DF::kCtxIn, df_fc_);
  df_hnorm_ = f32("hidden_norm.weight", kD);
  std::vector<std::string> ctx_kv;
  for (int l = 0; l < DF::kLayers; l++) {
    const std::string p = "layers." + std::to_string(l) + ".";
    df_k_norm_[l] = f32(p + "self_attn.k_norm.weight", DF::kHeadDim);
    info(p + "self_attn.k_proj.weight", DF::kKvHeads * DF::kHeadDim, kD);
    info(p + "self_attn.v_proj.weight", DF::kKvHeads * DF::kHeadDim, kD);
    ctx_kv.push_back(p + "self_attn.k_proj.weight");
    ctx_kv.push_back(p + "self_attn.v_proj.weight");
  }
  q8_cat(ctx_kv, kD, df_ctx_kv_);  // the context rows' k | v of every layer in one product
  std::fill(std::begin(df_tap_), std::end(df_tap_), -1);
  for (int i = 0; i < DF::kTargets; i++) df_tap_[DF::kTargetLayers[i] + 1] = i;
  f.drop_cache_all();
  dflash_ = true;
  log("qwen4: DFlash 2 drafter loaded from %s", dir.c_str());
}

void Qwen4Model::df_alloc() {
  df_rows_ = std::max(int(kSpecMax), std::min(chunk_, DF::kWindow + kSnapTail));
  const size_t ring_bytes = size_t(DF::kLayers) * DF::kRing * DF::kKvHeads * DF::kHeadDim * sizeof(bf16);
  df_ring_k_ = dalloc(ring_bytes);
  df_ring_v_ = dalloc(ring_bytes);
  Q27_CUDA(cudaMemset(df_ring_k_, 0, ring_bytes));
  Q27_CUDA(cudaMemset(df_ring_v_, 0, ring_bytes));
  df_taps_ = dalloc_t<float>(size_t(df_rows_) * DF::kCtxIn);
  df_ctx_ = dalloc_t<float>(size_t(df_rows_) * kD);
  df_kv_ = dalloc_t<float>(size_t(df_rows_) * DF::kLayers * DF::kKv);
  df_xq_ = dalloc_t<int8_t>(size_t(df_rows_) * DF::kCtxIn);
  df_xds_ = dalloc_t<float2>(size_t(df_rows_) * DF::kCtxIn / 32);
  // (the block buffers: one block per lane of a batched step, nlanes_)
  const int B = DF::kBlock * nlanes_, ND = DF::kDraft * nlanes_;
  df_ids_ = dalloc_t<int32_t>(B);
  const std::vector<int32_t> mask(B, DF::kMaskId);
  Q27_CUDA(cudaMemcpy(df_ids_, mask.data(), B * 4, cudaMemcpyHostToDevice));
  df_lids_ = dalloc_t<int32_t>(B);
  df_hn_ = dalloc_t<float>(size_t(ND) * kD);
  df_hp_ = dalloc_t<float>(ND * DF::kSelRank);
  df_cv_ = dalloc_t<float>(ND * DF::kSelK);
  df_ci_ = dalloc_t<int32_t>(ND * DF::kSelK);
  df_lat_ = dalloc_t<float>(size_t(nlanes_) * DF::kDraft * DF::kSelK * DF::kSelK);
  df_out_ = dalloc_t<int32_t>(ND);
  df_conf_ = dalloc_t<float>(ND);
  Q27_CUDA(cudaHostAlloc(&df_conf_h_, DF::kDraft * sizeof(float), cudaHostAllocDefault));
  host_allocs_.push_back(df_conf_h_);
  Q27_CUDA(cudaHostAlloc(&chain_h_, sizeof(ChainOut), cudaHostAllocMapped));
  *chain_h_ = ChainOut{};
  Q27_CUDA(cudaHostGetDevicePointer(&chain_d_, chain_h_, 0));
  host_allocs_.push_back(chain_h_);
  Q27_CUDA(cudaEventCreateWithFlags(&ev_chain_, cudaEventDisableTiming));
}

void Qwen4Model::df_mm(const LinearGg& l, const float* x, int64_t ld, int T, float* y, cudaStream_t st) {
  cudaStream_t stream = st ? st : s_;
  quant_q8_1(x, ld, T, l.in, df_xq_, df_xds_, stream);
  mm(l, df_xq_, df_xds_, T, y, stream);
}

// Layer i's attention input x_ (its last df_rows_ rows) -> context feature df_tap_[i] of those rows.
void Qwen4Model::df_tap(int i, int T) {
  const int n = std::min(T, df_rows_);
  Q27_CUDA(cudaMemcpy2DAsync(df_taps_ + size_t(df_tap_[i]) * kD, size_t(DF::kCtxIn) * 4, x_ + size_t(T - n) * kD,
                             size_t(kD) * 4, size_t(kD) * 4, n, cudaMemcpyDeviceToDevice, s_));
}

void Qwen4Model::df_ctx_proj(int n, cudaStream_t st) {
  if (n <= 0) return;
  cudaStream_t stream = st ? st : s_;
  df_mm(df_fc_, df_taps_, DF::kCtxIn, n, df_ctx_, stream);
  qw4::df_rms_rows(df_ctx_, kD, n, kD, df_hnorm_, DF::kEps, df_ctx_, stream);
  df_mm(df_ctx_kv_, df_ctx_, kD, n, df_kv_, stream);
}

void Qwen4Model::df_ctx_store(int r0, int n, int back) {
  if (n <= 0) return;
  constexpr int KV = DF::kLayers * DF::kKv;
  const size_t ring_bytes = size_t(DF::kRing) * DF::kKvHeads * DF::kHeadDim * sizeof(bf16);
  for (int l = 0; l < DF::kLayers; l++)
    qw4::df_ctx_store(df_kv_ + size_t(r0) * KV + l * DF::kKv, KV, df_k_norm_[l], pos_d_, -back - n, n,
                      static_cast<char*>(df_ring_k_) + l * ring_bytes, static_cast<char*>(df_ring_v_) + l * ring_bytes, s_);
}

// n rows of df_taps_ from row r0 on, at positions *pos_d_ - back - n .. *pos_d_ - back - 1: fc, hidden_norm, every
// layer's k / v, the keys' norm and RoPE, into the rings.
void Qwen4Model::df_ctx(int n, int r0, int back) {
  if (n <= 0) return;
  df_mm(df_fc_, df_taps_ + size_t(lrow_ + r0) * DF::kCtxIn, DF::kCtxIn, n, df_ctx_);  // (a lane: its rows)
  qw4::df_rms_rows(df_ctx_, kD, n, kD, df_hnorm_, DF::kEps, df_ctx_, s_);
  df_mm(df_ctx_kv_, df_ctx_, kD, n, df_kv_);
  df_ctx_store(0, n, back);
}

// The head's 16 best of each of the R normed rows (q8_1 in xq_ / xds_) -> df_cv_ / df_ci_.
void Qwen4Model::df_candidates(int R) {
  const LinearGg head = dv_head();
  if (head_hi_.hi && gg_splits(head.out, kD) == 1) {  // (a window below ~43K ids: multiplied whole)
    head_topk(head.w, head_bits_from(head_hi_, -dv_lead(), kD), R, head.out, kD, xq_, xds_, DF::kSelK, logits_, head_ws_,
              df_cv_, df_ci_, s_, kDvRough);
  } else {
    mm(head, R, logits_);
    topk_rows(logits_, R, head.out, DF::kSelK, df_cv_, df_ci_, s_);
  }
}

// The block [anchor (from h_io_), mask x 7] at *pos_d_ .. through the drafter, the candidates and the walk -> df_out_.
void Qwen4Model::df_draft_body(bool chained) {
  constexpr int ND = DF::kDraft;
  if (!chained) Q27_CUDA(cudaMemcpyAsync(df_ids_, h_io_, 4, cudaMemcpyHostToDevice, s_));
  qw4::gg_rows(embed_type_, embed_, embed_row_bytes_, df_ids_, DF::kBlock, kD, draft_->x_rows(), s_);
  DraftLanes dl;
  dl.n = 1, dl.pos = pos_d_, dl.lr = LaneRows::one(DF::kBlock);
  dl.ring_k[0] = static_cast<const bf16*>(df_ring_k_), dl.ring_v[0] = static_cast<const bf16*>(df_ring_v_);
  draft_->backbone(dl, true, draft_ws_, draft_ws_bytes_, s_);
  // the selector's projection with the head's q8_1, the lm_head's top 16 and the walk
  qw4::df_proj_quant(draft_->out_rows(), draft_->selector_projection(), ND, df_hp_, xq_, xds_, s_);
  df_candidates(ND);
  // (logits: the walk is the same as on log-probs)
  qw4::df_select(df_cv_, df_ci_, df_hp_, draft_->predecessor_codebook(), draft_->successor_codebook(), df_ids_, df_lat_,
                 df_out_, s_, ND, dv_lead(), df_conf_);
}

// The blocks of the lanes_ (all DFlash 2, n of them), block z in rows B z ..: the anchor from lane z's h_io_, its ring
// and position from dfdesc_d_ -> df_out_ + nd z. A block is its first nd + 1 rows only (the anchor and the
// nd masks whose drafts are verified): the drafter is causal (attention, the convolutions' previous row), so they are
// the same as a whole block's (QWEN4_DF_TRIM=0: whole blocks). The layers take as many lanes at a time as the drafter's
// buffers hold; the head's and the selector's products all of them.
int Qwen4Model::df_draft_lanes_body(int nd) {
  const int ND = std::clamp(nd, 1, DF::kDraft);
  static const bool trim = [] {
    const char* e = getenv("QWEN4_DF_TRIM");
    return !(e && atoi(e) == 0);
  }();
  const int B = trim ? ND + 1 : DF::kBlock, KD = B - 1;  // (rows after the anchor: the first ND are used)
  const int n = int(lanes_.size());
  const int pass = std::min(draft_->lanes(), std::max(DF::kBlock, batch_row_budget(draft_->lanes())) / B);
  Q27_CUDA(cudaMemcpyAsync(lane_anc_d_, lane_anc_h_, size_t(n) * 4, cudaMemcpyHostToDevice, s_));
  qw4::df_lanes_ids(lane_anc_d_, n, B, DF::kMaskId, df_lids_, s_);
  for (int z0 = 0; z0 < n; z0 += pass) {
    const int m = std::min(pass, n - z0);
    qw4::gg_rows(embed_type_, embed_, embed_row_bytes_, df_lids_ + z0 * B, m * B, kD, draft_->x_rows(), s_);
    DraftLanes dl;
    int rows[q27::kMaxLanes];
    std::fill(rows, rows + m, B);
    dl.n = m, dl.pos = dfdesc_d_->pos + z0, dl.lr.set(m, rows);
    dl.ring_k_dev = dfdesc_d_->rk + z0, dl.ring_v_dev = dfdesc_d_->rv + z0;
    draft_->backbone(dl, true, draft_ws_, draft_ws_bytes_, s_);
    if (m < n || KD > ND)  // (else read where they are)
      Q27_CUDA(cudaMemcpy2DAsync(df_hn_ + size_t(z0) * ND * kD, size_t(ND) * kD * 4, draft_->out_rows(), size_t(KD) * kD * 4,
                                 size_t(ND) * kD * 4, m, cudaMemcpyDeviceToDevice, s_));
  }
  const float* h = n <= pass && KD == ND ? draft_->out_rows() : df_hn_;
  quant(h, kD, n * ND, kD);
  df_candidates(n * ND);
  qw4::linear_bf16w(h, kD, draft_->selector_projection(), n * ND, DF::kSelRank, kD, df_hp_, lin_ws_[0], lin_ws_bytes_[0],
                    s_, true);
  qw4::df_select_lanes(df_cv_, df_ci_, df_hp_, draft_->predecessor_codebook(), draft_->successor_codebook(), df_lids_, B, n, ND,
                       df_lat_, df_out_, df_conf_, s_, dv_lead());
  return B;
}

void Qwen4Model::dflash_draft_launch(int32_t anchor) {
  Q27_CHECK(dflash_, "dflash_draft: no DFlash 2 drafter loaded");
  Q27_CHECK(anchor >= 0 && anchor < M::kVocab, "dflash_draft: token id out of range");
  Q27_CHECK(pos_ + DF::kBlock <= max_tokens_, "dflash_draft: no room for a block within max_tokens");
  drop_pending();
  h_io_[0] = anchor;
  dv_full_ = dv_wants_full();
  graph_run(dgraphs_, dv_full_ ? 0 : 200, [&] { df_draft_body(); });
}

bool Qwen4Model::chain_ok(int k) {
  return chain_on_ && dflash_ && spec_kind_ == kDFlash && !mtp_ && !ex_nram_ && !lanes_on_ &&
         smp_dev() && !smp_.masked && spec_left_ > k && pos_ + k + DF::kBlock <= max_tokens_ &&
         (!adapt_on_ || (conf_on_ && adapt_depth() > 0));
}

// The host's wait for the chain_n_-th count of chain_h_ (a kernel's write to mapped memory: no event, no copy).
void Qwen4Model::chain_wait(int32_t& count) {
  for (uint32_t n = 1; std::atomic_ref<int32_t>(count).load(std::memory_order_acquire) != chain_n_; n++)
    if (n % (1u << 16) == 0 && cudaStreamQuery(s_) != cudaErrorNotReady) {  // (done, or an error to report)
      Q27_CUDA(cudaStreamSynchronize(s_));
      break;
    }
}

// Behind sample_launch of a step of k rows (its drafter's rows launched before it, on s2_: ev_chain_).
void Qwen4Model::chain_launch(int k) {
  chain_n_++;
  Q27_CUDA(cudaStreamWaitEvent(s_, ev_chain_));
  qw4::df_chain(spec_out_d_, pos_, df_ids_, pos_d_, chain_d_ + offsetof(ChainOut, step) / 4, s_);
  dv_full_ = dv_wants_full();
  graph_run(dgraphs_, dv_full_ ? 100 : 300, [&] {
    df_draft_body(true);
    qw4::df_post(df_out_, df_conf_, chain_d_, s_);
  });
}

void Qwen4Model::dflash_draft(int32_t anchor, int32_t* drafts) {
  dflash_draft_launch(anchor);
  Q27_CUDA(cudaMemcpyAsync(io_ti(), df_out_, DF::kDraft * 4, cudaMemcpyDeviceToHost, s_));
  Q27_CUDA(cudaStreamSynchronize(s_));
  memcpy(drafts, io_ti(), DF::kDraft * 4);
}

void Qwen4Model::debug_draft_tables(int32_t* cand, float* lattice) {
  Q27_CHECK(dflash_, "debug_draft_tables: no DFlash 2 drafter loaded");
  constexpr int K = DF::kSelK, n = DF::kDraft * K;
  Q27_CUDA(cudaMemcpyAsync(cand, df_ci_, size_t(n) * 4, cudaMemcpyDeviceToHost, s_));
  Q27_CUDA(cudaMemcpyAsync(lattice, df_lat_, size_t(n) * K * 4, cudaMemcpyDeviceToHost, s_));
  Q27_CUDA(cudaStreamSynchronize(s_));
  if (const int lead = dv_lead())  // (rows of the window: ids, as window_id)
    for (int i = 0; i < n; i++) cand[i] += cand[i] < lead ? M::kVocab - lead : -lead;
}

}  // namespace q27
