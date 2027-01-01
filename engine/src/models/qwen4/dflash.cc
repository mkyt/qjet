// DFlash 2 drafting of the Qwen4 runner (model.h, Qwen4Model::dflash_draft): RadixArk's Qwen4-35B-A3B-Dflash2, BF16
// projections rounded to Q8_0 at load (the GGUF GEMMs with q8_1 activations; the convolutions' kernel projections and
// the selector's projection BF16 as stored, the fp32 linear kernels), the main model's embedding
// and lm_head. First version: one sequence, greedy drafts.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

#include "fs.h"
#include "model.h"
#include "safetensors.h"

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
  auto num = [&](const Json& j, const char* k) {
    Q27_CHECK(j.has(k), dir + ": config.json has no " + k);
    return j[k].as_int();
  };
  Q27_CHECK(c.has("architectures") && c["architectures"][0].as_str() == "DFlash2DraftModel" && c.has("dflash_config"),
            dir + ": not a DFlash2DraftModel");
  const Json& d = c["dflash_config"];
  const Json& rope = c.has("rope_theta") ? c : c["rope_parameters"];  // (a longer block: causal, so its first rows are the same)
  bool ok = num(c, "hidden_size") == DF::kHidden && num(c, "num_hidden_layers") == DF::kLayers &&
            num(c, "num_attention_heads") == DF::kHeads && num(c, "num_key_value_heads") == DF::kKvHeads &&
            num(c, "head_dim") == DF::kHeadDim && num(c, "intermediate_size") == DF::kInter &&
            num(c, "sliding_window") == DF::kWindow && num(d, "block_size") >= DF::kBlock &&
            num(d, "mask_token_id") == DF::kMaskId && num(d, "conv_kernel_size") == 2 &&
            num(d, "conv_group_size") == DF::kConvGroup && num(d, "selector_rank") == DF::kSelRank &&
            num(d, "selector_top_k") >= DF::kSelK && c.has("is_causal") && c["is_causal"].b &&
            rope.has("rope_theta") && rope["rope_theta"].as_num() == double(DF::kRopeTheta);
  const Json& tl = d["target_layer_ids"];
  ok = ok && tl.arr.size() == size_t(DF::kTargets);
  for (int i = 0; ok && i < DF::kTargets; i++) ok = tl[i].as_int() == DF::kTargetLayers[i];
  Q27_CHECK(ok, dir + ": a DFlash 2 drafter of other dimensions than Qwen4-35B-A3B's (RadixArk/Qwen4-35B-A3B-Dflash2)");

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
  auto bf_cat = [&](const std::vector<std::string>& names, int64_t cols) -> const bf16* {
    int64_t rows = 0;
    const std::vector<uint16_t> v = host_cat(names, cols, rows);
    bf16* p = dalloc_t<bf16>(v.size());
    Q27_CUDA(cudaMemcpy(p, v.data(), v.size() * 2, cudaMemcpyHostToDevice));
    return p;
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
  if (const char* e = getenv("QWEN4_DF_RING"); e && *e) {
    if (!strcmp(e, "fp16")) df_ring_type_ = qw4::DfRingType::kF16;
    else if (!strcmp(e, "fp32")) df_ring_type_ = qw4::DfRingType::kF32;
    else Q27_CHECK(false, "QWEN4_DF_RING must be fp16 or fp32");
  }
  q8_cat({"fc.weight"}, DF::kCtxIn, df_fc_);
  df_hnorm_ = f32("hidden_norm.weight", kD);
  df_norm_ = f32("norm.weight", kD);
  df_hproj_ = bf_cat({"candidate_selector.hidden_projection.weight"}, kD);
  info("candidate_selector.predecessor_codebook", M::kVocab, DF::kSelRank);
  info("candidate_selector.successor_codebook", M::kVocab, DF::kSelRank);
  auto codebook = [&](const std::string& n) -> const bf16* {  // (kDvLead rows before row 0, as the lm_head)
    constexpr size_t R = DF::kSelRank, lead = size_t(kDvLead) * R, all = size_t(M::kVocab) * R;
    std::vector<uint16_t> v(lead + all);
    f.read(n, v.data() + lead);
    memcpy(v.data(), v.data() + all, lead * 2);
    bf16* p = dalloc_t<bf16>(v.size());
    Q27_CUDA(cudaMemcpy(p, v.data(), v.size() * 2, cudaMemcpyHostToDevice));
    return p + lead;
  };
  df_pred_ = codebook("candidate_selector.predecessor_codebook");
  df_succ_ = codebook("candidate_selector.successor_codebook");
  std::vector<std::string> ctx_kv;
  for (int l = 0; l < DF::kLayers; l++) {
    const std::string p = "layers." + std::to_string(l) + ".";
    DfLayer& L = df_l_[l];
    L.in_norm = f32(p + "input_layernorm.weight", kD);
    L.post_norm = f32(p + "post_attention_layernorm.weight", kD);
    L.q_norm = f32(p + "self_attn.q_norm.weight", DF::kHeadDim);
    L.k_norm = f32(p + "self_attn.k_norm.weight", DF::kHeadDim);
    L.attn_base = f32(p + "attention_conv.base_kernel", 4 * kD);
    L.mlp_base = f32(p + "mlp_conv.base_kernel", 4 * kD);
    info(p + "attention_conv.kernel_projection.weight", DF::kCoef, kD);
    info(p + "mlp_conv.kernel_projection.weight", DF::kCoef, kD);
    L.attn_kproj = bf_cat({p + "attention_conv.kernel_projection.weight"}, kD);
    L.mlp_kproj = bf_cat({p + "mlp_conv.kernel_projection.weight"}, kD);
    info(p + "self_attn.q_proj.weight", DF::kHeads * DF::kHeadDim, kD);
    info(p + "self_attn.k_proj.weight", DF::kKvHeads * DF::kHeadDim, kD);
    info(p + "self_attn.v_proj.weight", DF::kKvHeads * DF::kHeadDim, kD);
    q8_cat({p + "self_attn.q_proj.weight", p + "self_attn.k_proj.weight", p + "self_attn.v_proj.weight"}, kD, L.qkv);
    info(p + "self_attn.o_proj.weight", kD, DF::kHeads * DF::kHeadDim);
    q8_cat({p + "self_attn.o_proj.weight"}, DF::kHeads * DF::kHeadDim, L.o);
    info(p + "mlp.gate_proj.weight", DF::kInter, kD);
    info(p + "mlp.up_proj.weight", DF::kInter, kD);
    q8_cat({p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight"}, kD, L.gate_up);
    info(p + "mlp.down_proj.weight", kD, DF::kInter);
    q8_cat({p + "mlp.down_proj.weight"}, DF::kInter, L.down);
    ctx_kv.push_back(p + "self_attn.k_proj.weight");
    ctx_kv.push_back(p + "self_attn.v_proj.weight");
  }
  q8_cat(ctx_kv, kD, df_ctx_kv_);  // the context rows' k | v of every layer in one product
  std::fill(std::begin(df_tap_), std::end(df_tap_), -1);
  for (int i = 0; i < DF::kTargets; i++) df_tap_[DF::kTargetLayers[i] + 1] = i;
  f.drop_cache_all();
  dflash_ = true;
  static const char* kRingNames[] = {"fp32", "fp16"};
  log("qwen4: DFlash 2 drafter loaded from %s (ring %s)", dir.c_str(),
      kRingNames[int(df_ring_type_)]);
}

void Qwen4Model::df_alloc() {
  df_rows_ = std::max(int(kSpecMax), std::min(chunk_, DF::kWindow + kSnapTail));
  const size_t ring_bytes = size_t(DF::kLayers) * DF::kRing * DF::kKvHeads * DF::kHeadDim * df_ring_elem_bytes();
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
  df_x_ = dalloc_t<float>(B * kD);
  df_hn_ = dalloc_t<float>(B * kD);
  df_hc_ = dalloc_t<float>(B * kD);
  df_coef_ = dalloc_t<float>(B * DF::kCoef);
  df_qkv_ = dalloc_t<float>(B * DF::kQkv);
  df_q_ = dalloc_t<float>(B * DF::kHeads * DF::kHeadDim);
  df_ao_ = dalloc_t<float>(B * DF::kHeads * DF::kHeadDim);
  df_y_ = dalloc_t<float>(B * kD);
  df_gu_ = dalloc_t<float>(B * 2 * DF::kInter);
  df_act_ = dalloc_t<float>(B * DF::kInter);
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
  df_ws_ = dalloc_t<float>(
      std::max(size_t(nlanes_) * qw4::df_attn_ws_floats(), qw4::df_top16_ws_floats(ND)));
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
  const size_t ring_bytes = size_t(DF::kRing) * DF::kKvHeads * DF::kHeadDim * df_ring_elem_bytes();
  for (int l = 0; l < DF::kLayers; l++)
    qw4::df_qk(df_kv_ + size_t(r0) * KV + l * DF::kKv, KV, 0, 0, DF::kKvHeads * DF::kHeadDim, nullptr, df_l_[l].k_norm,
               pos_d_, -back - n, n, nullptr, static_cast<char*>(df_ring_k_) + l * ring_bytes,
               static_cast<char*>(df_ring_v_) + l * ring_bytes, s_, df_ring_type_);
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

// The block [anchor (from h_io_), mask x 7] at *pos_d_ .. through the drafter, the candidates and the walk -> df_out_.
void Qwen4Model::df_draft_body(bool chained) {
  constexpr int B = DF::kBlock, ND = DF::kDraft, AQ = DF::kHeads * DF::kHeadDim;
  if (!chained) Q27_CUDA(cudaMemcpyAsync(df_ids_, h_io_, 4, cudaMemcpyHostToDevice, s_));
  qw4::gg_rows(embed_type_, embed_, embed_row_bytes_, df_ids_, B, kD, df_x_, s_);
  const size_t ring_bytes = size_t(DF::kRing) * DF::kKvHeads * DF::kHeadDim * df_ring_elem_bytes();
  // (the small operations fused: ops.h; df_draft_lanes_body has them one by one)
  auto prod = [&](const LinearGg& l, float* y) { mm(l, df_xq_, df_xds_, B, y, s_); };
  qw4::df_rms_rows(df_x_, kD, B, kD, df_l_[0].in_norm, DF::kEps, df_hn_, s_);
  for (int l = 0; l < DF::kLayers; l++) {
    const DfLayer& L = df_l_[l];
    void *rk = static_cast<char*>(df_ring_k_) + l * ring_bytes, *rv = static_cast<char*>(df_ring_v_) + l * ring_bytes;
    // attention between the two halves of its convolution (coefficients from the normed input)
    qw4::df_proj_conv_quant(df_hn_, L.attn_kproj, L.attn_base, B, df_coef_, df_xq_, df_xds_, s_);
    prod(L.qkv, df_qkv_);
    qw4::df_qk(df_qkv_, DF::kQkv, DF::kHeads, AQ, AQ + DF::kKvHeads * DF::kHeadDim, L.q_norm, L.k_norm, pos_d_, 0, B,
               df_q_, rk, rv, s_, df_ring_type_);
    qw4::df_attn(df_q_, rk, rv, pos_d_, B, nullptr, df_ws_, s_, df_ring_type_, df_xq_, df_xds_);
    prod(L.o, df_y_);
    qw4::df_conv_norm(df_y_, df_coef_, L.attn_base, B, df_x_, L.post_norm, DF::kEps, 0, df_hn_, s_);
    // the MLP, likewise (after the last layer: the final norm of rows 1..7)
    const bool last = l + 1 == DF::kLayers;
    qw4::df_proj_conv_quant(df_hn_, L.mlp_kproj, L.mlp_base, B, df_coef_, df_xq_, df_xds_, s_);
    prod(L.gate_up, df_gu_);
    silu_mul_quant_q8_1(df_gu_, df_gu_ + DF::kInter, 2 * DF::kInter, B, DF::kInter, df_xq_, df_xds_, s_);
    prod(L.down, df_y_);
    qw4::df_conv_norm(df_y_, df_coef_, L.mlp_base, B, df_x_, last ? df_norm_ : df_l_[l + 1].in_norm, DF::kEps, last, df_hn_, s_);
  }
  // the lm_head's top-16, the selector's projection and walk
  qw4::df_proj_quant(df_hn_, df_hproj_, ND, df_hp_, xq_, xds_, s_);
  const LinearGg head = dv_head();
  // (logits: the walk is the same as on log-probs)
  const int lead = dv_lead();
  if (head_hi_.hi && gg_splits(head.out, kD) == 1) {  // (a window below ~43K ids: multiplied whole)
    head_topk(head.w, head_bits_from(head_hi_, -lead, kD), ND, head.out, kD, xq_, xds_, DF::kSelK, logits_, head_ws_, df_cv_,
              df_ci_, s_, kDvRough);
  } else {
    mm(head, ND, logits_);
    qw4::df_top16(logits_, ND, head.out, df_cv_, df_ci_, df_ws_, s_);
  }
  qw4::df_select(df_cv_, df_ci_, df_hp_, df_pred_ - lead * DF::kSelRank, df_succ_ - lead * DF::kSelRank, df_ids_, df_lat_,
                 df_out_, s_, DF::kDraft, lead, df_conf_);
}

// The blocks of the lanes_ (all DFlash 2, n of them) in one pass, block z in rows B z ..: the anchor from lane z's
// h_io_, the products, convolutions and the lm_head over every block's rows (the same per row as one block's), the
// attention on lane z's ring at its position, its selector -> df_out_ + nd z. A block is its first nd + 1 rows only
// (the anchor and the nd masks whose drafts are verified): the drafter is causal (attention, the convolutions'
// previous row), so they are the same as a whole block's (QWEN4_DF_TRIM=0: whole blocks).
int Qwen4Model::df_draft_lanes_body(int nd) {
  constexpr int AQ = DF::kHeads * DF::kHeadDim;
  const int ND = std::clamp(nd, 1, DF::kDraft);
  static const bool trim = [] {
    const char* e = getenv("QWEN4_DF_TRIM");
    return !(e && atoi(e) == 0);
  }();
  const int B = trim ? ND + 1 : DF::kBlock;
  const int n = int(lanes_.size()), R = n * B;
  float* ws = lin_ws_[0];
  const size_t wsb = lin_ws_bytes_[0];
  Q27_CUDA(cudaMemcpyAsync(lane_anc_d_, lane_anc_h_, size_t(n) * 4, cudaMemcpyHostToDevice, s_));
  qw4::df_lanes_ids(lane_anc_d_, n, B, DF::kMaskId, df_lids_, s_);
  qw4::gg_rows(embed_type_, embed_, embed_row_bytes_, df_lids_, R, kD, df_x_, s_);
  const size_t ring_bytes = size_t(DF::kRing) * DF::kKvHeads * DF::kHeadDim * df_ring_elem_bytes();
  for (int l = 0; l < DF::kLayers; l++) {
    const DfLayer& L = df_l_[l];
    qw4::df_rms_rows(df_x_, kD, R, kD, L.in_norm, DF::kEps, df_hn_, s_);
    qw4::linear_bf16w(df_hn_, kD, L.attn_kproj, R, DF::kCoef, kD, df_coef_, ws, wsb, s_, true);
    qw4::df_conv(df_hn_, df_coef_, 0, L.attn_base, R, df_hc_, false, s_, B);
    df_mm(L.qkv, df_hc_, kD, R, df_qkv_);
    qw4::DfLanes dl{};
    if (dfdesc_d_) {
      dl.n = n;
      dl.dev = &dfdesc_d_->lanes[l];
    } else {
      each_lane([&](int z, int, int) {
        dl.n = z + 1;
        dl.pos[z] = pos_d_;
        dl.rk[z] = static_cast<char*>(df_ring_k_) + l * ring_bytes;
        dl.rv[z] = static_cast<char*>(df_ring_v_) + l * ring_bytes;
      });
    }
    qw4::df_qk_lanes(df_qkv_, DF::kQkv, DF::kHeads, AQ, AQ + DF::kKvHeads * DF::kHeadDim, L.q_norm, L.k_norm, dl, B,
                     df_q_, s_, df_ring_type_);
    qw4::df_attn_lanes(df_q_, dl, B, df_ao_, df_ws_, s_, df_ring_type_);
    df_mm(L.o, df_ao_, AQ, R, df_y_);
    qw4::df_conv(df_y_, df_coef_, 1, L.attn_base, R, df_x_, true, s_, B);
    qw4::df_rms_rows(df_x_, kD, R, kD, L.post_norm, DF::kEps, df_hn_, s_);
    qw4::linear_bf16w(df_hn_, kD, L.mlp_kproj, R, DF::kCoef, kD, df_coef_, ws, wsb, s_, true);
    qw4::df_conv(df_hn_, df_coef_, 0, L.mlp_base, R, df_hc_, false, s_, B);
    df_mm(L.gate_up, df_hc_, kD, R, df_gu_);
    qw4::df_silu_mul(df_gu_, R, df_act_, s_);
    df_mm(L.down, df_act_, DF::kInter, R, df_y_);
    qw4::df_conv(df_y_, df_coef_, 1, L.mlp_base, R, df_x_, true, s_, B);
  }
  qw4::df_rms_drafts(df_x_, B, n, ND, df_norm_, DF::kEps, df_hn_, s_);
  quant(df_hn_, kD, n * ND, kD);
  const LinearGg head = dv_head();
  const int lead = dv_lead();
  if (head_hi_.hi && gg_splits(head.out, kD) == 1) {
    head_topk(head.w, head_bits_from(head_hi_, -lead, kD), n * ND, head.out, kD, xq_, xds_, DF::kSelK, logits_, head_ws_,
              df_cv_, df_ci_, s_, kDvRough);
  } else {
    mm(head, n * ND, logits_);
    qw4::df_top16(logits_, n * ND, head.out, df_cv_, df_ci_, df_ws_, s_);
  }
  qw4::linear_bf16w(df_hn_, kD, df_hproj_, n * ND, DF::kSelRank, kD, df_hp_, ws, wsb, s_, true);
  qw4::df_select_lanes(df_cv_, df_ci_, df_hp_, df_pred_ - lead * DF::kSelRank, df_succ_ - lead * DF::kSelRank, df_lids_, B,
                       n, ND, df_lat_, df_out_, df_conf_, s_, lead);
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
