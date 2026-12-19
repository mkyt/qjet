// Muse Glimmer 1.5 30B runner (see model.h).
#include "model.h"

#include <algorithm>
#include <cstring>
#include <sstream>

#include "common.h"
#include "kernels.h"

namespace q27 {

using namespace glimmer;

namespace {

size_t kv_row_bytes(KvType t) {
  using GM = Glimmer30B;
  return t == KvType::BF16 ? 2 * GM::kHeadDim : t == KvType::FP8 ? GM::kHeadDim : GM::kHeadDim / 2 + GM::kHeadDim / 16;
}

}  // namespace

GlimmerModel::GlimmerModel(const std::string& model_dir, int max_tokens, int prefill_chunk, KvType kv)
    : max_tokens_(max_tokens), prefill_chunk_(prefill_chunk), kv_type_(kv) {
  Q27_CHECK(kv == KvType::BF16 || kv == KvType::FP8 || kv == KvType::NVFP4, "glimmer: KV type bf16, fp8 or nvfp4");
  Q27_CHECK(prefill_chunk >= 1 && max_tokens >= 1, "glimmer: bad sizes");
  max_tokens_ = int(round_up(max_tokens, kPageTokens));
  ckpt_ = std::make_unique<SafeTensors>(model_dir);
  w_.plan(*ckpt_, dev_weights_);
  dev_weights_.commit();
  Q27_CUDA(cudaStreamCreateWithFlags(&s_, cudaStreamNonBlocking));
  w_.load(s_);

  // KV: every layer's planes for max_tokens positions (identity page table).
  const int pages = max_tokens_ / kPageTokens;
  std::vector<std::pair<size_t, size_t>> kvo;
  for (int i = 0; i < M::kLayers; i++) {
    const KvType t = M::is_global(i) ? kv_type_ : KvType::BF16;
    const size_t plane = size_t(max_tokens_) * M::kKvHeads * kv_row_bytes(t);
    kvo.push_back({kv_.add("layer " + std::to_string(i) + " K", plane), kv_.add("layer " + std::to_string(i) + " V", plane)});
  }
  kv_.commit();
  for (auto& [k, v] : kvo) kv_k_.push_back(kv_.at<void>(k)), kv_v_.push_back(kv_.at<void>(v));

  const int C = prefill_chunk_, R = std::max(C, 64);
  const int R128 = int(round_up(R, 128));
  auto add = [&](const char* what, size_t bytes) { return act_.add(what, bytes); };
  const size_t o_pages = add("page table", size_t(pages) * 4), o_pos = add("position", 4),
               o_ids = add("ids", size_t(R) * 4), o_x = add("x", size_t(R) * M::kHidden * 4),
               o_y = add("y", size_t(R) * M::kHidden * 4), o_p = add("q|k|v|gate", size_t(R) * M::kQkvg * 4),
               o_q = add("q", size_t(R) * M::kHeads * M::kHeadDim * 4),
               o_gu = add("gate|up (decode)", size_t(64) * 2 * M::kInter * 4),
               o_gub = add("gate|up bf16", size_t(R) * 2 * M::kInter * 2),
               o_logits = add("logits", size_t(kLogitRows) * M::kVocab * 4),
               o_head = add("lm_head slice", size_t(kLogitRows) * kHeadSlice * 4),
               o_xb = add("x bf16", size_t(R) * M::kHidden * 2),
               o_ob = add("attention out bf16", size_t(R) * M::kHeads * M::kHeadDim * 2),
               o_w16 = add("W4A16 weights as bf16",
                           size_t(std::max(M::kQkvg, kHeadSlice)) * std::max(M::kHidden, M::kHeads * M::kHeadDim) * 2),
               o_aq = add("activations nvfp4", size_t(R) * M::kHidden / 2),
               o_asf = add("activation scales", size_t(sf_bytes(R128, M::kHidden / 16))),
               o_mq = add("mlp activations nvfp4", size_t(R) * M::kInter / 2),
               o_msf = add("mlp activation scales", size_t(sf_bytes(R128, M::kInter / 16))),
               o_ws = add("skinny workspace", kSkinnyWsBytes), o_ti = add("top-k ids", size_t(kLogitRows) * 64 * 4),
               o_tl = add("top-k logp", size_t(kLogitRows) * 64 * 4);
  act_.commit();
  pages_ = act_.at<int32_t>(o_pages), pos_dev_ = act_.at<int32_t>(o_pos), ids_ = act_.at<int32_t>(o_ids);
  x_ = act_.at<float>(o_x), y_ = act_.at<float>(o_y), p_ = act_.at<float>(o_p), q_ = act_.at<float>(o_q);
  gu_ = act_.at<float>(o_gu), logits_ = act_.at<float>(o_logits), head_tmp_ = act_.at<float>(o_head);
  gub_ = act_.at<bf16>(o_gub);
  xb_ = act_.at<bf16>(o_xb), ob_ = act_.at<bf16>(o_ob), w16_ = act_.at<bf16>(o_w16);
  aq_ = act_.at<uint8_t>(o_aq), asf_ = act_.at<uint8_t>(o_asf), mq_ = act_.at<uint8_t>(o_mq);
  msf_ = act_.at<uint8_t>(o_msf), skinny_ws_ = act_.at<void>(o_ws);
  topk_ids_ = act_.at<int32_t>(o_ti), topk_logp_ = act_.at<float>(o_tl);
  Q27_CUDA(cudaMemsetAsync(skinny_ws_, 0, kSkinnyWsBytes, s_));
  Q27_CUDA(cudaMemsetAsync(asf_, 0, size_t(sf_bytes(R128, M::kHidden / 16)), s_));
  Q27_CUDA(cudaMemsetAsync(msf_, 0, size_t(sf_bytes(R128, M::kInter / 16)), s_));
  std::vector<int32_t> ident(pages);
  for (int p = 0; p < pages; p++) ident[p] = p;
  Q27_CUDA(cudaMemcpyAsync(pages_, ident.data(), ident.size() * 4, cudaMemcpyHostToDevice, s_));
  Q27_CUDA(cudaStreamSynchronize(s_));
  reset();
  log("glimmer: %d tokens, prefill chunk %d, global KV %s", max_tokens_, prefill_chunk_,
      kv_type_ == KvType::BF16 ? "bf16" : kv_type_ == KvType::FP8 ? "fp8" : "nvfp4");
}

GlimmerModel::~GlimmerModel() {
  if (s_) {
    cudaStreamSynchronize(s_);
    cudaStreamDestroy(s_);
  }
}

void GlimmerModel::reset() {
  pos_ = 0;
  Q27_CUDA(cudaMemsetAsync(pos_dev_, 0, 4, s_));
  Q27_CUDA(cudaStreamSynchronize(s_));
}

GKv GlimmerModel::kv_of(int i) const {
  GKv kv;
  kv.k = kv_k_[i], kv.v = kv_v_[i];
  kv.type = M::is_global(i) ? kv_type_ : KvType::BF16;
  kv.pages = pages_;
  return kv;
}

void GlimmerModel::w4a16(const Fp4Rows& m, const bf16* x, int T, float* out) {
  dequant_fp4_rows(m, 0, m.rows, w16_, s_);
  gemm_bf16(T, m.rows, m.K, x, w16_, m.global, nullptr, 0.f, out, s_);
}

void GlimmerModel::attn(int i, int T) {
  const auto& L = w_.layers[i];
  const bool global = M::is_global(i);
  norm_bf16(x_, L.in_norm, T, M::kEps, true, xb_, s_);
  w4a16(L.qkvg, xb_, T, p_);
  const GKv kv = kv_of(i);
  qk_prep(p_, M::kQkvg, T, pos_dev_, !global, kv, q_, s_);
  const float* gate = p_ + (M::kHeads + 2 * M::kKvHeads) * M::kHeadDim;
  attention(q_, gate, M::kQkvg, T, pos_dev_, global ? 0 : M::kWindow, kv, ob_, s_);
  w4a16(L.o, ob_, T, y_);
  post_norm_add(x_, y_, L.post_attn_norm, T, s_);
}

void GlimmerModel::mlp(int i, int T) {
  const auto& L = w_.layers[i];
  // (the NVFP4 activations are quantized from BF16-rounded values, as the BF16 activations of the vendor's engines)
  norm_quant_fp4(x_, L.pre_ff_norm, T, L.gate.in_scale, aq_, asf_, s_);
  const float ag = L.gate.alpha.alpha[0], au = L.up.alpha.alpha[0];
  if (T > 64) {
    gemm_fp4_bf16(T, 2 * M::kInter, M::kHidden, aq_, asf_, L.gate_up.w, L.gate_up.sf, 1.f, gub_, s_);
    silu_quant_fp4(gub_, T, ag, au, L.down.in_scale, mq_, msf_, s_);
    gemm_fp4(T, M::kHidden, M::kInter, mq_, msf_, L.down.w, L.down.sf, L.down.alpha.alpha[0], nullptr, 0.f, y_, s_);
  } else {
    skinny_fp4(T, 2 * M::kInter, M::kHidden, aq_, asf_, L.gate_up.w, L.gate_up.sf, L.gate_up.alpha, nullptr, 0.f, gu_,
               skinny_ws_, kSkinnyWsBytes, s_);
    silu_quant_fp4(gu_, T, ag, au, L.down.in_scale, mq_, msf_, s_);
    skinny_fp4(T, M::kHidden, M::kInter, mq_, msf_, L.down.w, L.down.sf, L.down.alpha, nullptr, 0.f, y_, skinny_ws_,
               kSkinnyWsBytes, s_);
  }
  post_norm_add(x_, y_, L.post_ff_norm, T, s_);
}

void GlimmerModel::chunk(int T, int last_layer) {
  Q27_CHECK(pos_ + T <= max_tokens_, "sequence longer than max_tokens");
  embed_fp4(w_.embed, ids_, T, x_, s_);
  for (int i = 0; i <= last_layer; i++) {
    attn(i, T);
    mlp(i, T);
  }
  add_pos(pos_dev_, T, s_);
}

void GlimmerModel::logits(const float* x_rows, int rows) {
  norm_bf16(x_rows, w_.final_norm, rows, M::kEps, false, xb_, s_);
  const Fp4Rows& h = w_.lm_head;
  for (int r0 = 0; r0 < M::kVocab; r0 += kHeadSlice) {
    const int n = std::min(kHeadSlice, M::kVocab - r0);
    dequant_fp4_rows(h, r0, n, w16_, s_);
    gemm_bf16(rows, n, M::kHidden, xb_, w16_, h.global, nullptr, 0.f, head_tmp_, s_);
    Q27_CUDA(cudaMemcpy2DAsync(logits_ + r0, size_t(M::kVocab) * 4, head_tmp_, size_t(n) * 4, size_t(n) * 4, rows,
                               cudaMemcpyDeviceToDevice, s_));
  }
  softcap(logits_, int64_t(rows) * M::kVocab, w_.out_mult, s_);
}

void GlimmerModel::forward_topk(const int32_t* ids, int n, int k,
                                const std::function<void(int, const int32_t*, const float*)>& sink, bool last_only) {
  Q27_CHECK(k >= 1 && k <= 64, "top-k: k 1..64");
  std::vector<int32_t> hid(size_t(kLogitRows) * k);
  std::vector<float> hlp(hid.size());
  for (int c0 = 0, T = 0; c0 < n; c0 += T) {
    T = std::min(prefill_chunk_, n - c0);
    const int p0 = pos_;
    Q27_CUDA(cudaMemcpyAsync(ids_, ids + c0, size_t(T) * 4, cudaMemcpyHostToDevice, s_));
    chunk(T);
    pos_ += T;
    const int first = last_only ? (c0 + T == n ? T - 1 : T) : 0;
    for (int r0 = first; r0 < T; r0 += kLogitRows) {
      const int rows = std::min(kLogitRows, T - r0);
      logits(x_ + size_t(r0) * M::kHidden, rows);
      logsoftmax_topk(logits_, rows, M::kVocab, k, topk_ids_, topk_logp_, s_);
      Q27_CUDA(cudaMemcpyAsync(hid.data(), topk_ids_, size_t(rows) * k * 4, cudaMemcpyDeviceToHost, s_));
      Q27_CUDA(cudaMemcpyAsync(hlp.data(), topk_logp_, size_t(rows) * k * 4, cudaMemcpyDeviceToHost, s_));
      Q27_CUDA(cudaStreamSynchronize(s_));
      for (int r = 0; r < rows; r++) sink(p0 + r0 + r, hid.data() + size_t(r) * k, hlp.data() + size_t(r) * k);
    }
  }
  Q27_CUDA(cudaStreamSynchronize(s_));
}

int GlimmerModel::prefill(const int32_t* ids, int n, int budget) {
  int done = 0;
  while (n - done > prefill_chunk_ && done < budget) {
    const int T = prefill_chunk_;
    Q27_CUDA(cudaMemcpyAsync(ids_, ids + done, size_t(T) * 4, cudaMemcpyHostToDevice, s_));
    chunk(T);
    pos_ += T;
    done += T;
  }
  Q27_CUDA(cudaStreamSynchronize(s_));
  return done;
}

void GlimmerModel::forward_hidden(const int32_t* ids, int n, int layer, float* out) {
  Q27_CHECK(n >= 1 && n <= prefill_chunk_ && layer >= -1 && layer < M::kLayers, "forward_hidden: bad arguments");
  reset();
  Q27_CUDA(cudaMemcpyAsync(ids_, ids, size_t(n) * 4, cudaMemcpyHostToDevice, s_));
  chunk(n, layer);
  Q27_CUDA(cudaMemcpyAsync(out, x_, size_t(n) * M::kHidden * 4, cudaMemcpyDeviceToHost, s_));
  Q27_CUDA(cudaStreamSynchronize(s_));
  reset();
}

std::string GlimmerModel::memory_report() const {
  std::ostringstream o;
  for (const Pool* p : {&dev_weights_, &kv_, &act_}) {
    o << "pool\t" << p->name() << "\t" << (p->host() ? 1 : 0) << "\t" << p->size() << "\n";
    for (auto& [what, bytes] : p->items()) o << "item\t" << p->name() << "\t" << what << "\t" << bytes << "\n";
  }
  return o.str();
}

}  // namespace q27
