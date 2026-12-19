// Muse Glimmer 1.5 30B runner, first version: one sequence, the NVFP4 checkpoint on the device (W4A16 attention /
// embedding / lm_head through BF16 GEMMs on weights dequantized per use, the W4A4 MLP on the shared NVFP4 kernels),
// paged KV (the sliding layers BF16, the global ones BF16 / FP8 / NVFP4), no CUDA Graph. The computation is
// reference/glimmer/model.py's.
#pragma once

#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "glimmer.h"
#include "memory.h"
#include "ops.h"
#include "safetensors.h"
#include "weights.h"

namespace q27 {

class GlimmerModel {
 public:
  using M = Glimmer30B;
  // model_dir: the checkpoint directory (config.json + model-*.safetensors); max_tokens: the sequence's capacity;
  // prefill_chunk: tokens per forward chunk at most; kv: the global layers' KV cache (the sliding ones are BF16).
  GlimmerModel(const std::string& model_dir, int max_tokens, int prefill_chunk, KvType kv = KvType::BF16);
  ~GlimmerModel();
  GlimmerModel(const GlimmerModel&) = delete;
  GlimmerModel& operator=(const GlimmerModel&) = delete;

  void reset();
  int pos() const { return pos_; }
  int max_tokens() const { return max_tokens_; }
  // Runs n tokens; for every position (last_only: the last) the top-k next-token log-probs (k <= 64), handed to
  // sink(position, ids, logp).
  void forward_topk(const int32_t* ids, int n, int k,
                    const std::function<void(int, const int32_t*, const float*)>& sink, bool last_only = false);
  // Prompt chunks without logits while more than one chunk of ids is left, at least `budget` tokens; returns the
  // tokens run (the rest goes to forward_topk).
  int prefill(const int32_t* ids, int n, int budget);
  std::string memory_report() const;
  // Tests: runs n <= prefill_chunk tokens through layers 0..layer (the sequence is reset first and after) and copies
  // the residual stream x [n][hidden] to out.
  void forward_hidden(const int32_t* ids, int n, int layer, float* out);

 private:
  void chunk(int T, int last_layer = M::kLayers - 1);  // ids_ [T] at pos_ through the layers into x_
  void attn(int i, int T);
  void mlp(int i, int T);
  // out [T][m.rows] = alpha * x [T][K] . W^T (W4A16: BF16 activations; the weight dequantized to BF16 in w16_).
  void w4a16(const glimmer::Fp4Rows& m, const bf16* x, int T, float* out);
  void logits(const float* x_rows, int rows);  // final norm + lm_head + softcap into logits_
  glimmer::GKv kv_of(int layer) const;

  std::unique_ptr<SafeTensors> ckpt_;
  glimmer::Weights w_;
  Pool dev_weights_{"weights"}, kv_{"kv"}, act_{"activations"};
  cudaStream_t s_ = nullptr;
  int max_tokens_ = 0, prefill_chunk_ = 0, pos_ = 0;
  KvType kv_type_ = KvType::BF16;

  // KV (first version: every position of max_tokens mapped, identity page tables).
  std::vector<void*> kv_k_, kv_v_;  // per layer
  int32_t* pages_ = nullptr;        // [max pages]
  int32_t* pos_dev_ = nullptr;

  // Activations (prefill_chunk rows).
  static constexpr int kLogitRows = 64;     // rows per lm_head pass (forward_topk)
  static constexpr int kHeadSlice = 8192;   // lm_head rows dequantized at a time
  static constexpr size_t kSkinnyWsBytes = 32 << 20;
  int32_t* ids_ = nullptr;
  float *x_ = nullptr, *y_ = nullptr, *p_ = nullptr, *q_ = nullptr, *gu_ = nullptr, *logits_ = nullptr;
  float* head_tmp_ = nullptr;      // [kLogitRows][kHeadSlice]
  bf16 *xb_ = nullptr, *ob_ = nullptr, *w16_ = nullptr, *gub_ = nullptr;
  uint8_t *aq_ = nullptr, *asf_ = nullptr, *mq_ = nullptr, *msf_ = nullptr;
  void* skinny_ws_ = nullptr;
  int32_t* topk_ids_ = nullptr;
  float* topk_logp_ = nullptr;
};

}  // namespace q27
