// Muse Glimmer's weights on the device: the W4A16 layers (attention projections, embedding, lm_head) as NVFP4 rows
// with row-major scales (ops.h Fp4Rows), the W4A4 MLP as the shared kernels take it (gate | up interleaved, CUTLASS
// swizzled scales), the norms in BF16.
#pragma once

#include <string>
#include <vector>

#include "linear.h"
#include "memory.h"
#include "ops.h"
#include "safetensors.h"
#include "vision.h"

namespace q27 {
namespace glimmer {

struct LayerWeights {
  const bf16 *in_norm = nullptr, *post_attn_norm = nullptr, *pre_ff_norm = nullptr, *post_ff_norm = nullptr;
  Fp4Rows qkvg;  // q | k | v | gate rows (kQkvg), one global scale
  Fp4Rows o;
  LinearFp4 gate, up, down;  // (gate / up: their alphas and the input scale; the weights are gate_up's)
  LinearFp4 gate_up;         // interleaved in blocks of 64 rows (kernels.h glu_row), alpha 1
};

class Weights {
 public:
  // Reserves the device regions (checks the shapes against Glimmer30B); load() reads them once dev is committed.
  void plan(const SafeTensors& ckpt, Pool& dev);
  // The vision tower (after plan): the layers' quantized matrices in big (the device pool, or a pinned host pool for
  // VISION=host), the rest on the device.
  void plan_vision(Pool& big);
  void load(cudaStream_t s);

  std::vector<LayerWeights> layers;
  const bf16* final_norm = nullptr;
  Fp4Rows embed, lm_head;
  float out_mult = 0.f;  // config.json output_multiplier
  VisionWeights vision;

 private:
  struct Job {
    std::string name;
    size_t offset;
    int sf_rows = 0, sf_kblocks = 0;  // > 0: swizzle as NVFP4 scale factors
    int glu = 0;                      // 1 / 2: the MLP's gate / up, interleaved from offset
    Pool* pool = nullptr;             // (nullptr: dev_)
  };
  const SafeTensors* ckpt_ = nullptr;
  Pool* dev_ = nullptr;
  std::vector<Job> jobs_;
  struct ScalarJob {
    std::string name;
    float* dst;
  };
  std::vector<ScalarJob> scalars_;
  std::vector<std::pair<const void**, size_t>> ptrs_;
  struct PoolPtr {
    const void** dst;
    Pool* pool;
    size_t off;
  };
  std::vector<PoolPtr> pool_ptrs_;  // (pointers into another pool than dev_)
  std::vector<std::pair<size_t, size_t>> spans_;  // the vision layers' spans in big (first offset, end)
  Pool* big_ = nullptr;

  size_t tensor(const std::string& name, const void** dst, int sf_rows = 0, int sf_kblocks = 0);
  void scalar(const std::string& name, float* dst) { scalars_.push_back({name, dst}); }
  void rows(const std::vector<std::string>& prefixes, Fp4Rows& m, int rows, int K);
  void fp4(const std::string& prefix, LinearFp4& l, int out, int in, int glu = 0, size_t* offs = nullptr);
};

}  // namespace glimmer
}  // namespace q27
