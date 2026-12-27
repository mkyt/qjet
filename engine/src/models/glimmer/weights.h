// Muse Glimmer's weights on the device: the W4A16 layers (attention projections, embedding, lm_head) as NVFP4 rows
// with row-major scales (ops.h Fp4Rows), the W4A4 MLP as the shared kernels take it (gate | up interleaved, CUTLASS
// swizzled scales), the norms in BF16. Or a GGUF's (gguf.cc): every matrix as tiled blocks, multiplied with q8_1
// activations; the embedding's rows as in the file in pinned host memory; the mmproj GGUF's vision tower as the
// checkpoint has it (MXFP8, BF16).
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "linear.h"
#include "lora.h"
#include "memory.h"
#include "ops.h"
#include "safetensors.h"
#include "vision.h"

namespace q27 {
namespace glimmer {

// The rows of one or more GGUF matrices of the same input, concatenated: matrices next to each other of one block type
// are one part (one GEMM).
struct GgRows {
  static constexpr int kMaxParts = 4;
  LinearGg part[kMaxParts];
  int row0[kMaxParts] = {};
  int n = 0, rows = 0, K = 0;
  LoraMat lora;  // (of all the rows)
};

struct LayerWeights {
  const bf16 *in_norm = nullptr, *post_attn_norm = nullptr, *pre_ff_norm = nullptr, *post_ff_norm = nullptr;
  Fp4Rows qkvg;  // q | k | v | gate rows (kQkvg), one global scale
  Fp4Rows o;
  LinearFp4 gate, up, down;  // (gate / up: their alphas and the input scale; the weights are gate_up's)
  LinearFp4 gate_up;         // interleaved in blocks of 64 rows (kernels.h glu_row), alpha 1
  GgRows qkvg_g, o_g, glu_g, down_g;  // (a GGUF's, instead: glu_g gate | up)
  LoraMat lora_glu[2];                // (GGUF: glu_g.lora's gate and up, for two block types)
};

class Weights {
 public:
  // Reserves the device regions (checks the shapes against Glimmer30B); load() reads them once dev is committed.
  void plan(const SafeTensors& ckpt, Pool& dev);
  // The vision tower (after plan): the layers' quantized matrices in big (the device pool, or a pinned host pool for
  // VISION=host), the rest on the device.
  void plan_vision(Pool& big);
  // LoRA adapters (lora.h): the modules of every layer, planned into dev; after plan / plan_gguf.
  void plan_lora(LoraSet& set, Pool& dev);
  void load(cudaStream_t s);
  // The same from a GGUF of the model: the embedding's rows in host (pinned). The vision tower from the mmproj GGUF
  // `mmproj`. load() reads either.
  void plan_gguf(const SafeTensors& gg, Pool& dev, Pool& host);
  void plan_mmproj(const std::string& mmproj, Pool& big);

  std::vector<LayerWeights> layers;
  const bf16* final_norm = nullptr;
  Fp4Rows embed, lm_head;
  float out_mult = 0.f;  // config.json output_multiplier
  bool gguf = false;
  GgRows head_g;                      // (GGUF: the lm_head)
  const uint8_t* embed_g = nullptr;   // (GGUF: the embedding's rows of blocks, embed_row_bytes apart, mapped host memory)
  GgType embed_type = GgType::kQ8_0;
  int64_t embed_row_bytes = 0;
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

  // GGUF (gguf.cc): a tensor of a file and where it goes, read in runs of rows.
  enum class GgKind {
    kTile,   // blocks -> the tiled layout
    kRaw,    // rows as in the file, into pinned host memory
    kBf16,   // any float or block type -> BF16 [rows][K], rows dst_ld values apart
    kMx8     // any float or block type -> MXFP8 (e4m3 at off, the scales at off2)
  };
  struct GgJob {
    const SafeTensors* src;
    std::string name;
    GgKind kind;
    int64_t rows, K;
    Pool* pool;
    size_t off, off2 = 0;
    int64_t dst_ld = 0;    // (kBf16; 0: K)
    float add = 0.f;       // (kBf16 of F32: added to every value)
    int head = 0;          // > 0: rows in llama.cpp's rotary order within heads of this many rows, put back in ours
  };
  std::vector<GgJob> gg_jobs_;
  std::unique_ptr<SafeTensors> mmproj_;
  std::vector<std::pair<const SafeTensors*, std::pair<std::string, float>>> gg_consts_;  // tensors of one known value
  void gg_rows(const SafeTensors& gg, const std::vector<std::string>& names, const std::vector<int>& rows, int K,
               GgRows& m, int heads = 0);
  size_t gg_bf16(const SafeTensors& gg, const std::string& name, int64_t rows, int64_t K, const bf16** dst,
                 float add = 0.f, int head = 0);
  void load_gguf(cudaStream_t s);
  void point();  // every planned pointer, once the pools are committed

  size_t tensor(const std::string& name, const void** dst, int sf_rows = 0, int sf_kblocks = 0);
  void scalar(const std::string& name, float* dst) { scalars_.push_back({name, dst}); }
  void rows(const std::vector<std::string>& prefixes, Fp4Rows& m, int rows, int K);
  void fp4(const std::string& prefix, LinearFp4& l, int out, int in, int glu = 0, size_t* offs = nullptr);
};

}  // namespace glimmer
}  // namespace q27
