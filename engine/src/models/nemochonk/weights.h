// NemoChonk's checkpoints under one set of names (weights.cc): a GGUF (one file or a split one; llama.cpp's architecture
// nemochonk) or the release (Mistral's params.json and consolidated-*.safetensors). The names, shapes and row orders are
// the GGUF's (reference/nemochonk/weights.py).
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "kernels.h"
#include "mx.h"
#include "safetensors.h"

namespace q27::nc {

// A matrix on the device: rows N (padded to a multiple of 16), columns K, in mx.h's formats or a GGUF block type.
struct Linear {
  bool mx = true;
  Mx f = Mx::B16;
  GgType gt = GgType::kQ8_0;
  int N = 0, K = 0;
  const uint8_t* w = nullptr;
  bool same_format(const Linear& o) const { return mx == o.mx && (mx ? f == o.f : gt == o.gt) && K == o.K; }
  int64_t bytes() const { return mx ? mx_bytes(f, N, K) : gg_tiled_bytes(gt, N, K); }
};

class Weights {
 public:
  explicit Weights(const std::string& path);
  ~Weights();
  bool release() const { return release_; }
  bool has(const std::string& name) const;
  // The MTP block of a GGUF without one: llama.cpp's MTP GGUF next to it (the first mtp-*.gguf by name), when there is one.
  void add_mtp(const std::string& model_gguf);
  // The format, rows and columns of a matrix (N not padded; *_exps: one expert's).
  Linear info(const std::string& name) const;
  // A small tensor as fp32 (the residual factors, norms, the convolution ...).
  std::vector<float> f32(const std::string& name, int64_t expect);
  // Rows of `name` tiled at dst (the format of info(); zero rows up to pad).
  void load(const std::string& name, int pad, uint8_t* dst, cudaStream_t s);
  // The token embedding as BF16 rows [vocab][hidden] into host memory.
  void embedding(bf16* dst, int64_t rows, int64_t cols, cudaStream_t s);
  // Experts [e0, e0 + n) of blk.<i>.ffn_{up,down}_exps: read as stored into host memory (n * stored_expert_bytes;
  // QJET_LOAD_THREADS threads; any thread may call it), and from a copy of that on the device tiled one after the other.
  int64_t stored_expert_bytes(int i, bool down) const;
  void read_experts(int i, bool down, int e0, int n, uint8_t* host) const;
  void tile_experts(int i, bool down, int n, const uint8_t* dev, uint8_t* dst, cudaStream_t s) const;
  static constexpr int kExpertBatch = 16;
  void drop_cache() const;
  void free_stage();  // the load-time buffers (allocated again when needed)

 private:
  struct Src {  // a release tensor and how its rows map to the GGUF's
    std::string name;
    int updates = 1;  // rows [head][update][d] stored, [update][head][d] wanted
  };
  Src source(const std::string& name) const;
  const SafeTensors& file(const std::string& name) const;
  void stage(size_t bytes);

  std::vector<std::unique_ptr<SafeTensors>> files_;
  bool release_ = false;
  bool mx_alone_ = true;  // a GGUF whose matrices are all floats or MXFP4: mx.h's formats; else MXFP4 is one of its block types
  std::vector<int> mixer_, ff_;  // release: block -> its sublayers
  std::vector<bool> gdp_;
  uint8_t *host_ = nullptr, *dev_ = nullptr;  // load-time staging
  size_t stage_bytes_ = 0;
};

}  // namespace q27::nc
