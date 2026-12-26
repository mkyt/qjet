// NemoChonk's vision tower (Pixtral's): an image's 14 x 14 patches -> one embedding row of the language model per 2 x 2
// block (reference/nemochonk/vision.py). 30 pre-RMSNorm blocks of full attention with a 2D RoPE and a SiLU GLU, no biases;
// then an RMSNorm, the 2 x 2 blocks folded (element c * 4 + k of block patch k) and merged to 2048 values, and the
// adapter (w_in, tanh GELU, w_out). BF16 weights and activations, the residual stream and the norms in fp32.
//
// The weights (3.3 GB) stay out of VRAM: a tower source gives them span by span, in the order they are used (vision.cc:
// from the checkpoint's file, or from pinned host memory).
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "kernels.h"
#include "nemochonk.h"
#include "safetensors.h"

namespace q27::nc {

namespace pv {
constexpr int kHidden = 2048, kHeads = 16, kHeadDim = 128, kLayers = 30, kInter = 6144;
constexpr int kPatch = 14, kPatchDim = 3 * kPatch * kPatch;  // 588: channel, y, x
constexpr int kPatchPad = 592;                               // (zero columns up to a multiple of 16)
constexpr int kMergedDim = 4 * kHidden, kOut = NemoChonk95B::kHidden;
constexpr int kCell = 2 * kPatch, kMaxSide = 1540, kMaxPatches = (kMaxSide / kPatch) * (kMaxSide / kPatch);
constexpr float kEps = 1e-5f, kTheta = 10000.f;

// The spans, BF16 row-major matrices [out][in] one after the other: the patch embedding and its norm; a layer's
// (attention_norm, ffn_norm, q | k | v, o, w1 | w3, w2); the end's (norm, merging layer, w_in, w_out).
constexpr int kSpans = kLayers + 2;
constexpr int64_t kM = int64_t(kHidden) * kHidden, kF = int64_t(kInter) * kHidden;
constexpr int64_t kFirstValues = int64_t(kHidden) * kPatchPad + kHidden;
constexpr int64_t kLayerValues = 2 * kHidden + 4 * kM + 3 * kF;
constexpr int64_t kLastValues = kHidden + int64_t(kHidden) * kMergedDim + int64_t(kOut) * kHidden + int64_t(kOut) * kOut;
constexpr int64_t span_values(int k) { return k == 0 ? kFirstValues : k <= kLayers ? kLayerValues : kLastValues; }
}  // namespace pv

// Spans 0 .. kSpans - 1 in order: get(k) waits for span k in pinned host memory; release(k, s): its upload is queued on s.
struct TowerSource {
  virtual ~TowerSource() = default;
  virtual const bf16* get(int k) = 0;
  virtual void release(int k, cudaStream_t s) = 0;
};

// The tower's tensors: the release's, or the mmproj GGUF's of a model GGUF (mmproj.h).
class TowerFile {
 public:
  explicit TowerFile(const std::string& model);
  void read(int k, bf16* dst) const;  // span k (QJET_LOAD_THREADS threads)

 private:
  struct Part {
    std::string name;
    int out, in, ld;  // (rows of ld values in the span)
  };
  std::vector<Part> parts(int k) const;
  std::unique_ptr<SafeTensors> file_;
  bool gguf_ = false;
};
std::unique_ptr<TowerSource> host_tower(const TowerFile& f);  // all of it in pinned host memory
std::unique_ptr<TowerSource> disk_tower(const TowerFile& f);  // read as it is used (one pass)

size_t vision_ws_bytes(int max_patches);

// patches [gh * gw][kPatchPad] BF16 (raster order, host) -> rows of kOut BF16 at out + r (gw / 2 + 1) + c for the block (r, c):
// the columns gw / 2 (the image's line ends) are left alone. out: a device pointer (of the pinned image table).
void vision_encode(TowerSource& w, const bf16* patches, int gh, int gw, bf16* out, void* ws, size_t ws_bytes, cudaStream_t s);

// mistral_common's preprocessing: the image [h][w][3] resized to [H][W] as cv2.INTER_AREA does for float images (the mean of
// the area when both sides shrink, else its linear kind), normalized, in patches [(H / 14) (W / 14)][kPatchPad].
void image_patches(const uint8_t* rgb, int h, int w, int H, int W, const float* mean, const float* std, bf16* out);

}  // namespace q27::nc
