// Muse Glimmer's vision tower (PU-17): images' 14x14 patches -> one embedding row of the language model per 2x2 block.
// The checkpoint's export: attention projections and fc2 in MXFP8 (e4m3, an e8m0 scale per 32 weights), fc1 in
// W4A16 NVFP4, the patch embedding, adapter and projection in BF16. Each layer's matrices are dequantized to BF16
// (exact) just before the layer and multiplied on BF16 tensor cores with BF16 activations (the reference's numerics
// with the dequantized weights; SGLang quantizes the activations to MXFP8 too). Residual stream in fp32, LayerNorm and
// softmax in fp32, every module's output rounded to BF16 as the reference's BF16 modules.
//
// Per frame of gh x gw patches (an image, or a video's group of two frames): patch embedding + the 32 x 32 position
// table resampled bilinearly (align_corners false, zero padding, i-j indexing), LayerNorm, 50 pre-LN blocks (window
// attention within 32 x 32 patch windows, full attention over the frame every 4th block and the last), LayerNorm, the
// 2x2 blocks folded into rows of 6144 (channel-major: element c * 4 + k of block patch k), the adapter (fc1, GELU,
// fc2, GELU), the projection to 6656 and an RMSNorm without weight. Rows run in window order throughout (attention is
// over sets of rows; the 2D RoPE takes each patch's own column and row, + 1).
#pragma once

#include <cstddef>
#include <cstdint>

#include "ops.h"

namespace q27 {
namespace glimmer {

namespace gv {
constexpr int kHidden = 1536;
constexpr int kHeads = 16;
constexpr int kHeadDim = 96;
constexpr int kLayers = 50;
constexpr int kInter = 8960;
constexpr int kPatch = 14;
constexpr int kPatchDim = 2 * 3 * kPatch * kPatch;  // 1176: temporal 2 x channels x 14 x 14
constexpr int kMerge = 2;
constexpr int kMergedDim = kHidden * kMerge * kMerge;  // 6144
constexpr int kPosSide = 32;
constexpr int kWindow = 32;  // window attention: 32 x 32 patches
constexpr int kAdapter = 4096;
constexpr int kOut = 6656;  // the language model's hidden size
constexpr int kVideoPool = 2;  // a video's tower output: 2 x 2 patches averaged before the fold (video_compression_ratio 4)
constexpr bool is_full(int i) { return i % 4 == 3 || i == kLayers - 1; }
}  // namespace gv

struct Mx8 {  // MXFP8 rows: e4m3 [out][in], e8m0 [out][in / 32]
  const uint8_t* w = nullptr;
  const uint8_t* sc = nullptr;
  int out = 0, in = 0;
};

struct VisionLayer {
  const bf16 *ln1_w = nullptr, *ln1_b = nullptr, *ln2_w = nullptr, *ln2_b = nullptr;
  const bf16 *q_b = nullptr, *k_b = nullptr, *v_b = nullptr, *proj_b = nullptr, *fc1_b = nullptr, *fc2_b = nullptr;
  Mx8 q, k, v, proj, fc2;
  Fp4Rows fc1;
  Mx8 fc1_m;  // (an mmproj GGUF's fc1, quantized at load as the others: used when set)
  // The layer's quantized matrices as one span (q.w .. fc2.sc): VISION=host copies it to the device per layer.
  const char* span = nullptr;
  size_t span_bytes = 0;
};

struct VisionWeights {
  bool host = false;  // the layers' quantized matrices in pinned host memory (VISION=host)
  const bf16 *patch = nullptr, *pos = nullptr;  // [1536][1176], [1024][1536]
  const bf16 *ln_pre_w = nullptr, *ln_pre_b = nullptr, *ln_post_w = nullptr, *ln_post_b = nullptr;
  const bf16 *ad_fc1 = nullptr, *ad_fc2 = nullptr, *proj = nullptr;  // [4096][6144], [4096][4096], [6656][4096]
  VisionLayer layers[gv::kLayers];
  size_t max_span = 0;
};

// BF16 rows x [out][in] (in a multiple of 32) -> MXFP8: per 32 values the largest power of two scale that does not
// clip them (an mmproj GGUF's matrices at load).
void mx8_quant(const bf16* x, int64_t out, int64_t in, uint8_t* w, uint8_t* sc, cudaStream_t s);

// Device workspace for up to max_patches patches (host: with two staging areas of max_span bytes).
size_t vision_ws_bytes(int max_patches, bool host, size_t max_span);

// The pixels of n frames of the same gh x gw patch grid: the resized images [gh * 14][gw * 14][3] uint8 (host),
// normalized on the device as the processor does ((v - mean) / std, fp32); rgb2 (a video's second frame of a group)
// nullptr: rgb again (an image fills both temporal slices).
struct VisionFrame {
  const uint8_t* rgb = nullptr;
  const uint8_t* rgb2 = nullptr;
  float mean[3] = {}, std[3] = {};
};

// Encodes n frames of one gh x gw patch grid (multiples of 2 * pool) in one pass: out [n][gh * gw / (4 pool^2)][6656]
// BF16 (device memory or a UVA pointer to pinned host memory). pool 2 (a video's pairs of frames): ln_post's rows
// averaged over 2 x 2 patches (in FP32, rounded to BF16) before the fold, as SGLang's and vLLM's _pool_video_features.
// Synchronous with respect to the frames' host memory.
void vision_encode(const VisionWeights& w, const VisionFrame* frames, int n, int gh, int gw, bf16* out, void* ws,
                   size_t ws_bytes, cudaStream_t s, int pool = 1);

// x[t] = float(table[rows[t]]) for the rows t < T with rows[t] >= 0 (the image rows of a prompt chunk; x [T][6656]).
void put_image_rows(float* x, const int32_t* rows, int T, const bf16* table, cudaStream_t s);

}  // namespace glimmer
}  // namespace q27
