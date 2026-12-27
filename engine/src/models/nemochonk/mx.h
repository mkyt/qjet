// Matrix products of the release's formats (mx.cu): weights in MXFP8 (E4M3 codes, a power-of-two scale per 32 values),
// MXFP4 (E2M1 codes, the same scales) or BF16, against MXFP8 (BF16 for BF16 weights) activations, on the FP8
// (BF16) tensor cores. One kernel for decode, prefill and the routed experts: K is summed in segments of mx_seg
// values, the segments in order, whether one CTA runs them all or many CTAs share them, so a row's outputs depend on
// neither the rows beside it nor the launch.
#pragma once

#include <cstdint>

#include "common.h"
#include "kernels.h"

namespace q27::nc {

enum class Mx : int { W8 = 0, W4 = 1, B16 = 2 };

constexpr int mx_seg(Mx f) { return f == Mx::B16 ? 256 : 512; }
// The device layout: tiles of 16 rows, each the K / 32 steps' codes (a step: 16 x 32 values ordered as the 32 lanes'
// MMA fragments) then its scales (4 steps a word, [K / 128][16 rows]). N a multiple of 16, K of 128.
constexpr int64_t mx_step_bytes(Mx f) { return f == Mx::W8 ? 512 : f == Mx::W4 ? 256 : 1024; }
constexpr int64_t mx_tile_bytes(Mx f, int64_t K) { return K / 32 * (mx_step_bytes(f) + (f == Mx::B16 ? 0 : 16)); }
constexpr int64_t mx_bytes(Mx f, int64_t N, int64_t K) { return N / 16 * mx_tile_bytes(f, K); }

// Rows as a checkpoint stores them -> the device layout (rows a multiple of 16; all pointers device-accessible).
enum class MxSrc : int {
  BF16 = 0,      // BF16 values; W8: scales [rows][K / 32] E8M0, or null: the smallest that keeps a block within 448
  MXFP4 = 1,     // E2M1 codes [rows][K / 2] (the low nibble first), scales [rows][K / 32] E8M0
  GGML_MXFP4 = 2 // ggml's blocks of 17 bytes: the scale, then value j in the low and j + 16 in the high nibble of byte j
};
void mx_tile(Mx f, MxSrc from, const uint8_t* src, const uint8_t* scales, int64_t rows, int K, uint8_t* dst,
             cudaStream_t s);
// The layout of an expert's second MXFP4 matrix: its activations are mostly 0 (expert_math.h's function after the first
// one), and a step reads the columns of the others only, on the GPU (step.cu) and on the CPU (cpu_experts.h). So a
// column's values lie together. Pieces of 128 rows (8 tiles), each K / 32 records of a step: its scales [128 rows], then
// byte p = 0 .. 31 of the tiles' register r in 64 bytes [8 tiles][8 registers] (a cache line; 64 rows: a sector of the
// GPU's). As many bytes as the tiles. Byte p's column of the step: p / 8 * 4 + p % 4, and 16 more when p % 8 > 3.
constexpr int kColRows = 128, kColRecord = 128 + 32 * 64;
// `n` matrices of tiles -> by columns, each `stride` bytes after the one before.
void mx_columns(int n, int N, int K, const uint8_t* src, uint8_t* dst, int64_t stride, cudaStream_t s);

// Activations of the products: codes [rows][K] and scales [rows][K / 32] (E8M0), or BF16 rows.
struct MxAct {
  uint8_t* q = nullptr;
  uint8_t* e = nullptr;
  bf16* b = nullptr;
  int8_t* i = nullptr;    // int8 blocks of 32 (the MXFP4 products': expert_math.h) and their scales (E8M0)
  uint8_t* ie = nullptr;
};
void mx_quant(const float* x, int64_t ld, int rows, int K, const MxAct& a, cudaStream_t s);  // (fills what is set)

// d = a . w^T for `rows` rows. Few rows: the segments are split over CTAs and part gets the partials [splits][rows][N]
// (the return value: the splits; mx_ops add them in order), with 1 split part is the product.
int mx_splits(Mx f, int rows, int K);
int mx_gemm(Mx f, int rows, int N, int K, const MxAct& a, const uint8_t* w, float* part, cudaStream_t s);
// Routed experts: tab [experts] the device-readable address of each expert's matrix (VRAM or mapped host memory).
// _each: assignment i on its own CTAs, expert eids[i], activation row i / div. _grouped: rows grouped by expert
// (tiles {expert, first row, end row}, -1: unused; at most kMxGroupRows rows each), activation row map[r] (null: r).
constexpr int kMxGroupRows = 128;
// columns: the matrices lie by columns. (_each: experts whose matrix lies in skip .. + skip_bytes are left out.)
int mx_experts_each(Mx f, int n, int N, int K, const MxAct& a, int div, const int32_t* eids, const uint8_t* const* tab,
                    float* part, cudaStream_t s, bool columns = false, const uint8_t* skip = nullptr, size_t skip_bytes = 0);
void mx_experts_grouped(Mx f, int ntiles, int N, int K, const MxAct& a, const int32_t* map, const int4* tiles,
                        const uint8_t* const* tab, float* d, cudaStream_t s, bool columns = false);

}  // namespace q27::nc
