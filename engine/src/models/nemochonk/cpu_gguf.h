// Products of matrices of GGUF block types in the device's layout (common/gguf.cu) by q8_1 rows on the CPU, with the bits
// of the GPU's small products (common/gguf_moe.cu gg_moe_grouped_vec_kernel, gg_step.cuh).
#pragma once

#include <cstdint>

#include "kernels.h"

namespace q27::nc {

// A product's sum over K: the chunks of 256 inputs c, c + gg_ks, ... in order, then those gg_ks sums in order. Everywhere
// the same, so that it does not matter who computes it. (A divisor: the warps that share K have as much to do each.)
constexpr int gg_ks(int chunks) { return chunks % 8 == 0 ? 8 : chunks % 4 == 0 ? 4 : chunks % 2 == 0 ? 2 : 1; }

bool gg_cpu_supported(GgType t);
// Tiles (of 16 rows) [t0, t1) of w [.][K] by n rows: codes q[r] [K], factors d[r] [K / 32] -> out[r] [(t1 - t0) * 16].
// n: 4 at most. Needs AVX2, FMA and F16C; vnni: AVX-VNNI too.
void gg_cpu_rows(GgType t, bool vnni, const uint8_t* w, int K, int t0, int t1, int n, const int8_t* const* q, const float* const* d,
                 float* const* out);

// A second matrix by columns, for activations of which the activation function left few (about one in seven): only
// theirs are read and multiplied, from a copy of 4 bits a value. Pieces of kGgColRows rows: per 256 columns the units'
// factors, then per 32 columns the scales' integers and each column's codes, two rows a byte. The results are gg_cpu_rows'
// bit for bit.
constexpr int kGgColRows = 128;
int64_t gg_columns_bytes(GgType t, int K);  // of a piece (0: no such copies, of values of more than 4 bits)
void gg_to_columns(GgType t, const uint8_t* w, int K, int p, uint8_t* o);  // piece p of w (the device's tiles)
// A piece by one row of activations >= 0 -> out[kGgColRows].
void gg_cpu_columns(GgType t, bool vnni, const uint8_t* w, int K, const int8_t* q, const float* d, float* out);

}  // namespace q27::nc
