// Q8_0 matrices (gguf.cu's tiled layout) as int8 rows with one fp32 scale per 128 values (gemm_i8b): passes of
// many tokens. With Q8_0's own scale per 32 values the tensor cores' sums are converted and scaled four times as often,
// which is what limits such a product; a block takes the largest of its scales, so a value's error grows from 1/254 of
// the largest value among 32 to 1/254 of the largest among 128.
#include "common.h"
#include "kernels.h"
#include "kernels_dev.cuh"
#include "launch.cuh"
#include "mma.cuh"

namespace q27 {
namespace {

constexpr int kUnit = 272;  // 256 values of a Q8_0 row: 8 f16 scales, 256 codes

// Block (16 rows of the tiled layout, 256 of their values), a warp per two rows, so every address is a constant away from
// the block's. tied: i8b_tied scales for the two blocks of 128. A lane rescales 4 codes of each: c d / s for the block's
// scale s, the largest of its four; the sum with 1.5 x 2^23 leaves the rounded value in the low byte
// (never 128: d is the largest magnitude / 127, so not negative).
__global__ void __launch_bounds__(256) gg_q8_to_i8b_kernel(const uint8_t* w, int K, int8_t* out, float* scale, bool tied) {
  pdl_trigger();
  pdl_wait();
  constexpr int kRows = 2;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, col = blockIdx.y, units = K / 256;
  const int row = blockIdx.x * 16 + warp * kRows;
  const uint8_t* unit = w + ((int64_t(blockIdx.x) * units + col) * 16 + warp * kRows) * kUnit;
  int8_t* o = out + int64_t(row) * K + col * 256 + 4 * lane;
  float* sc = scale + i8b_at(row, 2 * col, 2 * units);
  float d[kRows][2];
  uint32_t v[kRows][2];
#pragma unroll
  for (int r = 0; r < kRows; r++)
#pragma unroll
    for (int b = 0; b < 2; b++) {
      d[r][b] = __half2float(reinterpret_cast<const __half*>(unit + r * kUnit)[4 * b + lane / 8]);
      v[r][b] = *reinterpret_cast<const uint32_t*>(unit + r * kUnit + 16 + 128 * b + 4 * lane);
    }
#pragma unroll
  for (int r = 0; r < kRows; r++) {
    float s[2];
#pragma unroll
    for (int b = 0; b < 2; b++) {
      s[b] = fmaxf(fabsf(d[r][b]), __shfl_xor_sync(0xffffffffu, fabsf(d[r][b]), 16));
      s[b] = fmaxf(s[b], __shfl_xor_sync(0xffffffffu, s[b], 8));
    }
    const float s0 = s[0];
    if (tied) s[0] = i8b_tied(s0, s[1]), s[1] = i8b_tied(s[1], s0);
#pragma unroll
    for (int b = 0; b < 2; b++) {
      const float f = s[b] > 0.f ? d[r][b] * rcp_ftz(s[b]) : 0.f;
      uint32_t c[4];
#pragma unroll
      for (int i = 0; i < 4; i++) c[i] = __float_as_uint(fmaf(float(int8_t(v[r][b] >> (8 * i))), f, 12582912.f));
      *reinterpret_cast<uint32_t*>(o + r * K + 128 * b) =
          __byte_perm(__byte_perm(c[0], c[1], 0x0040), __byte_perm(c[2], c[3], 0x0040), 0x5410);
      if (lane == 0) sc[128 * b + r] = s[b];
    }
  }
}

}  // namespace

void gg_q8_to_i8b(const uint8_t* w, int N, int K, int8_t* out, float* scale, cudaStream_t s, bool tied) {
  Q27_CHECK(K % 256 == 0, "gg_q8_to_i8b: K must be a multiple of 256");
  Q27_CHECK(N % 16 == 0, "gg_q8_to_i8b: N must be a multiple of 16");
  launch_pdl(gg_q8_to_i8b_kernel, dim3(N / 16, K / 256), dim3(256), 0, s, w, K, out, scale, tied);
  Q27_CUDA(cudaGetLastError());
}

}  // namespace q27
