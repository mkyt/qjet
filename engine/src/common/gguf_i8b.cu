// Q8_0 matrices (gguf.cu's tiled layout) as int8 rows with one fp32 scale per 128 values (gemm_i8b): passes of
// many tokens. With Q8_0's own scale per 32 values the tensor cores' sums are converted and scaled four times as often,
// which is what limits such a product; a block takes the largest of its scales, so a value's error grows from 1/254 of
// the largest value among 32 to 1/254 of the largest among 128.
#include "common.h"
#include "kernels.h"
#include "kernels_dev.cuh"
#include "launch.cuh"

namespace q27 {
namespace {

constexpr int kUnit = 272;  // 256 values of a Q8_0 row: 8 f16 scales, 256 codes

// tied: i8b_tied scales for the two blocks of each 256 values. A warp per block of 128 values; kLoop blocks a warp, kAhead of them in flight.
constexpr int kLoop = 4, kAhead = 4;
__global__ void __launch_bounds__(256) gg_q8_to_i8b_kernel(const uint8_t* w, int N, int K, int8_t* out, float* scale, bool tied) {
  pdl_trigger();
  pdl_wait();
  const int nb = K / 128, lane = threadIdx.x % 32;
  const int64_t i0 = (int64_t(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32) * kLoop, n = int64_t(N) * nb;
#pragma unroll 1
  for (int i1 = 0; i1 < kLoop; i1 += kAhead) {
    float d[kAhead], e[kAhead];  // the scale of the lane's values; one of the other block of the 256
    uint32_t v[kAhead];  // 4 codes
    int64_t row[kAhead];
    int blk[kAhead];
#pragma unroll
    for (int u = 0; u < kAhead; u++) {
      const int64_t i = min(i0 + i1 + u, n - 1);  // (past the end: the last block again)
      row[u] = i / nb, blk[u] = int(i - row[u] * nb);
      const int first = blk[u] * 4, at = first % 8;  // its first Q8_0 block, there in the unit
      const uint8_t* p = w + ((row[u] / 16) * (K / 256) + first / 8) * 16 * kUnit + (row[u] % 16) * kUnit;
      const __half* ds = reinterpret_cast<const __half*>(p) + at;
      d[u] = __half2float(ds[lane / 8]);
      e[u] = tied ? __half2float(ds[lane / 8 + (at ? -4 : 4)]) : 0.f;
      v[u] = reinterpret_cast<const uint32_t*>(p + 16 + at * 32)[lane];
    }
#pragma unroll
    for (int u = 0; u < kAhead; u++) {
      auto largest = [](float x) {  // of the block's four (Q8_0: the largest code is 127)
        x = fmaxf(fabsf(x), __shfl_xor_sync(0xffffffffu, fabsf(x), 16));
        return fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 8));
      };
      float s = largest(d[u]);
      if (tied) s = i8b_tied(s, largest(e[u]));
      const float f = s > 0.f ? d[u] / s : 0.f;
      uint32_t o = 0;
#pragma unroll
      for (int c = 0; c < 4; c++) o |= (uint32_t(min(__float2int_rn(float(int8_t(v[u] >> (8 * c))) * f), 127)) & 255u) << (8 * c);
      reinterpret_cast<uint32_t*>(out + row[u] * K + blk[u] * 128)[lane] = o;
      if (lane == 0) scale[i8b_at(row[u], blk[u], nb)] = s;
    }
  }
}

}  // namespace

void gg_q8_to_i8b(const uint8_t* w, int N, int K, int8_t* out, float* scale, cudaStream_t s, bool tied) {
  Q27_CHECK(K % 256 == 0, "gg_q8_to_i8b: K must be a multiple of 256");
  const unsigned grid = unsigned((int64_t(N) * (K / 128) + 8 * kLoop - 1) / (8 * kLoop));
  launch_pdl(gg_q8_to_i8b_kernel, dim3(grid), dim3(256), 0, s, w, N, K, out, scale, tied);
  Q27_CUDA(cudaGetLastError());
}

}  // namespace q27
