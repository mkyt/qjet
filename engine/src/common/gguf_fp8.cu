// Q8_0 matrices (gguf.cu's tiled layout) as E4M3 rows with one fp32 scale each (gemm_fp8_scaled):
// passes of many tokens. A row-scaled FP8 product runs at twice the rate of the block-scaled int8 one, whose tensor
// core sums are converted and scaled every 32 values.
#include "kernels.h"
#include "kernels_dev.cuh"
#include "launch.cuh"
#include "mma.cuh"

namespace q27 {
namespace {

constexpr int kUnit = 272;  // 256 values of a Q8_0 row: 8 f16 scales, 256 codes

// 16 codes times s.
__device__ __forceinline__ uint4 fp8x16(uint4 c, float s) {
  const uint32_t in[4] = {c.x, c.y, c.z, c.w};
  uint32_t out[4];
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const uint32_t w = in[i];
    out[i] = fp8x2(float(int8_t(w)) * s, float(int8_t(w >> 8)) * s) |
             fp8x2(float(int8_t(w >> 16)) * s, float(int8_t(w >> 24)) * s) << 16;
  }
  return make_uint4(out[0], out[1], out[2], out[3]);
}

__device__ __forceinline__ const uint8_t* unit(const uint8_t* w, int64_t row, int chunks, int c) {
  return w + ((row / 16) * chunks + c) * 16 * kUnit + (row % 16) * kUnit;
}

// Block per row: the largest |value| / 448 (fp8_row_scale).
__global__ void gg_q8_row_scales_kernel(const uint8_t* w, int K, float* scale) {
  const int row = blockIdx.x, chunks = K / 256;
  float am = 0.f;
  for (int i = threadIdx.x; i < K / 16; i += blockDim.x) {
    const int b = i / 2;  // block of 32
    const uint8_t* u = unit(w, row, chunks, b / 8);
    const float s = fabsf(__half2float(reinterpret_cast<const __half*>(u)[b % 8]));
    const uint4 v = *reinterpret_cast<const uint4*>(u + 16 + (b % 8) * 32 + (i % 2) * 16);
    const int8_t* c = reinterpret_cast<const int8_t*>(&v);
    int m = 0;
#pragma unroll
    for (int j = 0; j < 16; j++) m = max(m, abs(int(c[j])));
    am = fmaxf(am, s * float(m));
  }
  am = block_max(am);
  if (threadIdx.x == 0) scale[row] = fp8_row_scale(am);
}

// A thread per 32 values.
__global__ void gg_q8_to_fp8_kernel(const uint8_t* w, int N, int K, const float* scale, uint8_t* out) {
  const int per = K / 32;
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= int64_t(N) * per) return;
  const int64_t row = i / per;
  const int b = i % per;
  const uint8_t* u = unit(w, row, K / 256, b / 8);
  const float s = __half2float(reinterpret_cast<const __half*>(u)[b % 8]) / scale[row];
  const uint4* c = reinterpret_cast<const uint4*>(u + 16 + (b % 8) * 32);
  uint4* o = reinterpret_cast<uint4*>(out + row * K + b * 32);
  const uint4 c0 = c[0], c1 = c[1];
  o[0] = fp8x16(c0, s), o[1] = fp8x16(c1, s);
}

}  // namespace

void gg_q8_row_scales(const uint8_t* w, int N, int K, float* scale, cudaStream_t s) {
  gg_q8_row_scales_kernel<<<N, 256, 0, s>>>(w, K, scale);
  Q27_CUDA(cudaGetLastError());
}
void gg_q8_to_fp8(const uint8_t* w, int N, int K, const float* scale, uint8_t* out, cudaStream_t s) {
  gg_q8_to_fp8_kernel<<<int((int64_t(N) * (K / 32) + 255) / 256), 256, 0, s>>>(w, N, K, scale, out);
  Q27_CUDA(cudaGetLastError());
}

}  // namespace q27
