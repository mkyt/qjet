// lora.h's kernels: x -> z = A x -> out += B z.
#include "lora.h"

#include "common.h"
#include "kernels_dev.cuh"
#include "launch.cuh"

namespace q27 {
namespace {

constexpr int kFew = 64;  // rows from which the tensor cores pay for B
constexpr int kLoraThreads = 256;
constexpr int kMaxRanks = 1024;  // (lora_up_kernel: 32 KiB of shared memory)

// The 16 values of row t from column 16 g.
template <int kKind>
__device__ __forceinline__ void act16(const LoraAct& a, int K, int t, int g, float* v) {
  if constexpr (kKind == LoraAct::kFloat) {
    const float4* p = reinterpret_cast<const float4*>(static_cast<const float*>(a.x) + int64_t(t) * K + 16 * g);
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const float4 f = p[i];
      v[4 * i] = f.x, v[4 * i + 1] = f.y, v[4 * i + 2] = f.z, v[4 * i + 3] = f.w;
    }
  } else if constexpr (kKind == LoraAct::kBf16) {
    const bf16* p = static_cast<const bf16*>(a.x) + int64_t(t) * K + 16 * g;
#pragma unroll
    for (int i = 0; i < 16; i++) v[i] = __bfloat162float(p[i]);
  } else if constexpr (kKind == LoraAct::kFp4) {
#pragma unroll
    for (int i = 0; i < 16; i++) v[i] = 0.f;
    const float s = a.scale * (a.row_scale ? a.row_scale[t] : 1.f);
    for (int term = 0; term < (a.row2 > 0 ? 2 : 1); term++) {
      const int64_t row = term ? a.row2 + t : t;
      const uint2 q = *reinterpret_cast<const uint2*>(static_cast<const uint8_t*>(a.x) + row * (K / 2) + 8 * g);
      const float sf = s * float(__half(__nv_cvt_fp8_to_halfraw(a.sf[sf_offset(row, g, K / 16)], __NV_E4M3)));
#pragma unroll
      for (int i = 0; i < 16; i++) v[i] += sf * kE2m1Values[((i < 8 ? q.x : q.y) >> (4 * (i % 8))) & 15];
    }
  } else if constexpr (kKind == LoraAct::kFp4x2) {
#pragma unroll
    for (int i = 0; i < 16; i++) v[i] = 0.f;
    for (int term = 0; term < 2; term++) {
      const int64_t row = 2 * int64_t(t) + term;
      const uint2 q = *reinterpret_cast<const uint2*>(static_cast<const uint8_t*>(a.x) + row * (K / 2) + 8 * g);
      const float sf = a.scale * float(__half(__nv_cvt_fp8_to_halfraw(a.sf[row * (K / 16) + g], __NV_E4M3)));
#pragma unroll
      for (int i = 0; i < 16; i++) v[i] += sf * kE2m1Values[((i < 8 ? q.x : q.y) >> (4 * (i % 8))) & 15];
    }
  } else if constexpr (kKind == LoraAct::kFp8) {
    const uint4 q = *reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(a.x) + int64_t(t) * K + 16 * g);
    const float s = a.scale * (a.row_scale ? a.row_scale[t] : 1.f);
    const uint32_t w[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
    for (int i = 0; i < 16; i++)
      v[i] = s * float(__half(__nv_cvt_fp8_to_halfraw(__nv_fp8_storage_t(w[i / 4] >> (8 * (i % 4))), __NV_E4M3)));
  } else {
    const uint4 q = *reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(a.x) + int64_t(t) * K + 16 * g);
    const float d = kKind == LoraAct::kI8b ? a.row_scale[i8b_at(t, g / 8, K / 128)] : a.ds[int64_t(t) * (K / 32) + g / 2].x;
    const uint32_t w[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
    for (int i = 0; i < 16; i++) v[i] = d * float(int8_t(w[i / 4] >> (8 * (i % 4))));
  }
}

// z[t][q] = a[q] . x[t]: a CTA per kRows rows and eight ranks (rows share the reads of A; a few rows run
// faster one by one). A matrix of few ranks has
// too few output tiles for the BF16 GEMM, so this runs for every T; a row's sum does not depend on the rows beside it.
template <int kKind, int kRows>
__global__ void __launch_bounds__(kLoraThreads) lora_down_kernel(LoraAct x, int T, int K, int R, const bf16* a, float* z) {
  pdl_trigger();
  pdl_wait();
  const int t0 = kRows * blockIdx.x, tn = kRows == 1 ? 1 : min(kRows, T - t0), q0 = 8 * blockIdx.y, tid = threadIdx.x;
  __shared__ float red[8 * kRows][kLoraThreads / 32];
  float acc[kRows][8] = {};
  for (int g = tid; g < K / 16; g += kLoraThreads) {
    float v[kRows][16];
#pragma unroll
    for (int t = 0; t < kRows; t++)
      if (t < tn) act16<kKind>(x, K, t0 + t, g, v[t]);
#pragma unroll
    for (int q = 0; q < 8; q++) {
      const uint4* p = reinterpret_cast<const uint4*>(a + int64_t(q0 + q) * K + 16 * g);
      const uint4 w[2] = {p[0], p[1]};
      const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(w);
      float2 f[8];
#pragma unroll
      for (int i = 0; i < 8; i++) f[i] = __bfloat1622float2(h[i]);
#pragma unroll
      for (int t = 0; t < kRows; t++) {
        if (t >= tn) break;
#pragma unroll
        for (int i = 0; i < 8; i++)
          acc[t][q] = fmaf(v[t][2 * i], f[i].x, acc[t][q]), acc[t][q] = fmaf(v[t][2 * i + 1], f[i].y, acc[t][q]);
      }
    }
  }
#pragma unroll
  for (int t = 0; t < kRows; t++) {
    if (t >= tn) break;
#pragma unroll
    for (int q = 0; q < 8; q++) {
      for (int o = 16; o > 0; o >>= 1) acc[t][q] += __shfl_xor_sync(0xffffffffu, acc[t][q], o);
      if (tid % 32 == 0) red[8 * t + q][tid / 32] = acc[t][q];
    }
  }
  __syncthreads();
  if (tid < 8 * tn) {
    float sum = 0.f;
#pragma unroll
    for (int w = 0; w < kLoraThreads / 32; w++) sum += red[tid][w];
    z[int64_t(t0 + tid / 8) * R + q0 + tid % 8] = sum;
  }
}

// out[t][n] += b[n] . z[t]: a CTA per 256 outputs and eight rows. b's rows rb apart.
__global__ void __launch_bounds__(kLoraThreads) lora_up_kernel(const float* z, int T, int N, int R, const bf16* b, int rb,
                                                               float* out, int64_t ld) {
  pdl_trigger();
  pdl_wait();
  extern __shared__ float sz[];  // [8][R]
  const int t0 = 8 * blockIdx.y, tn = min(8, T - t0);
  for (int i = threadIdx.x; i < tn * R; i += blockDim.x) sz[i] = z[int64_t(t0) * R + i];
  __syncthreads();
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n >= N) return;
  const uint4* p = reinterpret_cast<const uint4*>(b + int64_t(n) * rb);
  float acc[8] = {};
  for (int g = 0; g < R / 8; g++) {
    const uint4 w = p[g];
    const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&w);
    float f[8];
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const float2 e = __bfloat1622float2(h[i]);
      f[2 * i] = e.x, f[2 * i + 1] = e.y;
    }
#pragma unroll
    for (int t = 0; t < 8; t++) {
      if (t >= tn) break;
      const float* zt = sz + t * R + 8 * g;
#pragma unroll
      for (int i = 0; i < 8; i++) acc[t] = fmaf(zt[i], f[i], acc[t]);
    }
  }
#pragma unroll
  for (int t = 0; t < 8; t++) {
    if (t >= tn) break;
    out[int64_t(t0 + t) * ld + n] += acc[t];
  }
}

// lora_up_kernel into a verify's a | b rows: a CTA per row.
__global__ void lora_up_ab_kernel(const float* z, int N, int R, const bf16* b, int rb, GdnSpec sp) {
  pdl_trigger();
  pdl_wait();
  const int t = blockIdx.x, n = threadIdx.x;
  if (n >= N) return;
  int ln = 0;
  if (sp.lanes > 0) {
    const LaneRows lr = sp.lr.live();
    if (t >= lr.total()) return;
    ln = lr.lane(t);
  }
  float* ab = sp.par[ln] ? sp.ab[1] : sp.ab[0];
  float acc = 0.f;
  for (int q = 0; q < R; q++) acc = fmaf(z[int64_t(t) * R + q], __bfloat162float(b[int64_t(n) * rb + q]), acc);
  ab[int64_t(t) * N + n] += acc;
}

__global__ void to_bf16_kernel(const float* x, int64_t n, bf16* out) {
  pdl_trigger();
  pdl_wait();
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += int64_t(gridDim.x) * blockDim.x)
    out[i] = __float2bfloat16(x[i]);
}

template <class F>
void by_kind(int kind, F f) {
  switch (kind) {
    case LoraAct::kFloat: f(std::integral_constant<int, LoraAct::kFloat>{}); break;
    case LoraAct::kBf16: f(std::integral_constant<int, LoraAct::kBf16>{}); break;
    case LoraAct::kFp4: f(std::integral_constant<int, LoraAct::kFp4>{}); break;
    case LoraAct::kFp8: f(std::integral_constant<int, LoraAct::kFp8>{}); break;
    case LoraAct::kI8b: f(std::integral_constant<int, LoraAct::kI8b>{}); break;
    case LoraAct::kFp4x2: f(std::integral_constant<int, LoraAct::kFp4x2>{}); break;
    default: f(std::integral_constant<int, LoraAct::kQ8_1>{});
  }
}

// z [T][ranks], of the ranks from `first`.
void down(const LoraMat& m, int first, int ranks, const LoraAct& x, int T, float* z, cudaStream_t s) {
  by_kind(x.kind, [&](auto k) {
    const int rows = T > kFew ? 4 : 1;
    launch_pdl(rows == 4 ? lora_down_kernel<decltype(k)::value, 4> : lora_down_kernel<decltype(k)::value, 1>,
               dim3((T + rows - 1) / rows, ranks / 8), dim3(kLoraThreads), 0, s, x, T,
               m.in, ranks, m.a + int64_t(first) * m.in, z);
  });
}

int blocks(int64_t threads) { return int(std::min<int64_t>((threads + 255) / 256, 2048)); }

}  // namespace

size_t lora_ws_bytes(int T, int rank) {
  return size_t(round_up(int64_t(T) * rank * 4, 256)) + size_t(T) * size_t(rank) * 2;
}

void lora_apply(const LoraMat& m, const LoraAct& x, int T, float* out, int64_t ldout, void* ws,
                cudaStream_t s, bool per_row) {
  if (!m || T <= 0) return;
  Q27_CHECK(m.in % 32 == 0 && m.r % 8 == 0 && m.rb % 8 == 0 && m.first % 8 == 0, "lora_apply: shape");
  Q27_CHECK(m.r <= kMaxRanks, "LoRA adapters: too many ranks on one matrix");
  float* z = static_cast<float*>(ws);
  if (per_row || T <= kFew || m.out % 8 || ldout != m.out) {
    down(m, m.first, m.r, x, T, z, s);
    launch_pdl(lora_up_kernel, dim3((m.out + kLoraThreads - 1) / kLoraThreads, (T + 7) / 8), dim3(kLoraThreads),
               size_t(8) * m.r * 4, s, z, T, m.out, m.r, m.b + m.first, m.rb, out, ldout);
  } else {  // (every rank of B: those of other rows are zero in these)
    down(m, 0, m.rb, x, T, z, s);
    const int64_t n = int64_t(T) * m.rb;
    bf16* zb = reinterpret_cast<bf16*>(static_cast<char*>(ws) + round_up(n * 4, 256));
    launch_pdl(to_bf16_kernel, dim3(blocks(n)), dim3(256), 0, s, z, n, zb);
    gemm_bf16(T, m.out, m.rb, zb, m.b, 1.f, out, 1.f, out, s);
  }
  Q27_CUDA(cudaGetLastError());
}

void lora_apply_ab(const LoraMat& m, const float* h, int T, const GdnSpec& sp, void* ws, cudaStream_t s) {
  if (!m || T <= 0) return;
  LoraAct x;
  x.x = h;
  float* z = static_cast<float*>(ws);
  down(m, m.first, m.r, x, T, z, s);
  launch_pdl(lora_up_ab_kernel, dim3(T), dim3(128), 0, s, z, m.out, m.r, m.b + m.first, m.rb, sp);
  Q27_CUDA(cudaGetLastError());
}

}  // namespace q27
