// The sub-layers' elementwise passes for many tokens (ops.h, "bulk"): the residual h in BF16, the dense products'
// inputs as E4M3 rows with an fp32 scale each (gemm_fp8_scaled). Few tokens (decode, verifies, short prompts) run
// ops.cu's kernels: fp32 residual, q8_1 inputs.
#include <cuda_fp16.h>

#include "kernels_dev.cuh"
#include "launch.cuh"
#include "mma.cuh"
#include "ops.h"
#include "qwen4.h"

namespace q27::qw4 {
namespace {

using M = Qwen4_35B_A3B;
constexpr int kD = M::kHidden, kHD = M::kHc * kD;
constexpr int kT = 256;  // threads: 8 values each of a row of kD

__device__ __forceinline__ float sigmoidf(float x) { return 1.f / (1.f + expf(-x)); }
__device__ __forceinline__ float siluf(float x) { return x / (1.f + expf(-x)); }

__device__ __forceinline__ void load8(const bf16* x, float* v) {
  const uint4 r = *reinterpret_cast<const uint4*>(x);
  const uint32_t w[4] = {r.x, r.y, r.z, r.w};
#pragma unroll
  for (int j = 0; j < 4; j++) v[2 * j] = __uint_as_float(w[j] << 16), v[2 * j + 1] = __uint_as_float(w[j] & 0xffff0000u);
}
__device__ __forceinline__ float4 load4(const float* x) { return *reinterpret_cast<const float4*>(x); }
__device__ __forceinline__ float4 load4(const bf16* x) {
  const uint2 r = *reinterpret_cast<const uint2*>(x);
  return make_float4(__uint_as_float(r.x << 16), __uint_as_float(r.x & 0xffff0000u), __uint_as_float(r.y << 16),
                     __uint_as_float(r.y & 0xffff0000u));
}
__device__ __forceinline__ void load8(const float* x, float* v) {
  const float4 a = reinterpret_cast<const float4*>(x)[0], b = reinterpret_cast<const float4*>(x)[1];
  v[0] = a.x, v[1] = a.y, v[2] = a.z, v[3] = a.w, v[4] = b.x, v[5] = b.y, v[6] = b.z, v[7] = b.w;
}
// Stores v rounded to BF16 and leaves the rounded values in v.
__device__ __forceinline__ void store8(bf16* x, float* v) {
  uint32_t w[4];
#pragma unroll
  for (int j = 0; j < 4; j++) {
    const __nv_bfloat162 b = __floats2bfloat162_rn(v[2 * j], v[2 * j + 1]);
    w[j] = *reinterpret_cast<const uint32_t*>(&b);
    v[2 * j] = __uint_as_float(w[j] << 16), v[2 * j + 1] = __uint_as_float(w[j] & 0xffff0000u);
  }
  *reinterpret_cast<uint4*>(x) = make_uint4(w[0], w[1], w[2], w[3]);
}
__device__ __forceinline__ uint32_t fp8x4(const float* v, float inv) {
  return fp8x2(v[0] * inv, v[1] * inv) | fp8x2(v[2] * inv, v[3] * inv) << 16;
}

// The block's sums of the kHc values of every thread.
__device__ __forceinline__ void block_sums(float (&v)[M::kHc]) {
  __shared__ float red[kT / 32][M::kHc];
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
#pragma unroll
    for (int k = 0; k < M::kHc; k++) v[k] += __shfl_xor_sync(0xffffffffu, v[k], o);
  __syncthreads();
  if (threadIdx.x % 32 < M::kHc) red[threadIdx.x / 32][threadIdx.x % 32] = v[threadIdx.x % 32];
  __syncthreads();
#pragma unroll
  for (int k = 0; k < M::kHc; k++) {
    float s = 0.f;
#pragma unroll
    for (int w = 0; w < kT / 32; w++) s += red[w][k];
    v[k] = s;
  }
}

struct BulkMoe {
  const void* ey;  // the experts' outputs [A][kD]
  const int32_t* slot;
  const float *w, *sh, *sg;
  int sgld;
};
enum { kRead, kDense, kMoeF32, kMoeBf16 };  // nothing to add (h from fp32) | y | the MoE's sum

// Block per token: h += 2 sigmoid(lo[kHcRank + k] / kHc) * y in every stream k, then the next read's RMSNorm (rinv,
// w) and its values as an E4M3 row of kHD.
template <int kKind>
__global__ void __launch_bounds__(kT) bulk_combine_kernel(const float* h32, bf16* h, const float* y, BulkMoe my,
                                                          const float* lo, int ld, const float* w, float eps,
                                                          float* rinv, uint8_t* q, float* qs) {
  pdl_trigger();
  pdl_wait();
  const int64_t t = blockIdx.x;
  const int i0 = threadIdx.x * 8;
  float yv[8] = {};
  if constexpr (kKind == kDense) load8(y + t * kD + i0, yv);
  if constexpr (kKind == kMoeF32 || kKind == kMoeBf16) {
    using E = std::conditional_t<kKind == kMoeBf16, bf16, float>;
    load8(my.sh + t * kD + i0, yv);
    const float g = sigmoidf(my.sg[t * my.sgld]);
#pragma unroll
    for (int j = 0; j < 8; j++) yv[j] *= g;
#pragma unroll
    for (int e = 0; e < M::kExpertsUsed; e++) {
      const float we = my.w[t * M::kExpertsUsed + e];
      float ev[8];
      load8(static_cast<const E*>(my.ey) + int64_t(my.slot[t * M::kExpertsUsed + e]) * kD + i0, ev);
#pragma unroll
      for (int j = 0; j < 8; j++) yv[j] += we * ev[j];
    }
  }
  float v[M::kHc][8], ss[M::kHc];
#pragma unroll
  for (int k = 0; k < M::kHc; k++) {
    const int64_t at = (t * M::kHc + k) * kD + i0;
    if constexpr (kKind == kRead) {
      load8(h32 + at, v[k]);
    } else {
      load8(h + at, v[k]);
      const float c = 2.f * sigmoidf(lo[t * ld + M::kHcRank + k] / M::kHc);
#pragma unroll
      for (int j = 0; j < 8; j++) v[k][j] += c * yv[j];
    }
    store8(h + at, v[k]);
    ss[k] = 0.f;
#pragma unroll
    for (int j = 0; j < 8; j++) ss[k] += v[k][j] * v[k][j];
  }
  block_sums(ss);
  float am = 0.f;
#pragma unroll
  for (int k = 0; k < M::kHc; k++) {
    const float inv = rsqrtf(ss[k] / kD + eps);
    if (threadIdx.x == k) rinv[t * M::kHc + k] = inv;
    float wv[8];
    load8(w + k * kD + i0, wv);
#pragma unroll
    for (int j = 0; j < 8; j++) v[k][j] = v[k][j] * inv * wv[j], am = fmaxf(am, fabsf(v[k][j]));
  }
  const float rs = fp8_row_scale(block_max(am)), inv = 1.f / rs;
  if (threadIdx.x == 0) qs[t] = rs;
#pragma unroll
  for (int k = 0; k < M::kHc; k++)
    *reinterpret_cast<uint2*>(q + (t * M::kHc + k) * kD + i0) = make_uint2(fp8x4(v[k], inv), fp8x4(v[k] + 4, inv));
}

// silu(lo / kHc) of the kHcRank down outputs: a warp per token, 8 values a lane.
__global__ void bulk_act_kernel(const float* lo, int ld, int T, uint8_t* q, float* qs) {
  pdl_trigger();
  pdl_wait();
  const int64_t t = int64_t(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
  if (t >= T) return;
  const int i0 = threadIdx.x % 32 * 8;
  float v[8], am = 0.f;
  load8(lo + t * ld + i0, v);
#pragma unroll
  for (int j = 0; j < 8; j++) v[j] = siluf(v[j] / M::kHc), am = fmaxf(am, fabsf(v[j]));
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
  const float rs = fp8_row_scale(am), inv = 1.f / rs;
  if (i0 == 0) qs[t] = rs;
  *reinterpret_cast<uint2*>(q + t * M::kHcRank + i0) = make_uint2(fp8x4(v, inv), fp8x4(v + 4, inv));
}

// x[t][n] = mean_k(h rinv w sigmoid(gate[k kD + n])), gate = up . act: hc_up_mix_kernel (ops.cu) with E4M3 rows. CTA:
// 32 outputs n, kToks tokens; warp w of the product: stream w / 4, 16 of the outputs, half of the tokens (kNT n8 tiles),
// its weights loaded two steps ahead; a thread of the mix: one token, 8 of the outputs. sigmoid(gate) stays on chip, in
// f16. (Few registers: two blocks per SM need 64 or fewer.)
constexpr int kToks = 128, kNT = kToks / 16, kRow = M::kHcRank + 16, kMixT = kToks * 4;
__global__ void __launch_bounds__(kMixT, 2) bulk_up_mix_kernel(const uint8_t* a, const float* as, const uint8_t* wt,
                                                             const float* ws, const bf16* h, const float* rinv,
                                                             const float* w, int T, float* x) {
  pdl_trigger();
  pdl_wait();
  __shared__ __align__(16) uint8_t sm[kToks * kRow];  // the rows, then the gate [token][k][32]
  static_assert(kToks * M::kHc * 32 * 2 <= int(sizeof(sm)), "bulk_up_mix: shared memory");
  const int n0 = blockIdx.x * 32, t0 = blockIdx.y * kToks;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
#pragma unroll
  for (int i = threadIdx.x; i < kToks * (M::kHcRank / 16); i += kMixT) {
    const int r = i / (M::kHcRank / 16), p = i % (M::kHcRank / 16);
    *reinterpret_cast<uint4*>(sm + r * kRow + 16 * p) =
        *reinterpret_cast<const uint4*>(a + int64_t(min(t0 + r, T - 1)) * M::kHcRank + 16 * p);
  }
  const int k = warp / 4, half = warp % 4 / 2, row0 = k * kD + n0 + 16 * (warp % 2);
  const uint8_t* w0 = wt + int64_t(row0 + g) * M::kHcRank + 4 * t;
  const uint8_t* w1 = w0 + 8 * M::kHcRank;
  auto load_w = [&](int u, uint32_t* af) {
    af[0] = *reinterpret_cast<const uint32_t*>(w0 + 32 * u);
    af[1] = *reinterpret_cast<const uint32_t*>(w1 + 32 * u);
    af[2] = *reinterpret_cast<const uint32_t*>(w0 + 32 * u + 16);
    af[3] = *reinterpret_cast<const uint32_t*>(w1 + 32 * u + 16);
  };
  uint32_t af[3][4];
  load_w(0, af[0]), load_w(1, af[1]);
  __syncthreads();
  float acc[kNT][4];
#pragma unroll
  for (int nt = 0; nt < kNT; nt++) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.f;
#pragma unroll
  for (int u = 0; u < M::kHcRank / 32; u++) {
    if (u + 2 < M::kHcRank / 32) load_w(u + 2, af[(u + 2) % 3]);
#pragma unroll
    for (int nt = 0; nt < kNT; nt++) {
      const uint8_t* xr = sm + (half * (kToks / 2) + nt * 8 + g) * kRow + 32 * u + 4 * t;
      const uint32_t bf[2] = {*reinterpret_cast<const uint32_t*>(xr), *reinterpret_cast<const uint32_t*>(xr + 16)};
      mma_e4m3_16832(acc[nt], af[u % 3], bf);
    }
  }
  const float s0 = ws[row0 + g], s1 = ws[row0 + g + 8];
  __syncthreads();  // (the rows are read)
  __half* gt = reinterpret_cast<__half*>(sm);
  const int nl = 16 * (warp % 2) + g;
#pragma unroll
  for (int nt = 0; nt < kNT; nt++) {
    const int tk = half * (kToks / 2) + nt * 8 + 2 * t;
    const float a0 = as[min(t0 + tk, T - 1)], a1 = as[min(t0 + tk + 1, T - 1)];
    gt[(tk * M::kHc + k) * 32 + nl] = __float2half(sigmoidf(acc[nt][0] * s0 * a0));
    gt[((tk + 1) * M::kHc + k) * 32 + nl] = __float2half(sigmoidf(acc[nt][1] * s0 * a1));
    gt[(tk * M::kHc + k) * 32 + nl + 8] = __float2half(sigmoidf(acc[nt][2] * s1 * a0));
    gt[((tk + 1) * M::kHc + k) * 32 + nl + 8] = __float2half(sigmoidf(acc[nt][3] * s1 * a1));
  }
  __syncthreads();
  const int mr = threadIdx.x / 4, n8 = threadIdx.x % 4 * 8;  // the mix's token and outputs
  const int64_t tt = t0 + mr;
  if (tt >= T) return;
  uint4 hv[M::kHc];
#pragma unroll
  for (int kk = 0; kk < M::kHc; kk++) hv[kk] = *reinterpret_cast<const uint4*>(h + (tt * M::kHc + kk) * kD + n0 + n8);
  float sv[8] = {};
#pragma unroll
  for (int kk = 0; kk < M::kHc; kk++) {
    const uint4 gv = *reinterpret_cast<const uint4*>(gt + (mr * M::kHc + kk) * 32 + n8);
    const uint32_t hw[4] = {hv[kk].x, hv[kk].y, hv[kk].z, hv[kk].w}, gw[4] = {gv.x, gv.y, gv.z, gv.w};
    const float ri = rinv[tt * M::kHc + kk] / M::kHc;
    float wv[8];
    load8(w + kk * kD + n0 + n8, wv);
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const float2 g2 = __half22float2(*reinterpret_cast<const __half2*>(&gw[j]));
      sv[2 * j] += __uint_as_float(hw[j] << 16) * ri * wv[2 * j] * g2.x;
      sv[2 * j + 1] += __uint_as_float(hw[j] & 0xffff0000u) * ri * wv[2 * j + 1] * g2.y;
    }
  }
  float4* o = reinterpret_cast<float4*>(x + tt * kD + n0 + n8);
  o[0] = make_float4(sv[0], sv[1], sv[2], sv[3]), o[1] = make_float4(sv[4], sv[5], sv[6], sv[7]);
}

// Block per token: x as an E4M3 row and (kBf) in BF16.
template <bool kBf>
__global__ void bulk_quant_x_kernel(const float* x, uint8_t* q, float* qs, bf16* xb) {
  pdl_trigger();
  pdl_wait();
  const int64_t at = int64_t(blockIdx.x) * kD + threadIdx.x * 8;
  float v[8], am = 0.f;
  load8(x + at, v);
#pragma unroll
  for (int j = 0; j < 8; j++) am = fmaxf(am, fabsf(v[j]));
  const float rs = fp8_row_scale(block_max(am)), inv = 1.f / rs;
  if (threadIdx.x == 0) qs[blockIdx.x] = rs;
  *reinterpret_cast<uint2*>(q + at) = make_uint2(fp8x4(v, inv), fp8x4(v + 4, inv));
  if constexpr (kBf) store8(xb + at, v);
}

// gdn_out_norm (ops.cu) with E4M3 rows. Block per token; a warp: 4 heads, a lane 4 values of each.
template <typename E>
__global__ void bulk_gdn_out_norm_kernel(const float* o, const E* z, int ldz, const float* w, float eps, uint8_t* q,
                                         float* qs) {
  pdl_trigger();
  pdl_wait();
  static_assert(M::kVHeads * M::kVDim == 16 * kT && M::kVDim == 128, "bulk_gdn_out_norm: 256 threads of 16 values");
  const int64_t t = blockIdx.x;
  const int warp = threadIdx.x / 32, d0 = threadIdx.x % 32 * 4;
  const float4 wv = *reinterpret_cast<const float4*>(w + d0);
  float v[4][4], am = 0.f;
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const int h = warp * 4 + i, gh = (h % M::kKHeads) * (M::kVHeads / M::kKHeads) + h / M::kKHeads;
    const float4 x = *reinterpret_cast<const float4*>(o + (t * M::kVHeads + gh) * M::kVDim + d0);
    const float4 zv = load4(z + t * ldz + h * M::kVDim + d0);
    float ss = x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w;
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, s);
    const float inv = rsqrtf(ss / M::kVDim + eps);
    v[i][0] = x.x * inv * wv.x * sigmoidf(zv.x), v[i][1] = x.y * inv * wv.y * sigmoidf(zv.y);
    v[i][2] = x.z * inv * wv.z * sigmoidf(zv.z), v[i][3] = x.w * inv * wv.w * sigmoidf(zv.w);
#pragma unroll
    for (int j = 0; j < 4; j++) am = fmaxf(am, fabsf(v[i][j]));
  }
  const float rs = fp8_row_scale(block_max(am)), inv = 1.f / rs;
  if (threadIdx.x == 0) qs[t] = rs;
#pragma unroll
  for (int i = 0; i < 4; i++)
    *reinterpret_cast<uint32_t*>(q + (t * M::kVHeads + warp * 4 + i) * M::kVDim + d0) = fp8x4(v[i], inv);
}

// The attention's output o from its partials [T][heads][2 + dim] (m, l, sums; one split), times sigmoid(gate), as E4M3
// rows. Block per token; a warp: 2 heads, a lane 8 values of each.
__global__ void bulk_attn_out_kernel(const float* part, const float* qg, int ldg, uint8_t* q, float* qs) {
  pdl_trigger();
  pdl_wait();
  constexpr int D = M::kHeadDim;
  static_assert(M::kHeads * D == 16 * kT && D == 256, "bulk_attn_out: 256 threads of 16 values");
  const int64_t t = blockIdx.x;
  const int warp = threadIdx.x / 32, d0 = threadIdx.x % 32 * 8;
  float v[2][8], am = 0.f;
#pragma unroll
  for (int i = 0; i < 2; i++) {
    const int h = warp * 2 + i;
    const float* pp = part + (t * M::kHeads + h) * (D + 2);
    const float il = 1.f / pp[1];
    const float2* p2 = reinterpret_cast<const float2*>(pp + 2 + d0);
    float z[8];
    load8(qg + t * ldg + h * 2 * D + D + d0, z);
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const float2 a = p2[j];
      v[i][2 * j] = a.x * il * sigmoidf(z[2 * j]), v[i][2 * j + 1] = a.y * il * sigmoidf(z[2 * j + 1]);
      am = fmaxf(am, fmaxf(fabsf(v[i][2 * j]), fabsf(v[i][2 * j + 1])));
    }
  }
  const float rs = fp8_row_scale(block_max(am)), inv = 1.f / rs;
  if (threadIdx.x == 0) qs[t] = rs;
#pragma unroll
  for (int i = 0; i < 2; i++)
    *reinterpret_cast<uint2*>(q + (t * M::kHeads + warp * 2 + i) * D + d0) =
        make_uint2(fp8x4(v[i], inv), fp8x4(v[i] + 4, inv));
}

__global__ void bulk_h32_kernel(const bf16* h, int64_t n, float* out) {
  pdl_trigger();
  pdl_wait();
  const int64_t i = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) * 8;
  if (i >= n) return;
  float v[8];
  load8(h + i, v);
  reinterpret_cast<float4*>(out + i)[0] = make_float4(v[0], v[1], v[2], v[3]);
  reinterpret_cast<float4*>(out + i)[1] = make_float4(v[4], v[5], v[6], v[7]);
}

}  // namespace

void bulk_read(const float* h32, bf16* h, int T, const float* w, float eps, float* rinv, uint8_t* q, float* qs,
               cudaStream_t s) {
  launch_pdl(bulk_combine_kernel<kRead>, dim3(T), dim3(kT), 0, s, h32, h, nullptr, BulkMoe{}, nullptr, 0, w, eps, rinv,
             q, qs);
  Q27_CUDA(cudaGetLastError());
}
void bulk_combine(bf16* h, const float* y, const float* lo, int ld, int T, const float* w, float eps, float* rinv,
                  uint8_t* q, float* qs, cudaStream_t s) {
  launch_pdl(bulk_combine_kernel<kDense>, dim3(T), dim3(kT), 0, s, nullptr, h, y, BulkMoe{}, lo, ld, w, eps, rinv, q,
             qs);
  Q27_CUDA(cudaGetLastError());
}
void bulk_combine_moe(bf16* h, const void* ey, bool ey_bf16, const int32_t* slot, const float* ew, const float* sh,
                      const float* sg, int sgld, const float* lo, int ld, int T, const float* w, float eps, float* rinv,
                      uint8_t* q, float* qs, cudaStream_t s) {
  launch_pdl(ey_bf16 ? bulk_combine_kernel<kMoeBf16> : bulk_combine_kernel<kMoeF32>, dim3(T), dim3(kT), 0, s, nullptr,
             h, nullptr, BulkMoe{ey, slot, ew, sh, sg, sgld}, lo, ld, w, eps, rinv, q, qs);
  Q27_CUDA(cudaGetLastError());
}
void bulk_act(const float* lo, int ld, int T, uint8_t* q, float* qs, cudaStream_t s) {
  launch_pdl(bulk_act_kernel, dim3((T + 7) / 8), dim3(256), 0, s, lo, ld, T, q, qs);
  Q27_CUDA(cudaGetLastError());
}
void bulk_up_mix(const uint8_t* a, const float* as, const uint8_t* wt, const float* ws, const bf16* h, const float* rinv,
                 const float* w, int T, float* x, cudaStream_t s) {
  launch_pdl(bulk_up_mix_kernel, dim3(kD / 32, (T + kToks - 1) / kToks), dim3(kMixT), 0, s, a, as, wt, ws, h, rinv, w, T,
             x);
  Q27_CUDA(cudaGetLastError());
}
void bulk_quant_x(const float* x, int T, uint8_t* q, float* qs, bf16* xb, cudaStream_t s) {
  launch_pdl(xb ? bulk_quant_x_kernel<true> : bulk_quant_x_kernel<false>, dim3(T), dim3(kT), 0, s, x, q, qs, xb);
  Q27_CUDA(cudaGetLastError());
}
void bulk_gdn_out_norm(const float* o, const float* z, int ldz, const float* w, int T, float eps, uint8_t* q, float* qs,
                       cudaStream_t s) {
  launch_pdl(bulk_gdn_out_norm_kernel<float>, dim3(T), dim3(kT), 0, s, o, z, ldz, w, eps, q, qs);
  Q27_CUDA(cudaGetLastError());
}
void bulk_gdn_out_norm(const float* o, const bf16* z, int ldz, const float* w, int T, float eps, uint8_t* q, float* qs,
                       cudaStream_t s) {
  launch_pdl(bulk_gdn_out_norm_kernel<bf16>, dim3(T), dim3(kT), 0, s, o, z, ldz, w, eps, q, qs);
  Q27_CUDA(cudaGetLastError());
}
void bulk_attn_out(const float* part, const float* qg, int ldg, int T, uint8_t* q, float* qs, cudaStream_t s) {
  launch_pdl(bulk_attn_out_kernel, dim3(T), dim3(kT), 0, s, part, qg, ldg, q, qs);
  Q27_CUDA(cudaGetLastError());
}
void bulk_h32(const bf16* h, int T, float* out, cudaStream_t s) {
  const int64_t n = int64_t(T) * kHD;
  launch_pdl(bulk_h32_kernel, dim3(unsigned((n / 8 + 255) / 256)), dim3(256), 0, s, h, n, out);
  Q27_CUDA(cudaGetLastError());
}

}  // namespace q27::qw4
