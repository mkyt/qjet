// The sub-layers' elementwise passes for many tokens (ops.h, "bulk"): the residual h in BF16, the dense products'
// inputs as int8 rows with an fp32 scale per 128 values (gemm_i8b). Few tokens (decode, verifies, short prompts) run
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

__device__ __forceinline__ float sigmoidf(float x) { return sigmoid2_approx(0.5f * x); }
__device__ __forceinline__ float siluf(float x) { return x * sigmoidf(x); }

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
// v / scale as int8 codes (the sum with 1.5 x 2^23 leaves the rounded value in the low byte); the scale of a block whose
// largest magnitude is am, and its inverse (of am, or the smallest normal number: codes of zeros).
__device__ __forceinline__ uint32_t i8x4(const float* v, float inv) {
  uint32_t c[4];
#pragma unroll
  for (int j = 0; j < 4; j++) c[j] = __float_as_uint(fmaf(v[j], inv, 12582912.f));
  return __byte_perm(__byte_perm(c[0], c[1], 0x0040), __byte_perm(c[2], c[3], 0x0040), 0x5410);
}
__device__ __forceinline__ float i8_scale(float am, float* inv) {
  *inv = 127.f * rcp_ftz(fmaxf(am, 0x1p-120f));
  return am * (1.f / 127.f);
}
// The largest of n (a power of two) consecutive lanes' values.
template <int n>
__device__ __forceinline__ float lanes_max(float x) {
#pragma unroll
  for (int o = n / 2; o > 0; o >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, o));
  return x;
}

// The block's sums of the kHc values of every thread.
__device__ __forceinline__ void block_sums(float (&v)[M::kHc]) {
  __shared__ float red[kT / 32][M::kHc];
  static_assert(M::kHc == 4);
  const int lane = threadIdx.x % 32;
  float s2[2];  // lane i: the sum of value i % 4 (halving: 6 shuffles instead of 20)
#pragma unroll
  for (int i = 0; i < 2; i++)
    s2[i] = (lane & 2 ? v[2 + i] : v[i]) + __shfl_xor_sync(0xffffffffu, lane & 2 ? v[i] : v[2 + i], 2);
  float s1 = (lane & 1 ? s2[1] : s2[0]) + __shfl_xor_sync(0xffffffffu, lane & 1 ? s2[0] : s2[1], 1);
#pragma unroll
  for (int o = 16; o > 2; o >>= 1) s1 += __shfl_xor_sync(0xffffffffu, s1, o);
  __syncthreads();
  if (lane < M::kHc) red[threadIdx.x / 32][lane] = s1;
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
  const float* ey;  // the experts' outputs [A][kD]
  const int32_t* slot;
  const float *w, *sg;
  int sgld;
  const int32_t* sums;  // (kMoeSum) gg_moe_fp4_sum's, in steps of step
  const float* step;
};
enum { kRead, kDense, kMoe, kMoeSum };  // nothing to add (h from fp32) | y | the MoE's sum (y: the shared expert's output)

// Block per token: h += 2 sigmoid(lo[kHcRank + k] / kHc) * y in every stream k, then the next read's RMSNorm (rinv,
// w) and its values as an int8 row of kHD.
template <int kKind, typename Y = float>
__global__ void __launch_bounds__(kT) bulk_combine_kernel(const float* h32, bf16* h, const Y* y, BulkMoe my,
                                                          const float* lo, int ld, const float* w, float eps,
                                                          float* rinv, int8_t* q, float* qs) {
  pdl_trigger();
  pdl_wait();
  const int64_t t = blockIdx.x;
  const int i0 = threadIdx.x * 8;
  float yv[8] = {};
  if constexpr (kKind != kRead) load8(y + t * kD + i0, yv);
  if constexpr (kKind == kMoeSum) {
    const float g = sigmoidf(my.sg[t * my.sgld]), st = my.step[t];
    const int4* at = reinterpret_cast<const int4*>(my.sums + t * (kD / 2) + i0 / 32 * 16 + i0 % 16);
    const int4 a = at[0], b = at[1];
    const int w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
    for (int j = 0; j < 8; j++) {
      const int lo = int(int16_t(w[j] & 0xffff));
      yv[j] = fmaf(st, float(i0 / 16 % 2 ? (w[j] - lo) >> 16 : lo), yv[j] * g);
    }
  }
  if constexpr (kKind == kMoe) {
    const float g = sigmoidf(my.sg[t * my.sgld]);
#pragma unroll
    for (int j = 0; j < 8; j++) yv[j] *= g;
#pragma unroll
    for (int e = 0; e < M::kExpertsUsed; e++) {
      const float we = my.w[t * M::kExpertsUsed + e];
      float ev[8];
      load8(my.ey + int64_t(my.slot[t * M::kExpertsUsed + e]) * kD + i0, ev);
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
#pragma unroll
  for (int k = 0; k < M::kHc; k++) {
    const float inv = rsqrtf(ss[k] / kD + eps);
    if (threadIdx.x == k) rinv[t * M::kHc + k] = inv;
    float wv[8];
    load8(w + k * kD + i0, wv);
    float am = 0.f, qi;
#pragma unroll
    for (int j = 0; j < 8; j++) v[k][j] *= wv[j], am = fmaxf(am, fabsf(v[k][j]));
    const float rs = inv * i8_scale(lanes_max<16>(am), &qi);  // (the codes do not depend on inv)
    if (threadIdx.x % 16 == 0) qs[i8b_at(t, (k * kD + i0) / 128, kHD / 128)] = rs;
    *reinterpret_cast<uint2*>(q + (t * M::kHc + k) * kD + i0) = make_uint2(i8x4(v[k], qi), i8x4(v[k] + 4, qi));
  }
}

constexpr int kRankB = M::kHcRank / 128;  // blocks of 128 values
// silu(lo / kHc) of the kHcRank down outputs, the two blocks' scales tied (i8b_tied): a warp per token, 8 values a lane.
__global__ void bulk_act_kernel(const float* lo, int ld, int T, int8_t* q, float* qs) {
  pdl_trigger();
  pdl_wait();
  const int64_t t = int64_t(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
  if (t >= T) return;
  const int i0 = threadIdx.x % 32 * 8;
  float v[8], am = 0.f;
  load8(lo + t * ld + i0, v);
#pragma unroll
  for (int j = 0; j < 8; j++) v[j] = siluf(v[j] / M::kHc), am = fmaxf(am, fabsf(v[j]));
  float inv;
  am = lanes_max<16>(am);
  const float rs = i8_scale(i8b_tied(am, __shfl_xor_sync(0xffffffffu, am, 16)), &inv);
  if (i0 % 128 == 0) qs[i8b_at(t, i0 / 128, kRankB)] = rs;
  *reinterpret_cast<uint2*>(q + t * M::kHcRank + i0) = make_uint2(i8x4(v, inv), i8x4(v + 4, inv));
}

// x[t][n] = mean_k(h rinv w sigmoid(gate[k kD + n])), gate = up . act: hc_up_mix_kernel (ops.cu) with int8 rows. CTA:
// 32 outputs n, kToks tokens; warp w of the product: stream w / 4, 16 of the outputs, half of the tokens (kNT n8 tiles),
// its weights loaded two steps ahead; a thread of the mix: two tokens, 4 of the outputs. sigmoid(gate) stays on chip, in
// f16. (Few registers: two blocks per SM need 64 or fewer. So the sums of the two blocks of 128 values are one integer:
// their scales are a power of two apart, i8b_tied.)
constexpr int kToks = 128, kNT = kToks / 16, kRow = M::kHcRank + 16, kMixT = kToks * 4;
__global__ void __launch_bounds__(kMixT, 2) bulk_up_mix_kernel(const int8_t* a, const float* as, const int8_t* wt,
                                                             const float* ws, const bf16* h, const float* rinv,
                                                             const float* w, int T, bf16* x) {
  pdl_trigger();
  pdl_wait();
  __shared__ __align__(16) uint8_t sm[kToks * kRow];  // the rows, then the gate [2 tokens][k][32] in f16x2
  static_assert(kToks * M::kHc * 32 * 2 <= int(sizeof(sm)), "bulk_up_mix: shared memory");
  const int n0 = blockIdx.x * 32, t0 = blockIdx.y * kToks;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
#pragma unroll
  for (int i = threadIdx.x; i < kToks * (M::kHcRank / 16); i += kMixT) {
    const int r = i / (M::kHcRank / 16), p = i % (M::kHcRank / 16);
    *reinterpret_cast<uint4*>(sm + r * kRow + 16 * p) =
        *reinterpret_cast<const uint4*>(a + int64_t(min(t0 + r, T - 1)) * M::kHcRank + 16 * p);
  }
  if (threadIdx.x < kToks * kRankB) {  // the rows' scales behind them
    const int r = threadIdx.x / kRankB, b = threadIdx.x % kRankB;
    *reinterpret_cast<float*>(sm + r * kRow + M::kHcRank + 4 * b) = as[i8b_at(min(t0 + r, T - 1), b, kRankB)];
  }
  const int k = warp / 4, half = warp % 4 / 2, row0 = k * kD + n0 + 16 * (warp % 2);
  const int8_t* w0 = wt + int64_t(row0 + g) * M::kHcRank + 4 * t;
  const int8_t* w1 = w0 + 8 * M::kHcRank;
  auto load_w = [&](int u, uint32_t* af) {
    af[0] = *reinterpret_cast<const uint32_t*>(w0 + 32 * u);
    af[1] = *reinterpret_cast<const uint32_t*>(w1 + 32 * u);
    af[2] = *reinterpret_cast<const uint32_t*>(w0 + 32 * u + 16);
    af[3] = *reinterpret_cast<const uint32_t*>(w1 + 32 * u + 16);
  };
  uint32_t af[3][4];
  load_w(0, af[0]), load_w(1, af[1]);
  __syncthreads();
  static_assert(kRankB == 2);
  // (ldmatrix: 32 values of a tile's rows; matrix lane / 8, its row lane % 8; lanes 16 .. 31: as 0 .. 15)
  const uint32_t xl = uint32_t(__cvta_generic_to_shared(sm)) +
                      uint32_t((half * (kToks / 2) + lane % 8) * kRow + lane / 8 % 2 * 16);
  int acc[kNT][4];
#pragma unroll
  for (int nt = 0; nt < kNT; nt++) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0;
  const uint32_t rs = half * (kToks / 2) * kRow + 2 * t * kRow + M::kHcRank;  // the scales of tokens 2 t (+ 1) of tile 0
#pragma unroll
  for (int u = 0; u < M::kHcRank / 32; u++) {
    if (u == 4) {  // the first block's sums in the second one's unit
      auto ratio = [](float a, float b) { return int(__float_as_uint(a) >> 23) - int(__float_as_uint(b) >> 23); };
      int dw[2];
#pragma unroll
      for (int h = 0; h < 2; h++) dw[h] = 8 - ratio(ws[i8b_at(row0 + g + 8 * h, 0, 2)], ws[i8b_at(row0 + g + 8 * h, 1, 2)]);
#pragma unroll
      for (int nt = 0; nt < kNT; nt++)
#pragma unroll
        for (int i = 0; i < 2; i++) {
          const float2 as2 = *reinterpret_cast<const float2*>(sm + rs + (nt * 8 + i) * kRow);
          const int da = ratio(as2.x, as2.y);
#pragma unroll
          for (int h = 0; h < 2; h++) acc[nt][2 * h + i] = (acc[nt][2 * h + i] << 8) >> (dw[h] - da);
        }
    }
    if (u + 2 < M::kHcRank / 32) load_w(u + 2, af[(u + 2) % 3]);
#pragma unroll
    for (int nt = 0; nt < kNT; nt++) {  // (not two tiles at once: the registers would not do)
      uint32_t bf[2];
      ldsm_x2(bf, xl + nt * 8 * kRow + 32 * u);
      mma_s8_16832(acc[nt], af[u % 3], bf);
    }
  }
  const float s0 = 0.5f * ws[i8b_at(row0 + g, 1, 2)], s1 = 0.5f * ws[i8b_at(row0 + g + 8, 1, 2)];
#pragma unroll
  for (int nt = 0; nt < kNT; nt++) {
    const float a0 = *reinterpret_cast<const float*>(sm + rs + nt * 8 * kRow + 4),
                a1 = *reinterpret_cast<const float*>(sm + rs + (nt * 8 + 1) * kRow + 4);
    acc[nt][0] = int(sigmoid2_approx_f16x2(float(acc[nt][0]) * (s0 * a0), float(acc[nt][1]) * (s0 * a1)));
    acc[nt][1] = int(sigmoid2_approx_f16x2(float(acc[nt][2]) * (s1 * a0), float(acc[nt][3]) * (s1 * a1)));
  }
  __syncthreads();  // (the rows are read)
  uint32_t* gt = reinterpret_cast<uint32_t*>(sm) + ((half * (kToks / 4) + t) * M::kHc + k) * 32 + 16 * (warp % 2) + g;
#pragma unroll
  for (int nt = 0; nt < kNT; nt++)
#pragma unroll
    for (int h = 0; h < 2; h++) gt[nt * 4 * M::kHc * 32 + 8 * h] = uint32_t(acc[nt][h]);
  __syncthreads();
  const int mr = threadIdx.x / 8, n4 = threadIdx.x % 8 * 4;  // the mix's pair of tokens and outputs
  const int64_t tt = t0 + 2 * mr;
  const int two = tt + 1 < T;  // (else the second token is the first again, and not stored)
  if (tt >= T) return;
  uint2 hv[M::kHc][2];
#pragma unroll
  for (int kk = 0; kk < M::kHc; kk++)
#pragma unroll
    for (int i = 0; i < 2; i++)
      hv[kk][i] = *reinterpret_cast<const uint2*>(h + ((tt + i * two) * M::kHc + kk) * kD + n0 + n4);
  float sv[2][4] = {};
#pragma unroll
  for (int kk = 0; kk < M::kHc; kk++) {
    const uint4 gv = *reinterpret_cast<const uint4*>(reinterpret_cast<const uint32_t*>(sm) + (mr * M::kHc + kk) * 32 + n4);
    const float4 wk = load4(w + kk * kD + n0 + n4);
    const float ri[2] = {rinv[tt * M::kHc + kk] / M::kHc, rinv[(tt + two) * M::kHc + kk] / M::kHc};
    const uint32_t gw[4] = {gv.x, gv.y, gv.z, gv.w};
    const float wv[4] = {wk.x, wk.y, wk.z, wk.w};
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const float2 g2 = __half22float2(*reinterpret_cast<const __half2*>(&gw[j]));
#pragma unroll
      for (int i = 0; i < 2; i++) {
        const uint32_t hw = j < 2 ? hv[kk][i].x : hv[kk][i].y;
        const float hx = __uint_as_float(j % 2 ? hw & 0xffff0000u : hw << 16);
        sv[i][j] = fmaf(hx * wv[j] * (i ? g2.y : g2.x), ri[i], sv[i][j]);
      }
    }
  }
#pragma unroll
  for (int i = 0; i < 2; i++)
    if (i <= two)
      *reinterpret_cast<uint2*>(x + (tt + i) * kD + n0 + n4) =
          make_uint2(pack_bf16(sv[i][0], sv[i][1]), pack_bf16(sv[i][2], sv[i][3]));
}

// Block per token: x as an int8 row.
__global__ void bulk_quant_x_kernel(const bf16* x, int8_t* q, float* qs) {
  pdl_trigger();
  pdl_wait();
  const int64_t at = int64_t(blockIdx.x) * kD + threadIdx.x * 8;
  float v[8], am = 0.f;
  load8(x + at, v);
#pragma unroll
  for (int j = 0; j < 8; j++) am = fmaxf(am, fabsf(v[j]));
  float inv;
  const float rs = i8_scale(lanes_max<16>(am), &inv);
  if (threadIdx.x % 16 == 0) qs[i8b_at(blockIdx.x, threadIdx.x / 16, kD / 128)] = rs;
  *reinterpret_cast<uint2*>(q + at) = make_uint2(i8x4(v, inv), i8x4(v + 4, inv));
}

// silu(gate) * up of the shared expert (gu [T][2][kSharedInter]) as int8 rows: a warp per 128 values.
__global__ void bulk_glu_kernel(const float* gu, int8_t* q, float* qs) {
  pdl_trigger();
  pdl_wait();
  constexpr int I = M::kSharedInter;
  const int64_t t = blockIdx.x;
  const int i0 = threadIdx.x * 4;
  const float4 g = load4(gu + t * 2 * I + i0), u = load4(gu + t * 2 * I + I + i0);
  const float v[4] = {siluf(g.x) * u.x, siluf(g.y) * u.y, siluf(g.z) * u.z, siluf(g.w) * u.w};
  float inv;
  const float rs = i8_scale(lanes_max<32>(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])))), &inv);
  if (threadIdx.x % 32 == 0) qs[i8b_at(t, threadIdx.x / 32, I / 128)] = rs;
  *reinterpret_cast<uint32_t*>(q + t * I + i0) = i8x4(v, inv);
}

// gdn_out_norm (ops.cu) with int8 rows, a scale per head. Block per token; a warp: 4 heads, a lane 4 values of each.
template <typename E>
__global__ void bulk_gdn_out_norm_kernel(const bf16* o, const E* z, int ldz, const float* w, float eps, int8_t* q,
                                         float* qs) {
  pdl_trigger();
  pdl_wait();
  static_assert(M::kVHeads * M::kVDim == 16 * kT && M::kVDim == 128, "bulk_gdn_out_norm: 256 threads of 16 values");
  const int64_t t = blockIdx.x;
  const int warp = threadIdx.x / 32, d0 = threadIdx.x % 32 * 4;
  const float4 wv = *reinterpret_cast<const float4*>(w + d0);
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const int h = warp * 4 + i, gh = (h % M::kKHeads) * (M::kVHeads / M::kKHeads) + h / M::kKHeads;
    const float4 x = load4(o + (t * M::kVHeads + gh) * M::kVDim + d0);
    const float4 zv = load4(z + t * ldz + h * M::kVDim + d0);
    float ss = x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w;
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, s);
    const float inv = rsqrtf(ss / M::kVDim + eps);
    const float v[4] = {x.x * inv * wv.x * sigmoidf(zv.x), x.y * inv * wv.y * sigmoidf(zv.y),
                        x.z * inv * wv.z * sigmoidf(zv.z), x.w * inv * wv.w * sigmoidf(zv.w)};
    float qi;
    const float rs =
        i8_scale(lanes_max<32>(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])))), &qi);
    if (d0 == 0) qs[i8b_at(t, h, M::kVHeads)] = rs;
    *reinterpret_cast<uint32_t*>(q + (t * M::kVHeads + h) * M::kVDim + d0) = i8x4(v, qi);
  }
}

// The attention's output o from its partials [T][heads][2 + dim] (m, l, sums; one split), times sigmoid(gate), as int8
// rows. Block per token; a warp: 2 heads, a lane 8 values of each.
template <typename E>
__global__ void bulk_attn_out_kernel(const float* part, const E* qg, int ldg, int8_t* q, float* qs) {
  pdl_trigger();
  pdl_wait();
  constexpr int D = M::kHeadDim;
  static_assert(M::kHeads * D == 16 * kT && D == 256, "bulk_attn_out: 256 threads of 16 values");
  const int64_t t = blockIdx.x;
  const int warp = threadIdx.x / 32, d0 = threadIdx.x % 32 * 8;
#pragma unroll
  for (int i = 0; i < 2; i++) {
    const int h = warp * 2 + i;
    const float* pp = part + (t * M::kHeads + h) * (D + 2);
    const float il = 1.f / pp[1];
    const float2* p2 = reinterpret_cast<const float2*>(pp + 2 + d0);
    float z[8], v[8], am = 0.f, qi;
    load8(qg + t * ldg + h * 2 * D + D + d0, z);
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const float2 a = p2[j];
      v[2 * j] = a.x * il * sigmoidf(z[2 * j]), v[2 * j + 1] = a.y * il * sigmoidf(z[2 * j + 1]);
      am = fmaxf(am, fmaxf(fabsf(v[2 * j]), fabsf(v[2 * j + 1])));
    }
    const float rs = i8_scale(lanes_max<16>(am), &qi);
    if (threadIdx.x % 16 == 0) qs[i8b_at(t, 2 * h + d0 / 128, 2 * M::kHeads)] = rs;
    *reinterpret_cast<uint2*>(q + (t * M::kHeads + h) * D + d0) = make_uint2(i8x4(v, qi), i8x4(v + 4, qi));
  }
}

__global__ void bulk_f32_kernel(const bf16* h, int64_t n, float* out) {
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

void bulk_read(const float* h32, bf16* h, int T, const float* w, float eps, float* rinv, int8_t* q, float* qs,
               cudaStream_t s) {
  launch_pdl(bulk_combine_kernel<kRead>, dim3(T), dim3(kT), 0, s, h32, h, nullptr, BulkMoe{}, nullptr, 0, w, eps, rinv,
             q, qs);
  Q27_CUDA(cudaGetLastError());
}
void bulk_combine(bf16* h, FMat y, const float* lo, int ld, int T, const float* w, float eps, float* rinv, int8_t* q,
                  float* qs, cudaStream_t s) {
  by_type(y, [&](auto* p) {
    launch_pdl(bulk_combine_kernel<kDense, std::decay_t<decltype(*p)>>, dim3(T), dim3(kT), 0, s, nullptr, h, p,
               BulkMoe{}, lo, ld, w, eps, rinv, q, qs);
  });
  Q27_CUDA(cudaGetLastError());
}
void bulk_combine_moe(bf16* h, const float* ey, const int32_t* slot, const float* ew, FMat sh, const float* sg, int sgld,
                      const float* lo, int ld, int T, const float* w, float eps, float* rinv, int8_t* q, float* qs,
                      cudaStream_t s) {
  by_type(sh, [&](auto* p) {
    launch_pdl(bulk_combine_kernel<kMoe, std::decay_t<decltype(*p)>>, dim3(T), dim3(kT), 0, s, nullptr, h, p,
               BulkMoe{ey, slot, ew, sg, sgld}, lo, ld, w, eps, rinv, q, qs);
  });
  Q27_CUDA(cudaGetLastError());
}
void bulk_combine_moe_sum(bf16* h, const int32_t* sums, const float* step, FMat sh, const float* sg, int sgld,
                          const float* lo, int ld, int T, const float* w, float eps, float* rinv, int8_t* q, float* qs,
                          cudaStream_t s) {
  by_type(sh, [&](auto* p) {
    launch_pdl(bulk_combine_kernel<kMoeSum, std::decay_t<decltype(*p)>>, dim3(T), dim3(kT), 0, s, nullptr, h, p,
               BulkMoe{nullptr, nullptr, nullptr, sg, sgld, sums, step}, lo, ld, w, eps, rinv, q, qs);
  });
  Q27_CUDA(cudaGetLastError());
}
void bulk_act(const float* lo, int ld, int T, int8_t* q, float* qs, cudaStream_t s) {
  launch_pdl(bulk_act_kernel, dim3((T + 7) / 8), dim3(256), 0, s, lo, ld, T, q, qs);
  Q27_CUDA(cudaGetLastError());
}
void bulk_up_mix(const int8_t* a, const float* as, const int8_t* wt, const float* ws, const bf16* h, const float* rinv,
                 const float* w, int T, bf16* x, cudaStream_t s) {
  launch_pdl(bulk_up_mix_kernel, dim3(kD / 32, (T + kToks - 1) / kToks), dim3(kMixT), 0, s, a, as, wt, ws, h, rinv, w, T,
             x);
  Q27_CUDA(cudaGetLastError());
}
void bulk_quant_x(const bf16* x, int T, int8_t* q, float* qs, cudaStream_t s) {
  launch_pdl(bulk_quant_x_kernel, dim3(T), dim3(kT), 0, s, x, q, qs);
  Q27_CUDA(cudaGetLastError());
}
void bulk_glu(const float* gu, int T, int8_t* q, float* qs, cudaStream_t s) {
  launch_pdl(bulk_glu_kernel, dim3(T), dim3(M::kSharedInter / 4), 0, s, gu, q, qs);
  Q27_CUDA(cudaGetLastError());
}
void bulk_gdn_out_norm(const bf16* o, FMat z, int ldz, const float* w, int T, float eps, int8_t* q, float* qs,
                       cudaStream_t s) {
  by_type(z, [&](auto* p) {
    launch_pdl(bulk_gdn_out_norm_kernel<std::decay_t<decltype(*p)>>, dim3(T), dim3(kT), 0, s, o, p, ldz, w, eps, q, qs);
  });
  Q27_CUDA(cudaGetLastError());
}
void bulk_attn_out(const float* ws, FMat qg, int ldg, int T, int8_t* q, float* qs, cudaStream_t s) {
  by_type(qg, [&](auto* p) {
    launch_pdl(bulk_attn_out_kernel<std::decay_t<decltype(*p)>>, dim3(T), dim3(kT), 0, s, ws, p, ldg, q, qs);
  });
  Q27_CUDA(cudaGetLastError());
}
void bulk_f32(const bf16* x, int64_t n, float* out, cudaStream_t s) {
  launch_pdl(bulk_f32_kernel, dim3(unsigned((n / 8 + 255) / 256)), dim3(256), 0, s, x, n, out);
  Q27_CUDA(cudaGetLastError());
}

}  // namespace q27::qw4
