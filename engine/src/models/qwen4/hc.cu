// The gated residual's read (hyper-connections) for few tokens: decode steps, verifies, batched steps, short prompts.
//
//   v_s = h_s + 2 sigmoid(lo[256 + s] / 4) y      the update of the sub-layer before (its output y)
//   lo  = down . [v_s / rms(v_s) w_s]_s           256 values and the next update's 4 gate logits
//   x   = mean_s v_s / rms(v_s) w_s sigmoid(up_s . silu(lo / 4))
//
// Done one operation a kernel this is seven kernels that wait for each other, twice a layer, and with a few tokens the
// waits cost more than the work. Here it is three, or two for up to kSumTokens tokens. What allows it: 1 / rms(v_s) is
// one factor of a whole stream, and a q8_1 block's codes do not depend on a factor of the block. So hc_down works on
// the 256 values of its own part of K without the stream's norm, leaves the squares' sums beside its products, and the
// norm multiplies the products afterwards.
//
// Every value is computed by operations in an order that depends neither on T nor on the token's place among the
// others: a token's values are the same alone, in a verify and in a batch.
#include <algorithm>
#include <cstdlib>

#include "common.h"
#include "launch.cuh"
#include "mma.cuh"
#include "ops.h"
#include "qwen4.h"

namespace q27::qw4 {
namespace {

using M = Qwen4_35B_A3B;
constexpr int kD = M::kHidden, kHD = M::kHc * kD;
constexpr int kU = 272;                  // a Q8_0 row's unit of 256 values: 8 f16 scales, then the codes in K order
constexpr int kRank = M::kHcRank;
constexpr int kRowsUsed = kRank + 16;    // down's rows that are read (256 and the 4 gate logits; padded to 288)
constexpr int kParts = kHD / 256;        // down's parts of K
constexpr int kTok = 8;                  // tokens a CTA
constexpr int kSumTokens = 1;            // up to this many tokens hc_up sums down's parts itself
constexpr int kMaxTokens = 64;           // tokens a launch (the parts' scratch)
constexpr int kActRow = 256 + 16;        // a token's codes in shared memory (rows on different banks)

__device__ __forceinline__ float sigmoidf(float x) { return 1.f / (1.f + expf(-x)); }
__device__ __forceinline__ float siluf(float x) { return x / (1.f + expf(-x)); }

struct P {
  HcRead r;
  int t0, T;      // this launch's tokens
  float* part;    // [T][kParts][N]: down's products a part of K, without the norms
  float* ss;      // [T][kParts]: the parts' sums of squares
  float* c;       // [T][4]: the update's gates
  int8_t* aq;     // [T][256], scales as [T][8], and rinv [T][4]: what hc_sum leaves for hc_up
  float *as, *rinv;
};
// One read, or a second one of the same updated residual beside it (its own weights; it does not store the residual):
// the kernels' grids have both.
struct P2 {
  P p[2];
  int g;  // blocks of kTok tokens a read
};

// n values of the update y of token t from i0 on.
template <int n>
__device__ __forceinline__ void load_y(const HcRead& r, int64_t t, int i0, float (&y)[n]) {
#pragma unroll
  for (int j = 0; j < n; j++) y[j] = 0.f;
  if (r.mode == HcRead::kNone) return;
  if (r.mode == HcRead::kDense) {
#pragma unroll
    for (int j = 0; j < n; j++) y[j] = r.y[t * kD + i0 + j];
    return;
  }
  if (r.ew) {
    float e[M::kExpertsUsed][n], w[M::kExpertsUsed];  // (all the loads first)
#pragma unroll
    for (int k = 0; k < M::kExpertsUsed; k++) {
      const int64_t a = t * M::kExpertsUsed + k, row = r.slot ? r.slot[a] : a;
      w[k] = r.ew[a];
#pragma unroll
      for (int j = 0; j < n; j++) e[k][j] = r.y[row * kD + i0 + j];
    }
#pragma unroll
    for (int k = 0; k < M::kExpertsUsed; k++)
#pragma unroll
      for (int j = 0; j < n; j++) y[j] += w[k] * e[k][j];
  } else {
#pragma unroll
    for (int j = 0; j < n; j++) y[j] = r.y[t * kD + i0 + j];
  }
  const float g = sigmoidf(r.sg[t * r.sgld]);
#pragma unroll
  for (int j = 0; j < n; j++) y[j] += r.sh[t * kD + i0 + j] * g;
}

// The MoE's update as dense rows (load_y's values): with several tokens every hc_down CTA would read 8 experts' rows.
__global__ void __launch_bounds__(256) hc_moe_sum_kernel(HcRead r, float* out) {
  pdl_trigger();
  pdl_wait();
  const int t = blockIdx.y, i0 = blockIdx.x * 1024 + threadIdx.x * 4;
  float y[4];
  load_y(r, t, i0, y);
  *reinterpret_cast<float4*>(out + int64_t(t) * kD + i0) = make_float4(y[0], y[1], y[2], y[3]);
}

// The 32 values of a warp as int8 codes and their scale (q8_1's, the scale in fp32).
__device__ __forceinline__ float quant_warp(float v, int8_t* q) {
  float am = fabsf(v);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
  const float d = am / 127.f;
  *q = int8_t(am == 0.f ? 0 : int(roundf(v / d)));
  return d;
}

// The products of 32 inputs (step u): the thread's rows ua, ub (lane / 4 and + 8) with the tokens' codes at act.
__device__ __forceinline__ void step_s8(const uint8_t* ua, const uint8_t* ub, const int8_t* act, const float* as, int u,
                                        float (&acc)[4]) {
  const int lane = threadIdx.x % 32, g = lane / 4, c = lane % 4;
  const int at = 32 * u + 4 * c;
  const uint32_t a[4] = {*reinterpret_cast<const uint32_t*>(ua + 16 + at), *reinterpret_cast<const uint32_t*>(ub + 16 + at),
                         *reinterpret_cast<const uint32_t*>(ua + 32 + at), *reinterpret_cast<const uint32_t*>(ub + 32 + at)};
  const uint32_t b[2] = {*reinterpret_cast<const uint32_t*>(act + g * kActRow + at),
                         *reinterpret_cast<const uint32_t*>(act + g * kActRow + at + 16)};
  int d[4] = {0, 0, 0, 0};
  mma_s8_16832(d, a, b);
  const float sa = __half2float(reinterpret_cast<const __half*>(ua)[u]);
  const float sb = __half2float(reinterpret_cast<const __half*>(ub)[u]);
  const float da = as[u * kTok + 2 * c], db = as[u * kTok + 2 * c + 1];
  acc[0] = fmaf(sa * da, float(d[0]), acc[0]), acc[1] = fmaf(sa * db, float(d[1]), acc[1]);
  acc[2] = fmaf(sb * da, float(d[2]), acc[2]), acc[3] = fmaf(sb * db, float(d[3]), acc[3]);
}

// Grid (64 rows, a part of K, kTok tokens); a warp: 16 rows. The weights are on their way before the wait.
constexpr int kDnWarps = 4;
__global__ void __launch_bounds__(kDnWarps * 32) hc_down_kernel(P2 pp) {
  const P& p = pp.p[blockIdx.z / pp.g];
  __shared__ __align__(16) uint8_t ws[kDnWarps * 16 * kU];
  __shared__ __align__(16) int8_t act[kTok * kActRow];
  __shared__ float as[8 * kTok];
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, c = lane % 4;
  const int group = blockIdx.x * kDnWarps + warp, j = blockIdx.y, t0 = blockIdx.z % pp.g * kTok, N = p.r.N;
  const bool live = group * 16 < min(N, kRowsUsed);
  if (live) {
    const uint8_t* src = p.r.down + (int64_t(group) * kParts + j) * (16 * kU);
    const uint32_t dst = uint32_t(__cvta_generic_to_shared(ws)) + warp * 16 * kU;
    for (int i = lane; i < kU; i += 32) cp_async16z(dst + 16 * i, src + 16 * i, true);
  }
  cp_commit();
  const int s = j / 8, i0 = (j % 8) * 256 + 8 * lane;
  float w[8];
#pragma unroll
  for (int e = 0; e < 8; e++) w[e] = p.r.w[s * kD + i0 + e];
  pdl_trigger();
  pdl_wait();
#pragma unroll
  for (int i = 0; i < kTok / kDnWarps; i++) {
    const int k = i * kDnWarps + warp, tl = t0 + k;
    if (tl >= p.T) break;
    const int64_t t = p.t0 + tl;
    float y[8], v[8];
    load_y(p.r, t, i0, y);
    float gate = 0.f;
    if (p.r.mode != HcRead::kNone) gate = 2.f * sigmoidf(p.r.lo[t * p.r.lo_ld + kRank + s] / M::kHc);
    const float4* h = reinterpret_cast<const float4*>(p.r.h + (t * M::kHc + s) * kD + i0);
    const float4 h0 = h[0], h1 = h[1];
    const float hv[8] = {h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w};
    float ss = 0.f, am = 0.f;
#pragma unroll
    for (int e = 0; e < 8; e++) {
      v[e] = fmaf(gate, y[e], hv[e]);
      ss = fmaf(v[e], v[e], ss);
      v[e] *= w[e];
      am = fmaxf(am, fabsf(v[e]));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
    const float d = am / 127.f;
    uint32_t q[2] = {0, 0};
#pragma unroll
    for (int e = 0; e < 8; e++)
      q[e / 4] |= uint32_t(uint8_t(int8_t(am == 0.f ? 0 : int(roundf(v[e] / d))))) << (8 * (e % 4));
    *reinterpret_cast<uint2*>(act + k * kActRow + 8 * lane) = make_uint2(q[0], q[1]);
    if (lane % 4 == 0) as[lane / 4 * kTok + k] = d;
    if (blockIdx.x == 0 && lane == 0) {
      p.ss[tl * kParts + j] = ss;
      if (j % 8 == 0) p.c[tl * M::kHc + s] = gate;
    }
  }
  cp_wait<0>();
  __syncthreads();
  if (!live) return;
  const uint8_t* ua = ws + (warp * 16 + g) * kU;
  float acc[4] = {};
#pragma unroll
  for (int u = 0; u < 8; u++) step_s8(ua, ua + 8 * kU, act, as, u, acc);
#pragma unroll
  for (int k = 0; k < 2; k++) {
    const int tl = t0 + 2 * c + k;
    if (tl >= p.T) continue;
    float* out = p.part + (int64_t(tl) * kParts + j) * N + group * 16 + g;
    out[0] = acc[k], out[8] = acc[2 + k];
  }
}

// 1 / rms of token tl's four streams, the same in every lane of the warp.
__device__ __forceinline__ void norms(const P& p, int tl, float (&inv)[M::kHc]) {
  const int lane = threadIdx.x % 32;
  float v = p.ss[tl * kParts + lane];
#pragma unroll
  for (int o = 4; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  v = rsqrtf(v / kD + p.r.eps);
#pragma unroll
  for (int s = 0; s < M::kHc; s++) inv[s] = __shfl_sync(0xffffffffu, v, 8 * s);
}
// lo[row] of token tl from the parts.
__device__ __forceinline__ float sum_parts(const P& p, int tl, int row, const float (&inv)[M::kHc]) {
  const float* src = p.part + int64_t(tl) * kParts * p.r.N + row;
  float v[kParts];
#pragma unroll
  for (int j = 0; j < kParts; j++) v[j] = __ldcg(src + j * p.r.N);
  float sum = 0.f;
#pragma unroll
  for (int s = 0; s < M::kHc; s++) {
    float a = v[8 * s];
#pragma unroll
    for (int j = 1; j < 8; j++) a += v[8 * s + j];
    sum = fmaf(inv[s], a, sum);
  }
  return sum;
}

// A CTA a token: lo, and silu(lo / 4) as int8 for hc_up.
constexpr int kSumThreads = kRowsUsed + 16;
__global__ void __launch_bounds__(kSumThreads) hc_sum_kernel(P2 pp) {
  const P& p = pp.p[blockIdx.y];
  pdl_trigger();
  pdl_wait();
  const int tl = blockIdx.x, row = threadIdx.x, lane = row % 32;
  float inv[M::kHc];
  norms(p, tl, inv);
  if (row < M::kHc) p.rinv[tl * M::kHc + row] = inv[row];
  if (row >= min(p.r.N, kRowsUsed)) return;
  const float v = sum_parts(p, tl, row, inv);
  p.r.lo_out[int64_t(p.t0 + tl) * p.r.N + row] = v;
  if (row < kRank) {
    const float d = quant_warp(siluf(v / M::kHc), p.aq + tl * kRank + row);
    if (lane == 0) p.as[tl * 8 + row / 32] = d;
  }
}

// Grid (32 of the hidden values, kTok tokens); a warp: 16 rows of one stream's gates, then one token's 32 outputs.
constexpr int kUpWarps = 8;
template <bool kSum>
__global__ void __launch_bounds__(kUpWarps * 32) hc_up_kernel(P2 pp) {
  const int which = blockIdx.y / pp.g;
  const P& p = pp.p[which];
  __shared__ __align__(16) uint8_t ws[kUpWarps * 16 * kU];
  __shared__ __align__(16) int8_t act[kTok * kActRow];
  __shared__ float as[8 * kTok];
  __shared__ float gt[kTok][M::kHc][32];
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, c = lane % 4;
  const int n0 = blockIdx.x * 32, t0 = blockIdx.y % pp.g * kTok, k = warp / 2, half = warp % 2;
  {
    const uint8_t* src = p.r.up + int64_t(k * kD + n0 + 16 * half) * kU;
    const uint32_t dst = uint32_t(__cvta_generic_to_shared(ws)) + warp * 16 * kU;
    for (int i = lane; i < kU; i += 32) cp_async16z(dst + 16 * i, src + 16 * i, true);
  }
  cp_commit();
  float w[M::kHc];
#pragma unroll
  for (int s = 0; s < M::kHc; s++) w[s] = p.r.w[s * kD + n0 + lane];
  pdl_trigger();
  pdl_wait();
  const int tl = t0 + warp;  // (the token whose outputs this warp makes)
  const bool mine = tl < p.T;
  const int64_t t = p.t0 + tl;
  float v[M::kHc] = {}, inv[M::kHc] = {};
  if (mine) {
    float y[1], gate[M::kHc], h[M::kHc];
    load_y(p.r, t, n0 + lane, y);
#pragma unroll
    for (int s = 0; s < M::kHc; s++) gate[s] = p.c[tl * M::kHc + s], h[s] = p.r.h[(t * M::kHc + s) * kD + n0 + lane];
#pragma unroll
    for (int s = 0; s < M::kHc; s++) v[s] = fmaf(gate[s], y[0], h[s]);
    if (kSum) {
      norms(p, tl, inv);
    } else {
#pragma unroll
      for (int s = 0; s < M::kHc; s++) inv[s] = p.rinv[tl * M::kHc + s];
    }
  }
  if (kSum) {  // (blocks of 32 rows of the tokens, a warp each)
    constexpr int kB = (kRowsUsed + 31) / 32;
    for (int i = warp; i < min(p.T - t0, kSumTokens) * kB; i += kUpWarps) {
      const int kt = i / kB, row = i % kB * 32 + lane;
      float ti[M::kHc];
      norms(p, t0 + kt, ti);
      if (row >= min(p.r.N, (i % kB + 1) * 32)) continue;
      const float lo = row < min(p.r.N, kRowsUsed) ? sum_parts(p, t0 + kt, row, ti) : 0.f;
      if (blockIdx.x == 0 && row < min(p.r.N, kRowsUsed)) p.r.lo_out[int64_t(p.t0 + t0 + kt) * p.r.N + row] = lo;
      if (i % kB < kRank / 32) {
        const float d = quant_warp(siluf(lo / M::kHc), act + kt * kActRow + row);
        if (lane == 0) as[row / 32 * kTok + kt] = d;
      }
    }
  } else {
    const int n = min(p.T - t0, kTok);
    for (int i = threadIdx.x; i < n * (kRank / 16); i += kUpWarps * 32) {
      const int kt = i / (kRank / 16), at = i % (kRank / 16);
      reinterpret_cast<uint4*>(act + kt * kActRow)[at] =
          reinterpret_cast<const uint4*>(p.aq + int64_t(t0 + kt) * kRank)[at];
    }
    for (int i = threadIdx.x; i < n * 8; i += kUpWarps * 32) as[i % 8 * kTok + i / 8] = p.as[(t0 + i / 8) * 8 + i % 8];
  }
  cp_wait<0>();
  __syncthreads();
  const uint8_t* ua = ws + (warp * 16 + g) * kU;
  float acc[4] = {};
#pragma unroll
  for (int u = 0; u < 8; u++) step_s8(ua, ua + 8 * kU, act, as, u, acc);
#pragma unroll
  for (int i = 0; i < 2; i++) {
    gt[2 * c + i][k][16 * half + g] = acc[i];
    gt[2 * c + i][k][16 * half + g + 8] = acc[2 + i];
  }
  __syncthreads();
  if (!mine) return;
  if (p.r.mode != HcRead::kNone && which == 0)  // (this late: the second read's blocks have loaded theirs)
#pragma unroll
    for (int s = 0; s < M::kHc; s++) p.r.h[(t * M::kHc + s) * kD + n0 + lane] = v[s];
  float x = 0.f;
#pragma unroll
  for (int s = 0; s < M::kHc; s++) x += v[s] * inv[s] * w[s] * sigmoidf(gt[warp][s][lane]);
  x /= M::kHc;
  const int64_t at = t * kD + n0 + lane;
  p.r.x[at] = x;
  // q8_1 (quant_q8_1's values)
  const float d = quant_warp(x, p.r.q + at);
  int sum = d == 0.f ? 0 : int(roundf(x / d));
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
  if (lane == 0) {
    const float d16 = __half2float(__float2half_rn(d));
    p.r.ds[at / 32] = make_float2(d16, d16 * float(sum));
  }
}

// The experts of each token's first `top` ids, each once, into L2: a word of every 32-byte sector, with loads
// (prefetch.global.L2 is mostly dropped); all the gates and ups, then the downs. A thread keeps kLoads loads on their
// way: with the grid the share of DRAM this takes from the kernels beside it. (8 loads: those kernels, which the layer
// waits for, take longer, and a step of 6 rows 1.6%.)
constexpr int kLoads = 2, kLoadCtas = 128;
__global__ void __launch_bounds__(128) l2_experts_kernel(const int32_t* ids, int n, ExpertPlaces x, const int* now, int layer,
                                                       int top, unsigned* never) {
  __shared__ uint32_t bits[M::kExperts / 32];
  __shared__ uint8_t list[128];
  pdl_trigger();
  pdl_wait();
  if (threadIdx.x < M::kExperts / 32) bits[threadIdx.x] = 0;
  __syncthreads();
  if (threadIdx.x < n && threadIdx.x % M::kExpertsUsed < top) {
    const uint32_t e = uint32_t(ids[threadIdx.x]);
    if (e < uint32_t(M::kExperts)) atomicOr(bits + e / 32, 1u << (e % 32));
  }
  __syncthreads();
  int D = 0;
  for (int j = 0; j < M::kExperts / 32; j++) {
    if (threadIdx.x < 32 && bits[j] >> threadIdx.x & 1)
      list[D + __popc(bits[j] & ((1u << threadIdx.x) - 1))] = uint8_t(32 * j + threadIdx.x);
    D += __popc(bits[j]);
  }
  __syncthreads();
  const int per = int(x.bytes / 32), total = 3 * per * D, step = gridDim.x * 128;
  unsigned sum = 0;
  for (int i = blockIdx.x * 128 + threadIdx.x; i < total; i += step * kLoads) {
    if (__ldcg(now) >= layer) break;
    unsigned v[kLoads];
#pragma unroll
    for (int k = 0; k < kLoads; k++) {
      const int a = i + k * step;
      v[k] = 0;
      if (a >= total) continue;
      const int f = a / per, m = f < 2 * D ? f % 2 : 2, e = list[f < 2 * D ? f / 2 : f - 2 * D];
      const uint8_t* w = x.tab[m] ? x.tab[m][e] : x.w[m] + e * x.bytes;
      v[k] = __ldcg(reinterpret_cast<const unsigned*>(w + 32 * int64_t(a % per)));
    }
#pragma unroll
    for (int k = 0; k < kLoads; k++) sum |= v[k] ^ (v[k] >> 1);
  }
  if (sum == 0xDEADBEEFu) *never = sum;  // (keeps the loads)
}

// [w, w + bytes) into L2: a load at a time from every thread, of a grid that reaches every SM (fewer threads with more
// loads on their way each are slower as a whole).
constexpr int kAheadCtas = 200;
__global__ void __launch_bounds__(128) l2_load_kernel(const uint8_t* w, int64_t bytes, unsigned* never) {
  pdl_trigger();
  pdl_wait();
  unsigned sum = 0;
#pragma unroll 1  // (unrolled, a thread has four loads on their way: a step 5% longer instead of 5% shorter)
  for (int64_t i = 32 * int64_t(blockIdx.x * 128 + threadIdx.x); i < bytes; i += int64_t(gridDim.x) * 128 * 32) {
    const unsigned v = __ldcg(reinterpret_cast<const unsigned*>(w + i));
    sum |= v ^ (v >> 1);
  }
  if (sum == 0xDEADBEEFu) *never = sum;
}

constexpr size_t kPartN = 288;
}  // namespace

void l2_load(const void* w, int64_t bytes, unsigned* scratch, cudaStream_t s) {
  launch_pdl(l2_load_kernel, dim3(kAheadCtas), dim3(128), 0, s, static_cast<const uint8_t*>(w), bytes, scratch);
  Q27_CUDA(cudaGetLastError());
}

void l2_experts(const int32_t* ids, int n, const ExpertPlaces& x, const int* now, int layer, int top,
                unsigned* scratch, cudaStream_t s) {
  Q27_CHECK(n <= 128, "l2_experts: ids");
  launch_pdl(l2_experts_kernel, dim3(kLoadCtas), dim3(128), 0, s, ids, n, x, now, layer, top, scratch);
  Q27_CUDA(cudaGetLastError());
}

size_t hc_read_ws_bytes(int T) {
  return size_t(std::min(T, kMaxTokens)) * (kParts * kPartN * 4 + kParts * 4 + 16 + kRank + 32 + 16);
}

void hc_read(const HcRead& r, int T, void* ws, cudaStream_t s, const HcRead* also, void* also_ws) {
  Q27_CHECK(r.N <= int(kPartN) && r.N >= kRank && r.N % 16 == 0, "hc_read: down's rows");
  Q27_CHECK(!also || (T <= kMaxTokens && also->N == r.N), "hc_read: the second read");
  P2 pp{{P{r}, P{also ? *also : r}}, 1};
  static const int sum_min = [] {
    const char* e = getenv("QWEN4_HC_SUM_MIN");
    return e && *e ? atoi(e) : 2;
  }();
  if (r.mode == HcRead::kMoe && T >= sum_min && r.y_sum) {
    launch_pdl(hc_moe_sum_kernel, dim3(kD / 1024, unsigned(T)), dim3(256), 0, s, r, r.y_sum);
    for (P& p : pp.p) p.r.mode = HcRead::kDense, p.r.y = r.y_sum;
  }
  const unsigned reads = also ? 2 : 1;
  for (int t0 = 0; t0 < T; t0 += kMaxTokens) {
    const int n = std::min(T - t0, kMaxTokens);
    for (P& p : pp.p) {
      p.t0 = t0, p.T = n;
      p.part = static_cast<float*>(&p == pp.p ? ws : also_ws);
      p.ss = p.part + size_t(n) * kParts * r.N;
      p.c = p.ss + size_t(n) * kParts;
      p.rinv = p.c + size_t(n) * 4;
      p.as = p.rinv + size_t(n) * 4;
      p.aq = reinterpret_cast<int8_t*>(p.as + size_t(n) * 8);
    }
    pp.g = (n + kTok - 1) / kTok;
    const unsigned g = unsigned(pp.g) * reads;
    launch_pdl(hc_down_kernel, dim3(unsigned(std::min(r.N, kRowsUsed) + 63) / 64, kParts, g), dim3(kDnWarps * 32), 0, s, pp);
    if (n > kSumTokens) {
      launch_pdl(hc_sum_kernel, dim3(unsigned(n), reads), dim3(kSumThreads), 0, s, pp);
      launch_pdl(hc_up_kernel<false>, dim3(kD / 32, g), dim3(kUpWarps * 32), 0, s, pp);
    } else {
      launch_pdl(hc_up_kernel<true>, dim3(kD / 32, g), dim3(kUpWarps * 32), 0, s, pp);
    }
  }
  Q27_CUDA(cudaGetLastError());
}

}  // namespace q27::qw4
