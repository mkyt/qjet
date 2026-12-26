// Device bodies of NemoChonk's kernels (ops.h), by block coordinates: ops.cu launches each by itself, step.cu several of
// a decode step together.
#pragma once

#include <climits>

#include "kernels_dev.cuh"
#include "mma.cuh"
#include "mx.cuh"
#include "ops.h"

namespace q27::nc {
namespace {

constexpr int kStepThreads = 256;  // threads a block of publish (and of step.cu)
constexpr int kD = M::kHidden, kS = M::kStreams;

__device__ __forceinline__ float warp_sum(float v) {
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
__device__ __forceinline__ float sigmoidf(float x) { return 1.f / (1.f + expf(-x)); }
__device__ __forceinline__ float siluf(float x) { return x * sigmoidf(x); }
__device__ __forceinline__ float softplusf(float x) { return x > 20.f ? x : log1pf(expf(x)); }
// Value n of row t of a product: its partials in order.
__device__ __forceinline__ float at(const Part& p, int64_t t, int n) {
  const int64_t i = t * p.N + n, stride = int64_t(p.rows) * p.N;
  float v = 0.f;
  for (int j = 0; j < p.splits; j += 6) {  // (six loads at once)
    float x[6];
#pragma unroll
    for (int k = 0; k < 6; k++) x[k] = j + k < p.splits ? p.p[(j + k) * stride + i] : 0.f;
#pragma unroll
    for (int k = 0; k < 6; k++) v += x[k];
  }
  return v;
}

// 32 values for the next product: block b of row t, rows of K values.
__device__ __forceinline__ void emit32(const Out& o, int64_t t, int K, int b, const float* v) {
  const int64_t i = t * (K / 32) + b;
  if (o.x)
#pragma unroll
    for (int j = 0; j < 8; j++)
      reinterpret_cast<float4*>(o.x + i * 32)[j] = make_float4(v[4 * j], v[4 * j + 1], v[4 * j + 2], v[4 * j + 3]);
  if (o.a.q) store_mx8(v, o.a.q + i * 32, o.a.e + i);
  if (o.a.b) store_bf16x32(v, o.a.b + i * 32);
  if (o.a.i) store_mi8(v, o.a.i + i * 32, o.a.ie + i);
}

__device__ __forceinline__ void reduce_body(Part in, bool relu2, Out o, int64_t i) {
  if (i >= int64_t(in.rows) * (in.N / 32)) return;
  const int64_t stride = int64_t(in.rows) * in.N;
  float v[32];
#pragma unroll
  for (int j = 0; j < 32; j++) v[j] = 0.f;
  const float4* p = reinterpret_cast<const float4*>(in.p + i * 32);
  for (int k = 0; k < in.splits; k += 3) {  // (the loads of three partials at once)
    float4 x[3][8];
#pragma unroll
    for (int h = 0; h < 3; h++)
#pragma unroll
      for (int j = 0; j < 8; j++) x[h][j] = k + h < in.splits ? p[(k + h) * (stride / 4) + j] : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int h = 0; h < 3; h++)
#pragma unroll
      for (int j = 0; j < 8; j++) v[4 * j] += x[h][j].x, v[4 * j + 1] += x[h][j].y, v[4 * j + 2] += x[h][j].z, v[4 * j + 3] += x[h][j].w;
  }
  if (relu2)
#pragma unroll
    for (int j = 0; j < 32; j++) v[j] = relu2f(v[j]);
  emit32(o, i / (in.N / 32), in.N, int(i % (in.N / 32)), v);
}

// A thread per (token, head).
__device__ __forceinline__ void gdp_out_body(const float* o, const float* z, int ldz, const float* w, int T, Out out, int64_t i) {
  constexpr int H = M::kVHeads, D = M::kVDim;
  if (i >= int64_t(T) * H) return;
  const int64_t t = i / H;
  const int h = int(i % H);
  const float* src = o + ((t * M::kUpdates + M::kUpdates - 1) * H + h) * D;
  float v[D], sq = 0.f;
#pragma unroll
  for (int d = 0; d < D; d++) v[d] = src[d] * siluf(z[t * ldz + h * D + d]), sq += v[d] * v[d];
  const float r = rsqrtf(sq / D + M::kEps);
#pragma unroll
  for (int d = 0; d < D; d++) v[d] *= r * w[h * D + d];
#pragma unroll
  for (int b = 0; b < D / 32; b++) emit32(out, t, H * D, h * (D / 32) + b, v + 32 * b);
}

// Warp per token: lane l holds experts l + 32 j.
__device__ __forceinline__ void route_body(const Part& logits, const float* bias, int T, int32_t* ids, float* w, int t) {
  constexpr int J = M::kExperts / 32, K = M::kExpertsUsed;
  const int lane = threadIdx.x % 32;
  if (t >= T) return;
  float sc[J], v[J];
#pragma unroll
  for (int j = 0; j < J; j++) sc[j] = sigmoidf(at(logits, t, lane + 32 * j)), v[j] = sc[j] + bias[lane + 32 * j];
  float top[K];
  int topi[K];
#pragma unroll
  for (int k = 0; k < K; k++) {
    float bv = -INFINITY;
    int bi = INT_MAX;
#pragma unroll
    for (int j = 0; j < J; j++)
      if (v[j] > bv) bv = v[j], bi = lane + 32 * j;
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (ov > bv || (ov == bv && oi < bi)) bv = ov, bi = oi;
    }
    float s = 0.f;
#pragma unroll
    for (int j = 0; j < J; j++)
      if (lane + 32 * j == bi) s = sc[j], v[j] = -INFINITY;
    top[k] = __shfl_sync(0xffffffffu, s, bi % 32), topi[k] = bi;
  }
  if (lane == 0) {
    float sum = 0.f;
#pragma unroll
    for (int k = 0; k < K; k++) sum += top[k];
#pragma unroll
    for (int k = 0; k < K; k++) {
      ids[t * K + k] = topi[k], w[t * K + k] = top[k] / sum * M::kRoutedScale;
    }
  }
}

// One block: a row's activations are 48 words of 16 bytes and 6 of scales.
__device__ __forceinline__ void publish_body(const int32_t* ids, const MxAct& lat, int T, const ExpertLink& k) {
  constexpr int A = M::kExpertsUsed, W = M::kLatent / 16;
  for (int i = threadIdx.x; i < T * A; i += kStepThreads) k.mail->ids[i] = ids[i];
  for (int i = threadIdx.x; i < T * W; i += kStepThreads)
    reinterpret_cast<uint4*>(k.mail->q)[i] = reinterpret_cast<const uint4*>(lat.i)[i];
  for (int i = threadIdx.x; i < T * (M::kLatent / 128); i += kStepThreads)
    reinterpret_cast<uint32_t*>(k.mail->e)[i] = reinterpret_cast<const uint32_t*>(lat.ie)[i];
  __threadfence_system();
  __syncthreads();
  if (threadIdx.x == 0) *const_cast<volatile uint32_t*>(&k.mail->tick) = ++*k.tick;
}

// A block a token, a thread per assignment and 32 values.
__device__ __forceinline__ void combine_body(const Part& y, const int32_t* slot, const float* w, const float* nw, Out out, const ExpertLink& k, const int32_t* ids, int64_t t) {
  constexpr int A = M::kExpertsUsed, B = M::kLatent / 32;
  __shared__ float sv[A][M::kLatent];
  __shared__ float red[B];
  const int j = threadIdx.x / B, b = threadIdx.x % B;
  const int64_t a = t * A + j;
  bool cpu = false;
  if (k.reply) {
    cpu = size_t(k.tab[ids[a]] - k.host) < k.host_bytes;
    if (cpu && b == 0) {  // (one thread an expert polls)
      const uint32_t want = *k.tick;
      const long long t0 = clock64();
      while (*const_cast<volatile uint32_t*>(&k.reply->tick[k.layer]) != want)
        if (clock64() - t0 > 20000000000ll) {  // (about 8 s: the host is gone)
          *const_cast<volatile uint32_t*>(k.fail) = 1;
          break;
        }
    }
    __syncthreads();
    __threadfence_system();
  }
  float v[32], sq = 0.f;
#pragma unroll
  for (int d = 0; d < 32; d++) v[d] = 0.f;
  const int64_t stride = int64_t(y.rows) * y.N;
  const float4* p = reinterpret_cast<const float4*>(cpu ? k.reply->y[a] + b * 32 : y.p + int64_t(slot ? slot[a] : a) * y.N + b * 32);
  const int splits = cpu ? 1 : y.splits;
  for (int c = 0; c < splits; c += 4) {  // (the loads of four partials at once)
    float4 x[4][8];
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
      for (int d = 0; d < 8; d++) x[i][d] = c + i < splits ? p[(c + i) * (stride / 4) + d] : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
      for (int d = 0; d < 8; d++) v[4 * d] += x[i][d].x, v[4 * d + 1] += x[i][d].y, v[4 * d + 2] += x[i][d].z, v[4 * d + 3] += x[i][d].w;
  }
#pragma unroll
  for (int d = 0; d < 32; d++) sv[j][b * 32 + d] = v[d] * w[a];
  __syncthreads();
  if (j) return;
#pragma unroll
  for (int d = 0; d < 32; d++) {
    v[d] = 0.f;
#pragma unroll
    for (int i = 0; i < A; i++) v[d] += sv[i][b * 32 + d];
    sq += v[d] * v[d];
  }
  red[b] = sq;
  __syncwarp(0xffffffu);
  float sum = 0.f;
#pragma unroll
  for (int i = 0; i < B; i++) sum += red[i];
  const float r = rsqrtf(sum / M::kLatent + M::kEps);
#pragma unroll
  for (int d = 0; d < 32; d++) v[d] *= r * nw[b * 32 + d];
  emit32(out, t, M::kLatent, b, v);
}

// Block (token, head): 5 warps: q, k of the 3 updates (4 channels a thread), v (warp 4: 6 a thread).
constexpr int kPrepThreads = 160;
// x(t, c): channel c of row t; alpha(t, h), beta(t, i): the raw rows.
template <class X, class A, class B>
__device__ __forceinline__ void gdp_prep_body(const X& x, const A& alpha, const B& raw_beta, const float* conv, const float* cw, const float* a, const float* dt, float* q, float* k, float* v, float* g, float* beta, const LaneMap* lm, int64_t stride, int t, int h) {
  constexpr int H = M::kKHeads, R = M::kUpdates, DK = M::kKDim, DV = M::kVDim, W = M::kConvK;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int dep = lm ? lm->depth[t] : t;  // rows of the sequence before it in the call
  if (lm) conv += lm->slot[t] * stride;
  auto channel = [&](int c) {
    float y = 0.f;
#pragma unroll
    for (int i = 0; i < W; i++) {
      const int p = i - (W - 1);
      y += cw[c * W + i] * (dep + p < 0 ? conv[c * (W - 1) + dep + p + W - 1] : x(t + p, c));
    }
    return siluf(y);
  };
  const int64_t row = int64_t(t) * R;
  if (warp < 4) {
    const int c0 = warp == 0 ? h * DK : M::kQ + ((warp - 1) * H + h) * DK;
    float y[DK / 32], sq = 0.f;
#pragma unroll
    for (int i = 0; i < DK / 32; i++) y[i] = channel(c0 + lane * (DK / 32) + i), sq += y[i] * y[i];
    float r = rsqrtf(warp_sum(sq) + 1e-6f);
    if (warp == 0) r *= 0.08838834764831845f;  // 1 / sqrt(128)
#pragma unroll
    for (int i = 0; i < DK / 32; i++) {
      const int d = lane * (DK / 32) + i;
      if (warp == 0) {
#pragma unroll
        for (int u = 0; u < R; u++) q[((row + u) * H + h) * DK + d] = u == R - 1 ? y[i] * r : 0.f;
      } else {
        k[((row + warp - 1) * H + h) * DK + d] = y[i] * r;
      }
    }
    return;
  }
#pragma unroll
  for (int u = 0; u < R; u++) {
    const int c0 = M::kQ + R * M::kQ + (u * H + h) * DV;
#pragma unroll
    for (int i = 0; i < DV / 32; i++)
      v[((row + u) * H + h) * DV + lane * (DV / 32) + i] = channel(c0 + lane * (DV / 32) + i);
  }
  if (lane < R) {
    beta[(row + lane) * H + h] = sigmoidf(raw_beta(t, lane * H + h));
    g[(row + lane) * H + h] = lane ? 0.f : softplusf(alpha(t, h) + dt[h]) * a[h];
  }
}

constexpr int kP = kPageTokens;
constexpr int kVAt = kP * M::kHeadDim, kIAt = 2 * kVAt, kKeAt = kIAt + kP * M::kIdxDim, kVeAt = kKeAt + 2 * kP,
              kIeAt = kVeAt + 2 * kP;

// Codes of 128 values (a warp, 4 a lane) under one scale; returns the scale's code.
__device__ __forceinline__ uint8_t warp_fp8(const float* v, uint32_t* codes) {
  float amax = 0.f;
#pragma unroll
  for (int i = 0; i < 4; i++) amax = fmaxf(amax, fabsf(v[i]));
  for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
  const uint8_t e = e8m0_for(amax);
  const float inv = e8m0_inv(e);
  *codes = pack_e4m3x4(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv);
  return e;
}

// Block per token, 5 warps: K's two halves, V's, the indexer's key.
// x(t, c): column c of row t of q | k | v.
template <class X>
__device__ __forceinline__ void kv_store_body(const X& x, int k_at, int v_at, const Part& ik, const float* nw, const float* nb, Seq sq, uint8_t* pool, int t) {
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int p = sq.pos(t), c = p % kP;
  uint8_t* page = pool + int64_t(sq.table(t)[p / kP]) * kPageBytes;
  float v[4];
  uint32_t codes;
  if (warp < 4) {
#pragma unroll
    for (int i = 0; i < 4; i++) v[i] = x(t, (warp < 2 ? k_at : v_at) + (warp % 2) * 128 + lane * 4 + i);
    const uint8_t e = warp_fp8(v, &codes);
    *reinterpret_cast<uint32_t*>(page + (warp < 2 ? 0 : kVAt) + c * M::kHeadDim + (warp % 2) * 128 + lane * 4) = codes;
    if (lane == 0) page[(warp < 2 ? kKeAt : kVeAt) + 2 * c + warp % 2] = e;
    return;
  }
  float mean = 0.f, var = 0.f;
#pragma unroll
  for (int i = 0; i < 4; i++) v[i] = at(ik, t, lane * 4 + i), mean += v[i];
  mean = warp_sum(mean) / M::kIdxDim;
#pragma unroll
  for (int i = 0; i < 4; i++) v[i] -= mean, var += v[i] * v[i];
  const float r = rsqrtf(warp_sum(var) / M::kIdxDim + M::kIdxEps);
#pragma unroll
  for (int i = 0; i < 4; i++) v[i] = v[i] * r * nw[lane * 4 + i] + nb[lane * 4 + i];
  const uint8_t e = warp_fp8(v, &codes);
  *reinterpret_cast<uint32_t*>(page + kIAt + c * M::kIdxDim + lane * 4) = codes;
  if (lane == 0) page[kIeAt + c] = e;
}

}  // namespace
}  // namespace q27::nc
