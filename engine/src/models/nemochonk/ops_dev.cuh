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

#ifndef NC_GG
#define NC_GG 0  // 1: step_gg.cu, whose tasks write q8_1 rows
#endif

constexpr int kStepThreads = 256;  // threads a block of publish (and of step.cu)
constexpr int kD = M::kHidden, kS = M::kStreams;

__device__ __forceinline__ float warp_sum(float v) {
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
// Shared memory for the larger arrays of a body, one at a time: a launch that holds several bodies would add theirs up,
// and fewer of its blocks fit a multiprocessor.
#if NC_GG
constexpr int kBlockBytes = 41 * 1024;
#else
constexpr int kBlockBytes = 37 * 1024;
#endif
__device__ __forceinline__ uint8_t* block_bytes() {
  __shared__ alignas(16) uint8_t m[kBlockBytes];
  return m;
}
template <class A>
__device__ __forceinline__ A& block_memory() {
  static_assert(sizeof(A) <= kBlockBytes && alignof(A) <= 16);
  return *reinterpret_cast<A*>(block_bytes());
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
    for (int k = 0; k < 6; k++) x[k] = j + k < p.splits ? __ldcg(p.p + (j + k) * stride + i) : 0.f;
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

// The kernels of rows below: a thread per four consecutive values, 256 (or whole warps) a block. (One that holds more
// takes twice the registers and code, and a step's kernels run so briefly that they wait for their instructions.)
// Four values of a product: number g of row t.
__device__ __forceinline__ float4 load4(const Part& p, int64_t t, int g) {
  const float4* q = reinterpret_cast<const float4*>(p.p) + t * (p.N / 4) + g;
  float4 v = __ldcg(q);
  for (int k = 1; k < p.splits; k++) {
    const float4 x = __ldcg(q + k * (int64_t(p.rows) * p.N / 4));
    v.x += x.x, v.y += x.y, v.z += x.z, v.w += x.w;
  }
  return v;
}
// Into the formats of the next product; i: the four values' number in the output (i % 8 == lane % 8, all lanes active).
__device__ __forceinline__ void emit4(const Out& o, int64_t i, const float4& v) {
  if (o.x) reinterpret_cast<float4*>(o.x)[i] = v;
  if (o.a.b) reinterpret_cast<uint2*>(o.a.b)[i] = make_uint2(pack_bf16(v.x, v.y), pack_bf16(v.z, v.w));
#if NC_GG
  if (!o.g) return;
  float m = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
  for (int k = 4; k > 0; k >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, k));
  const float d = m / 127.f;
  auto code = [&](float x) { return m == 0.f ? 0 : int(roundf(x / d)); };
  const int c[4] = {code(v.x), code(v.y), code(v.z), code(v.w)};
  int sum = c[0] + c[1] + c[2] + c[3];
#pragma unroll
  for (int k = 4; k > 0; k >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, k);
  reinterpret_cast<uint32_t*>(o.g)[i] = (uint32_t(c[0]) & 255u) | (uint32_t(c[1]) & 255u) << 8 | (uint32_t(c[2]) & 255u) << 16 | uint32_t(c[3]) << 24;
  if (threadIdx.x % 8 == 0) {
    const float d16 = __half2float(__float2half_rn(d));
    o.gs[i / 8] = make_float2(d16, d16 * float(sum));
  }
#else
  if (!o.a.q && !o.a.i) return;
  float m = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
  for (int k = 4; k > 0; k >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, k));
  const bool first = threadIdx.x % 8 == 0;
  if (o.a.q) {
    const uint8_t e = e8m0_for(m);
    const float c = e8m0_inv(e);
    reinterpret_cast<uint32_t*>(o.a.q)[i] = pack_e4m3x4(v.x * c, v.y * c, v.z * c, v.w * c);
    if (first) o.a.e[i / 8] = e;
  }
  if (o.a.i) {
    const int s = min(max(int(__float_as_uint(m) >> 23) - 6, 1), 253);
    const float c = __uint_as_float(uint32_t(254 - s) << 23);
    auto code = [&](float x) { return uint32_t(min(max(int(rintf(x * c)), -127), 127)) & 255u; };
    reinterpret_cast<uint32_t*>(o.a.i)[i] = code(v.x) | code(v.y) << 8 | code(v.z) << 16 | code(v.w) << 24;
    if (first) o.a.ie[i / 8] = uint8_t(s);
  }
#endif
}
#if NC_GG
// 32 values, a lane one: q8_1 block i.
__device__ __forceinline__ void emit_warp_q8(float v, int8_t* g, float2* gs, int64_t i) {
  float m = fabsf(v);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
  const float d = m / 127.f;
  const int c = m == 0.f ? 0 : int(roundf(v / d)), l = threadIdx.x % 32;
  int sum = c;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
  g[i * 32 + l] = int8_t(c);
  if (l == 0) {
    const float d16 = __half2float(__float2half_rn(d));
    gs[i] = make_float2(d16, d16 * float(sum));
  }
}
#endif
__device__ __forceinline__ float sum4(const float4& v) { return v.x + v.y + v.z + v.w; }
__device__ __forceinline__ float sq4(const float4& v) { return v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w; }
__device__ __forceinline__ float block_sum8(float v) {  // (a block of eight warps)
  __shared__ float s[8];
  v = warp_sum(v);
  if (threadIdx.x % 32 == 0) s[threadIdx.x / 32] = v;
  __syncthreads();
  v = 0.f;
#pragma unroll
  for (int i = 0; i < 8; i++) v += s[i];
  __syncthreads();
  return v;
}

// What the launch itself wrote is read with __ldcg: a flow does not empty the L1 caches between its tasks.
// A body calls ready() between the loads of its constants and states and the first use of its inputs: in a flow (step.cu)
// it waits there for the inputs, and what comes from the memory is on the way by then.
struct Now {
  __device__ __forceinline__ void operator()() const {}
};
constexpr int kFours = kD / 4 / kStepThreads;  // a thread's float4 of a row
__device__ __forceinline__ void load_row(float4* v, const float* x) {
#pragma unroll
  for (int r = 0; r < kFours; r++) v[r] = reinterpret_cast<const float4*>(x)[r * kStepThreads + threadIdx.x];
}
// RMSNorm(v) * w; LayerNorm(v) * w + b
__device__ __forceinline__ void rms_row(float4* v, const float4* w) {
  float s = 0.f;
#pragma unroll
  for (int r = 0; r < kFours; r++) s += sq4(v[r]);
  s = rsqrtf(block_sum8(s) / kD + M::kEps);
#pragma unroll
  for (int r = 0; r < kFours; r++) v[r].x *= s * w[r].x, v[r].y *= s * w[r].y, v[r].z *= s * w[r].z, v[r].w *= s * w[r].w;
}
__device__ __forceinline__ void layer_norm_row(float4* v, const float4* w, const float4* b) {
  float s = 0.f;
#pragma unroll
  for (int r = 0; r < kFours; r++) s += sum4(v[r]);
  const float m = block_sum8(s) / kD;
  s = 0.f;
#pragma unroll
  for (int r = 0; r < kFours; r++) v[r].x -= m, v[r].y -= m, v[r].z -= m, v[r].w -= m, s += sq4(v[r]);
  s = rsqrtf(block_sum8(s) / kD + M::kIdxEps);
#pragma unroll
  for (int r = 0; r < kFours; r++) {
    v[r].x = v[r].x * s * w[r].x + b[r].x, v[r].y = v[r].y * s * w[r].y + b[r].y;
    v[r].z = v[r].z * s * w[r].z + b[r].z, v[r].w = v[r].w * s * w[r].w + b[r].w;
  }
}
__device__ __forceinline__ void emit_row(const Out& o, int64_t t, const float4* v) {
#pragma unroll
  for (int r = 0; r < kFours; r++) emit4(o, t * (kD / 4) + r * kStepThreads + threadIdx.x, v[r]);
}

// PortWork (ops.h) with its small matrices; a block a token.
struct PortOp {
  float* h;
  int T, reads;
  bool write;
  float mix[kS][kS], wr[kS], rd[2][kS];
  Part y0, y1;
  const float* norm[2];
  Out out[2];
  const float *ln_w, *ln_b;
  Out ln;
  explicit PortOp(const PortWork& x) : h(x.h), T(x.T), reads(x.reads), write(x.mix != nullptr), y0(x.y0), y1(x.y1),
                                       norm{x.norm[0], x.norm[1]}, out{x.out[0], x.out[1]}, ln_w(x.ln_w), ln_b(x.ln_b), ln(x.ln) {
    for (int r = 0; r < kS; r++) {
      wr[r] = write ? x.write[r] : 0.f;
      for (int k = 0; k < kS; k++) mix[r][k] = write ? x.mix[r * kS + k] : 0.f;
      for (int i = 0; i < 2; i++) rd[i][r] = i < reads ? x.read[i][r] : 0.f;
    }
  }
  static int blocks(const PortWork& x) { return x.T; }
  static __device__ __forceinline__ void axpy(float4& a, float c, const float4& x) { a.x += c * x.x, a.y += c * x.y, a.z += c * x.z, a.w += c * x.w; }
  template <class W = Now>
  __device__ __forceinline__ void run(int t, const W& ready = W()) const {
    float4 x[kFours][kS], v[kFours], n[2][kFours];
    if (reads > 0) load_row(n[0], norm[0]);
    if (reads > 1) load_row(n[1], norm[1]);
    // (in the shared memory: for the registers they are too many)
    auto& s_ln = block_memory<float4[2][kFours][kStepThreads]>();
    if (ln_w)
#pragma unroll
      for (int r = 0; r < kFours; r++) {
        const int c = r * kStepThreads + threadIdx.x;
        s_ln[0][r][threadIdx.x] = reinterpret_cast<const float4*>(ln_w)[c];
        s_ln[1][r][threadIdx.x] = reinterpret_cast<const float4*>(ln_b)[c];
      }
    ready();
    float4* h4 = reinterpret_cast<float4*>(h) + int64_t(t) * kS * (kD / 4) + threadIdx.x;
#pragma unroll
    for (int r = 0; r < kFours; r++)
#pragma unroll
      for (int s = 0; s < kS; s++) x[r][s] = __ldcg(h4 + s * (kD / 4) + r * kStepThreads);
    if (write) {
#pragma unroll
      for (int r = 0; r < kFours; r++) v[r] = load4(y0, t, r * kStepThreads + threadIdx.x);
      if (y1.p)
#pragma unroll
        for (int r = 0; r < kFours; r++) axpy(v[r], 1.f, load4(y1, t, r * kStepThreads + threadIdx.x));
#pragma unroll
      for (int r = 0; r < kFours; r++) {
        float4 o[kS];
#pragma unroll
        for (int i = 0; i < kS; i++) {
          o[i] = make_float4(wr[i] * v[r].x, wr[i] * v[r].y, wr[i] * v[r].z, wr[i] * v[r].w);
#pragma unroll
          for (int s = 0; s < kS; s++) axpy(o[i], mix[i][s], x[r][s]);
        }
#pragma unroll
        for (int i = 0; i < kS; i++) x[r][i] = o[i], h4[i * (kD / 4) + r * kStepThreads] = o[i];
      }
    }
#pragma unroll
    for (int i = 1; i >= 0; i--) {  // (the second one first: the experts' chain is the longer one)
      if (i >= reads) continue;
#pragma unroll
      for (int r = 0; r < kFours; r++) {
        v[r] = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int s = 0; s < kS; s++) axpy(v[r], rd[i][s], x[r][s]);
      }
      rms_row(v, n[i]);
      emit_row(out[i], t, v);
    }
    if (ln_w) {
      float4 lw[kFours], lb[kFours];
#pragma unroll
      for (int r = 0; r < kFours; r++) lw[r] = s_ln[0][r][threadIdx.x], lb[r] = s_ln[1][r][threadIdx.x];
      layer_norm_row(v, lw, lb);
      emit_row(ln, t, v);
    }
  }
};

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

// Half a warp per (token, head), i: the thread among all.
template <class W = Now>
__device__ __forceinline__ void gdp_out_body(const float* o, const float* z, int ldz, const float* w, int T, const Out& out, int64_t i, const W& ready = W()) {
  constexpr int H = M::kVHeads, D = M::kVDim, L = D / 4;
  static_assert(L == 16 && H % 2 == 0);
  const int64_t t = i / (H * L);
  const int d = int(i % (H * L));
  const float4 n = reinterpret_cast<const float4*>(w)[d];
  ready();
  if (t >= T) return;
  const float4 a = __ldcg(reinterpret_cast<const float4*>(o) + (t * M::kUpdates + M::kUpdates - 1) * (H * L) + d);
  const float4 g = __ldcg(reinterpret_cast<const float4*>(z + t * ldz + d * 4));
  float4 v = make_float4(a.x * siluf(g.x), a.y * siluf(g.y), a.z * siluf(g.z), a.w * siluf(g.w));
  float s = sq4(v);
  for (int k = L / 2; k > 0; k >>= 1) s += __shfl_xor_sync(0xffffffffu, s, k);
  s = rsqrtf(s / D + M::kEps);
  v.x *= s * n.x, v.y *= s * n.y, v.z *= s * n.z, v.w *= s * n.w;
  emit4(out, i, v);
}

// A warp a token.
template <class W = Now>
__device__ __forceinline__ void route_body(const Part& logits, const float* bias, int T, int32_t* ids, float* w, int t, const W& ready = W(), int32_t* s_ids = nullptr) {
  constexpr int J = M::kExperts / 32, K = M::kExpertsUsed;
  const int lane = threadIdx.x % 32;
  float4 bs[J / 4];
#pragma unroll
  for (int g = 0; g < J / 4; g++) bs[g] = reinterpret_cast<const float4*>(bias)[g * 32 + lane];
  ready();
  if (t >= T) return;
  // (value j is expert at(j): four in a row, 32 lanes of them, J / 4 times)
  auto expert = [&](int j) { return 4 * (j / 4 * 32 + lane) + j % 4; };
  float sc[J], v[J];
#pragma unroll
  for (int g = 0; g < J / 4; g++) {
    const float4 x = load4(logits, t, g * 32 + lane), b = bs[g];
    sc[4 * g] = sigmoidf(x.x), sc[4 * g + 1] = sigmoidf(x.y), sc[4 * g + 2] = sigmoidf(x.z), sc[4 * g + 3] = sigmoidf(x.w);
    v[4 * g] = sc[4 * g] + b.x, v[4 * g + 1] = sc[4 * g + 1] + b.y, v[4 * g + 2] = sc[4 * g + 2] + b.z, v[4 * g + 3] = sc[4 * g + 3] + b.w;
  }
  // (`|` and `&` below: `||` and `&&` become a branch a value, in which the lanes part.)
  // The K-th of the lanes' best values bounds the K-th of all from below: the few values from there on are ranked among
  // themselves (of equals the lowest expert is first).
  struct alignas(16) Candidate {
    float v, s;
    int expert;
  };
  constexpr int kMost = K * J;  // candidates (more only if many are equal), and a place for what is none
  __shared__ alignas(16) float s_best[kStepThreads / 32][32];
  auto& s_c = block_memory<Candidate[kStepThreads / 32][kMost + 1]>();
  __shared__ float s_s[kStepThreads / 32][K];
  const int warp = threadIdx.x / 32;
  float top = v[0];
#pragma unroll
  for (int j = 1; j < J; j++) top = fmaxf(top, v[j]);
  s_best[warp][lane] = top;
  __syncwarp();
  int before = 0;
#pragma unroll
  for (int o = 0; o < 32; o += 4) {
    const float4 x = *reinterpret_cast<const float4*>(&s_best[warp][o]);
    before += int(x.x > top | (x.x == top & o < lane)) + int(x.y > top | (x.y == top & o + 1 < lane)) +
              int(x.z > top | (x.z == top & o + 2 < lane)) + int(x.w > top | (x.w == top & o + 3 < lane));
  }
  const uint32_t kth = __ballot_sync(0xffffffffu, before == K - 1);
  const float floor = __shfl_sync(0xffffffffu, top, __ffs(kth) - 1);
  int n = 0;
#pragma unroll
  for (int j = 0; j < J; j++) {
    const uint32_t m = __ballot_sync(0xffffffffu, v[j] >= floor);
    const int at = v[j] >= floor ? n + __popc(m & ((1u << lane) - 1u)) : kMost;
    *reinterpret_cast<float4*>(&s_c[warp][min(at, kMost)]) = make_float4(v[j], sc[j], __int_as_float(expert(j)), 0.f);
    n += __popc(m);
  }
  n = min(n, kMost);
  __syncwarp();
  for (int c = lane; c < n; c += 32) {  // (a candidate a lane; there are about ten)
    const float4 x = *reinterpret_cast<const float4*>(&s_c[warp][c]);
    const int e = __float_as_int(x.z);
    int rank = 0;
    for (int i = 0; i < n; i++) {
      const float4 y = *reinterpret_cast<const float4*>(&s_c[warp][i]);
      rank += int(y.x > x.x | (y.x == x.x & __float_as_int(y.z) < e));
    }
    if (rank < K) ids[t * K + rank] = e, s_s[warp][rank] = x.y;
    if (rank < K && s_ids) s_ids[warp * K + rank] = e;
  }
  __syncwarp();
  if (lane < K) {
    float sum = 0.f;
#pragma unroll
    for (int k = 0; k < K; k++) sum += s_s[warp][k];
    w[t * K + lane] = s_s[warp][lane] / sum * M::kRoutedScale;
  }
}

// One block: a row's activations are 48 words of 16 bytes and 6 of scales.
// (kQ8: q8_1 rows, their factors.)
template <bool kQ8 = false>
__device__ __forceinline__ void publish_body(const int32_t* ids, const Out& lat, int T, const ExpertLink& k) {
  constexpr int A = M::kExpertsUsed, W = M::kLatent / 16;
  for (int i = threadIdx.x; i < T * A; i += kStepThreads) k.mail->ids[i] = __ldcg(ids + i);
  for (int i = threadIdx.x; i < T * W; i += kStepThreads)
    reinterpret_cast<uint4*>(k.mail->q)[i] = __ldcg(reinterpret_cast<const uint4*>(kQ8 ? lat.g : lat.a.i) + i);
  if constexpr (kQ8)
    for (int i = threadIdx.x; i < T * (M::kLatent / 32); i += kStepThreads) k.mail->d[0][i] = __ldcg(&lat.gs[i].x);
  else
    for (int i = threadIdx.x; i < T * (M::kLatent / 128); i += kStepThreads)
      reinterpret_cast<uint32_t*>(k.mail->e)[i] = __ldcg(reinterpret_cast<const uint32_t*>(lat.a.ie) + i);
  __threadfence_system();
  __syncthreads();
  if (threadIdx.x == 0) *const_cast<volatile uint32_t*>(&k.mail->tick) = *k.tick = __ldcg(k.tick) + 1;
}

// A block a token (its last two warps idle, but in every barrier).
template <class W = Now>
__device__ __forceinline__ void combine_body(const Part& y, const int32_t* slot, const float* w, const float* nw, const Out& out, const ExpertLink& k, const int32_t* ids, int64_t t, const W& ready = W()) {
  constexpr int A = M::kExpertsUsed, G = M::kLatent / 4;
  static_assert(G % 32 == 0 && G <= kStepThreads && A <= 32);
  __shared__ const float4* from[A];
  __shared__ bool cpu[A];
  const int i = threadIdx.x;
  const float4 n = i < G ? reinterpret_cast<const float4*>(nw)[i] : make_float4(0.f, 0.f, 0.f, 0.f);
  ready();
  if (i < A) {
    const int64_t a = t * A + i;
    cpu[i] = k.reply && size_t(k.tab[__ldcg(ids + a)] - k.host) < k.host_bytes;
    from[i] = reinterpret_cast<const float4*>(cpu[i] ? k.reply->y[a] : y.p + int64_t(slot ? slot[a] : a) * y.N);
  }
  __syncthreads();
  if (k.reply && i == 0) {
    bool any = false;
    for (int j = 0; j < A; j++) any |= cpu[j];
    // (past the L1: a launch runs several layers, whose counters share a line it may hold from an earlier one)
    const uint32_t want = __ldcg(k.tick);
    const long long t0 = clock64();
    while (any && *const_cast<volatile uint32_t*>(&k.reply->tick[k.layer]) != want)
      if (clock64() - t0 > 20000000000ll) {  // (about 8 s: the host is gone)
        volatile uint32_t* f = k.fail;  // (ExpertTier::check says it)
        f[1] = uint32_t(k.layer), f[2] = want, f[3] = *const_cast<volatile uint32_t*>(&k.reply->tick[k.layer]);
        f[0] = 1;
        break;
      }
    __threadfence_system();
  }
  __syncthreads();
  float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
  if (i < G) {
    float4 x[A];
#pragma unroll
    for (int j = 0; j < A; j++) x[j] = __ldcg(from[j] + i);
    if (y.splits > 1)
      for (int j = 0; j < A; j++)
        for (int c = 1; c < y.splits && !cpu[j]; c++) {
          const float4 p = from[j][i + c * (int64_t(y.rows) * y.N / 4)];
          x[j].x += p.x, x[j].y += p.y, x[j].z += p.z, x[j].w += p.w;
        }
#pragma unroll
    for (int j = 0; j < A; j++) PortOp::axpy(v, __ldcg(w + t * A + j), x[j]);
  }
  const float s = rsqrtf(block_sum8(sq4(v)) / M::kLatent + M::kEps);
  if (i >= G) return;
  v.x *= s * n.x, v.y *= s * n.y, v.z *= s * n.z, v.w *= s * n.w;
  emit4(out, t * G + i, v);
}

// Block (token, head): 5 warps: q, k of the 3 updates (4 channels a thread), v (warp 4: 6 a thread).
constexpr int kPrepThreads = 160;
// x(t, c): channel c of row t; alpha(t, h), beta(t, i): the raw rows.
template <class X, class A, class B, class W = Now>
__device__ __forceinline__ void gdp_prep_body(const X& x, const A& alpha, const B& raw_beta, const float* conv, const float* cw, const float* a, const float* dt, float* q, float* k, float* v, float* g, float* beta, const LaneMap* lm, int64_t stride, int t, int h, const W& ready = W()) {
  constexpr int H = M::kKHeads, R = M::kUpdates, DK = M::kKDim, DV = M::kVDim, C = M::kConvK;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int dep = lm ? lm->depth[t] : t;  // rows of the sequence before it in the call
  if (lm) conv += lm->slot[t] * stride;
  // A thread's channels: 4 of q or a k (warps 0 .. 3), 2 of each v
  constexpr int NK = DK / 32, NV = DV / 32, N = R * NV;
  static_assert(NK <= N);
  const int n = warp < 4 ? NK : N;
  int at[N];
  float f[N][C], old[N][C - 1];
#pragma unroll
  for (int i = 0; i < N; i++) {
    at[i] = warp == 0 ? h * DK + lane * NK + i
            : warp < 4 ? M::kQ + ((warp - 1) * H + h) * DK + lane * NK + i
                       : M::kQ + R * M::kQ + (i / NV * H + h) * DV + lane * NV + i % NV;
#pragma unroll
    for (int j = 0; j < C; j++) f[i][j] = i < n ? cw[at[i] * C + j] : 0.f;
#pragma unroll
    for (int j = 0; j < C - 1; j++) old[i][j] = i < n && dep + j < C - 1 ? conv[at[i] * (C - 1) + dep + j] : 0.f;
  }
  const float a_h = a[h], dt_h = dt[h];
  ready();
  float y[N];
#pragma unroll
  for (int i = 0; i < N; i++) {
    y[i] = 0.f;
#pragma unroll
    for (int j = 0; j < C; j++) {
      const int p = j - (C - 1);  // (the row's distance)
      if (i < n) y[i] += f[i][j] * (dep + p < 0 ? old[i][j < C - 1 ? j : 0] : x(t + p, at[i]));
    }
    y[i] = siluf(y[i]);
  }
  const int64_t row = int64_t(t) * R;
  if (warp < 4) {
    float sq = 0.f;
#pragma unroll
    for (int i = 0; i < NK; i++) sq += y[i] * y[i];
    float r = rsqrtf(warp_sum(sq) + 1e-6f);
    if (warp == 0) r *= 0.08838834764831845f;  // 1 / sqrt(128)
#pragma unroll
    for (int i = 0; i < NK; i++) {
      const int d = lane * NK + i;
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
  for (int i = 0; i < N; i++) v[((row + i / NV) * H + h) * DV + lane * NV + i % NV] = y[i];
  if (lane < R) {
    beta[(row + lane) * H + h] = sigmoidf(raw_beta(t, lane * H + h));
    g[(row + lane) * H + h] = lane ? 0.f : softplusf(alpha(t, h) + dt_h) * a_h;
  }
}

constexpr int kP = kPageTokens;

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

__device__ __forceinline__ float e4m3_to_float(uint8_t x) { return float(__half(__nv_cvt_fp8_to_halfraw(x, __NV_E4M3))); }

// The same 128 values as NVFP4 under the warp's power-of-two scale (returned): a lane's 4 codes and the E4M3 scale of its
// 16 values (4 lanes). The E8M0 scale brings the largest value near E4M3's end, so the scales of small rows keep their
// precision.
__device__ __forceinline__ uint8_t warp_fp4(const float* v, uint16_t* codes, uint8_t* scale) {
  float a16 = 0.f;
#pragma unroll
  for (int i = 0; i < 4; i++) a16 = fmaxf(a16, fabsf(v[i]));
  a16 = fmaxf(a16, __shfl_xor_sync(0xffffffffu, a16, 1));
  a16 = fmaxf(a16, __shfl_xor_sync(0xffffffffu, a16, 2));
  float amax = a16;
  for (int o = 16; o > 2; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
  const uint8_t e = e8m0_for(amax);
  const float inv = e8m0_inv(e);
  *scale = __nv_cvt_float_to_fp8(a16 * inv * (1.f / 6.f), __NV_SATFINITE, __NV_E4M3);
  const float s = e4m3_to_float(*scale), r = s != 0.f ? 1.f / s : 0.f;
  *codes = uint16_t(cvt_e2m1x2(v[0] * inv * r, v[1] * inv * r) | (cvt_e2m1x2(v[2] * inv * r, v[3] * inv * r) << 8));
  return e;
}
// Four E2M1 codes as floats.
__device__ __forceinline__ float4 e2m1x4_to_float4(uint32_t x) {
  uint32_t lo, hi;
  asm("{\n.reg .b8 a, b;\n"
      "cvt.u8.u32 a, %2;\n"
      "cvt.u8.u32 b, %3;\n"
      "cvt.rn.f16x2.e2m1x2 %0, a;\n"
      "cvt.rn.f16x2.e2m1x2 %1, b;\n}"
      : "=r"(lo), "=r"(hi)
      : "r"(x & 0xffu), "r"((x >> 8) & 0xffu));
  const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&lo));
  const float2 g = __half22float2(*reinterpret_cast<const __half2*>(&hi));
  return make_float4(f.x, f.y, g.x, g.y);
}

// Block per token, 5 warps: K's two halves, V's, the indexer's key.
// x(t, c): column c of row t of q | k | v.
template <class X>
__device__ __forceinline__ void kv_store_body(const X& x, int k_at, int v_at, const Part& ik, const float* nw, const float* nb, Seq sq, uint8_t* pool, int t) {
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int p = sq.pos(t), c = p % kP;
  const KvLayout& l = sq.kv;
  uint8_t* page = pool + int64_t(sq.table(t)[p / kP]) * l.bytes;
  float v[4];
  uint32_t codes;
  if (warp < 4) {
#pragma unroll
    for (int i = 0; i < 4; i++) v[i] = x(t, (warp < 2 ? k_at : v_at) + (warp % 2) * 128 + lane * 4 + i);
    uint8_t e;
    const int d = c * M::kHeadDim + (warp % 2) * 128 + lane * 4;  // (the lane's first value among the page's)
    if (kv_fp4(l.type, warp < 2)) {
      uint16_t c4;
      uint8_t s4;
      e = warp_fp4(v, &c4, &s4);
      *reinterpret_cast<uint16_t*>(page + (warp < 2 ? 0 : l.v) + d / 2) = c4;
      if (lane % 4 == 0) page[(warp < 2 ? l.k4 : l.v4) + d / 16] = s4;
    } else {
      e = warp_fp8(v, &codes);
      *reinterpret_cast<uint32_t*>(page + (warp < 2 ? 0 : l.v) + d) = codes;
    }
    if (lane == 0) page[(warp < 2 ? l.ke : l.ve) + 2 * c + warp % 2] = e;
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
  *reinterpret_cast<uint32_t*>(page + l.idx + c * M::kIdxDim + lane * 4) = codes;
  if (lane == 0) page[l.idx_e + c] = e;
}

}  // namespace
}  // namespace q27::nc
