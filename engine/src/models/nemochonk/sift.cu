// See sift.h.
#include "sift.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <vector>

#include "gguf_decode.cuh"
#include "launch.cuh"
#include "mx_gemm.cuh"
#include "spec.h"

namespace q27::nc {
namespace {

constexpr int V = Sift::V, K = Sift::K, kSp = Sift::kSpecial, kSteps = K / 32, kPairs = V / 2;
constexpr int kGroups = Sift::kRows / 8;
constexpr int64_t kTile = mx_tile_bytes(Mx::W8, K);
static_assert(V % 128 == 0 && K % 128 == 0 && mx_seg(Mx::W8) == 512, "sift: shapes");

struct Work {
  uint32_t q[kGroups][kSteps / 4][32][8];  // int8 activations as the lanes' fragments of 4 steps
  uint32_t sp[kGroups][32][4];             // the special columns', 2 steps
  float qs[Sift::kRows], ss[Sift::kRows], norm[Sift::kRows], margin[Sift::kRows];
  uint64_t key[Sift::kRows];
  int32_t sum[Sift::kRows];   // of q
  int32_t best[Sift::kRows];  // the largest lower bound (ordered; of a raced row: of its scores)
  int32_t count[kGroups], taken[kGroups];
  int32_t list[kGroups][kPairs];
};

// fp32 as integers of the same order.
__device__ __forceinline__ int32_t ordered(float v) {
  const int32_t i = int32_t(__float_as_uint(v));
  return i < 0 ? i ^ 0x7fffffff : i;
}
__device__ __forceinline__ float unordered(int32_t i) { return __uint_as_float(uint32_t(i < 0 ? i ^ 0x7fffffff : i)); }

__device__ __forceinline__ void mma_u8s8_16832(int* acc, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
               : "+r"(acc[0]), "+r"(acc[1]), "+r"(acc[2]), "+r"(acc[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Sums (or the largest) of n values a thread over a block of W warps.
template <int W, int N, bool Max = false>
__device__ __forceinline__ void block_reduce(float (&v)[N]) {
  __shared__ float m[W][N];
  const int warp = threadIdx.x / 32;
#pragma unroll
  for (int i = 0; i < N; i++) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float u = __shfl_xor_sync(0xffffffffu, v[i], o);
      v[i] = Max ? fmaxf(v[i], u) : v[i] + u;
    }
    if (threadIdx.x % 32 == 0) m[warp][i] = v[i];
  }
  __syncthreads();
#pragma unroll
  for (int i = 0; i < N; i++) {
    v[i] = m[0][i];
#pragma unroll
    for (int j = 1; j < W; j++) v[i] = Max ? fmaxf(v[i], m[j][i]) : v[i] + m[j][i];
  }
  __syncthreads();
}

// ---- the copy

// The GGUF types whose matrices get a copy.
#define NC_SIFT_TYPES(X)                                                                                               \
  X(GgType::kQ8_0) X(GgType::kQ6K) X(GgType::kQ5K) X(GgType::kQ4K) X(GgType::kQ4_0) X(GgType::kIQ4XS) X(GgType::kIQ4NL)

// at(w, row, c): 4 values of row `row` from column c (a multiple of 4) of the matrix's tiles.
template <GgType kT>
struct GgWeights {
  __device__ static __forceinline__ float4 at(const uint8_t* w, int row, int c) {
    const uint8_t* unit = w + ((int64_t(row / 16) * (K / 256) + c / 256) * 16 + row % 16) * gg_unit_bytes(kT);
    const Frag f = decode<kT>(unit, c % 256 / 32, c % 16 / 4);
    const bool h = c % 32 >= 16;
    const uint32_t v = h ? f.w1 : f.w0;
    const float s = h ? f.s1 : f.s0, m = h && kMin16<kT> ? f.m1 : f.m;
    return make_float4(float(int8_t(v)) * s - m, float(int8_t(v >> 8)) * s - m, float(int8_t(v >> 16)) * s - m, float(int8_t(v >> 24)) * s - m);
  }
};
struct MxWeights {
  __device__ static __forceinline__ float4 at(const uint8_t* w, int row, int c) {
    const uint8_t* t = w + (row / 16) * kTile;
    const int r0 = row % 8, j = row / 8 % 2, st = c / 32, h = c % 32 / 16, t4 = c % 16 / 4;
    const uint32_t x = *reinterpret_cast<const uint32_t*>(t + st * 512 + (r0 * 4 + t4) * 16 + 4 * (j + 2 * h));
    const float s = e8m0_value(t[kSteps * 512 + st / 4 * 64 + row % 16 * 4 + st % 4]);
    const float4 f = e4m3x4_to_float4(x);
    return make_float4(f.x * s, f.y * s, f.z * s, f.w * s);
  }
};

// Thread per 4 columns: their RMS over every kEvery-th row.
constexpr int kEvery = 8;
template <class W>
__global__ void sift_columns_kernel(const uint8_t* w, float* rms) {
  const int c = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
  if (c >= K) return;
  double q[4] = {0, 0, 0, 0};
  for (int r = 0; r < V; r += kEvery) {
    const float4 v = W::at(w, r + r / kEvery % kEvery, c);
    q[0] += v.x * v.x, q[1] += v.y * v.y, q[2] += v.z * v.z, q[3] += v.w * v.w;
  }
  for (int i = 0; i < 4; i++) rms[c + i] = float(sqrt(q[i] / (V / kEvery)));
}

// Block (tile, r0): rows r0 and r0 + 8; threads (step, t4): 8 values a row.
constexpr int kBuild = kSteps * 4;
template <class W>
__global__ void sift_quant_kernel(Sift f) {
  const int tile = blockIdx.x / 8, r0 = blockIdx.x % 8, st = threadIdx.x / 4, t4 = threadIdx.x % 4;
  uint32_t word = 0;
  for (int j = 0; j < 2; j++) {
    const int row = tile * 16 + r0 + 8 * j;
    float y[8];
    for (int h = 0; h < 2; h++) {
      const int c = st * 32 + h * 16 + t4 * 4;
      const float4 v = W::at(f.w, row, c);
      const float u[4] = {v.x, v.y, v.z, v.w};
      for (int k = 0; k < 4; k++) y[4 * h + k] = f.col[c + k] > 0.f ? u[k] / f.col[c + k] : 0.f;
    }
    float yy[1] = {0.f};
    for (int k = 0; k < 8; k++) yy[0] += y[k] * y[k];
    block_reduce<kBuild / 32>(yy);
    const float sd = sqrtf(yy[0] / (K - kSp));
    // The code step of the smallest angle between the row and its codes, then the scale that makes the codes' logit
    // unbiased for the row's own direction.
    float bc = -1.f, bs = 0.f, bg = 0.f, be = 0.f;
    for (int i = 0; i < 5; i++) {
      const float s = sd * (0.8f + 0.1f * i);
      float q[2] = {0.f, 0.f};
      for (int k = 0; k < 8; k++) {
        const float x = s > 0.f && f.col[st * 32 + k / 4 * 16 + t4 * 4 + k % 4] > 0.f
                            ? (fminf(fmaxf(floorf(y[k] / s), -2.f), 1.f) + 0.5f) * s : 0.f;
        q[0] += x * y[k], q[1] += x * x;
      }
      block_reduce<kBuild / 32>(q);
      const float c = q[1] > 0.f ? q[0] / sqrtf(q[1]) : 0.f;
      if (c > bc) {
        const float g = q[0] > 0.f ? yy[0] / q[0] : 0.f;
        bc = c, bs = s, bg = g * s, be = fmaxf(g * g * q[1] - yy[0], 0.f);  // (|g q - y|^2, g q.y = y.y)
      }
    }
    for (int k = 0; k < 8; k++) {
      const int code = bs > 0.f ? int(fminf(fmaxf(floorf(y[k] / bs), -2.f), 1.f)) + 2 : 0;
      word |= uint32_t(code) << (8 * (k % 4) + 2 * (j + 2 * (k / 4)));
    }
    float sv = 0.f, m[1] = {0.f};
    if (threadIdx.x < kSp) {
      const int c = f.spidx[threadIdx.x];
      const float4 v = W::at(f.w, row, c & ~3);
      const float u[4] = {v.x, v.y, v.z, v.w};
      sv = u[c & 3] / f.spcol[threadIdx.x], m[0] = fabsf(sv);
    }
    block_reduce<kBuild / 32, 1, true>(m);
    const float ss = m[0] / 127.f;
    if (threadIdx.x < kSp) {
      const int c = threadIdx.x, lane = r0 * 4 + c % 16 / 4;
      uint8_t* o = reinterpret_cast<uint8_t*>(f.special + (int64_t(tile) * 64 + c / 32 * 32 + lane) * 4 + j + c % 32 / 16 * 2);
      o[c % 4] = uint8_t(int8_t(ss > 0.f ? rintf(sv / ss) : 0.f));
    }
    if (threadIdx.x == 0) f.scale[row] = make_float2(0.5f * bg, ss), f.err[row] = sqrtf(be / (K - kSp));
  }
  f.codes[((int64_t(tile) * (kSteps / 4) + st / 4) * 32 + r0 * 4 + t4) * 4 + st % 4] = word;
}

// ---- a call

// What a raced row (margin m < 0) goes by: the logit, or what its token's draw makes of it.
__device__ __forceinline__ float race_score(float l, float temperature, uint64_t key, int32_t tok) { return l / temperature - logf(race_exp(key, tok)); }
__device__ __forceinline__ float score(float l, float m, uint64_t key, int32_t tok) { return m < 0.f ? race_score(l, -m, key, tok) : l; }

struct Margins {
  float v[Sift::kRows];
};

// Block per activation row (up to a multiple of 8): its int8 forms, sums and norm.
__global__ void sift_act_kernel(Sift f, const float* x, int T, Work* w, const __grid_constant__ Margins margin, const uint64_t* keys) {
  pdl_trigger();
  pdl_wait();
  constexpr int kN = K / 256;
  const int t = blockIdx.x, i = threadIdx.x, g = t / 8, r = t % 8;
  if (t == 0 && i < kGroups) w->count[i] = 0, w->taken[i] = 0;
  float v[kN], sv = 0.f;
  float m[2] = {0.f, 0.f}, q[2] = {0.f, 0.f};
#pragma unroll
  for (int k = 0; k < kN; k++) {
    v[k] = t < T ? x[int64_t(t) * K + i * kN + k] * f.col[i * kN + k] : 0.f;
    m[0] = fmaxf(m[0], fabsf(v[k])), q[0] += v[k] * v[k];
  }
  if (i < kSp && t < T) sv = x[int64_t(t) * K + f.spidx[i]] * f.spcol[i], m[1] = fabsf(sv);
  block_reduce<8, 2, true>(m);
  const float qs = m[0] / 127.f, ss = m[1] / 127.f;
  const float qi = qs > 0.f ? 1.f / qs : 0.f, si = ss > 0.f ? 1.f / ss : 0.f;
#pragma unroll
  for (int a = 0; a < kN / 4; a++) {
    uint32_t word = 0;
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const int c = int(rintf(v[4 * a + k] * qi));
      word |= (uint32_t(c) & 255u) << (8 * k), q[1] += float(c);
    }
    const int c = i * kN + 4 * a, st = c / 32;
    w->q[g][st / 4][r * 4 + c % 16 / 4][st % 4 * 2 + c % 32 / 16] = word;
  }
  if (i < kSp)
    reinterpret_cast<int8_t*>(&w->sp[g][r * 4 + i % 16 / 4][i / 32 * 2 + i % 32 / 16])[i % 4] = int8_t(rintf(sv * si));
  block_reduce<8, 2>(q);
  if (i == 0) {
    w->qs[t] = qs, w->ss[t] = ss, w->norm[t] = sqrtf(q[0]) * Sift::kSigmas, w->sum[t] = int(q[1]);
    w->margin[t] = t < T ? margin.v[t] : 0.f, w->best[t] = INT_MIN;
    if (t < T && margin.v[t] < 0.f) w->key[t] = keys[t];
  }
}

// All approximate logits -> logits; the largest lower bounds. A warp a tile, G groups of 8 activation rows.
template <int G>
__global__ void __launch_bounds__(256) sift_scan_kernel(Sift f, int T, Work* w, float* logits) {
  pdl_trigger();
  const int tile = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32, r0 = lane / 4, t4 = lane % 4;
  const uint4* src = reinterpret_cast<const uint4*>(f.codes) + int64_t(tile) * (kSteps / 4) * 32 + lane;
  __shared__ int32_t top[8 * G];
  uint4 a = __ldg(src), next = __ldg(src + 32);
  const uint4* sp = reinterpret_cast<const uint4*>(f.special) + int64_t(tile) * 64 + lane;
  const float2 s0 = __ldg(f.scale + tile * 16 + r0), s1 = __ldg(f.scale + tile * 16 + r0 + 8);
  const float e0 = __ldg(f.err + tile * 16 + r0), e1 = __ldg(f.err + tile * 16 + r0 + 8);
  if (threadIdx.x < 8 * G) top[threadIdx.x] = INT_MIN;
  pdl_wait();
  int d[G][4] = {}, ds[G][4] = {};
  for (int i = 0; i < kSteps / 4; i++) {
    const uint32_t c[4] = {a.x, a.y, a.z, a.w};
    a = next;
    if (i + 2 < kSteps / 4) next = __ldg(src + (i + 2) * 32);
#pragma unroll
    for (int g = 0; g < G; g++) {
      const uint4* q = reinterpret_cast<const uint4*>(w->q[g][i][lane]);
      const uint4 b0 = q[0], b1 = q[1];
      const uint32_t b[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const uint32_t u[4] = {c[j] & 0x03030303u, (c[j] >> 2) & 0x03030303u, (c[j] >> 4) & 0x03030303u,
                               (c[j] >> 6) & 0x03030303u};
        mma_u8s8_16832(d[g], u, b[2 * j], b[2 * j + 1]);
      }
    }
  }
#pragma unroll
  for (int j = 0; j < 2; j++) {
    const uint4 v = __ldg(sp + j * 32);
    const uint32_t u[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int g = 0; g < G; g++) mma_i8_16832(ds[g], u, w->sp[g][lane] + 2 * j);
  }
#pragma unroll
  for (int g = 0; g < G; g++)
#pragma unroll
    for (int i = 0; i < 2; i++) {
      const int t = g * 8 + 2 * t4 + i;
      if (t >= T) continue;
      const float qs = w->qs[t], ss = w->ss[t], n = w->norm[t];
      const int sum = 3 * w->sum[t];
      const float y0 = float(2 * d[g][i] - sum) * qs * s0.x + float(ds[g][i]) * ss * s0.y;
      const float y1 = float(2 * d[g][2 + i] - sum) * qs * s1.x + float(ds[g][2 + i]) * ss * s1.y;
      float* o = logits + int64_t(t) * V + tile * 16 + r0;
      o[0] = y0, o[8] = y1;
      const float m = w->margin[t];
      const uint64_t key = w->key[t];
      const int row = tile * 16 + r0;
      atomicMax(top + t, ordered(fmaxf(score(y0 - n * e0, m, key, row), score(y1 - n * e1, m, key, row + 8))));
    }
  __syncthreads();
  if (threadIdx.x < min(T, 8 * G)) atomicMax(w->best + threadIdx.x, top[threadIdx.x]);
}

// Thread per row: the bound becomes the last of its kSiftTopPool best approximate logits, without a margin of error.
__global__ void sift_pool_kernel(const float* top, int T, Work* w) {
  pdl_trigger();
  pdl_wait();
  const int t = threadIdx.x;
  if (t < T) w->best[t] = ordered(top[t * kSiftTopPool + kSiftTopPool - 1]), w->norm[t] = 0.f;
}

// Thread per pair of rows (r0, r0 + 8 of a tile) and group: the list of those to compute; logits = -inf.
__global__ void sift_pick_kernel(Sift f, int T, Work* w, float* logits) {
  pdl_trigger();
  const int p = blockIdx.x * 256 + threadIdx.x, g = blockIdx.y, r = p / 8 * 16 + p % 8;
  const float e0 = __ldg(f.err + r), e1 = __ldg(f.err + r + 8);
  pdl_wait();
  bool keep = false;
#pragma unroll
  for (int i = 0; i < 8; i++) {
    const int t = g * 8 + i;
    if (t >= T) break;
    float* l = logits + int64_t(t) * V + r;
    const float n = w->norm[t], m = w->margin[t], at = unordered(w->best[t]) - (m < 0.f ? 0.01f - 0.01f / m : m + 0.01f);
    const uint64_t key = w->key[t];
    keep |= !(score(l[0] + n * e0, m, key, r) < at) | !(score(l[8] + n * e1, m, key, r + 8) < at);
    l[0] = -INFINITY, l[8] = -INFINITY;
  }
  const uint32_t m = __ballot_sync(0xffffffffu, keep);
  if (!m) return;
  int at = 0;
  if (threadIdx.x % 32 == 0) at = atomicAdd(w->count + g, __popc(m));
  at = __shfl_sync(0xffffffffu, at, 0);
  if (keep) w->list[g][at + __popc(m & ((1u << (threadIdx.x % 32)) - 1u))] = p;
}

// The listed pairs, 8 a round of a block, a warp a segment of K (the bits of mx_gemm_body).
constexpr int kSegs = K / 512;
__global__ void __launch_bounds__(kSegs * 32) sift_exact_kernel(Sift f, const uint8_t* q, const uint8_t* e, int T, Work* w,
                                                                float* logits) {
  pdl_trigger();
  pdl_wait();
  __shared__ int item[8], group;
  __shared__ float part[kSegs][32][4];
  const int seg = threadIdx.x / 32, lane = threadIdx.x % 32, r0 = lane / 4, t4 = lane % 4;
  for (int g0 = 0;;) {
    if (threadIdx.x == 0) {
      int g = g0, at = 0, n = 0;
      for (; g * 8 < T; g++) {
        n = w->count[g];
        if (*const_cast<volatile int32_t*>(w->taken + g) >= n) continue;
        at = atomicAdd(w->taken + g, 8);
        if (at < n) break;
      }
      group = g;
      if (g * 8 < T)
        for (int i = 0; i < 8; i++) item[i] = at + i < n ? w->list[g][at + i] : -1;
    }
    __syncthreads();
    const int g = g0 = group;
    if (g * 8 >= T) return;
    const int p = item[r0];
    const uint8_t* tile = f.w + int64_t(max(p, 0) / 8) * kTile;
    const int r = max(p, 0) % 8, st0 = seg * 16;
    const uint4* src = reinterpret_cast<const uint4*>(tile + st0 * 512) + r * 4 + t4;
    const uint32_t* ws = reinterpret_cast<const uint32_t*>(tile + kSteps * 512 + st0 / 4 * 64) + r + (t4 == 1 ? 8 : 0);
    uint4 a[16];
    uint32_t sw[4];
#pragma unroll
    for (int j = 0; j < 16; j++) a[j] = __ldg(src + j * 32);
#pragma unroll
    for (int j = 0; j < 4; j++) sw[j] = __ldg(ws + j * 16);
    const int t = g * 8 + r0;
    const bool ok = t < T;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const uint32_t sa = ok ? *reinterpret_cast<const uint32_t*>(e + t * kSteps + st0 + 4 * i) : 0u;
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const uint32_t* b = reinterpret_cast<const uint32_t*>(q + int64_t(t) * K + (st0 + 4 * i + j) * 32 + t4 * 4);
        const uint32_t bb[2] = {ok ? b[0] : 0u, ok ? b[4] : 0u};
        const uint4 v = a[4 * i + j];
        const uint32_t u[4] = {v.x, v.y, v.z, v.w};
        mma_mx8(acc, u, bb, (sw[i] >> (8 * j)) & 255u, (sa >> (8 * j)) & 255u);
      }
    }
#pragma unroll
    for (int i = 0; i < 4; i++) part[seg][lane][i] = acc[i];
    __syncthreads();
    if (seg == 0 && p >= 0)
#pragma unroll
      for (int i = 0; i < 4; i++) {
        float v = 0.f;
#pragma unroll
        for (int k = 0; k < kSegs; k++) v += part[k][lane][i];
        const int c = g * 8 + 2 * t4 + i % 2;
        if (c < T) logits[int64_t(c) * V + p / 8 * 16 + r + 8 * (i / 2)] = v;
      }
    __syncthreads();
  }
}

// .. of a GGUF matrix, 8 a round of a warp, over all of K (skinny_gg's sums of a matrix of so many rows).
template <GgType kT>
__global__ void __launch_bounds__(256) sift_exact_gg_kernel(Sift f, const int8_t* q, const float2* ds, int T, Work* w, float* logits) {
  pdl_trigger();
  pdl_wait();
  constexpr int U = gg_unit_bytes(kT), kChunks = K / 256;
  const int lane = threadIdx.x % 32, r0 = lane / 4, t4 = lane % 4;
  uint32_t sum = 0;
  for (int g = 0; g * 8 < T;) {
    const int n = w->count[g];
    int at = 0;
    if (lane == 0) at = *const_cast<volatile int32_t*>(w->taken + g) < n ? atomicAdd(w->taken + g, 8) : n;
    at = __shfl_sync(0xffffffffu, at, 0);
    if (at >= n) {
      g++;
      continue;
    }
    const int i = at + r0, p = i < n ? w->list[g][i] : -1, r = max(p, 0) % 8;
    const uint8_t* unit = f.w + (int64_t(max(p, 0) / 8) * kChunks * 16 + r) * U;
    // (the units of the chunk two on, on their way into the L1 cache, which does not hold those of a whole round)
    auto touch = [&](int c) {
      if (c < kChunks)
#pragma unroll
        for (int o = t4 * 32; o < U; o += 128) sum ^= ld32(unit + c * 16 * U + o) ^ ld32(unit + (c * 16 + 8) * U + o);
    };
    const int ta = min(g * 8 + 2 * t4, T - 1), tb = min(g * 8 + 2 * t4 + 1, T - 1);
    const uint8_t* x = reinterpret_cast<const uint8_t*>(q) + int64_t(min(g * 8 + r0, T - 1)) * K + 4 * t4;
    const float2 *da = ds + int64_t(ta) * (K / 32), *db = ds + int64_t(tb) * (K / 32);
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    touch(0), touch(1);
#pragma unroll 1
    for (int c = 0; c < kChunks; c++) {
      touch(c + 2);
      const uint8_t* a = unit + c * 16 * U;
#pragma unroll
      for (int h = 0; h < 8; h++) {
        const int k = c * 8 + h;
        const Frag f0 = decode<kT>(a, h, t4), f1 = decode<kT>(a + 8 * U, h, t4);
        const uint32_t b[2] = {ld32(x + 32 * k), ld32(x + 32 * k + 16)};
        const float2 u = da[k], v = db[k];
        frag_products<kT>(f0, f1, b, make_float2(u.x, v.x), make_float2(u.y, v.y), acc);
      }
    }
    if (p < 0) continue;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const int t = g * 8 + 2 * t4 + j % 2;
      if (t < T) logits[int64_t(t) * V + p / 8 * 16 + r + 8 * (j / 2)] = acc[j];
    }
  }
  if (sum == 0x7f3a90c5u) *const_cast<volatile int32_t*>(w->taken + kGroups - 1) = w->taken[kGroups - 1];  // (else the compiler drops the reads)
}

// Block per row: the best score of the listed pairs (w null: of all).
__global__ void race_kernel(const float* logits, int r0, float temperature, const uint64_t* keys, const Work* w, int32_t* out) {
  pdl_trigger();
  pdl_wait();
  struct Best {
    float v;
    int32_t i;
  };
  __shared__ Best s_best[8];
  const int t = r0 + blockIdx.x, g = t / 8, n = w ? w->count[g] : kPairs, lane = threadIdx.x % 32;
  const float* l = logits + int64_t(t) * V;
  const uint64_t key = keys[t];
  auto better = [](const Best& a, const Best& b) { return a.v > b.v || (a.v == b.v && a.i < b.i); };
  Best b = {-INFINITY, INT_MAX};
  for (int i = threadIdx.x; i < n; i += 256) {
    const int p = w ? w->list[g][i] : i, r = p / 8 * 16 + p % 8;
    for (int j = 0; j < 2; j++) {
      const Best c = {race_score(l[r + 8 * j], temperature, key, r + 8 * j), r + 8 * j};
      if (better(c, b)) b = c;
    }
  }
  auto merge = [&] {
    for (int o = 16; o > 0; o >>= 1) {
      const Best c = {__shfl_xor_sync(0xffffffffu, b.v, o), __shfl_xor_sync(0xffffffffu, b.i, o)};
      if (better(c, b)) b = c;
    }
  };
  merge();
  if (lane == 0) s_best[threadIdx.x / 32] = b;
  __syncthreads();
  if (threadIdx.x >= 32) return;
  b = lane < 8 ? s_best[lane] : Best{-INFINITY, INT_MAX};
  merge();
  if (lane == 0) out[t] = b.i;
}

// Block x of kProbBlocks of row y: its part of the sum of exp((l - l[id]) / t); the last one writes the inverse.
constexpr int kProbBlocks = 16;
__global__ void draft_probs_kernel(const float* logits, const int32_t* ids, const __grid_constant__ Margins t, float* sums, float* p) {
  pdl_trigger();
  pdl_wait();
  constexpr int kN = V / 4 / kProbBlocks / 256;
  const int r = blockIdx.y;
  const float* l = logits + int64_t(r) * V;
  const float own = l[ids[r]], inv = t.v[r] > 0.f ? 1.f / t.v[r] : 1.f;
  float s[1] = {0.f};
  const float4* at = reinterpret_cast<const float4*>(l) + blockIdx.x * (V / 4 / kProbBlocks) + threadIdx.x;
#pragma unroll 8
  for (int i = 0; i < kN; i++) {
    const float4 v = at[i * 256];
    if (fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)) == -INFINITY) continue;
    s[0] += expf((v.x - own) * inv) + expf((v.y - own) * inv) + expf((v.z - own) * inv) + expf((v.w - own) * inv);
  }
  block_reduce<8, 1>(s);
  if (threadIdx.x == 0) {
    float* a = sums + 2 * r;  // (the sum, the blocks that have added to it)
    atomicAdd(a, s[0]);
    if (__nv_atomic_fetch_add(reinterpret_cast<int32_t*>(a + 1), 1, __NV_ATOMIC_ACQ_REL, __NV_THREAD_SCOPE_DEVICE) == kProbBlocks - 1)
      p[r] = 1.f / a[0], a[0] = 0.f, *reinterpret_cast<int32_t*>(a + 1) = 0;
  }
}

constexpr size_t up(size_t n) { return (n + 255) / 256 * 256; }

template <class W>
void launch_columns(const Sift& f, cudaStream_t s) { sift_columns_kernel<W><<<dim3(K / 4 / 256), dim3(256), 0, s>>>(f.w, f.col); }
template <class W>
void launch_quant(const Sift& f, cudaStream_t s) { sift_quant_kernel<W><<<dim3(kPairs), dim3(kBuild), 0, s>>>(f); }
void launch_exact(const Sift& f, const SiftAct& x, int T, Work* w, float* logits, cudaStream_t s) {
  if (!f.gg) {
    launch_pdl(sift_exact_kernel, dim3(340), dim3(kSegs * 32), 0, s, f, x.a.q, x.a.e, T, w, logits);
    return;
  }
  switch (f.gt) {
#define NC_CASE(G) \
  case G: launch_pdl(sift_exact_gg_kernel<G>, dim3(170), dim3(256), 0, s, f, x.q8, x.ds, T, w, logits); break;
    NC_SIFT_TYPES(NC_CASE)
#undef NC_CASE
    default: Q27_CHECK(false, "sift: type");
  }
}
}  // namespace

bool sift_takes(GgType t) {
#define NC_CASE(G) t == G ||
  return NC_SIFT_TYPES(NC_CASE) false;
#undef NC_CASE
}

size_t sift_ws_bytes() { return sizeof(Work) + size_t(Sift::kRows) * kSiftTopPool * 8; }
size_t sift_bytes() {
  return up(size_t(V) * K / 4) + up(size_t(V) * kSp) + up(size_t(V) * 8) + up(size_t(V) * 4) + up(size_t(K) * 4) +
         2 * up(size_t(kSp) * 4);
}

Sift sift_build(const uint8_t* w, const GgType* gt, uint8_t* mem, uint8_t* ws, const float* const* norms, int n, cudaStream_t s) {
  Sift f;
  f.w = w, f.ws = ws, f.gg = gt != nullptr;
  if (gt) f.gt = *gt;
  void (*columns)(const Sift&, cudaStream_t) = launch_columns<MxWeights>;
  void (*quant)(const Sift&, cudaStream_t) = launch_quant<MxWeights>;
  if (gt) {
    Q27_CHECK(sift_takes(*gt) && gg_splits(V, K) == 1, "sift: a GGUF matrix");
    switch (*gt) {
#define NC_CASE(G) \
  case G: columns = launch_columns<GgWeights<G>>, quant = launch_quant<GgWeights<G>>; break;
      NC_SIFT_TYPES(NC_CASE)
#undef NC_CASE
      default: break;
    }
  }
  auto take = [&](auto*& p, size_t bytes) { p = reinterpret_cast<std::remove_reference_t<decltype(p)>>(mem), mem += up(bytes); };
  take(f.codes, size_t(V) * K / 4), take(f.special, size_t(V) * kSp), take(f.scale, size_t(V) * 8), take(f.err, size_t(V) * 4);
  take(f.col, size_t(K) * 4), take(f.spcol, size_t(kSp) * 4), take(f.spidx, size_t(kSp) * 4);
  columns(f, s);
  Q27_CUDA(cudaGetLastError());
  std::vector<float> col(K), share(K, 0.f), sc(kSp);
  Q27_CUDA(cudaMemcpyAsync(col.data(), f.col, size_t(K) * 4, cudaMemcpyDeviceToHost, s));
  Q27_CUDA(cudaStreamSynchronize(s));
  for (int i = 0; i < n; i++) {
    double all = 0;
    for (int k = 0; k < K; k++) all += double(norms[i][k]) * norms[i][k] * col[size_t(k)] * col[size_t(k)];
    for (int k = 0; k < K; k++)
      share[size_t(k)] = std::max(share[size_t(k)], float(double(norms[i][k]) * norms[i][k] * col[size_t(k)] * col[size_t(k)] / all));
  }
  std::vector<int32_t> idx(K);
  for (int k = 0; k < K; k++) idx[size_t(k)] = k;
  std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return share[size_t(a)] > share[size_t(b)]; });
  idx.resize(kSp);
  for (float& c : col) c = std::max(c, 1e-20f);
  for (int j = 0; j < kSp; j++) sc[size_t(j)] = col[size_t(idx[size_t(j)])], col[size_t(idx[size_t(j)])] = 0.f;
  Q27_CUDA(cudaMemcpyAsync(f.col, col.data(), size_t(K) * 4, cudaMemcpyHostToDevice, s));
  Q27_CUDA(cudaMemcpyAsync(f.spcol, sc.data(), size_t(kSp) * 4, cudaMemcpyHostToDevice, s));
  Q27_CUDA(cudaMemcpyAsync(f.spidx, idx.data(), size_t(kSp) * 4, cudaMemcpyHostToDevice, s));
  quant(f, s);
  Q27_CUDA(cudaGetLastError());
  Q27_CUDA(cudaStreamSynchronize(s));
  return f;
}

void draft_probs(const float* logits, int T, const int32_t* ids, const float* t, float* p, cudaStream_t s) {
  static float* sums = [] {
    float* q = nullptr;
    Q27_CUDA(cudaMalloc(&q, Sift::kRows * 8));
    Q27_CUDA(cudaMemset(q, 0, Sift::kRows * 8));
    return q;
  }();
  Q27_CHECK(T >= 1 && T <= Sift::kRows, "draft_probs: rows");
  Margins m = {};
  std::copy(t, t + T, m.v);
  launch_pdl(draft_probs_kernel, dim3(kProbBlocks, T), dim3(256), 0, s, logits, ids, m, sums, p);
  Q27_CUDA(cudaGetLastError());
}

void sift_head(const Sift& f, const float* x, const SiftAct& a, int T, const float* margin, const uint64_t* keys, float* logits,
               cudaStream_t s) {
  Q27_CHECK(f.on() && T >= 1 && T <= Sift::kRows, "sift_head: rows");
  Work* w = reinterpret_cast<Work*>(f.ws);
  Margins m = {};
  std::copy(margin, margin + T, m.v);
  const int G = T <= 8 ? 1 : T <= 16 ? 2 : 4;
  launch_pdl(sift_act_kernel, dim3(8 * G), dim3(256), 0, s, f, x, T, w, m, keys);
  auto scan = G == 1 ? sift_scan_kernel<1> : G == 2 ? sift_scan_kernel<2> : sift_scan_kernel<4>;
  launch_pdl(scan, dim3(V / 128), dim3(256), 0, s, f, T, w, logits);
  launch_pdl(sift_pick_kernel, dim3(kPairs / 256, (T + 7) / 8), dim3(256), 0, s, f, T, w, logits);
  launch_exact(f, a, T, w, logits, s);
  Q27_CUDA(cudaGetLastError());
}

void sift_topk(const Sift& f, const float* x, const SiftAct& a, int T, int k, float* logits, float* v, int32_t* i,
               cudaStream_t s) {
  Q27_CHECK(f.on() && T >= 1 && T <= Sift::kRows && k >= 1 && k <= kSiftTopPool, "sift_topk: rows");
  Work* w = reinterpret_cast<Work*>(f.ws);
  const int G = T <= 8 ? 1 : T <= 16 ? 2 : 4;
  float* pool = reinterpret_cast<float*>(w + 1);
  launch_pdl(sift_act_kernel, dim3(8 * G), dim3(256), 0, s, f, x, T, w, Margins{}, static_cast<const uint64_t*>(nullptr));
  auto scan = G == 1 ? sift_scan_kernel<1> : G == 2 ? sift_scan_kernel<2> : sift_scan_kernel<4>;
  launch_pdl(scan, dim3(V / 128), dim3(256), 0, s, f, T, w, logits);
  topk_rows(logits, T, V, kSiftTopPool, pool, reinterpret_cast<int32_t*>(pool + Sift::kRows * kSiftTopPool), s);
  launch_pdl(sift_pool_kernel, dim3(1), dim3(Sift::kRows), 0, s, pool, T, w);
  launch_pdl(sift_pick_kernel, dim3(kPairs / 256, (T + 7) / 8), dim3(256), 0, s, f, T, w, logits);
  launch_exact(f, a, T, w, logits, s);
  Q27_CUDA(cudaGetLastError());
  topk_rows(logits, T, V, k, v, i, s);
}

void race_rows(const Sift& f, bool sifted, const float* logits, int r0, int T, float temperature, const uint64_t* keys, int32_t* out,
               cudaStream_t s) {
  launch_pdl(race_kernel, dim3(T), dim3(256), 0, s, logits, r0, temperature, keys, sifted ? reinterpret_cast<const Work*>(f.ws) : nullptr, out);
  Q27_CUDA(cudaGetLastError());
}

}  // namespace q27::nc
