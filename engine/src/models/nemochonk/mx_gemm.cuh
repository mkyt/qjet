// The CTA of the products of mx.h (the weights the A operand, 16 rows a warp; the activations the B operand, 8 rows an
// MMA): mx.cu launches it by itself, step.cu next to a decode step's other work.
#pragma once

#include <algorithm>

#include "mma.cuh"
#include "mx.cuh"
#include "mx.h"

namespace q27::nc {
namespace {

constexpr int kWarps = 8;  // 128 weight rows a CTA
__host__ __device__ inline int row_blocks(int N) { return (N + 16 * kWarps - 1) / (16 * kWarps); }

// FP8 m16n8k32 with E8M0 scales: sfa holds row r0's scale in the lanes l % 4 == 0 and row r0 + 8's in l % 4 == 1, sfb
// column r0's in l % 4 == 0 (PTX ISA, "Block Scaling for mma.sync", scale_vec::1X, selectors 0). D = C + (A sa)(B sb).
__device__ __forceinline__ void mma_mx8(float* acc, const uint32_t* a, const uint32_t* b, uint32_t sfa, uint32_t sfb) {
  asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%11, %12};\n"
      : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sfa), "h"(uint16_t(0)),
        "h"(uint16_t(0)), "r"(sfb));
}

__device__ __forceinline__ void mma_i8_16832(int* acc, const uint32_t* a, const uint32_t* b) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
               : "+r"(acc[0]), "+r"(acc[1]), "+r"(acc[2]), "+r"(acc[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// E2M1 nibbles (the low one of each byte) as int8: twice the value, 0 1 2 3 4 6 8 12 (mx_tile takes 1 from the scales).
__device__ __forceinline__ uint32_t e2m1_to_i8(uint32_t x) {
  const uint32_t c = x & 0x07070707u, b2 = (c >> 2) & 0x01010101u, m = b2 * 3u;
  const uint32_t v = c + (c & m) + ((c & (c >> 1) & b2) << 1);  // (4..7: 4 + 2 (c & 3), and 2 more for 7)
  const uint32_t s = ((x >> 3) & 0x01010101u) * 15u;
  return (0x80808080u + v - 2u * (v & s)) ^ 0x80808080u;
}

// __syncthreads of the block's first n threads (whole warps), next to others that wait for the block.
__device__ __forceinline__ void sync_first(int n) { asm volatile("bar.sync 1, %0;" ::"r"(n) : "memory"); }

struct GemmArgs {
  int rows, N, K, segs;         // segs: segments a split
  const uint8_t* q;             // activations: codes (BF16 rows for B16)
  const uint8_t* e;
  const uint8_t* w;             // one matrix, or
  const uint8_t* const* tab;    // the experts'
  const int32_t* eids;          // _each: row r's expert
  const int4* tiles;            // _grouped
  const int32_t* map;           // activation row of row r (null: r / div)
  int div;
  const uint8_t* skip;
  size_t skip_bytes;
  float* part;
  // With counters (one per block of rows and activation group, 0): the last split of a block adds the partials up, in
  // order, and leaves the sums (relu2: their activation function) in out's formats [rows][N].
  int32_t* counters;
  bool relu2;
  int splits;
  float* x;
  MxAct o;
};
__device__ __forceinline__ void mx_finish(const GemmArgs& p, int bx, int by, int first, int count);

// CTA (bx: 128 weight rows, by: rows of activations or a tile, bz: the split) of a product; threads kWarps * 32.
template <Mx F, int G>
__device__ __forceinline__ void mx_gemm_body(const GemmArgs& p, int bx, int by, int bz) {
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, r0 = lane / 4, t4 = lane % 4;
  const int tile = bx * kWarps + warp;
  const int64_t tb = mx_tile_bytes(F, p.K);
  if (tile * 16 >= p.N) return;
  const uint8_t* w = p.w;
  int first = p.eids ? by : by * 8 * G;
  int count = p.eids ? 1 : min(8 * G, p.rows - first);
  if (p.tiles) {
    const int4 t = p.tiles[by];
    if (t.x < 0) return;
    w = p.tab[t.x], first = t.y, count = min(8 * G, t.z - t.y);
  } else if (p.eids) {
    w = p.tab[p.eids[first]];
    if (size_t(w - p.skip) < p.skip_bytes) return;
  }
  w += tile * tb;
  const uint8_t* ws = w + p.K / 32 * mx_step_bytes(F) + (t4 == 1 ? r0 + 8 : r0) * 4;
  constexpr int kActBytes = F == Mx::B16 ? 2 : 1;
  int64_t ar[G];  // the lane's activation row a group (-1: past the end)
#pragma unroll
  for (int g = 0; g < G; g++) {
    const int r = g * 8 + r0;
    ar[g] = r < count ? (p.map ? p.map[first + r] : (first + r) / p.div) : -1;
  }
  // (int8: a lane scales its own results, rows r0 and r0 + 8 of the tile by columns 2 t4 and 2 t4 + 1 of the group)
  int64_t cr[F == Mx::W4 ? G : 1][2];
  if constexpr (F == Mx::W4)
#pragma unroll
    for (int g = 0; g < G; g++)
#pragma unroll
      for (int i = 0; i < 2; i++) {
        const int r = g * 8 + 2 * t4 + i;
        cr[g][i] = r < count ? (p.map ? p.map[first + r] : (first + r) / p.div) : -1;
      }
  const int steps = p.K / 32, seg_steps = mx_seg(F) / 32;
  const int st0 = bz * p.segs * seg_steps, st1 = min(steps, st0 + p.segs * seg_steps);
  float tot[G][4], acc[G][4];
#pragma unroll
  for (int g = 0; g < G; g++)
#pragma unroll
    for (int i = 0; i < 4; i++) tot[g][i] = 0.f, acc[g][i] = 0.f;
  uint32_t sw = 0, sa[G], sr[2], sc[F == Mx::W4 ? G : 1][2];
  for (int st = st0; st < st1; st += 4) {  // (a segment is a multiple of 4 steps, K of 128)
    if constexpr (F == Mx::W4) {
      const uint32_t* q = reinterpret_cast<const uint32_t*>(w + steps * mx_step_bytes(F) + st / 4 * 64) + r0;
      sr[0] = __ldg(q), sr[1] = __ldg(q + 8);
#pragma unroll
      for (int g = 0; g < G; g++)
#pragma unroll
        for (int i = 0; i < 2; i++)
          sc[g][i] = cr[g][i] >= 0 ? *reinterpret_cast<const uint32_t*>(p.e + cr[g][i] * steps + st) : 0u;
    } else if constexpr (F == Mx::W8) {
      sw = __ldg(reinterpret_cast<const uint32_t*>(ws + st / 4 * 64));
#pragma unroll
      for (int g = 0; g < G; g++)
        sa[g] = ar[g] >= 0 ? *reinterpret_cast<const uint32_t*>(p.e + ar[g] * steps + st) : 0u;
    }
    uint32_t a[4][F == Mx::B16 ? 8 : 4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const uint8_t* src = w + (st + j) * mx_step_bytes(F) + lane * (mx_step_bytes(F) / 32);
      if constexpr (F == Mx::W8) {
        const uint4 v = __ldg(reinterpret_cast<const uint4*>(src));
        a[j][0] = v.x, a[j][1] = v.y, a[j][2] = v.z, a[j][3] = v.w;
      } else if constexpr (F == Mx::W4) {
        const uint2 v = __ldg(reinterpret_cast<const uint2*>(src));
        a[j][0] = e2m1_to_i8(v.x), a[j][1] = e2m1_to_i8(v.x >> 4);
        a[j][2] = e2m1_to_i8(v.y), a[j][3] = e2m1_to_i8(v.y >> 4);
      } else {
        const uint4 v = __ldg(reinterpret_cast<const uint4*>(src)), u = __ldg(reinterpret_cast<const uint4*>(src) + 1);
        a[j][0] = v.x, a[j][1] = v.y, a[j][2] = v.z, a[j][3] = v.w;
        a[j][4] = u.x, a[j][5] = u.y, a[j][6] = u.z, a[j][7] = u.w;
      }
    }
#pragma unroll
    for (int g = 0; g < G; g++) {
      const uint8_t* row = p.q + ar[g] * p.K * kActBytes + (st * 32 + t4 * (F == Mx::B16 ? 2 : 4)) * kActBytes;
      const bool ok = ar[g] >= 0;
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const uint32_t* b = reinterpret_cast<const uint32_t*>(row + j * 32 * kActBytes);
        if constexpr (F == Mx::B16) {
          const uint32_t b0[2] = {ok ? b[0] : 0u, ok ? b[4] : 0u}, b1[2] = {ok ? b[8] : 0u, ok ? b[12] : 0u};
          mma_bf16_16816(acc[g], a[j], b0);
          mma_bf16_16816(acc[g], a[j] + 4, b1);
        } else if constexpr (F == Mx::W4) {
          const uint32_t bb[2] = {ok ? b[0] : 0u, ok ? b[4] : 0u};
          int d[4] = {0, 0, 0, 0};
          mma_i8_16832(d, a[j], bb);
          // (a word of ws holds a row's four scales, one of sa a column's)
          const float s0 = e8m0_value((sr[0] >> (8 * j)) & 255u), s1 = e8m0_value((sr[1] >> (8 * j)) & 255u);
          const float c0 = e8m0_value((sc[g][0] >> (8 * j)) & 255u), c1 = e8m0_value((sc[g][1] >> (8 * j)) & 255u);
          acc[g][0] = fmaf(float(d[0]), s0 * c0, acc[g][0]), acc[g][1] = fmaf(float(d[1]), s0 * c1, acc[g][1]);
          acc[g][2] = fmaf(float(d[2]), s1 * c0, acc[g][2]), acc[g][3] = fmaf(float(d[3]), s1 * c1, acc[g][3]);
        } else {
          const uint32_t bb[2] = {ok ? b[0] : 0u, ok ? b[4] : 0u};
          mma_mx8(acc[g], a[j], bb, (sw >> (8 * j)) & 255u, (sa[g] >> (8 * j)) & 255u);
        }
      }
    }
    if ((st + 4) % seg_steps == 0 || st + 4 >= st1) {
#pragma unroll
      for (int g = 0; g < G; g++)
#pragma unroll
        for (int i = 0; i < 4; i++) tot[g][i] += acc[g][i], acc[g][i] = 0.f;
    }
  }
  // C fragment: c[0..1] row r0, columns 2 t4 .. + 1; c[2..3] row r0 + 8.
  float* out = p.part + int64_t(bz) * p.rows * p.N;
#pragma unroll
  for (int g = 0; g < G; g++)
#pragma unroll
    for (int i = 0; i < 2; i++) {
      const int r = g * 8 + 2 * t4 + i;
      if (r >= count) continue;
      float* o = out + int64_t(first + r) * p.N + tile * 16 + r0;
      o[0] = tot[g][i], o[8] = tot[g][2 + i];
    }
  if (p.counters) mx_finish(p, bx, by, first, count);
}

// The CTA of a product with one segment a split (the bits of mx_gemm_body) that has its weights in registers before it
// calls ready(): every thread does, it waits for the activations. (W4: the experts are among what it waits for.)
constexpr int kLoadBytes = 128;  // weights a lane asks for at once: more only queue at the memory, before the loads of
                                // the short tasks that others wait for
template <Mx F, int G, class W>
__device__ __forceinline__ void mx_gemm_staged(const GemmArgs& p, int bx, int by, int bz, const W& ready) {
  constexpr int S = mx_seg(F) / 32, Q = S / 4, L = int(mx_step_bytes(F) / 32), R = L / 4, B = L >= kLoadBytes ? 1 : kLoadBytes / L;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, r0 = lane / 4, t4 = lane % 4;
  const int tile = bx * kWarps + warp;
  const bool mine = tile * 16 < p.N;
  const int steps = p.K / 32, st0 = bz * S, n = min(steps - st0, S);
  const int first = p.eids ? by : by * 8 * G, count = p.eids ? 1 : min(8 * G, p.rows - first);
  const uint8_t* w = p.w;
  if constexpr (F == Mx::W4) {
    ready();
    if (!mine) return;
    w = p.tab[p.eids[first]];
    if (size_t(w - p.skip) < p.skip_bytes) return;
  }
  // (past the end of K: any weights, their activations are zeros)
  uint32_t a[S][R], sw[Q][2];
  const uint32_t none = uint32_t(p.rows >> 31);
  if (mine) {
    w += tile * mx_tile_bytes(F, p.K);
    if constexpr (F != Mx::B16) {
      const uint32_t* ws = reinterpret_cast<const uint32_t*>(w + steps * mx_step_bytes(F) + st0 / 4 * 64) + r0;
#pragma unroll
      for (int i = 0; i < Q; i++) {
        sw[i][0] = __ldg(ws + min(i, (n - 1) / 4) * 16 + (F == Mx::W8 && t4 == 1 ? 8 : 0));
        if constexpr (F == Mx::W4) sw[i][1] = __ldg(ws + min(i, (n - 1) / 4) * 16 + 8);
      }
    }
#pragma unroll
    for (int j = 0; j < S; j++) {
      const uint8_t* src = w + (st0 + min(j, n - 1)) * mx_step_bytes(F) + lane * L;
      if (j >= B) src += a[j - B][R - 1] & none;  // (0: the load waits for the one B steps before)
      if constexpr (F == Mx::W4) {
        const uint2 v = __ldg(reinterpret_cast<const uint2*>(src));
        a[j][0] = v.x, a[j][1] = v.y;
      } else {
#pragma unroll
        for (int k = 0; k < R; k += 4) {
          const uint4 v = __ldg(reinterpret_cast<const uint4*>(src) + k / 4);
          a[j][k] = v.x, a[j][k + 1] = v.y, a[j][k + 2] = v.z, a[j][k + 3] = v.w;
        }
      }
    }
  }
  if constexpr (F != Mx::W4) {
    ready();
    if (!mine) return;
  }
  float acc[G][4];
#pragma unroll
  for (int g = 0; g < G; g++)
#pragma unroll
    for (int i = 0; i < 4; i++) acc[g][i] = 0.f;
  // Activations: b [step][group][]; their scales: W8 a word a group (row r0's), W4 two (rows 2 t4 and + 1)
  constexpr int X = F == Mx::B16 ? 4 : 2, C = F == Mx::B16 ? 2 : 1;  // (words a step, bytes a value)
  uint32_t b[S][G][X], sa[Q][G][2];
  auto load = [&](int i) {
#pragma unroll
    for (int g = 0; g < G; g++) {
      const bool ok = g * 8 + r0 < count && 4 * i < n;
      const int64_t r = (first + g * 8 + r0) / p.div;
      const uint32_t* q = reinterpret_cast<const uint32_t*>(p.q + (r * p.K + (st0 + 4 * i) * 32 + (F == Mx::B16 ? 2 : 4) * t4) * C);
#pragma unroll
      for (int j = 0; j < 4; j++)
#pragma unroll
        for (int k = 0; k < X; k++) b[4 * i + j][g][k] = ok ? q[8 * C * j + 4 * k] : 0u;
      if constexpr (F == Mx::W8) {
        sa[i][g][0] = ok ? *reinterpret_cast<const uint32_t*>(p.e + r * steps + st0 + 4 * i) : 0u;
      } else if constexpr (F == Mx::W4) {
#pragma unroll
        for (int k = 0; k < 2; k++) {
          const int c = g * 8 + 2 * t4 + k;
          sa[i][g][k] = c < count && 4 * i < n ? *reinterpret_cast<const uint32_t*>(p.e + int64_t((first + c) / p.div) * steps + st0 + 4 * i) : 0u;
        }
      }
    }
  };
#pragma unroll
  for (int i = 0; i < Q; i++) {
    if constexpr (G > 1) load(i);
    else if (i % 2 == 0) load(i), load(i + 1);  // (half at a time: what the registers hold)
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const uint32_t* v = a[4 * i + j];
#pragma unroll
      for (int g = 0; g < G; g++) {
        const uint32_t* x = b[4 * i + j][g];
        if constexpr (F == Mx::W8) {
          mma_mx8(acc[g], v, x, (sw[i][0] >> (8 * j)) & 255u, (sa[i][g][0] >> (8 * j)) & 255u);
        } else if constexpr (F == Mx::B16) {
          mma_bf16_16816(acc[g], v, x);
          mma_bf16_16816(acc[g], v + 4, x + 2);
        } else {
          const uint32_t u[4] = {e2m1_to_i8(v[0]), e2m1_to_i8(v[0] >> 4), e2m1_to_i8(v[1]), e2m1_to_i8(v[1] >> 4)};
          int d[4] = {0, 0, 0, 0};
          mma_i8_16832(d, u, x);
          const float s0 = e8m0_value((sw[i][0] >> (8 * j)) & 255u), s1 = e8m0_value((sw[i][1] >> (8 * j)) & 255u);
          const float c0 = e8m0_value((sa[i][g][0] >> (8 * j)) & 255u), c1 = e8m0_value((sa[i][g][1] >> (8 * j)) & 255u);
          acc[g][0] = fmaf(float(d[0]), s0 * c0, acc[g][0]), acc[g][1] = fmaf(float(d[1]), s0 * c1, acc[g][1]);
          acc[g][2] = fmaf(float(d[2]), s1 * c0, acc[g][2]), acc[g][3] = fmaf(float(d[3]), s1 * c1, acc[g][3]);
        }
      }
    }
  }
  float* out = p.part + int64_t(bz) * p.rows * p.N;
#pragma unroll
  for (int g = 0; g < G; g++)
#pragma unroll
    for (int i = 0; i < 2; i++) {
      const int r = g * 8 + 2 * t4 + i;
      if (r >= count) continue;
      float* o = out + int64_t(first + r) * p.N + tile * 16 + r0;
      o[0] = 0.f + acc[g][i], o[8] = 0.f + acc[g][2 + i];
    }
  mx_finish(p, bx, by, first, count);
}

// 32 values, one a lane, in the formats of a product's output: block b of row t of rows of N.
__device__ __forceinline__ void emit_warp(float v, float* x, const MxAct& a, int64_t i) {
  const int l = threadIdx.x % 32;
  if (x) x[i * 32 + l] = v;
  if (a.b) a.b[i * 32 + l] = __float2bfloat16(v);
  if (!a.q && !a.i) return;
  float m = fabsf(v);
  for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
  if (a.q) {
    const uint8_t e = e8m0_for(m);
    a.q[i * 32 + l] = uint8_t(pack_e4m3x4(v * e8m0_inv(e), 0.f, 0.f, 0.f));
    if (l == 0) a.e[i] = e;
  }
  if (a.i) {
    const int s = min(max(int(__float_as_uint(m) >> 23) - 6, 1), 253);
    a.i[i * 32 + l] = int8_t(min(max(int(rintf(v * __uint_as_float(uint32_t(254 - s) << 23))), -127), 127));
    if (l == 0) a.ie[i] = uint8_t(s);
  }
}

__device__ __forceinline__ void mx_finish(const GemmArgs& p, int bx, int by, int first, int count) {
  __shared__ int seen;
  const int warps = min(kWarps, p.N / 16 - bx * kWarps);  // (the others have no rows)
  __threadfence();
  sync_first(warps * 32);
  if (threadIdx.x == 0) seen = atomicAdd(p.counters + by * row_blocks(p.N) + bx, 1);
  sync_first(warps * 32);
  if (seen != p.splits - 1) return;
  __threadfence();
  const int nb = min(4, (p.N + 31) / 32 - bx * 4), warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int64_t stride = int64_t(p.rows) * p.N;
  for (int i = warp; i < count * nb; i += warps) {
    const int64_t t = first + i / nb, b = bx * 4 + i % nb;
    const float* q = p.part + t * p.N + b * 32 + lane;
    float v = 0.f;
    for (int k = 0; k < p.splits; k += 8) {
      float y[8];
#pragma unroll
      for (int j = 0; j < 8; j++) y[j] = k + j < p.splits ? __ldcg(q + (k + j) * stride) : 0.f;
#pragma unroll
      for (int j = 0; j < 8; j++) v += y[j];
    }
    if (p.N % 32) {  // (fp32 alone)
      if (b * 32 + lane < p.N) p.x[t * p.N + b * 32 + lane] = v;
      continue;
    }
    if (p.relu2) v = relu2f(v);
    emit_warp(v, p.x, p.o, t * (p.N / 32) + b);
  }
  if (threadIdx.x == 0) p.counters[by * row_blocks(p.N) + bx] = 0;
}

inline void set_act(GemmArgs& p, Mx f, const MxAct& a) {
  p.q = f == Mx::B16 ? reinterpret_cast<const uint8_t*>(a.b) : f == Mx::W4 ? reinterpret_cast<const uint8_t*>(a.i) : a.q;
  p.e = f == Mx::W4 ? a.ie : a.e;
}
}  // namespace
}  // namespace q27::nc
