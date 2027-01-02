// An item of a product of GGUF block weights (common/gguf.cu's layout) with q8_1 rows, next to a decode step's other work
// (step.cu): whole rows of outputs over all of K, added up and written in the block. Up to 8 rows of activations share the
// weights' reads. The sums are those of the grouped kernel of few rows (common/gguf_moe.cu gg_moe_grouped_vec_kernel) and
// of the CPU (cpu_gguf.cc): cpu_gguf.h gg_ks. A warp holds a tile (16 rows) and its share of K.
//
// The weights come by asynchronous copies into the shared memory, the next ones while the present ones are at work.
// The activations are read through the L1 cache: a launch writes each of their buffers once (model.cc forward_step),
// so no line of it can be stale and no task has to empty it.
#pragma once

#include "cpu_gguf.h"
#include "gguf_decode.cuh"
#include "mma.cuh"
#include "mx_gemm.cuh"
#include "ops_dev.cuh"

namespace q27::nc {
namespace {

// The types of a step's products and experts besides Q8_0.
#define NC_GG_STEP_TYPES(X)                                                                                                   \
  X(GgType::kIQ1S) X(GgType::kIQ1M) X(GgType::kIQ2XXS) X(GgType::kIQ2XS) X(GgType::kIQ2S) X(GgType::kIQ3XXS) X(GgType::kIQ3S) \
  X(GgType::kIQ4XS) X(GgType::kQ2K) X(GgType::kQ3K) X(GgType::kQ4K) X(GgType::kQ5K) X(GgType::kQ6K) X(GgType::kMXFP4)         \
  X(GgType::kQ4_0) X(GgType::kIQ4NL)
#define NC_CASE(T) t == T ||
__host__ __device__ constexpr bool gg_step_type(GgType t) { return NC_GG_STEP_TYPES(NC_CASE) t == GgType::kQ8_0; }
#undef NC_CASE
// A warp's ring (GgRing): two tiles of 144 bytes a unit. A multiprocessor must hold two blocks (step.cu kResident), and it has
// 100 KiB of shared memory for them: with 4 KiB a block more it holds one, and a step takes a quarter to a half longer.
constexpr int kGgSlot = 4608;
// The outputs of an item
constexpr int gg_item_rows(int chunks) { return 8 / gg_ks(chunks) * 16; }

// What the items of a task have in common, and an item.
struct GgTask {
  GgType gt;
  int K;
  const int8_t* q;     // activations [.][K]
  const float2* ds;    // [.][K / 32]
  int div;             // activation row of output row r: r / div
  bool relu2;
  int N;               // the columns of q8_1 and BF16 outputs
  int64_t ld;          // .. and of x
  Out out;
};
struct GgItem {
  const uint8_t* w;    // its rows, whole tiles
  int a[8];            // the output rows (the first m)
  int m;
  int col;             // its first output column
};

#if NC_GG
// ---- The types but Q8_0. gguf_decode.cuh's fragments in fewer instructions, loads above all: a multiprocessor
// takes one of 32 lanes every two cycles, and those of its 16 warps are what limits wide products (signs from a table in
// shared memory: a fifth fewer instructions, a quarter more loads, 10% slower). What a lane knows of its place is worked
// out once; scales stay integers (a unit's own factor is applied once, to its sums); integers become floats as their bits.
struct GgLane {
  int t, l0, h4;      // values 4 t ..; its first grid entry t / 2, 4 * (t % 2)
  int s7;             // 7 * l0
  uint32_t parity;    // times the count of 7 sign bits: the eighth, for the half that has it (else out of the way)
};
__device__ __forceinline__ GgLane gg_lane(int t) { return {t, t >> 1, 4 * (t & 1), 7 * (t >> 1), t & 1 ? 1u << 7 : 1u << 31}; }
// Bytes g, negative where bit j of n is set (bits 4 to 6 of n may be anything). (No grid entry is 0, so no byte carries.)
__device__ __forceinline__ uint32_t gg_flip(uint32_t g, uint32_t n) {
  const uint32_t s = (n * 0x00204081u) & 0x01010101u;
  return (g ^ (s * 255u)) + s;
}
__device__ __forceinline__ uint32_t gg_signs7(const GgLane& l, uint32_t s7) { return (uint32_t(__popc(s7)) * l.parity + s7) >> l.h4; }
// n + 1/2 for n < 2^22
__device__ __forceinline__ float gg_half_up(uint32_t n) { return __uint_as_float(0x4b000000u | n) - 8388607.5f; }

// The types with a whole scale per 32 values, and none of the unit's.
template <GgType kT>
constexpr bool gg_own_scales = kT == GgType::kMXFP4 || kT == GgType::kQ4_0 || kT == GgType::kIQ4NL;
// Where the factor of a unit's minima is.
template <GgType kT>
constexpr int gg_min_at = kT == GgType::kQ2K ? 82 : 2;
// The factor of a unit's sums.
template <GgType kT>
__device__ __forceinline__ float gg_factor(const uint8_t* p) {
  if constexpr (kT == GgType::kIQ2XXS) return ldh(p + 64) * 0.25f;
  if constexpr (kT == GgType::kIQ2XS) return ldh(p + 72) * 0.25f;
  if constexpr (kT == GgType::kIQ2S) return ldh(p + 80) * 0.25f;
  if constexpr (kT == GgType::kIQ3XXS) return ldh(p + 96) * 0.5f;
  if constexpr (kT == GgType::kIQ3S) return ldh(p + 108) * 2.f;
  if constexpr (kT == GgType::kIQ1S) return ldh(p + 48) * 0.125f;
  if constexpr (kT == GgType::kIQ1M) {  // (the top nibbles of the four scale words)
    const uint32_t a = ld32(p + 48), b = ld32(p + 52);
    const uint32_t h = (a >> 12 & 0xFu) | (a >> 24 & 0xF0u) | (b >> 4 & 0xF00u) | (b >> 16 & 0xF000u);
    return __half2float(__ushort_as_half(uint16_t(h))) * 0.125f;
  }
  if constexpr (kT == GgType::kQ2K) return ldh(p + 80);
  if constexpr (kT == GgType::kQ3K) return ldh(p + 108);
  if constexpr (kT == GgType::kQ6K) return ldh(p + 208);
  if constexpr (gg_own_scales<kT>) return 1.f;
  return ldh(p);
}
// The units of more than 144 bytes a 256 values come in halves (sub-blocks 0 .. 3, 4 .. 7): a row's codes of one, and apart from
// them what both halves read.
template <GgType kT>
constexpr bool gg_halved = kT == GgType::kQ5K || kT == GgType::kQ6K;
// Sub-blocks u and u + 1 (u even) of a row: Frag's words; s0, s1, m: without the unit's factors.
// p: the unit (gg_halved: as if it was whole, for what is not codes), codes: gg_halved: its half's.
template <GgType kT>
__device__ __forceinline__ void gg_frags(const uint8_t* p, const uint8_t* codes, int u, const GgLane& l, Frag (&f)[2]) {
  const int h = l.h4 >> 2, s8 = 8 * l.l0;
  auto half = [&](int at) { return uint32_t(*reinterpret_cast<const uint16_t*>(p + at)); };
  f[0].m = f[0].m1 = f[0].s1 = f[1].m = f[1].m1 = f[1].s1 = 0.f;
  if constexpr (kT == GgType::kIQ2XXS || kT == GgType::kIQ3XXS) {
#pragma unroll
    for (int i = 0; i < 2; i++) {
      const int v = u + i;
      uint32_t g0, g1;
      if constexpr (kT == GgType::kIQ2XXS) {
        const uint32_t w = ld32(p + 8 * v) >> s8;
        g0 = __ldg(&kGg_iq2xxs_grid[2 * (w & 255) + h]), g1 = __ldg(&kGg_iq2xxs_grid[2 * ((w >> 16) & 255) + h]);
      } else {
        g0 = __ldg(&kGg_iq3xxs_grid[uint32_t(p[8 * v + l.t])]), g1 = __ldg(&kGg_iq3xxs_grid[uint32_t(p[8 * v + 4 + l.t])]);
      }
      const uint32_t a = ld32(p + (kT == GgType::kIQ2XXS ? 8 * v + 4 : 64 + 4 * v)), s = a >> l.s7;
      f[i].w0 = gg_flip(g0, gg_signs7(l, s & 127)), f[i].w1 = gg_flip(g1, gg_signs7(l, (s >> 14) & 127));
      f[i].s0 = gg_half_up(a >> 28);
    }
  } else if constexpr (kT == GgType::kIQ2XS) {
    const uint32_t sc = half(64 + u);
#pragma unroll
    for (int i = 0; i < 2; i++) {
      const uint32_t v0 = half(8 * (u + i) + 2 * l.l0), v1 = half(8 * (u + i) + 4 + 2 * l.l0);
      const uint32_t g0 = __ldg(&kGg_iq2xs_grid[2 * (v0 & 511) + h]), g1 = __ldg(&kGg_iq2xs_grid[2 * (v1 & 511) + h]);
      f[i].w0 = gg_flip(g0, gg_signs7(l, v0 >> 9)), f[i].w1 = gg_flip(g1, gg_signs7(l, v1 >> 9));
      f[i].s0 = gg_half_up((sc >> (8 * i)) & 15), f[i].s1 = gg_half_up((sc >> (8 * i + 4)) & 15);
    }
  } else if constexpr (kT == GgType::kIQ2S) {
    const uint32_t sc = half(72 + u), qh = half(64 + u) >> (2 * l.l0);
#pragma unroll
    for (int i = 0; i < 2; i++) {
      const uint32_t w = ld32(p + 4 * (u + i)) >> s8, b = ld32(p + 32 + 4 * (u + i)) >> (s8 + l.h4), q = qh >> (8 * i);
      const uint32_t g0 = __ldg(&kGg_iq2s_grid[2 * ((w & 255) | ((q & 3) << 8)) + h]), g1 = __ldg(&kGg_iq2s_grid[2 * (((w >> 16) & 255) | ((q & 0x30) << 4)) + h]);
      f[i].w0 = gg_flip(g0, b & 15), f[i].w1 = gg_flip(g1, (b >> 16) & 15);
      f[i].s0 = gg_half_up((sc >> (8 * i)) & 15), f[i].s1 = gg_half_up((sc >> (8 * i + 4)) & 15);
    }
  } else if constexpr (kT == GgType::kIQ3S) {
    const uint32_t sc = p[104 + (u >> 1)], qh = half(64 + u) >> l.t;
#pragma unroll
    for (int i = 0; i < 2; i++) {
      const uint32_t b = ld32(p + 72 + 4 * (u + i)) >> (s8 + l.h4), q = qh >> (8 * i);
      const uint32_t g0 = __ldg(&kGg_iq3s_grid[p[8 * (u + i) + l.t] | ((q & 1) << 8)]), g1 = __ldg(&kGg_iq3s_grid[p[8 * (u + i) + 4 + l.t] | ((q & 16) << 4)]);
      f[i].w0 = gg_flip(g0, b & 15), f[i].w1 = gg_flip(g1, (b >> 16) & 15);
      f[i].s0 = gg_half_up((sc >> (4 * i)) & 15);
    }
  } else if constexpr (kT == GgType::kIQ4XS) {
    const uint32_t ls = p[4 + u / 2], sh = half(2) >> (2 * u);
#pragma unroll
    for (int i = 0; i < 2; i++) {
      const int2 v = iq4_lookup(ld32(p + 8 + 16 * (u + i) + 4 * l.t));
      f[i].w0 = uint32_t(v.x), f[i].w1 = uint32_t(v.y);
      f[i].s0 = gg_half_up(((ls >> (4 * i)) & 15) | (((sh >> (2 * i)) & 3) << 4)) - 32.5f;
    }
  } else if constexpr (kT == GgType::kIQ1S || kT == GgType::kIQ1M) {
    // decode_x's: a value is 8 times the grid's, 1 more or less.
    const uint32_t g = ld32(p + 4 * u) >> s8, g1 = ld32(p + 4 * u + 4) >> s8, qh = ld32(p + 32 + 2 * u);
    const uint32_t sw = kT == GgType::kIQ1M ? half(48 + (u >> 1) * 2) : 0u;
#pragma unroll
    for (int i = 0; i < 2; i++) {
      const uint32_t w = i ? g1 : g, b = qh >> (16 * i);
      uint32_t a0, a1;
      bool n0, n1;
      if constexpr (kT == GgType::kIQ1S) {
        a0 = (b >> (3 * l.l0) & 7u) << 8, a1 = (b >> (3 * l.l0 + 6) & 7u) << 8, n0 = n1 = b & 0x8000u;
        f[i].s0 = float(2 * (b >> 12 & 7u) + 1);
      } else {  // (a group's 3 bits and its sign: a nibble)
        const uint32_t x = b >> (4 * l.l0), y = x >> 8;
        a0 = (x & 7u) << 8, a1 = (y & 7u) << 8, n0 = x & 8u, n1 = y & 8u;
        f[i].s0 = float(2 * (sw >> (6 * i) & 7u) + 1), f[i].s1 = float(2 * (sw >> (6 * i + 3) & 7u) + 1);
      }
      f[i].w0 = gg_iq1(__ldg(&kGg_iq1s_grid_gpu[(w & 255u) | a0]), h, n0);
      f[i].w1 = gg_iq1(__ldg(&kGg_iq1s_grid_gpu[(w >> 16 & 255u) | a1]), h, n1);
    }
  } else if constexpr (kT == GgType::kQ2K) {
    const uint8_t* q = p + 16 + 32 * (u >> 2) + 4 * l.t;
    const uint32_t w0 = ld32(q) >> (2 * (u & 3)), w1 = ld32(q + 16) >> (2 * (u & 3)), sc = ld32(p + 2 * u);
#pragma unroll
    for (int i = 0; i < 2; i++) {
      const uint32_t c = sc >> (16 * i);
      f[i].w0 = (w0 >> (2 * i)) & 0x03030303u, f[i].w1 = (w1 >> (2 * i)) & 0x03030303u;
      f[i].s0 = float(c & 15u), f[i].m = float(c >> 4 & 15u), f[i].s1 = float(c >> 8 & 15u), f[i].m1 = float(c >> 12 & 15u);
    }
  } else if constexpr (kT == GgType::kQ3K) {
    const uint8_t* q = p + 32 + 32 * (u >> 2) + 4 * l.t;
    const uint32_t w0 = ld32(q) >> (2 * (u & 3)), w1 = ld32(q + 16) >> (2 * (u & 3)), h0 = ld32(p + 4 * l.t) >> u, h1 = ld32(p + 16 + 4 * l.t) >> u;
    // (four 6-bit scales: nibbles of one of two words, and the bits above them)
    const uint32_t sc = ((ld32(p + 96 + 4 * (u >> 1 & 1)) >> (4 * (u >> 2))) & 0x0F0F0F0Fu) | ((ld32(p + 104) >> u) & 0x03030303u) << 4;
#pragma unroll
    for (int i = 0; i < 2; i++) {
      f[i].w0 = __vsub4(((w0 >> (2 * i)) & 0x03030303u) | ((h0 >> i) & 0x01010101u) << 2, 0x04040404u);
      f[i].w1 = __vsub4(((w1 >> (2 * i)) & 0x03030303u) | ((h1 >> i) & 0x01010101u) << 2, 0x04040404u);
      f[i].s0 = float(int(sc >> (16 * i) & 63u) - 32), f[i].s1 = float(int(sc >> (16 * i + 8) & 63u) - 32);
    }
  } else if constexpr (kT == GgType::kQ6K) {
    const int sl = 4 * (u >> 1 & 1);
    const uint8_t *q = codes + 4 * l.t, *qh = codes + 80 + 4 * l.t;
    const uint32_t h0 = ld32(qh) >> (2 * (u & 3)), h1 = ld32(qh + 16) >> (2 * (u & 3)), sc = ld32(p + 192 + 2 * u);
#pragma unroll
    for (int i = 0; i < 2; i++) {
      f[i].w0 = __vsub4(((ld32(q + 32 * i) >> sl) & 0x0F0F0F0Fu) | ((h0 >> (2 * i)) & 0x03030303u) << 4, 0x20202020u);
      f[i].w1 = __vsub4(((ld32(q + 32 * i + 16) >> sl) & 0x0F0F0F0Fu) | ((h1 >> (2 * i)) & 0x03030303u) << 4, 0x20202020u);
      f[i].s0 = float(int8_t(sc >> (16 * i))), f[i].s1 = float(int8_t(sc >> (16 * i + 8)));
    }
  } else if constexpr (gg_own_scales<kT>) {
#pragma unroll
    for (int i = 0; i < 2; i++) {
      const Frag x = decode<kT>(p, u + i, l.t);
      f[i].w0 = x.w0, f[i].w1 = x.w1, f[i].s0 = x.s0;
    }
  } else {
    constexpr bool five = kT == GgType::kQ5K;
    const uint8_t* q = (five ? codes + 16 * (u & 3) : p + 16 + 16 * u) + 4 * l.t;
    const uint32_t w0 = ld32(q), w1 = ld32(q + 16);
#pragma unroll
    for (int i = 0; i < 2; i++) {
      f[i].w0 = (w0 >> (4 * i)) & 0x0F0F0F0Fu, f[i].w1 = (w1 >> (4 * i)) & 0x0F0F0F0Fu;
      if constexpr (five) {
        f[i].w0 |= ((ld32(p + 16 + 4 * l.t) >> (u + i)) & 0x01010101u) << 4;
        f[i].w1 |= ((ld32(p + 32 + 4 * l.t) >> (u + i)) & 0x01010101u) << 4;
      }
      int sc, m;
      scale_min_k4(u + i, p + 4, sc, m);
      f[i].s0 = float(sc), f[i].m = float(m);
    }
  }
}

// The products' sums start at 1.5 * 2^23 as a float's bits, so that they are floats less that (|sum| < 2^22).
constexpr uint32_t kGgSum0 = 0x4b400000u;
__device__ __forceinline__ float gg_sum(uint32_t c) { return __uint_as_float(c) - 12582912.f; }
__device__ __forceinline__ void gg_mma32(uint32_t* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %10, %10, %10};\n"
               : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(kGgSum0));
}
__device__ __forceinline__ void gg_mma16(uint32_t* c, uint32_t a0, uint32_t a1, uint32_t b) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %7, %7, %7};\n"
               : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3]) : "r"(a0), "r"(a1), "r"(b), "r"(kGgSum0));
}

// Two scales at once. (One load: the compiler would leave out the values that are not used, and make two of it.)
__device__ __forceinline__ float4 gg_load4(const float2* p) {
  float4 v;
  asm("ld.global.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
  return v;
}
// A tile (16 rows of a chunk) at `unit` (the lane's row; its other one is 8 units on) with the chunk's activations.
// q: the lane's codes, d0, d1: the scales of its two columns. a[i] += factor * sum over the sub-blocks, in order, of
// activation scale * (integer: weight scale * products' sum, exact in fp32; gg_own_scales: one rounding). Q2_K, Q4_K, Q5_K:
// less the same of the minima.
struct GgSums {
  float y[4] = {0.f, 0.f, 0.f, 0.f}, z[4] = {0.f, 0.f, 0.f, 0.f};
};
// Sub-blocks u and u + 1 (their rows' codes: next bytes apart, gg_halved)
template <GgType kT>
__device__ __forceinline__ void gg_blocks(const uint8_t* unit, int rows8, const uint8_t* codes, int next, int u, const GgLane& l, const uint32_t* q, const float2* d0,
                                          const float2* d1, GgSums& s) {
  constexpr bool two = kPer16<kT>, least2 = kMin16<kT>, least = kHasMin<kT> || least2;
  uint32_t b[4];
#pragma unroll
  for (int h = 0; h < 2; h++) b[2 * h] = q[8 * (u + h)], b[2 * h + 1] = q[8 * (u + h) + 4];
  const float4 e[2] = {gg_load4(d0 + u), gg_load4(d1 + u)};
  Frag f0[2], f1[2];
  gg_frags<kT>(unit, codes, u, l, f0), gg_frags<kT>(unit + rows8, codes + next, u, l, f1);
#pragma unroll
  for (int h = 0; h < 2; h++) {
    uint32_t lo[4], hi[4];
    if constexpr (two) gg_mma16(lo, f0[h].w0, f1[h].w0, b[2 * h]), gg_mma16(hi, f0[h].w1, f1[h].w1, b[2 * h + 1]);
    else gg_mma32(lo, f0[h].w0, f1[h].w0, f0[h].w1, f1[h].w1, b[2 * h], b[2 * h + 1]);
    uint32_t codes2[4] = {0u, 0u, 0u, 0u};  // Q2_K: the sums of each column's codes, over the first 16 and the others
    if constexpr (least2) gg_mma32(codes2, 0x01010101u, 0u, 0u, 0x01010101u, b[2 * h], b[2 * h + 1]);
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const Frag& f = i < 2 ? f0[h] : f1[h];
      const float4& x = e[i % 2];
      float v = f.s0 * gg_sum(lo[i]);
      if constexpr (two) v = fmaf(f.s1, gg_sum(hi[i]), v);
      s.y[i] = fmaf(h ? x.z : x.x, v, s.y[i]);
      if constexpr (least2) s.z[i] = fmaf(h ? x.z : x.x, fmaf(f.m1, gg_sum(codes2[2 + i % 2]), f.m * gg_sum(codes2[i % 2])), s.z[i]);
      else if constexpr (least) s.z[i] = fmaf(h ? x.w : x.y, f.m, s.z[i]);
    }
  }
}
template <GgType kT>
__device__ __forceinline__ void gg_add(const uint8_t* unit, int rows8, const GgSums& s, float (&a)[4]) {
  const float s0 = gg_factor<kT>(unit), s1 = gg_factor<kT>(unit + rows8);
#pragma unroll
  for (int i = 0; i < 4; i++) {
    a[i] = fmaf(i < 2 ? s0 : s1, s.y[i], a[i]);
    if constexpr (kHasMin<kT> || kMin16<kT>) a[i] = fmaf(-ldh(unit + (i < 2 ? 0 : rows8) + gg_min_at<kT>), s.z[i], a[i]);
  }
}
template <GgType kT>
__device__ __forceinline__ void gg_tile(const uint8_t* unit, const GgLane& l, const uint32_t* q, const float2* d0, const float2* d1, float (&a)[4]) {
  constexpr int U = gg_unit_bytes(kT);
  GgSums s;
#pragma unroll 1
  for (int u = 0; u < 8; u += 2) gg_blocks<kT>(unit, 8 * U, nullptr, 0, u, l, q, d0, d1, s);
  gg_add<kT>(unit, 8 * U, s, a);
}

// A ring of halves (gg_halved): kHalves of the codes, kRow bytes a row, and two of a row's other kHead bytes.
// Q5_K: 64 bytes of nibbles; per chunk, for both halves, the factors, scales and high bits. Q6_K, whose rows start at any word:
// the 16-byte pieces that hold its 64 bytes of nibbles (5) and 32 of high bits (3), at the row's offset in a piece; per half, by
// words, its scales and the 4 bytes that follow (the second's: the factor).
template <GgType kT>
struct GgHalves {
  static constexpr bool five = kT == GgType::kQ5K;
  static constexpr int kHalves = five ? 3 : 2, kRow = five ? 64 : 128, kHead = five ? 48 : 12, kHeads = kHalves * 16 * kRow;
  static_assert(kHeads + 2 * 16 * kHead <= kGgSlot);
  __device__ static constexpr int head(int st) { return kHeads + (five ? st / 2 : st) % 2 * 16 * kHead; }  // where half st's are
  __device__ static constexpr int from(int st) { return five ? 0 : 192 + 8 * (st % 2); }                   // .. and were in a unit
};

// A warp's shared memory is a ring of the tiles of its chunks kw, kw + ks, ...: 2 or 3 (Q8_0: of 4 quarters, 16 rows of 64
// codes, and the scales of two chunks; Q5_K, Q6_K: GgHalves). Each fetch is a commit group, if there is nothing left to copy an empty one.
__host__ __device__ constexpr int gg_slots(int U) { return 3 * 16 * U <= kGgSlot ? 3 : 2; }
struct GgRing {
  const uint8_t* w;  // the warp's tile of chunk 0
  uint32_t slot;
  int chunks, ks, kw;
  template <int U>
  __device__ __forceinline__ void fetch(int c, int k) const {
    const int lane = threadIdx.x % 32;
    if (c < chunks) {
      const uint8_t* t = w + int64_t(c) * 16 * U;
#pragma unroll
      for (int i = 0; i < U; i += 32)
        if (lane + i < U) cp_async16z(slot + k * 16 * U + 16 * (lane + i), t + 16 * (lane + i), true);
    }
    cp_commit();
  }
  __device__ __forceinline__ void fetch_quarter(int st) const {
    constexpr int U = gg_unit_bytes(GgType::kQ8_0);
    const int lane = threadIdx.x % 32, c = kw + st / 4 * ks;
    if (c < chunks) {
      const uint8_t* t = w + int64_t(c) * 16 * U;
#pragma unroll
      for (int i = 0; i < 64; i += 32) cp_async16z(slot + st % 4 * 1024 + (lane + i) * 16, t + (lane + i) / 4 * U + 16 + st % 4 * 64 + lane % 4 * 16, true);
      if (st % 4 == 0 && lane < 16) cp_async16z(slot + 4096 + st / 4 % 2 * 256 + lane * 16, t + lane * U, true);
    }
    cp_commit();
  }
  // Half st % 2 of chunk st / 2 of the warp's
  template <GgType kT>
  __device__ __forceinline__ void fetch_half(int st) const {
    using H = GgHalves<kT>;
    constexpr int U = gg_unit_bytes(kT);
    const int lane = threadIdx.x % 32, c = kw + st / 2 * ks, n = st % 2;
    if (c < chunks) {
      const uint8_t* t = w + int64_t(c) * 16 * U;
      const uint32_t to = slot + st % H::kHalves * 16 * H::kRow, head = slot + H::head(st);
#pragma unroll
      for (int i = lane; i < H::kRow; i += 32) {
        constexpr int P = H::kRow / 16;
        const int r = i / P, k = i % P;
        int at = 48 + 64 * n + 16 * k;
        if constexpr (!H::five) at = (k < 5 ? 64 * n + 16 * k : 128 + 32 * n + 16 * (k - 5)) - r % 4 * 4;
        cp_async16z(to + i * 16, t + r * U + at, true);
      }
      if constexpr (!H::five) {
#pragma unroll
        for (int i = lane; i < 48; i += 32) cp_async4(head + i * 4, t + i / 3 * U + H::from(st) + i % 3 * 4);
      } else if (n == 0) {
#pragma unroll
        for (int i = lane; i < 48; i += 32) cp_async16z(head + i * 16, t + i / 3 * U + i % 3 * 16, true);
      }
    }
    cp_commit();
  }
  // .. of an item's first ones
  __device__ __forceinline__ void fill(GgType gt) const {
    if (gt == GgType::kQ8_0) {
#pragma unroll
      for (int st = 0; st < 4; st++) fetch_quarter(st);
      return;
    }
    if (gt == GgType::kQ5K) {
#pragma unroll 1
      for (int st = 0; st < GgHalves<GgType::kQ5K>::kHalves; st++) fetch_half<GgType::kQ5K>(st);
      return;
    }
    if (gt == GgType::kQ6K) {
#pragma unroll 1
      for (int st = 0; st < GgHalves<GgType::kQ6K>::kHalves; st++) fetch_half<GgType::kQ6K>(st);
      return;
    }
    const int U = gg_unit_bytes(gt), lane = threadIdx.x % 32, n = gg_slots(U);
#pragma unroll 1
    for (int k = 0; k < n; k++) {
      const int c = kw + k * ks;
#pragma unroll 1
      for (int i = c < chunks ? lane : U; i < U; i += 32) cp_async16z(slot + k * 16 * U + 16 * i, w + int64_t(c) * 16 * U + 16 * i, true);
      cp_commit();
    }
  }
};
// The lane's activations: codes of its row, scales of its results' columns.
struct GgActs {
  const uint32_t* q;
  const float2 *d0, *d1;
  // The sectors of chunk c's, into the L1 cache (else each step waits for its own)
  __device__ __forceinline__ uint32_t touch(int c) const {
    const int lane = threadIdx.x % 32, t = lane % 4;
    const uint32_t* x = q + c * 64 + t * 15;
    return x[0] | x[8] | __float_as_uint(d0[c * 8 + lane / 4 % 2 * 4].x) | __float_as_uint(d1[c * 8 + lane / 4 % 2 * 4].x);
  }
};

template <GgType kT>
__device__ __forceinline__ void gg_tiles(const GgRing& r, const uint8_t* mem, const GgLane& l, const GgActs& x, uint32_t& sum, float (&acc)[4]) {
  constexpr int U = gg_unit_bytes(kT), slots = gg_slots(U);
  const int lane = threadIdx.x % 32;
#pragma unroll 1
  for (int c = r.kw, k = 0; c < r.chunks; c += r.ks) {
    if (c + r.ks < r.chunks) sum ^= x.touch(c + r.ks);
    cp_wait<slots - 1>();
    __syncwarp();
    gg_tile<kT>(mem + k * 16 * U + lane / 4 * U, l, x.q + c * 64, x.d0 + c * 8, x.d1 + c * 8, acc);
    __syncwarp();
    r.fetch<U>(c + slots * r.ks, k);
    k = k + 1 == slots ? 0 : k + 1;
  }
}
template <GgType kT>
__device__ __forceinline__ void gg_halves(const GgRing& r, const uint8_t* mem, const GgLane& l, const GgActs& x, uint32_t& sum, float (&acc)[4]) {
  using H = GgHalves<kT>;
  const int lane = threadIdx.x % 32, r0 = lane / 4, steps = r.chunks / r.ks * 2;
  GgSums s;
#pragma unroll 1
  for (int st = 0, k = 0; st < steps; st++) {
    const int c = r.kw + st / 2 * r.ks;
    if (st % 2 == 0) {
      s = GgSums{};
      if (st + 2 < steps) sum ^= x.touch(c + r.ks);
    }
    cp_wait<H::kHalves - 1>();
    __syncwarp();
    const uint8_t *unit = mem + H::head(st) + r0 * H::kHead - H::from(st);
    const uint8_t* codes = mem + k * 16 * H::kRow + r0 * H::kRow + (H::five ? 0 : r0 % 4 * 4);
#pragma unroll 1
    for (int u = st % 2 * 4, e = u + 4; u < e; u += 2) gg_blocks<kT>(unit, 8 * H::kHead, codes, 8 * H::kRow, u, l, x.q + c * 64, x.d0 + c * 8, x.d1 + c * 8, s);
    if (st % 2) gg_add<kT>(unit, 8 * H::kHead, s, acc);
    __syncwarp();
    r.fetch_half<kT>(st + H::kHalves);
    k = k + 1 == H::kHalves ? 0 : k + 1;
  }
}
__device__ __forceinline__ void gg_bytes(const GgRing& r, const GgLane& l, const GgActs& x, uint32_t& sum, float (&acc)[4]) {
  const int lane = threadIdx.x % 32, r0 = lane / 4, steps = r.chunks / r.ks * 4;
#pragma unroll 1
  for (int st = 0; st < steps; st++) {
    const int c = r.kw + st / 4 * r.ks;
    if (st % 4 == 0 && st + 4 < steps) sum ^= x.touch(c + r.ks);
    uint32_t b[2][2];
    float s[2][2];
#pragma unroll
    for (int h = 0; h < 2; h++) {
      const int u = c * 8 + st % 4 * 2 + h;
      b[h][0] = x.q[8 * u], b[h][1] = x.q[8 * u + 4], s[h][0] = x.d0[u].x, s[h][1] = x.d1[u].x;
    }
    cp_wait<3>();
    __syncwarp();
#pragma unroll
    for (int h = 0; h < 2; h++) {
      const uint32_t at = r.slot + st % 4 * 1024 + r0 * 64 + h * 32 + l.t * 4, sc = r.slot + 4096 + st / 4 % 2 * 256 + r0 * 16 + (st % 4 * 2 + h) * 2;
      const float s0 = __half2float(__ushort_as_half(shared_get<uint16_t>(sc))), s1 = __half2float(__ushort_as_half(shared_get<uint16_t>(sc + 128)));
      uint32_t y[4];
      gg_mma32(y, shared_get<uint32_t>(at), shared_get<uint32_t>(at + 512), shared_get<uint32_t>(at + 16), shared_get<uint32_t>(at + 528), b[h][0], b[h][1]);
#pragma unroll
      for (int i = 0; i < 4; i++) acc[i] = fmaf((i < 2 ? s0 : s1) * s[h][i % 2], gg_sum(y[i]), acc[i]);
    }
    __syncwarp();
    r.fetch_quarter(st + 4);
  }
}

// Item p and those after it that claim() gives (< 0: none; called by thread 0). item(b, p): > 0: item b, 0: it has nothing
// to do, < 0: nor have those after it. While an item's sums are added up and written, the next one's weights are on their
// way. early: the weights are read before ready(). Returns the further items taken; more: false after an item < 0.
template <class I, class C, class W>
__device__ __forceinline__ int gg_items(const GgTask& o, GgItem p, const I& item, const C& claim, bool early, const W& ready, int32_t* never, bool& more) {
  const int tid = int(held(threadIdx.x)), warp = tid / 32, lane = tid % 32, r0 = lane / 4, t4 = lane % 4;
  const int chunks = o.K / 256, ks = gg_ks(chunks), R = gg_item_rows(chunks), nb = (R + 16) / 32;
  const int64_t tile = int64_t(warp / ks) * chunks * 16 * gg_unit_bytes(o.gt);
  struct Results {
    float red[8][8][16];
    int a[8], m, col, next;
  };
  auto* res = reinterpret_cast<Results*>(block_bytes() + 8 * kGgSlot);
  static_assert(8 * kGgSlot + sizeof(Results) <= kBlockBytes);
  const GgLane l = gg_lane(t4);
  GgRing r = {nullptr, shared_at(block_bytes() + warp * kGgSlot), chunks, ks, warp % ks};
  GgActs x;
  auto begin = [&] {
    r.w = p.w + tile, r.fill(o.gt);
    // (rows there are not: the first one's again)
    int row = p.a[0], c0 = row, c1 = row;
#pragma unroll
    for (int k = 1; k < 8; k++) {
      const int i = k < p.m ? p.a[k] : p.a[0];
      if (k == r0) row = i;
      if (k == 2 * t4) c0 = i;
      if (k == 2 * t4 + 1) c1 = i;
    }
    if (o.div > 1) row /= o.div, c0 /= o.div, c1 /= o.div;
    x.q = reinterpret_cast<const uint32_t*>(o.q + int64_t(row) * o.K) + t4;
    x.d0 = o.ds + int64_t(c0) * (o.K / 32), x.d1 = o.ds + int64_t(c1) * (o.K / 32);
  };
  uint32_t sum = 0;
  int taken = 0;
  begin();
  if (early) ready();
#pragma unroll 1
  for (bool first = true;; first = false) {
    sum ^= x.touch(r.kw);
    int next = -1;
    if (tid == 0) next = claim();
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    switch (o.gt) {
#define NC_CASE(T) \
  case T:                                                                \
    if constexpr (gg_halved<T>) gg_halves<T>(r, block_bytes() + warp * kGgSlot, l, x, sum, acc); \
    else gg_tiles<T>(r, block_bytes() + warp * kGgSlot, l, x, sum, acc); \
    break;
      NC_GG_STEP_TYPES(NC_CASE)
#undef NC_CASE
      default: gg_bytes(r, l, x, sum, acc); break;
    }
    Results& now = *res;
    if (!first) __syncthreads();  // (the results before are written)
#pragma unroll
    for (int i = 0; i < 4; i++) now.red[2 * t4 + i % 2][warp][i / 2 * 8 + r0] = acc[i];
#pragma unroll
    for (int k = 0; k < 8; k++)
      if (tid == k) now.a[k] = p.a[k];
    if (tid == 0) now.m = p.m, now.col = p.col, now.next = next;
    __syncthreads();
    int go = 0;
    next = now.next;
    if (next >= 0) {
      go = item(next, p), taken++;
      if (go > 0) begin();
      if (go < 0) more = false;
    }
    // Each warp 32 outputs of a row (16, of an item that has no more)
    const int n = now.m * nb, col = now.col;
#pragma unroll 1
    for (int i = warp; i < n; i += 8) {
      const int k = i / nb, b = i % nb, to = now.a[k];
      const float* y = &now.red[k][((2 * b + lane / 16) * ks) & 7][lane % 16];
      float part[8], v = 0.f;
#pragma unroll
      for (int j = 0; j < 8; j++) part[j] = j < ks ? y[j * 16] : 0.f;
#pragma unroll
      for (int j = 0; j < 8; j++) v += part[j];
      if (o.relu2) v = relu2f(v);
      if (o.out.x && lane < R) o.out.x[int64_t(to) * o.ld + col + b * 32 + lane] = v;
      const int64_t block = int64_t(to) * (o.N / 32) + col / 32 + b;
      emit_warp(v, nullptr, o.out.a, block);
      if (o.out.g) emit_warp_q8(v, o.out.g, o.out.gs, block);
    }
    if (go <= 0) break;
  }
  if (sum == 0x7f3a90c5u) *never = int32_t(sum);  // (else the compiler drops the reads)
  return taken;
}
#endif

}  // namespace
}  // namespace q27::nc
