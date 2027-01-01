// What the kernels on GGUF block weights share: the decoders of a unit (256 values of a row, gguf.cu's layout) and the
// products with the tokens' codes. The kernels are compiled in parts of about the same time, since each is made for
// every type: gguf.cu (tiling, dequantization, up to 8 tokens, prefill), gguf_skinny.cu (1..2 tokens and the general
// one), gguf_stream_a.cu and gguf_stream_b.cu (9 to 64 tokens, half of the types each), gguf_moe.cu (routed experts).
#pragma once

#include <cooperative_groups.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cstdlib>
#include <vector>

#include "common.h"
#include "gg_grids.cuh"
#include "kernels.h"
#include "launch.cuh"
#include "q8_1.cuh"

namespace q27 {

struct GgParams {
  int M, N, K, chunks, chunks_per_split, splits;
  const int8_t* a;    // [M][K]
  const float2* ds;   // [M][K / 32]
  const uint8_t* w;   // tiled
  const float* c;
  float beta;
  float* d;
  float* part;        // [splits][M][N] when splits > 1
};

// The launches of the other parts, by type; false: the kernel does not take this shape.
bool gg_vec(GgType type, const GgParams& p, cudaStream_t s);     // gguf_skinny.cu: M <= kVecMax
void gg_skinny(GgType type, const GgParams& p, cudaStream_t s);  // gguf_skinny.cu: M <= 64, one CTA column a split
bool gg_stream_a(GgType type, const GgParams& p, cudaStream_t s);  // gguf_stream_a.cu: Q27_GG_TYPES_A, 9 to 64 tokens
bool gg_stream_b(GgType type, const GgParams& p, cudaStream_t s);  // gguf_stream_b.cu: Q27_GG_TYPES_B

namespace {

constexpr int kChunk = 256;  // input values per unit
constexpr int kVecMax = 2;   // tokens gg_vec takes

// ---------------------------------------------------------------- decoders

__device__ __forceinline__ uint32_t ld32(const uint8_t* p) { return *reinterpret_cast<const uint32_t*>(p); }
__device__ __forceinline__ float ldh(const uint8_t* p) {
  return __half2float(*reinterpret_cast<const __half*>(p));
}

// A row's fragment for one k-step: values 4t..4t+3 (w0) and 16 + 4t.. (w1) of the 32, as int8; the scale of the
// first and second 16 (equal for the types with a scale per 32) and the minimum (K-quants; else 0).
// Q2_K has a minimum per 16: m for the first 16, m1 for the second.
struct Frag {
  uint32_t w0, w1;
  float s0, s1, m, m1;
};

template <GgType kT>
constexpr bool kPer16 = kT == GgType::kQ6K || kT == GgType::kQ3K || kT == GgType::kQ2K || kT == GgType::kIQ2XS ||
                        kT == GgType::kIQ2S || kT == GgType::kIQ1M || kT == GgType::kNVFP4;
template <GgType kT>
constexpr bool kHasMin = kT == GgType::kQ4K || kT == GgType::kQ5K || kT == GgType::kQ4_1 ||
                         kT == GgType::kQ5_1;  // a minimum per 32
template <GgType kT>
constexpr bool kMin16 = kT == GgType::kQ2K;  // a minimum per 16 (with kPer16)
// The types decode_x reads (the ones added after UD-Q4_K_XL's seven).
template <GgType kT>
constexpr bool kDecodeX = kT == GgType::kQ4_0 || kT == GgType::kQ4_1 || kT == GgType::kQ2K ||
                          kT == GgType::kIQ2XXS || kT == GgType::kIQ2XS || kT == GgType::kIQ2S ||
                          kT == GgType::kIQ3XXS || kT == GgType::kIQ3S || kT == GgType::kIQ1S || kT == GgType::kIQ1M ||
                          kT == GgType::kNVFP4 || kT == GgType::kQ5_1 || kT == GgType::kQ8K ||
                          kT == GgType::kMXFP4;

// get_scale_min_k4 of sub-block j (0..7) of the 12 packed bytes q.
__device__ __forceinline__ void scale_min_k4(int j, const uint8_t* q, int& sc, int& m) {
  if (j < 4) {
    sc = q[j] & 63, m = q[j + 4] & 63;
  } else {
    sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
    m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
  }
}

// 4-bit codes: the values (t0..t3: 16 int8) of the 4 low nibbles (x) and the 4 high nibbles (y) of q (llama.cpp's
// get_int_from_table_16).
template <uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3>
__device__ __forceinline__ int2 nibble_lookup(uint32_t q) {
  uint32_t tmp[2];
  const uint32_t sel = 0x32103210u | ((q & 0x88888888u) >> 1);
#pragma unroll
  for (int i = 0; i < 2; i++) {
    const uint32_t sh = 16 * i;
    const uint32_t lo = __byte_perm(t0, t1, q >> sh), hi = __byte_perm(t2, t3, q >> sh);
    tmp[i] = __byte_perm(lo, hi, sel >> sh);
  }
  return make_int2(__byte_perm(tmp[0], tmp[1], 0x6420), __byte_perm(tmp[0], tmp[1], 0x7531));
}
__device__ __forceinline__ int2 iq4_lookup(uint32_t q) {  // (kvalues_iq4nl)
  return nibble_lookup<0xBFAD9881u, 0xF6EADDCFu, 0x26190D01u, 0x71594535u>(q);
}
// E2M1 codes as twice their values: 0 1 2 3 4 6 8 12, then the negatives.
__device__ __forceinline__ int2 e2m1_lookup(uint32_t q) {
  return nibble_lookup<0x03020100u, 0x0C080604u, 0xFDFEFF00u, 0xF4F8FAFCu>(q);
}

// Unit readers for decode_x: bytes at a pointer (shared memory) or a unit's words in registers (constant offsets).
struct PtrR {
  const uint8_t* p;
  __device__ __forceinline__ uint32_t w(int o) const { return ld32(p + o); }
  __device__ __forceinline__ uint32_t b(int o) const { return p[o]; }
  __device__ __forceinline__ uint32_t h(int o) const { return *reinterpret_cast<const uint16_t*>(p + o); }
  __device__ __forceinline__ float f(int o) const { return ldh(p + o); }
};
template <int U>
struct RegR {
  const uint32_t (&v)[U / 4];
  __device__ __forceinline__ uint32_t w(int o) const { return v[o >> 2]; }
  __device__ __forceinline__ uint32_t b(int o) const { return (v[o >> 2] >> (8 * (o & 3))) & 0xFFu; }
  __device__ __forceinline__ uint32_t h(int o) const { return (v[o >> 2] >> (16 * ((o >> 1) & 1))) & 0xFFFFu; }
  __device__ __forceinline__ float f(int o) const { return __half2float(__ushort_as_half(uint16_t(h(o)))); }
};

// The 4 grid values g (bytes) with the signs of the low 4 bits of sb (bit j: value j negative).
__device__ __forceinline__ uint32_t gg_signed(uint32_t g, uint32_t sb) {
  const uint32_t m = __vcmpne4((sb * 0x01010101u) & 0x08040201u, 0u);
  return __vsub4(g ^ m, m);
}
// ggml's ksigns_iq2xs: 7 sign bits and their parity as the eighth.
__device__ __forceinline__ uint32_t gg_ksigns(uint32_t s7) { return s7 | ((__popc(s7) & 1u) << 7); }
// IQ1 codes: 4 values (grid + 1 in 0..2, the low or high nibbles of a grid word) as 8 grid +- 1 (the delta of +-1/8,
// with the scale divided by 8): exact in int8.
__device__ __forceinline__ uint32_t gg_iq1(uint32_t g, int h, bool neg) {
  return __vsub4(((g >> (4 * h)) & 0x0F0F0F0Fu) << 3, neg ? 0x09090909u : 0x07070707u);
}

// decode for the types after UD-Q4_K_XL's (the unit fields are ggml's, at gg_rearrange's offsets). In the i-quants a
// group of 8 values is one grid entry; lane t takes its half h = t & 1 of the entries 4t / 8 (w0) and 2 + t / 2 (w1).
template <GgType kT, class R>
__device__ __forceinline__ Frag decode_x(const R& r, int u, int t) {
  Frag f;
  f.m = f.m1 = 0.f;
  const int h = t & 1, l0 = t >> 1, l1 = 2 + (t >> 1);
  if constexpr (kT == GgType::kQ4_0) {
    const uint32_t q = r.w(16 + 16 * u + 4 * t);
    f.w0 = __vsub4(q & 0x0F0F0F0Fu, 0x08080808u), f.w1 = __vsub4((q >> 4) & 0x0F0F0F0Fu, 0x08080808u);
    f.s0 = f.s1 = r.f(2 * u);
  } else if constexpr (kT == GgType::kQ4_1) {
    const uint32_t q = r.w(32 + 16 * u + 4 * t);
    f.w0 = q & 0x0F0F0F0Fu, f.w1 = (q >> 4) & 0x0F0F0F0Fu;
    f.s0 = f.s1 = r.f(4 * u);
    f.m = -r.f(4 * u + 2);
  } else if constexpr (kT == GgType::kQ5_1) {
    // 4 bits from the nibbles, the fifth from the block's word: bit j is value j's
    const uint32_t q = r.w(64 + 16 * u + 4 * t), qh = r.w(8 * u + 4);
    auto fifth = [&](int at) { return ((((qh >> at) & 0xFu) * 0x00204081u) & 0x01010101u) << 4; };
    f.w0 = (q & 0x0F0F0F0Fu) | fifth(4 * t), f.w1 = ((q >> 4) & 0x0F0F0F0Fu) | fifth(16 + 4 * t);
    f.s0 = f.s1 = r.f(8 * u);
    f.m = -r.f(8 * u + 2);
  } else if constexpr (kT == GgType::kQ8K) {
    f.w0 = r.w(16 + 32 * u + 4 * t), f.w1 = r.w(32 + 32 * u + 4 * t);
    f.s0 = f.s1 = __uint_as_float(r.w(0));
  } else if constexpr (kT == GgType::kMXFP4) {
    // a block's byte j: value j in the low nibble, value 16 + j in the high one
    const int2 v = e2m1_lookup(r.w(16 + 16 * u + 4 * t));
    f.w0 = uint32_t(v.x), f.w1 = uint32_t(v.y);
    f.s0 = f.s1 = __uint_as_float(r.b(u) << 23) * 0.5f;  // (E8M0: 2^(e - 127); the codes are twice the values)
  } else if constexpr (kT == GgType::kQ2K) {
    const int n = u >> 2, j = u & 3;
    f.w0 = (r.w(16 + 32 * n + 4 * t) >> (2 * j)) & 0x03030303u;
    f.w1 = (r.w(32 + 32 * n + 4 * t) >> (2 * j)) & 0x03030303u;
    const float d = r.f(80), dm = r.f(82);
    const uint32_t c0 = r.b(2 * u), c1 = r.b(2 * u + 1);
    f.s0 = d * float(c0 & 0xF), f.s1 = d * float(c1 & 0xF);
    f.m = dm * float(c0 >> 4), f.m1 = dm * float(c1 >> 4);
  } else if constexpr (kT == GgType::kNVFP4) {
    // values 4 t .. (low nibbles) and 16 + 4 t .. (high): half h of the words l0 and l1
    const uint32_t q0 = r.w(16 + 16 * u + 4 * l0) >> (4 * h), q1 = r.w(16 + 16 * u + 4 * l1) >> (4 * h);
    const int2 v = e2m1_lookup((q0 & 0x0F0F0F0Fu) | (q1 & 0x0F0F0F0Fu) << 4);
    f.w0 = uint32_t(v.x), f.w1 = uint32_t(v.y);
    uint32_t g = 0;  // the matrix's scale * 2^12 (f16) from the sign bits of the 16 scales
#pragma unroll
    for (int i = 0; i < 4; i++) g |= ((((r.w(4 * i) >> 7) & 0x01010101u) * 0x10204080u) >> 28) << (4 * i);
    // an E4M3 code's bits as an fp32's exponent and mantissa: its value * 2^-120 (subnormals too)
    const float d = __half2float(__ushort_as_half(uint16_t(g))) * 0x1p107f;  // (2^120 / 2^12 / 2)
    f.s0 = __uint_as_float((r.b(2 * u) & 0x7Fu) << 20) * d, f.s1 = __uint_as_float((r.b(2 * u + 1) & 0x7Fu) << 20) * d;
  } else if constexpr (kT == GgType::kIQ2XXS) {
    const uint32_t a1 = r.w(8 * u + 4);
    f.w0 = gg_signed(__ldg(&kGg_iq2xxs_grid[2 * r.b(8 * u + l0) + h]), gg_ksigns((a1 >> (7 * l0)) & 127) >> (4 * h));
    f.w1 = gg_signed(__ldg(&kGg_iq2xxs_grid[2 * r.b(8 * u + l1) + h]), gg_ksigns((a1 >> (7 * l1)) & 127) >> (4 * h));
    f.s0 = f.s1 = r.f(64) * (0.5f + float(a1 >> 28)) * 0.25f;
  } else if constexpr (kT == GgType::kIQ2XS) {
    const uint32_t v0 = r.h(8 * u + 2 * l0), v1 = r.h(8 * u + 2 * l1), sc = r.b(64 + u);
    f.w0 = gg_signed(__ldg(&kGg_iq2xs_grid[2 * (v0 & 511) + h]), gg_ksigns(v0 >> 9) >> (4 * h));
    f.w1 = gg_signed(__ldg(&kGg_iq2xs_grid[2 * (v1 & 511) + h]), gg_ksigns(v1 >> 9) >> (4 * h));
    const float d = r.f(72);
    f.s0 = d * (0.5f + float(sc & 0xF)) * 0.25f, f.s1 = d * (0.5f + float(sc >> 4)) * 0.25f;
  } else if constexpr (kT == GgType::kIQ2S) {
    const uint32_t qh = r.b(64 + u), sc = r.b(72 + u);
    const uint32_t i0 = r.b(4 * u + l0) | ((qh << (8 - 2 * l0)) & 0x300u);
    const uint32_t i1 = r.b(4 * u + l1) | ((qh << (8 - 2 * l1)) & 0x300u);
    f.w0 = gg_signed(__ldg(&kGg_iq2s_grid[2 * i0 + h]), r.b(32 + 4 * u + l0) >> (4 * h));
    f.w1 = gg_signed(__ldg(&kGg_iq2s_grid[2 * i1 + h]), r.b(32 + 4 * u + l1) >> (4 * h));
    const float d = r.f(80);
    f.s0 = d * (0.5f + float(sc & 0xF)) * 0.25f, f.s1 = d * (0.5f + float(sc >> 4)) * 0.25f;
  } else if constexpr (kT == GgType::kIQ3XXS) {
    const uint32_t a = r.w(64 + 4 * u);
    f.w0 = gg_signed(__ldg(&kGg_iq3xxs_grid[r.b(8 * u + t)]), gg_ksigns((a >> (7 * l0)) & 127) >> (4 * h));
    f.w1 = gg_signed(__ldg(&kGg_iq3xxs_grid[r.b(8 * u + 4 + t)]), gg_ksigns((a >> (7 * l1)) & 127) >> (4 * h));
    f.s0 = f.s1 = r.f(96) * (0.5f + float(a >> 28)) * 0.5f;
  } else if constexpr (kT == GgType::kIQ3S) {
    const uint32_t qh = r.b(64 + u);
    const uint32_t i0 = r.b(8 * u + t) | (((qh >> t) & 1u) << 8), i1 = r.b(8 * u + 4 + t) | (((qh >> (4 + t)) & 1u) << 8);
    f.w0 = gg_signed(__ldg(&kGg_iq3s_grid[i0]), r.b(72 + 4 * u + l0) >> (4 * h));
    f.w1 = gg_signed(__ldg(&kGg_iq3s_grid[i1]), r.b(72 + 4 * u + l1) >> (4 * h));
    f.s0 = f.s1 = r.f(108) * float(1 + 2 * ((r.b(104 + (u >> 1)) >> (4 * (u & 1))) & 0xF));
  } else if constexpr (kT == GgType::kIQ1S) {
    const uint32_t qh = r.h(32 + 2 * u);
    const bool neg = qh & 0x8000u;
    f.w0 = gg_iq1(__ldg(&kGg_iq1s_grid_gpu[r.b(4 * u + l0) | (((qh >> (3 * l0)) & 7u) << 8)]), h, neg);
    f.w1 = gg_iq1(__ldg(&kGg_iq1s_grid_gpu[r.b(4 * u + l1) | (((qh >> (3 * l1)) & 7u) << 8)]), h, neg);
    f.s0 = f.s1 = r.f(48) * float(2 * ((qh >> 12) & 7) + 1) * 0.125f;
  } else if constexpr (kT == GgType::kIQ1M) {
    const uint32_t bits = (r.h(48) >> 12) | ((r.h(50) >> 8) & 0xF0u) | ((r.h(52) >> 4) & 0xF00u) | (r.h(54) & 0xF000u);
    const float d = __half2float(__ushort_as_half(uint16_t(bits)));
    const uint32_t sw = r.h(48 + 2 * (u >> 1)), sh = 6 * (u & 1);
    f.s0 = d * float(2 * ((sw >> sh) & 7) + 1) * 0.125f, f.s1 = d * float(2 * ((sw >> (sh + 3)) & 7) + 1) * 0.125f;
    const uint32_t hb0 = r.b(32 + 2 * u), hb1 = r.b(33 + 2 * u);  // groups 0-1, 2-3
    const int o0 = l0 & 1, o1 = l1 & 1;
    f.w0 = gg_iq1(__ldg(&kGg_iq1s_grid_gpu[r.b(4 * u + l0) | ((hb0 << (o0 ? 4 : 8)) & 0x700u)]), h,
                  hb0 & (o0 ? 0x80u : 0x08u));
    f.w1 = gg_iq1(__ldg(&kGg_iq1s_grid_gpu[r.b(4 * u + l1) | ((hb1 << (o1 ? 4 : 8)) & 0x700u)]), h,
                  hb1 & (o1 ? 0x80u : 0x08u));
  }
  return f;
}

template <GgType kT>
__device__ __forceinline__ Frag decode(const uint8_t* unit, int u, int t) {
  if constexpr (kDecodeX<kT>) return decode_x<kT>(PtrR{unit}, u, t);
  Frag f;
  f.m = f.m1 = 0.f;
  if constexpr (kT == GgType::kQ4K || kT == GgType::kQ5K) {
    const int sh = 4 * (u & 1);
    const uint8_t* qs = unit + (kT == GgType::kQ4K ? 16 : 48) + 32 * (u >> 1);
    f.w0 = (ld32(qs + 4 * t) >> sh) & 0x0F0F0F0Fu;
    f.w1 = (ld32(qs + 16 + 4 * t) >> sh) & 0x0F0F0F0Fu;
    if constexpr (kT == GgType::kQ5K) {
      f.w0 |= ((ld32(unit + 16 + 4 * t) >> u) & 0x01010101u) << 4;
      f.w1 |= ((ld32(unit + 32 + 4 * t) >> u) & 0x01010101u) << 4;
    }
    int sc, m;
    scale_min_k4(u, unit + 4, sc, m);
    f.s0 = f.s1 = ldh(unit) * float(sc);
    f.m = ldh(unit + 2) * float(m);
  } else if constexpr (kT == GgType::kQ6K) {
    const int n = u >> 2, k = u & 3;
    const uint8_t* ql = unit + 64 * n + 32 * (k & 1);
    const uint8_t* qh = unit + 128 + 32 * n;
    const int shl = 4 * (k >> 1), shh = 2 * k;
    f.w0 = __vsub4(((ld32(ql + 4 * t) >> shl) & 0x0F0F0F0Fu) | (((ld32(qh + 4 * t) >> shh) & 0x03030303u) << 4),
                   0x20202020u);
    f.w1 = __vsub4(
        ((ld32(ql + 16 + 4 * t) >> shl) & 0x0F0F0F0Fu) | (((ld32(qh + 16 + 4 * t) >> shh) & 0x03030303u) << 4),
        0x20202020u);
    const float d = ldh(unit + 208);
    f.s0 = d * float(int8_t(unit[192 + 2 * u]));
    f.s1 = d * float(int8_t(unit[193 + 2 * u]));
  } else if constexpr (kT == GgType::kQ3K) {
    const int n = u >> 2, j = u & 3;
    const uint8_t* q = unit + 32 + 32 * n;
    const int hb = 4 * n + j;
    f.w0 = __vsub4(((ld32(q + 4 * t) >> (2 * j)) & 0x03030303u) | (((ld32(unit + 4 * t) >> hb) & 0x01010101u) << 2),
                   0x04040404u);
    f.w1 = __vsub4(
        ((ld32(q + 16 + 4 * t) >> (2 * j)) & 0x03030303u) | (((ld32(unit + 16 + 4 * t) >> hb) & 0x01010101u) << 2),
        0x04040404u);
    // the 16 6-bit scales (ggml's aux words), bytes 2u and 2u + 1
    const uint32_t a0 = ld32(unit + 96), a1 = ld32(unit + 100), tmp = ld32(unit + 104);
    constexpr uint32_t k1 = 0x03030303u, k2 = 0x0F0F0F0Fu;
    uint32_t aux;
    switch (u >> 1) {
      case 0: aux = (a0 & k2) | (((tmp >> 0) & k1) << 4); break;
      case 1: aux = (a1 & k2) | (((tmp >> 2) & k1) << 4); break;
      case 2: aux = ((a0 >> 4) & k2) | (((tmp >> 4) & k1) << 4); break;
      default: aux = ((a1 >> 4) & k2) | (((tmp >> 6) & k1) << 4); break;
    }
    const int b = 2 * (u & 1);
    const float d = ldh(unit + 108);
    f.s0 = d * float(int(int8_t(aux >> (8 * b))) - 32);
    f.s1 = d * float(int(int8_t(aux >> (8 * b + 8))) - 32);
  } else if constexpr (kT == GgType::kIQ4XS || kT == GgType::kIQ4NL) {
    const uint8_t* qs = unit + (kT == GgType::kIQ4XS ? 8 : 16) + 16 * u;
    const int2 v = iq4_lookup(ld32(qs + 4 * t));
    f.w0 = uint32_t(v.x), f.w1 = uint32_t(v.y);
    if constexpr (kT == GgType::kIQ4XS) {
      const int sh = *reinterpret_cast<const uint16_t*>(unit + 2);
      const int ls = ((unit[4 + u / 2] >> (4 * (u % 2))) & 0xF) | (((sh >> (2 * u)) & 3) << 4);
      f.s0 = f.s1 = ldh(unit) * float(ls - 32);
    } else {
      f.s0 = f.s1 = ldh(unit + 2 * u);
    }
  } else {  // Q8_0
    const uint8_t* qs = unit + 16 + 32 * u;
    f.w0 = ld32(qs + 4 * t), f.w1 = ld32(qs + 16 + 4 * t);
    f.s0 = f.s1 = ldh(unit + 2 * u);
  }
  return f;
}

__device__ __forceinline__ void mma_s8_k32(int* c, const uint32_t* a, const uint32_t* b) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%10, %10, %10, %10};\n"
      : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(0));
}
__device__ __forceinline__ void mma_s8_k16(int* c, uint32_t a0, uint32_t a1, uint32_t b) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %7, %7, %7};\n"
      : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
      : "r"(a0), "r"(a1), "r"(b), "r"(0));
}

// The tokens' code sums of a k-step (Q2_K's minima): A of ones, row g on the first 16 values, row g + 8 on the
// second 16; c[0] / c[1]: the first 16 of the lane's tokens, c[2] / c[3]: the second 16.
__device__ __forceinline__ void mma_sums16(int* c, const uint32_t* b) {
  const uint32_t ones[4] = {0x01010101u, 0u, 0u, 0x01010101u};
  mma_s8_k32(c, ones, b);
}

__device__ __forceinline__ void cp_async16(uint32_t smem, const uint8_t* g) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(smem), "l"(g));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;"); }
template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;" ::"n"(N));
}

// A row's sub-block u from its unit in registers (w: the unit's words): the 32 codes as int8 words in K order and
// skinny's scales (decode<kT>: s0 / s1 for the two 16s, m the minimum).
struct RowFrag {
  uint32_t q[8];
  float s0, s1, m, m1;
};
template <int U>
__device__ __forceinline__ uint32_t wb(const uint32_t (&w)[U / 4], int off) {  // byte off
  return (w[off >> 2] >> (8 * (off & 3))) & 0xFFu;
}
template <int U>
__device__ __forceinline__ float wh(const uint32_t (&w)[U / 4], int off) {  // f16 at even off
  return __half2float(__ushort_as_half(uint16_t(w[off >> 2] >> (16 * ((off >> 1) & 1)))));
}
template <GgType kT>
__device__ __forceinline__ RowFrag decode_row(const uint32_t (&w)[gg_unit_bytes(kT) / 4], int u) {
  constexpr int U = gg_unit_bytes(kT);
  RowFrag f;
  f.m = f.m1 = 0.f;
  if constexpr (kDecodeX<kT>) {  // decode_x for lanes 0..3 on the registers
#pragma unroll
    for (int t = 0; t < 4; t++) {
      const Frag x = decode_x<kT>(RegR<U>{w}, u, t);
      f.q[t] = x.w0, f.q[4 + t] = x.w1;
      if (t == 0) f.s0 = x.s0, f.s1 = x.s1, f.m = x.m, f.m1 = x.m1;
    }
  } else if constexpr (kT == GgType::kQ4K || kT == GgType::kQ5K) {
    const int sh = 4 * (u & 1);
    const int qs = (kT == GgType::kQ4K ? 16 : 48) + 32 * (u >> 1);
#pragma unroll
    for (int t = 0; t < 4; t++) {
      f.q[t] = (w[(qs + 4 * t) / 4] >> sh) & 0x0F0F0F0Fu;
      f.q[4 + t] = (w[(qs + 16 + 4 * t) / 4] >> sh) & 0x0F0F0F0Fu;
      if constexpr (kT == GgType::kQ5K) {
        f.q[t] |= ((w[(16 + 4 * t) / 4] >> u) & 0x01010101u) << 4;
        f.q[4 + t] |= ((w[(32 + 4 * t) / 4] >> u) & 0x01010101u) << 4;
      }
    }
    int sc, m;
    if (u < 4) {
      sc = int(wb<U>(w, 4 + u)) & 63, m = int(wb<U>(w, 8 + u)) & 63;
    } else {
      sc = (int(wb<U>(w, 8 + u)) & 0xF) | ((int(wb<U>(w, u)) >> 6) << 4);
      m = (int(wb<U>(w, 8 + u)) >> 4) | ((int(wb<U>(w, 4 + u)) >> 6) << 4);
    }
    f.s0 = f.s1 = wh<U>(w, 0) * float(sc);
    f.m = wh<U>(w, 2) * float(m);
  } else if constexpr (kT == GgType::kQ6K) {
    const int n = u >> 2, k = u & 3;
    const int ql = 64 * n + 32 * (k & 1), qh = 128 + 32 * n;
    const int shl = 4 * (k >> 1), shh = 2 * k;
#pragma unroll
    for (int t = 0; t < 4; t++) {
      f.q[t] = __vsub4(((w[(ql + 4 * t) / 4] >> shl) & 0x0F0F0F0Fu) | (((w[(qh + 4 * t) / 4] >> shh) & 0x03030303u) << 4),
                       0x20202020u);
      f.q[4 + t] = __vsub4(
          ((w[(ql + 16 + 4 * t) / 4] >> shl) & 0x0F0F0F0Fu) | (((w[(qh + 16 + 4 * t) / 4] >> shh) & 0x03030303u) << 4),
          0x20202020u);
    }
    const float d = wh<U>(w, 208);
    f.s0 = d * float(int8_t(wb<U>(w, 192 + 2 * u)));
    f.s1 = d * float(int8_t(wb<U>(w, 193 + 2 * u)));
  } else if constexpr (kT == GgType::kQ3K) {
    const int n = u >> 2, j = u & 3;
    const int q = 32 + 32 * n, hb = 4 * n + j;
#pragma unroll
    for (int t = 0; t < 4; t++) {
      f.q[t] = __vsub4(((w[(q + 4 * t) / 4] >> (2 * j)) & 0x03030303u) | (((w[t] >> hb) & 0x01010101u) << 2), 0x04040404u);
      f.q[4 + t] = __vsub4(
          ((w[(q + 16 + 4 * t) / 4] >> (2 * j)) & 0x03030303u) | (((w[4 + t] >> hb) & 0x01010101u) << 2), 0x04040404u);
    }
    const uint32_t a0 = w[24], a1 = w[25], tmp = w[26];
    constexpr uint32_t k1 = 0x03030303u, k2 = 0x0F0F0F0Fu;
    uint32_t aux;
    switch (u >> 1) {
      case 0: aux = (a0 & k2) | (((tmp >> 0) & k1) << 4); break;
      case 1: aux = (a1 & k2) | (((tmp >> 2) & k1) << 4); break;
      case 2: aux = ((a0 >> 4) & k2) | (((tmp >> 4) & k1) << 4); break;
      default: aux = ((a1 >> 4) & k2) | (((tmp >> 6) & k1) << 4); break;
    }
    const int b = 2 * (u & 1);
    const float d = wh<U>(w, 108);
    f.s0 = d * float(int(int8_t(aux >> (8 * b))) - 32);
    f.s1 = d * float(int(int8_t(aux >> (8 * b + 8))) - 32);
  } else if constexpr (kT == GgType::kIQ4XS || kT == GgType::kIQ4NL) {
    const int qs = (kT == GgType::kIQ4XS ? 8 : 16) + 16 * u;
#pragma unroll
    for (int t = 0; t < 4; t++) {
      const int2 v = iq4_lookup(w[(qs + 4 * t) / 4]);
      f.q[t] = uint32_t(v.x), f.q[4 + t] = uint32_t(v.y);
    }
    if constexpr (kT == GgType::kIQ4XS) {
      const int sh = int(w[0] >> 16);
      const int ls = ((int(wb<U>(w, 4 + u / 2)) >> (4 * (u % 2))) & 0xF) | (((sh >> (2 * u)) & 3) << 4);
      f.s0 = f.s1 = wh<U>(w, 0) * float(ls - 32);
    } else {
      f.s0 = f.s1 = wh<U>(w, 2 * u);
    }
  } else {  // Q8_0
    const int qs = 16 + 32 * u;
#pragma unroll
    for (int i = 0; i < 8; i++) f.q[i] = w[qs / 4 + i];
    f.s0 = f.s1 = wh<U>(w, 2 * u);
  }
  return f;
}

template <GgType kT>
__device__ __forceinline__ void load_unit(uint32_t (&w)[gg_unit_bytes(kT) / 4], const uint8_t* p) {
  constexpr int U = gg_unit_bytes(kT);
  if constexpr (U % 16 == 0) {
#pragma unroll
    for (int i = 0; i < U / 16; i++) {
      const uint4 v = __ldg(reinterpret_cast<const uint4*>(p) + i);
      w[4 * i] = v.x, w[4 * i + 1] = v.y, w[4 * i + 2] = v.z, w[4 * i + 3] = v.w;
    }
  } else if constexpr (U % 8 == 0) {
#pragma unroll
    for (int i = 0; i < U / 8; i++) {
      const uint2 v = __ldg(reinterpret_cast<const uint2*>(p) + i);
      w[2 * i] = v.x, w[2 * i + 1] = v.y;
    }
  } else {
#pragma unroll
    for (int i = 0; i < U / 4; i++) w[i] = __ldg(reinterpret_cast<const uint32_t*>(p) + i);
  }
}

__device__ __forceinline__ int dp4a(uint32_t a, uint32_t b, int c) { return __dp4a(int(a), int(b), c); }

// A row's sub-block times a token's codes x [32] (da: their scale, and its product with their sum), added to acc.
template <GgType kT>
__device__ __forceinline__ float vec_sub(const RowFrag& f, const int8_t* x, float2 da, float acc) {
  const uint4 x0 = reinterpret_cast<const uint4*>(x)[0], x1 = reinterpret_cast<const uint4*>(x)[1];
  if constexpr (kPer16<kT>) {
    int lo = 0, hi = 0;
    lo = dp4a(f.q[0], x0.x, lo), lo = dp4a(f.q[1], x0.y, lo), lo = dp4a(f.q[2], x0.z, lo), lo = dp4a(f.q[3], x0.w, lo);
    hi = dp4a(f.q[4], x1.x, hi), hi = dp4a(f.q[5], x1.y, hi), hi = dp4a(f.q[6], x1.z, hi), hi = dp4a(f.q[7], x1.w, hi);
    acc = fmaf(f.s1 * da.x, float(hi), fmaf(f.s0 * da.x, float(lo), acc));
    if constexpr (kMin16<kT>) {
      constexpr uint32_t k1 = 0x01010101u;
      int sl = 0, sh = 0;
      sl = dp4a(k1, x0.x, sl), sl = dp4a(k1, x0.y, sl), sl = dp4a(k1, x0.z, sl), sl = dp4a(k1, x0.w, sl);
      sh = dp4a(k1, x1.x, sh), sh = dp4a(k1, x1.y, sh), sh = dp4a(k1, x1.z, sh), sh = dp4a(k1, x1.w, sh);
      acc = fmaf(-f.m1 * da.x, float(sh), fmaf(-f.m * da.x, float(sl), acc));
    }
  } else {
    int c = 0;
    c = dp4a(f.q[0], x0.x, c), c = dp4a(f.q[1], x0.y, c), c = dp4a(f.q[2], x0.z, c), c = dp4a(f.q[3], x0.w, c);
    c = dp4a(f.q[4], x1.x, c), c = dp4a(f.q[5], x1.y, c), c = dp4a(f.q[6], x1.z, c), c = dp4a(f.q[7], x1.w, c);
    acc = fmaf(f.s0 * da.x, float(c), acc);
    if constexpr (kHasMin<kT>) acc = fmaf(-f.m, da.y, acc);
  }
  return acc;
}

// A lane's row unit from shared memory (the widest conflict-free load for U: rows U bytes apart).
template <GgType kT>
__device__ __forceinline__ void lds_unit(uint32_t (&w)[gg_unit_bytes(kT) / 4], const uint8_t* p) {
  constexpr int U = gg_unit_bytes(kT);
  if constexpr (U % 16 == 0) {
#pragma unroll
    for (int i = 0; i < U / 16; i++) {
      const uint4 v = reinterpret_cast<const uint4*>(p)[i];
      w[4 * i] = v.x, w[4 * i + 1] = v.y, w[4 * i + 2] = v.z, w[4 * i + 3] = v.w;
    }
  } else if constexpr (U % 8 == 0) {
#pragma unroll
    for (int i = 0; i < U / 8; i++) {
      const uint2 v = reinterpret_cast<const uint2*>(p)[i];
      w[2 * i] = v.x, w[2 * i + 1] = v.y;
    }
  } else {
#pragma unroll
    for (int i = 0; i < U / 4; i++) w[i] = reinterpret_cast<const uint32_t*>(p)[i];
  }
}

// The products of a k-step's 32 values: rows f0, f1 with two tokens (their codes b; d the scales, m the sums), added to a.
template <GgType kT>
__device__ __forceinline__ void frag_products(const Frag& f0, const Frag& f1, const uint32_t* b, float2 d, float2 m,
                                              float* a) {
  if constexpr (kPer16<kT>) {
    int lo[4], hi[4];
    mma_s8_k16(lo, f0.w0, f1.w0, b[0]);
    mma_s8_k16(hi, f0.w1, f1.w1, b[1]);
    a[0] = fmaf(f0.s1 * d.x, float(hi[0]), fmaf(f0.s0 * d.x, float(lo[0]), a[0]));
    a[1] = fmaf(f0.s1 * d.y, float(hi[1]), fmaf(f0.s0 * d.y, float(lo[1]), a[1]));
    a[2] = fmaf(f1.s1 * d.x, float(hi[2]), fmaf(f1.s0 * d.x, float(lo[2]), a[2]));
    a[3] = fmaf(f1.s1 * d.y, float(hi[3]), fmaf(f1.s0 * d.y, float(lo[3]), a[3]));
    if constexpr (kMin16<kT>) {
      int sm[4];
      mma_sums16(sm, b);
      a[0] = fmaf(-f0.m1 * d.x, float(sm[2]), fmaf(-f0.m * d.x, float(sm[0]), a[0]));
      a[1] = fmaf(-f0.m1 * d.y, float(sm[3]), fmaf(-f0.m * d.y, float(sm[1]), a[1]));
      a[2] = fmaf(-f1.m1 * d.x, float(sm[2]), fmaf(-f1.m * d.x, float(sm[0]), a[2]));
      a[3] = fmaf(-f1.m1 * d.y, float(sm[3]), fmaf(-f1.m * d.y, float(sm[1]), a[3]));
    }
  } else {
    const uint32_t w[4] = {f0.w0, f1.w0, f0.w1, f1.w1};
    int c[4];
    mma_s8_k32(c, w, b);
    a[0] = fmaf(f0.s0 * d.x, float(c[0]), a[0]);
    a[1] = fmaf(f0.s0 * d.y, float(c[1]), a[1]);
    a[2] = fmaf(f1.s0 * d.x, float(c[2]), a[2]);
    a[3] = fmaf(f1.s0 * d.y, float(c[3]), a[3]);
    if constexpr (kHasMin<kT>) {
      a[0] = fmaf(-f0.m, m.x, a[0]);
      a[1] = fmaf(-f0.m, m.y, a[1]);
      a[2] = fmaf(-f1.m, m.x, a[2]);
      a[3] = fmaf(-f1.m, m.y, a[3]);
    }
  }
}

}  // namespace
}  // namespace q27
