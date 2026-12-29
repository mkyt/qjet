// GGUF block weights (Phase G): the tiled layout and the skinny GEMM (decode and verify, M = 1..64 tokens) on
// q8_1 activations (q8_1.cuh).
//
// Layout (gg_tile): rows in groups of 16, and per group the tiles of 256 input values, one after the other:
// tile (group, chunk) = 16 units of U bytes, unit r the 256 values of row 16 group + r. A unit is the row's
// ggml blocks of those values with every value bit kept (kNVFP4: gg_rearrange); some types are rearranged so that every field is
// word-aligned (kernels.h GgType): Q6_K / Q3_K get two zero bytes of padding, Q8_0 / IQ4_NL (blocks of 32) put
// the 8 blocks' f16 scales first and their codes after.
//
// Skinny GEMM (3..64 tokens; 1..2: gg_vec_kernel, the same outputs): a warp owns 16 rows (the mma A operand), streams its tiles through a ring in shared memory and
// decodes, per k-step of 32, its lane's A fragment (rows g / g + 8, values 4t.. and 16 + 4t..) into int8 words:
// `mma.sync m16n8k32 s8` for the types with a scale per 32 values, the same words in two m16n8k16 for those with a
// scale per 16 (Q6_K, Q3_K). The int32 products start from 0 at every k-step and enter the fp32 accumulator as
// acc += (s_row * d_tok) * dot - m_row * S_tok (S = d * sum of the token's codes: a K-quant's minimum). A
// (row, token)'s arithmetic does not depend on M, and the K split depends only on (N, K), so a token's outputs are
// the same in every batch (speculative verify rows equal decode rows).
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

bool gg_supported(int ggml_type) {
  switch (ggml_type) {
#define Q27_GG_SUP(T) case int(T):
    Q27_GG_TYPES(Q27_GG_SUP)
#undef Q27_GG_SUP
      return true;
  }
  return false;
}

int64_t gg_tiled_bytes(GgType t, int64_t N, int64_t K) { return N * (K / 256) * gg_unit_bytes(t); }

namespace {

constexpr int kChunk = 256;  // input values per unit
constexpr int kL2Chunks = 0;  // chunks per warp prefetched to L2 before the PDL wait (8 was 3-6% slower back to back)
constexpr int kStages = 3;
constexpr int kMaxM = 64;

// ---------------------------------------------------------------- tiling (load time)

// The ggml blocks of 256 values (s, as in the file) as a unit (d): the blocks of 32 (Q8_0, IQ4_NL, Q4_0, Q4_1) with
// their 8 headers (d, or d and m for Q4_1) first and their codes after; the i-quants with a leading f16 scale have
// it moved to the end (their codes and fields word-aligned); the others as they are; zero padding to U.
__device__ __forceinline__ void gg_rearrange(GgType type, const uint8_t* s, uint8_t* d) {
  const int U = gg_unit_bytes(type), S = gg_source_bytes(type);
  switch (type) {
    case GgType::kQ8_0: case GgType::kIQ4NL: case GgType::kQ4_0: case GgType::kQ4_1: {
      const int hb = type == GgType::kQ4_1 ? 4 : 2, bb = S / 8, nq = bb - hb;
      for (int b = 0; b < 8; b++) {
        for (int j = 0; j < hb; j++) d[hb * b + j] = s[bb * b + j];
        for (int j = 0; j < nq; j++) d[8 * hb + nq * b + j] = s[bb * b + hb + j];
      }
      return;
    }
    case GgType::kNVFP4: {  // the codes in the FP4 tensor cores' order (a 32-bit word: 8 values, byte i the values i
                            // and i + 4) after the 16 scales; their sign bits (scales are >= 0) carry the
                            // matrix's scale * 2^12 as f16 (within 2^-12 of the fp32 one)
      float g;
      uint8_t* gb = reinterpret_cast<uint8_t*>(&g);
      for (int j = 0; j < 4; j++) gb[j] = s[144 + j];
      const uint32_t h = __half_as_ushort(__float2half_rn(g * 4096.f));
      for (int j = 0; j < 16; j++) d[j] = uint8_t((s[128 + j] & 0x7F) | (((h >> j) & 1u) << 7));
      auto code = [&](int v) { return (s[v / 2] >> (4 * (v & 1))) & 0xF; };
      for (int j = 0; j < 128; j++) {
        const int v = j / 4 * 8 + j % 4;
        d[16 + j] = uint8_t(code(v) | (code(v + 4) << 4));
      }
      return;
    }
    case GgType::kIQ2XXS: case GgType::kIQ2XS: case GgType::kIQ2S: case GgType::kIQ3XXS: case GgType::kIQ3S:
    case GgType::kIQ1S:
      for (int j = 0; j < S - 2; j++) d[j] = s[j + 2];
      d[S - 2] = s[0], d[S - 1] = s[1];
      break;
    default:
      for (int j = 0; j < S; j++) d[j] = s[j];
  }
  for (int j = S; j < U; j++) d[j] = 0;
}

__global__ void gg_tile_kernel(const uint8_t* src, GgType type, int rows, int chunks, int64_t src_row_bytes,
                               uint8_t* dst) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;  // (row, chunk)
  if (i >= int64_t(rows) * chunks) return;
  const int row = int(i / chunks), c = int(i % chunks);
  const int U = gg_unit_bytes(type), S = gg_source_bytes(type);
  const uint8_t* s = src + row * src_row_bytes + int64_t(c) * S;
  uint8_t* d = dst + ((int64_t(row / 16) * chunks + c) * 16 + row % 16) * U;
  gg_rearrange(type, s, d);
}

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
constexpr bool kHasMin = kT == GgType::kQ4K || kT == GgType::kQ5K || kT == GgType::kQ4_1;  // a minimum per 32
template <GgType kT>
constexpr bool kMin16 = kT == GgType::kQ2K;  // a minimum per 16 (with kPer16)
// The types decode_x reads (the ones added after UD-Q4_K_XL's seven, and kNVFP4).
template <GgType kT>
constexpr bool kDecodeX = kT == GgType::kQ4_0 || kT == GgType::kQ4_1 || kT == GgType::kQ2K ||
                          kT == GgType::kIQ2XXS || kT == GgType::kIQ2XS || kT == GgType::kIQ2S ||
                          kT == GgType::kIQ3XXS || kT == GgType::kIQ3S || kT == GgType::kIQ1S || kT == GgType::kIQ1M ||
                          kT == GgType::kNVFP4;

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

// kG groups of 8 tokens (M <= 8 kG). Shared memory: the warps' weight rings, then the CTA's ring of activation
// chunks (every warp of the CTA takes the same chunks): per stage kMp tokens x 256 codes (rows kActRow bytes apart:
// the 8 tokens of a fragment hit distinct banks) and their 8 (d, S) pairs.
constexpr int kActRow = 256 + 16;
// Up to 8 tokens: 4 warps (64 rows) and 3 stages, two or more CTAs per SM. More tokens: the activation chunks take
// more of the shared memory, so the rings have 2 stages and a CTA of 8 warps (128 rows) shares them where that fits
// (16 tokens: 13.0 -> 12.6 ms over the model's GEMMs). The k-steps of a chunk are unrolled (the decoders' scale
// fields and shifts become constants: 11.5 -> 11.3 ms at 1 token, 14.0 -> 13.0 at 16).
template <GgType kT, int kG>
constexpr int gg_stages() { return kG > 1 ? 2 : kStages; }
template <GgType kT, int kG, int kW>
constexpr int gg_smem_w() {
  return gg_stages<kT, kG>() * (kW * 16 * gg_unit_bytes(kT) + 8 * kG * (kActRow + 64));
}
template <GgType kT, int kG>
constexpr int gg_warps() { return kG > 1 && gg_smem_w<kT, kG, 8>() <= 99 * 1024 ? 8 : 4; }
template <GgType kT, int kG>
constexpr int gg_smem() { return gg_smem_w<kT, kG, gg_warps<kT, kG>()>(); }

template <GgType kT, int kG>
__global__ void __launch_bounds__(gg_warps<kT, kG>() * 32) gg_skinny_kernel(GgParams p) {
  constexpr int kWarps = gg_warps<kT, kG>();
  constexpr int U = gg_unit_bytes(kT);
  constexpr int kTile = 16 * U;  // bytes per warp and chunk (a multiple of 16)
  constexpr int kS = gg_stages<kT, kG>();
  constexpr int kMp = 8 * kG;
  constexpr int kActBytes = kMp * kActRow, kDsBytes = kMp * 64;
  extern __shared__ __align__(16) uint8_t smem[];
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
  const int group = blockIdx.x * kWarps + warp;  // 16-row group
  const int split = blockIdx.y;
  const int c0 = split * p.chunks_per_split, c1 = min(p.chunks, c0 + p.chunks_per_split);
  const int n = c1 - c0;
  const bool live = group * 16 < p.N;
  const uint8_t* wsrc = p.w + (int64_t(live ? group : 0) * p.chunks + c0) * kTile;
  const uint32_t sbase = uint32_t(__cvta_generic_to_shared(smem));
  const uint32_t ring = sbase + warp * kS * kTile;
  const uint32_t aring = sbase + kWarps * kS * kTile;           // kS x kActBytes
  const uint32_t dring = aring + kS * kActBytes;                // kS x kDsBytes
  const int kb = p.K / kQ8Block;  // ds per token
  auto issue_w = [&](int ch) {
    if (live && ch < n) {
      const uint8_t* s = wsrc + int64_t(ch) * kTile;
      const uint32_t dst = ring + (ch % kS) * kTile;
      for (int i = lane; i < kTile / 16; i += 32) cp_async16(dst + 16 * i, s + 16 * i);
    }
  };
  auto issue_a = [&](int ch) {
    if (ch < n) {
      const int c = c0 + ch;
      const uint32_t ad = aring + (ch % kS) * kActBytes, dd = dring + (ch % kS) * kDsBytes;
      for (int i = threadIdx.x; i < 16 * p.M; i += kWarps * 32) {  // 16 pieces of 16 codes per token
        const int tok = i / 16, piece = i % 16;
        cp_async16(ad + tok * kActRow + 16 * piece, reinterpret_cast<const uint8_t*>(p.a) + int64_t(tok) * p.K +
                                                        int64_t(c) * kChunk + 16 * piece);
      }
      for (int i = threadIdx.x; i < 4 * p.M; i += kWarps * 32) {  // 4 pieces of 2 pairs per token
        const int tok = i / 4, piece = i % 4;
        cp_async16(dd + tok * 64 + 16 * piece,
                   reinterpret_cast<const uint8_t*>(p.ds + int64_t(tok) * kb + int64_t(c) * 8) + 16 * piece);
      }
    }
  };
#pragma unroll
  for (int i = 0; i < kS - 1; i++) {
    issue_w(i);
    cp_async_commit();
  }
  // While the previous kernels finish, pull this warp's next chunks into L2 (the ring holds kS - 1).
  if (live)
    for (int i = lane; i < min(n - (kS - 1), kL2Chunks) * (kTile / 128); i += 32)
      asm volatile("prefetch.global.L2 [%0];" ::"l"(wsrc + int64_t(kS - 1) * kTile + int64_t(i) * 128));
  pdl_trigger();
  pdl_wait();  // (the activations come from the previous kernel)
#pragma unroll
  for (int i = 0; i < kS - 1; i++) {
    issue_a(i);
    cp_async_commit();
  }

  float acc[kG][4];
#pragma unroll
  for (int gi = 0; gi < kG; gi++) acc[gi][0] = acc[gi][1] = acc[gi][2] = acc[gi][3] = 0.f;

  for (int ch = 0; ch < n; ch++) {
    cp_async_wait<kS - 2>();
    __syncthreads();  // this chunk is in for every thread; the slot refilled below was read in the previous one
    issue_w(ch + kS - 1);
    issue_a(ch + kS - 1);
    cp_async_commit();
    const uint8_t* tile = smem + (warp * kS + ch % kS) * kTile;
    const uint8_t* r0 = tile + g * U;
    const uint8_t* r1 = tile + (g + 8) * U;
    const uint8_t* act = smem + kWarps * kS * kTile + (ch % kS) * kActBytes;
    const float2* dsc = reinterpret_cast<const float2*>(smem + kWarps * kS * kTile + kS * kActBytes + (ch % kS) * kDsBytes);
#pragma unroll
    for (int u = 0; u < kChunk / 32; u++) {
      const Frag f0 = decode<kT>(r0, u, t), f1 = decode<kT>(r1, u, t);
#pragma unroll
      for (int gi = 0; gi < kG; gi++) {
        // launch_type selects ceil(M / 8) groups. Only the last can be partial, and stores mask it.
        const uint8_t* xb = act + (8 * gi + g) * kActRow + 32 * u + 4 * t;
        const uint32_t b[2] = {ld32(xb), ld32(xb + 16)};
        // this lane's tokens: 8 gi + 2t and + 1 (accumulators j = 0 / 2 and 1 / 3)
        const float2 da = dsc[(8 * gi + 2 * t) * 8 + u], db = dsc[(8 * gi + 2 * t + 1) * 8 + u];
        if constexpr (kPer16<kT>) {
          int lo[4], hi[4];
          mma_s8_k16(lo, f0.w0, f1.w0, b[0]);
          mma_s8_k16(hi, f0.w1, f1.w1, b[1]);
          acc[gi][0] = fmaf(f0.s1 * da.x, float(hi[0]), fmaf(f0.s0 * da.x, float(lo[0]), acc[gi][0]));
          acc[gi][1] = fmaf(f0.s1 * db.x, float(hi[1]), fmaf(f0.s0 * db.x, float(lo[1]), acc[gi][1]));
          acc[gi][2] = fmaf(f1.s1 * da.x, float(hi[2]), fmaf(f1.s0 * da.x, float(lo[2]), acc[gi][2]));
          acc[gi][3] = fmaf(f1.s1 * db.x, float(hi[3]), fmaf(f1.s0 * db.x, float(lo[3]), acc[gi][3]));
          if constexpr (kMin16<kT>) {
            int sm[4];  // the tokens' code sums: first 16 (sm[0], sm[1]) and second 16 (sm[2], sm[3])
            mma_sums16(sm, b);
            acc[gi][0] = fmaf(-f0.m1 * da.x, float(sm[2]), fmaf(-f0.m * da.x, float(sm[0]), acc[gi][0]));
            acc[gi][1] = fmaf(-f0.m1 * db.x, float(sm[3]), fmaf(-f0.m * db.x, float(sm[1]), acc[gi][1]));
            acc[gi][2] = fmaf(-f1.m1 * da.x, float(sm[2]), fmaf(-f1.m * da.x, float(sm[0]), acc[gi][2]));
            acc[gi][3] = fmaf(-f1.m1 * db.x, float(sm[3]), fmaf(-f1.m * db.x, float(sm[1]), acc[gi][3]));
          }
        } else {
          const uint32_t a[4] = {f0.w0, f1.w0, f0.w1, f1.w1};
          int c[4];
          mma_s8_k32(c, a, b);
          acc[gi][0] = fmaf(f0.s0 * da.x, float(c[0]), acc[gi][0]);
          acc[gi][1] = fmaf(f0.s0 * db.x, float(c[1]), acc[gi][1]);
          acc[gi][2] = fmaf(f1.s0 * da.x, float(c[2]), acc[gi][2]);
          acc[gi][3] = fmaf(f1.s0 * db.x, float(c[3]), acc[gi][3]);
          if constexpr (kHasMin<kT>) {
            acc[gi][0] = fmaf(-f0.m, da.y, acc[gi][0]);
            acc[gi][1] = fmaf(-f0.m, db.y, acc[gi][1]);
            acc[gi][2] = fmaf(-f1.m, da.y, acc[gi][2]);
            acc[gi][3] = fmaf(-f1.m, db.y, acc[gi][3]);
          }
        }
      }
    }
  }
  cp_async_wait<0>();
  if (!live) return;
  // acc: (row g, token 2t), (g, 2t + 1), (g + 8, 2t), (g + 8, 2t + 1)
#pragma unroll
  for (int gi = 0; gi < kG; gi++)
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const int row = group * 16 + g + 8 * (j / 2), tok = 8 * gi + 2 * t + j % 2;
      if (tok >= p.M) continue;
      const int64_t i = int64_t(tok) * p.N + row;
      if (p.splits > 1) {
        p.part[int64_t(split) * p.M * p.N + i] = acc[gi][j];
      } else {
        float v = acc[gi][j];
        if (p.c) v = fmaf(p.beta, p.c[i], v);
        p.d[i] = v;
      }
    }
}

// The splits' partials in split order, then + beta * c.
__global__ void gg_reduce_kernel(GgParams p) {
  pdl_trigger();
  pdl_wait();
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t n = int64_t(p.M) * p.N;
  if (i >= n) return;
  float v = 0.f;
  for (int s = 0; s < p.splits; s++) v += __ldcg(p.part + s * n + i);
  if (p.c) v = fmaf(p.beta, p.c[i], v);
  p.d[i] = v;
}

// ---------------------------------------------------------------- few-token GEMV (decode, M = 1..kVecMax)
//
// One lane per row (a warp: 32 rows, two 16-row groups), dp4a on the row's 32 values per sub-block. A lane holds its
// row's unit of the next chunk in registers while it works on this one (no shared memory for the weights: the
// occupancy is set by the registers). The CTA's activations for its K range are staged in shared memory once
// (every lane reads the same words: broadcasts). The int32 dot of a sub-block is the mma's, and the fp32 updates
// are skinny's in the same order (sub-blocks in K order within the split, the same K split and reduce), so the
// outputs are skinny's bit for bit: a token's outputs still do not depend on M.
constexpr int kVecMax = 2;
constexpr int kVecWarps = 2;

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

constexpr int kVecStages = 3;

// Grid (P, splits): a warp owns pairs of 16-row groups (32 rows, a row per lane) k = its index, + P kVecWarps, ...
// and streams their tiles for the split's chunks, one task after another, through its own ring (kVecStages slots of
// the two tiles); no barrier after the start. Shared memory: the K range's activations [kM][n * 256] codes and
// [kM][n * 8] (d, S) pairs, staged once, then the warps' rings.
template <GgType kT, int kM>
__global__ void __launch_bounds__(kVecWarps * 32) gg_vec_kernel(GgParams p) {
  constexpr int U = gg_unit_bytes(kT);
  constexpr int kSlot = 32 * U;
  extern __shared__ __align__(16) uint8_t smem[];
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int split = blockIdx.y;
  const int c0 = split * p.chunks_per_split, c1 = min(p.chunks, c0 + p.chunks_per_split);
  const int n = c1 - c0;
  const int pairs = p.N / 32, wg = blockIdx.x * kVecWarps + warp, stride = gridDim.x * kVecWarps;
  const int tasks = wg < pairs ? (pairs - wg + stride - 1) / stride : 0;
  const int steps = tasks * n;
  const int codes = n * kChunk;
  const int act_bytes = (kM * codes + kM * n * 64 + 15) / 16 * 16;
  const uint32_t sbase = uint32_t(__cvta_generic_to_shared(smem));
  const uint32_t ring = sbase + act_bytes + warp * kVecStages * kSlot;
  auto issue = [&](int s) {
    if (s < steps) {
      const int k = wg + (s / n) * stride, c = c0 + s % n;
      const uint8_t* t0 = p.w + (int64_t(2 * k) * p.chunks + c) * (16 * U);
      const uint8_t* t1 = t0 + int64_t(p.chunks) * (16 * U);
      const uint32_t dst = ring + (s % kVecStages) * kSlot;
      for (int i = lane; i < 2 * U; i += 32)  // 2 tiles of U 16-byte pieces
        cp_async16(dst + 16 * i, (i < U ? t0 : t1 - 16 * U) + 16 * i);
    }
  };
#pragma unroll
  for (int i = 0; i < kVecStages - 1; i++) {
    issue(i);
    cp_async_commit();
  }
  pdl_trigger();
  pdl_wait();
  const int kb = p.K / kQ8Block;
  for (int i = threadIdx.x; i < kM * (codes / 16); i += kVecWarps * 32) {
    const int tok = i / (codes / 16), piece = i % (codes / 16);
    cp_async16(sbase + tok * codes + 16 * piece,
               reinterpret_cast<const uint8_t*>(p.a) + int64_t(tok) * p.K + int64_t(c0) * kChunk + 16 * piece);
  }
  for (int i = threadIdx.x; i < kM * (n * 4); i += kVecWarps * 32) {  // 4 pieces of 2 pairs per token-chunk
    const int tok = i / (n * 4), piece = i % (n * 4);
    cp_async16(sbase + kM * codes + tok * n * 64 + 16 * piece,
               reinterpret_cast<const uint8_t*>(p.ds + int64_t(tok) * kb + int64_t(c0) * 8) + 16 * piece);
  }
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();
  const uint8_t* act = smem;
  const float2* dsc = reinterpret_cast<const float2*>(smem + kM * codes);
  const uint8_t* mine = smem + act_bytes + warp * kVecStages * kSlot + (lane / 16) * 16 * U + (lane % 16) * U;
  float acc[kM];
#pragma unroll
  for (int i = 0; i < kM; i++) acc[i] = 0.f;
  for (int s = 0; s < steps; s++) {
    cp_async_wait<kVecStages - 2>();
    __syncwarp();  // step s is in for the warp; the slot refilled below was read in step s - 1
    issue(s + kVecStages - 1);
    cp_async_commit();
    uint32_t w[U / 4];
    lds_unit<kT>(w, mine + (s % kVecStages) * kSlot);
    const int ch = s % n;
#pragma unroll
    for (int u = 0; u < kChunk / 32; u++) {
      const RowFrag f = decode_row<kT>(w, u);
#pragma unroll
      for (int tk = 0; tk < kM; tk++) {
        const uint4* xa = reinterpret_cast<const uint4*>(act + tk * codes + ch * kChunk + 32 * u);
        const uint4 x0 = xa[0], x1 = xa[1];
        const float2 da = dsc[tk * n * 8 + ch * 8 + u];
        if constexpr (kPer16<kT>) {
          int lo = 0, hi = 0;
          lo = dp4a(f.q[0], x0.x, lo), lo = dp4a(f.q[1], x0.y, lo), lo = dp4a(f.q[2], x0.z, lo), lo = dp4a(f.q[3], x0.w, lo);
          hi = dp4a(f.q[4], x1.x, hi), hi = dp4a(f.q[5], x1.y, hi), hi = dp4a(f.q[6], x1.z, hi), hi = dp4a(f.q[7], x1.w, hi);
          acc[tk] = fmaf(f.s1 * da.x, float(hi), fmaf(f.s0 * da.x, float(lo), acc[tk]));
          if constexpr (kMin16<kT>) {  // (skinny's order)
            constexpr uint32_t k1 = 0x01010101u;
            int sl = 0, sh = 0;
            sl = dp4a(k1, x0.x, sl), sl = dp4a(k1, x0.y, sl), sl = dp4a(k1, x0.z, sl), sl = dp4a(k1, x0.w, sl);
            sh = dp4a(k1, x1.x, sh), sh = dp4a(k1, x1.y, sh), sh = dp4a(k1, x1.z, sh), sh = dp4a(k1, x1.w, sh);
            acc[tk] = fmaf(-f.m1 * da.x, float(sh), fmaf(-f.m * da.x, float(sl), acc[tk]));
          }
        } else {
          int c = 0;
          c = dp4a(f.q[0], x0.x, c), c = dp4a(f.q[1], x0.y, c), c = dp4a(f.q[2], x0.z, c), c = dp4a(f.q[3], x0.w, c);
          c = dp4a(f.q[4], x1.x, c), c = dp4a(f.q[5], x1.y, c), c = dp4a(f.q[6], x1.z, c), c = dp4a(f.q[7], x1.w, c);
          acc[tk] = fmaf(f.s0 * da.x, float(c), acc[tk]);
          if constexpr (kHasMin<kT>) acc[tk] = fmaf(-f.m, da.y, acc[tk]);
        }
      }
    }
    if (ch == n - 1) {
      const int k = wg + (s / n) * stride, row = 32 * k + lane;
#pragma unroll
      for (int tk = 0; tk < kM; tk++) {
        if (tk >= p.M) break;
        const int64_t i = int64_t(tk) * p.N + row;
        if (p.splits > 1) {
          p.part[int64_t(split) * p.M * p.N + i] = acc[tk];
        } else {
          float v = acc[tk];
          if (p.c) v = fmaf(p.beta, p.c[i], v);
          p.d[i] = v;
        }
      }
#pragma unroll
      for (int tk = 0; tk < kM; tk++) acc[tk] = 0.f;
    }
  }
  cp_async_wait<0>();
}

template <GgType kT, int kM>
bool launch_vec(const GgParams& p, cudaStream_t s) {
  constexpr int U = gg_unit_bytes(kT);
  if (p.N % 32) return false;
  const int n = p.chunks_per_split;
  const int act = (kM * n * (kChunk + 64) + 15) / 16 * 16;
  const int smem = act + kVecWarps * kVecStages * 32 * U;
  if (smem > 99 * 1024) return false;
  static bool set = [] {
    Q27_CUDA(cudaFuncSetAttribute(gg_vec_kernel<kT, kM>, cudaFuncAttributeMaxDynamicSharedMemorySize, 99 * 1024));
    return true;
  }();
  (void)set;
  const int pairs = p.N / 32;
  const int P = (pairs + kVecWarps - 1) / kVecWarps;  // a task per warp
  launch_pdl(gg_vec_kernel<kT, kM>, dim3(unsigned(P), unsigned(p.splits)), dim3(kVecWarps * 32), smem, s, p);
  return true;
}

template <GgType kT>
bool launch_vec_type(const GgParams& p, cudaStream_t s) {
  switch (p.M) {
#define Q27_GV_CASE(M) \
  case M: return launch_vec<kT, M>(p, s);
    Q27_GV_CASE(1) Q27_GV_CASE(2)
#undef Q27_GV_CASE
  }
  return false;
}

template <GgType kT, int kG>
void launch_g(const GgParams& p, dim3 grid, cudaStream_t s) {
  constexpr int smem = gg_smem<kT, kG>();
  static_assert(smem <= 99 * 1024, "gg_skinny_kernel: shared memory");
  static const bool set = [] {
    Q27_CUDA(cudaFuncSetAttribute(gg_skinny_kernel<kT, kG>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    return true;
  }();
  (void)set;
  const dim3 g(unsigned((p.N / 16 + gg_warps<kT, kG>() - 1) / gg_warps<kT, kG>()), grid.y);
  launch_pdl(gg_skinny_kernel<kT, kG>, g, dim3(gg_warps<kT, kG>() * 32), smem, s, p);
}

template <GgType kT>
void launch_type(const GgParams& p, dim3 grid, cudaStream_t s) {
  const int groups = (p.M + 7) / 8;
  switch (groups) {
#define Q27_GG_CASE(G) \
  case G: launch_g<kT, G>(p, grid, s); break;
    Q27_GG_CASE(1) Q27_GG_CASE(2) Q27_GG_CASE(3) Q27_GG_CASE(4) Q27_GG_CASE(5) Q27_GG_CASE(6) Q27_GG_CASE(7)
    Q27_GG_CASE(8)
#undef Q27_GG_CASE
  }
}

// ---------------------------------------------------------------- up to 8 tokens, a CTA an SM
//
// gg_skinny_kernel's and gg_vec_kernel's outputs bit for bit (the same products, fp32 updates, K split and order of the
// splits' sum), with at most a CTA an SM, all of them resident at once: a kernel launched early (PDL) starts only when
// every CTA of the one before it runs, so a grid of several waves never overlaps with its successor. A warp owns 16-row
// groups one after another and streams their tiles through its own ring of kS slots; the tokens' whole rows are staged
// once. The first tile of a warp goes on into registers, so that kS + 1 of them are in before the kernel's input is ready:
// a product of few tiles then waits for no weights. Few rows: Q warps share a group, each a range of the K splits, and the splits are summed in shared memory (no
// reduction kernel).
constexpr int kFlowM = 8;
template <GgType kT>
constexpr int flow_ds() { return kHasMin<kT> ? 2 : 1; }
struct FlowPlan {
  int C, R, Q, S, M;  // CTAs, groups at a time, warps a group, ring slots, rows of activations staged
  size_t act, part, smem;
};

template <GgType kT, int kS>
__global__ void __launch_bounds__(256, 1) gg_flow_kernel(GgParams p, FlowPlan f) {
  constexpr int U = gg_unit_bytes(kT), kTile = 16 * U;
  extern __shared__ __align__(16) uint8_t smem[];
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, t = lane % 4, threads = blockDim.x;
  const int q = warp % f.Q, r = warp / f.Q, groups = p.N / 16, arow = p.K + 16;
  const int s0 = q * p.splits / f.Q, s1 = (q + 1) * p.splits / f.Q;
  const int c0 = s0 * p.chunks_per_split, n = min(p.chunks, s1 * p.chunks_per_split) - c0;
  const int first = blockIdx.x + gridDim.x * r, stride = gridDim.x * f.R;
  const int steps = first < groups ? (groups - first + stride - 1) / stride * n : 0;
  uint8_t* act = smem;
  float* dsc = reinterpret_cast<float*>(smem + size_t(f.M) * arow);
  float* part = reinterpret_cast<float*>(smem + f.act);  // (Q > 1) [R][splits][32 lanes][4]
  uint8_t* ring = smem + f.act + f.part + warp * kS * kTile;
  const uint32_t ringa = uint32_t(__cvta_generic_to_shared(ring));
  int gi = first, gc = 0;  // the group and chunk issued next
  int left = steps;
  const uint8_t *r0 = ring + g * U, *r1 = r0 + 8 * U;
  auto issue = [&](int slot) {
    if (left > 0) {
      const uint8_t* src = p.w + (int64_t(gi) * p.chunks + c0 + gc) * kTile;
      const uint32_t dst = ringa + slot * kTile;
      for (int i = lane; i < U; i += 32) cp_async16(dst + 16 * i, src + 16 * i);
      if (++gc == n) gc = 0, gi += stride;
      left--;
    }
    cp_async_commit();
  };
  // Before the wait: tile 0 into registers, then tiles 1 .. kS into the ring (tile s in slot s % kS).
#pragma unroll
  for (int i = 0; i < kS; i++) issue(i);
  pdl_trigger();
  cp_async_wait<kS - 1>();
  __syncwarp();
  Frag h0[kChunk / 32], h1[kChunk / 32];
#pragma unroll
  for (int u = 0; u < kChunk / 32; u++) h0[u] = decode<kT>(r0, u, t), h1[u] = decode<kT>(r1, u, t);
  __syncwarp();
  issue(0);
  pdl_wait();
  const int kb = p.K / kQ8Block;
  for (int i = threadIdx.x; i < f.M * (p.K / 16); i += threads) {
    const int tok = i / (p.K / 16), at = i % (p.K / 16);
    reinterpret_cast<uint4*>(act + tok * arow)[at] = reinterpret_cast<const uint4*>(p.a + int64_t(tok) * p.K)[at];
  }
  for (int i = threadIdx.x; i < f.M * kb; i += threads) {  // [K / 32][M] d, then the sums
    const int tok = i / kb, u = i % kb;
    const float2 v = p.ds[int64_t(tok) * kb + u];
    dsc[u * f.M + tok] = v.x;
    if (kHasMin<kT>) dsc[(kb + u) * f.M + tok] = v.y;
  }
  __syncthreads();
  const int ta = min(2 * t, f.M - 1), tb = min(2 * t + 1, f.M - 1);
  const uint8_t* xr = act + min(g, f.M - 1) * arow + c0 * kChunk + 4 * t;
  const float* dr = dsc + c0 * 8 * f.M;
  float acc[4] = {}, v[4] = {};
  int ch = 0, sp = 0, group = first;
  for (int s = 0; s < steps; s++) {
    if (s == 1) cp_async_wait<kS - 1>();
    if constexpr (kS > 1) {
      if (s > 1) cp_async_wait<kS - 2>();
      __syncwarp();  // step s is in; the slot refilled now was read in step s - 1
      if (s > 1) issue((s + kS - 1) % kS);
    }
    __syncwarp();
    const int slot = (s % kS) * kTile;
#pragma unroll
    for (int u = 0; u < kChunk / 32; u++) {
      const Frag f0 = s ? decode<kT>(r0 + slot, u, t) : h0[u], f1 = s ? decode<kT>(r1 + slot, u, t) : h1[u];
      const uint8_t* xb = xr + ch * kChunk + 32 * u;
      const uint32_t b[2] = {ld32(xb), ld32(xb + 16)};
      const float* du = dr + (ch * 8 + u) * f.M;
      const float da = du[ta], db = du[tb];
      if constexpr (kPer16<kT>) {
        int lo[4], hi[4];
        mma_s8_k16(lo, f0.w0, f1.w0, b[0]);
        mma_s8_k16(hi, f0.w1, f1.w1, b[1]);
        acc[0] = fmaf(f0.s1 * da, float(hi[0]), fmaf(f0.s0 * da, float(lo[0]), acc[0]));
        acc[1] = fmaf(f0.s1 * db, float(hi[1]), fmaf(f0.s0 * db, float(lo[1]), acc[1]));
        acc[2] = fmaf(f1.s1 * da, float(hi[2]), fmaf(f1.s0 * da, float(lo[2]), acc[2]));
        acc[3] = fmaf(f1.s1 * db, float(hi[3]), fmaf(f1.s0 * db, float(lo[3]), acc[3]));
        if constexpr (kMin16<kT>) {
          int sm[4];
          mma_sums16(sm, b);
          acc[0] = fmaf(-f0.m1 * da, float(sm[2]), fmaf(-f0.m * da, float(sm[0]), acc[0]));
          acc[1] = fmaf(-f0.m1 * db, float(sm[3]), fmaf(-f0.m * db, float(sm[1]), acc[1]));
          acc[2] = fmaf(-f1.m1 * da, float(sm[2]), fmaf(-f1.m * da, float(sm[0]), acc[2]));
          acc[3] = fmaf(-f1.m1 * db, float(sm[3]), fmaf(-f1.m * db, float(sm[1]), acc[3]));
        }
      } else {
        const uint32_t a[4] = {f0.w0, f1.w0, f0.w1, f1.w1};
        int c[4];
        mma_s8_k32(c, a, b);
        acc[0] = fmaf(f0.s0 * da, float(c[0]), acc[0]);
        acc[1] = fmaf(f0.s0 * db, float(c[1]), acc[1]);
        acc[2] = fmaf(f1.s0 * da, float(c[2]), acc[2]);
        acc[3] = fmaf(f1.s0 * db, float(c[3]), acc[3]);
        if constexpr (kHasMin<kT>) {
          const float *su = du + kb * f.M;
          acc[0] = fmaf(-f0.m, su[ta], acc[0]);
          acc[1] = fmaf(-f0.m, su[tb], acc[1]);
          acc[2] = fmaf(-f1.m, su[ta], acc[2]);
          acc[3] = fmaf(-f1.m, su[tb], acc[3]);
        }
      }
    }
    ch++;
    if (ch % p.chunks_per_split == 0 || ch == n) {  // a split's sum
#pragma unroll
      for (int j = 0; j < 4; j++) {
        if (f.Q > 1)
          part[((r * p.splits + s0 + sp) * 32 + lane) * 4 + j] = acc[j];
        else
          v[j] += acc[j];
        acc[j] = 0.f;
      }
      sp++;
    }
    if (ch == n) {
      ch = 0, sp = 0;
      if (f.Q == 1) {
#pragma unroll
        for (int j = 0; j < 4; j++) {
          const int row = group * 16 + g + 8 * (j / 2), tok = 2 * t + j % 2;
          if (tok < p.M) {
            const int64_t i = int64_t(tok) * p.N + row;
            p.d[i] = p.c ? fmaf(p.beta, p.c[i], v[j]) : v[j];
          }
          v[j] = 0.f;
        }
        group += stride;
      }
    }
  }
  cp_async_wait<0>();
  if (f.Q == 1) return;
  __syncthreads();
  if (q != 0 || first >= groups) return;
#pragma unroll
  for (int j = 0; j < 4; j++) {
    const int row = first * 16 + g + 8 * (j / 2), tok = 2 * t + j % 2;
    if (tok >= p.M) continue;
    float o = 0.f;
    for (int k = 0; k < p.splits; k++) o += part[((r * p.splits + k) * 32 + lane) * 4 + j];
    const int64_t i = int64_t(tok) * p.N + row;
    p.d[i] = p.c ? fmaf(p.beta, p.c[i], o) : o;
  }
}

template <GgType kT>
bool launch_flow(const GgParams& p, cudaStream_t s) {
  constexpr size_t kTile = 16 * gg_unit_bytes(kT), kMax = 99 * 1024;
  const int groups = p.N / 16, sms = device_sms();
  FlowPlan f{};
  f.C = std::min(groups, sms), f.M = p.M;
  f.R = std::min(8, (groups + f.C - 1) / f.C);
  f.act = (size_t(p.M) * (p.K + 16) + size_t(p.M) * (p.K / 32) * 4 * flow_ds<kT>() + 15) / 16 * 16;
  bool ok = false;
  for (int Q = 8; Q >= 1 && !ok; Q /= 2) {  // the most splits side by side, then the most tiles in flight, that fit
    if (Q * f.R > 8 || p.splits % Q) continue;
    f.Q = Q, f.part = Q > 1 ? size_t(f.R) * p.splits * 512 : 0;
    const int steps = (groups + f.C * f.R - 1) / (f.C * f.R) * ((p.chunks + Q - 1) / Q);  // (a warp's, at most)
    for (f.S = 3; f.S >= (steps <= 2 ? 1 : 2); f.S--) {
      f.smem = f.act + f.part + size_t(f.R) * Q * f.S * kTile;
      if ((ok = f.smem <= kMax)) break;
    }
  }
  if (!ok) return false;
  static const bool set = [] {
    Q27_CUDA(cudaFuncSetAttribute(gg_flow_kernel<kT, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(kMax)));
    Q27_CUDA(cudaFuncSetAttribute(gg_flow_kernel<kT, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(kMax)));
    Q27_CUDA(cudaFuncSetAttribute(gg_flow_kernel<kT, 3>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(kMax)));
    return true;
  }();
  (void)set;
  launch_pdl(f.S == 3 ? gg_flow_kernel<kT, 3> : f.S == 2 ? gg_flow_kernel<kT, 2> : gg_flow_kernel<kT, 1>, dim3(unsigned(f.C)),
             dim3(unsigned(f.R * f.Q * 32)), f.smem, s, p, f);
  return true;
}

// ---------------------------------------------------------------- 9 to 64 tokens, a CTA an SM
//
// gg_skinny_kernel's partial sums bit for bit (gg_reduce_kernel follows). There a CTA is 64 rows of a split, two or
// three chunks of weights that wait for DRAM one after the other, and its copy of the activations leaves room for one
// CTA an SM. Here a CTA stays on its split: the tokens' values of it are staged once, and its warps stream the tiles of
// their 16-row groups, kStreamSlots - 1 of them on their way at any time.
constexpr int kStreamWarps = 4;
struct StreamPlan {
  int splits;          // CTA x: split x % splits
  int per;             // CTAs a split
  int ds, ring;        // offsets in shared memory
};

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

template <GgType kT, int kG, int kS>
__global__ void __launch_bounds__(kStreamWarps * 32, 1) gg_stream_kernel(GgParams p, StreamPlan f) {
  constexpr int U = gg_unit_bytes(kT), kTile = 16 * U, kMp = 8 * kG, kDs = kHasMin<kT> ? 2 : 1;
  extern __shared__ __align__(16) uint8_t smem[];
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, t = lane % 4, threads = blockDim.x;
  const int split = blockIdx.x % f.splits, c0 = split * p.chunks_per_split;
  const int n = min(p.chunks, c0 + p.chunks_per_split) - c0;
  const int arow = n * kChunk + 16, stride = f.per * kStreamWarps, groups = p.N / 16;
  int group = blockIdx.x / f.splits * kStreamWarps + warp;
  const int steps = group < groups ? (groups - group + stride - 1) / stride * n : 0;
  float* dsc = reinterpret_cast<float*>(smem + f.ds);  // [n * 8][kMp] d, then the sums
  uint8_t* ring = smem + f.ring + warp * kS * kTile;
  const uint32_t ringa = uint32_t(__cvta_generic_to_shared(ring));
  int gi = group, gc = 0, left = steps;  // the group and chunk issued next
  auto issue = [&](int slot) {
    if (left > 0) {
      const uint8_t* src = p.w + (int64_t(gi) * p.chunks + c0 + gc) * kTile;
      const uint32_t dst = ringa + slot * kTile;
      for (int i = lane; i < U; i += 32) cp_async16(dst + 16 * i, src + 16 * i);
      if (++gc == n) gc = 0, gi += stride;
      left--;
    }
    cp_async_commit();
  };
#pragma unroll
  for (int i = 0; i < kS; i++) issue(i);
  pdl_trigger();
  pdl_wait();
  for (int i = threadIdx.x; i < p.M * n * (kChunk / 16); i += threads) {
    const int tok = i / (n * (kChunk / 16)), at = i % (n * (kChunk / 16));
    reinterpret_cast<uint4*>(smem + tok * arow)[at] =
        reinterpret_cast<const uint4*>(p.a + int64_t(tok) * p.K + c0 * kChunk)[at];
  }
  for (int i = threadIdx.x; i < p.M * n * 8; i += threads) {
    const int tok = i / (n * 8), u = i % (n * 8);
    const float2 v = p.ds[int64_t(tok) * (p.K / kQ8Block) + c0 * 8 + u];
    dsc[u * kMp + tok] = v.x;
    if constexpr (kDs == 2) dsc[(n * 8 + u) * kMp + tok] = v.y;
  }
  __syncthreads();
  float acc[kG][4];
#pragma unroll
  for (int i = 0; i < kG; i++) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
  int ch = 0;
#pragma unroll 1
  for (int s = 0; s < steps; s++) {
    cp_async_wait<kS - 1>();
    __syncwarp();
    const uint8_t *r0 = ring + (s % kS) * kTile + g * U, *r1 = r0 + 8 * U;
#pragma unroll
    for (int u = 0; u < kChunk / 32; u++) {
      const Frag f0 = decode<kT>(r0, u, t), f1 = decode<kT>(r1, u, t);
      const float2* du = reinterpret_cast<const float2*>(dsc + (ch * 8 + u) * kMp + 2 * t);
      const float2* su = reinterpret_cast<const float2*>(dsc + ((n + ch) * 8 + u) * kMp + 2 * t);
      const uint8_t* xu = smem + g * arow + ch * kChunk + 32 * u + 4 * t;
#pragma unroll
      for (int i = 0; i < kG; i++) {
        const uint8_t* xb = xu + 8 * i * arow;
        const uint32_t b[2] = {ld32(xb), ld32(xb + 16)};
        const float2 d = du[4 * i];
        frag_products<kT>(f0, f1, b, d, kHasMin<kT> ? su[4 * i] : make_float2(0.f, 0.f), acc[i]);
      }
    }
    __syncwarp();  // (the slot is read: the tile kS steps on takes it)
    issue(s % kS);
    if (++ch < n) continue;
    ch = 0;
#pragma unroll
    for (int i = 0; i < kG; i++)
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const int row = group * 16 + g + 8 * (j / 2), tok = 8 * i + 2 * t + j % 2;
        if (tok < p.M) {
          const int64_t at = int64_t(tok) * p.N + row;
          if (p.splits > 1)
            p.part[int64_t(split) * p.M * p.N + at] = acc[i][j];
          else
            p.d[at] = p.c ? fmaf(p.beta, p.c[at], acc[i][j]) : acc[i][j];
        }
        acc[i][j] = 0.f;
      }
    group += stride;
  }
  cp_async_wait<0>();
}

template <GgType kT, int kG, int kS>
bool launch_stream_g(const GgParams& p, cudaStream_t s) {
  constexpr int kTile = 16 * gg_unit_bytes(kT), kMp = 8 * kG, kMax = 99 * 1024;
  const int groups = p.N / 16, n = p.chunks_per_split;
  StreamPlan f{};
  f.splits = p.splits;
  f.per = std::min(device_sms() / p.splits, (groups + kStreamWarps - 1) / kStreamWarps);
  f.ds = kMp * (n * kChunk + 16);
  f.ring = f.ds + kMp * n * 8 * 4 * (kHasMin<kT> ? 2 : 1);
  const int smem = f.ring + kStreamWarps * kS * kTile;
  if (f.per < 1 || smem > kMax) return false;
  static const bool set = [] {
    Q27_CUDA(cudaFuncSetAttribute(gg_stream_kernel<kT, kG, kS>, cudaFuncAttributeMaxDynamicSharedMemorySize, kMax));
    return true;
  }();
  (void)set;
  launch_pdl(gg_stream_kernel<kT, kG, kS>, dim3(unsigned(f.per * f.splits)), dim3(kStreamWarps * 32), size_t(smem), s, p,
             f);
  return true;
}

template <GgType kT>
bool launch_stream(const GgParams& p, cudaStream_t s) {
  switch ((p.M + 7) / 8) {
#define Q27_GS_CASE(G) \
  case G: return launch_stream_g<kT, G, 3>(p, s) || launch_stream_g<kT, G, 2>(p, s);
    Q27_GS_CASE(2) Q27_GS_CASE(3) Q27_GS_CASE(4) Q27_GS_CASE(5) Q27_GS_CASE(6) Q27_GS_CASE(7) Q27_GS_CASE(8)
#undef Q27_GS_CASE
  }
  return false;
}

// ---------------------------------------------------------------- dequantization (load time)

// One thread per (row, chunk of 256) of GGUF rows as in the file (src may be mapped host memory): the chunk's
// blocks are rearranged into a unit (gg_tile's) in local memory, then decoded: s * q - m as ggml dequantizes, as
// BF16 (out may be mapped host memory too).
// ids: the rows to decode, in order (null: rows 0 .. rows - 1).
__device__ __forceinline__ void put(bf16& o, float v) { o = __float2bfloat16(v); }
__device__ __forceinline__ void put(float& o, float v) { o = v; }
template <GgType kT, class Out>
__global__ void gg_dequant_kernel(const uint8_t* src, const int32_t* ids, int rows, int chunks, int64_t src_row_bytes,
                                  Out* out) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= int64_t(rows) * chunks) return;
  const int row = int(i / chunks), c = int(i % chunks);
  constexpr int U = gg_unit_bytes(kT), S = gg_source_bytes(kT);
  uint32_t words[U / 4];
  uint8_t* d = reinterpret_cast<uint8_t*>(words);
  const uint8_t* sp = src + int64_t(ids ? ids[row] : row) * src_row_bytes + int64_t(c) * S;
  (void)S;
  gg_rearrange(kT, sp, d);
  Out* o = out + int64_t(row) * chunks * kChunk + c * kChunk;
  for (int u = 0; u < 8; u++)
#pragma unroll
    for (int t = 0; t < 4; t++) {
      const Frag f = decode<kT>(d, u, t);
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const int q0 = int(int8_t(f.w0 >> (8 * j))), q1 = int(int8_t(f.w1 >> (8 * j)));
        put(o[32 * u + 4 * t + j], f.s0 * float(q0) - f.m);
        put(o[32 * u + 16 + 4 * t + j], f.s1 * float(q1) - (kMin16<kT> ? f.m1 : f.m));
      }
    }
}

// ---------------------------------------------------------------- many-token GEMM (prefill)
//
// A CTA owns 128 rows (8 groups of 16) x 128 tokens: 8 warps, 4 along the rows (32 each: two m16 tiles) x 2 along the
// tokens (64 each: eight n8 tiles). The weights move a chunk (256 values) at a time through 2 slots of shared memory:
// the next chunk is fetched when this one starts, a whole chunk ahead. The activations move in stages of kAK values
// (128, or 64 for the widest units) through a ring of kAS: per stage 128 tokens x kAK codes (16-byte pieces
// XOR-swizzled by token so that ldmatrix is conflict-free) and their (d, S) pairs [sub-block][token] (the 2 tokens of
// a lane are one 16-byte load). When a chunk starts, the CTA decodes its rows' scales once into a table (rows g and
// g + 8 of a group side by side). Per k-step a warp decodes its 4 rows' codes (decode<kT>, as skinny), and runs them
// against its 8 token tiles, software-pipelined by pairs of tiles (the products of one pair, then the epilogue of the
// one before). A (row, token)'s arithmetic is that of skinny_gg without a K split, in K order (independent of M and of
// the tile).
// Speed (M = 2048, 400 W): 250-290 TOPS for the 4- and 5-bit types (Q6_K ~190), a quarter of the s8 peak. The
// limit is the instructions per mma: every k-step's int32 products need, per output, a conversion, the product of
// the two scales and an FMA (and another FMA for a K-quant's minimum): ~24 instructions per m16n8k32, at ~50% issue.
// (Copies alone: ~680 TOPS; the same kernel without copies: 320-370.)
constexpr int kMRows = 128, kMToks = 128;
// Tokens per CTA of the routed experts' grouped GEMM (~32 rows per expert at 1024 tokens: 64 and 32 run alike, 128
// spends most of its products on padding).
constexpr int kMoeTk = 64;
constexpr int kWM = 2;                    // warps along the tokens (4 along the rows)
constexpr int kMWarps = 4 * kWM;
template <GgType kT>
constexpr int gm_wbytes() { return 2 * kMRows * gg_unit_bytes(kT); }
constexpr int gm_abytes(int ak, int tk = kMToks) { return tk * ak + (ak / 32) * tk * 8; }
constexpr int kSmemMax = 99 * 1024;
constexpr int kScaleBytes = kMRows * 8 * 8;  // the chunk's (row, sub-block) scales: float2 each
template <GgType kT>
constexpr int gm_sbytes() { return kMin16<kT> ? 2 * kScaleBytes : kScaleBytes; }  // (Q2_K: a table of minima after)
template <GgType kT, int kTk = kMToks>
constexpr int gm_ak() { return gm_wbytes<kT>() + gm_sbytes<kT>() + 2 * gm_abytes(128, kTk) <= kSmemMax ? 128 : 64; }
template <GgType kT, int kTk = kMToks>
constexpr int gm_as() {
  return gm_wbytes<kT>() + gm_sbytes<kT>() + 3 * gm_abytes(gm_ak<kT, kTk>(), kTk) <= kSmemMax ? 3 : 2;
}
template <GgType kT, int kTk = kMToks>
constexpr int gm_smem() {
  return gm_wbytes<kT>() + gm_sbytes<kT>() + gm_as<kT, kTk>() * gm_abytes(gm_ak<kT, kTk>(), kTk);
}

__device__ __forceinline__ void cp_async8(uint32_t smem, const void* g) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" ::"r"(smem), "l"(g));
}
__device__ __forceinline__ void ldsm_x4(uint32_t* r, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
}
// 16-byte piece p of token row r in a stage of kAK codes per row.
template <int kAK>
__device__ __forceinline__ int gm_swz(int r, int p) {
  return kAK == 128 ? p ^ (r & 7) : p ^ ((r >> 1) & 3);
}

// The body of gg_many_kernel; kGrp: the routed experts' grouped GEMM (gg_moe_grouped), where blockIdx.y is an entry of
// the tile table (expert, first row, end row of its group in a, or expert -1: no tile) and the weights are expert e's;
// kSplit: K split by blockIdx.z (chunks_per_split chunks each), the partials to part[split][M][N] (gemm_gg_split).
template <GgType kT, bool kGrp, bool kSplit = false, int kTk = kMToks>
__device__ __forceinline__ void gg_many_body(const GgParams& p, const int4* tiles, int64_t wstride,
                                             const uint8_t* const* wtab = nullptr) {
  constexpr int U = gg_unit_bytes(kT);
  constexpr int kWSlot = kMRows * U;
  constexpr int kAK = gm_ak<kT, kTk>(), kAS = gm_as<kT, kTk>(), kR = kChunk / kAK, kSub = kAK / 32;
  constexpr int kAStage = gm_abytes(kAK, kTk), kCodes = kTk * kAK;
  constexpr int kWT = kTk / kWM, kNT = kWT / 8;  // a warp's tokens and n8 tiles
  static_assert(kAS - 1 <= kR, "gg_many_kernel: the weight slot is refilled a chunk ahead");
  extern __shared__ __align__(16) uint8_t smem[];
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
  const int wn = warp % 4, wm = warp / 4;
  const int group0 = blockIdx.x * (kMRows / 16);
  int m0 = blockIdx.y * kTk, M = p.M;
  const uint8_t* W = p.w;
  if constexpr (kGrp) {  // (the table is the previous kernel's output)
    pdl_trigger();
    pdl_wait();
    const int4 tl = tiles[blockIdx.y];
    if (tl.x < 0) return;
    m0 = tl.y, M = tl.z, W = wtab ? wtab[tl.x] : W + tl.x * wstride;  // (wtab: the experts' placement)
  }
  const int ctot = p.chunks, kb = p.K / kQ8Block;
  const int cb = kSplit ? blockIdx.z * p.chunks_per_split : 0;
  const int chunks = kSplit ? min(ctot - cb, p.chunks_per_split) : ctot;  // this CTA's chunks, from chunk cb
  const uint32_t sbase = uint32_t(__cvta_generic_to_shared(smem));
  const uint32_t aring = sbase + 2 * kWSlot + gm_sbytes<kT>();
  // scale table: entry ((u * 8 + group) * 8 + r % 8) * 2 + r / 8 for row r of a group: rows g and g + 8 are one
  // 16-byte load. (s, m) for the types with a scale per 32, (s0, s1) for those with one per 16.
  float2* stab = reinterpret_cast<float2*>(smem + 2 * kWSlot);
  float2* mtab = stab + kScaleBytes / 8;  // (Q2_K: (m0, m1) at the same entries)
  auto issue_w = [&](int c) {
    if (c >= chunks) return;
    const uint32_t dst = sbase + (c % 2) * kWSlot;
    for (int i = threadIdx.x; i < 8 * U; i += kMWarps * 32) {  // 8 groups x 16 U bytes
      const int gi = i / U, piece = i % U;
      if ((group0 + gi) * 16 >= p.N) continue;
      cp_async16(dst + gi * 16 * U + 16 * piece, W + (int64_t(group0 + gi) * ctot + cb + c) * 16 * U + 16 * piece);
    }
  };
  auto issue_a = [&](int h) {
    if (h >= chunks * kR) return;
    const int64_t k0 = (int64_t(cb) * kR + h) * kAK;
    const uint32_t dst = aring + (h % kAS) * kAStage;
    for (int i = threadIdx.x; i < kTk * (kAK / 16); i += kMWarps * 32) {
      const int r = i / (kAK / 16), piece = i % (kAK / 16);
      const int tok = min(m0 + r, M - 1);  // (rows past M: copies of the last token, outputs discarded)
      cp_async16(dst + r * kAK + 16 * gm_swz<kAK>(r, piece),
                 reinterpret_cast<const uint8_t*>(p.a) + int64_t(tok) * p.K + k0 + 16 * piece);
    }
    for (int i = threadIdx.x; i < kTk * kSub; i += kMWarps * 32) {
      const int r = i / kSub, j = i % kSub;
      const int tok = min(m0 + r, M - 1);
      cp_async8(dst + kCodes + (j * kTk + r) * 8, p.ds + int64_t(tok) * kb + k0 / 32 + j);
    }
  };

  issue_w(0);
  if constexpr (!kGrp) {
    pdl_trigger();
    pdl_wait();
  }
  issue_a(0);
  cp_async_commit();
#pragma unroll
  for (int i = 1; i < kAS - 1; i++) {
    issue_a(i);
    cp_async_commit();
  }

  float acc[2][kNT][4];
#pragma unroll
  for (int mt = 0; mt < 2; mt++)
#pragma unroll
    for (int nt = 0; nt < kNT; nt++) acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.f;

  const int H = chunks * kR;
  for (int h = 0; h < H; h++) {
    cp_async_wait<kAS - 2>();
    __syncthreads();
    if (h % kR == 0) issue_w(h / kR + 1);
    issue_a(h + kAS - 1);
    cp_async_commit();
    const uint8_t* wt = smem + ((h / kR) % 2) * kWSlot + (2 * wn) * 16 * U;
    const uint32_t ast = aring + (h % kAS) * kAStage;
    const uint8_t* dsp = smem + 2 * kWSlot + gm_sbytes<kT>() + (h % kAS) * kAStage + kCodes;
    if (h % kR == 0) {  // the chunk's scales (every thread is past the previous chunk)
      const uint8_t* wc = smem + ((h / kR) % 2) * kWSlot;
      for (int i = threadIdx.x; i < kMRows * 8; i += kMWarps * 32) {
        const int u = i / kMRows, r = i % kMRows;
        const Frag f = decode<kT>(wc + r * U, u, 0);
        const int e = ((u * 8 + r / 16) * 8 + r % 8) * 2 + (r % 16) / 8;
        stab[e] = make_float2(f.s0, kPer16<kT> ? f.s1 : f.m);
        if constexpr (kMin16<kT>) mtab[e] = make_float2(f.m, f.m1);
      }
      __syncthreads();
    }
#pragma unroll
    for (int u = 0; u < kSub; u++) {
      const int ug = (h % kR) * kSub + u;  // sub-block within the chunk
      Frag f[2][2];
#pragma unroll
      for (int mt = 0; mt < 2; mt++) {
        f[mt][0] = decode<kT>(wt + mt * 16 * U + g * U, ug, t);
        f[mt][1] = decode<kT>(wt + mt * 16 * U + (g + 8) * U, ug, t);
        const float4 sc = *reinterpret_cast<const float4*>(stab + ((ug * 8 + 2 * wn + mt) * 8 + g) * 2);
        f[mt][0].s0 = sc.x, f[mt][1].s0 = sc.z;
        if constexpr (kPer16<kT>) f[mt][0].s1 = sc.y, f[mt][1].s1 = sc.w;
        else f[mt][0].m = sc.y, f[mt][1].m = sc.w;
        if constexpr (kMin16<kT>) {
          const float4 mc = *reinterpret_cast<const float4*>(mtab + ((ug * 8 + 2 * wn + mt) * 8 + g) * 2);
          f[mt][0].m = mc.x, f[mt][0].m1 = mc.y, f[mt][1].m = mc.z, f[mt][1].m1 = mc.w;
        }
      }
      // Software-pipelined over the step's n8 pairs: the products of pair np, then the epilogue of pair np - 1
      // (the tensor pipe and the FMA pipe overlap, and no epilogue waits on its mma).
      int ci[2][2][2][4], ch[2][2][2][4];  // [buffer][mt][q]; ch: the second 16 of the types with a scale per 16
      int cs[2][2][4];                     // [buffer][q]: Q2_K's code sums (mma_sums16)
#pragma unroll
      for (int np = 0; np <= kNT / 2; np++) {
        if (np < kNT / 2) {
          uint32_t b[4];  // n8 tile 2 np: b[0], b[1]; 2 np + 1: b[2], b[3]
          const int mi = lane / 8, r = wm * kWT + (2 * np + mi / 2) * 8 + lane % 8;
          ldsm_x4(b, ast + r * kAK + 16 * gm_swz<kAK>(r, 2 * u + mi % 2));
#pragma unroll
          for (int q = 0; q < 2; q++) {
            if constexpr (kMin16<kT>) {
              const uint32_t bb[2] = {b[2 * q], b[2 * q + 1]};
              mma_sums16(cs[np % 2][q], bb);
            }
#pragma unroll
            for (int mt = 0; mt < 2; mt++) {
              if constexpr (kPer16<kT>) {
                mma_s8_k16(ci[np % 2][mt][q], f[mt][0].w0, f[mt][1].w0, b[2 * q]);
                mma_s8_k16(ch[np % 2][mt][q], f[mt][0].w1, f[mt][1].w1, b[2 * q + 1]);
              } else {
                const uint32_t a[4] = {f[mt][0].w0, f[mt][1].w0, f[mt][0].w1, f[mt][1].w1};
                const uint32_t bb[2] = {b[2 * q], b[2 * q + 1]};
                mma_s8_k32(ci[np % 2][mt][q], a, bb);
              }
            }
          }
        }
        if (np == 0) continue;
        const int pp = np - 1;
#pragma unroll
        for (int q = 0; q < 2; q++) {
          const int nt = 2 * pp + q;
          const float4 dd = *reinterpret_cast<const float4*>(dsp + (u * kTk + wm * kWT + nt * 8 + 2 * t) * 8);
          const float2 da = make_float2(dd.x, dd.y), db = make_float2(dd.z, dd.w);
#pragma unroll
          for (int mt = 0; mt < 2; mt++) {
            const Frag& f0 = f[mt][0];
            const Frag& f1 = f[mt][1];
            float* a4 = acc[mt][nt];
            const int* c = ci[pp % 2][mt][q];
            if constexpr (kPer16<kT>) {
              const int* hi = ch[pp % 2][mt][q];
              a4[0] = fmaf(f0.s1 * da.x, float(hi[0]), fmaf(f0.s0 * da.x, float(c[0]), a4[0]));
              a4[1] = fmaf(f0.s1 * db.x, float(hi[1]), fmaf(f0.s0 * db.x, float(c[1]), a4[1]));
              a4[2] = fmaf(f1.s1 * da.x, float(hi[2]), fmaf(f1.s0 * da.x, float(c[2]), a4[2]));
              a4[3] = fmaf(f1.s1 * db.x, float(hi[3]), fmaf(f1.s0 * db.x, float(c[3]), a4[3]));
              if constexpr (kMin16<kT>) {
                const int* sm = cs[pp % 2][q];
                a4[0] = fmaf(-f0.m1 * da.x, float(sm[2]), fmaf(-f0.m * da.x, float(sm[0]), a4[0]));
                a4[1] = fmaf(-f0.m1 * db.x, float(sm[3]), fmaf(-f0.m * db.x, float(sm[1]), a4[1]));
                a4[2] = fmaf(-f1.m1 * da.x, float(sm[2]), fmaf(-f1.m * da.x, float(sm[0]), a4[2]));
                a4[3] = fmaf(-f1.m1 * db.x, float(sm[3]), fmaf(-f1.m * db.x, float(sm[1]), a4[3]));
              }
            } else {
              a4[0] = fmaf(f0.s0 * da.x, float(c[0]), a4[0]);
              a4[1] = fmaf(f0.s0 * db.x, float(c[1]), a4[1]);
              a4[2] = fmaf(f1.s0 * da.x, float(c[2]), a4[2]);
              a4[3] = fmaf(f1.s0 * db.x, float(c[3]), a4[3]);
              if constexpr (kHasMin<kT>) {
                a4[0] = fmaf(-f0.m, da.y, a4[0]);
                a4[1] = fmaf(-f0.m, db.y, a4[1]);
                a4[2] = fmaf(-f1.m, da.y, a4[2]);
                a4[3] = fmaf(-f1.m, db.y, a4[3]);
              }
            }
          }
        }
      }
    }
  }
  cp_async_wait<0>();
#pragma unroll
  for (int mt = 0; mt < 2; mt++)
#pragma unroll
    for (int nt = 0; nt < kNT; nt++)
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const int row = (group0 + 2 * wn + mt) * 16 + g + 8 * (j / 2);
        const int tok = m0 + wm * kWT + nt * 8 + 2 * t + j % 2;
        if (row >= p.N || tok >= M) continue;
        const int64_t i = int64_t(tok) * p.N + row;
        float v = acc[mt][nt][j];
        if constexpr (kSplit) {
          p.part[int64_t(blockIdx.z) * M * p.N + i] = v;
        } else {
          if (p.c) v = fmaf(p.beta, p.c[i], v);
          p.d[i] = v;
        }
      }
}

template <GgType kT>
__global__ void __launch_bounds__(kMWarps * 32, 1) gg_many_kernel(GgParams p) {
  gg_many_body<kT, false>(p, nullptr, 0);
}
template <GgType kT>
__global__ void __launch_bounds__(kMWarps * 32, 1) gg_many_grouped_kernel(GgParams p, const int4* tiles,
                                                                          int64_t wstride, const uint8_t* const* wtab) {
  gg_many_body<kT, true, false, kMoeTk>(p, tiles, wstride, wtab);
}

template <GgType kT>
__global__ void __launch_bounds__(kMWarps * 32, 1) gg_many_split_kernel(GgParams p) {
  gg_many_body<kT, false, true>(p, nullptr, 0);
}

template <GgType kT>
void launch_many_split(const GgParams& p, cudaStream_t s) {
  constexpr int smem = gm_smem<kT>();
  static const bool set = [] {
    Q27_CUDA(cudaFuncSetAttribute(gg_many_split_kernel<kT>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    return true;
  }();
  (void)set;
  const dim3 grid(unsigned((p.N + kMRows - 1) / kMRows), unsigned((p.M + kMToks - 1) / kMToks), unsigned(p.splits));
  launch_pdl(gg_many_split_kernel<kT>, grid, dim3(kMWarps * 32), smem, s, p);
}

template <GgType kT>
void launch_many_grouped(const GgParams& p, const int4* tiles, int max_tiles, int64_t wstride,
                         const uint8_t* const* wtab, cudaStream_t s) {
  constexpr int smem = gm_smem<kT, kMoeTk>();
  static const bool set = [] {
    Q27_CUDA(cudaFuncSetAttribute(gg_many_grouped_kernel<kT>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    return true;
  }();
  (void)set;
  const dim3 grid(unsigned((p.N + kMRows - 1) / kMRows), unsigned(max_tiles));
  launch_pdl(gg_many_grouped_kernel<kT>, grid, dim3(kMWarps * 32), smem, s, p, tiles, wstride, wtab);
}

template <GgType kT>
void launch_many(const GgParams& p, cudaStream_t s) {
  constexpr int smem = gm_smem<kT>();
  static_assert(smem <= kSmemMax, "gg_many_kernel: shared memory");
  static const bool set = [] {
    Q27_CUDA(cudaFuncSetAttribute(gg_many_kernel<kT>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    return true;
  }();
  (void)set;
  const dim3 grid(unsigned((p.N + kMRows - 1) / kMRows), unsigned((p.M + kMToks - 1) / kMToks));
  launch_pdl(gg_many_kernel<kT>, grid, dim3(kMWarps * 32), smem, s, p);
}

// ---------------------------------------------------------------- routed experts, few tokens (MoE decode)
//
// The experts of an assignment (token, slot) are read on the device (eids), so the launch does not depend on the
// routing (no host round trip; capturable in a CUDA Graph). A warp owns 32 rows of one assignment's expert (a lane per
// row, as gg_vec_kernel), over the whole K (no split); its lane reads its row's units straight from global memory (16
// lanes: one tile, contiguous) and the token's q8_1 codes as broadcasts. The fp32 updates per sub-block are
// gg_vec_kernel's.
struct GgMoeParams {
  int A;                        // assignments
  int K, rows, topk;            // input width, rows per expert (gate / up: I; down: N), assignments per token
  const int8_t* a;              // gate / up: the tokens [T][K]; down: the assignments' rows [A][K]
  const float2* ds;
  const int32_t* eids;          // [A]: the expert of assignment a (token a / topk)
  const uint8_t *w0, *w1;       // tiled experts [E * rows][K] (gate, up; down: w0 only)
  int64_t ebytes;               // bytes per expert
  const uint8_t* const* t0;     // (or null) expert e's tiled matrix at t0[e] (t1[e]): VRAM or mapped host memory
  const uint8_t* const* t1;
  int8_t* hq;                   // gate / up: silu(gate) * up as q8_1 [A][rows]
  float2* hds;
  float* y;                     // down: [A][rows]
  const int4* tiles;            // grouped vec: [max_tiles] {expert, m0, m1, 0}
  const int32_t* map;           // grouped vec gate / up: [A] token index per grouped row
  int early;                    // gate / up: trigger after the wait; down: eids and the first weights before the wait
};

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

// A warp's 32 rows (two tiles of 16) of the kN matrices at base[j] (tile of chunk c at + c * 16 U; the second tile
// chunks * 16 U after the first) for chunk c: copied (cp.async, contiguous 16-byte pieces) into the warp's slot of
// shared memory, one commit group.
template <GgType kT, int kN>
__device__ __forceinline__ void moe_issue(const uint8_t* const (&base)[kN], int chunks, int c, uint32_t slot) {
  constexpr int U = gg_unit_bytes(kT);
  const int lane = threadIdx.x % 32;
#pragma unroll
  for (int j = 0; j < kN; j++) {
    const uint8_t* t0 = base[j] + int64_t(c) * 16 * U;
    const uint8_t* t1 = t0 + int64_t(chunks) * 16 * U;
    for (int i = lane; i < 2 * U; i += 32)  // 2 tiles of U 16-byte pieces
      cp_async16(slot + j * 32 * U + 16 * i, (i < U ? t0 : t1 - 16 * U) + 16 * i);
  }
  cp_async_commit();
}

// One item's dots of a warp: chunks c = c0, c0 + step, ... (< chunks), chunk c0's tiles already issued into the slot
// (later_group: a commit group was issued after them). Each lane reads its row's unit into registers
// (gg_vec_kernel's pattern); once the slot is read, the following chunk is issued into it, after the last one
// next() (the next item's first chunk), so the copies run under the decoding.
template <GgType kT, int kN, class Next>
__device__ __forceinline__ void moe_row_dots(const uint8_t* const (&base)[kN], int chunks, uint32_t slot,
                                             const uint8_t* slot_p, const int8_t* x, const float2* ds, int c0,
                                             int step, bool later_group, Next next, float (&acc)[kN]) {
  constexpr int U = gg_unit_bytes(kT);
  const int lane = threadIdx.x % 32;
  const uint8_t* mine = slot_p + (lane / 16) * 16 * U + (lane % 16) * U;
  for (int c = c0; c < chunks; c += step) {
    if (c == c0 && later_group)
      cp_async_wait<1>();
    else
      cp_async_wait<0>();
    __syncwarp();
    uint32_t w[kN][U / 4];
#pragma unroll
    for (int j = 0; j < kN; j++) lds_unit<kT>(w[j], mine + j * 32 * U);
    __syncwarp();  // (the slot is read)
    if (c + step < chunks)
      moe_issue<kT, kN>(base, chunks, c + step, slot);
    else
      next();
#pragma unroll
    for (int u = 0; u < kChunk / 32; u++) {
      const float2 da = ds[c * 8 + u];
      const int8_t* xs = x + c * kChunk + 32 * u;
#pragma unroll
      for (int j = 0; j < kN; j++) acc[j] = vec_sub<kT>(decode_row<kT>(w[j], u), xs, da, acc[j]);
    }
  }
}

// A CTA of kMoeWarps warps: kMoeWarps / ks row blocks of 32 rows, each split over ks warps along K (ks = the
// chunks, at most kMoeWarps: a power of 2); the ks partials are summed in warp order through shared memory. A CTA
// takes the assignments blockIdx.y, + gridDim.y, ... one after the other: the next assignment's activation row
// (double-buffered in shared memory) and first chunks are copied while the current one is decoded. Dynamic shared
// memory: the warps' tile slots (kN * 32 U bytes each), then the two activation rows. An (assignment, row)'s
// arithmetic does not depend on the grid.
// kMoeOwnMax: assignments up to which a CTA takes one (gg_moe_gate_up_kernel / gg_moe_down_kernel: about 1% faster
// for a single sequence's verify in the engine), above it gg_moe_kernel.
constexpr int kMoeWarps = 8, kMoeMaxK = 4096, kMoeOwnMax = 64;
__host__ __device__ constexpr int moe_ks(int chunks) {
  return chunks >= 8 ? 8 : chunks >= 4 ? 4 : chunks >= 2 ? 2 : 1;
}
// The CTA's copy of an activation row in shared memory: x [K] int8, then ds [K / 32] (K + K / 4 bytes).
constexpr int moe_act_bytes(int K) { return K + K / 4; }
// The activation row (x [K] int8, ds [K / 32]) into m by cp.async, one commit group (every thread).
__device__ __forceinline__ void moe_stage(uint8_t* m, const int8_t* x, const float2* ds, int K) {
  const uint32_t sx = uint32_t(__cvta_generic_to_shared(m)), sd = sx + K;
  for (int i = threadIdx.x; i < K / 16; i += blockDim.x) cp_async16(sx + 16 * i, reinterpret_cast<const uint8_t*>(x) + 16 * i);
  for (int i = threadIdx.x; i < K / 64; i += blockDim.x) cp_async16(sd + 16 * i, reinterpret_cast<const uint8_t*>(ds) + 16 * i);
  cp_async_commit();
}

// kGateUp: grid (rows / 32 / (kMoeWarps / ks), CTAs over the assignments): gate and up of 32 rows, then
// silu(gate) * up quantized to q8_1 (the 32 rows are one q8_1 block; quant_q8_1_16's arithmetic). Else (down):
// y[a] = expert(a) . hq[a].
template <GgType kT, bool kGateUp>
__global__ void __launch_bounds__(kMoeWarps * 32) gg_moe_kernel(GgMoeParams p) {
  constexpr int U = gg_unit_bytes(kT), kN = kGateUp ? 2 : 1;
  __shared__ float red[kMoeWarps][kN][32];
  extern __shared__ __align__(16) uint8_t smem[];
  pdl_trigger();
  pdl_wait();
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, nw = blockDim.x / 32, chunks = p.K / kChunk;
  const int ks = min(moe_ks(chunks), nw), k = blockIdx.x * (nw / ks) + warp / ks, kw = warp % ks;
  const bool live = 32 * k < p.rows && kw < chunks;
  uint8_t* slot_p = smem + warp * kN * 32 * U;
  uint8_t* const act[2] = {smem + nw * kN * 32 * U, smem + nw * kN * 32 * U + moe_act_bytes(p.K)};
  const uint32_t slot = uint32_t(__cvta_generic_to_shared(slot_p));
  auto bases = [&](int a, const uint8_t* (&b)[kN]) {
    const int e = p.eids[a];
    const int64_t off = int64_t(2 * k) * chunks * 16 * U;
    if (p.t0) {
      b[0] = p.t0[e] + off;
      if constexpr (kGateUp) b[kN - 1] = p.t1[e] + off;
    } else {
      b[0] = p.w0 + int64_t(e) * p.ebytes + off;
      if constexpr (kGateUp) b[kN - 1] = p.w1 + int64_t(e) * p.ebytes + off;
    }
  };
  auto stage = [&](int a, uint8_t* m) {
    const int64_t r = kGateUp ? a / p.topk : a;  // (gate / up: the token's row; down: the assignment's)
    moe_stage(m, p.a + r * p.K, p.ds + r * (p.K / kQ8Block), p.K);
  };
  int a = blockIdx.y;
  if (a >= p.A) return;
  if (live) {
    const uint8_t* b[kN];
    bases(a, b);
    moe_issue<kT, kN>(b, chunks, kw, slot);
  }
  stage(a, act[0]);
  cp_async_wait<0>();
  __syncthreads();
  for (int i = 0; a < p.A; i++) {
    const int an = a + gridDim.y;
    const int8_t* mx = reinterpret_cast<const int8_t*>(act[i & 1]);
    const float2* mds = reinterpret_cast<const float2*>(act[i & 1] + p.K);
    if (an < p.A) stage(an, act[(i + 1) & 1]);
    bool pre = false;
    float acc[kN] = {};
    if (live) {
      const uint8_t* b[kN];
      bases(a, b);
      moe_row_dots<kT, kN>(b, chunks, slot, slot_p, mx, mds, kw, ks, an < p.A, [&] {
        if (an >= p.A) return;
        const uint8_t* bn[kN];
        bases(an, bn);
        moe_issue<kT, kN>(bn, chunks, kw, slot);
        pre = true;
      }, acc);
    }
#pragma unroll
    for (int j = 0; j < kN; j++) red[warp][j][lane] = acc[j];
    __syncthreads();
    if (live && !kw) {
      if constexpr (kGateUp) {
        float g = 0.f, u = 0.f;
        for (int j = 0; j < ks; j++) g += red[warp + j][0][lane], u += red[warp + j][1][lane];
        const float v = g / (1.f + expf(-g)) * u;
        float am = fabsf(v);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
        const float d = am / 127.f;
        const int c = am == 0.f ? 0 : int(roundf(v / d));
        int sum = c;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        p.hq[int64_t(a) * p.rows + 32 * k + lane] = int8_t(c);
        if (lane == 0) {
          const float d16 = __half2float(__float2half_rn(d));
          p.hds[int64_t(a) * (p.rows / kQ8Block) + k] = make_float2(d16, d16 * float(sum));
        }
      } else {
        float y = 0.f;
        for (int j = 0; j < ks; j++) y += red[warp + j][0][lane];
        p.y[int64_t(a) * p.rows + 32 * k + lane] = y;
      }
    }
    // the next activation row in (the next first chunks may stay in flight), red read
    if (pre)
      cp_async_wait<1>();
    else
      cp_async_wait<0>();
    __syncthreads();
    a = an;
  }
}

// CTAs of up to kMoeWarps warps (fewer when the tile slots, slot bytes per warp, do not fit in 99 KiB beside a
// 5 KiB activation row and the partials: the warps, so the K split, as before the CTAs took several assignments),
// rows / 32 row blocks; one wave of CTAs, each over several assignments (more than kMoeOwnMax: batched steps).
template <class K>
void moe_launch(K kernel, int slot, int A, int rows, int chunks, cudaStream_t s, const GgMoeParams& p) {
  constexpr int kMax = 99 * 1024, kRed = kMoeWarps * 2 * 32 * 4;
  constexpr int kSlots = kMax - (kMoeMaxK + kMoeMaxK / 4) - kRed;  // (the warps' rule)
  static thread_local std::vector<std::pair<const void*, int>> set;  // kernels: their CTAs per SM
  auto it = std::find_if(set.begin(), set.end(), [&](auto& e) { return e.first == reinterpret_cast<const void*>(kernel); });
  int nw = kMoeWarps;
  while (nw > 1 && nw * slot > kSlots) nw /= 2;
  const int dyn = nw * slot + 2 * moe_act_bytes(p.K);
  Q27_CHECK(dyn + kRed <= kMax, "gg_moe: shared memory");
  if (it == set.end()) {
    Q27_CUDA(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kMax - kRed));
    const int sms = device_sms();
    int occ = 0;
    Q27_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kernel, nw * 32, dyn));
    set.emplace_back(reinterpret_cast<const void*>(kernel), sms * std::max(occ, 1));
    it = set.end() - 1;
  }
  const int ks = std::min(moe_ks(chunks), nw), per = nw / ks;
  Q27_CHECK((rows / 32) % per == 0, "gg_moe: rows");
  const int bx = rows / 32 / per;
  const int by = std::clamp(it->second / bx, 1, A);
  launch_pdl(kernel, dim3(unsigned(bx), unsigned(by)), dim3(nw * 32), size_t(dyn), s, p);
}

// (A CTA per assignment) a warp's 32 rows (two tiles of 16) of the kN matrices at base[j] (tile of chunk c at + c * 16 U; the second tile
// chunks * 16 U after the first), for the chunks c = c0, c0 + step, ... (< chunks): the tiles are copied
// (cp.async, contiguous 16-byte pieces) into the warp's slot of shared memory, then each lane reads its row's unit
// (gg_vec_kernel's pattern). The first chunk's copies are issued before stage() (the CTA's activation row).
template <GgType kT, int kN, class Stage>
__device__ __forceinline__ void moe_row_dots_one(const uint8_t* const (&base)[kN], int chunks, uint32_t slot,
                                             const uint8_t* slot_p, const int8_t* x, const float2* ds, int c0,
                                             int step, bool live, Stage stage, float (&acc)[kN]) {
  constexpr int U = gg_unit_bytes(kT);
  const int lane = threadIdx.x % 32;
  auto issue = [&](int c) {
#pragma unroll
    for (int j = 0; j < kN; j++) {
      const uint8_t* t0 = base[j] + int64_t(c) * 16 * U;
      const uint8_t* t1 = t0 + int64_t(chunks) * 16 * U;
      for (int i = lane; i < 2 * U; i += 32)  // 2 tiles of U 16-byte pieces
        cp_async16(slot + j * 32 * U + 16 * i, (i < U ? t0 : t1 - 16 * U) + 16 * i);
    }
    cp_async_commit();
  };
  if (live && c0 < chunks) issue(c0);
  stage();
  if (!live) return;
  const uint8_t* mine = slot_p + (lane / 16) * 16 * U + (lane % 16) * U;
  for (int c = c0; c < chunks; c += step) {
    if (c != c0) {
      __syncwarp();  // (the slot is read)
      issue(c);
    }
    cp_async_wait<0>();
    __syncwarp();
    uint32_t w[kN][U / 4];
#pragma unroll
    for (int j = 0; j < kN; j++) lds_unit<kT>(w[j], mine + j * 32 * U);
#pragma unroll
    for (int u = 0; u < kChunk / 32; u++) {
      const float2 da = ds[c * 8 + u];
      const int8_t* xs = x + c * kChunk + 32 * u;
#pragma unroll
      for (int j = 0; j < kN; j++) acc[j] = vec_sub<kT>(decode_row<kT>(w[j], u), xs, da, acc[j]);
    }
  }
}

// A CTA per assignment (up to kMoeOwnMax assignments: a single sequence's verify and decode), the same arithmetic as
// gg_moe_kernel: kMoeWarps / ks row blocks of 32 rows, each split over ks warps along K, the ks partials summed in
// warp order. The CTA's activation row is staged in shared memory; dynamic shared memory: the warps' tile slots
// (kN * 32 U bytes each).
struct MoeAct {
  __align__(16) int8_t x[kMoeMaxK];
  float2 ds[kMoeMaxK / kQ8Block];
};
__device__ __forceinline__ void moe_stage_one(MoeAct& m, const int8_t* x, const float2* ds, int K) {
  for (int i = threadIdx.x; i < K / 16; i += blockDim.x)
    reinterpret_cast<uint4*>(m.x)[i] = reinterpret_cast<const uint4*>(x)[i];
  for (int i = threadIdx.x; i < K / kQ8Block; i += blockDim.x) m.ds[i] = ds[i];
  __syncthreads();
}

// Grid (rows / 32 / (kMoeWarps / ks), A): gate and up of 32 rows, then silu(gate) * up quantized to q8_1 (the 32
// rows are one q8_1 block; quant_q8_1_16's arithmetic).
template <GgType kT>
__global__ void __launch_bounds__(kMoeWarps * 32) gg_moe_gate_up_kernel(GgMoeParams p) {
  constexpr int U = gg_unit_bytes(kT);
  __shared__ float red[kMoeWarps][2][32];
  __shared__ MoeAct act;
  extern __shared__ __align__(16) uint8_t smem[];
  // (early: the trigger after the wait, so that down, launched at the trigger, finds eids final: written by a kernel
  // that completed before this wait returned)
  if (!p.early) pdl_trigger();
  pdl_wait();
  if (p.early) pdl_trigger();
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, nw = blockDim.x / 32, chunks = p.K / kChunk;
  const int ks = min(moe_ks(chunks), nw), a = blockIdx.y, k = blockIdx.x * (nw / ks) + warp / ks, kw = warp % ks;
  const bool live = 32 * k < p.rows;
  const int tok = a / p.topk, e = p.eids[a];
  float acc[2] = {0.f, 0.f};
  const int64_t off = int64_t(2 * k) * chunks * 16 * U;
  const uint8_t* const base[2] = {p.t0 ? p.t0[e] + off : p.w0 + int64_t(e) * p.ebytes + off,
                                  p.t0 ? p.t1[e] + off : p.w1 + int64_t(e) * p.ebytes + off};
  uint8_t* slot = smem + warp * 2 * 32 * U;
  moe_row_dots_one<kT, 2>(base, chunks, uint32_t(__cvta_generic_to_shared(slot)), slot, act.x, act.ds, kw, ks, live, [&] {
    moe_stage_one(act, p.a + int64_t(tok) * p.K, p.ds + int64_t(tok) * (p.K / kQ8Block), p.K);
  }, acc);
  red[warp][0][lane] = acc[0], red[warp][1][lane] = acc[1];
  __syncthreads();
  if (!live || kw) return;
  float g = 0.f, u = 0.f;
  for (int j = 0; j < ks; j++) g += red[warp + j][0][lane], u += red[warp + j][1][lane];
  const float v = g / (1.f + expf(-g)) * u;
  float am = fabsf(v);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
  const float d = am / 127.f;
  const int c = am == 0.f ? 0 : int(roundf(v / d));
  int sum = c;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
  p.hq[int64_t(a) * p.rows + 32 * k + lane] = int8_t(c);
  if (lane == 0) {
    const float d16 = __half2float(__float2half_rn(d));
    p.hds[int64_t(a) * (p.rows / kQ8Block) + k] = make_float2(d16, d16 * float(sum));
  }
}

// Grid (rows / 32 / (kMoeWarps / ks), A): y[a] = expert(a) . hq[a].
template <GgType kT>
__global__ void __launch_bounds__(kMoeWarps * 32) gg_moe_down_kernel(GgMoeParams p) {
  constexpr int U = gg_unit_bytes(kT);
  __shared__ float red[kMoeWarps][32];
  __shared__ MoeAct act;
  extern __shared__ __align__(16) uint8_t smem[];
  pdl_trigger();
  // (early: the expert read and its first chunk's copies issued before the wait, while gate / up runs; eids is
  // final since gate / up, an early one, triggers after its wait)
  if (!p.early) pdl_wait();
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, nw = blockDim.x / 32, chunks = p.K / kChunk;
  const int ks = min(moe_ks(chunks), nw), a = blockIdx.y, k = blockIdx.x * (nw / ks) + warp / ks, kw = warp % ks;
  const bool live = 32 * k < p.rows;
  const int e = p.early ? __ldcg(p.eids + a) : p.eids[a];
  float acc[1] = {0.f};
  const int64_t off = int64_t(2 * k) * chunks * 16 * U;
  const uint8_t* const base[1] = {p.t0 ? p.t0[e] + off : p.w0 + int64_t(e) * p.ebytes + off};
  uint8_t* slot = smem + warp * 32 * U;
  moe_row_dots_one<kT, 1>(base, chunks, uint32_t(__cvta_generic_to_shared(slot)), slot, act.x, act.ds, kw, ks, live, [&] {
    if (p.early) pdl_wait();
    moe_stage_one(act, p.a + int64_t(a) * p.K, p.ds + int64_t(a) * (p.K / kQ8Block), p.K);
  }, acc);
  red[warp][lane] = acc[0];
  __syncthreads();
  if (!live || kw) return;
  float y = 0.f;
  for (int j = 0; j < ks; j++) y += red[warp + j][lane];
  p.y[int64_t(a) * p.rows + 32 * k + lane] = y;
}

// One token's experts (A <= 8 assignments, a = the expert slot): gg_moe_down_kernel's per-row arithmetic in a grid
// (A, row groups), the A CTAs of a row group one cluster; each CTA keeps its rows' outputs in shared memory, then
// rank r sums a 1 / A slice of the rows over the cluster in assignment order (y = sum_a w[a] y_a: the expert sum of
// combine_rms_quant_kernel, the same order and operations) and writes it to ysum.
template <GgType kT>
__global__ void __launch_bounds__(kMoeWarps * 32) gg_moe_down_sum_kernel(GgMoeParams p, const float* ew, float* ysum) {
  namespace cg = cooperative_groups;
  constexpr int U = gg_unit_bytes(kT);
  __shared__ float red[kMoeWarps][32];
  __shared__ float out[kMoeWarps * 32];
  __shared__ MoeAct act;
  extern __shared__ __align__(16) uint8_t smem[];
  pdl_trigger();
  if (!p.early) pdl_wait();
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, nw = blockDim.x / 32, chunks = p.K / kChunk;
  const int ks = min(moe_ks(chunks), nw), per = nw / ks, a = blockIdx.x, k = blockIdx.y * per + warp / ks,
            kw = warp % ks;
  const int e = p.early ? __ldcg(p.eids + a) : p.eids[a];
  float acc[1] = {0.f};
  const int64_t off = int64_t(2 * k) * chunks * 16 * U;
  const uint8_t* const base[1] = {p.t0 ? p.t0[e] + off : p.w0 + int64_t(e) * p.ebytes + off};
  uint8_t* slot = smem + warp * 32 * U;
  moe_row_dots_one<kT, 1>(base, chunks, uint32_t(__cvta_generic_to_shared(slot)), slot, act.x, act.ds, kw, ks, true, [&] {
    if (p.early) pdl_wait();
    moe_stage_one(act, p.a + int64_t(a) * p.K, p.ds + int64_t(a) * (p.K / kQ8Block), p.K);
  }, acc);
  red[warp][lane] = acc[0];
  __syncthreads();
  if (!kw) {
    float y = 0.f;
    for (int j = 0; j < ks; j++) y += red[warp + j][lane];
    out[(warp / ks) * 32 + lane] = y;
  }
  cg::cluster_group cluster = cg::this_cluster();
  cluster.sync();
  const int R = per * 32, A = gridDim.x, n = R / A;
  if (threadIdx.x < n) {
    const int i = a * n + threadIdx.x;
    float v = 0.f;
    for (int j = 0; j < A; j++) {
      const float we = ew[j];
      v += we * cluster.map_shared_rank(out, j)[i];
    }
    ysum[int64_t(blockIdx.y) * R + i] = v;
  }
  cluster.sync();  // (the others still read this CTA's rows)
}

// CTAs of up to kMoeWarps warps (fewer when the tile slots, slot bytes per warp, do not fit), rows / 32 row blocks.
template <class K>
void moe_launch_one(K kernel, int slot, int A, int rows, int chunks, cudaStream_t s, const GgMoeParams& p) {
  constexpr int kDyn = 99 * 1024 - int(sizeof(MoeAct)) - kMoeWarps * 2 * 32 * 4;
  static thread_local std::vector<const void*> set;  // (kernels whose shared memory limit was raised)
  if (std::find(set.begin(), set.end(), reinterpret_cast<const void*>(kernel)) == set.end()) {
    Q27_CUDA(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kDyn));
    set.push_back(reinterpret_cast<const void*>(kernel));
  }
  int nw = kMoeWarps;
  while (nw > 1 && nw * slot > kDyn) nw /= 2;
  const int ks = std::min(moe_ks(chunks), nw), per = nw / ks;
  Q27_CHECK((rows / 32) % per == 0, "gg_moe: rows");
  launch_pdl(kernel, dim3(unsigned(rows / 32 / per), unsigned(A)), dim3(nw * 32), size_t(nw * slot), s, p);
}

template <GgType kT>
__device__ __forceinline__ void moe_issue_one(const uint8_t* base, int chunks, int c, uint32_t slot) {
  constexpr int U = gg_unit_bytes(kT);
  const int lane = threadIdx.x % 32;
  const uint8_t* t0 = base + int64_t(c) * 16 * U;
  const uint8_t* t1 = t0 + int64_t(chunks) * 16 * U;
  for (int i = lane; i < 2 * U; i += 32)
    cp_async16(slot + 16 * i, (i < U ? t0 : t1 - 16 * U) + 16 * i);
  cp_async_commit();
}

// One expert for every token (Qwen4's shared expert), more than a few of them: gg_moe_gate_up's and gg_moe_down's
// arithmetic (the K split over ks partial sums, added in order) on tensor cores. A CTA takes 32 rows (gate / up, two
// warps each) or 64 (down) and 16 tokens, their activations staged once and a warp's 16-row tiles streamed through two
// slots. Few CTAs that do not fill their SMs: the router and the routing kernels run beside them.
constexpr int kOneToks = 16, kOneWarps = 4;
template <GgType kT, bool kGateUp>
__global__ void __launch_bounds__(kOneWarps * 32) gg_expert_one_kernel(GgMoeParams p, int ks) {
  constexpr int U = gg_unit_bytes(kT), kTile = 16 * U, kDs = kHasMin<kT> ? 2 : 1;
  extern __shared__ __align__(16) uint8_t smem[];
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, t = lane % 4, threads = blockDim.x;
  const int chunks = p.K / kChunk, per = chunks / ks, arow = p.K + 16, kb = p.K / kQ8Block;
  const int group = kGateUp ? blockIdx.x * 2 + warp % 2 : blockIdx.x * kOneWarps + warp;
  const int t0 = blockIdx.y * kOneToks, n = min(p.A - t0, kOneToks);
  const uint8_t* src = (kGateUp && warp >= 2 ? p.w1 : p.w0) + int64_t(group) * chunks * kTile;
  float* dsc = reinterpret_cast<float*>(smem + kOneToks * arow);  // [K / 32][16] d, then the sums
  uint8_t* ring = smem + kOneToks * (arow + kb * 4 * kDs) + warp * 2 * kTile;
  const uint32_t ringa = uint32_t(__cvta_generic_to_shared(ring));
  auto chunk = [&](int s) { return s % per * ks + s / per; };  // (a partial sum's chunks, one partial after the other)
  auto issue = [&](int s) {
    if (s < chunks)
      for (int i = lane; i < U; i += 32) cp_async16(ringa + s % 2 * kTile + 16 * i, src + int64_t(chunk(s)) * kTile + 16 * i);
    cp_async_commit();
  };
  issue(0), issue(1);
  pdl_trigger();
  pdl_wait();
  for (int i = threadIdx.x; i < n * (p.K / 16); i += threads) {
    const int tok = i / (p.K / 16), at = i % (p.K / 16);
    reinterpret_cast<uint4*>(smem + tok * arow)[at] = reinterpret_cast<const uint4*>(p.a + int64_t(t0 + tok) * p.K)[at];
  }
  for (int i = threadIdx.x; i < n * kb; i += threads) {
    const int tok = i / kb, u = i % kb;
    const float2 v = p.ds[int64_t(t0 + tok) * kb + u];
    dsc[u * kOneToks + tok] = v.x;
    if constexpr (kDs == 2) dsc[(kb + u) * kOneToks + tok] = v.y;
  }
  __syncthreads();
  float acc[2][4] = {}, sum[2][4] = {};
#pragma unroll 1
  for (int s = 0; s < chunks; s++) {
    cp_async_wait<1>();
    __syncwarp();
    const uint8_t *r0 = ring + s % 2 * kTile + g * U, *r1 = r0 + 8 * U;
    const int c = chunk(s);
#pragma unroll
    for (int u = 0; u < kChunk / 32; u++) {
      const Frag f0 = decode<kT>(r0, u, t), f1 = decode<kT>(r1, u, t);
      const float2* du = reinterpret_cast<const float2*>(dsc + (c * 8 + u) * kOneToks + 2 * t);
      const float2* su = reinterpret_cast<const float2*>(dsc + (kb + c * 8 + u) * kOneToks + 2 * t);
      const uint8_t* xu = smem + g * arow + c * kChunk + 32 * u + 4 * t;
#pragma unroll
      for (int i = 0; i < 2; i++) {
        const uint32_t b[2] = {ld32(xu + 8 * i * arow), ld32(xu + 8 * i * arow + 16)};
        frag_products<kT>(f0, f1, b, du[4 * i], kHasMin<kT> ? su[4 * i] : make_float2(0.f, 0.f), acc[i]);
      }
    }
    __syncwarp();
    issue(s + 2);
    if ((s + 1) % per == 0)
#pragma unroll
      for (int i = 0; i < 2; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) sum[i][j] += acc[i][j], acc[i][j] = 0.f;
  }
  cp_async_wait<0>();
  if constexpr (!kGateUp) {
#pragma unroll
    for (int i = 0; i < 2; i++)
#pragma unroll
      for (int j = 0; j < 4; j++)
        if (const int tok = 8 * i + 2 * t + j % 2; tok < n)
          p.y[int64_t(t0 + tok) * p.rows + group * 16 + g + 8 * (j / 2)] = sum[i][j];
    return;
  }
  __syncthreads();
  float(*fin)[32][2] = reinterpret_cast<float(*)[32][2]>(smem);  // [16 tokens][32 rows][gate, up]
#pragma unroll
  for (int i = 0; i < 2; i++)
#pragma unroll
    for (int j = 0; j < 4; j++) fin[8 * i + 2 * t + j % 2][warp % 2 * 16 + g + 8 * (j / 2)][warp / 2] = sum[i][j];
  __syncthreads();
  for (int tok = warp; tok < n; tok += kOneWarps) {
    const float gv = fin[tok][lane][0], v = gv / (1.f + expf(-gv)) * fin[tok][lane][1];
    float am = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    const float d = am / 127.f;
    const int c = am == 0.f ? 0 : int(roundf(v / d));
    int cs = c;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) cs += __shfl_xor_sync(0xffffffffu, cs, o);
    p.hq[int64_t(t0 + tok) * p.rows + 32 * blockIdx.x + lane] = int8_t(c);
    if (lane == 0) {
      const float d16 = __half2float(__float2half_rn(d));
      p.hds[int64_t(t0 + tok) * (p.rows / kQ8Block) + blockIdx.x] = make_float2(d16, d16 * float(cs));
    }
  }
}

// The warps of a CTA of gg_moe_gate_up / gg_moe_down (ref_slot: a warp's tiles), which K's split depends on.
inline int moe_warps(int ref_slot) {
  constexpr int kRefDyn = 99 * 1024 - int(sizeof(MoeAct)) - kMoeWarps * 2 * 32 * 4;
  int nw = kMoeWarps;
  while (nw > 1 && nw * ref_slot > kRefDyn) nw /= 2;
  return nw;
}

template <GgType kT, bool kGateUp>
void launch_expert_one(const GgMoeParams& p, cudaStream_t s) {
  const int chunks = p.K / kChunk, ks = std::min(moe_ks(chunks), moe_warps((kGateUp ? 2 : 1) * 32 * gg_unit_bytes(kT)));
  const int smem = std::max(kOneToks * (p.K + 16 + p.K / kQ8Block * 4 * (kHasMin<kT> ? 2 : 1)) + kOneWarps * 2 * 16 * gg_unit_bytes(kT),
                            kGateUp ? kOneToks * 32 * 8 : 0);
  Q27_CHECK(smem <= 99 * 1024 && chunks % ks == 0, "gg_expert: K");
  static const bool set = [] {
    Q27_CUDA(cudaFuncSetAttribute(gg_expert_one_kernel<kT, kGateUp>, cudaFuncAttributeMaxDynamicSharedMemorySize, 99 * 1024));
    return true;
  }();
  (void)set;
  launch_pdl(gg_expert_one_kernel<kT, kGateUp>, dim3(unsigned(p.rows / (kGateUp ? 32 : 64)), unsigned((p.A + kOneToks - 1) / kOneToks)),
             dim3(kOneWarps * 32), size_t(smem), s, p, ks);
}

// Grouped small-tile fused MoE kernel: each CTA processes one tile of 1..kMoeVecTile tokens assigned to the same
// expert, loading and decoding each weight chunk ONCE and multiplying against all tokens in the tile.
// Uses a single 32*U weight slot per warp (even for gate_up) so gate and up pipeline via cp.async while halving
// shared memory and weight registers for 2x CTA occupancy on sm_120.
constexpr int kMoeVecTile = 4;

template <GgType kT, bool kGateUp, bool kSmemAct>
__global__ void __launch_bounds__(kMoeWarps * 32) gg_moe_grouped_vec_kernel(GgMoeParams p) {
  constexpr int U = gg_unit_bytes(kT), kN = kGateUp ? 2 : 1;
  static_assert(U >= kMoeVecTile * kN * sizeof(float));
  extern __shared__ __align__(16) uint8_t smem[];
  pdl_trigger();
  pdl_wait();
  const int4 tl = p.tiles[blockIdx.y];
  if (tl.x < 0) return;
  const int e = tl.x, m0 = tl.y, cnt = min(tl.z - tl.y, kMoeVecTile);
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, nw = blockDim.x / 32, chunks = p.K / kChunk;
  const int ks = min(moe_ks(chunks), nw), k = blockIdx.x * (nw / ks) + warp / ks, kw = warp % ks;
  const bool live = 32 * k < p.rows && kw < chunks;
  int64_t tok[kMoeVecTile];
#pragma unroll
  for (int m = 0; m < kMoeVecTile; m++)
    tok[m] = m < cnt ? (kGateUp ? int64_t(p.map[m0 + m]) : int64_t(m0 + m)) : 0;
  uint8_t* slot_p = smem + warp * 32 * U;
  uint8_t* act_base = smem + nw * 32 * U;
  const int ab = moe_act_bytes(p.K);
  if constexpr (kSmemAct) {
    for (int m = 0; m < cnt; m++)
      moe_stage(act_base + m * ab, p.a + tok[m] * p.K, p.ds + tok[m] * (p.K / kQ8Block), p.K);
  }
  const int64_t off = int64_t(2 * k) * chunks * 16 * U;
  const uint8_t* base0 = p.t0 ? p.t0[e] + off : p.w0 + int64_t(e) * p.ebytes + off;
  const uint8_t* base1 = kGateUp ? (p.t0 ? p.t1[e] + off : p.w1 + int64_t(e) * p.ebytes + off) : nullptr;
  const uint32_t slot = uint32_t(__cvta_generic_to_shared(slot_p));
  if (live) moe_issue_one<kT>(base0, chunks, kw, slot);
  if constexpr (kSmemAct) {
    cp_async_wait<0>();
    __syncthreads();
  }
  float acc[kMoeVecTile][kN] = {};
  if (live) {
    const uint8_t* mine = slot_p + (lane / 16) * 16 * U + (lane % 16) * U;
    const int kb = p.K / kQ8Block;
    auto dot_chunk = [&](const uint32_t (&w)[U / 4], int c, int j) {
#pragma unroll
      for (int u = 0; u < kChunk / 32; u++) {
        const auto rw = decode_row<kT>(w, u);
#pragma unroll
        for (int m = 0; m < kMoeVecTile; m++) {
          if (m < cnt) {
            const int8_t* xs;
            float2 da;
            if constexpr (kSmemAct) {
              const uint8_t* am = act_base + m * ab;
              xs = reinterpret_cast<const int8_t*>(am) + c * kChunk + 32 * u;
              da = reinterpret_cast<const float2*>(am + p.K)[c * 8 + u];
            } else {
              xs = p.a + tok[m] * p.K + c * kChunk + 32 * u;
              da = p.ds[tok[m] * kb + c * 8 + u];
            }
            acc[m][j] = vec_sub<kT>(rw, xs, da, acc[m][j]);
          }
        }
      }
    };
    for (int c = kw; c < chunks; c += ks) {
      if (!kSmemAct || c != kw) {
        cp_async_wait<0>();
        __syncwarp();
      }
      uint32_t w[U / 4];
      lds_unit<kT>(w, mine);
      __syncwarp();
      if constexpr (kGateUp) {
        moe_issue_one<kT>(base1, chunks, c, slot);
      } else if (c + ks < chunks) {
        moe_issue_one<kT>(base0, chunks, c + ks, slot);
      }
      dot_chunk(w, c, 0);
      if constexpr (kGateUp) {
        cp_async_wait<0>();
        __syncwarp();
        lds_unit<kT>(w, mine);
        __syncwarp();
        if (c + ks < chunks) moe_issue_one<kT>(base0, chunks, c + ks, slot);
        dot_chunk(w, c, 1);
      }
    }
  }
  // The last weight read is warp-synchronized. Reuse each warp's private
  // slot for all its partial sums, so a single barrier covers the tile.
  auto* red = reinterpret_cast<float (*)[U / 4][32]>(smem);
#pragma unroll
  for (int m = 0; m < kMoeVecTile; m++) {
#pragma unroll
    for (int j = 0; j < kN; j++) red[warp][m * kN + j][lane] = acc[m][j];
  }
  __syncthreads();
  // Split output rows among the warps that computed this K reduction.
  // Keep the addition order identical to the single-row path.
  if (live) {
    for (int m = kw; m < cnt; m += ks) {
      const int64_t a = m0 + m;
      if constexpr (kGateUp) {
        float g = 0.f, u = 0.f;
        for (int j = 0; j < ks; j++) {
          g += red[warp - kw + j][2 * m][lane];
          u += red[warp - kw + j][2 * m + 1][lane];
        }
        const float v = g / (1.f + expf(-g)) * u;
        float am = fabsf(v);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
        const float d = am / 127.f;
        const int c = am == 0.f ? 0 : int(roundf(v / d));
        int sum = c;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        p.hq[a * p.rows + 32 * k + lane] = int8_t(c);
        if (lane == 0) {
          const float d16 = __half2float(__float2half_rn(d));
          p.hds[a * (p.rows / kQ8Block) + k] = make_float2(d16, d16 * float(sum));
        }
      } else {
        float y = 0.f;
        for (int j = 0; j < ks; j++) y += red[warp - kw + j][m][lane];
        p.y[a * p.rows + 32 * k + lane] = y;
      }
    }
  }
}

template <GgType kT, bool kGateUp>
void moe_launch_grouped_vec(int ref_slot, int max_tiles, int rows, int chunks, cudaStream_t s, const GgMoeParams& p) {
  // Match moe_launch_one's nw/ks across all quant types for bit-exactness; stage activations in smem only when
  // doing so preserves 2 CTAs/SM (<= 49 KiB on sm_120's 100 KiB smem) or when already at 1 CTA/SM.
  constexpr int kMax = 99 * 1024, kHalf = 49 * 1024;
  int nw = moe_warps(ref_slot);
  // Qwen4 35B routed down: two K chunks reduce in the same order with
  // four warps, leaving room for three smaller blocks on SM 120.
  if constexpr (!kGateUp && kT == GgType::kQ6K) {
    static const bool use_small = [] { const char* e = getenv("QWEN4_MOE_Q6_SMALL"); return !(e && !atoi(e)); }();
    if (use_small && chunks == 2 && rows == 2048) nw = 4;
  }
  const int slot = 32 * gg_unit_bytes(kT);
  const int act_bytes = kMoeVecTile * moe_act_bytes(p.K);
  const int base_smem = nw * slot;
  bool smem_act = (base_smem <= kHalf) ? (base_smem + act_bytes <= kHalf) : (base_smem + act_bytes <= kMax);
  // Trade occupancy for activation reuse in the 2048 -> 512 projections.
  if constexpr (kGateUp && kT == GgType::kQ5K) {
    static const bool stage = [] { const char* e = getenv("QWEN4_MOE_Q5_STAGE"); return !(e && !atoi(e)); }();
    if (stage && chunks == 8 && rows == 512 && base_smem + act_bytes <= kMax) smem_act = true;
  }
  const int dyn = nw * slot + (smem_act ? act_bytes : 0);
  const auto launch = [&](auto kernel) {
    static thread_local std::vector<const void*> set;
    if (std::find(set.begin(), set.end(), reinterpret_cast<const void*>(kernel)) == set.end()) {
      Q27_CUDA(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kMax));
      set.push_back(reinterpret_cast<const void*>(kernel));
    }
    const int ks = std::min(moe_ks(chunks), nw), per = nw / ks;
    Q27_CHECK((rows / 32) % per == 0, "gg_moe_grouped_vec: rows");
    launch_pdl(kernel, dim3(unsigned(rows / 32 / per), unsigned(max_tiles)), dim3(nw * 32), size_t(dyn), s, p);
  };
  if (smem_act)
    launch(gg_moe_grouped_vec_kernel<kT, kGateUp, true>);
  else
    launch(gg_moe_grouped_vec_kernel<kT, kGateUp, false>);
}

}  // namespace

void gg_tile(const uint8_t* src, GgType type, int rows, int K, int64_t src_row_bytes, uint8_t* dst, cudaStream_t s) {
  Q27_CHECK(rows % 16 == 0 && K % kChunk == 0, "gg_tile: rows must be a multiple of 16, K of 256");
  const int chunks = K / kChunk;
  const int64_t n = int64_t(rows) * chunks;
  gg_tile_kernel<<<unsigned((n + 255) / 256), 256, 0, s>>>(src, type, rows, chunks, src_row_bytes, dst);
  Q27_CUDA(cudaGetLastError());
}

// Tokens up to which skinny_gg takes the dp4a kernel (QJET_GG_VEC_MAX, 0 = never).
static int vec_max() {
  static const int m = [] {
    const char* e = qjet_env("QJET_GG_VEC_MAX");
    return e ? std::clamp(atoi(e), 0, kVecMax) : kVecMax;
  }();
  return m;
}

int gg_splits(int N, int K) {
  const int tiles = (N + 63) / 64, chunks = K / kChunk;  // (64 rows: the CTAs of up to 16 tokens)
  int splits = std::clamp((4 * device_sms() + tiles - 1) / tiles, 1, chunks);  // (about 4 CTAs per SM)
  const int per = (chunks + splits - 1) / splits;
  return (chunks + per - 1) / per;
}

void skinny_gg(GgType type, int M, int N, int K, const int8_t* a, const float2* ds, const uint8_t* w, const float* c,
               float beta, float* d, void* ws, size_t ws_bytes, cudaStream_t s) {
  skinny_gg_parts(type, M, N, K, a, ds, w, c, beta, d, ws, ws_bytes, s, true);
}

int skinny_gg_parts(GgType type, int M, int N, int K, const int8_t* a, const float2* ds, const uint8_t* w,
                    const float* c, float beta, float* d, void* ws, size_t ws_bytes, cudaStream_t s, bool reduce) {
  if (M == 0) return 0;
  Q27_CHECK(M <= kMaxM && N % 16 == 0 && K % kChunk == 0, "skinny_gg: M <= 64, N a multiple of 16, K of 256");
  GgParams p{};
  p.M = M, p.N = N, p.K = K, p.chunks = K / kChunk;
  p.splits = gg_splits(N, K);
  p.chunks_per_split = (p.chunks + p.splits - 1) / p.splits;
  p.a = a, p.ds = ds, p.w = w, p.c = c, p.beta = beta, p.d = d;
  p.part = static_cast<float*>(ws);
  Q27_CHECK(p.splits == 1 || size_t(p.splits) * M * N * sizeof(float) <= ws_bytes, "skinny_gg: workspace too small");
  static const bool flow = [] {
    const char* e = qjet_env("QJET_GG_FLOW");
    return !e || atoi(e) != 0;
  }();
  if (flow && reduce && M <= kFlowM) {
    bool done = false;
    switch (type) {
#define Q27_GG_FLOW(T) \
  case T: done = launch_flow<T>(p, s); break;
      Q27_GG_TYPES(Q27_GG_FLOW)
#undef Q27_GG_FLOW
    }
    Q27_CUDA(cudaGetLastError());
    if (done) return p.splits;
  }
  const dim3 grid(1, p.splits);  // (x: per kG, launch_g)
  bool vec = false;
  static const bool stream = [] {
    const char* e = qjet_env("QJET_GG_STREAM");
    return !e || atoi(e) != 0;
  }();
  if (stream && M > 8) {
    switch (type) {
#define Q27_GG_STREAM(T) \
  case T: vec = launch_stream<T>(p, s); break;
      Q27_GG_TYPES(Q27_GG_STREAM)
#undef Q27_GG_STREAM
    }
  } else if (M <= vec_max()) {
    switch (type) {
#define Q27_GG_VEC(T) \
  case T: vec = launch_vec_type<T>(p, s); break;
      Q27_GG_TYPES(Q27_GG_VEC)
#undef Q27_GG_VEC
    }
  }
  if (!vec) switch (type) {
#define Q27_GG_SK(T) \
  case T: launch_type<T>(p, grid, s); break;
    Q27_GG_TYPES(Q27_GG_SK)
#undef Q27_GG_SK
  }
  Q27_CUDA(cudaGetLastError());
  if (reduce && p.splits > 1) {
    const int64_t n = int64_t(M) * N;
    launch_pdl(gg_reduce_kernel, dim3(unsigned((n + 255) / 256)), dim3(256), 0, s, p);
    Q27_CUDA(cudaGetLastError());
  }
  return p.splits;
}

namespace {
template <class Out>
void dequant_rows(GgType type, const uint8_t* src, const int32_t* ids, int rows, int K, int64_t src_row_bytes, Out* out,
                  cudaStream_t s) {
  Q27_CHECK(K % kChunk == 0, "gg_dequant: K must be a multiple of 256");
  const int chunks = K / kChunk;
  const int64_t n = int64_t(rows) * chunks;
  if (n == 0) return;
  const dim3 g(unsigned((n + 127) / 128)), b(128);
  switch (type) {
#define Q27_GG_DQ(T) \
  case T: gg_dequant_kernel<T><<<g, b, 0, s>>>(src, ids, rows, chunks, src_row_bytes, out); break;
    Q27_GG_TYPES(Q27_GG_DQ)
#undef Q27_GG_DQ
  }
  Q27_CUDA(cudaGetLastError());
}
}  // namespace

void gg_dequant(GgType type, const uint8_t* src, int rows, int K, int64_t src_row_bytes, bf16* out, cudaStream_t s) {
  dequant_rows(type, src, nullptr, rows, K, src_row_bytes, out, s);
}

void gg_gather(GgType type, const uint8_t* src, const int32_t* ids, int n, int K, int64_t src_row_bytes, float* out,
               cudaStream_t s) {
  dequant_rows(type, src, ids, n, K, src_row_bytes, out, s);
}

void gemm_gg(GgType type, int M, int N, int K, const int8_t* a, const float2* ds, const uint8_t* w, const float* c,
             float beta, float* d, cudaStream_t s) {
  if (M == 0) return;
  Q27_CHECK(N % 16 == 0 && K % kChunk == 0, "gemm_gg: N a multiple of 16, K of 256");
  GgParams p{};
  p.M = M, p.N = N, p.K = K, p.chunks = K / kChunk;
  p.a = a, p.ds = ds, p.w = w, p.c = c, p.beta = beta, p.d = d;
  switch (type) {
#define Q27_GG_MANY(T) \
  case T: launch_many<T>(p, s); break;
    Q27_GG_TYPES(Q27_GG_MANY)
#undef Q27_GG_MANY
  }
  Q27_CUDA(cudaGetLastError());
}

void gg_moe_gate_up(GgType type, int A, int topk, int I, int K, const int8_t* a, const float2* ds,
                    const int32_t* eids, const uint8_t* wg, const uint8_t* wu, int8_t* hq, float2* hds,
                    cudaStream_t s, const uint8_t* const* tg, const uint8_t* const* tu, bool early) {
  if (A == 0) return;
  Q27_CHECK(I % 256 == 0 && K % kChunk == 0 && K <= kMoeMaxK, "gg_moe_gate_up: I a multiple of 256, K of 256");
  Q27_CHECK(!early || A <= kMoeOwnMax, "gg_moe_gate_up: early");
  GgMoeParams p{};
  p.early = early;
  p.A = A, p.K = K, p.rows = I, p.topk = topk, p.a = a, p.ds = ds, p.eids = eids, p.w0 = wg, p.w1 = wu;
  p.t0 = tg, p.t1 = tu;
  p.ebytes = gg_tiled_bytes(type, I, K), p.hq = hq, p.hds = hds;
  switch (type) {
#define Q27_GG_MOE(T) \
  case T:                                                                                                         \
    if (A <= kMoeOwnMax)                                                                                          \
      moe_launch_one(gg_moe_gate_up_kernel<T>, 2 * 32 * gg_unit_bytes(T), A, I, K / kChunk, s, p);               \
    else                                                                                                          \
      moe_launch(gg_moe_kernel<T, true>, 2 * 32 * gg_unit_bytes(T), A, I, K / kChunk, s, p);                      \
    break;
    Q27_GG_TYPES(Q27_GG_MOE)
#undef Q27_GG_MOE
  }
  Q27_CUDA(cudaGetLastError());
}

void gg_moe_down(GgType type, int A, int N, int K, const int8_t* a, const float2* ds, const int32_t* eids,
                 const uint8_t* w, float* y, cudaStream_t s, const uint8_t* const* tw, bool early) {
  if (A == 0) return;
  Q27_CHECK(N % 256 == 0 && K % kChunk == 0 && K <= kMoeMaxK, "gg_moe_down: N a multiple of 256, K of 256");
  Q27_CHECK(!early || A <= kMoeOwnMax, "gg_moe_down: early");
  GgMoeParams p{};
  p.early = early;
  p.A = A, p.K = K, p.rows = N, p.topk = 1, p.a = a, p.ds = ds, p.eids = eids, p.w0 = w, p.t0 = tw;
  p.ebytes = gg_tiled_bytes(type, N, K), p.y = y;
  switch (type) {
#define Q27_GG_MOE(T) \
  case T:                                                                                                         \
    if (A <= kMoeOwnMax)                                                                                          \
      moe_launch_one(gg_moe_down_kernel<T>, 32 * gg_unit_bytes(T), A, N, K / kChunk, s, p);                      \
    else                                                                                                          \
      moe_launch(gg_moe_kernel<T, false>, 32 * gg_unit_bytes(T), A, N, K / kChunk, s, p);                         \
    break;
    Q27_GG_TYPES(Q27_GG_MOE)
#undef Q27_GG_MOE
  }
  Q27_CUDA(cudaGetLastError());
}

void gg_moe_down_sum(GgType type, int A, int N, int K, const int8_t* a, const float2* ds, const int32_t* eids,
                     const uint8_t* w, const float* ew, float* y, cudaStream_t s, const uint8_t* const* tw, bool early) {
  Q27_CHECK(A >= 1 && A <= 8 && N % 256 == 0 && K % kChunk == 0 && K <= kMoeMaxK, "gg_moe_down_sum: shapes");
  GgMoeParams p{};
  p.early = early;
  p.A = A, p.K = K, p.rows = N, p.topk = 1, p.a = a, p.ds = ds, p.eids = eids, p.w0 = w, p.t0 = tw;
  p.ebytes = gg_tiled_bytes(type, N, K);
  constexpr int kDyn = 99 * 1024 - int(sizeof(MoeAct)) - kMoeWarps * 2 * 32 * 4;
  switch (type) {
#define Q27_GG_MOE(T)                                                                                             \
  case T: {                                                                                                       \
    static bool set = false;                                                                                      \
    if (!set) {                                                                                                   \
      Q27_CUDA(cudaFuncSetAttribute(gg_moe_down_sum_kernel<T>, cudaFuncAttributeMaxDynamicSharedMemorySize, kDyn)); \
      set = true;                                                                                                 \
    }                                                                                                             \
    const int slot = 32 * gg_unit_bytes(T);                                                                       \
    int nw = kMoeWarps;                                                                                           \
    while (nw > 1 && nw * slot > kDyn) nw /= 2;                                                                   \
    const int per = nw / std::min(moe_ks(K / kChunk), nw);                                                        \
    Q27_CHECK((N / 32) % per == 0 && (per * 32) % A == 0, "gg_moe_down_sum: rows");                               \
    launch_pdl_cluster(gg_moe_down_sum_kernel<T>, dim3(unsigned(A), unsigned(N / 32 / per)), dim3(nw * 32),       \
                       size_t(nw * slot), s, A, p, ew, y);                                                        \
    break;                                                                                                        \
  }
    Q27_GG_TYPES(Q27_GG_MOE)
#undef Q27_GG_MOE
  }
  Q27_CUDA(cudaGetLastError());
}

int gg_moe_tiles(int A, int experts) { return (A + kMoeTk - 1) / kMoeTk + std::min(A, experts); }
int gg_moe_tile_rows() { return kMoeTk; }
int gg_moe_vec_tiles(int A, int experts) {
  // Each active expert needs one assignment to start its first tile, then
  // kMoeVecTile more per extra tile. The maximum uses as many experts as possible.
  const int active = std::min(A, experts);
  return active + (A - active) / kMoeVecTile;
}
int gg_moe_vec_tile_rows() { return kMoeVecTile; }

void gg_moe_grouped_vec_gate_up(GgType type, int A, int experts, int I, int K, const int8_t* a, const float2* ds,
                                const int32_t* map, const int4* tiles, const uint8_t* wg, const uint8_t* wu,
                                int8_t* hq, float2* hds, cudaStream_t s, const uint8_t* const* tg,
                                const uint8_t* const* tu) {
  if (A == 0) return;
  Q27_CHECK(I % 256 == 0 && K % kChunk == 0 && K <= kMoeMaxK, "gg_moe_grouped_vec_gate_up: I/K");
  GgMoeParams p{};
  p.A = A, p.K = K, p.rows = I, p.a = a, p.ds = ds, p.w0 = wg, p.w1 = wu, p.t0 = tg, p.t1 = tu;
  p.ebytes = gg_tiled_bytes(type, I, K), p.hq = hq, p.hds = hds, p.tiles = tiles, p.map = map;
  const int max_tiles = gg_moe_vec_tiles(A, experts);
  switch (type) {
#define Q27_GG_GVGU(T) \
  case T: moe_launch_grouped_vec<T, true>(2 * 32 * gg_unit_bytes(T), max_tiles, I, K / kChunk, s, p); break;
    Q27_GG_TYPES(Q27_GG_GVGU)
#undef Q27_GG_GVGU
  }
  Q27_CUDA(cudaGetLastError());
}

void gg_moe_grouped_vec_down(GgType type, int A, int experts, int N, int K, const int8_t* a, const float2* ds,
                             const int4* tiles, const uint8_t* w, float* y, cudaStream_t s,
                             const uint8_t* const* tw) {
  if (A == 0) return;
  Q27_CHECK(N % 256 == 0 && K % kChunk == 0 && K <= kMoeMaxK, "gg_moe_grouped_vec_down: N/K");
  GgMoeParams p{};
  p.A = A, p.K = K, p.rows = N, p.a = a, p.ds = ds, p.w0 = w, p.t0 = tw;
  p.ebytes = gg_tiled_bytes(type, N, K), p.y = y, p.tiles = tiles;
  const int max_tiles = gg_moe_vec_tiles(A, experts);
  switch (type) {
#define Q27_GG_GVD(T) \
  case T: moe_launch_grouped_vec<T, false>(32 * gg_unit_bytes(T), max_tiles, N, K / kChunk, s, p); break;
    Q27_GG_TYPES(Q27_GG_GVD)
#undef Q27_GG_GVD
  }
  Q27_CUDA(cudaGetLastError());
}

void gg_expert_gate_up(GgType type, int T, int I, int K, const int8_t* a, const float2* ds, const uint8_t* wg,
                       const uint8_t* wu, int8_t* hq, float2* hds, cudaStream_t s) {
  if (T == 0) return;
  Q27_CHECK(I % 32 == 0 && K % kChunk == 0 && K <= 2048, "gg_expert_gate_up: I/K");
  GgMoeParams p{};
  p.A = T, p.K = K, p.rows = I, p.a = a, p.ds = ds, p.w0 = wg, p.w1 = wu, p.hq = hq, p.hds = hds;
  switch (type) {
#define Q27_GG_ONE(T) \
  case T: launch_expert_one<T, true>(p, s); break;
    Q27_GG_TYPES(Q27_GG_ONE)
#undef Q27_GG_ONE
  }
  Q27_CUDA(cudaGetLastError());
}

void gg_expert_down(GgType type, int T, int N, int K, const int8_t* a, const float2* ds, const uint8_t* w, float* y,
                    cudaStream_t s) {
  if (T == 0) return;
  Q27_CHECK(N % 64 == 0 && K % kChunk == 0 && K <= 2048, "gg_expert_down: N/K");
  GgMoeParams p{};
  p.A = T, p.K = K, p.rows = N, p.a = a, p.ds = ds, p.w0 = w, p.y = y;
  switch (type) {
#define Q27_GG_ONE(T) \
  case T: launch_expert_one<T, false>(p, s); break;
    Q27_GG_TYPES(Q27_GG_ONE)
#undef Q27_GG_ONE
  }
  Q27_CUDA(cudaGetLastError());
}

void gg_moe_grouped(GgType type, int A, int experts, int N, int K, const int8_t* a, const float2* ds, const int4* tiles,
                    const uint8_t* w, float* d, cudaStream_t s, const uint8_t* const* tw) {
  if (A == 0) return;
  Q27_CHECK(N % 16 == 0 && K % kChunk == 0, "gg_moe_grouped: N a multiple of 16, K of 256");
  GgParams p{};
  p.M = A, p.N = N, p.K = K, p.chunks = K / kChunk;
  p.a = a, p.ds = ds, p.w = w, p.d = d;
  const int64_t wstride = gg_tiled_bytes(type, N, K);
  switch (type) {
#define Q27_GG_GRP(T) \
  case T: launch_many_grouped<T>(p, tiles, gg_moe_tiles(A, experts), wstride, tw, s); break;
    Q27_GG_TYPES(Q27_GG_GRP)
#undef Q27_GG_GRP
  }
  Q27_CUDA(cudaGetLastError());
}

// gemm_gg with K split for grids of few CTAs: splits from (N, K) and M's tile count (gg_many_splits), the partials in
// ws, reduced in split order (+ beta * c).
int gg_many_splits(int M, int N, int K) {
  const int ctas = ((N + kMRows - 1) / kMRows) * ((M + kMToks - 1) / kMToks), chunks = K / kChunk;
  int sp = 1;
  while (ctas * sp * 2 <= device_sms() && chunks / (sp * 2) >= 4) sp *= 2;
  return sp;
}

void gemm_gg_split(GgType type, int M, int N, int K, const int8_t* a, const float2* ds, const uint8_t* w,
                   const float* c, float beta, float* d, float* ws, size_t ws_bytes, cudaStream_t s) {
  if (M == 0) return;
  const int sp = gg_many_splits(M, N, K);
  if (sp == 1 || size_t(sp) * M * N * 4 > ws_bytes) return gemm_gg(type, M, N, K, a, ds, w, c, beta, d, s);
  Q27_CHECK(N % 16 == 0 && K % kChunk == 0, "gemm_gg_split: N a multiple of 16, K of 256");
  GgParams p{};
  p.M = M, p.N = N, p.K = K, p.chunks = K / kChunk, p.splits = sp, p.chunks_per_split = (p.chunks + sp - 1) / sp;
  p.a = a, p.ds = ds, p.w = w, p.c = c, p.beta = beta, p.d = d, p.part = ws;
  switch (type) {
#define Q27_GG_SPLIT(T) \
  case T: launch_many_split<T>(p, s); break;
    Q27_GG_TYPES(Q27_GG_SPLIT)
#undef Q27_GG_SPLIT
  }
  Q27_CUDA(cudaGetLastError());
  const int64_t n = int64_t(M) * N;
  launch_pdl(gg_reduce_kernel, dim3(unsigned((n + 255) / 256)), dim3(256), 0, s, p);
  Q27_CUDA(cudaGetLastError());
}

}  // namespace q27
