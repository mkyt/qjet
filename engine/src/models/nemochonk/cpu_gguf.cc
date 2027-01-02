#include "cpu_gguf.h"

#include <immintrin.h>

#include <algorithm>
#include <cstring>

#undef __device__
#define __device__
#include "gg_grids.cuh"
#undef __device__  // (no device code in this file)

#if defined(__GNUC__) || defined(__clang__)
#define NC_TARGET(x) __attribute__((target(x)))
#define NC_INLINE __attribute__((always_inline)) inline
#define NC_CTZ(x) __builtin_ctz(x)
#else
#define NC_TARGET(x)
#define NC_INLINE __forceinline
#define NC_CTZ(x) int(_tzcnt_u32(x))
#endif

namespace q27::nc {
namespace {

constexpr int kMost = 4;  // rows at once

// The signs of 8 values as bytes 1 / -1, by their 8 bits; and by 7 bits, the eighth their parity (ggml's ksigns_iq2xs).
struct Signs {
  alignas(64) uint64_t s8[256], s7[128];
  Signs() {
    for (int i = 0; i < 256; i++) {
      s8[i] = 0;
      for (int j = 0; j < 8; j++) s8[i] |= uint64_t((i >> j) & 1 ? 0xFF : 0x01) << (8 * j);
    }
    for (int i = 0; i < 128; i++) {
      int p = i;
      p ^= p >> 4, p ^= p >> 2, p ^= p >> 1;
      s7[i] = s8[i | (p & 1) << 7];
    }
  }
};
const Signs kSigns;

// The IQ1 grid's groups of 8 values (0 .. 2) times 8, as bytes.
struct Grid1 {
  alignas(64) uint64_t v[2048];
  Grid1() {
    for (int i = 0; i < 2048; i++) {
      const uint64_t g = kGg_iq1s_grid_gpu[i];
      v[i] = ((g & 0x0F0F0F0Full) | (g >> 4 & 0x0F0F0F0Full) << 32) << 3;
    }
  }
};
const Grid1 kGrid1;

inline uint32_t u32(const uint8_t* p) {
  uint32_t v;
  memcpy(&v, p, 4);
  return v;
}
inline uint16_t u16(const uint8_t* p) {
  uint16_t v;
  memcpy(&v, p, 2);
  return v;
}
inline uint64_t u64(const uint8_t* p) {
  uint64_t v;
  memcpy(&v, p, 8);
  return v;
}
inline uint64_t grid8(const uint32_t* g, uint32_t i) { return u64(reinterpret_cast<const uint8_t*>(g + 2 * i)); }

NC_TARGET("avx2") NC_INLINE __m256i four(uint64_t a, uint64_t b, uint64_t x, uint64_t y) {
  return _mm256_set_epi64x(int64_t(y), int64_t(x), int64_t(b), int64_t(a));
}

// 32 values of a row as magnitudes and signs (bytes > 0, < 0: negative), and the integers its scales are made of.
struct Codes {
  __m256i mag, sign;
};
template <GgType kT>
constexpr bool kTwo = kT == GgType::kIQ2XS || kT == GgType::kIQ2S || kT == GgType::kIQ1M || kT == GgType::kQ2K || kT == GgType::kQ3K || kT == GgType::kQ6K;  // (a scale per 16 values)
template <GgType kT>
constexpr bool kLeast = kT == GgType::kQ2K || kT == GgType::kQ4K || kT == GgType::kQ5K;  // (minima, as many as scales)
template <GgType kT>
constexpr bool kPower = kT == GgType::kMXFP4;  // (a scale is a power of two, its integer the exponent's bits; no factor of the unit)
// A scale is (the unit's f16 at kScaleAt) * kUnit * an integer of a few bits: exact in fp32. A minimum: the f16 at kMinAt * one.
template <GgType kT>
constexpr int kScaleAt = kT == GgType::kIQ2XXS ? 64 : kT == GgType::kIQ2XS ? 72 : kT == GgType::kIQ2S || kT == GgType::kQ2K ? 80 : kT == GgType::kIQ3XXS ? 96
                         : kT == GgType::kIQ3S || kT == GgType::kQ3K ? 108 : kT == GgType::kIQ1S ? 48 : kT == GgType::kQ6K ? 208 : 0;
template <GgType kT>
constexpr int kMinAt = kT == GgType::kQ2K ? 82 : 2;
template <GgType kT>
constexpr float kUnit = kT == GgType::kIQ2XXS || kT == GgType::kIQ2XS || kT == GgType::kIQ2S || kT == GgType::kIQ1S || kT == GgType::kIQ1M ? 0.125f : kT == GgType::kIQ3XXS ? 0.25f : 1.f;

NC_TARGET("avx2,f16c") NC_INLINE float f16(uint32_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(int(h)))); }
template <GgType kT>
NC_TARGET("avx2,f16c") NC_INLINE float factor(const uint8_t* p) {
  if constexpr (kPower<kT>) return 1.f;
  else if constexpr (kT == GgType::kIQ1M)  // (the top nibbles of the four scale words)
    return f16(u16(p + 48) >> 12 | (u16(p + 50) >> 8 & 0xF0) | (u16(p + 52) >> 4 & 0xF00) | (u16(p + 54) & 0xF000)) * kUnit<kT>;
  else return f16(u16(p + kScaleAt<kT>)) * kUnit<kT>;
}
// MXFP4's scales (half of 2^(e - 127): the codes are twice the values), 8 exponents e
NC_TARGET("avx2") NC_INLINE void powers(const __m256i& e, __m256* s) { *s = _mm256_mul_ps(_mm256_castsi256_ps(_mm256_slli_epi32(e, 23)), _mm256_set1_ps(0.5f)); }

// 32 bytes' bits from shift on
NC_TARGET("avx2") NC_INLINE __m256i bits(const uint8_t* p, int shift, int mask) {
  return _mm256_and_si256(_mm256_srl_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)), _mm_cvtsi32_si128(shift)), _mm256_set1_epi8(char(mask)));
}

// Sub-block u of unit p (gguf_decode.cuh decode, decode_x). s: the integers of the scales of its first and second 16 values,
// then of their minima.
template <GgType kT>
NC_TARGET("avx2,fma,f16c") NC_INLINE Codes decode(const uint8_t* p, int u, int32_t* s0, int32_t* s1, int32_t* m0, int32_t* m1) {
  Codes c;
  if constexpr (kT == GgType::kIQ2XXS) {
    const uint8_t* g = p + 8 * u;
    const uint32_t a = u32(g + 4);
    c.mag = four(grid8(kGg_iq2xxs_grid, g[0]), grid8(kGg_iq2xxs_grid, g[1]), grid8(kGg_iq2xxs_grid, g[2]), grid8(kGg_iq2xxs_grid, g[3]));
    c.sign = four(kSigns.s7[a & 127], kSigns.s7[a >> 7 & 127], kSigns.s7[a >> 14 & 127], kSigns.s7[a >> 21 & 127]);
    *s0 = int(2 * (a >> 28) + 1);
  } else if constexpr (kT == GgType::kIQ2XS) {
    const uint64_t v = u64(p + 8 * u);
    const uint32_t v0 = uint32_t(v) & 0xFFFF, v1 = uint32_t(v >> 16) & 0xFFFF, v2 = uint32_t(v >> 32) & 0xFFFF, v3 = uint32_t(v >> 48), s = p[64 + u];
    c.mag = four(grid8(kGg_iq2xs_grid, v0 & 511), grid8(kGg_iq2xs_grid, v1 & 511), grid8(kGg_iq2xs_grid, v2 & 511), grid8(kGg_iq2xs_grid, v3 & 511));
    c.sign = four(kSigns.s7[v0 >> 9], kSigns.s7[v1 >> 9], kSigns.s7[v2 >> 9], kSigns.s7[v3 >> 9]);
    *s0 = int(2 * (s & 15) + 1), *s1 = int(2 * (s >> 4) + 1);
  } else if constexpr (kT == GgType::kIQ2S) {
    const uint8_t *g = p + 4 * u, *b = p + 32 + 4 * u;
    const uint32_t h = p[64 + u], s = p[72 + u];
    c.mag = four(grid8(kGg_iq2s_grid, g[0] | (h << 8 & 0x300)), grid8(kGg_iq2s_grid, g[1] | (h << 6 & 0x300)), grid8(kGg_iq2s_grid, g[2] | (h << 4 & 0x300)),
                 grid8(kGg_iq2s_grid, g[3] | (h << 2 & 0x300)));
    c.sign = four(kSigns.s8[b[0]], kSigns.s8[b[1]], kSigns.s8[b[2]], kSigns.s8[b[3]]);
    *s0 = int(2 * (s & 15) + 1), *s1 = int(2 * (s >> 4) + 1);
  } else if constexpr (kT == GgType::kIQ3XXS) {
    const uint32_t a = u32(p + 64 + 4 * u);
    const __m256i i = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p + 8 * u)));
    c.mag = _mm256_i32gather_epi32(reinterpret_cast<const int*>(kGg_iq3xxs_grid), i, 4);
    c.sign = four(kSigns.s7[a & 127], kSigns.s7[a >> 7 & 127], kSigns.s7[a >> 14 & 127], kSigns.s7[a >> 21 & 127]);
    *s0 = int(2 * (a >> 28) + 1);
  } else if constexpr (kT == GgType::kIQ3S) {
    const uint8_t* b = p + 72 + 4 * u;
    const __m256i h = _mm256_and_si256(_mm256_sllv_epi32(_mm256_set1_epi32(p[64 + u]), _mm256_setr_epi32(8, 7, 6, 5, 4, 3, 2, 1)), _mm256_set1_epi32(256));
    const __m256i i = _mm256_or_si256(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p + 8 * u))), h);
    c.mag = _mm256_i32gather_epi32(reinterpret_cast<const int*>(kGg_iq3s_grid), i, 4);
    c.sign = four(kSigns.s8[b[0]], kSigns.s8[b[1]], kSigns.s8[b[2]], kSigns.s8[b[3]]);
    *s0 = 1 + 2 * (p[104 + (u >> 1)] >> (4 * (u & 1)) & 15);
  } else if constexpr (kT == GgType::kIQ1S || kT == GgType::kIQ1M) {
    const uint8_t* g = p + 4 * u;
    const uint32_t h = u16(p + 32 + 2 * u);
    __m256i less;
    if constexpr (kT == GgType::kIQ1S) {
      c.sign = four(kGrid1.v[g[0] | (h << 8 & 0x700)], kGrid1.v[g[1] | (h << 5 & 0x700)], kGrid1.v[g[2] | (h << 2 & 0x700)], kGrid1.v[g[3] | (h >> 1 & 0x700)]);
      less = _mm256_set1_epi8(h & 0x8000 ? 9 : 7);
      *s0 = int(2 * (h >> 12 & 7) + 1);
    } else {
      c.sign = four(kGrid1.v[g[0] | (h << 8 & 0x700)], kGrid1.v[g[1] | (h << 4 & 0x700)], kGrid1.v[g[2] | (h & 0x700)], kGrid1.v[g[3] | (h >> 4 & 0x700)]);
      auto eight = [](uint32_t neg) { return neg ? 0x0909090909090909ull : 0x0707070707070707ull; };
      less = four(eight(h & 8), eight(h & 0x80), eight(h & 0x800), eight(h & 0x8000));
      const uint32_t w = u16(p + 48 + u / 2 * 2) >> (6 * (u % 2));
      *s0 = int(2 * (w & 7) + 1), *s1 = int(2 * (w >> 3 & 7) + 1);
    }
    c.sign = _mm256_sub_epi8(c.sign, less), c.mag = _mm256_abs_epi8(c.sign);
  } else if constexpr (kT == GgType::kQ2K) {
    c.mag = bits(p + 16 + 32 * (u / 4), 2 * (u % 4), 3), c.sign = _mm256_set1_epi8(1);
    *s0 = p[2 * u] & 15, *s1 = p[2 * u + 1] & 15, *m0 = p[2 * u] >> 4, *m1 = p[2 * u + 1] >> 4;
  } else if constexpr (kT == GgType::kQ3K) {
    const __m256i low = bits(p + 32 + 32 * (u / 4), 2 * (u % 4), 3), high = _mm256_slli_epi16(bits(p, u, 1), 2);
    c.sign = _mm256_sub_epi8(_mm256_or_si256(low, high), _mm256_set1_epi8(4)), c.mag = _mm256_abs_epi8(c.sign);
    const uint32_t x = (u32(p + 96 + 4 * (u / 2 % 2)) >> (4 * (u / 4)) & 0x0F0F0F0Fu) | (u32(p + 104) >> (u / 2 * 2) & 0x03030303u) << 4, y = x >> (16 * (u % 2));
    *s0 = int(y & 63) - 32, *s1 = int(y >> 8 & 63) - 32;
  } else if constexpr (kT == GgType::kQ4K || kT == GgType::kQ5K) {
    c.mag = bits(p + (kT == GgType::kQ4K ? 16 : 48) + 32 * (u / 2), 4 * (u % 2), 15), c.sign = _mm256_set1_epi8(1);
    if constexpr (kT == GgType::kQ5K) c.mag = _mm256_or_si256(c.mag, _mm256_slli_epi16(bits(p + 16, u, 1), 4));
    const uint8_t* q = p + 4;  // (gguf_decode.cuh scale_min_k4)
    *s0 = u < 4 ? q[u] & 63 : (q[u + 4] & 15) | (q[u - 4] >> 6) << 4;
    *m0 = u < 4 ? q[u + 4] & 63 : q[u + 4] >> 4 | (q[u] >> 6) << 4;
  } else if constexpr (kT == GgType::kQ6K) {
    const __m256i low = bits(p + 64 * (u / 4) + 32 * (u % 2), 4 * (u / 2 % 2), 15), high = _mm256_slli_epi16(bits(p + 128 + 32 * (u / 4), 2 * (u % 4), 3), 4);
    c.sign = _mm256_sub_epi8(_mm256_or_si256(low, high), _mm256_set1_epi8(32)), c.mag = _mm256_abs_epi8(c.sign);
    *s0 = int8_t(p[192 + 2 * u]), *s1 = int8_t(p[193 + 2 * u]);
  } else if constexpr (kT == GgType::kMXFP4) {
    const __m128i q = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 8 + 16 * u));
    const __m256i n = _mm256_and_si256(_mm256_inserti128_si256(_mm256_castsi128_si256(q), _mm_srli_epi16(q, 4), 1), _mm256_set1_epi8(15));
    c.sign = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12)), n), c.mag = _mm256_abs_epi8(c.sign);
    *s0 = p[u];
  } else {
    static_assert(kT == GgType::kIQ4XS);
    const __m128i q = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 8 + 16 * u));
    const __m256i n = _mm256_and_si256(_mm256_inserti128_si256(_mm256_castsi128_si256(q), _mm_srli_epi16(q, 4), 1), _mm256_set1_epi8(15));
    const __m256i t = _mm256_broadcastsi128_si256(_mm_setr_epi8(-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113));
    c.sign = _mm256_shuffle_epi8(t, n), c.mag = _mm256_abs_epi8(c.sign);
    *s0 = ((p[4 + u / 2] >> (4 * (u % 2)) & 15) | (u16(p + 2) >> (2 * u) & 3) << 4) - 32;
  }
  return c;
}

struct Maddubs {  // (at most 2 x 127 x 127: no saturation)
  NC_TARGET("avx2,fma,f16c") static NC_INLINE __m256i dot(__m256i u, __m256i s) { return _mm256_madd_epi16(_mm256_maddubs_epi16(u, s), _mm256_set1_epi16(1)); }
};
struct Vnni {
  NC_TARGET("avx2,fma,f16c,avxvnni") static NC_INLINE __m256i dot(__m256i u, __m256i s) { return _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), u, s); }
};

// The sums of a sub-block's codes times 8 rows' minima. Per 32 values the GPU has the activations' factor times the sum rounded
// (q8_1.cuh), per 16 it has integers.
NC_TARGET("avx2") NC_INLINE void code_sums(__m256i x, int* first, int* second) {
  const __m256i s = _mm256_sad_epu8(_mm256_xor_si256(x, _mm256_set1_epi8(char(128))), _mm256_setzero_si256());  // (of x + 128)
  const __m128i a = _mm256_castsi256_si128(s), b = _mm256_extracti128_si256(s, 1);
  *first = _mm_cvtsi128_si32(_mm_add_epi64(a, _mm_unpackhi_epi64(a, a))) - 16 * 128, *second = _mm_cvtsi128_si32(_mm_add_epi64(b, _mm_unpackhi_epi64(b, b))) - 16 * 128;
}
template <GgType kT>
NC_TARGET("avx2,fma") NC_INLINE __m256 add_least(__m256 low, float d, __m256i x, __m256i m0, __m256i m1) {
  int a, b;
  code_sums(x, &a, &b);
  if constexpr (kTwo<kT>)
    return _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_add_epi32(_mm256_mullo_epi32(m0, _mm256_set1_epi32(a)), _mm256_mullo_epi32(m1, _mm256_set1_epi32(b)))), low);
  else return _mm256_fmadd_ps(_mm256_set1_ps(d * float(a + b)), _mm256_cvtepi32_ps(m0), low);
}

// Sums in gg_ks' order; within a chunk step_gg.cuh gg_tile's: a unit's factor times the sum over its sub-blocks, in order, of
// the activations' scale times an integer.
#define NC_ROWS_BODY(DOT)                                                                                                                                                                         \
  constexpr int U = gg_unit_bytes(kT);                                                                                                                                                            \
  const int chunks = K / 256, ks = gg_ks(chunks);                                                                                                                                                 \
  for (int t = t0; t < t1; t++) {                                                                                                                                                                 \
    const uint8_t* tile = w + int64_t(t) * chunks * 16 * U;                                                                                                                                       \
    __m256 acc[kMost][8][2];                                                                                                                                                                      \
    for (int m = 0; m < n; m++)                                                                                                                                                                   \
      for (int k = 0; k < ks; k++) acc[m][k][0] = acc[m][k][1] = _mm256_setzero_ps();                                                                                                             \
    for (int c = 0; c < chunks; c++) {                                                                                                                                                            \
      const uint8_t* unit = tile + int64_t(c) * 16 * U;                                                                                                                                           \
      for (int b = 0; b < 16 * U; b += 64) _mm_prefetch(reinterpret_cast<const char*>(unit + 2 * 16 * U + b), _MM_HINT_T0);                                                                       \
      alignas(32) float scale[16], least[16];                                                                                                                                                     \
      for (int r = 0; r < 16; r++) scale[r] = factor<kT>(unit + r * U);                                                                                                                           \
      if constexpr (kLeast<kT>)                                                                                                                                                                   \
        for (int r = 0; r < 16; r++) least[r] = -f16(u16(unit + r * U + kMinAt<kT>));                                                                                                             \
      for (int h = 0; h < 2; h++) {                                                                                                                                                               \
        __m256 sum[kMost], low[kMost];                                                                                                                                                            \
        for (int m = 0; m < n; m++) sum[m] = low[m] = _mm256_setzero_ps();                                                                                                                        \
        for (int u = 0; u < 8; u++) {                                                                                                                                                             \
          alignas(32) int32_t s0[8], s1[8], m0[8], m1[8];                                                                                                                                         \
          __m256i x[kMost], d[kMost][8];                                                                                                                                                          \
          for (int m = 0; m < n; m++) x[m] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q[m] + c * 256 + u * 32));                                                                       \
          for (int r = 0; r < 8; r++) {                                                                                                                                                           \
            const Codes v = decode<kT>(unit + (8 * h + r) * U, u, s0 + r, s1 + r, m0 + r, m1 + r);                                                                                                \
            for (int m = 0; m < n; m++) d[m][r] = DOT(v.mag, _mm256_sign_epi8(x[m], v.sign));                                                                                                     \
          }                                                                                                                                                                                       \
          const __m256i f0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(s0));                                                                                                             \
          for (int m = 0; m < n; m++) {                                                                                                                                                           \
            const __m256i a = _mm256_hadd_epi32(_mm256_hadd_epi32(d[m][0], d[m][1]), _mm256_hadd_epi32(d[m][2], d[m][3]));                                                                        \
            const __m256i b = _mm256_hadd_epi32(_mm256_hadd_epi32(d[m][4], d[m][5]), _mm256_hadd_epi32(d[m][6], d[m][7]));                                                                        \
            const __m256i lo = _mm256_permute2x128_si256(a, b, 0x20), hi = _mm256_permute2x128_si256(a, b, 0x31);                                                                                 \
            __m256i y;                                                                                                                                                                            \
            if constexpr (kTwo<kT>) y = _mm256_add_epi32(_mm256_mullo_epi32(f0, lo), _mm256_mullo_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(s1)), hi));                            \
            else y = _mm256_mullo_epi32(f0, _mm256_add_epi32(lo, hi));                                                                                                                            \
            __m256 v;                                                                                                                                                                             \
            if constexpr (kPower<kT>) powers(f0, &v), v = _mm256_mul_ps(v, _mm256_cvtepi32_ps(_mm256_add_epi32(lo, hi)));                                                                             \
            else v = _mm256_cvtepi32_ps(y);                                                                                                                                                       \
            const float dx = ds[m][c * 8 + u];                                                                                                                                                    \
            sum[m] = _mm256_fmadd_ps(_mm256_set1_ps(dx), v, sum[m]);                                                                                                                              \
            if constexpr (kLeast<kT>) low[m] = add_least<kT>(low[m], dx, x[m], _mm256_load_si256(reinterpret_cast<const __m256i*>(m0)), _mm256_load_si256(reinterpret_cast<const __m256i*>(m1))); \
          }                                                                                                                                                                                       \
        }                                                                                                                                                                                         \
        const __m256 f = _mm256_load_ps(scale + 8 * h);                                                                                                                                           \
        for (int m = 0; m < n; m++) {                                                                                                                                                             \
          acc[m][c % ks][h] = _mm256_fmadd_ps(f, sum[m], acc[m][c % ks][h]);                                                                                                                      \
          if constexpr (kLeast<kT>) acc[m][c % ks][h] = _mm256_fmadd_ps(_mm256_load_ps(least + 8 * h), low[m], acc[m][c % ks][h]);                                                                \
        }                                                                                                                                                                                         \
      }                                                                                                                                                                                           \
    }                                                                                                                                                                                             \
    for (int m = 0; m < n; m++)                                                                                                                                                                   \
      for (int h = 0; h < 2; h++) {                                                                                                                                                               \
        __m256 y = _mm256_setzero_ps();                                                                                                                                                           \
        for (int k = 0; k < ks; k++) y = _mm256_add_ps(y, acc[m][k][h]);                                                                                                                          \
        _mm256_storeu_ps(out[m] + (t - t0) * 16 + 8 * h, y);                                                                                                                                      \
      }                                                                                                                                                                                           \
  }

template <GgType kT>
NC_TARGET("avx2,fma,f16c") void rows_avx2(const uint8_t* w, int K, int t0, int t1, int n, const int8_t* const* q, const float* const* ds, float* const* out) {
  NC_ROWS_BODY(Maddubs::dot)
}
template <GgType kT>
NC_TARGET("avx2,fma,f16c,avxvnni") void rows_vnni(const uint8_t* w, int K, int t0, int t1, int n, const int8_t* const* q, const float* const* ds, float* const* out) {
  NC_ROWS_BODY(Vnni::dot)
}

// ---- a second matrix by columns (cpu_gguf.h)

constexpr int kRowsAt = kGgColRows;  // rows of a piece
template <GgType kT>
constexpr bool kColumns = kT != GgType::kQ5K && kT != GgType::kQ6K;  // (values of up to 4 bits)
template <GgType kT>
constexpr int kParts = kTwo<kT> ? 2 : 1;
template <GgType kT>
constexpr int kHead = kParts<kT> * (kLeast<kT> ? 2 : 1) * kRowsAt;
template <GgType kT>
constexpr int kBlock = kHead<kT> + 32 * kRowsAt / 2;  // 32 columns: the scales' integers, the minima's, then the codes
template <GgType kT>
constexpr int kFactors = (kLeast<kT> ? 8 : 4) * kRowsAt;
template <GgType kT>
constexpr int kColChunk = kFactors<kT> + 8 * kBlock<kT>;  // 256: the units' factors (and the minima's, negative), then the blocks

// A code is the value's magnitude's index, + 8 of a negative one (IQ4: the code it has).
template <GgType kT>
NC_TARGET("avx2") NC_INLINE __m256i code_of(const Codes& c) {
  if constexpr (kT == GgType::kIQ4XS) {
    // (the 16 values ascend: how many are smaller)
    static constexpr int8_t v[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    __m256i n = _mm256_setzero_si256();
    for (int i = 0; i < 15; i++) n = _mm256_sub_epi8(n, _mm256_cmpgt_epi8(c.sign, _mm256_set1_epi8(v[i])));
    return n;
  } else if constexpr (kT == GgType::kQ2K || kT == GgType::kQ4K) {
    return c.mag;
  } else if constexpr (kT == GgType::kQ3K) {
    return _mm256_add_epi8(c.sign, _mm256_set1_epi8(4));
  } else if constexpr (kT == GgType::kIQ1S || kT == GgType::kIQ1M) {  // (-9, -7, -1, 1, 7, 9)
    return _mm256_srli_epi16(_mm256_and_si256(_mm256_add_epi8(c.sign, _mm256_set1_epi8(9)), _mm256_set1_epi8(0x1E)), 1);
  } else if constexpr (kT == GgType::kMXFP4) {
    return _mm256_add_epi8(_mm256_sign_epi8(_mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_setr_epi8(0, 1, 2, 3, 4, 0, 5, 0, 6, 0, 0, 0, 7, 0, 0, 0)), c.mag), c.sign), _mm256_set1_epi8(7));
  } else {
    constexpr int sh = kT == GgType::kIQ3XXS ? 3 : kT == GgType::kIQ3S ? 1 : 4;
    return _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(c.mag, sh), _mm256_set1_epi8(7)), _mm256_and_si256(_mm256_cmpgt_epi8(_mm256_setzero_si256(), c.sign), _mm256_set1_epi8(8)));
  }
}
template <GgType kT>
NC_TARGET("avx2") NC_INLINE __m128i values_of() {
  if constexpr (kT == GgType::kIQ4XS) return _mm_setr_epi8(-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113);
  else if constexpr (kT == GgType::kIQ3XXS) return _mm_setr_epi8(4, 12, 20, 28, 36, 44, 52, 62, -4, -12, -20, -28, -36, -44, -52, -62);
  else if constexpr (kT == GgType::kIQ3S) return _mm_setr_epi8(1, 3, 5, 7, 9, 11, 13, 15, -1, -3, -5, -7, -9, -11, -13, -15);
  else if constexpr (kT == GgType::kQ2K || kT == GgType::kQ4K) return _mm_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
  else if constexpr (kT == GgType::kQ3K) return _mm_setr_epi8(-4, -3, -2, -1, 0, 1, 2, 3, 0, 0, 0, 0, 0, 0, 0, 0);
  else if constexpr (kT == GgType::kIQ1S || kT == GgType::kIQ1M) return _mm_setr_epi8(-9, -7, 0, 0, -1, 1, 0, 0, 7, 9, 0, 0, 0, 0, 0, 0);
  else if constexpr (kT == GgType::kMXFP4) return _mm_setr_epi8(-12, -8, -6, -4, -3, -2, -1, 0, 1, 2, 3, 4, 6, 8, 12, 0);
  else return _mm_setr_epi8(8, 25, 43, 0, 0, 0, 0, 0, -8, -25, -43, 0, 0, 0, 0, 0);
}
// 16 rows of 16 bytes -> 16 columns
NC_TARGET("avx2") NC_INLINE void transpose16(const __m128i* r, __m128i* c) {
  __m128i a[16], b[16];
  for (int i = 0; i < 8; i++) a[2 * i] = _mm_unpacklo_epi8(r[i], r[i + 8]), a[2 * i + 1] = _mm_unpackhi_epi8(r[i], r[i + 8]);
  for (int i = 0; i < 8; i++) b[2 * i] = _mm_unpacklo_epi8(a[i], a[i + 8]), b[2 * i + 1] = _mm_unpackhi_epi8(a[i], a[i + 8]);
  for (int i = 0; i < 8; i++) a[2 * i] = _mm_unpacklo_epi8(b[i], b[i + 8]), a[2 * i + 1] = _mm_unpackhi_epi8(b[i], b[i + 8]);
  for (int i = 0; i < 8; i++) c[2 * i] = _mm_unpacklo_epi8(a[i], a[i + 8]), c[2 * i + 1] = _mm_unpackhi_epi8(a[i], a[i + 8]);
}
// Piece p of matrix w (the device's tiles).
template <GgType kT>
NC_TARGET("avx2,fma,f16c") void to_columns(const uint8_t* w, int K, int p, uint8_t* o) {
  constexpr int U = gg_unit_bytes(kT);
  const int chunks = K / 256;
  auto unit = [&](int row, int c) { return w + ((int64_t(p * kRowsAt + row) / 16 * chunks + c) * 16 + row % 16) * U; };
  for (int c = 0; c < chunks; c++, o += kColChunk<kT>) {
    for (int r = 0; r < kRowsAt; r++) {
      const float f = factor<kT>(unit(r, c)), l = -f16(u16(unit(r, c) + kMinAt<kT>));
      memcpy(o + 4 * r, &f, 4);
      if constexpr (kLeast<kT>) memcpy(o + 4 * (kRowsAt + r), &l, 4);
    }
    for (int u = 0; u < 8; u++) {
      uint8_t* b = o + kFactors<kT> + u * kBlock<kT>;
      alignas(32) uint8_t m[kRowsAt][32];
      for (int r = 0; r < kRowsAt; r++) {
        int32_t v[4] = {0, 0, 0, 0};
        _mm256_store_si256(reinterpret_cast<__m256i*>(m[r]), code_of<kT>(decode<kT>(unit(r, c), u, v, v + 1, v + 2, v + 3)));
        for (int k = 0; k < kParts<kT>; k++) {
          b[k * kRowsAt + r] = uint8_t(v[k]);
          if constexpr (kLeast<kT>) b[(kParts<kT> + k) * kRowsAt + r] = uint8_t(v[2 + k]);
        }
      }
      b += kBlock<kT> - 32 * kRowsAt / 2;
      // Byte k of a column's half h: rows 64 h + 8 (k % 16 / 4) + k % 4 + 4 (k / 16), and in the high bits 32 on
      for (int at = 0; at < kRowsAt / 32; at++)
        for (int j = 0; j < 32; j += 16) {
          __m128i in[2][16], col[2][16];
          for (int l = 0; l < 2; l++)
            for (int i = 0; i < 16; i++) in[l][i] = _mm_load_si128(reinterpret_cast<const __m128i*>(m[at * 32 + i / 4 * 8 + 4 * l + i % 4] + j));
          transpose16(in[0], col[0]), transpose16(in[1], col[1]);
          for (int i = 0; i < 16; i++) {
            __m256i* to = reinterpret_cast<__m256i*>(b + (j + i) * (kRowsAt / 2) + at / 2 * 32);
            const __m256i v = _mm256_inserti128_si256(_mm256_castsi128_si256(col[0][i]), col[1][i], 1);
            _mm256_storeu_si256(to, at % 2 ? _mm256_or_si256(_mm256_loadu_si256(to), _mm256_slli_epi16(v, 4)) : v);
          }
        }
    }
  }
}

// A piece by a row of activations >= 0 (q, their scales d): the columns of those other than 0. The sums of NC_ROWS_BODY.
#define NC_COLUMNS_BODY(ADD)                                                                                                                                                                                             \
  constexpr int kG = kRowsAt / 8, kAhead = 3, kFirst = kHead<kT>;                                                                                                                                                        \
  const __m256i lut = _mm256_broadcastsi128_si256(values_of<kT>()), low = _mm256_set1_epi8(15);                                                                                                                          \
  const int chunks = K / 256, ks = gg_ks(chunks), blocks = K / 32;                                                                                                                                                       \
  auto block = [&](int b) { return w + int64_t(b / 8) * kColChunk<kT> + kFactors<kT> + b % 8 * kBlock<kT>; };                                                                                                            \
  uint32_t some[256];                                                                                                                                                                                                    \
  for (int b = 0; b < blocks; b++)                                                                                                                                                                                       \
    some[b] = ~uint32_t(_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + b * 32)), _mm256_setzero_si256())));                                                              \
  __m256 acc[8][kG];                                                                                                                                                                                                     \
  for (int k = 0; k < ks; k++)                                                                                                                                                                                           \
    for (auto& v : acc[k]) v = _mm256_setzero_ps();                                                                                                                                                                      \
  for (int c = 0; c < chunks; c++) {                                                                                                                                                                                     \
    __m256 y[kG], l[kG];                                                                                                                                                                                                 \
    for (auto& v : y) v = _mm256_setzero_ps();                                                                                                                                                                           \
    for (auto& v : l) v = _mm256_setzero_ps();                                                                                                                                                                           \
    for (int b = c * 8; b < c * 8 + 8; b++) {                                                                                                                                                                            \
      if (b + kAhead < blocks && some[b + kAhead]) {                                                                                                                                                                     \
        const char* p = reinterpret_cast<const char*>(block(b + kAhead));                                                                                                                                                \
        for (int i = 0; i < kFirst; i += 64) _mm_prefetch(p + i, _MM_HINT_T0);                                                                                                                                           \
        for (uint32_t m = some[b + kAhead]; m; m &= m - 1) _mm_prefetch(p + kFirst + kRowsAt / 2 * NC_CTZ(m), _MM_HINT_T0);                                                                                              \
      }                                                                                                                                                                                                                  \
      if (!some[b]) continue;                                                                                                                                                                                            \
      const uint8_t* p = block(b);                                                                                                                                                                                       \
      __m256i z[kG];                                                                                                                                                                                                     \
      for (auto& v : z) v = _mm256_setzero_si256();                                                                                                                                                                      \
      for (int part = 0; part < (kTwo<kT> ? 2 : 1); part++) {                                                                                                                                                            \
        __m256i sum[kG];                                                                                                                                                                                                 \
        for (auto& v : sum) v = _mm256_setzero_si256();                                                                                                                                                                  \
        for (uint32_t m = kTwo<kT> ? (part ? some[b] & 0xFFFF0000u : some[b] & 0xFFFFu) : some[b]; m;) {                                                                                                                 \
          int at[4];                                                                                                                                                                                                     \
          uint32_t x = 0;                                                                                                                                                                                                \
          for (int k = 0; k < 4; k++) {                                                                                                                                                                                  \
            at[k] = m ? NC_CTZ(m) : at[0];                                                                                                                                                                               \
            if (m) x |= uint32_t(uint8_t(q[b * 32 + at[k]])) << (8 * k);                                                                                                                                                 \
            m &= m - 1;                                                                                                                                                                                                  \
          }                                                                                                                                                                                                              \
          const __m256i a = _mm256_set1_epi32(int(x));                                                                                                                                                                   \
          for (int h = 0; h < 2; h++) {                                                                                                                                                                                  \
            __m256i v[4];                                                                                                                                                                                                \
            for (int k = 0; k < 4; k++) v[k] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + kFirst + kRowsAt / 2 * at[k] + 32 * h));                                                                          \
            for (int n = 0; n < 2; n++) {                                                                                                                                                                                \
              __m256i g[4];                                                                                                                                                                                              \
              for (int k = 0; k < 4; k++) g[k] = _mm256_shuffle_epi8(lut, _mm256_and_si256(n ? _mm256_srli_epi16(v[k], 4) : v[k], low));                                                                                 \
              const __m256i e0 = _mm256_unpacklo_epi8(g[0], g[1]), e1 = _mm256_unpackhi_epi8(g[0], g[1]);                                                                                                                \
              const __m256i f0 = _mm256_unpacklo_epi8(g[2], g[3]), f1 = _mm256_unpackhi_epi8(g[2], g[3]);                                                                                                                \
              __m256i* s = sum + 8 * h + 4 * n;                                                                                                                                                                          \
              s[0] = ADD(s[0], a, _mm256_unpacklo_epi16(e0, f0)), s[1] = ADD(s[1], a, _mm256_unpackhi_epi16(e0, f0));                                                                                                    \
              s[2] = ADD(s[2], a, _mm256_unpacklo_epi16(e1, f1)), s[3] = ADD(s[3], a, _mm256_unpackhi_epi16(e1, f1));                                                                                                    \
            }                                                                                                                                                                                                            \
          }                                                                                                                                                                                                              \
        }                                                                                                                                                                                                                \
        if constexpr (kPower<kT>)                                                                                                                                                                                        \
          for (int g = 0; g < kG; g++) z[g] = sum[g];                                                                                                                                                                    \
        else                                                                                                                                                                                                             \
          for (int g = 0; g < kG; g++)                                                                                                                                                                                   \
            z[g] = _mm256_add_epi32(z[g], _mm256_mullo_epi32(sum[g], _mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p + part * kRowsAt + 8 * g)))));                                              \
      }                                                                                                                                                                                                                  \
      const __m256 x = _mm256_set1_ps(d[b]);                                                                                                                                                                             \
      for (int g = 0; g < kG; g++) {                                                                                                                                                                                     \
        __m256 v = _mm256_cvtepi32_ps(z[g]), s;                                                                                                                                                                          \
        if constexpr (kPower<kT>) powers(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p + 8 * g))), &s), v = _mm256_mul_ps(s, v);                                                                   \
        y[g] = _mm256_fmadd_ps(x, v, y[g]);                                                                                                                                                                              \
      }                                                                                                                                                                                                                  \
      if constexpr (kLeast<kT>) {                                                                                                                                                                                        \
        int s0, s1;                                                                                                                                                                                                      \
        code_sums(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + b * 32)), &s0, &s1);                                                                                                                           \
        const uint8_t* m = p + kParts<kT> * kRowsAt;                                                                                                                                                                     \
        const __m256 xs = _mm256_set1_ps(kTwo<kT> ? d[b] : d[b] * float(s0 + s1));                                                                                                                                       \
        for (int g = 0; g < kG; g++) {                                                                                                                                                                                   \
          __m256i v = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(m + 8 * g)));                                                                                                                \
          if constexpr (kTwo<kT>)                                                                                                                                                                                        \
            v = _mm256_add_epi32(_mm256_mullo_epi32(v, _mm256_set1_epi32(s0)), _mm256_mullo_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(m + kRowsAt + 8 * g))), _mm256_set1_epi32(s1))); \
          l[g] = _mm256_fmadd_ps(xs, _mm256_cvtepi32_ps(v), l[g]);                                                                                                                                                       \
        }                                                                                                                                                                                                                \
      }                                                                                                                                                                                                                  \
    }                                                                                                                                                                                                                    \
    const float* f = reinterpret_cast<const float*>(w + int64_t(c) * kColChunk<kT>);                                                                                                                                     \
    for (int g = 0; g < kG; g++) acc[c % ks][g] = _mm256_fmadd_ps(_mm256_loadu_ps(f + 8 * g), y[g], acc[c % ks][g]);                                                                                                     \
    if constexpr (kLeast<kT>)                                                                                                                                                                                            \
      for (int g = 0; g < kG; g++) acc[c % ks][g] = _mm256_fmadd_ps(_mm256_loadu_ps(f + kRowsAt + 8 * g), l[g], acc[c % ks][g]);                                                                                         \
  }                                                                                                                                                                                                                      \
  for (int g = 0; g < kG; g++) {                                                                                                                                                                                         \
    __m256 y = _mm256_setzero_ps();                                                                                                                                                                                      \
    for (int k = 0; k < ks; k++) y = _mm256_add_ps(y, acc[k][g]);                                                                                                                                                        \
    _mm256_storeu_ps(out + 8 * g, y);                                                                                                                                                                                    \
  }
#define NC_ADD_MADDUBS(s, u, v) _mm256_add_epi32(s, _mm256_madd_epi16(_mm256_maddubs_epi16(u, v), _mm256_set1_epi16(1)))
template <GgType kT>
NC_TARGET("avx2,fma,f16c") void columns_avx2(const uint8_t* w, int K, const int8_t* q, const float* d, float* out) { NC_COLUMNS_BODY(NC_ADD_MADDUBS) }
template <GgType kT>
NC_TARGET("avx2,fma,f16c,avxvnni") void columns_vnni(const uint8_t* w, int K, const int8_t* q, const float* d, float* out) { NC_COLUMNS_BODY(_mm256_dpbusd_avx_epi32) }

}  // namespace

#define NC_GG_CPU_TYPES(X) X(GgType::kIQ2XXS) X(GgType::kIQ2XS) X(GgType::kIQ2S) X(GgType::kIQ3XXS) X(GgType::kIQ3S) X(GgType::kIQ4XS) \
  X(GgType::kIQ1S) X(GgType::kIQ1M) X(GgType::kQ2K) X(GgType::kQ3K) X(GgType::kQ4K) X(GgType::kQ5K) X(GgType::kQ6K) X(GgType::kMXFP4)

bool gg_cpu_supported(GgType t) {
  switch (t) {
#define NC_CASE(T) case T:
    NC_GG_CPU_TYPES(NC_CASE)
#undef NC_CASE
      return true;
    default: return false;
  }
}

void gg_cpu_rows(GgType t, bool vnni, const uint8_t* w, int K, int t0, int t1, int n, const int8_t* const* q, const float* const* d,
                 float* const* out) {
  switch (t) {
#define NC_CASE(T) \
  case T: (vnni ? rows_vnni<T> : rows_avx2<T>)(w, K, t0, t1, n, q, d, out); return;
    NC_GG_CPU_TYPES(NC_CASE)
#undef NC_CASE
    default: return;
  }
}

int64_t gg_columns_bytes(GgType t, int K) {
  switch (t) {
#define NC_CASE(T) \
  case T: return kColumns<T> ? int64_t(K / 256) * kColChunk<T> : 0;
    NC_GG_CPU_TYPES(NC_CASE)
#undef NC_CASE
    default: return 0;
  }
}
void gg_to_columns(GgType t, const uint8_t* w, int K, int p, uint8_t* o) {
  switch (t) {
#define NC_CASE(T) \
  case T: \
    if constexpr (kColumns<T>) to_columns<T>(w, K, p, o); \
    return;
    NC_GG_CPU_TYPES(NC_CASE)
#undef NC_CASE
    default: return;
  }
}
void gg_cpu_columns(GgType t, bool vnni, const uint8_t* w, int K, const int8_t* q, const float* d, float* out) {
  switch (t) {
#define NC_CASE(T) \
  case T: \
    if constexpr (kColumns<T>) (vnni ? columns_vnni<T> : columns_avx2<T>)(w, K, q, d, out); \
    return;
    NC_GG_CPU_TYPES(NC_CASE)
#undef NC_CASE
    default: return;
  }
}

}  // namespace q27::nc
