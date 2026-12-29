// Routed experts in NVFP4 (GgType::kNVFP4, gguf.cu's tiles) on NVFP4 activations: one FP4 tensor core MMA per 64
// input values, for long prompt passes. (Few tokens and short passes run gguf_moe.cu's kernels on q8_1 activations:
// less rounding of the activations, and there the weights' reads set the time, not the products.)
//
// Activations (quant_moe_fp4): a row has one fp32 scale (its largest value at the block scale 256), an E4M3 scale per
// 16 values and E2M1 codes, in the order of the weights' tiles (gg_rearrange), which is the MMA's: in 8 values, byte i
// holds the values i (low nibble) and i + 4, so that ldmatrix loads both operands. With two terms a row is the sum of two such rows with the same fp32 scale, the second the
// quantization of what the first leaves (skinny_a4x2.cu does the same for the lm_head): twice the products for about
// the q8_1 activations' accuracy.
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <type_traits>

#include "common.h"
#include "kernels.h"
#include "launch.cuh"
#include "mma.cuh"

namespace q27 {
namespace {

constexpr int kU = gg_unit_bytes(GgType::kNVFP4);  // a row's 256 values: 16 scales, then the codes (gg_rearrange)
constexpr int kRows = 256, kToks = 128;           // a CTA's outputs and tokens (activation rows: tokens x terms)
constexpr int kWN = 4, kWM = 4, kWarps = kWN * kWM;  // a warp: 64 outputs x 32 tokens
constexpr int kMT = kRows / kWN / 16;
constexpr int kStageK = 128, kPerChunk = 256 / kStageK;
constexpr int kWCodes = kRows * kStageK / 2, kWScales = kRows * 16;
constexpr int kSmem = 2 * (kWCodes + kWScales + 2 * kToks * (kStageK / 2 + 16));  // 80 KiB

__device__ __forceinline__ uint32_t e2m1x2(float lo, float hi) {
  uint16_t r;
  asm("{\n .reg .b8 t;\n cvt.rn.satfinite.e2m1x2.f32 t, %1, %2;\n cvt.u16.u8 %0, t;\n}" : "=h"(r) : "f"(hi), "f"(lo));
  return r & 0xFFu;
}
__device__ __forceinline__ float2 e2m1x2_values(uint32_t codes) {  // (low nibble: .x)
  uint32_t r;
  asm("{ .reg .b8 lo;\n  cvt.u8.u16 lo, %1;\n  cvt.rn.f16x2.e2m1x2 %0, lo; }\n" : "=r"(r) : "h"(uint16_t(codes)));
  return __half22float2(*reinterpret_cast<const __half2*>(&r));
}

__device__ __forceinline__ float4 load4(const float* p) { return *reinterpret_cast<const float4*>(p); }
__device__ __forceinline__ float4 load4(const bf16* p) {
  const uint2 w = *reinterpret_cast<const uint2*>(p);
  return make_float4(__uint_as_float(w.x << 16), __uint_as_float(w.x & 0xffff0000u), __uint_as_float(w.y << 16),
                     __uint_as_float(w.y & 0xffff0000u));
}

// Block `block` (16 values v, the largest magnitude am) of a row in kTerms terms, codes at q [terms][K / 2] and scales at
// sf [terms][K / 16], in the row's scale s. v becomes what the terms leave but the last.
template <int kTerms>
__device__ __forceinline__ void fp4_block(float (&v)[16], float am, float s, uint8_t* q, uint8_t* sf, int K, int block) {
#pragma unroll
  for (int z = 0; z < kTerms; z++) {
    if (z) {
      am = 0.f;
#pragma unroll
      for (int k = 0; k < 16; k++) am = fmaxf(am, fabsf(v[k]));
    }
    const __nv_fp8_storage_t c = __nv_cvt_float_to_fp8(s > 0.f ? am / (6.f * s) : 0.f, __NV_SATFINITE, __NV_E4M3);
    const float f = float(__half(__nv_cvt_fp8_to_halfraw(c, __NV_E4M3))) * s;
    const float inv = f != 0.f ? 1.f / f : 0.f;
    uint32_t w[2] = {0u, 0u};
#pragma unroll
    for (int i = 0; i < 8; i++) {
      const int k = i / 4 * 8 + i % 4;
      const uint32_t e = e2m1x2(v[k] * inv, v[k + 4] * inv);
      w[i / 4] |= e << (8 * (i % 4));
      if (z + 1 < kTerms) {
        const float2 d = e2m1x2_values(e);
        v[k] = fmaf(-d.x, f, v[k]), v[k + 4] = fmaf(-d.y, f, v[k + 4]);
      }
    }
    reinterpret_cast<uint2*>(q + int64_t(z) * (K / 2))[block] = make_uint2(w[0], w[1]);
    sf[int64_t(z) * (K / 16) + block] = c;
  }
}

// A warp a row: kNb blocks of 16 values per lane. up: x = silu(x) * up first.
template <int kNb, bool kGlu, int kTerms, typename E>
__global__ void __launch_bounds__(256) quant_moe_fp4_kernel(const E* x, const E* up, int64_t ld, int rows,
                                                             uint8_t* q, uint8_t* sf, float* g) {
  pdl_trigger();
  pdl_wait();
  const int64_t row = int64_t(blockIdx.x) * 8 + threadIdx.x / 32;
  const int lane = threadIdx.x % 32, K = kNb * 512;
  if (row >= rows) return;
  float v[kNb][16], am[kNb], all = 0.f;
#pragma unroll
  for (int b = 0; b < kNb; b++) {
    const int64_t at = row * ld + (lane + 32 * b) * 16;
    am[b] = 0.f;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      float4 a = load4(x + at + 4 * j);
      if constexpr (kGlu) {
        const float4 u = load4(up + at + 4 * j);
        a.x = a.x / (1.f + expf(-a.x)) * u.x, a.y = a.y / (1.f + expf(-a.y)) * u.y;
        a.z = a.z / (1.f + expf(-a.z)) * u.z, a.w = a.w / (1.f + expf(-a.w)) * u.w;
      }
      v[b][4 * j] = a.x, v[b][4 * j + 1] = a.y, v[b][4 * j + 2] = a.z, v[b][4 * j + 3] = a.w;
      am[b] = fmaxf(am[b], fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w))));
    }
    all = fmaxf(all, am[b]);
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) all = fmaxf(all, __shfl_xor_sync(0xffffffffu, all, o));
  const float s = all > 0.f ? all * (1.f / 1536.f) : 1.f;  // (6 * 256)
  if (lane == 0) g[row] = s;
#pragma unroll
  for (int b = 0; b < kNb; b++)
    fp4_block<kTerms>(v[b], am[b], s, q + row * kTerms * (K / 2), sf + row * kTerms * (K / 16), K, lane + 32 * b);
}

struct Fp4MoeParams {
  int A, N, K, chunks;
  const uint8_t *q, *sf;      // activation rows [rows][terms][K / 2], [rows][terms][K / 16]
  const float* g;             // [rows]
  const int32_t* map;         // the activation row of assignment row m (null: m)
  const int4* tiles;          // {expert, first row, end row, 0}; expert -1: none
  const uint8_t* w;
  int64_t wstride;
  const uint8_t* const* wtab;  // (or null) the experts' placement
  void* d;                    // [A][N], fp32 or BF16; or the tokens' sums (Fp4Sum)
  const int32_t* tok;         // (sums) an assignment row's token
  const uint8_t* w2;          // (Fp4Glu) up; w: gate
  const uint8_t* const* wtab2;
  uint8_t *qo, *so;           // (Fp4Glu) the products as rows in FP4
  float2* part;               // (Fp4Glu) [A][N / 128]
};

// The output type of the tokens' weighted sums over their experts, in place of a row per assignment (a third of the
// memory traffic of a long pass's MoE): 16-bit fixed point in the token's step (moe_sum_steps: no sum can overflow), two
// outputs in an s32, added in L2 with the hardware's bulk reductions. Sums of integers: the same in any order.
// In 32 outputs, word i holds the outputs i (low half) and i + 16.
struct Fp4Sum {
  int32_t v;
};

// The output of gate and up in one kernel: silu(gate) * up as NVFP4 rows [A][terms], a CTA's 128 values of them. Their
// fp32 scale is a power of two of those 128 alone (part[row][x].x; .y: the sum of their squares): moe_sum_steps_kernel
// brings the parts of a row to one scale by the exponents of their E4M3 scales.
struct Fp4Glu {
  int32_t v;
};
// E4M3 scales (four) times 2^-n (n <= 15); 0 where that is less than the least exponent.
__device__ __forceinline__ uint32_t e4m3x4_down(uint32_t x, uint32_t n) {
  const uint32_t y = (x | 0x80808080u) - n * 0x08080808u;
  return y & (((y >> 7) & 0x01010101u) * 0x7Fu);
}

// CTA (row block x, tile y): 256 outputs of a tile's expert x up to 128 tokens, one CTA a SM. What sets the time of a
// long pass is energy, and of that the weights' way from L2 through shared memory to the registers is as much as the
// products: the tile is as large as the registers allow (64 outputs x 64 rows a warp with two terms), and the tokens past
// its end cost no products. 128 values of K at a time (2 MMA steps) move through a ring of shared memory. An output's
// arithmetic (K in order) does not depend on the tile.
template <int kTerms, typename E>
__global__ void __launch_bounds__(kWarps * 32, 1) moe_fp4_kernel(Fp4MoeParams p) {
  extern __shared__ __align__(16) uint8_t smem[];
  pdl_trigger();
  pdl_wait();
  // Staged row r: warp column r / kWR, its n8 tile r % kWR / 8 (the first term's tiles, then the second's), token r % 8.
  constexpr int kR = kToks * kTerms, kWR = kR / kWM, kWT = kToks / kWM, kTN = kWT / 8, kNR = kWR / 8;
  constexpr int kACodes = kR * kStageK / 2, kAScales = kR * 16;
  const int4 tl = p.tiles[blockIdx.y];
  if (tl.x < 0) return;
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, g = lane / 4, t = lane % 4;
  const int wn = warp % kWN, wm = warp / kWN;
  constexpr bool kSum = std::is_same_v<E, Fp4Sum>, kGlu = std::is_same_v<E, Fp4Glu>;
  // (Fp4Glu: a warp's first 32 rows are gate's, the others up's for the same outputs)
  constexpr int kOut = kGlu ? kRows / 2 : kRows;
  const int m0 = tl.y, M = min(tl.z - tl.y, kToks), row0 = blockIdx.x * kOut, stages = p.chunks * kPerChunk;
  const uint8_t* W = (p.wtab ? p.wtab[tl.x] : p.w + tl.x * p.wstride) + int64_t(row0) * p.chunks * kU;
  const uint8_t* W2 = kGlu ? (p.wtab2 ? p.wtab2[tl.x] : p.w2 + tl.x * p.wstride) + int64_t(row0) * p.chunks * kU : nullptr;
  auto unit = [&](int r, int c) {  // staged weight row r's values of chunk c
    const int gr = r / 16;
    const uint8_t* m = kGlu && gr % kMT >= kMT / 2 ? W2 : W;
    const int go = kGlu ? gr / kMT * (kMT / 2) + gr % (kMT / 2) : gr;
    return m + (int64_t(go) * p.chunks + c) * 16 * kU + (r % 16) * kU;
  };
  auto real = [&](int r) { return kGlu || kSum || row0 + r < p.N; };
  const uint32_t sbase = uint32_t(__cvta_generic_to_shared(smem));
  // The rings, two slots each: the weights' codes (a stage), their scales (a chunk of 2 stages), the rows' codes, scales.
  constexpr int kOffWS = 2 * kWCodes, kOffA = kOffWS + 2 * kWScales, kOffAS = kOffA + 2 * kACodes;
  static_assert(kOffAS + 2 * kAScales <= kSmem, "moe_fp4: shared memory");
  auto token = [&](int r) { return r / kWR * kWT + r % kWR % kWT; };
  auto src_row = [&](int r) {
    const int m = m0 + min(token(r), M - 1);
    return int64_t(p.map ? p.map[m] : m) * kTerms + r % kWR / kWT;
  };
  constexpr int kPer = kACodes / 16 / (kWarps * 32);  // a thread's pieces of the rows' codes (at least 1)
  static_assert(kPer * kWarps * 32 * 16 == kACodes && kR <= kWarps * 32, "moe_fp4: the rows' pieces");
  const int64_t srow = tid < kR ? src_row(tid) : 0;
  // A thread copies piece tid % 4 (16 bytes) of the rows tid / 4 + 128 i, codes of both operands: the addresses but for
  // the stage's part. (Opaque: the compiler worked them out again at every stage, most of the loop's instructions.)
  constexpr int kPerThread = kWarps * 32 / 4, kWPer = kRows / kPerThread;
  uint32_t dst = (tid / 4) * 64 + 16 * ((tid % 4) ^ ((tid / 8) & 3)), arow[kPer];
  const uint8_t* wsrc = unit(tid / 4, 0) + 16 + 16 * (tid % 4);
  const int64_t wnext = int64_t(kGlu ? kPerThread / 32 : kPerThread / 16) * p.chunks * 16 * kU;  // (128 rows on)
#pragma unroll
  for (int i = 0; i < kPer; i++) arow[i] = uint32_t(src_row(tid / 4 + i * kPerThread) * (p.K / 2) + 16 * (tid % 4));
  auto issue = [&](int st) {
    if (st >= stages) return;
    const int c = st / kPerChunk, half = st % kPerChunk;
    const uint32_t wat = c * (16 * kU) + 64 * half;
#pragma unroll
    for (int i = 0; i < kWPer; i++)
      cp_async16z(sbase + (st % 2) * kWCodes + i * (kPerThread * 64) + dst, wsrc + (wat + i * wnext),
                  real(tid / 4 + i * kPerThread));
#pragma unroll
    for (int i = 0; i < kPer; i++)
      cp_async16z(sbase + kOffA + (st % 2) * kACodes + i * (kPerThread * 64) + dst, p.q + arow[i] + st * (kStageK / 2),
                  token(tid / 4 + i * kPerThread) < M);
    if (half) return;
    if (tid < kRows)
      cp_async16z(sbase + kOffWS + (c % 2) * kWScales + 16 * tid, unit(tid, c), real(tid));
    if (tid < kR)
      cp_async16z(sbase + kOffAS + (c % 2) * kAScales + 16 * tid, p.sf + srow * (p.K / 16) + 16 * c, token(tid) < M);
  };
  issue(0);
  cp_commit();
  const int tiles = min(max(M - wm * kWT + 7, 0) / 8, kTN);  // this warp's n8 tiles with tokens
  float acc[kMT][kTN][4];
#pragma unroll
  for (int mt = 0; mt < kMT; mt++)
#pragma unroll
    for (int nt = 0; nt < kTN; nt++) acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.f;
  float gw = 0.f, gw2 = 0.f;
  // This lane's rows for ldmatrix (matrix lane / 8, its row lane % 8) at step h = 0 of the first m16 / n8 pair of tiles:
  // the other step's piece is the swizzled one's bit 1 flipped.
  const int mi = lane / 8, ra = (mi % 2) * 8 + lane % 8, rb = (mi / 2) * 8 + lane % 8;
  uint32_t wl = wn * (kRows / kWN) * 64 + ra * 64 + 16 * ((mi / 2) ^ ((ra >> 1) & 3));
  uint32_t al = wm * kWR * 64 + rb * 64 + 16 * ((mi % 2) ^ ((rb >> 1) & 3));
  uint32_t sal = wn * (kRows / kWN) * 16 + (g + 8 * (t % 2)) * 16, sbl = wm * kWR * 16 + g * 16;  // (their scales)
#pragma unroll 1
  for (int st = 0; st < stages; st++) {
    asm volatile("" : "+r"(dst), "+l"(wsrc), "+r"(wl), "+r"(al), "+r"(sal), "+r"(sbl));
    const int c = st / kPerChunk, half = st % kPerChunk;
    cp_wait<0>();
    __syncthreads();
    issue(st + 1);
    cp_commit();
    const uint32_t wst = sbase + (st % 2) * kWCodes, ast = sbase + kOffA + (st % 2) * kACodes;
    const uint8_t* wsf = smem + kOffWS + (c % 2) * kWScales + 8 * half;
    const uint8_t* asf = smem + kOffAS + (c % 2) * kAScales + 8 * half;
    if (st == 0) {  // the expert's scale, from the sign bits of a unit's 16 scales (gg_rearrange)
      auto scale = [](const uint32_t* u) {
        uint32_t h = 0;
#pragma unroll
        for (int i = 0; i < 4; i++) h |= ((((u[i] >> 7) & 0x01010101u) * 0x10204080u) >> 28) << (4 * i);
        return __half2float(__ushort_as_half(uint16_t(h))) * 0x1p-12f;
      };
      const uint8_t* ws = wsf + wn * (kRows / kWN) * 16;
      gw = scale(reinterpret_cast<const uint32_t*>(ws));
      if constexpr (kGlu) gw2 = scale(reinterpret_cast<const uint32_t*>(ws + kMT / 2 * 16 * 16));
    }
    if (tiles == 0) continue;
#pragma unroll
    for (int h = 0; h < kStageK / 64; h++) {
      uint32_t a[kMT][4], sa[kMT];
#pragma unroll
      for (int mt = 0; mt < kMT; mt++) {
        // (word j: row g + 8 (j % 2), the 32 values of sub-block 2 h + j / 2)
        ldsm_x4(a[mt], wst + (wl ^ (32 * h)) + mt * 1024);
        sa[mt] = *reinterpret_cast<const uint32_t*>(wsf + sal + mt * 256 + 4 * h) & 0x7F7F7F7Fu;
      }
#pragma unroll
      for (int np = 0; np < kNR / 2; np++) {
        if (2 * np % kTN >= tiles) continue;
        uint32_t b[4];
        ldsm_x4(b, ast + (al ^ (32 * h)) + np * 1024);
#pragma unroll
        for (int i = 0; i < 2; i++) {
          const uint32_t sb = *reinterpret_cast<const uint32_t*>(asf + sbl + (2 * np + i) * 128 + 4 * h);
#pragma unroll
          for (int mt = 0; mt < kMT; mt++)
            mma_fp4_16864(acc[mt][(2 * np + i) % kTN], a[mt], b + 2 * i, sa[mt], sb);
        }
      }
    }
  }
  cp_wait<0>();
  __syncthreads();
  // The outputs through the rings' memory: a thread stores 16 bytes of a token's row.
  if constexpr (kGlu) {
    static_assert(kToks * kOut * 4 <= kSmem, "moe_fp4: the products' tile");
    float* vals = reinterpret_cast<float*>(smem);
#pragma unroll
    for (int nt = 0; nt < kTN; nt++)
#pragma unroll
      for (int k = 0; k < 2; k++) {
        const int r = wm * kWT + nt * 8 + 2 * t + k;
        if (r >= M) continue;
        const float s = p.g[p.map ? p.map[m0 + r] : m0 + r], sg = 0.5f * gw * s, su = gw2 * s;
        float* o = vals + r * kOut + wn * (kOut / kWN) + g;
#pragma unroll
        for (int mt = 0; mt < kMT / 2; mt++)
#pragma unroll
          for (int j = 0; j < 2; j++) {
            o[mt * 16 + 8 * j] = silu2_approx(acc[mt][nt][2 * j + k] * sg) * (acc[mt + kMT / 2][nt][2 * j + k] * su);
          }
      }
    __syncthreads();
    constexpr int kBlocks = kOut / 16;  // (8 threads a row, a block each)
    for (int i = tid; i < M * kBlocks; i += kWarps * 32) {
      const int r = i / kBlocks, block = i % kBlocks;
      const float4* in = reinterpret_cast<const float4*>(vals + r * kOut + block * 16);
      float v[16], am = 0.f, ss = 0.f;
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const float4 a = in[j];
        v[4 * j] = a.x, v[4 * j + 1] = a.y, v[4 * j + 2] = a.z, v[4 * j + 3] = a.w;
        am = fmaxf(am, fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w))));
        ss += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
      }
      // (the other threads of the row run the loop as often)
      const uint32_t all8 = 0xffu << (lane / kBlocks * kBlocks);
      float all = am;
#pragma unroll
      for (int o = kBlocks / 2; o > 0; o >>= 1) all = fmaxf(all, __shfl_xor_sync(all8, all, o)), ss += __shfl_xor_sync(all8, ss, o);
      // the least power of two at which the largest block scale is at most 256 (0: no value)
      const float top = all * (1.f / 1536.f);
      const float s = top > 0x1p-120f ? __uint_as_float((__float_as_uint(top) + 0x7FFFFFu) & 0x7F800000u) : 0.f;
      const int64_t row = m0 + r;
      if (block == 0) p.part[row * (p.N / kOut) + blockIdx.x] = make_float2(s, ss);
      fp4_block<kTerms>(v, am, s, p.qo + row * kTerms * (p.N / 2), p.so + row * kTerms * (p.N / 16), p.N,
                        blockIdx.x * kBlocks + block);
    }
    return;
  } else if constexpr (kSum) {
    constexpr int kWords = kRows / 2;
    static_assert(kToks * kWords * 4 <= kSmem && kWords * 4 == 512 && kMT % 2 == 0, "moe_fp4: the sums' tile");
    int32_t* sums = reinterpret_cast<int32_t*>(smem);
#pragma unroll
    for (int nt = 0; nt < kTN; nt++)
#pragma unroll
      for (int k = 0; k < 2; k++) {
        const int r = wm * kWT + nt * 8 + 2 * t + k;
        if (r >= M) continue;
        const float s = gw * p.g[m0 + r];
        int32_t* o = sums + r * kWords + wn * (kWords / kWN) + g;
#pragma unroll
        for (int mt = 0; mt < kMT; mt += 2)
#pragma unroll
          for (int j = 0; j < 2; j++) {  // (rounded by the sum with 1.5 x 2^23, whose bits' low half is 0)
            constexpr float kOne = 12582912.f;
            const uint32_t lo = __float_as_uint(fmaf(acc[mt][nt][2 * j + k], s, kOne));
            const uint32_t hi = __float_as_uint(fmaf(acc[mt + 1][nt][2 * j + k], s, kOne));
            o[mt * 8 + 8 * j] = int(lo + (hi << 16) - 0x4B400000u);
          }
      }
    __syncthreads();
    if (lane == 0) {
      for (int r = warp; r < M; r += kWarps)
        asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.s32 [%0], [%1], 512;" ::"l"(
                         static_cast<int32_t*>(p.d) + int64_t(p.tok[m0 + r]) * (p.N / 2) + row0 / 2),
                     "r"(sbase + r * kWords * 4)
                     : "memory");
      asm volatile("cp.async.bulk.commit_group;" ::: "memory");
      asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
    }
    return;
  } else {
  E* out = reinterpret_cast<E*>(smem);
  constexpr int kPart = kToks * kRows * int(sizeof(E)) <= kSmem ? 1 : 2;  // (fp32: half the tokens at a time)
  static_assert(kToks / kPart * kRows * int(sizeof(E)) <= kSmem, "moe_fp4: the outputs' tile");
#pragma unroll
  for (int part = 0; part < kPart; part++) {
    if (part) __syncthreads();
#pragma unroll
    for (int nt = 0; nt < kTN; nt++)
#pragma unroll
      for (int k = 0; k < 2; k++) {
        const int r = wm * kWT + nt * 8 + 2 * t + k, m = m0 + r;
        if (r >= M || r / (kToks / kPart) != part) continue;
        const float s = gw * p.g[p.map ? p.map[m] : m];
        E* o = out + (r % (kToks / kPart)) * kRows + wn * (kRows / kWN) + g;
#pragma unroll
        for (int mt = 0; mt < kMT; mt++)
#pragma unroll
          for (int j = 0; j < 2; j++) {
            const float v = acc[mt][nt][2 * j + k] * s;
            if constexpr (sizeof(E) == 2)
              o[mt * 16 + 8 * j] = __float2bfloat16(v);
            else
              o[mt * 16 + 8 * j] = v;
          }
      }
    __syncthreads();
    constexpr int kPer16 = 16 / sizeof(E), kPieces = kRows / kPer16;
    const int rows = min(M - part * (kToks / kPart), kToks / kPart);
    for (int i = tid; i < rows * kPieces; i += kWarps * 32) {
      const int r = i / kPieces, piece = i % kPieces;
      if (row0 + piece * kPer16 >= p.N) continue;
      *reinterpret_cast<uint4*>(static_cast<E*>(p.d) + int64_t(m0 + part * (kToks / kPart) + r) * p.N + row0 + piece * kPer16) =
          *reinterpret_cast<const uint4*>(out + r * kRows + piece * kPer16);
    }
  }
  }
}

// Block: an expert of N rows; norm[e]: the largest Euclidean norm of a row of its matrix.
__global__ void __launch_bounds__(1024) fp4_expert_norms_kernel(const uint8_t* w, int64_t wstride, const uint8_t* const* tw,
                                                                int N, int chunks, float* norm) {
  __shared__ float best[32];
  const int e = blockIdx.x, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const uint8_t* W = tw ? tw[e] : w + e * wstride;
  float mx = 0.f;
  for (int n = threadIdx.x; n < N; n += blockDim.x) {
    float ss = 0.f;
    uint32_t h = 0;
    for (int c = 0; c < chunks; c++) {
      const uint8_t* u = W + (int64_t(n / 16) * chunks + c) * 16 * kU + (n % 16) * kU;
      const uint4 sw = *reinterpret_cast<const uint4*>(u);
      const uint32_t sf[4] = {sw.x, sw.y, sw.z, sw.w};
      if (c == 0)
        for (int i = 0; i < 4; i++) h |= ((((sf[i] >> 7) & 0x01010101u) * 0x10204080u) >> 28) << (4 * i);
      for (int b = 0; b < 16; b++) {
        const uint2 cw = *reinterpret_cast<const uint2*>(u + 16 + 8 * b);
        const uint8_t f = uint8_t(sf[b / 4] >> (8 * (b % 4))) & 0x7Fu;
        const float sc = float(__half(__nv_cvt_fp8_to_halfraw(__nv_fp8_storage_t(f), __NV_E4M3)));
        float bs = 0.f;
        for (int i = 0; i < 16; i++) {  // (twice the magnitudes 0 0.5 1 1.5 2 3 4 6)
          const float v = float((0xC8643210u >> (4 * (((i / 8 ? cw.y : cw.x) >> (4 * (i % 8))) & 7u))) & 15u);
          bs += v * v;
        }
        ss += 0.25f * sc * sc * bs;
      }
    }
    const float gw = __half2float(__ushort_as_half(uint16_t(h))) * 0x1p-12f;
    mx = fmaxf(mx, ss * gw * gw);
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
  if (lane == 0) best[warp] = mx;
  __syncthreads();
  if (warp == 0) {
    mx = best[lane];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if (lane == 0) norm[e] = sqrtf(mx);
  }
}

// Block: a token. Its assignments' rows (parts of 128 values, part[row][4]: Fp4Glu) brought to their largest scale (the
// E4M3 scales sf of the others rewritten: here once a row, not at every product of the tensor cores); its sum's step, from a bound of every output's magnitude
// (Cauchy-Schwarz: the norms of its rows, a tenth more for their rounding to FP4, times the experts' largest row norm),
// its assignments' scales in that step (f) and zeros in its sums.
__global__ void __launch_bounds__(256) moe_sum_steps_kernel(int topk, int N, int terms, const int32_t* eids,
                                                            const int32_t* slot, const float* ew, const float2* part,
                                                            const float* wnorm, float* f, uint8_t* sf, float* step,
                                                            int32_t* sums) {
  __shared__ int2 down[32];  // an assignment's row; the exponents to take off its parts'
  pdl_trigger();
  pdl_wait();
  const int64_t t = blockIdx.x;
  for (int i = threadIdx.x; i < N / 8; i += 256) reinterpret_cast<uint4*>(sums + t * (N / 2))[i] = make_uint4(0u, 0u, 0u, 0u);
  if (threadIdx.x < 32) {
  const bool on = int(threadIdx.x) < topk;
  const int64_t a = t * topk + (on ? threadIdx.x : 0);
  const int m = slot[a];
  const float4 p0 = reinterpret_cast<const float4*>(part + int64_t(m) * 4)[0];
  const float4 p1 = reinterpret_cast<const float4*>(part + int64_t(m) * 4)[1];
  const float top = fmaxf(fmaxf(p0.x, p0.z), fmaxf(p1.x, p1.z));  // (powers of two, or 0)
  float b = on ? fabsf(ew[a]) * sqrtf(p0.y + p0.w + p1.y + p1.w) * wnorm[eids[a]] : 0.f;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) b += __shfl_xor_sync(0xffffffffu, b, o);
  const float st = b > 0.f ? b * ((terms == 1 ? 1.35f : 1.1f) / 32700.f) : 1.f;
  if (threadIdx.x == 0) step[t] = st;
  if (on) {
    f[m] = top * ew[a] / st;
    auto n = [&](float x) { return min((__float_as_uint(top) - __float_as_uint(x)) >> 23, 15u); };
    down[threadIdx.x] = make_int2(m, int(n(p0.x) | n(p0.z) << 8 | n(p1.x) << 16 | n(p1.z) << 24));
  }
  }
  __syncthreads();
  for (int i = threadIdx.x; i < topk * terms * 4; i += 256) {  // 8 scales: part i % 4 of a term of an assignment
    const int2 d = down[i / (terms * 4)];
    const uint32_t n = (uint32_t(d.y) >> (8 * (i % 4))) & 255u;
    if (n == 0) continue;
    uint2* w = reinterpret_cast<uint2*>(sf + (int64_t(d.x) * terms + i / 4 % terms) * 32) + i % 4;
    const uint2 v = *w;
    *w = make_uint2(e4m3x4_down(v.x, n), e4m3x4_down(v.y, n));
  }
}

template <bool kGlu, typename E>
void quant_rows(int terms, const E* x, const E* up, int64_t ld, int rows, int K, uint8_t* q, uint8_t* sf,
                float* g, cudaStream_t s) {
  if (rows == 0) return;
  Q27_CHECK((K == 512 || K == 2048) && ld % 4 == 0 && (terms == 1 || terms == 2), "quant_moe_fp4: K 512 or 2048");
  const dim3 grid(unsigned((rows + 7) / 8)), b(256);
  auto* k = K == 512 ? (terms == 1 ? quant_moe_fp4_kernel<1, kGlu, 1, E> : quant_moe_fp4_kernel<1, kGlu, 2, E>)
                     : (terms == 1 ? quant_moe_fp4_kernel<4, kGlu, 1, E> : quant_moe_fp4_kernel<4, kGlu, 2, E>);
  launch_pdl(k, grid, b, 0, s, x, up, ld, rows, q, sf, g);
  Q27_CUDA(cudaGetLastError());
}

}  // namespace

void quant_moe_fp4(int terms, const float* x, int64_t ld, int rows, int K, uint8_t* q, uint8_t* sf, float* g,
                    cudaStream_t s) {
  quant_rows<false, float>(terms, x, nullptr, ld, rows, K, q, sf, g, s);
}
void quant_moe_fp4(int terms, const bf16* x, int64_t ld, int rows, int K, uint8_t* q, uint8_t* sf, float* g,
                    cudaStream_t s) {
  quant_rows<false, bf16>(terms, x, nullptr, ld, rows, K, q, sf, g, s);
}
void silu_mul_quant_moe_fp4(int terms, const float* gate, const float* up, int64_t ld, int rows, int K, uint8_t* q,
                             uint8_t* sf, float* g, cudaStream_t s) {
  quant_rows<true>(terms, gate, up, ld, rows, K, q, sf, g, s);
}

int gg_moe_fp4_tile_rows(int) { return kToks; }
int gg_moe_fp4_tiles(int, int A, int experts) { return (A + kToks - 1) / kToks + std::min(A, experts); }

namespace {
template <typename E>
void grouped_fp4(int terms, int A, int experts, int N, int K, const uint8_t* q, const uint8_t* sf, const float* g,
                 const int32_t* map, const int4* tiles, const uint8_t* w, E* d, cudaStream_t s, const uint8_t* const* tw,
                 const Fp4MoeParams& more = {}) {
  if (A == 0) return;
  Q27_CHECK(N % 16 == 0 && K % 256 == 0 && (terms == 1 || terms == 2), "gg_moe_grouped_fp4: N a multiple of 16, K of 256");
  static const bool set = [] {
    Q27_CUDA(cudaFuncSetAttribute(moe_fp4_kernel<1, E>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem));
    Q27_CUDA(cudaFuncSetAttribute(moe_fp4_kernel<2, E>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem));
    return true;
  }();
  (void)set;
  Fp4MoeParams p = more;
  p.A = A, p.N = N, p.K = K, p.chunks = K / 256, p.q = q, p.sf = sf, p.g = g, p.map = map, p.tiles = tiles, p.w = w;
  p.wstride = gg_tiled_bytes(GgType::kNVFP4, N, K), p.wtab = tw, p.d = d;
  constexpr int out = std::is_same_v<E, Fp4Glu> ? kRows / 2 : kRows;
  launch_pdl(terms == 1 ? moe_fp4_kernel<1, E> : moe_fp4_kernel<2, E>,
             dim3(unsigned((N + out - 1) / out), unsigned(gg_moe_fp4_tiles(terms, A, experts))), dim3(kWarps * 32),
             size_t(kSmem), s, p);
  Q27_CUDA(cudaGetLastError());
}

}  // namespace

void gg_moe_grouped_fp4(int terms, int A, int experts, int N, int K, const uint8_t* q, const uint8_t* sf,
                        const float* g, const int32_t* map, const int4* tiles, const uint8_t* w, float* d,
                        cudaStream_t s, const uint8_t* const* tw) {
  grouped_fp4(terms, A, experts, N, K, q, sf, g, map, tiles, w, d, s, tw);
}

void gg_moe_fp4_norms(int experts, int N, int K, const uint8_t* w, float* norm, cudaStream_t s, const uint8_t* const* tw) {
  fp4_expert_norms_kernel<<<experts, 1024, 0, s>>>(w, gg_tiled_bytes(GgType::kNVFP4, N, K), tw, N, K / 256, norm);
  Q27_CUDA(cudaGetLastError());
}
void gg_moe_fp4_glu(int terms, int A, int experts, int N, int K, const uint8_t* q, const uint8_t* sf, const float* g,
                    const int32_t* map, const int4* tiles, const uint8_t* gate, const uint8_t* up, uint8_t* qo, uint8_t* so,
                    float2* part, cudaStream_t s, const uint8_t* const* tg, const uint8_t* const* tu) {
  Q27_CHECK(N % 128 == 0 && !tg == !tu, "gg_moe_fp4_glu: N a multiple of 128");
  Fp4MoeParams p{};
  p.w2 = up, p.wtab2 = tu, p.qo = qo, p.so = so, p.part = part;
  grouped_fp4(terms, A, experts, N, K, q, sf, g, map, tiles, gate, static_cast<Fp4Glu*>(nullptr), s, tg, p);
}
void gg_moe_fp4_sum(int terms, int T, int topk, int experts, int N, const uint8_t* q, uint8_t* sf, const float2* part,
                    const int32_t* eids, const int32_t* slot, const float* ew, const int32_t* map, const int4* tiles,
                    const uint8_t* w, const float* wnorm, float* f, float* step, int32_t* sums, cudaStream_t s,
                    const uint8_t* const* tw) {
  if (T == 0) return;
  Q27_CHECK(N % kRows == 0 && topk <= 32, "gg_moe_fp4_sum: N a multiple of 256");
  launch_pdl(moe_sum_steps_kernel, dim3(unsigned(T)), dim3(256), 0, s, topk, N, terms, eids, slot, ew, part, wnorm, f, sf, step,
             sums);
  Q27_CUDA(cudaGetLastError());
  Fp4MoeParams p{};
  p.tok = map;
  grouped_fp4(terms, T * topk, experts, N, 512, q, sf, f, nullptr, tiles, w, reinterpret_cast<Fp4Sum*>(sums), s, tw, p);
}

}  // namespace q27
