// Routed experts in NVFP4 (GgType::kNVFP4, gguf.cu's tiles) on NVFP4 activations: one FP4 tensor core MMA per 64
// input values, for long prompt passes. (Few tokens and short passes run gguf.cu's kernels on q8_1 activations: less
// rounding of the activations, and there the weights' reads set the time, not the products.)
//
// Activations (quant_moe_fp4): a row has one fp32 scale (its largest value at the block scale 256), an E4M3 scale per
// 16 values and E2M1 codes, in the order the weights' tiles have after unpacking: in 8 values, byte i holds the values
// i (low nibble) and i + 4. With two terms a row is the sum of two such rows with the same fp32 scale, the second the
// quantization of what the first leaves (skinny_a4x2.cu does the same for the lm_head): twice the products for about
// the q8_1 activations' accuracy.
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>

#include "common.h"
#include "kernels.h"
#include "launch.cuh"
#include "mma.cuh"

namespace q27 {
namespace {

constexpr int kU = gg_unit_bytes(GgType::kNVFP4);  // a row's 256 values: 16 scales, then the codes (gg_rearrange)
constexpr int kRows = 256, kTk = 128;              // a CTA's outputs and activation rows (tokens x terms)
constexpr int kWN = 4, kWM = 4, kWarps = kWN * kWM;  // a warp: 64 outputs x 32 rows
constexpr int kMT = kRows / kWN / 16, kNT = kTk / kWM / 8;  // its m16 and n8 tiles
// Two slots of weights, a chunk of 256 values each as it lies in memory (units of kU bytes: whole sectors, and rows 144
// bytes apart meet no bank conflicts), and two of the rows, 128 values each.
constexpr int kStageK = 128, kPerChunk = 256 / kStageK;
constexpr int kWSlot = kRows * kU;                 // 36 KiB
constexpr int kACodes = kTk * kStageK / 2, kAStage = kACodes + kTk * 16;  // 10 KiB
constexpr int kSmem = 2 * (kWSlot + kAStage);      // 92 KiB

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
  for (int b = 0; b < kNb; b++) {
    const int block = lane + 32 * b;
#pragma unroll
    for (int z = 0; z < kTerms; z++) {
      if (z) {
        am[b] = 0.f;
#pragma unroll
        for (int k = 0; k < 16; k++) am[b] = fmaxf(am[b], fabsf(v[b][k]));
      }
      const __nv_fp8_storage_t c = __nv_cvt_float_to_fp8(am[b] / (6.f * s), __NV_SATFINITE, __NV_E4M3);
      const float f = float(__half(__nv_cvt_fp8_to_halfraw(c, __NV_E4M3))) * s;
      const float inv = f != 0.f ? 1.f / f : 0.f;
      uint32_t w[2] = {0u, 0u};
#pragma unroll
      for (int i = 0; i < 8; i++) {
        const int k = i / 4 * 8 + i % 4;
        const uint32_t e = e2m1x2(v[b][k] * inv, v[b][k + 4] * inv);
        w[i / 4] |= e << (8 * (i % 4));
        if (z + 1 < kTerms) {
          const float2 d = e2m1x2_values(e);
          v[b][k] = fmaf(-d.x, f, v[b][k]), v[b][k + 4] = fmaf(-d.y, f, v[b][k + 4]);
        }
      }
      const int64_t out = row * kTerms + z;
      reinterpret_cast<uint2*>(q + out * (K / 2))[block] = make_uint2(w[0], w[1]);
      sf[out * (K / 16) + block] = c;
    }
  }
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
  void* d;                    // [A][N], fp32 or BF16
};

// CTA (row block x, tile y): 256 outputs of a tile's expert x up to 128 / kTerms tokens, one CTA a SM: with 128 x 64
// the weights and rows of a pass were read from L2 twice as often, and that set its time. 128 values of K at a time
// (2 MMA steps) move through a ring of shared memory. An output's arithmetic (K in order) does not depend on the tile.
template <int kTerms, typename E>
__global__ void __launch_bounds__(kWarps * 32, 1) moe_fp4_kernel(Fp4MoeParams p) {
  extern __shared__ __align__(16) uint8_t smem[];
  pdl_trigger();
  pdl_wait();
  const int4 tl = p.tiles[blockIdx.y];
  if (tl.x < 0) return;
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, g = lane / 4, t = lane % 4;
  const int wn = warp % kWN, wm = warp / kWN;
  const int m0 = tl.y, M = tl.z, row0 = blockIdx.x * kRows, stages = p.chunks * kPerChunk;
  const uint8_t* W = (p.wtab ? p.wtab[tl.x] : p.w + tl.x * p.wstride) + int64_t(row0) * p.chunks * kU;
  const uint32_t sbase = uint32_t(__cvta_generic_to_shared(smem)), aring = sbase + 2 * kWSlot;
  // Staged row r: warp column r / 32, its n8 tile r % 32 / 8 (the first term's tiles, then the second's), token r % 8.
  constexpr int kToks = kTk / kTerms, kWT = kToks / kWM, kTN = kNT / kTerms;  // (a warp's tokens, their n8 tiles)
  auto src_row = [&](int r) {  // (tokens past M: copies of the last one, their outputs dropped)
    const int col = r / (kTk / kWM), at = r % (kTk / kWM), m = min(m0 + col * kWT + at % kWT, M - 1);
    return int64_t(p.map ? p.map[m] : m) * kTerms + at / kWT;
  };
  static_assert(kACodes / 16 == kWarps * 32, "moe_fp4: a piece of the rows' codes a thread");
  const int ar = tid / 4, ap = tid % 4;
  const uint8_t* aq = p.q + src_row(ar) * (p.K / 2) + 16 * ap;
  const uint8_t* as = tid < kTk ? p.sf + src_row(tid) * (p.K / 16) : nullptr;
  auto issue_w = [&](int c) {
    if (c >= p.chunks) return;
    const uint32_t dst = sbase + (c % 2) * kWSlot;
    for (int i = tid; i < kWSlot / 16; i += kWarps * 32) {
      const int grp = i / kU, piece = i % kU;  // (a group of 16 rows: kU pieces)
      cp_async16z(dst + 16 * i, W + (int64_t(grp) * p.chunks + c) * 16 * kU + 16 * piece, row0 + grp * 16 < p.N);
    }
  };
  auto issue_a = [&](int st) {
    if (st >= stages) return;
    const uint32_t dst = aring + (st % 2) * kAStage;
    cp_async16z(dst + ar * 64 + 16 * (ap ^ ((ar >> 1) & 3)), aq + st * (kStageK / 2), true);
    if (tid < kTk) cp_async16z(dst + kACodes + 16 * tid, as + st / kPerChunk * 16, true);
  };
  issue_w(0);
  issue_a(0);
  cp_commit();
  float acc[kMT][kTN][4];
#pragma unroll
  for (int mt = 0; mt < kMT; mt++)
#pragma unroll
    for (int nt = 0; nt < kTN; nt++) acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.f;
  float gw = 0.f;
  for (int st = 0; st < stages; st++) {
    const int c = st / kPerChunk, half = st % kPerChunk;
    // The groups in order: the rows of stage st + 1, then (first half) the weights of chunk c + 1, needed a stage later.
    if (half)
      cp_wait<1>();
    else
      cp_wait<0>();
    __syncthreads();
    issue_a(st + 1);
    cp_commit();
    if (!half) {
      issue_w(c + 1);
      cp_commit();
    }
    const uint8_t* wt = smem + (c % 2) * kWSlot + wn * (kRows / kWN) * kU;
    const uint32_t ast = aring + (st % 2) * kAStage;
    const uint8_t* asf = smem + 2 * kWSlot + (st % 2) * kAStage + kACodes + wm * (kTk / kWM) * 16 + 8 * half;
    if (st == 0) {  // the expert's scale, from the sign bits of a unit's 16 scales (gg_rearrange)
      uint32_t h = 0;
#pragma unroll
      for (int i = 0; i < 4; i++)
        h |= ((((reinterpret_cast<const uint32_t*>(wt)[i] >> 7) & 0x01010101u) * 0x10204080u) >> 28) << (4 * i);
      gw = __half2float(__ushort_as_half(uint16_t(h))) * 0x1p-12f;
    }
#pragma unroll
    for (int h = 0; h < kStageK / 64; h++) {
      uint32_t a[kMT][4], sa[kMT], sb[kNT];
#pragma unroll
      for (int mt = 0; mt < kMT; mt++) {
        const uint8_t* u = wt + mt * 16 * kU;
#pragma unroll
        for (int j = 0; j < 4; j++) {  // row g + 8 (j % 2), the 32 values of sub-block 2 h + j / 2
          const uint2 w = *reinterpret_cast<const uint2*>(u + (g + 8 * (j % 2)) * kU + 16 + 64 * half + 32 * h + 16 * (j / 2) + 8 * (t % 2));
          a[mt][j] = t < 2 ? (w.x & 0x0F0F0F0Fu) | ((w.y & 0x0F0F0F0Fu) << 4)
                           : ((w.x >> 4) & 0x0F0F0F0Fu) | (w.y & 0xF0F0F0F0u);
        }
        sa[mt] = *reinterpret_cast<const uint32_t*>(u + (g + 8 * (t % 2)) * kU + 8 * half + 4 * h) & 0x7F7F7F7Fu;
      }
#pragma unroll
      for (int nt = 0; nt < kNT; nt++) sb[nt] = *reinterpret_cast<const uint32_t*>(asf + (nt * 8 + g) * 16 + 4 * h);
#pragma unroll
      for (int np = 0; np < kNT / 2; np++) {
        uint32_t b[4];
        const int mi = lane / 8, r = wm * (kTk / kWM) + (2 * np + mi / 2) * 8 + lane % 8;
        ldsm_x4(b, ast + r * 64 + 16 * ((2 * h + mi % 2) ^ ((r >> 1) & 3)));
#pragma unroll
        for (int i = 0; i < 2; i++)
#pragma unroll
          for (int mt = 0; mt < kMT; mt++)
            mma_fp4_16864(acc[mt][(2 * np + i) % kTN], a[mt], b + 2 * i, sa[mt], sb[2 * np + i]);
      }
    }
  }
  cp_wait<0>();
  __syncthreads();
  // The outputs through the ring's memory: a thread stores 16 bytes of a token's row.
  E* out = reinterpret_cast<E*>(smem);
  static_assert(kToks * kRows * sizeof(E) <= kSmem || sizeof(E) == 4, "moe_fp4: the outputs' tile");
  constexpr int kPart = kToks * kRows * int(sizeof(E)) <= kSmem ? 1 : 2;  // (fp32, one term: half the tokens at a time)
#pragma unroll
  for (int part = 0; part < kPart; part++) {
    if (part) __syncthreads();
#pragma unroll
    for (int nt = 0; nt < kTN; nt++)
#pragma unroll
      for (int k = 0; k < 2; k++) {
        const int r = wm * kWT + nt * 8 + 2 * t + k, m = m0 + r;
        if (m >= M || r / (kToks / kPart) != part) continue;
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
    constexpr int kPer = 16 / sizeof(E), kPieces = kRows / kPer;
    for (int i = tid; i < kToks / kPart * kPieces; i += kWarps * 32) {
      const int r = i / kPieces, piece = i % kPieces, m = m0 + part * (kToks / kPart) + r;
      if (m >= M || row0 + piece * kPer >= p.N) continue;
      *reinterpret_cast<uint4*>(static_cast<E*>(p.d) + int64_t(m) * p.N + row0 + piece * kPer) =
          *reinterpret_cast<const uint4*>(out + r * kRows + piece * kPer);
    }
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
void silu_mul_quant_moe_fp4(int terms, const bf16* gate, const bf16* up, int64_t ld, int rows, int K, uint8_t* q,
                             uint8_t* sf, float* g, cudaStream_t s) {
  quant_rows<true>(terms, gate, up, ld, rows, K, q, sf, g, s);
}

int gg_moe_fp4_tile_rows(int terms) { return kTk / terms; }
int gg_moe_fp4_tiles(int terms, int A, int experts) {
  return (A + kTk / terms - 1) / (kTk / terms) + std::min(A, experts);
}

namespace {
template <typename E>
void grouped_fp4(int terms, int A, int experts, int N, int K, const uint8_t* q, const uint8_t* sf,
                        const float* g, const int32_t* map, const int4* tiles, const uint8_t* w, E* d,
                        cudaStream_t s, const uint8_t* const* tw) {
  if (A == 0) return;
  Q27_CHECK(N % 16 == 0 && K % 256 == 0 && (terms == 1 || terms == 2), "gg_moe_grouped_fp4: N a multiple of 16, K of 256");
  static const bool set = [] {
    Q27_CUDA(cudaFuncSetAttribute(moe_fp4_kernel<1, E>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem));
    Q27_CUDA(cudaFuncSetAttribute(moe_fp4_kernel<2, E>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem));
    return true;
  }();
  (void)set;
  const Fp4MoeParams p{A, N, K, K / 256, q, sf, g, map, tiles, w, gg_tiled_bytes(GgType::kNVFP4, N, K), tw, d};
  launch_pdl(terms == 1 ? moe_fp4_kernel<1, E> : moe_fp4_kernel<2, E>,
             dim3(unsigned((N + kRows - 1) / kRows), unsigned(gg_moe_fp4_tiles(terms, A, experts))), dim3(kWarps * 32),
             size_t(kSmem), s, p);
  Q27_CUDA(cudaGetLastError());
}

}  // namespace

void gg_moe_grouped_fp4(int terms, int A, int experts, int N, int K, const uint8_t* q, const uint8_t* sf,
                        const float* g, const int32_t* map, const int4* tiles, const uint8_t* w, float* d,
                        cudaStream_t s, const uint8_t* const* tw) {
  grouped_fp4(terms, A, experts, N, K, q, sf, g, map, tiles, w, d, s, tw);
}
void gg_moe_grouped_fp4(int terms, int A, int experts, int N, int K, const uint8_t* q, const uint8_t* sf,
                        const float* g, const int32_t* map, const int4* tiles, const uint8_t* w, bf16* d,
                        cudaStream_t s, const uint8_t* const* tw) {
  grouped_fp4(terms, A, experts, N, K, q, sf, g, map, tiles, w, d, s, tw);
}

}  // namespace q27
