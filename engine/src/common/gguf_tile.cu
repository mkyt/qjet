// Routed experts in NVFP4 (GgType::kNVFP4, gguf.cu's tiles) for few tokens (decode, verify, batched steps) on tensor
// cores: a CTA takes one expert and all of its (up to 8) assignments, reads and decodes each weight once, and
// multiplies in FP16 (m16n8k16, FP32 sums). A weight (E2M1 code x E4M3 scale) is exact in FP16, the activations are the
// FP32 rows rounded to FP16: finer than the q8_1 rows of gguf_moe.cu's gg_moe_*.
//
// An output's arithmetic: every 64 inputs are 4 products of 16 (thread c of a quad holds the inputs 16 c .. 16 c + 15 of
// the 64, product m its inputs 4 m .. 4 m + 3), added to 4 FP32 sums, one a product; at the end (s0 + s1) + (s2 + s3),
// times the matrix's scale. It does not depend on the tile, so a token's values are the same alone and in any batch.
#include <cuda_fp16.h>

#include <algorithm>

#include "common.h"
#include "kernels.h"
#include "launch.cuh"
#include "mma.cuh"

namespace q27 {
namespace {

constexpr int kU = gg_unit_bytes(GgType::kNVFP4);  // a row's 256 values: 16 scales, then the codes (gg_rearrange)
constexpr int kGrp = 16 * kU;                      // 16 rows' values of a chunk, as they lie in memory
constexpr int kTk = 8, kSlots = 3;

struct TileParams {
  int A, topk, K, rows;         // assignments, assignments a token, inputs, outputs (gate / up: I)
  const float* x;               // gate / up: the tokens' rows [T][K]
  __half* h;                    // [A][I]: gate / up writes silu(gate) * up, down reads it
  const int32_t* eids;          // [A] (tiles null)
  const int4* tiles;            // (or null) {expert, first row, the expert's end row, tiles in all}, expert -1: none
  const int32_t* map;           // with tiles: the token of a grouped row
  const uint8_t *w0, *w1;
  int64_t ebytes;
  const uint8_t* const *t0, *const *t1;  // (or null) the experts' placement
  const float* ew;              // down_sum: the experts' weights
  float* y;                     // down: [A][rows]; down_sum: [rows]
};

__device__ __forceinline__ __half2 e2m1x2_f16(uint32_t byte) {
  uint32_t r;
  asm("{ .reg .b8 lo;\n  cvt.u8.u16 lo, %1;\n  cvt.rn.f16x2.e2m1x2 %0, lo; }\n" : "=r"(r) : "h"(uint16_t(byte)));
  return *reinterpret_cast<const __half2*>(&r);
}

// The matrix's scale, from the sign bits of a unit's 16 scales.
__device__ __forceinline__ float unit_scale(const uint8_t* u) {
  uint32_t g = 0;
#pragma unroll
  for (int i = 0; i < 4; i++)
    g |= ((((reinterpret_cast<const uint32_t*>(u)[i] >> 7) & 0x01010101u) * 0x10204080u) >> 28) << (4 * i);
  return __half2float(__ushort_as_half(uint16_t(g))) * 0x1p-12f;
}

// This thread's 16 values (8 FP16 pairs) of the 64-value step s of a staged unit.
__device__ __forceinline__ void unit_step(const uint8_t* u, int s, int c, uint32_t (&p)[8]) {
  const uint2 w = *reinterpret_cast<const uint2*>(u + 16 + 32 * s + 8 * c);
  const uint32_t v[2] = {w.x, w.y};  // (8 values each: byte i the values i and i + 4)
  const __half2 f = fp8x2_to_half2((u[4 * s + c] & 0x7Fu) * 0x101u);
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const uint32_t n = (v[i / 2] >> (4 * (i & 1))) & 0x0F0F0F0Fu, q = n | (n >> 4);  // (bytes 0 and 2: two codes each)
    const __half2 a = __hmul2(e2m1x2_f16(q & 0xFFu), f), b = __hmul2(e2m1x2_f16((q >> 16) & 0xFFu), f);
    p[2 * i] = *reinterpret_cast<const uint32_t*>(&a), p[2 * i + 1] = *reinterpret_cast<const uint32_t*>(&b);
  }
}

// A step's 4 products of the thread's rows ua, ub with kTk activation rows (stride bytes apart at act).
__device__ __forceinline__ void step_mma(const uint8_t* ua, const uint8_t* ub, const uint8_t* act, int stride, int c0,
                                         int s, float (&acc)[4][4]) {
  const int lane = threadIdx.x % 32, g = lane / 4, c = lane % 4;
  uint32_t pa[8], pb[8];
  unit_step(ua, s, c, pa);
  unit_step(ub, s, c, pb);
  const uint4* b4 = reinterpret_cast<const uint4*>(act + g * stride + (c0 * 256 + 64 * s + 16 * c) * 2);
  const uint4 lo = b4[0], hi = b4[1];
  const uint32_t b[4][2] = {{lo.x, lo.y}, {lo.z, lo.w}, {hi.x, hi.y}, {hi.z, hi.w}};
#pragma unroll
  for (int m = 0; m < 4; m++) {
    const uint32_t a[4] = {pa[2 * m], pb[2 * m], pa[2 * m + 1], pb[2 * m + 1]};
    mma_f16_16816(acc[m], a, b[m]);
  }
}
__device__ __forceinline__ float sum4(const float (&acc)[4][4], int i) {
  return (acc[0][i] + acc[1][i]) + (acc[2][i] + acc[3][i]);
}

struct Tile {
  int e, n;          // expert (-1: none), its assignments here
  int at[kTk];       // their rows (of h and y)
};

// Tile number `tile` of the step. Without a table (A <= 64, so at most 8 assignments an expert): the tile-th smallest
// expert id among eids, worked out by every CTA itself (a kernel of its own for it costs a stage). bits: shared.
__device__ __forceinline__ Tile find_tile(const TileParams& p, int tile, uint32_t* bits) {
  Tile r;
  r.e = -1, r.n = 0;
#pragma unroll
  for (int j = 0; j < kTk; j++) r.at[j] = 0;
  if (p.tiles) {
    const int4 t = __ldcg(p.tiles + tile);
    if (t.x < 0) return r;
    r.e = t.x, r.n = min(t.z - t.y, kTk);  // (z: the expert's last row, over all its tiles)
#pragma unroll
    for (int j = 0; j < kTk; j++) r.at[j] = t.y + (j < r.n ? j : 0);
    return r;
  }
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  const int id0 = lane < p.A ? __ldcg(p.eids + lane) : -1, id1 = lane + 32 < p.A ? __ldcg(p.eids + lane + 32) : -1;
  if (threadIdx.x < 8) bits[threadIdx.x] = 0;
  __syncthreads();
  if (warp == 0 && id0 >= 0) atomicOr(bits + id0 / 32, 1u << (id0 % 32));
  if (warp == 1 && id1 >= 0) atomicOr(bits + id1 / 32, 1u << (id1 % 32));
  __syncthreads();
  int left = tile;
#pragma unroll
  for (int j = 0; j < 8; j++) {
    const uint32_t b = bits[j];
    const int n = __popc(b);
    if (r.e < 0 && left < n) {
      uint32_t m = b;
      int at = 0;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        const int k = __popc(m & ((1u << o) - 1));
        if (left >= k) left -= k, m >>= o, at += o;
      }
      r.e = 32 * j + at, left = 0;
    } else if (r.e < 0) {
      left -= n;
    }
  }
  if (r.e < 0) return r;
  uint32_t m0 = __ballot_sync(0xffffffffu, id0 == r.e), m1 = __ballot_sync(0xffffffffu, id1 == r.e);
  r.n = __popc(m0) + __popc(m1);
#pragma unroll
  for (int j = 0; j < kTk; j++) {
    if (m0)
      r.at[j] = __ffs(m0) - 1, m0 &= m0 - 1;
    else if (m1)
      r.at[j] = __ffs(m1) + 31, m1 &= m1 - 1;
  }
  return r;
}

// Grid (I / kHalf, tiles): kHalf gate and the same up rows of a tile's expert; h = silu(gate) * up. A warp: 8 rows of
// each. kSlots chunks of 256 inputs of the weights are in flight and two of the tokens' rows are in shared memory, so
// that a CTA stays small: an SM (128 KB) holds three, and a step's CTAs (16 an expert) all run at once.
constexpr int kHalf = 32, kGuThreads = kHalf * 4, kWSlot = kHalf / 8 * kGrp;
constexpr int kARow = 256 * 2 + 16, kASlot = kTk * kARow;
constexpr int kGuSmem = kSlots * kWSlot + 2 * kASlot;

__global__ void __launch_bounds__(kGuThreads) tile_gate_up_kernel(TileParams p) {
  extern __shared__ __align__(16) uint8_t smem[];
  __shared__ uint32_t bits[8];
  pdl_wait();
  pdl_trigger();  // (after the wait: down reads eids before its own)
  const Tile t = find_tile(p, blockIdx.y, bits);
  if (t.e < 0) return;
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, g = lane / 4, c = lane % 4, chunks = p.K / 256;
  const int64_t off = int64_t(blockIdx.x) * kHalf * chunks * kU;
  const uint8_t* wg = (p.t0 ? p.t0[t.e] : p.w0 + t.e * p.ebytes) + off;
  const uint8_t* wu = (p.t0 ? p.t1[t.e] : p.w1 + t.e * p.ebytes) + off;
  const uint32_t sbase = uint32_t(__cvta_generic_to_shared(smem));
  auto issue = [&](int ch) {
    if (ch < chunks) {
      const uint32_t dst = sbase + (ch % kSlots) * kWSlot;
      for (int i = tid; i < kWSlot / 16; i += kGuThreads) {
        const int grp = i / kU, piece = i % kU, half = kHalf / 16;
        cp_async16z(dst + 16 * i, (grp < half ? wg : wu) + (int64_t(grp % half) * chunks + ch) * kGrp + 16 * piece, true);
      }
    }
    cp_commit();
  };
#pragma unroll
  for (int ch = 0; ch < kSlots - 1; ch++) issue(ch);
  // The tokens' rows: a chunk is loaded into registers two steps ahead and written as FP16 one step ahead.
  constexpr int kMine = kTk * 64 / kGuThreads;  // float4 a thread and chunk
  uint8_t* act = smem + kSlots * kWSlot;
  const float4* xr[kMine];
#pragma unroll
  for (int i = 0; i < kMine; i++) {
    const int j = (tid + i * kGuThreads) / 64;
    xr[i] = j < t.n ? reinterpret_cast<const float4*>(p.x + int64_t(p.tiles ? p.map[t.at[j]] : t.at[j] / p.topk) * p.K) +
                          tid % 64
                    : nullptr;
  }
  float4 next[kMine];
  auto load = [&](int ch) {
#pragma unroll
    for (int i = 0; i < kMine; i++) next[i] = xr[i] && ch < chunks ? xr[i][64 * ch] : make_float4(0.f, 0.f, 0.f, 0.f);
  };
  auto store = [&](int ch) {
#pragma unroll
    for (int i = 0; i < kMine; i++) {
      __half2* d = reinterpret_cast<__half2*>(act + (ch % 2) * kASlot + (tid + i * kGuThreads) / 64 * kARow) + 2 * (tid % 64);
      d[0] = __floats2half2_rn(next[i].x, next[i].y), d[1] = __floats2half2_rn(next[i].z, next[i].w);
    }
  };
  load(0);
  store(0);
  load(1);
  float acc[4][4] = {};
  float sg = 0.f, su = 0.f;
  const int ra = 8 * warp + g, rb = kHalf + ra;
#pragma unroll 1
  for (int ch = 0; ch < chunks; ch++) {
    cp_wait<kSlots - 2>();
    __syncthreads();  // (chunk ch is in; the slots written below were read in step ch - 1)
    store(ch + 1);
    load(ch + 2);
    issue(ch + kSlots - 1);
    const uint8_t* ws = smem + (ch % kSlots) * kWSlot;
    const uint8_t *ua = ws + ra * kU, *ub = ws + rb * kU;
    if (ch == 0) sg = unit_scale(ua), su = unit_scale(ub);
#pragma unroll
    for (int s = 0; s < 4; s++) step_mma(ua, ub, act + (ch % 2) * kASlot, kARow, 0, s, acc);
  }
#pragma unroll
  for (int k = 0; k < 2; k++) {
    const int j = 2 * c + k;
    if (j >= t.n) continue;
    const float ga = sum4(acc, k) * sg, up = sum4(acc, 2 + k) * su;
    p.h[int64_t(t.at[j]) * p.rows + blockIdx.x * kHalf + ra] = __float2half_rn(ga / (1.f + expf(-ga)) * up);
  }
}

// Grid (N / 128, tiles): 128 outputs of a tile's expert, K = 512: both chunks at once, read before the wait.
constexpr int kDnRows = 128, kDnK = 512, kDnStride = kDnK * 2 + 16;
constexpr int kDnW = kDnRows / 16 * 2 * kGrp, kDnSmem = kDnW + kTk * kDnStride;

__global__ void __launch_bounds__(kDnRows * 2) tile_down_kernel(TileParams p) {
  extern __shared__ __align__(16) uint8_t smem[];
  __shared__ uint32_t bits[8];
  pdl_trigger();
  // (before the wait: gate / up triggers after its own, so eids and the table are final)
  const Tile t = find_tile(p, blockIdx.y, bits);
  if (t.e < 0) return;
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, g = lane / 4, c = lane % 4;
  const int row0 = blockIdx.x * kDnRows;
  const uint8_t* w = (p.t0 ? p.t0[t.e] : p.w0 + t.e * p.ebytes) + int64_t(row0) * 2 * kU;
  const uint32_t sbase = uint32_t(__cvta_generic_to_shared(smem));
  for (int i = tid; i < kDnW / 16; i += kDnRows * 2) cp_async16z(sbase + 16 * i, w + 16 * i, true);
  cp_commit();
  pdl_wait();
  uint8_t* act = smem + kDnW;
  for (int i = tid; i < t.n * (kDnK / 8); i += kDnRows * 2) {
    const int j = i / (kDnK / 8), at = i % (kDnK / 8);
    reinterpret_cast<uint4*>(act + j * kDnStride)[at] =
        reinterpret_cast<const uint4*>(p.h + int64_t(t.at[j]) * kDnK)[at];
  }
  cp_wait<0>();
  __syncthreads();
  float acc[4][4] = {};
  float sc = 0.f;
#pragma unroll
  for (int ch = 0; ch < 2; ch++) {
    const uint8_t* ua = smem + (2 * warp + ch) * kGrp + g * kU;  // (a group's two chunks lie one after the other)
    if (ch == 0) sc = unit_scale(ua);
#pragma unroll
    for (int s = 0; s < 4; s++) step_mma(ua, ua + 8 * kU, act, kDnStride, ch, s, acc);
  }
#pragma unroll
  for (int k = 0; k < 2; k++) {
    const int j = 2 * c + k;
    if (j >= t.n) continue;
    float* y = p.y + int64_t(t.at[j]) * p.rows + row0 + 16 * warp + g;
    y[0] = sum4(acc, k) * sc, y[8] = sum4(acc, 2 + k) * sc;
  }
}

// One token (A = 8 assignments, in eids' order): grid (N / 32), 32 outputs of all 8 experts, a warp an expert and
// 2 tiles of 16 outputs, then y = sum_a ew[a] * expert(a) . h[a] in the order of a (combine_rms_quant's sum).
constexpr int kSumA = 8, kSumRows = 32, kSumW = kSumA * kSumRows / 16 * 2 * kGrp;
constexpr int kSumSmem = kSumW + kSumA * kDnStride;

__global__ void __launch_bounds__(kSumA * 32) tile_down_sum_kernel(TileParams p) {
  extern __shared__ __align__(16) uint8_t smem[];
  __shared__ float out[kSumA][kSumRows];
  pdl_trigger();
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, g = lane / 4, c = lane % 4;
  const int row0 = blockIdx.x * kSumRows, e = __ldcg(p.eids + warp);
  const uint8_t* w = (p.t0 ? p.t0[e] : p.w0 + e * p.ebytes) + int64_t(row0) * 2 * kU;
  const uint32_t mine = uint32_t(__cvta_generic_to_shared(smem)) + warp * 4 * kGrp;
#pragma unroll
  for (int i = 0; i < 4 * kU / 32; i++) cp_async16z(mine + 16 * (lane + 32 * i), w + 16 * (lane + 32 * i), true);
  // (4 * kU = 576 pieces: 18 a lane)
  cp_commit();
  pdl_wait();
  uint8_t* act = smem + kSumW + warp * kDnStride;
#pragma unroll
  for (int i = lane; i < kDnK / 8; i += 32)
    reinterpret_cast<uint4*>(act)[i] = reinterpret_cast<const uint4*>(p.h + int64_t(warp) * kDnK)[i];
  cp_wait<0>();
  __syncwarp();
  const uint8_t* ws = smem + warp * 4 * kGrp;
  float acc[2][4][4] = {};
  float sc = 0.f;
#pragma unroll
  for (int ch = 0; ch < 2; ch++)
#pragma unroll
    for (int mt = 0; mt < 2; mt++) {
      const uint8_t* ua = ws + (2 * mt + ch) * kGrp + g * kU;
      if (ch == 0 && mt == 0) sc = unit_scale(ua);
#pragma unroll
      for (int s = 0; s < 4; s++) step_mma(ua, ua + 8 * kU, act, 0, ch, s, acc[mt]);  // (every column the same row)
    }
  if (c == 0)
#pragma unroll
    for (int mt = 0; mt < 2; mt++)
      out[warp][16 * mt + g] = sum4(acc[mt], 0) * sc, out[warp][16 * mt + 8 + g] = sum4(acc[mt], 2) * sc;
  __syncthreads();
  if (tid < kSumRows) {
    float v = 0.f;
#pragma unroll
    for (int a = 0; a < kSumA; a++) {
      const float we = p.ew[a];
      v += we * out[a][tid];
    }
    p.y[row0 + tid] = v;
  }
}

// ---- up to 64 assignments: at most a CTA an SM, all of a kernel's CTAs resident at once (the next kernel can then start
// early), each warp streaming its rows' weights through a ring of its own. The outputs of the kernels above.

// The distinct experts of eids [A] (A <= 64): bit a of the mask: assignment a is the first of its expert. ids: shared.
__device__ __forceinline__ uint64_t first_uses(const TileParams& p, int* ids) {
  const int tid = threadIdx.x;
  if (tid < 64) ids[tid] = tid < p.A ? __ldcg(p.eids + tid) : -1;
  __syncthreads();
  const int lane = tid % 32;
  bool f[2];
#pragma unroll
  for (int h = 0; h < 2; h++) {
    const int a = lane + 32 * h, id = ids[a];
    f[h] = id >= 0;
    for (int b = 0; b < a; b++)
      if (ids[b] == id) f[h] = false;
  }
  const uint32_t lo = __ballot_sync(0xffffffffu, f[0]), hi = __ballot_sync(0xffffffffu, f[1]);
  return uint64_t(hi) << 32 | lo;
}
__device__ __forceinline__ int nth_bit(uint64_t m, int k) {
  int at = 0;
#pragma unroll
  for (int o = 32; o > 0; o >>= 1) {
    const int c = __popcll(m & ((1ull << o) - 1));
    if (k >= c) k -= c, m >>= o, at += o;
  }
  return at;
}
// The k-th distinct expert and its assignments (at most kTk: a token takes an expert once).
__device__ __forceinline__ Tile nth_expert(uint64_t firsts, const int* ids, int k) {
  Tile r;
  r.e = ids[nth_bit(firsts, k)];
  const int lane = threadIdx.x % 32;
  uint64_t m = uint64_t(__ballot_sync(0xffffffffu, ids[lane + 32] == r.e)) << 32 | __ballot_sync(0xffffffffu, ids[lane] == r.e);
  r.n = __popcll(m);
#pragma unroll
  for (int j = 0; j < kTk; j++) {
    r.at[j] = m ? __ffsll((long long)m) - 1 : (j ? r.at[0] : 0);
    m &= m - 1;
  }
  return r;
}

// gate / up. An item: 8 gate rows and the same 8 up rows of an expert, a warp's; CTA b takes the items b, b + CTAs, ..
// The tokens' rows as FP16 stay in shared memory (T <= 8), so an item starts without a barrier.
constexpr int kGfWarps = 8, kGfSlots = 3, kGfTile = 2 * 8 * kU, kGfRow = 2048 * 2 + 16;
__device__ __forceinline__ int row_at(const Tile& t, int j) {  // r.at[j] by selects (a dynamic index goes to the stack)
  const int a = j & 1 ? t.at[1] : t.at[0], b = j & 1 ? t.at[3] : t.at[2], c = j & 1 ? t.at[5] : t.at[4],
            d = j & 1 ? t.at[7] : t.at[6];
  return j & 4 ? (j & 2 ? d : c) : (j & 2 ? b : a);
}
__global__ void __launch_bounds__(kGfWarps * 32, 1) flow_gate_up_kernel(TileParams p) {
  extern __shared__ __align__(16) uint8_t smem[];  // the rings, then the tokens' rows
  __shared__ int ids[64];
  pdl_wait();
  pdl_trigger();  // (after the wait: down reads eids before its own)
  const uint64_t firsts = first_uses(p, ids);
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, g = lane / 4, c = lane % 4;
  const int chunks = p.K / 256, T = p.A / p.topk, blocks = p.rows / 8, items = __popcll(firsts) * blocks;
  uint8_t* act = smem + kGfWarps * kGfSlots * kGfTile;
  uint8_t* ring = smem + warp * kGfSlots * kGfTile;
  const uint32_t ringa = uint32_t(__cvta_generic_to_shared(ring));
  const int stride = gridDim.x * kGfWarps;
  auto issue = [&](const uint8_t* wg, const uint8_t* wu, int64_t off, int ch) {
    if (wg && ch < chunks) {
      const uint32_t dst = ringa + (ch % kGfSlots) * kGfTile;
      for (int i = lane; i < kU; i += 32) {  // (8 rows of kU bytes: kU / 2 pieces a matrix)
        const int m = i / (kU / 2), piece = i % (kU / 2);
        cp_async16z(dst + 16 * i, (m ? wu : wg) + off + int64_t(ch) * kGrp + 16 * piece, true);
      }
    }
    cp_commit();
  };
  bool staged = false;
  for (int it = blockIdx.x + gridDim.x * warp;; it += stride) {
    const bool live = it < items;
    Tile t;
    const uint8_t *wg = nullptr, *wu = nullptr;
    const int b = it % blocks;
    const int64_t off = (int64_t(b / 2) * chunks) * kGrp + (b % 2) * 8 * kU;
    if (live) {
      t = nth_expert(firsts, ids, it / blocks);
      wg = p.t0 ? p.t0[t.e] : p.w0 + t.e * p.ebytes;
      wu = p.t0 ? p.t1[t.e] : p.w1 + t.e * p.ebytes;
#pragma unroll
      for (int ch = 0; ch < kGfSlots - 1; ch++) issue(wg, wu, off, ch);
    }
    if (!staged) {  // (beside the first items' weights)
      for (int i = tid; i < T * (p.K / 4); i += kGfWarps * 32) {
        const int tok = i / (p.K / 4), at = i % (p.K / 4);
        const float4 v = reinterpret_cast<const float4*>(p.x + int64_t(tok) * p.K)[at];
        __half2* d = reinterpret_cast<__half2*>(act + tok * kGfRow) + 2 * at;
        d[0] = __floats2half2_rn(v.x, v.y), d[1] = __floats2half2_rn(v.z, v.w);
      }
      __syncthreads();
      staged = true;
    }
    if (!live) return;
    const uint8_t* bp = act + (row_at(t, g) / p.topk) * kGfRow;
    float acc[4][4] = {};
    float sg = 0.f, su = 0.f;
#pragma unroll 1
    for (int ch = 0; ch < chunks; ch++) {
      cp_wait<kGfSlots - 2>();
      __syncwarp();
      issue(wg, wu, off, ch + kGfSlots - 1);
      const uint8_t *ua = ring + (ch % kGfSlots) * kGfTile + g * kU, *ub = ua + 8 * kU;
      if (ch == 0) sg = unit_scale(ua), su = unit_scale(ub);
#pragma unroll
      for (int s = 0; s < 4; s++) step_mma(ua, ub, bp, 0, ch, s, acc);  // (bp: this lane's own column)
    }
#pragma unroll
    for (int k = 0; k < 2; k++) {
      const int j = 2 * c + k;
      if (j >= t.n) continue;
      const float ga = sum4(acc, k) * sg, up = sum4(acc, 2 + k) * su;
      p.h[int64_t(row_at(t, j)) * p.rows + 8 * b + g] = __float2half_rn(ga / (1.f + expf(-ga)) * up);
    }
  }
}

// down. An item: 16 outputs of an expert (K = 512: two chunks). A CTA's items lie next to each other, so they are of at
// most two experts, whose tokens' rows it stages. The weights are on their way before the wait.
constexpr int kDfWarps = 8, kDfSlots = 3;
constexpr int kDfSmem = kDfWarps * kDfSlots * kGrp + 2 * kTk * kDnStride;
__global__ void __launch_bounds__(kDfWarps * 32, 1) flow_down_kernel(TileParams p) {
  extern __shared__ __align__(16) uint8_t smem[];
  __shared__ int ids[64];
  pdl_trigger();
  const uint64_t firsts = first_uses(p, ids);  // (final: gate / up triggers after its own wait)
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, g = lane / 4, c = lane % 4;
  const int blocks = p.rows / 16, items = __popcll(firsts) * blocks;
  const int i0 = int(int64_t(items) * blockIdx.x / gridDim.x), i1 = int(int64_t(items) * (blockIdx.x + 1) / gridDim.x);
  uint8_t* act = smem + kDfWarps * kDfSlots * kGrp;
  uint8_t* ring = smem + warp * kDfSlots * kGrp;
  const uint32_t ringa = uint32_t(__cvta_generic_to_shared(ring));
  if (i0 >= i1) return;
  const int k0 = i0 / blocks, k1 = (i1 - 1) / blocks;
  const Tile ta = nth_expert(firsts, ids, k0);
  const Tile tb = k1 == k0 ? ta : nth_expert(firsts, ids, k1);
  auto base = [&](const Tile& t) { return p.t0 ? p.t0[t.e] : p.w0 + t.e * p.ebytes; };
  const uint8_t *wa = base(ta), *wb = base(tb);
  const int mine = (i1 - i0 - warp + kDfWarps - 1) / kDfWarps, steps = max(mine, 0) * 2;  // (a step: a chunk)
  auto issue = [&](int s) {
    if (s < steps) {
      const int it = i0 + warp + (s / 2) * kDfWarps;
      const uint8_t* src = (it / blocks == k0 ? wa : wb) + (int64_t(it % blocks) * 2 + s % 2) * kGrp;
      const uint32_t dst = ringa + (s % kDfSlots) * kGrp;
      for (int i = lane; i < kU; i += 32) cp_async16z(dst + 16 * i, src + 16 * i, true);
    }
    cp_commit();
  };
#pragma unroll
  for (int s = 0; s < kDfSlots - 1; s++) issue(s);
  pdl_wait();
  for (int i = tid; i < 2 * kTk * (kDnK / 8); i += kDfWarps * 32) {
    const int j = i / (kDnK / 8), at = i % (kDnK / 8);
    const Tile& t = j < kTk ? ta : tb;
    if (j % kTk < t.n && (j < kTk || k1 != k0))
      reinterpret_cast<uint4*>(act + j * kDnStride)[at] =
          reinterpret_cast<const uint4*>(p.h + int64_t(row_at(t, j % kTk)) * kDnK)[at];
  }
  __syncthreads();
  float acc[4][4] = {};
  float sc = 0.f;
#pragma unroll 1
  for (int s = 0; s < steps; s++) {
    cp_wait<kDfSlots - 2>();
    __syncwarp();
    issue(s + kDfSlots - 1);
    const int it = i0 + warp + (s / 2) * kDfWarps, ch = s % 2;
    const bool a = it / blocks == k0;
    const uint8_t* ua = ring + (s % kDfSlots) * kGrp + g * kU;
    if (ch == 0) sc = unit_scale(ua);
#pragma unroll
    for (int u = 0; u < 4; u++) step_mma(ua, ua + 8 * kU, act + (a ? 0 : kTk * kDnStride), kDnStride, ch, u, acc);
    if (ch == 1) {
      const Tile& t = a ? ta : tb;
#pragma unroll
      for (int k = 0; k < 2; k++) {
        const int j = 2 * c + k;
        if (j < t.n) {
          float* y = p.y + int64_t(row_at(t, j)) * p.rows + 16 * (it % blocks) + g;
          y[0] = sum4(acc, k) * sc, y[8] = sum4(acc, 2 + k) * sc;
        }
      }
#pragma unroll
      for (int m = 0; m < 4; m++) acc[m][0] = acc[m][1] = acc[m][2] = acc[m][3] = 0.f;
    }
  }
}

// ---- more than 64 assignments, with moe_group's table: the same, a job after the other through the block's rings, so
// that DRAM always has the next weights to read. (tile_gate_up_kernel's blocks each fill and drain their own; the more of
// them there are the longer each load takes, and the kernel's last ones leave DRAM idle.)

// gate / up. A job: kSgRows gate and the same up rows of a tile's expert. Block b takes the jobs b, b + blocks, ..
constexpr int kSgRows = 32, kSgThreads = kSgRows * 4, kSgSlot = kSgRows / 8 * kGrp, kSgARow = 256 * 2 + 16;
constexpr int kSgSlots = 2;  // chunks of weights in the ring (3 and 4: slower)
constexpr int kSgSmem = kSgSlots * kSgSlot + 2 * kTk * kSgARow;

struct GuJob {
  bool live;
  int y, n, first;               // its first grouped row, the rows, the first output
  const uint8_t *wg, *wu;
  const float4* x[kTk * 64 / kSgThreads];  // this thread's part of the tokens' rows
};

__global__ void __launch_bounds__(kSgThreads) stream_gate_up_kernel(TileParams p) {
  extern __shared__ __align__(16) uint8_t smem[];
  pdl_wait();
  pdl_trigger();  // (after the wait: down reads the table before its own)
  constexpr int kMine = kTk * 64 / kSgThreads, kCh = 8, kS = kSgSlots;
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, g = lane / 4, c = lane % 4;
  const int parts = p.rows / kSgRows, jobs = __ldcg(&p.tiles[0].w) * parts;
  const uint32_t sbase = uint32_t(__cvta_generic_to_shared(smem));
  uint8_t* act = smem + kS * kSgSlot;
  // A job's description in three loads, each from the one before: spread over the steps of the job ahead of it.
  int4 tl = make_int4(-1, 0, 0, 0);
  int job = blockIdx.x, row[kMine];
  auto fetch1 = [&](GuJob& j) {
    j.live = job < jobs;
    j.first = job % parts * kSgRows;
    if (j.live) tl = __ldcg(p.tiles + job / parts);
    job += gridDim.x;
  };
  auto fetch2 = [&](GuJob& j) {
    if (!j.live) return;
    j.y = tl.y, j.n = min(tl.z - tl.y, kTk);
    j.wg = p.t0 ? p.t0[tl.x] : p.w0 + tl.x * p.ebytes;
    j.wu = p.t0 ? p.t1[tl.x] : p.w1 + tl.x * p.ebytes;
#pragma unroll
    for (int i = 0; i < kMine; i++) {
      const int k = (tid + i * kSgThreads) / 64;
      row[i] = k < j.n ? p.map[j.y + k] : -1;
    }
  };
  auto fetch3 = [&](GuJob& j) {
#pragma unroll
    for (int i = 0; i < kMine; i++)
      j.x[i] = j.live && row[i] >= 0 ? reinterpret_cast<const float4*>(p.x + int64_t(row[i]) * p.K) + tid % 64 : nullptr;
    const int64_t off = int64_t(j.first) * kCh * kU;
    if (j.live) j.wg += off, j.wu += off;
  };
  auto issue = [&](const GuJob& j, int ch, int slot) {
    if (j.live) {
      const uint32_t dst = sbase + slot * kSgSlot;
      for (int i = tid; i < kSgSlot / 16; i += kSgThreads) {
        const int grp = i / kU, piece = i % kU, half = kSgRows / 16;
        cp_async16z(dst + 16 * i, (grp < half ? j.wg : j.wu) + (int64_t(grp % half) * kCh + ch) * kGrp + 16 * piece, true);
      }
    }
    cp_commit();
  };
  float4 next[kMine];
  auto load = [&](const GuJob& j, int ch) {
#pragma unroll
    for (int i = 0; i < kMine; i++) next[i] = j.x[i] ? j.x[i][64 * ch] : make_float4(0.f, 0.f, 0.f, 0.f);
  };
  auto store = [&](int slot) {
#pragma unroll
    for (int i = 0; i < kMine; i++) {
      __half2* d = reinterpret_cast<__half2*>(act + slot * kTk * kSgARow + (tid + i * kSgThreads) / 64 * kSgARow) + 2 * (tid % 64);
      d[0] = __floats2half2_rn(next[i].x, next[i].y), d[1] = __floats2half2_rn(next[i].z, next[i].w);
    }
  };
  GuJob cur, nxt;
  fetch1(cur), fetch2(cur), fetch3(cur);
  nxt = cur, nxt.live = false;
#pragma unroll
  for (int i = 0; i < kS - 1; i++) issue(cur, i, i);
  load(cur, 0);
  store(0);
  load(cur, 1);
  int slot = 0;
  while (cur.live) {
    float acc[4][4] = {};
    float sg = 0.f, su = 0.f;
#pragma unroll 1
    for (int ch = 0; ch < kCh; ch++) {
      cp_wait<kS - 2>();
      __syncthreads();  // (chunk ch is in; the slots written below were read in the step before)
      store((ch + 1) % 2);
      if (ch == 1) fetch1(nxt);
      if (ch == 2) fetch2(nxt);
      if (ch == 4) fetch3(nxt);
      load(ch + 2 < kCh ? cur : nxt, (ch + 2) % kCh);
      issue(ch + kS - 1 < kCh ? cur : nxt, (ch + kS - 1) % kCh, (slot + kS - 1) % kS);
      const uint8_t* ws = smem + slot * kSgSlot;
      const uint8_t *ua = ws + (8 * warp + g) * kU, *ub = ua + kSgRows * kU;
      if (ch == 0) sg = unit_scale(ua), su = unit_scale(ub);
#pragma unroll
      for (int s = 0; s < 4; s++) step_mma(ua, ub, act + (ch % 2) * kTk * kSgARow, kSgARow, 0, s, acc);
      slot = slot + 1 == kS ? 0 : slot + 1;
    }
#pragma unroll
    for (int k = 0; k < 2; k++) {
      const int j = 2 * c + k;
      if (j >= cur.n) continue;
      const float ga = sum4(acc, k) * sg, up = sum4(acc, 2 + k) * su;
      p.h[int64_t(cur.y + j) * p.rows + cur.first + 8 * warp + g] = __float2half_rn(ga / (1.f + expf(-ga)) * up);
    }
    cur = nxt;
  }
  cp_wait<0>();
}

// down. An item: 16 outputs of a tile's expert, a warp's (K = 512: two chunks). A block's items lie next to each other;
// it takes them in rounds of at most two tiles, whose rows it stages.
__global__ void __launch_bounds__(kDfWarps * 32, 1) stream_down_kernel(TileParams p) {
  extern __shared__ __align__(16) uint8_t smem[];
  pdl_trigger();
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, g = lane / 4, c = lane % 4;
  const int blocks = p.rows / 16;
  const int64_t items = int64_t(__ldcg(&p.tiles[0].w)) * blocks;
  const int first = int(items * blockIdx.x / gridDim.x), end = int(items * (blockIdx.x + 1) / gridDim.x);
  uint8_t* act = smem + kDfWarps * kDfSlots * kGrp;
  uint8_t* ring = smem + warp * kDfSlots * kGrp;
  const uint32_t ringa = uint32_t(__cvta_generic_to_shared(ring));
  bool waited = false;
  for (int i0 = first, i1; i0 < end; i0 = i1) {
    const int k0 = i0 / blocks;
    i1 = min(end, (k0 + 2) * blocks);
    const int k1 = (i1 - 1) / blocks;
    const int4 ta = __ldcg(p.tiles + k0), tb = __ldcg(p.tiles + k1);
    const int na = min(ta.z - ta.y, kTk), nb = min(tb.z - tb.y, kTk);
    const uint8_t *wa = p.t0 ? p.t0[ta.x] : p.w0 + ta.x * p.ebytes, *wb = p.t0 ? p.t0[tb.x] : p.w0 + tb.x * p.ebytes;
    const int mine = (i1 - i0 - warp + kDfWarps - 1) / kDfWarps, steps = max(mine, 0) * 2;  // (a step: a chunk)
    auto issue = [&](int s) {
      if (s < steps) {
        const int it = i0 + warp + (s / 2) * kDfWarps;
        const uint8_t* src = (it / blocks == k0 ? wa : wb) + (int64_t(it % blocks) * 2 + s % 2) * kGrp;
        const uint32_t dst = ringa + (s % kDfSlots) * kGrp;
        for (int i = lane; i < kU; i += 32) cp_async16z(dst + 16 * i, src + 16 * i, true);
      }
      cp_commit();
    };
#pragma unroll
    for (int s = 0; s < kDfSlots - 1; s++) issue(s);
    if (!waited) pdl_wait();
    waited = true;
    for (int i = tid; i < 2 * kTk * (kDnK / 8); i += kDfWarps * 32) {
      const int j = i / (kDnK / 8), at = i % (kDnK / 8), k = j % kTk;
      const bool a = j < kTk;
      if (k < (a ? na : nb) && (a || k1 != k0))
        reinterpret_cast<uint4*>(act + j * kDnStride)[at] =
            reinterpret_cast<const uint4*>(p.h + int64_t((a ? ta.y : tb.y) + k) * kDnK)[at];
    }
    __syncthreads();
    float acc[4][4] = {};
    float sc = 0.f;
#pragma unroll 1
    for (int s = 0; s < steps; s++) {
      cp_wait<kDfSlots - 2>();
      __syncwarp();
      issue(s + kDfSlots - 1);
      const int it = i0 + warp + (s / 2) * kDfWarps, ch = s % 2;
      const bool a = it / blocks == k0;
      const uint8_t* ua = ring + (s % kDfSlots) * kGrp + g * kU;
      if (ch == 0) sc = unit_scale(ua);
#pragma unroll
      for (int u = 0; u < 4; u++) step_mma(ua, ua + 8 * kU, act + (a ? 0 : kTk * kDnStride), kDnStride, ch, u, acc);
      if (ch == 1) {
#pragma unroll
        for (int k = 0; k < 2; k++) {
          const int j = 2 * c + k;
          if (j < (a ? na : nb)) {
            float* y = p.y + int64_t((a ? ta.y : tb.y) + j) * p.rows + 16 * (it % blocks) + g;
            y[0] = sum4(acc, k) * sc, y[8] = sum4(acc, 2 + k) * sc;
          }
        }
#pragma unroll
        for (int m = 0; m < 4; m++) acc[m][0] = acc[m][1] = acc[m][2] = acc[m][3] = 0.f;
      }
    }
    cp_wait<0>();
    __syncthreads();
  }
}

bool flow_on() {
  static const bool on = [] {
    const char* e = qjet_env("QJET_MOE_FLOW");
    return !e || atoi(e) != 0;
  }();
  return on;
}

template <class K>
void smem_limit(K kernel, int bytes) {
  Q27_CUDA(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
}

}  // namespace

int gg_moe_tile_rows16() { return kTk; }
int gg_moe_tiles16(int A, int experts) { return (A + kTk - 1) / kTk + std::min(A, experts); }

void gg_moe_tile_gate_up(int A, int topk, int experts, int I, int K, const float* x, const int32_t* eids,
                         const int4* tiles, const int32_t* map, const uint8_t* wg, const uint8_t* wu, void* h,
                         cudaStream_t s, const uint8_t* const* tg, const uint8_t* const* tu) {
  if (A == 0) return;
  Q27_CHECK(I % 64 == 0 && K == 2048 && (tiles || (A <= 64 && experts <= 256)), "gg_moe_tile_gate_up: shapes");
  static const bool set = (smem_limit(tile_gate_up_kernel, kGuSmem), true);
  (void)set;
  const int64_t eb = gg_tiled_bytes(GgType::kNVFP4, I, K);
  const TileParams p{A, topk, K, I, x, static_cast<__half*>(h), eids, tiles, map, wg, wu, eb, tg, tu, nullptr, nullptr};
  if (!tiles && flow_on()) {
    static const bool fs = (smem_limit(flow_gate_up_kernel, 98 * 1024), true);
    (void)fs;
    launch_pdl(flow_gate_up_kernel, dim3(unsigned(device_sms())), dim3(kGfWarps * 32),
               size_t(kGfWarps * kGfSlots * kGfTile + A / topk * kGfRow), s, p);
    Q27_CUDA(cudaGetLastError());
    return;
  }
  if (tiles && flow_on()) {
    static const bool fs = (smem_limit(stream_gate_up_kernel, kSgSmem), true);
    (void)fs;
    launch_pdl(stream_gate_up_kernel, dim3(unsigned(device_sms() * 2)), dim3(kSgThreads), size_t(kSgSmem), s, p);
    Q27_CUDA(cudaGetLastError());
    return;
  }
  const unsigned n = unsigned(tiles ? gg_moe_tiles16(A, experts) : std::min(A, experts));
  launch_pdl(tile_gate_up_kernel, dim3(unsigned(I / kHalf), n), dim3(kGuThreads), size_t(kGuSmem), s, p);
}

void gg_moe_tile_down(int A, int experts, int N, int K, const void* h, const int32_t* eids, const int4* tiles,
                      const uint8_t* w, float* y, cudaStream_t s, const uint8_t* const* tw) {
  if (A == 0) return;
  Q27_CHECK(N % kDnRows == 0 && K == kDnK && (tiles || (A <= 64 && experts <= 256)), "gg_moe_tile_down: shapes");
  static const bool set = (smem_limit(tile_down_kernel, kDnSmem), true);
  (void)set;
  const TileParams p{A, 0, K, N, nullptr, static_cast<__half*>(const_cast<void*>(h)), eids, tiles, nullptr, w, nullptr,
                     gg_tiled_bytes(GgType::kNVFP4, N, K), tw, nullptr, nullptr, y};
  if (!tiles && flow_on()) {
    static const bool fs = (smem_limit(flow_down_kernel, 98 * 1024), true);
    (void)fs;
    launch_pdl(flow_down_kernel, dim3(unsigned(device_sms())), dim3(kDfWarps * 32), size_t(kDfSmem), s, p);
    Q27_CUDA(cudaGetLastError());
    return;
  }
  if (tiles && flow_on()) {
    static const bool fs = (smem_limit(stream_down_kernel, 98 * 1024), true);
    (void)fs;
    launch_pdl(stream_down_kernel, dim3(unsigned(device_sms())), dim3(kDfWarps * 32), size_t(kDfSmem), s, p);
    Q27_CUDA(cudaGetLastError());
    return;
  }
  const unsigned n = unsigned(tiles ? gg_moe_tiles16(A, experts) : std::min(A, experts));
  launch_pdl(tile_down_kernel, dim3(unsigned(N / kDnRows), n), dim3(kDnRows * 2), size_t(kDnSmem), s, p);
}

void gg_moe_tile_down_sum(int N, int K, const void* h, const int32_t* eids, const uint8_t* w, const float* ew, float* y,
                          cudaStream_t s, const uint8_t* const* tw) {
  Q27_CHECK(N % kSumRows == 0 && K == kDnK, "gg_moe_tile_down_sum: shapes");
  static const bool set = (smem_limit(tile_down_sum_kernel, kSumSmem), true);
  (void)set;
  const TileParams p{kSumA, 0, K, N, nullptr, static_cast<__half*>(const_cast<void*>(h)), eids, nullptr, nullptr, w,
                     nullptr, gg_tiled_bytes(GgType::kNVFP4, N, K), tw, nullptr, ew, y};
  launch_pdl(tile_down_sum_kernel, dim3(unsigned(N / kSumRows)), dim3(kSumA * 32), size_t(kSumSmem), s, p);
}

}  // namespace q27
