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
  const int4* tiles;            // _grouped (mx.cu)
  const int32_t* map;           // activation row of row r (null: r / div)
  int div;
  const uint8_t* skip;
  size_t skip_bytes;
  bool columns;                 // (the experts' matrices: mx.h)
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
  if (p.eids) {
    w = p.tab[p.eids[first]];
    if (size_t(w - p.skip) < p.skip_bytes) return;
  }
  const uint8_t* piece = w + bx * kWarps * tb;  // (by columns)
  w += tile * tb;
  const uint8_t* ws = w + p.K / 32 * mx_step_bytes(F) + (t4 == 1 ? r0 + 8 : r0) * 4;
  constexpr int kActBytes = F == Mx::B16 ? 2 : 1;
  int64_t ar[G];  // the lane's activation row a group (-1: past the end)
#pragma unroll
  for (int g = 0; g < G; g++) {
    const int r = g * 8 + r0;
    ar[g] = r < count ? (first + r) / p.div : -1;
  }
  // (int8: a lane scales its own results, rows r0 and r0 + 8 of the tile by columns 2 t4 and 2 t4 + 1 of the group)
  int64_t cr[F == Mx::W4 ? G : 1][2];
  if constexpr (F == Mx::W4)
#pragma unroll
    for (int g = 0; g < G; g++)
#pragma unroll
      for (int i = 0; i < 2; i++) {
        const int r = g * 8 + 2 * t4 + i;
        cr[g][i] = r < count ? (first + r) / p.div : -1;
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
      if (p.columns) column_scales(piece + st * kColRecord, warp, sr);
      else sr[0] = __ldg(q), sr[1] = __ldg(q + 8);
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
        const uint2 v = p.columns ? column_codes(piece + (st + j) * kColRecord, warp) : __ldg(reinterpret_cast<const uint2*>(src));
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

// Shared memory by its address, held in a register (shared_at). Where registers are few the compiler computes an array's
// address anew at each access, from special registers that take tens of cycles to read.
__device__ __forceinline__ uint32_t held(uint32_t x) {
  uint32_t y;
  asm volatile("mov.b32 %0, %1;" : "=r"(y) : "r"(x));
  return y;
}
__device__ __forceinline__ uint32_t shared_at(const void* p) { return held(uint32_t(__cvta_generic_to_shared(p))); }
template <class T>
__device__ __forceinline__ T shared_get(uint32_t at) {
  uint32_t v;
  if constexpr (sizeof(T) == 1) asm volatile("ld.shared.u8 %0, [%1];" : "=r"(v) : "r"(at));
  else if constexpr (sizeof(T) == 2) asm volatile("ld.shared.u16 %0, [%1];" : "=r"(v) : "r"(at));
  else asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(at));
  return T(v);
}
template <>
__device__ __forceinline__ uint4 shared_get<uint4>(uint32_t at) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(at));
  return v;
}
template <class T>
__device__ __forceinline__ void shared_set(uint32_t at, uint32_t v) {
  if constexpr (sizeof(T) == 1) asm volatile("st.shared.b8 [%0], %1;" ::"r"(at), "r"(v) : "memory");
  else if constexpr (sizeof(T) == 2) asm volatile("st.shared.b16 [%0], %1;" ::"r"(at), "r"(v) : "memory");
  else asm volatile("st.shared.b32 [%0], %1;" ::"r"(at), "r"(v) : "memory");
}
// The CTA of a product (the bits of mx_gemm_body) next to a step's other work. The weights of its 128 rows go to a ring
// of kSlots slots in shared memory by asynchronous copies, the first ones before ready() waits for the activations. A
// slot fills again when it has been used: with what follows in the item's segments (it has p.segs), then with the item
// that follows it (Chain, step.cu). So the loads, which take several times the arithmetic, are always under way, and the
// registers stay free (in them the weights would spill others). b: the item (row blocks nx, activation groups ny, splits).
constexpr int kSlots = 4, kSlotBytes = 1024, kGemmRing = kSlots * kWarps * (kSlotBytes + 128);  // (bytes a warp; and a scale a lane)
struct GemmItem {
  int bx, by, st, end;
  __device__ __forceinline__ GemmItem(const GemmArgs& p, int seg_steps, int nx, int ny, int b)
      : bx(b % nx), by(b / nx % ny), st(b / nx / ny * p.segs * seg_steps), end(min(p.K / 32, st + p.segs * seg_steps)) {}
};
__device__ __forceinline__ void cp_async4(uint32_t smem, const void* g) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(smem), "l"(g));
}
template <Mx F, int G, class W, class C>
__device__ __forceinline__ void mx_gemm_staged(const GemmArgs& p, int nx, int ny, int b0, uint8_t* ring, const W& ready, const C& chain) {
  static_assert(F != Mx::W4);
  // (kSteps: a slot's; Q: the slots of a segment; X, V: words of activations a step, bytes a value)
  constexpr int kStep = int(mx_step_bytes(F)), kSteps = kSlotBytes / kStep, S = mx_seg(F) / 32, Q = S / kSteps, X = F == Mx::B16 ? 4 : 2, V = F == Mx::B16 ? 2 : 1;
  static_assert(Q >= kSlots);
  __shared__ int s_next[2];
  const int tid = int(held(threadIdx.x)), warp = tid / 32, lane = tid % 32, r0 = lane / 4, t4 = lane % 4, steps = p.K / 32;
  const uint32_t mem_at = shared_at(ring + warp * (kSlots * kSlotBytes) + lane * 16), scale_at = shared_at(ring + kWarps * kSlots * kSlotBytes + (warp * kSlots * 32 + lane) * 4);
  // The weights of the steps from st on into slot k
  auto fetch = [&](int bx, int st, int k) {
    const int tile = bx * kWarps + warp;
    if (tile * 16 < p.N && st < steps) {
      const uint8_t* w = p.w + tile * mx_tile_bytes(F, p.K);
#pragma unroll
      for (int j = 0; j < kSlotBytes / 512; j++)
        cp_async16z(mem_at + k * kSlotBytes + j * 512, w + st * kStep + (F == Mx::B16 ? lane * 32 + j * 16 : lane * 16 + j * 512), true);
      if (F == Mx::W8 && t4 < 2) cp_async4(scale_at + k * 128, w + steps * kStep + st / 4 * 64 + (r0 + 8 * t4) * 4);
    }
    cp_commit();
  };
  // Few rows: a segment's activations in the shared memory, read once for all warps (and for the items that follow, most
  // of which have the same). Slot by slot from the memory, they took longer than all else once the weights were there.
  constexpr bool kOnce = G == 1;
  constexpr int kRowBytes = mx_seg(F) * V;
  __shared__ alignas(16) uint8_t s_q[kOnce ? 8 : 1][kRowBytes];
  __shared__ alignas(16) uint8_t s_e[kOnce ? 8 : 1][16];
  static_assert(kRowBytes == 512);
  const uint32_t q_at = kOnce ? shared_at(s_q[r0] + 4 * t4) : 0u, e_at = kOnce ? shared_at(s_e[r0]) : 0u;
  auto read = [&](int by, int st) {
    const int64_t r = by * 8 + warp;
    const bool ok = r < p.rows;
    const uint8_t* q = p.q + (r * p.K + st * 32) * V + lane * 16;
    const uint4 zero = make_uint4(0, 0, 0, 0);
    const bool in = ok && (st * 32) * V + lane * 16 < p.K * V;
    reinterpret_cast<uint4*>(s_q[warp])[lane] = in ? __ldcg(reinterpret_cast<const uint4*>(q)) : zero;
    if constexpr (F == Mx::W8)
      if (lane < 4) reinterpret_cast<uint32_t*>(s_e[warp])[lane] = ok && st + 4 * lane < steps ? __ldcg(reinterpret_cast<const uint32_t*>(p.e + r * steps + st) + lane) : 0u;
  };
  // The activations of the steps from st on for the groups of `by`
  struct Acts {
    uint32_t b[kSteps][G][X], e[G];
  };
  auto acts = [&](Acts& a, int by, int st) {
#pragma unroll
    for (int g = 0; g < G; g++) {
      const int64_t r = by * 8 * G + g * 8 + r0;
      const bool ok = r < p.rows && st < steps;
      const uint32_t* q = reinterpret_cast<const uint32_t*>(p.q + (r * p.K + st * 32 + (F == Mx::B16 ? 2 : 4) * t4) * V);
#pragma unroll
      for (int j = 0; j < kSteps; j++)
#pragma unroll
        for (int k = 0; k < X; k++) a.b[j][g][k] = ok ? q[8 * V * j + 4 * k] : 0u;
      if constexpr (F == Mx::W8) a.e[g] = ok ? *reinterpret_cast<const uint32_t*>(p.e + r * steps + st / 4 * 4) : 0u;
    }
  };
  GemmItem cur(p, S, nx, ny, b0);
#pragma unroll 1
  for (int k = 0; k < kSlots; k++) fetch(cur.bx, cur.st + k * kSteps, k);
  if (threadIdx.x == 0) s_next[0] = chain.claim(b0);
  ready();
  int next = s_next[0], turn = 1, then = -1, slot = 0;
  Acts now;
  int seg = cur.st;  // (what s_q holds, of cur.by)
  if constexpr (kOnce) {
    read(cur.by, seg);
    __syncthreads();
  } else {
    acts(now, cur.by, cur.st);
  }
  float tot[G][4], acc[G][4];
#pragma unroll
  for (int g = 0; g < G; g++)
#pragma unroll
    for (int i = 0; i < 4; i++) tot[g][i] = 0.f;
#pragma unroll 1
  for (int st = cur.st;;) {
    const bool last = st + S >= cur.end;
    const GemmItem to = last && next >= 0 ? GemmItem(p, S, nx, ny, next) : cur;
    const int st2 = last ? (next >= 0 ? to.st : steps) : st + S;  // (steps: nothing more)
    if (last && next >= 0 && threadIdx.x == 0) then = chain.claim(next);  // (under way with the loads)
    const int first = cur.by * 8 * G, count = min(8 * G, p.rows - first), tile = cur.bx * kWarps + warp;
    const bool mine = tile * 16 < p.N;
    if (kOnce && seg != st) {  // (an item of several segments, or the next split's)
      __syncthreads();
      read(cur.by, seg = st);
      __syncthreads();
    }
#pragma unroll
    for (int g = 0; g < G; g++)
#pragma unroll
      for (int i = 0; i < 4; i++) acc[g][i] = 0.f;
#pragma unroll 1
    for (int i = 0; i < Q; i++) {
      const int at = st + i * kSteps;
      Acts soon;
      if constexpr (kOnce) {
        const uint32_t a = q_at + i * kSteps * 32 * V;
#pragma unroll
        for (int j = 0; j < kSteps; j++)
#pragma unroll
          for (int k = 0; k < X; k++) now.b[j][0][k] = shared_get<uint32_t>(a + (8 * V * j + 4 * k) * 4);
        if constexpr (F == Mx::W8) now.e[0] = shared_get<uint32_t>(e_at + i * kSteps / 4 * 4);
      } else if (i + 1 < Q) {
        acts(soon, cur.by, at + kSteps);
      } else {
        acts(soon, to.by, st2);
      }
      cp_wait<kSlots - 1>();
      if (mine && at < steps) {
        const uint32_t sw = F == Mx::W8 ? shared_get<uint32_t>(scale_at + slot * 128) : 0u;
#pragma unroll
        for (int j = 0; j < kSteps; j++) {
          const uint32_t m = mem_at + slot * kSlotBytes + j * kStep;
          const uint4 v = shared_get<uint4>(m);
          const uint32_t a[4] = {v.x, v.y, v.z, v.w};
          if constexpr (F == Mx::W8) {
            const int sh = 8 * (at % 4 + j);
#pragma unroll
            for (int g = 0; g < G; g++) mma_mx8(acc[g], a, now.b[j][g], (sw >> sh) & 255u, (now.e[g] >> sh) & 255u);
          } else {
            const uint4 u = shared_get<uint4>(m + 512);
            const uint32_t a1[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
            for (int g = 0; g < G; g++) mma_bf16_16816(acc[g], a, now.b[j][g]), mma_bf16_16816(acc[g], a1, now.b[j][g] + 2);
          }
        }
      }
      if constexpr (!kOnce) now = soon;
      if (i + kSlots < Q) fetch(cur.bx, at + kSlots * kSteps, slot);
      else fetch(to.bx, st2 + (i + kSlots - Q) * kSteps, slot);
      slot = (slot + 1) % kSlots;
    }
#pragma unroll
    for (int g = 0; g < G; g++)
#pragma unroll
      for (int i = 0; i < 4; i++) tot[g][i] += acc[g][i];
    if (last) {
      if (mine) {
        float* out = p.part + int64_t(cur.st / (p.segs * S)) * p.rows * p.N;
#pragma unroll
        for (int g = 0; g < G; g++)
#pragma unroll
          for (int i = 0; i < 2; i++) {
            const int r = g * 8 + 2 * t4 + i;
            if (r >= count) continue;
            float* o = out + int64_t(first + r) * p.N + tile * 16 + r0;
            o[0] = tot[g][i], o[8] = tot[g][2 + i];
          }
        mx_finish(p, cur.bx, cur.by, first, count);
      }
      if (next < 0) break;
      __syncthreads();
      if (threadIdx.x == 0) chain.done(), s_next[turn] = then;
      __syncthreads();
      next = s_next[turn], turn ^= 1, cur = to;
#pragma unroll
      for (int g = 0; g < G; g++)
#pragma unroll
        for (int i = 0; i < 4; i++) tot[g][i] = 0.f;
    }
    st = st2;
  }
  cp_wait<0>();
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
  int32_t* counter = p.counters + by * row_blocks(p.N) + bx;
  __threadfence();
  sync_first(warps * 32);
  if (threadIdx.x == 0) seen = atomicAdd(counter, 1);
  sync_first(warps * 32);
  if (seen != p.splits - 1) return;
  __threadfence();
  const int nb = min(4, (p.N + 31) / 32 - bx * 4), tid = int(held(threadIdx.x)), warp = tid / 32, lane = tid % 32;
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
  if (threadIdx.x == 0) *counter = 0;
}

inline void set_act(GemmArgs& p, Mx f, const MxAct& a) {
  p.q = f == Mx::B16 ? reinterpret_cast<const uint8_t*>(a.b) : f == Mx::W4 ? reinterpret_cast<const uint8_t*>(a.i) : a.q;
  p.e = f == Mx::W4 ? a.ie : a.e;
}
}  // namespace
}  // namespace q27::nc
