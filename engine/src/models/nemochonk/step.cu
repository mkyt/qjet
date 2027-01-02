// See step.h.
#include "step.h"

#include <cstring>

#include "gdn_body.cuh"
#include "launch.cuh"
#include "mx_gemm.cuh"
#include "ops_dev.cuh"
#include "step_gg.cuh"

namespace q27::nc {
namespace {

// Each task: its work items, blocks of kStepThreads threads (some leave part of them idle); run(b) one of them.
constexpr int kReadsAhead = 8;  // reads of weights into the L2 cache that a thread has under way
struct ProductOp {
  GemmArgs a;
  Mx f;
  int nx, ny;
  template <int G, class W, class C>
  __device__ __forceinline__ void run(int b, const W& ready, const C& chain) const {
    static_assert(kGemmRing <= kBlockBytes);
#if !NC_GG
    if (f == Mx::W8) return mx_gemm_staged<Mx::W8, G>(a, nx, ny, b, block_bytes(), ready, chain);
#endif
    mx_gemm_staged<Mx::B16, G>(a, nx, ny, b, block_bytes(), ready, chain);
  }
  // Item b's weights, into the L2 cache: a word of each sector is read (the prefetch instruction is dropped when the
  // memory is busy, most of the time). A thread has kReadsAhead of them on the way.
  __device__ __forceinline__ void prefetch(int b, int32_t* never) const {
    constexpr int kUnroll = 8, kSector = 32;
    const int x = b % nx, z = b / nx / ny, tile = x * kWarps + threadIdx.x / 32, lane = threadIdx.x % 32;
    const int S = a.segs * (mx_seg(f) / 32), n = min(a.K / 32 - z * S, S);
    if (tile * 16 >= a.N) return;
    const uint8_t* q = a.w + tile * mx_tile_bytes(f, a.K) + z * S * mx_step_bytes(f);
    const int sectors = n * mx_step_bytes(f) / kSector;
    uint32_t sum = 0;
    const uint32_t none = uint32_t(nx >> 31);  // 0: a read's address needs the value read kReadsAhead before it
    for (int o = lane; o < sectors; o += 32 * kUnroll) {
      uint32_t v[kUnroll];
#pragma unroll
      for (int i = 0; i < kUnroll; i++)
        v[i] = __ldcg(reinterpret_cast<const uint32_t*>(q + min(o + 32 * i, sectors - 1) * kSector + (i >= kReadsAhead ? v[i - kReadsAhead] & none : 0)));
#pragma unroll
      for (int i = 0; i < kUnroll; i++) sum |= v[i];
    }
    if (sum == 0x7f3a90c5u) *never = int32_t(sum);  // (else the compiler drops the reads)
  }
};
// A product of GGUF weights: an item is gg_item_rows outputs of up to 8 rows.
struct GgProductOp {
  Product p;
  explicit GgProductOp(const Product& x) : p(x) {
    if (!p.ld) p.ld = p.N;
  }
  static int across(const Product& x) { return x.N / gg_item_rows(x.K / 256); }
  static int blocks(const Product& x) { return across(x) * ((x.rows + 7) / 8); }
#if NC_GG
  __device__ __forceinline__ GgTask task() const { return {p.gt, p.K, p.gq, p.gs, 1, p.relu2, p.N, p.ld, p.out}; }
  __device__ __forceinline__ int item(int b, GgItem& o) const {
    const int R = gg_item_rows(p.K / 256), nx = p.N / R, row = b / nx, x = b - row * nx, first = row * 8;
    o.w = p.w + x * bytes(R), o.m = min(8, p.rows - first), o.col = x * R;
#pragma unroll
    for (int k = 0; k < 8; k++) o.a[k] = first + k;
    return 1;
  }
#endif
  __device__ __forceinline__ int64_t bytes(int rows) const { return int64_t(rows) * (p.K / 256) * gg_unit_bytes(p.gt); }
  // (ProductOp::prefetch)
  __device__ __forceinline__ void prefetch(int b, int32_t* never) const {
    const int R = gg_item_rows(p.K / 256), nx = p.N / R;
    if (b >= nx) return;  // (the other rows' items read the same weights)
    const int64_t n = bytes(R);
    const uint8_t* q = p.w + b * n;
    const int sectors = int(n / 32);
    constexpr int kUnroll = 8;
    uint32_t sum = 0;
#pragma unroll 1
    for (int o = threadIdx.x; o < sectors; o += kStepThreads * kUnroll) {
      uint32_t v[kUnroll];
#pragma unroll
      for (int i = 0; i < kUnroll; i++) v[i] = __ldcg(reinterpret_cast<const uint32_t*>(q + int64_t(min(o + kStepThreads * i, sectors - 1)) * 32));
#pragma unroll
      for (int i = 0; i < kUnroll; i++) sum |= v[i];
    }
    if (sum == 0x7f3a90c5u) *never = int32_t(sum);
  }
};
int group_of(int rows) { return rows <= Flow::kFewRows ? 1 : rows <= 16 ? 2 : 4; }

__device__ __forceinline__ Part whole(const float* p, int rows, int N) {
  Part o;
  o.p = p, o.rows = rows, o.N = N;
  return o;
}
struct RouteOp {
  Route r;
  explicit RouteOp(const Route& x) : r(x) {}
  static int blocks(const Route& x) { return (x.T + 7) / 8; }
  template <int G, class W>
  __device__ __forceinline__ void run(int b, const W& ready) const {
    // (where the experts are: the products' and the CPU's tasks look the chosen ones up)
    const int64_t at = int64_t(threadIdx.x) * 128;
    if (at < 2 * M::kExperts * 8) asm volatile("prefetch.global.L2 [%0];" ::"l"(reinterpret_cast<const uint8_t*>(r.tab) + at));
    __shared__ int32_t s_ids[8 * M::kExpertsUsed];
    __shared__ bool s_last;
    if constexpr (G == 1) {  // (no lists: ExpertsOp::run)
      route_body(whole(r.logits, r.T, M::kExperts), r.bias, r.T, r.ids, r.w, b * 8 + threadIdx.x / 32, ready);
      return;
    }
    route_body(whole(r.logits, r.T, M::kExperts), r.bias, r.T, r.ids, r.w, b * 8 + threadIdx.x / 32, ready, s_ids);
    const int n = (r.T + 7) / 8;
    if (n > 1) {  // (the block that is done last lists the experts of all)
      __threadfence();
      __syncthreads();
      if (threadIdx.x == 0) {
        s_last = __nv_atomic_fetch_add(r.counter, 1, __NV_ATOMIC_ACQ_REL, __NV_THREAD_SCOPE_DEVICE) == n - 1;
        if (s_last) *r.counter = 0;
      }
    }
    __syncthreads();
    if (n == 1 || s_last) list(n == 1 ? s_ids : nullptr);
  }
  // The step's experts, each with its assignments (s_ids: the ids, when they are this block's).
  __device__ __forceinline__ void list(const int32_t* s_ids) const {
    constexpr int kE = M::kExperts, kA = M::kExpertsUsed, kN = kStepThreads, kIds = (kStepRows * kA + kN - 1) / kN;
    static_assert(kE == 2 * kN && kStepRows <= 32);
    struct Lists {
      uint32_t tokens[kE];                 // that chose an expert (bits)
      int first[kE];                       // its first entry, or -1
      int before[kStepThreads / 32];
      int16_t a[kStepRows * kA + 1][8];
    };
    auto& m = block_memory<Lists>();
    const int me = threadIdx.x, lane = me % 32, warp = me / 32, count = r.T * kA;
    m.tokens[me] = m.tokens[kN + me] = 0u;
    for (int i = me; i < count; i += kN) *reinterpret_cast<uint4*>(m.a[i]) = make_uint4(~0u, ~0u, ~0u, ~0u);
    __syncthreads();
    int id[kIds];
#pragma unroll
    for (int k = 0; k < kIds; k++) {
      const int i = k * kN + me;
      if (i >= count) break;
      id[k] = s_ids ? s_ids[i] : __ldcg(r.ids + i);
      atomicOr(m.tokens + id[k], 1u << i / kA);
    }
    __syncthreads();
    // Entries: experts 2 me and 2 me + 1
    const uint8_t* up[2];
    int entries[2];
#pragma unroll
    for (int k = 0; k < 2; k++) {
      const uint32_t t = m.tokens[2 * me + k];
      up[k] = t ? r.tab[2 * me + k] : nullptr;
      entries[k] = t && !(size_t(up[k] - r.skip) < r.skip_bytes) ? (__popc(t) + 7) / 8 : 0;
    }
    int sum = entries[0] + entries[1];
#pragma unroll
    for (int o = 1; o < 32; o *= 2) {
      const int x = __shfl_up_sync(0xffffffffu, sum, o);
      if (lane >= o) sum += x;
    }
    if (lane == 31) m.before[warp] = sum;
    __syncthreads();
    int at = sum - entries[0] - entries[1];
#pragma unroll
    for (int w = 0; w < kStepThreads / 32 - 1; w++) at += w < warp ? m.before[w] : 0;
    m.first[2 * me] = entries[0] ? at : -1, m.first[2 * me + 1] = entries[1] ? at + entries[0] : -1;
    if (me == kN - 1) *r.nwork = at + entries[0] + entries[1];
    __syncthreads();
#pragma unroll
    for (int k = 0; k < kIds; k++) {
      const int i = k * kN + me;
      if (i >= count) break;
      const int f = m.first[id[k]], rank = __popc(m.tokens[id[k]] & ((1u << i / kA) - 1u));
      if (f >= 0) m.a[f + rank / 8][rank % 8] = int16_t(i);
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < 2; k++)
      for (int j = 0; j < entries[k]; j++) {
        ExpertWork& x = r.work[at + (k ? entries[0] : 0) + j];
        x.up = up[k], x.down = r.tab[kE + 2 * me + k];
        *reinterpret_cast<uint4*>(x.a) = *reinterpret_cast<const uint4*>(m.a[at + (k ? entries[0] : 0) + j]);
      }
  }
};
// The routed experts (Experts). An item is 128 rows of a first matrix or 64 of a second one, all of K: its sums stay in
// the block. The columns of the products are the entry's assignments. Segments and their order: mx_gemm_body's.
struct ExpertsOp {
  Experts e;
  static constexpr int kUp = M::kExpertInter / 128, kDownRows = 64, kDown = M::kLatent / kDownRows;
  explicit ExpertsOp(const Experts& x) : e(x) {}
  static int across(const Experts& x) { return (x.down ? M::kLatent : M::kExpertInter) / gg_item_rows((x.down ? M::kExpertInter : M::kLatent) / 256); }
  static int blocks(const Experts& x) {
    if (x.gg) return x.T * M::kExpertsUsed * across(x);
    return x.T * M::kExpertsUsed * (x.down ? kDown : kUp);
  }
#if NC_GG
  // GGUF weights: item b (after ready()), gg_items' results. (Read through the L1 cache: step_gg.cuh's activations.)
  __device__ __forceinline__ GgTask task() const {
    return {e.gt, e.down ? M::kExpertInter : M::kLatent, e.gq, e.gs, e.down ? 1 : M::kExpertsUsed, !e.down, e.down ? M::kLatent : M::kExpertInter, e.down ? M::kLatent : M::kExpertInter, e.out};
  }
  template <int G>
  __device__ __forceinline__ int gg_item_of(int b, GgItem& o) const {
    constexpr int kUpR = gg_item_rows(M::kLatent / 256), kDownR = gg_item_rows(M::kExpertInter / 256), kUpN = M::kExpertInter / kUpR, kDownN = M::kLatent / kDownR;
    const int u = e.down ? b / kDownN : b / kUpN, x = e.down ? b % kDownN : b % kUpN;
    const uint8_t* w;
    if constexpr (G == 1) {
      w = e.tab[(e.down ? M::kExperts : 0) + e.ids[u]];
      if (size_t(w - e.skip) < e.skip_bytes) return 0;  // (the CPU's)
      o.a[0] = u, o.m = 1;
#pragma unroll
      for (int k = 1; k < 8; k++) o.a[k] = 0;
    } else {
      if (u >= *e.nwork) return -1;
      const uint4* rec = reinterpret_cast<const uint4*>(e.work + u);
      const uint4 p = rec[0], v = rec[1];
      w = reinterpret_cast<const uint8_t*>(e.down ? uint64_t(p.w) << 32 | p.z : uint64_t(p.y) << 32 | p.x);
      const uint32_t h[4] = {v.x, v.y, v.z, v.w};
      o.m = 0;
#pragma unroll
      for (int k = 0; k < 8; k++) o.a[k] = int16_t(h[k / 2] >> (16 * (k % 2))), o.m += o.a[k] >= 0;
    }
    const int R = e.down ? kDownR : kUpR;
    o.w = w + int64_t(x) * R * ((e.down ? M::kExpertInter : M::kLatent) / 256) * gg_unit_bytes(e.gt), o.col = x * R;
    return 1;
  }
#endif
  // Returns false when neither this item nor any after it has work. G: the launch's (group_of). With few rows an item is
  // one assignment's: two rarely choose the same expert, Route need not sort them, and the second matrices' code for eight
  // at once takes so many registers that the compiler spills those of the other bodies too (the step took 4% longer).
  template <int G, class W>
  __device__ __forceinline__ bool run(int b, const W& ready) const {
    ready();
    const int per = e.down ? kDown : kUp, u = b / per, x = b % per;
    if constexpr (G == 1) {
      const uint8_t* w = e.tab[(e.down ? M::kExperts : 0) + __ldcg(e.ids + u)];
      const int16_t of[8] = {int16_t(u), -1, -1, -1, -1, -1, -1, -1};
      if (size_t(w - e.skip) < e.skip_bytes) return true;  // (the CPU's)
      if (e.down) columns<1>(w, of, x, 1);
      else sums(w, of, x);
      return true;
    }
    if (u >= __ldcg(e.nwork)) return false;
    const uint4* rec = reinterpret_cast<const uint4*>(e.work + u);
    const uint4 p = __ldcg(rec);
    union {
      uint4 v;
      int16_t a[8];
    } of;
    of.v = __ldcg(rec + 1);
    if constexpr (G > 1)  // (always, here)
      if (e.down) {
        int m = 0;  // (the first ones)
#pragma unroll
        for (int k = 0; k < 8; k++) m += of.a[k] >= 0;
        columns<8>(reinterpret_cast<const uint8_t*>(uint64_t(p.w) << 32 | p.z), of.a, x, m);
        return true;
      }
    sums(reinterpret_cast<const uint8_t*>(uint64_t(p.y) << 32 | p.x), of.a, x);
    return true;
  }
  // Four steps' MMAs, added up in acc: q [4] the weights' words, sw their rows' scales, b the activations, sa their scales.
  static __device__ __forceinline__ void four(float (&acc)[4], const uint2* q, const uint32_t* sw, const uint32_t (*b)[2], const uint32_t* sa) {
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const uint32_t w[4] = {e2m1_to_i8(q[j].x), e2m1_to_i8(q[j].x >> 4), e2m1_to_i8(q[j].y), e2m1_to_i8(q[j].y >> 4)};
      int d[4] = {0, 0, 0, 0};
      mma_i8_16832(d, w, b[j]);
      const float s0 = e8m0_value((sw[0] >> (8 * j)) & 255u), s1 = e8m0_value((sw[1] >> (8 * j)) & 255u);
      const float c0 = e8m0_value((sa[0] >> (8 * j)) & 255u), c1 = e8m0_value((sa[1] >> (8 * j)) & 255u);
      acc[0] = fmaf(float(d[0]), s0 * c0, acc[0]), acc[1] = fmaf(float(d[1]), s0 * c1, acc[1]);
      acc[2] = fmaf(float(d[2]), s1 * c0, acc[2]), acc[3] = fmaf(float(d[3]), s1 * c1, acc[3]);
    }
  }
  // Four steps of a tile's weights.
  static __device__ __forceinline__ void load(const uint8_t* w, int K, int st, uint2 (&q)[4], uint32_t (&sw)[2]) {
    const int lane = threadIdx.x % 32;
    const uint32_t* ws = reinterpret_cast<const uint32_t*>(w + K / 32 * mx_step_bytes(Mx::W4) + st / 4 * 64) + lane / 4;
    sw[0] = __ldg(ws), sw[1] = __ldg(ws + 8);
#pragma unroll
    for (int j = 0; j < 4; j++) q[j] = __ldg(reinterpret_cast<const uint2*>(w + (st + j) * mx_step_bytes(Mx::W4)) + lane);
  }
  // Four steps of the lane's activations: row r (r0's; -1: none), c0 and c1 the rows of its results' columns.
  static __device__ __forceinline__ void acts(const MxAct& in, int K, int st, int r, int c0, int c1, uint32_t (&b)[4][2], uint32_t (&sa)[2]) {
    const uint32_t* q = reinterpret_cast<const uint32_t*>(in.i + int64_t(max(r, 0)) * K + st * 32) + threadIdx.x % 4;
#pragma unroll
    for (int j = 0; j < 4; j++) b[j][0] = r >= 0 ? q[8 * j] : 0u, b[j][1] = r >= 0 ? q[8 * j + 4] : 0u;
    sa[0] = c0 >= 0 ? *reinterpret_cast<const uint32_t*>(in.ie + int64_t(c0) * (K / 32) + st) : 0u;
    sa[1] = c1 >= 0 ? *reinterpret_cast<const uint32_t*>(in.ie + int64_t(c1) * (K / 32) + st) : 0u;
  }
  // w: the expert's first matrix, of: the assignments of its 8 columns, x: the item. One loop, its body once
  // in the code: a block that comes from another task reads its instructions from the memory, one line after the other,
  // and unrolled that takes longer than the weights.
  __device__ __forceinline__ void sums(const uint8_t* w, const int16_t* of, int x) const {
    constexpr int kSeg = mx_seg(Mx::W4) / 128;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, r0 = lane / 4, t4 = lane % 4;
    constexpr int K = M::kLatent, n = K / 128;
    w += (x * 8 + warp) * mx_tile_bytes(Mx::W4, K);
    auto row = [&](int c) { return of[c] < 0 ? -1 : of[c] / M::kExpertsUsed; };
    const int r = row(r0), c0 = row(2 * t4), c1 = row(2 * t4 + 1);
    constexpr int kAhead = 3;
    uint2 q[kAhead][4];
    uint32_t sw[kAhead][2], b[2][4][2], sa[2][2];
#pragma unroll
    for (int i = 0; i < kAhead; i++) load(w, K, 4 * i, q[i], sw[i]);
    acts(e.in, K, 0, r, c0, c1, b[0], sa[0]);
    float tot[4] = {0.f, 0.f, 0.f, 0.f}, acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
    for (int i = 0; i < n; i++) {
      if (i + 1 < n) acts(e.in, K, 4 * i + 4, r, c0, c1, b[1], sa[1]);
      four(acc, q[0], sw[0], b[0], sa[0]);
      if ((i + 1) % kSeg == 0 || i + 1 == n)
#pragma unroll
        for (int k = 0; k < 4; k++) tot[k] += acc[k], acc[k] = 0.f;
#pragma unroll
      for (int k = 0; k < kAhead; k++)
#pragma unroll
        for (int j = 0; j < 4; j++) {
          if (k + 1 < kAhead) q[k][j] = q[k + 1][j];
          if (j < 2 && k + 1 < kAhead) sw[k][j] = sw[k + 1][j];
          if (k == 0) b[0][j][0] = b[1][j][0], b[0][j][1] = b[1][j][1], sa[0][j / 2] = sa[1][j / 2];
        }
      if (i + kAhead < n) load(w, K, 4 * (i + kAhead), q[kAhead - 1], sw[kAhead - 1]);
    }
    auto& s_v = block_memory<float[8][128]>();
    s_v[2 * t4][warp * 16 + r0] = tot[0], s_v[2 * t4 + 1][warp * 16 + r0] = tot[1];
    s_v[2 * t4][warp * 16 + r0 + 8] = tot[2], s_v[2 * t4 + 1][warp * 16 + r0 + 8] = tot[3];
    __syncthreads();
    // (a warp a column)
    const int a = of[warp];
    if (a < 0) return;
    const float4 v = *reinterpret_cast<const float4*>(&s_v[warp][lane * 4]);
    emit4(e.out, (int64_t(a) * M::kExpertInter + x * 128) / 4 + lane, make_float4(relu2f(v.x), relu2f(v.y), relu2f(v.z), relu2f(v.w)));
  }
  // w: the expert's second matrix, by columns (mx.h): only those are read whose activation is not 0 in one of the
  // entry's assignments. A warp a segment, kPart steps at a time: it lists the columns, whose sectors (its lanes' bytes:
  // rows r and r + 8 of a tile) come through a ring in shared memory, and takes them four at a time. The blocks' sums
  // are integers, so their order is free; those of no column add 0.
  static __device__ __forceinline__ int dot4(int a, int b, int c) {
    asm("dp4a.s32.s32 %0, %1, %2, %0;" : "+r"(c) : "r"(a), "r"(b));
    return c;
  }
  static constexpr int kPart = 8, kBatch = 16, kBatches = 4, kPad = 0x8000;
  struct Columns {
    uint8_t q[8][kPart * 32];  // by assignment: the listed columns' activations
    uint16_t at[kPart * 32];   // their places: step 32 + byte. A step's are a multiple of 4: kPad and more, activations 0
    uint8_t scale[8][kPart];
    uint8_t ring[kBatches][kBatch][32];
  };
  // A: the most assignments, m: the entry's.
  template <int A>
  __device__ __forceinline__ void columns(const uint8_t* w, const int16_t* of, int x, int m) const {
    constexpr int K = M::kExpertInter, kSeg = mx_seg(Mx::W4) / 32;
    static_assert(K == 8 * mx_seg(Mx::W4) && kSeg % kPart == 0);
    const int warp = int(held(threadIdx.x / 32)), lane = int(held(threadIdx.x % 32)), half = x % 2;
    w += x / 2 * int64_t(K / 32 * kColRecord);
    const uint32_t s = shared_at(&block_memory<Columns[8]>()[warp]), ring = s + offsetof(Columns, ring), listed = s + offsetof(Columns, at),
                   scales = s + offsetof(Columns, scale);
    float acc[A][2];
#pragma unroll
    for (int k = 0; k < A; k++) acc[k][0] = acc[k][1] = 0.f;
    // Steps' activations, 8 of the columns a lane in the order of their bytes, and their scales. The next steps' are read
    // while these are at work (kAhead: not with many assignments, for the registers).
    constexpr bool kAhead = A == 1;
    struct Acts {
      uint32_t a[A][2];
      uint2 scale;
    } now, soon;
    auto acts = [&](Acts& t, int st0) {
#pragma unroll
      for (int k = 0; k < A; k++) {
        const uint32_t* p = reinterpret_cast<const uint32_t*>(e.in.i + int64_t(max(int(of[k]), 0)) * K + (st0 + lane / 4) * 32) + lane % 4;
        t.a[k][0] = k < m ? p[0] : 0u, t.a[k][1] = k < m ? p[4] : 0u;
      }
      if (lane < m) t.scale = *reinterpret_cast<const uint2*>(e.in.ie + int64_t(of[lane]) * (K / 32) + st0);
    };
    if (kAhead) acts(now, warp * kSeg);
#pragma unroll 1
    for (int st0 = warp * kSeg; st0 < (warp + 1) * kSeg; st0 += kPart) {
      if (!kAhead) acts(now, st0);
      else if (st0 + kPart < (warp + 1) * kSeg) acts(soon, st0 + kPart);
      const uint8_t* rec = w + st0 * kColRecord;
      uint32_t rows[kPart / 2];  // the scales of the lane's two rows
#pragma unroll
      for (int j = 0; j < kPart; j += 2) {
        const uint8_t* p = rec + j * kColRecord + half * 64 + lane / 8 * 16 + lane % 8;
        rows[j / 2] = __ldg(p) | uint32_t(__ldg(p + 8)) << 8 | uint32_t(__ldg(p + kColRecord)) << 16 | uint32_t(__ldg(p + kColRecord + 8)) << 24;
      }
      uint32_t any[2] = {0u, 0u};
#pragma unroll
      for (int k = 0; k < A; k++) any[0] |= now.a[k][0], any[1] |= now.a[k][1];
      if (lane < m) shared_set<uint32_t>(scales + lane * kPart, now.scale.x), shared_set<uint32_t>(scales + lane * kPart + 4, now.scale.y);
      uint32_t mask = 0;
#pragma unroll
      for (int j = 0; j < 8; j++) mask |= uint32_t((any[j / 4] >> (8 * (j % 4)) & 255u) != 0) << j;
      // The step's columns (four lanes), then the steps before it
      int count = 0, at = 0;
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const int c = __shfl_sync(0xffffffffu, __popc(mask), (lane & ~3) + j);
        count += c, at += j < lane % 4 ? c : 0;
      }
      const int whole4 = (count + 3) & ~3;
      int n = whole4;
#pragma unroll
      for (int o = 4; o < 32; o *= 2) {
        const int y = __shfl_up_sync(0xffffffffu, n, o);
        if (lane >= o) n += y;
      }
      const int begin = n - whole4;
      at += begin;
      n = __shfl_sync(0xffffffffu, n, 31);
      for (; mask; mask &= mask - 1u) {
        const int j = __ffs(mask) - 1;
#pragma unroll
        for (int k = 0; k < A; k++) shared_set<uint8_t>(s + k * kPart * 32 + at, now.a[k][j / 4] >> (8 * (j % 4)));
        shared_set<uint16_t>(listed + 2 * at++, uint32_t(lane * 8 + j));
      }
      if (lane % 4 < whole4 - count) {
        const int pad = begin + count + lane % 4;
#pragma unroll
        for (int k = 0; k < A; k++) shared_set<uint8_t>(s + k * kPart * 32 + pad, 0u);
        shared_set<uint16_t>(listed + 2 * pad, uint32_t(kPad | lane / 4 * 32));
      }
      __syncwarp();
      auto fetch = [&](int b) {
        const int i = b * kBatch + lane / 2, c = i < n ? int(shared_get<uint16_t>(listed + 2 * i)) : kPad;
        if (c < kPad)
          cp_async16z(ring + (b % kBatches * kBatch * 2 + lane) * 16, rec + c / 32 * kColRecord + 128 + c % 32 * 64 + half * 32 + lane % 2 * 16, true);
        cp_commit();
      };
#pragma unroll
      for (int b = 0; b < kBatches; b++) fetch(b);
      int d[A][2];
#pragma unroll
      for (int k = 0; k < A; k++) d[k][0] = d[k][1] = 0;
      // (U fours of columns at once: the loads from the shared memory are waited for together)
      constexpr int U = A <= 2 ? kBatch / 4 : 1;
#pragma unroll 1
      for (int i = 0; i < n; i += 4 * U) {
        if (i % kBatch == 0) {
          cp_wait<kBatches - 1>();
          __syncwarp();
        }
        int y[U][A][2], st[U + 1];
#pragma unroll
        for (int u = 0; u <= U; u++) {
          const int x = i + 4 * u, a = shared_get<uint16_t>(listed + 2 * x);  // (past the list: what follows it)
          st[u] = x < n ? (a & 255) / 32 : -1;
        }
#pragma unroll
        for (int u = 0; u < U; u++) {
          const uint32_t p = ring + (i % (kBatches * kBatch) + 4 * u) * 32 + lane;
          const uint32_t c = shared_get<uint8_t>(p) | uint32_t(shared_get<uint8_t>(p + 32)) << 8 | uint32_t(shared_get<uint8_t>(p + 64)) << 16 | uint32_t(shared_get<uint8_t>(p + 96)) << 24;
          const int v0 = int(e2m1_to_i8(c)), v1 = int(e2m1_to_i8(c >> 4));
#pragma unroll
          for (int k = 0; k < A; k++) {
            if (A > 2 && k % 2 == 0 && k >= m) break;
            const int q = int(shared_get<uint32_t>(s + k * kPart * 32 + i + 4 * u));
            if (U > 1) y[u][k][0] = dot4(v0, q, 0), y[u][k][1] = dot4(v1, q, 0);
            else d[k][0] = dot4(v0, q, d[k][0]), d[k][1] = dot4(v1, q, d[k][1]);  // (fewer registers)
          }
        }
#pragma unroll
        for (int u = 0; u < U; u++) {
          if (st[u] < 0) break;
          const uint32_t r = rows[st[u] / 2] >> (16 * (st[u] % 2));
          const bool end = st[u + 1] != st[u];
          const float r0 = end ? e8m0_value(r & 255u) : 0.f, r1 = end ? e8m0_value(r >> 8 & 255u) : 0.f;
#pragma unroll
          for (int k = 0; k < A; k++) {
            if (A > 2 && k % 2 == 0 && k >= m) break;
            if (U > 1) d[k][0] += y[u][k][0], d[k][1] += y[u][k][1];
            if (!end) continue;
            const float f = k < m ? e8m0_value(shared_get<uint8_t>(scales + k * kPart + st[u])) : 0.f;
            acc[k][0] = fmaf(float(d[k][0]), r0 * f, acc[k][0]), acc[k][1] = fmaf(float(d[k][1]), r1 * f, acc[k][1]);
            d[k][0] = d[k][1] = 0;
          }
        }
        if ((i + 4 * U) % kBatch == 0) {
          __syncwarp();
          fetch(i / kBatch + kBatches);
        }
      }
      cp_wait<0>();
      __syncwarp();
      if (kAhead) now = soon;
    }
    __syncthreads();
    auto& s_p = block_memory<float[8][8][2][32]>();
#pragma unroll
    for (int k = 0; k < A; k++) s_p[k][warp][0][lane] = acc[k][0], s_p[k][warp][1][lane] = acc[k][1];
    __syncthreads();
    // (a warp an assignment)
    const int to = of[warp];
    if (to < 0) return;
    float* y = e.out.x + int64_t(to) * M::kLatent + x * kDownRows + lane / 8 * 16 + lane % 8;
#pragma unroll
    for (int h = 0; h < 2; h++) {
      float v = 0.f;
#pragma unroll
      for (int k = 0; k < 8; k++) v += s_p[warp][k][h][lane];
      y[8 * h] = v;
    }
  }
};
struct PublishOp {
  Publish u;
  explicit PublishOp(const Publish& x) : u(x) {}
  static int blocks(const Publish& x) { return x.T > 0; }
  template <class W>
  __device__ __forceinline__ void run(int, const W& ready) const {
    ready();
    publish_body<NC_GG != 0>(u.ids, u.lat, u.T, u.link);
  }
};
struct CombineOp {
  Combine c;
  explicit CombineOp(const Combine& x) : c(x) {}
  static int blocks(const Combine& x) { return x.T; }
  template <class W>
  __device__ __forceinline__ void run(int b, const W& ready) const {
    combine_body(whole(c.y, c.T * M::kExpertsUsed, M::kLatent), nullptr, c.w, c.nw, c.out, c.link, c.ids, b, ready);
  }
};
struct PrepOp {
  GdpPrep g;
  explicit PrepOp(const GdpPrep& x) : g(x) {}
  static int blocks(const GdpPrep& x) { return x.T * M::kKHeads; }
  template <class W>
  __device__ __forceinline__ void run(int b, const W& ready) const {
    if (threadIdx.x >= kPrepThreads) {
      ready();
      return;
    }
    gdp_prep_body([&](int64_t t, int c) { return __ldcg(g.x + t * M::kGdpIn + c); }, [&](int t, int h) { return __ldcg(g.alpha + t * g.ld_a + h); },
                  [&](int t, int i) { return __ldcg(g.beta + t * g.ld_b + i); }, g.conv, g.conv_w, g.a, g.dt, g.q, g.k, g.v, g.g, g.b,
                  g.lm, g.stride, b / M::kKHeads, b % M::kKHeads, ready);
  }
};
struct StepsOp {
  GdpSteps g;
  static constexpr int kC = M::kVDim / kCols;
  explicit StepsOp(const GdpSteps& x) : g(x) {}
  static int blocks(const GdpSteps& x) { return x.lanes * M::kVHeads * kC; }
  template <class W>
  __device__ __forceinline__ void run(int b, const W& ready) const {
    const int z = b / (M::kVHeads * kC), y = b / M::kVHeads % kC, h = b % M::kVHeads;
    const int64_t r = int64_t(g.lm->first[z]) * M::kUpdates;
    const int T = (g.lm->first[z + 1] - g.lm->first[z]) * M::kUpdates;
    gdn_recurrent_body<M>(h, y * kCols, g.q + r * M::kQ, g.k + r * M::kQ, g.v + r * M::kGv, g.g + r * M::kVHeads,
                          g.b + r * M::kVHeads, T, g.ssm + g.lm->lane_slot[z] * g.stride, nullptr, g.o + r * M::kGv, ready);
  }
};
// GdpPrep, GdpSteps and GdpOut of one lane's head (the bits of gdp_prep_body, gdn_recurrent_body and gdp_out_body). Thread
// (r, c) holds rows 32 r .. 32 r + 31 of the state's column c. Two rows of the step at a time: four warps prepare each.
struct GdpOp {
  GdpPrep p;
  const float* ssm;
  const float* w;
  Out out;
  explicit GdpOp(const Gdp& x) : p(x.p), ssm(x.t.ssm), w(x.u.w), out(x.u.out) { lanes = x.t.lanes; }
  int lanes;
  static int blocks(const Gdp& x) { return x.t.lanes * M::kVHeads; }
  static constexpr int R = M::kUpdates, DK = M::kKDim, DV = M::kVDim, C = M::kConvK, H = M::kKHeads;
  static constexpr int kCh = 6, kRows = DK * DV / kStepThreads, kParts = DK / 16;  // (channels a thread prepares: 4 of q or a k, 2 of a v)
  struct Mem {
    float f[4][32][kCh][C], old[4][32][kCh][C];  // the convolution's weights, the state's rows
    struct Token {
      float k[R][DK], q[DK], v[R][DV], g, b[R];
    } tok[2];
    float pk[kParts][DV], pq[kParts][DV], delta[DV], o[2][DV];
  };
  template <class W>
  __device__ __forceinline__ void run(int item, const W& ready) const {
    static_assert(M::kVHeads == H && kRows == 32 && DV == 64 && DK == 128 && C == 4);
    const int tid = int(held(threadIdx.x)), warp = tid / 32, lane = tid % 32, z = item / H, h = item % H;
    const int64_t slot = p.lm->lane_slot[z] * p.stride;
    const int first = p.lm->first[z], T = p.lm->first[z + 1] - first;
    auto& m = block_memory<Mem>();
    const int kind = warp % 4;
    // Channel i of the thread, in the convolution
    auto channel = [&](int i) {
      if (i < 4) return (kind == 0 ? h * DK : M::kQ + ((kind - 1) * H + h) * DK) + lane * 4 + i;
      return M::kQ + R * M::kQ + (kind * H + h) * DV + lane * 2 + i - 4;  // (kind < R)
    };
    const int n = kind < R ? kCh : 4;
    if (warp < 4)
#pragma unroll
      for (int i = 0; i < kCh; i++) {
        if (i >= n) break;
        const int at = channel(i);
        *reinterpret_cast<float4*>(m.f[kind][lane][i]) = reinterpret_cast<const float4*>(p.conv_w)[at];
        const float* q = p.conv + slot + at * (C - 1);
        *reinterpret_cast<float4*>(m.old[kind][lane][i]) = make_float4(q[0], q[1], q[2], 0.f);
      }
    float S[kRows];
    const float* st = ssm + slot + int64_t(h) * DK * DV;
#pragma unroll
    for (int i = 0; i < kRows; i++) S[i] = st[(tid / DV * kRows + i) * DV + tid % DV];
    const float a_h = p.a[h], dt_h = p.dt[h];
    const float4 nw = reinterpret_cast<const float4*>(w)[h * (DV / 4) + lane % 16];
    ready();
#pragma unroll 1
    for (int t0 = 0; t0 < T; t0 += 2) {
      const int j = warp / 4, dep = t0 + j, t = first + dep;
      if (dep < T) {
        float y[kCh];
#pragma unroll
        for (int i = 0; i < kCh; i++) {
          y[i] = 0.f;
          if (i >= n) break;
          const int at = channel(i);
          float x[C];
#pragma unroll
          for (int c = 0; c < C; c++) {
            const int back = C - 1 - c;
            x[c] = dep - back < 0 ? m.old[kind][lane][i][min(dep + c, C - 1)] : __ldcg(p.x + int64_t(t - back) * M::kGdpIn + at);
          }
          const float4 f = *reinterpret_cast<const float4*>(m.f[kind][lane][i]);
          y[i] = siluf(fmaf(f.w, x[3], fmaf(f.z, x[2], fmaf(f.y, x[1], fmaf(f.x, x[0], 0.f)))));
        }
        auto& k = m.tok[j];
        const int64_t row = int64_t(t) * R;
        float r = rsqrtf(warp_sum(fmaf(y[3], y[3], fmaf(y[2], y[2], fmaf(y[1], y[1], y[0] * y[0])))) + 1e-6f);
        if (kind == 0) r *= 0.08838834764831845f;  // 1 / sqrt(128)
        const float4 u = make_float4(y[0] * r, y[1] * r, y[2] * r, y[3] * r);
        reinterpret_cast<float4*>(kind == 0 ? k.q : k.k[kind - 1])[lane] = u;
        if (kind) reinterpret_cast<float4*>(p.k + ((row + kind - 1) * H + h) * DK)[lane] = u;
        if (kind < R) {
          const float2 e = make_float2(y[4], y[5]);
          reinterpret_cast<float2*>(k.v[kind])[lane] = e, reinterpret_cast<float2*>(p.v + ((row + kind) * H + h) * DV)[lane] = e;
        } else if (lane < R) {
          const float b = sigmoidf(__ldcg(p.beta + int64_t(t) * p.ld_b + lane * H + h));
          const float g = lane ? 0.f : softplusf(__ldcg(p.alpha + int64_t(t) * p.ld_a + h) + dt_h) * a_h;
          k.b[lane] = b, p.b[(row + lane) * H + h] = b, p.g[(row + lane) * H + h] = g;
          if (lane == 0) k.g = g;
        }
      }
      __syncthreads();
      const int rr = tid / DV, c = tid % DV, here = min(2, T - t0);
#pragma unroll 1
      for (int s = 0; s < here * R; s++) {
        const auto& k = m.tok[s / R];
        const int u = s % R;
        const bool last = u == R - 1;
        const float decay = u == 0 ? expf(k.g) : 1.f;
        const float4* k4 = reinterpret_cast<const float4*>(k.k[u]) + rr * (kRows / 4);
        const float4* q4 = reinterpret_cast<const float4*>(k.q) + rr * (kRows / 4);
#pragma unroll
        for (int e = 0; e < 2; e++) {
          float ak = 0.f, aq = 0.f;
#pragma unroll
          for (int i = 0; i < 4; i++) {
            float* v = S + 16 * e + 4 * i;
            v[0] *= decay, v[1] *= decay, v[2] *= decay, v[3] *= decay;
            const float4 x = k4[4 * e + i];
            ak = fmaf(v[3], x.w, fmaf(v[2], x.z, fmaf(v[1], x.y, fmaf(v[0], x.x, ak))));
            if (last) {
              const float4 q = q4[4 * e + i];
              aq = fmaf(v[3], q.w, fmaf(v[2], q.z, fmaf(v[1], q.y, fmaf(v[0], q.x, aq))));
            }
          }
          m.pk[2 * rr + e][c] = ak;
          if (last) m.pq[2 * rr + e][c] = aq;
        }
        __syncthreads();
        if (rr == 0) {
          float kv = 0.f, qv = 0.f, kq = 0.f;
#pragma unroll
          for (int i = 0; i < kParts; i++) kv += m.pk[i][c];
          const float dl = (k.v[u][c] - kv) * k.b[u];
          m.delta[c] = dl;
          if (last) {
#pragma unroll
            for (int i = 0; i < kParts; i++) qv += m.pq[i][c];
#pragma unroll
            for (int i = 0; i < DK / 32; i++) kq = fmaf(k.k[u][lane + 32 * i], k.q[lane + 32 * i], kq);
            m.o[s / R][c] = fmaf(dl, warp_sum(kq), qv);
          }
        }
        __syncthreads();
        const float dl = m.delta[c];
#pragma unroll
        for (int i = 0; i < kRows / 4; i++) {
          const float4 x = k4[i];
          S[4 * i] = fmaf(x.x, dl, S[4 * i]), S[4 * i + 1] = fmaf(x.y, dl, S[4 * i + 1]);
          S[4 * i + 2] = fmaf(x.z, dl, S[4 * i + 2]), S[4 * i + 3] = fmaf(x.w, dl, S[4 * i + 3]);
        }
      }
      __syncthreads();
      if (warp < here) {  // (a warp a row; its halves write the same)
        const int l = lane % 16;
        const int64_t t = first + t0 + warp;
        const float4 a = reinterpret_cast<const float4*>(m.o[warp])[l];
        const float4 g = __ldcg(reinterpret_cast<const float4*>(p.x + t * M::kGdpIn + M::kConvDim + h * DV) + l);
        float4 v = make_float4(a.x * siluf(g.x), a.y * siluf(g.y), a.z * siluf(g.z), a.w * siluf(g.w));
        float s = sq4(v);
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        s = rsqrtf(s / DV + M::kEps);
        v.x *= s * nw.x, v.y *= s * nw.y, v.z *= s * nw.z, v.w *= s * nw.w;
        emit4(out, (t * H + h) * (DV / 4) + l, v);
      }
      __syncthreads();
    }
  }
};
struct KvStoreOp {
  KvStore k;
  explicit KvStoreOp(const KvStore& x) : k(x) {}
  static int blocks(const KvStore& x) { return x.T; }
  template <class W>
  __device__ __forceinline__ void run(int b, const W& ready) const {
    ready();
    if (threadIdx.x < 160)
      kv_store_body([&](int64_t t, int c) { return k.x[t * k.ld + c]; }, k.k_at, k.v_at, k.ik, k.nw, k.nb, k.sq, k.pool, b);
  }
};

struct GdpOutOp {
  GdpOut g;
  explicit GdpOutOp(const GdpOut& x) : g(x) {}
  static int blocks(const GdpOut& x) { return (x.T * (M::kGv / 4) + kStepThreads - 1) / kStepThreads; }
  template <class W>
  __device__ __forceinline__ void run(int b, const W& ready) const { gdp_out_body(g.o, g.z, g.ldz, g.w, g.T, g.out, int64_t(b) * kStepThreads + threadIdx.x, ready); }
};
enum Kind : uint8_t { kExperts, kProduct, kPort, kRoute, kPublish, kCombine, kPrep, kSteps, kGdpOut, kKvStore, kGdp, kGgProduct };
}  // namespace

struct Flow::Args {
  static constexpr int kPool = 28 * 1024;
  int32_t* ctl;
  MovesLink moves;
  int n;
  int items[kTasks];
  uint16_t at[kTasks];    // its work's place in the pool
  uint8_t kind[kTasks];
  bool own[kTasks];       // its items belong to the first kOwners blocks
  int8_t dep[kTasks][kDeps];
  int used;
  alignas(8) uint8_t pool[kPool];
};

namespace {
// ctl: [1] blocks that have started, [2] scratch, [3] blocks that wait with an item's weights, [4] blocks that read weights into the L2 cache, [8 ..] blocks on each of the owners'
// multiprocessors; [kDone + i], [kTaken + i], [kRead + i]: task i's items done, taken, prefetched (each
// next to those of the other tasks: every free block looks at them all the time).
constexpr int kDone = 32, kTaken = kDone + Flow::kTasks, kRead = kTaken + Flow::kTasks;
static_assert(Flow::kCtl >= kRead + Flow::kTasks);
__device__ __forceinline__ int peek(int32_t* p) { return __nv_atomic_load_n(p, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE); }
__device__ __forceinline__ int count(int32_t* p, int n = 1) { return __nv_atomic_fetch_add(p, n, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE); }

constexpr bool product_kind(int kind) { return kind == kProduct || (NC_GG && kind == kGgProduct); }
constexpr int kLoopDeps = NC_GG ? Flow::kDeps : 3;  // (the tasks of GGUF weights alone have more)
#if NC_GG
constexpr int kGgChain = 3;   // items of GGUF weights that a block may take after one without looking at the other tasks
#endif
constexpr int kResident = 2;  // blocks a multiprocessor holds (by their registers: 64 a thread are an item's weights)
// The short tasks have multiprocessors of their own, whose instruction caches keep their code: next to the products they
// would read it anew for each task, which takes longer than the work. For the same reason the tasks of a block or two (on
// which all others wait) are on yet others, by their kinds: item b is owner (first_owner(kind) + b) % kOwners's. The
// blocks on the other multiprocessors share the items of all other tasks: each takes one of the first task that can run.
constexpr int kWideSms = 24, kSingleSms = 5, kOwnerSms = kWideSms + kSingleSms;
constexpr int kWide = kWideSms * kResident, kOwners = kOwnerSms * kResident;
__device__ __forceinline__ int first_owner(int kind) {
  return kind == kPort ? kWide : kind == kRoute || kind == kPublish ? kWide + 1 : kind == kCombine || kind == kKvStore ? kWide + 2 : kind == kGdpOut ? kWide + 3 : 0;
}
// Blocks (on multiprocessors of their own) that copy the experts that move, and take items when there are none.
constexpr int kMoverSms = 4, kMovers = kMoverSms * kResident;
constexpr unsigned kPollNs = 64;
// Blocks that may wait with an item's weights (never all: others run what they wait for), and that may read a later
// product's weights into the L2 cache at once. (G: group_of the step's rows. With many rows the blocks have more to do.)
template <int G>
constexpr int kStaged = G == 1 ? 150 : 96;
template <int G>
constexpr int kFetchers = G == 1 ? 96 : 32;

// This block's number among the owners, or kOwners and more (kOwners + kMovers and more: no mover). (All blocks are resident at once, kResident on each
// multiprocessor.)
__device__ __forceinline__ int owner(int32_t* ctl) {
  __shared__ int number;
  if (threadIdx.x == 0) {
    __nv_atomic_fetch_add(ctl + 1, 1, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
    int sm, n;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
    asm volatile("mov.u32 %0, %%nsmid;" : "=r"(n));
    if (n * kResident != int(gridDim.x)) number = blockIdx.x;  // (the numbers may have gaps)
    else if (sm >= kOwnerSms) number = kOwners + (sm < kOwnerSms + kMoverSms ? 0 : kMovers);
    else {
      const int k = __nv_atomic_fetch_add(ctl + 8 + sm % 24, sm < 24 ? 1 : 256, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
      number = sm < kWideSms ? sm + kWideSms * (k & 255) : kWide + sm - kWideSms + kSingleSms * (k >> 8);
    }
  }
  __syncthreads();
  const int i = number;
  __syncthreads();
  return i;
}

// A chunk of the experts that move, if there is one.
__device__ __forceinline__ bool move_chunk(const MovesLink& m) {
  __shared__ int s_chunk;
  __shared__ uint32_t s_goal;
  if (threadIdx.x == 0) {
    const uint32_t goal = *const_cast<volatile uint32_t*>(&m.list->goal);
    uint32_t t = __nv_atomic_load_n(m.count, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
    s_chunk = -1, s_goal = goal;
    if (t != goal) {
      __threadfence_system();  // (the list was written before its goal)
      while (t != goal && !__nv_atomic_compare_exchange_n(m.count, &t, t + 1, false, __NV_ATOMIC_RELAXED, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE)) {}
      if (t != goal) s_chunk = int(t - (goal - m.list->chunks));
    }
  }
  __syncthreads();
  const int c = s_chunk;
  const uint32_t goal = s_goal;
  __syncthreads();
  if (c < 0) return false;
  const int each = ExpertMoves::chunks_of(m.list->bytes), k = c / each;
  const int64_t bytes = m.list->size[k];
  const uint8_t *hot = m.list->hot[k], *cold = m.list->cold[k];
  uint8_t *vram = m.list->vram[k], *host = m.list->host[k];
  const int64_t at = int64_t(c % each) * ExpertMoves::kChunk + int64_t(threadIdx.x) * 16, left = bytes - at;  // (a multiple of 16)
  constexpr int R = int(ExpertMoves::kChunk / (kStepThreads * 16)), kStride = kStepThreads * 16;
  uint4 a[R], b[R];
#pragma unroll
  for (int r = 0; r < R; r++) {
    a[r] = b[r] = make_uint4(0, 0, 0, 0);
    if (r * kStride < left) a[r] = __ldcg(reinterpret_cast<const uint4*>(hot + at + r * kStride));
    if (r * kStride < left) b[r] = __ldcg(reinterpret_cast<const uint4*>(cold + at + r * kStride));
  }
#pragma unroll
  for (int r = 0; r < R; r++) {
    if (r * kStride < left) *reinterpret_cast<uint4*>(vram + at + r * kStride) = a[r];
    if (r * kStride < left) *reinterpret_cast<uint4*>(host + at + r * kStride) = b[r];
  }
  __threadfence_system();
  __syncthreads();
  if (threadIdx.x == 0 && __nv_atomic_fetch_add(m.count + 1, 1u, __NV_ATOMIC_ACQ_REL, __NV_THREAD_SCOPE_DEVICE) + 1u == goal) {
    __threadfence_system();
    *const_cast<volatile uint32_t*>(&m.list->done) = goal;
  }
  return true;
}

// What a block does next: item b of task i, which can run now or (staged) will once its weights are loaded; prefetch the
// weights of that item; look again; leave.
struct Next {
  enum : int { kRun, kStage, kPrefetch, kIdle, kLeave };
  int what, i, b;
};
// From task `from` on, all before which are taken (updated). wait: until there is something. In the first warp; the block's others wait.
template <int G, class A>
__device__ __forceinline__ Next next_item(const A& w, int& from, bool wait) {
  __shared__ Next next;
  __shared__ int s_from;
  if (threadIdx.x < 32) {
    const int lane = threadIdx.x;
    Next x = {Next::kIdle, 0, 0};
    for (;;) {
      const int j = from + lane;
      const bool mine = j < w.n && !w.own[j];
      const bool open = mine && peek(w.ctl + kTaken + j) < w.items[j];
      bool can = open;
#pragma unroll
      for (int d = 0; d < kLoopDeps; d++) {
        const int k = open ? w.dep[j][d] : -1;
        if (k >= 0) can &= peek(w.ctl + kDone + k) >= w.items[k];
      }
      const uint32_t left = __ballot_sync(0xffffffffu, open), now = __ballot_sync(0xffffffffu, can);
      if (!left) {
        from += 32;
        if (from < w.n) continue;
        x.what = Next::kLeave;
        break;
      }
      from += __ffs(left) - 1;
      if (now) {
        const int l = __ffs(now) - 1;
        if (lane == l) x.i = j, x.b = count(w.ctl + kTaken + j), x.what = x.b < w.items[j] ? Next::kRun : Next::kIdle;
        x.i = __shfl_sync(0xffffffffu, x.i, l), x.b = __shfl_sync(0xffffffffu, x.b, l), x.what = __shfl_sync(0xffffffffu, x.what, l);
        if (x.what == Next::kIdle) continue;
        break;
      }
      // Nothing can run: the first product that will
      const uint32_t later = __ballot_sync(0xffffffffu, open && product_kind(w.kind[j]));
      const uint32_t cold = __ballot_sync(0xffffffffu, (later >> lane & 1u) && peek(w.ctl + kRead + j) < w.items[j]);
      if (later) {
        const int l = __ffs(later) - 1;
        if (lane == l) {
          if (peek(w.ctl + 3) < kStaged<G>) {
            if (count(w.ctl + 3) < kStaged<G>) x.i = j, x.b = count(w.ctl + kTaken + j), x.what = x.b < w.items[j] ? Next::kStage : Next::kIdle;
            if (x.what != Next::kStage) count(w.ctl + 3, -1);
          }
        }
        x.i = __shfl_sync(0xffffffffu, x.i, l), x.b = __shfl_sync(0xffffffffu, x.b, l), x.what = __shfl_sync(0xffffffffu, x.what, l);
        if (x.what == Next::kStage) break;
      }
      if (cold) {
        const int l = __ffs(cold) - 1;
        if (lane == l && peek(w.ctl + 4) < kFetchers<G>) {
          if (count(w.ctl + 4) < kFetchers<G>) x.i = j, x.b = count(w.ctl + kRead + j), x.what = x.b < w.items[j] ? Next::kPrefetch : Next::kIdle;
          if (x.what != Next::kPrefetch) count(w.ctl + 4, -1);
        }
        x.i = __shfl_sync(0xffffffffu, x.i, l), x.b = __shfl_sync(0xffffffffu, x.b, l), x.what = __shfl_sync(0xffffffffu, x.what, l);
        if (x.what == Next::kPrefetch) break;
      }
      if (!wait) break;
      __nanosleep(kPollNs);
    }
    if (lane == 0) next = x, s_from = from;
  }
  __syncthreads();
  const Next x = next;
  from = s_from;
  __syncthreads();
  return x;
}

// A block's further items of a product (mx_gemm_staged), while there are more than the blocks could take at once: the
// others have none to wait for.
struct Chain {
  int32_t *finished, *taken;  // the task's counters
  int items, blocks;
  __device__ __forceinline__ int claim(int b) const {
    if (b + blocks >= items) return -1;
    const int n = count(taken);
    return n < items ? n : -1;
  }
  __device__ __forceinline__ void done() const { __nv_atomic_fetch_add(finished, 1, __NV_ATOMIC_RELEASE, __NV_THREAD_SCOPE_DEVICE); }
};

template <int G, class A>
__global__ void __launch_bounds__(kStepThreads, kResident) flow_kernel(const __grid_constant__ A w) {
  pdl_trigger();
  const int me = owner(w.ctl);
  bool waited = false;
  // (All blocks are resident at once, launch(): an item may wait for those of any other block. An owner goes through its
  // items in the tasks' order.)
  for (int i = me < kOwners ? -1 : 0, b = 0, from = 0;;) {
    int what = Next::kStage;
    if (me < kOwners) {
      do {
        if (++i == w.n) break;
        b = (me + kOwners - first_owner(w.kind[i])) % kOwners;
      } while (!w.own[i] || b >= w.items[i]);
      if (i == w.n) break;
    } else {
      const bool mover = me < kOwners + kMovers && w.moves.list;
      const int last = w.n - 1;
      if (mover && move_chunk(w.moves)) {  // (more of them until the launch's tasks are done)
        __shared__ bool s_more;
        if (threadIdx.x == 0) s_more = peek(w.ctl + kDone + last) < w.items[last];
        __syncthreads();
        const bool more = s_more;
        __syncthreads();
        if (more) continue;
      }
      const Next x = next_item<G>(w, from, !mover);
      if (x.what == Next::kIdle) continue;
      if (x.what == Next::kLeave) break;
      if (x.what == Next::kPrefetch) {
        if (NC_GG && w.kind[x.i] == kGgProduct) reinterpret_cast<const GgProductOp*>(w.pool + w.at[x.i])->prefetch(x.b, w.ctl + 2);
        else reinterpret_cast<const ProductOp*>(w.pool + w.at[x.i])->prefetch(x.b, w.ctl + 2);
        __syncthreads();
        if (threadIdx.x == 0) count(w.ctl + 4, -1);
        continue;
      }
      i = x.i, b = x.b, what = x.what;
    }
    const int kind = w.kind[i];
    const uint8_t* p = w.pool + w.at[i];
    // Until the tasks this one depends on are done
    auto settle = [&] {
      if (!waited) pdl_wait(), waited = true;
    };
    auto ready = [&] {
      settle();
      if (threadIdx.x == 0) {
        if (what == Next::kStage) {
          const long long t0 = clock64();
          for (int d = 0; d < kLoopDeps; d++) {
            const int j = w.dep[i][d];
            // (relaxed loads: an acquiring one empties the L1 cache, that of the block next to it too)
            while (j >= 0 && peek(w.ctl + kDone + j) < w.items[j]) {
              if (clock64() - t0 > 40000000000ll) break;  // (about 16 s: never)
              __nanosleep(kPollNs);
            }
          }
          if (me >= kOwners) count(w.ctl + 3, -1);
        }
        // (The fence empties the multiprocessor's L1 cache, weights and instructions' constants alike: only for the bodies
        // that read through it.)
        if ((kind == kProduct && G > 1) || (kind == kExperts && !NC_GG) || kind == kSteps || kind == kKvStore) __nv_atomic_thread_fence(__NV_ATOMIC_ACQUIRE, __NV_THREAD_SCOPE_DEVICE);
      }
      __syncthreads();
    };
    if (kind == kPrep || kind == kSteps || kind == kGdp) settle();  // (they read the sequences' states first: the launch before may write them)
    bool more = true;
    int also = 0;  // further items that this block took
#if NC_GG
    if (kind == kExperts || kind == kGgProduct) {
      // (a few items, then whatever is first again)
      int left = kGgChain;
      auto claim = [&] {
        if (!left--) return -1;
        const int n = count(w.ctl + kTaken + i);
        return n < w.items[i] ? n : -1;
      };
      GgItem it;
      if (kind == kExperts) {
        const ExpertsOp& op = *reinterpret_cast<const ExpertsOp*>(p);
        ready();
        auto item = [&](int k, GgItem& o) { return op.template gg_item_of<G>(k, o); };
        const int go = item(b, it);
        more = go >= 0;
        if (go > 0) also = gg_items(op.task(), it, item, claim, false, ready, w.ctl + 2, more);
      } else {
        const GgProductOp& op = *reinterpret_cast<const GgProductOp*>(p);
        auto item = [&](int k, GgItem& o) { return op.item(k, o); };
        item(b, it);
        also = gg_items(op.task(), it, item, claim, true, ready, w.ctl + 2, more);
      }
    } else
#endif
    switch (kind) {
#if !NC_GG
      case kExperts: more = reinterpret_cast<const ExpertsOp*>(p)->template run<G>(b, ready); break;
#endif
      case kProduct: reinterpret_cast<const ProductOp*>(p)->template run<G>(b, ready, Chain{w.ctl + kDone + i, w.ctl + kTaken + i, w.items[i], int(gridDim.x) - kOwners}); break;
      case kPort: reinterpret_cast<const PortOp*>(p)->run(b, ready); break;
      case kRoute: reinterpret_cast<const RouteOp*>(p)->template run<G>(b, ready); break;
      case kPublish: reinterpret_cast<const PublishOp*>(p)->run(b, ready); break;
      case kCombine: reinterpret_cast<const CombineOp*>(p)->run(b, ready); break;
      case kPrep:  // (a kernel has the tasks of its rows only: see ExpertsOp::run)
        if constexpr (G > 1) reinterpret_cast<const PrepOp*>(p)->run(b, ready);
        break;
      case kSteps:
        if constexpr (G > 1) reinterpret_cast<const StepsOp*>(p)->run(b, ready);
        break;
      case kGdpOut:
        if constexpr (G > 1) reinterpret_cast<const GdpOutOp*>(p)->run(b, ready);
        break;
      case kGdp:
        if constexpr (G == 1) reinterpret_cast<const GdpOp*>(p)->run(b, ready);
        break;
      default: reinterpret_cast<const KvStoreOp*>(p)->run(b, ready);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      int did = 1 + also;
      if (!more) did += max(0, w.items[i] - __nv_atomic_exchange_n(w.ctl + kTaken + i, w.items[i], __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE));
      __nv_atomic_fetch_add(w.ctl + kDone + i, did, __NV_ATOMIC_RELEASE, __NV_THREAD_SCOPE_DEVICE);
    }
  }
  // No block leaves before all have started: the next one would take its place, and another multiprocessor have fewer.
  if (threadIdx.x == 0)
    while (__nv_atomic_load_n(w.ctl + 1, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE) < int(gridDim.x)) __nanosleep(kPollNs);
  __syncthreads();
}

}  // namespace

#if NC_GG
// (no other definitions of step.cu: the launch picks one of these)
void* flow_kernel_gg(int group) {
  return reinterpret_cast<void*>(group == 1 ? flow_kernel<1, Flow::Args> : group == 2 ? flow_kernel<2, Flow::Args> : flow_kernel<4, Flow::Args>);
}
#else
void* flow_kernel_gg(int group);

// Segments of K are items of their own, or (more items than the blocks can hold at once) one item streams them all.
int product_splits(const Product& p) {
  constexpr int kMostItems = 4000;
  const int n = (p.K + mx_seg(p.f) - 1) / mx_seg(p.f);
  return row_blocks(p.N) * n > kMostItems ? 1 : n;
}
int product_counters(const Product& p) { return p.rows * row_blocks(p.N); }
bool step_gg_type(GgType t) { return gg_step_type(t); }

Flow::Flow() : a_(new Args) { a_->n = a_->used = 0; }
Flow::~Flow() { delete a_; }
void Flow::moves(const MovesLink& m) { a_->moves = m; }
bool Flow::empty() const { return a_->n == 0; }

template <class W>
int Flow::put(int kind, const W& w, int items, Deps after) {
  static_assert(std::is_trivially_copyable_v<W> && alignof(W) <= 8);
  Args& a = *a_;
  Q27_CHECK(a.n < kTasks && a.used + sizeof(W) <= size_t(Args::kPool) && items > 0 && after.size() <= size_t(kDeps), "flow: too many tasks");
  memcpy(a.pool + a.used, &w, sizeof w);
  a.at[a.n] = uint16_t(a.used), a.used += int(round_up(sizeof w, 8));
  a.kind[a.n] = uint8_t(kind), a.items[a.n] = items, a.own[a.n] = kind > kProduct && kind != kGgProduct && items <= kWide;
  int d = 0;
  for (int j : after)
    if (j >= 0) a.dep[a.n][d++] = int8_t(j);
  while (d < kDeps) a.dep[a.n][d++] = -1;
  return a.n++;
}

int Flow::add(const Product& q, Deps after) {
  if (q.gg) {
    Q27_CHECK(gg_step_type(q.gt) && q.K % 256 == 0 && q.rows > 0 && q.N % gg_item_rows(q.K / 256) == 0, "flow: a product of GGUF weights");
    Q27_CHECK(gg_item_rows(q.K / 256) >= 32 || !(q.out.a.b || q.out.a.q || q.out.g), "flow: quantized outputs of a product of GGUF weights");
    gg_ = true, group_ = std::max(group_, group_of(q.rows));
    return put(kGgProduct, GgProductOp(q), GgProductOp::blocks(q), after);
  }
  Q27_CHECK(q.N % 16 == 0 && q.K % 128 == 0 && q.rows > 0 && q.f != Mx::W4, "flow: a product");
  ProductOp o = {};
  GemmArgs& g = o.a;
  const int G = group_of(q.rows);
  Q27_CHECK(empty() || G == group_ || group_ == 1, "flow: the products' rows differ");
  group_ = std::max(group_, G);
  g.rows = q.rows, g.N = q.N, g.K = q.K, g.div = 1, g.w = q.w;
  set_act(g, q.f, q.a);
  g.part = q.part;
  g.counters = q.counters, g.relu2 = q.relu2, g.splits = product_splits(q), g.segs = g.splits > 1 ? 1 : (q.K + mx_seg(q.f) - 1) / mx_seg(q.f), g.x = q.out.x, g.o = q.out.a;
  o.f = q.f, o.nx = row_blocks(q.N), o.ny = (q.rows + 8 * G - 1) / (8 * G);
  return put(kProduct, o, o.nx * o.ny * product_splits(q), after);
}
int Flow::add(const PortWork& w, Deps after) { return put(kPort, PortOp(w), PortOp::blocks(w), after); }
int Flow::add(const Route& w, Deps after) { return put(kRoute, RouteOp(w), RouteOp::blocks(w), after); }
int Flow::add(const Experts& w, Deps after) {
  Q27_CHECK(w.T <= kFewRows ? w.ids && w.tab : w.work && w.nwork, "flow: an experts task without its assignments");
  Q27_CHECK(!w.gg || gg_step_type(w.gt), "flow: experts of GGUF weights");
  gg_ = gg_ || w.gg;
  group_ = std::max(group_, group_of(w.T));
  return put(kExperts, ExpertsOp(w), ExpertsOp::blocks(w), after);
}
int Flow::add(const Publish& w, Deps after) { return put(kPublish, PublishOp(w), PublishOp::blocks(w), after); }
int Flow::add(const Combine& w, Deps after) { return put(kCombine, CombineOp(w), CombineOp::blocks(w), after); }
int Flow::add(const GdpPrep& w, Deps after) { return put(kPrep, PrepOp(w), PrepOp::blocks(w), after); }
int Flow::add(const GdpSteps& w, Deps after) { return put(kSteps, StepsOp(w), StepsOp::blocks(w), after); }
int Flow::add(const GdpOut& w, Deps after) { return put(kGdpOut, GdpOutOp(w), GdpOutOp::blocks(w), after); }
int Flow::add(const Gdp& w, Deps after) {
  Q27_CHECK(w.p.T <= kFewRows, "flow: a GDP task's rows");
  return put(kGdp, GdpOp(w), GdpOp::blocks(w), after);
}
int Flow::add(const KvStore& w, Deps after) { return put(kKvStore, KvStoreOp(w), KvStoreOp::blocks(w), after); }

void Flow::launch(int32_t* ctl, cudaStream_t s) {
  if (empty()) return;
  static const int kSms = [] {
    int d = 0, n = 0;
    Q27_CUDA(cudaGetDevice(&d));
    Q27_CUDA(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, d));
    return n;
  }();
  a_->ctl = ctl;
  auto go = [&](auto k, int& resident) {
    if (!resident) resident = [&] {
      int n = 0;
      Q27_CUDA(cudaFuncSetAttribute(k, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
      Q27_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, k, kStepThreads, 0));
      Q27_CHECK(n >= 1 && n * kSms > 2 * kOwners, "flow: the GPU is too small");
      return n;
    }();
    launch_pdl(k, dim3(unsigned(std::min(resident, kResident) * kSms)), dim3(kStepThreads), 0, s, *a_);
  };
  static int resident[2][3] = {};
  const int k = group_ == 1 ? 0 : group_ == 2 ? 1 : 2;
  if (gg_) go(reinterpret_cast<decltype(&flow_kernel<1, Args>)>(flow_kernel_gg(group_)), resident[1][k]);
  else if (k == 0) go(flow_kernel<1, Args>, resident[0][k]);
  else if (k == 1) go(flow_kernel<2, Args>, resident[0][k]);
  else go(flow_kernel<4, Args>, resident[0][k]);
  Q27_CUDA(cudaGetLastError());
  a_->n = a_->used = 0, group_ = 1, gg_ = false;
}
#endif  // !NC_GG

}  // namespace q27::nc
