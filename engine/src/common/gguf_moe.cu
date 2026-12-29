// GGUF block weights, routed experts (MoE) for few tokens: decode and verify.
#include "gguf_decode.cuh"

namespace q27 {
namespace {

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

}  // namespace q27
