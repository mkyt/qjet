// GGUF block weights, one product of up to 64 tokens on q8_1 activations: gg_skinny_kernel (any count) and
// gg_vec_kernel (1..2 tokens, the same outputs). gguf.cu chooses (skinny_gg).
//
// gg_skinny_kernel: a warp owns 16 rows (the mma A operand), streams its tiles through a ring in shared memory and
// decodes, per k-step of 32, its lane's A fragment (rows g / g + 8, values 4t.. and 16 + 4t..) into int8 words:
// `mma.sync m16n8k32 s8` for the types with a scale per 32 values, the same words in two m16n8k16 for those with a
// scale per 16 (Q6_K, Q3_K). The int32 products start from 0 at every k-step and enter the fp32 accumulator as
// acc += (s_row * d_tok) * dot - m_row * S_tok (S = d * sum of the token's codes: a K-quant's minimum).
#include "gguf_decode.cuh"

namespace q27 {
namespace {

constexpr int kL2Chunks = 0;  // chunks per warp prefetched to L2 before the PDL wait (8 was 3-6% slower back to back)
constexpr int kStages = 3;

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

// ---------------------------------------------------------------- few-token GEMV (decode, M = 1..kVecMax)
//
// One lane per row (a warp: 32 rows, two 16-row groups), dp4a on the row's 32 values per sub-block. A lane holds its
// row's unit of the next chunk in registers while it works on this one (no shared memory for the weights: the
// occupancy is set by the registers). The CTA's activations for its K range are staged in shared memory once
// (every lane reads the same words: broadcasts). The int32 dot of a sub-block is the mma's, and the fp32 updates
// are skinny's in the same order (sub-blocks in K order within the split, the same K split and reduce), so the
// outputs are skinny's bit for bit: a token's outputs still do not depend on M.
constexpr int kVecWarps = 2;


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

}  // namespace

bool gg_vec(GgType type, const GgParams& p, cudaStream_t s) {
  switch (type) {
#define Q27_GG_VEC(T) \
  case T: return launch_vec_type<T>(p, s);
    Q27_GG_TYPES(Q27_GG_VEC)
#undef Q27_GG_VEC
  }
  return false;
}

void gg_skinny(GgType type, const GgParams& p, cudaStream_t s) {
  const dim3 grid(1, p.splits);  // (x: per kG, launch_g)
  switch (type) {
#define Q27_GG_SK(T) \
  case T: launch_type<T>(p, grid, s); break;
    Q27_GG_TYPES(Q27_GG_SK)
#undef Q27_GG_SK
  }
}

}  // namespace q27
