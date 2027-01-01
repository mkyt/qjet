// GGUF block weights (Phase G): the tiled layout and the skinny GEMM (decode and verify, M = 1..64 tokens) on
// q8_1 activations (q8_1.cuh).
//
// Layout (gg_tile): rows in groups of 16, and per group the tiles of 256 input values, one after the other:
// tile (group, chunk) = 16 units of U bytes, unit r the 256 values of row 16 group + r. A unit is the row's
// ggml blocks of those values with every value bit kept (kNVFP4: gg_rearrange); some types are rearranged so that every field is
// word-aligned (kernels.h GgType): Q6_K / Q3_K get two zero bytes of padding, Q8_0 / IQ4_NL (blocks of 32) put
// the 8 blocks' f16 scales first and their codes after.
//
// Products of few tokens: skinny_gg, on the kernels here (up to 8 tokens), of gguf_skinny.cu and gguf_stream.cuh. A
// (row, token)'s arithmetic is the same in all of them: it does not depend on M, and the K split depends only on
// (N, K), so a token's outputs are the same in every batch (speculative verify rows equal decode rows).
#include "gguf_decode.cuh"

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
    case GgType::kQ5_1: {  // the 8 blocks' d, m and fifth bits first (8 bytes a block), their nibbles after
      for (int b = 0; b < 8; b++) {
        for (int j = 0; j < 8; j++) d[8 * b + j] = s[24 * b + j];
        for (int j = 0; j < 16; j++) d[64 + 16 * b + j] = s[24 * b + 8 + j];
      }
      return;
    }
    case GgType::kQ8K:  // the fp32 scale, then the codes from byte 16; the int16 sums are dropped
      for (int j = 0; j < 16; j++) d[j] = j < 4 ? s[j] : 0;
      for (int j = 0; j < 256; j++) d[16 + j] = s[4 + j];
      return;
    case GgType::kMXFP4: {  // the 8 E8M0 scales, then the codes from byte 16
      for (int j = 0; j < 16; j++) d[j] = j < 8 ? s[17 * j] : 0;
      for (int b = 0; b < 8; b++)
        for (int j = 0; j < 16; j++) d[16 + 16 * b + j] = s[17 * b + 1 + j];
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
  bool vec = false;
  static const bool stream = [] {
    const char* e = qjet_env("QJET_GG_STREAM");
    return !e || atoi(e) != 0;
  }();
  if (stream && M > 8) {
    vec = gg_stream_a(type, p, s) || gg_stream_b(type, p, s);
  } else if (M <= vec_max()) {
    vec = gg_vec(type, p, s);
  }
  if (!vec) gg_skinny(type, p, s);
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

int gg_moe_tiles(int A, int experts) { return (A + kMoeTk - 1) / kMoeTk + std::min(A, experts); }
int gg_moe_tile_rows() { return kMoeTk; }

void gg_moe_grouped(GgType type, int A, int experts, int N, int K, const int8_t* a, const float2* ds, const int4* tiles,
                    const uint8_t* w, float* d, cudaStream_t s, const uint8_t* const* tw, int ntiles) {
  if (A == 0) return;
  Q27_CHECK(N % 16 == 0 && K % kChunk == 0, "gg_moe_grouped: N a multiple of 16, K of 256");
  GgParams p{};
  p.M = A, p.N = N, p.K = K, p.chunks = K / kChunk;
  p.a = a, p.ds = ds, p.w = w, p.d = d;
  const int64_t wstride = gg_tiled_bytes(type, N, K);
  switch (type) {
#define Q27_GG_GRP(T) \
  case T: launch_many_grouped<T>(p, tiles, ntiles ? ntiles : gg_moe_tiles(A, experts), wstride, tw, s); break;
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
