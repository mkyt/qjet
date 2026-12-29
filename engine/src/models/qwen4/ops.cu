// Qwen4's own kernels (see ops.h). First versions for correctness: simple grids, fp32 math, no fusion.
#include "ops.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <type_traits>
#include <vector>

#include "gdn_body.cuh"
#include "kv_quant.cuh"
#include "spec.h"
#include "launch.cuh"
#include "mma.cuh"
#include "qwen4.h"

namespace q27::qw4 {
namespace {

using M = Qwen4_35B_A3B;
constexpr int kD = M::kHidden;
constexpr int kHD = M::kHc * M::kHidden;  // 8192: the residual's width

__device__ __forceinline__ float sigmoidf(float x) { return 1.f / (1.f + expf(-x)); }
__device__ __forceinline__ float siluf(float x) { return x / (1.f + expf(-x)); }

__device__ __forceinline__ float warp_sum(float v) {
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

// Sum over the block (blockDim.x a multiple of 32, at most 1024); every thread gets the result.
__device__ float block_sum(float v) {
  __shared__ float red[32];
  __shared__ float total;
  v = warp_sum(v);
  const int w = threadIdx.x / 32, l = threadIdx.x % 32;
  __syncthreads();  // (red may still be read by a previous call)
  if (l == 0) red[w] = v;
  __syncthreads();
  if (threadIdx.x == 0) {
    float s = 0.f;
    for (int i = 0; i < int(blockDim.x / 32); i++) s += red[i];
    total = s;
  }
  __syncthreads();
  return total;
}

int blocks(int64_t n, int t) { return int((n + t - 1) / t); }

// ---------------------------------------------------------------- generic

__global__ void rms_rows_kernel(const float* x, int64_t ld, int D, const float* w, int wrows, float eps, float* out) {
  pdl_trigger();
  pdl_wait();
  const int r = blockIdx.x;
  const float* xr = x + r * ld;
  float ss = 0.f;
  for (int d = threadIdx.x; d < D; d += blockDim.x) ss += xr[d] * xr[d];
  const float inv = rsqrtf(block_sum(ss) / D + eps);
  const float* wr = w + int64_t(r % wrows) * D;
  for (int d = threadIdx.x; d < D; d += blockDim.x) out[int64_t(r) * D + d] = xr[d] * inv * wr[d];
}

// The same for D = 1024 N (N <= 8, rows 16-byte aligned): a thread's float4s loaded once and kept.
template <int N, bool Packed = false>
__global__ void rms_rows_vec_kernel(const float* x, int64_t ld, const float* w, int wrows, float eps, float* out) {
  pdl_trigger();
  pdl_wait();
  constexpr int D = 1024 * N;
  const int r = Packed ? blockIdx.y * gridDim.x + blockIdx.x : blockIdx.x;
  const int64_t offset = Packed ? blockIdx.y * ld + blockIdx.x * D : r * ld;
  const float4* xr = reinterpret_cast<const float4*>(x + offset);
  float4 v[N];
  float ss = 0.f;
#pragma unroll
  for (int j = 0; j < N; j++) {
    v[j] = xr[j * 256 + threadIdx.x];
    ss += v[j].x * v[j].x + v[j].y * v[j].y + v[j].z * v[j].z + v[j].w * v[j].w;
  }
  const float inv = rsqrtf(block_sum(ss) / D + eps);
  const float4* wr = reinterpret_cast<const float4*>(w + int64_t(r % wrows) * D);
  float4* o = reinterpret_cast<float4*>(out + int64_t(r) * D);
#pragma unroll
  for (int j = 0; j < N; j++) {
    const float4 wv = wr[j * 256 + threadIdx.x];
    o[j * 256 + threadIdx.x] = make_float4(v[j].x * inv * wv.x, v[j].y * inv * wv.y, v[j].z * inv * wv.z, v[j].w * inv * wv.w);
  }
}

__constant__ int8_t kIq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

// Thread per (row, block of 32).
// Block per row.
__global__ void mm_rows_kernel(const bf16* mm, const int32_t* ids, int V, int K, float* out) {
  pdl_trigger();
  pdl_wait();
  const int id = ids[blockIdx.x];
  if (id < V) return;
  const bf16* src = mm + int64_t(id - V) * K;
  float* o = out + int64_t(blockIdx.x) * K;
  for (int c = threadIdx.x; c < K; c += blockDim.x) o[c] = __bfloat162float(src[c]);
}

// Rows ids[0..n) of a table in a ggml block type (row_bytes a multiple of 8, the table 8-byte aligned) to fp32. The
// table may be in pinned host memory (the n-gram table, read over PCIe): a CTA first copies its rows to shared memory
// in 8-byte words (one load per word, the warp's loads to consecutive words), then decodes from there. (Reading the
// blocks byte by byte from host memory took a PCIe round trip per byte: 0.28 GB/s.) The decodes follow ggml's
// dequantize_row_* (IQ4_NL and Q5_0 / Q5_1 / Q8_0 blocks of 32, Q5_K / Q6_K blocks of 256): the token embedding is
// IQ4_NL, Q5_K, Q6_K or Q8_0 and the n-gram table IQ4_NL, Q5_1 or Q8_0 among unsloth's quantizations; others publish the
// table in Q5_0, F16 and BF16 too (a token embedding of another block type: gg_gather).
constexpr int kRowF16 = 1, kQ5_0 = 6, kQ5_1 = 7, kRowBf16 = 30;  // (ggml types of rows only)
constexpr int kRowStageBytes = 4608;
__device__ __forceinline__ float ld_half(const uint8_t* p) { return __half2float(*reinterpret_cast<const __half*>(p)); }
template <int kT>
__device__ __forceinline__ float row_value(const uint8_t* row, int col) {
  if constexpr (kT == int(GgType::kIQ4NL)) {
    const int j = col % 32;
    const uint8_t* p = row + (col / 32) * 18;
    const float d = ld_half(p);
    const uint8_t q = p[2 + j % 16];
    return d * kIq4nl[j < 16 ? q & 15 : q >> 4];
  } else if constexpr (kT == int(GgType::kQ8_0)) {
    const uint8_t* p = row + (col / 32) * 34;
    return ld_half(p) * float(int8_t(p[2 + col % 32]));
  } else if constexpr (kT == kRowF16) {
    return ld_half(row + col * 2);
  } else if constexpr (kT == kRowBf16) {
    return __bfloat162float(reinterpret_cast<const bf16*>(row)[col]);
  } else if constexpr (kT == kQ5_0) {  // d, 32 high bits, 16 bytes of low nibbles; d * (q - 16)
    const int j = col % 32;
    const uint8_t* p = row + (col / 32) * 22;
    const uint32_t qh = uint32_t(p[2]) | uint32_t(p[3]) << 8 | uint32_t(p[4]) << 16 | uint32_t(p[5]) << 24;
    const uint8_t q = p[6 + j % 16];
    return ld_half(p) * float(((j < 16 ? q & 15 : q >> 4) | int((qh >> j) & 1) << 4) - 16);
  } else if constexpr (kT == kQ5_1) {  // Q5_1: d, m, 32 high bits, 16 bytes of low nibbles; d * q + m
    const int j = col % 32;
    const uint8_t* p = row + (col / 32) * 24;
    const uint32_t qh = uint32_t(p[4]) | uint32_t(p[5]) << 8 | uint32_t(p[6]) << 16 | uint32_t(p[7]) << 24;
    const uint8_t q = p[8 + j % 16];
    const int v = (j < 16 ? q & 15 : q >> 4) | int((qh >> j) & 1) << 4;
    return float(v) * ld_half(p) + ld_half(p + 2);
  } else if constexpr (kT == int(GgType::kQ5K)) {  // d, dmin, 12 bytes of 6-bit scales / mins, qh[32], qs[128]
    const uint8_t* p = row + (col / 256) * 176;
    const int c = col % 256, sb = c / 32, l = c % 32;
    const uint8_t* sc = p + 4;
    int s, m;
    if (sb < 4) s = sc[sb] & 63, m = sc[sb + 4] & 63;
    else s = (sc[sb + 4] & 15) | (sc[sb - 4] >> 6) << 4, m = (sc[sb + 4] >> 4) | (sc[sb] >> 6) << 4;
    const uint8_t q = p[48 + 32 * (sb / 2) + l];
    const int v = ((sb & 1) ? q >> 4 : q & 15) | ((p[16 + l] >> sb) & 1) << 4;
    const float d1 = ld_half(p) * float(s), m1 = ld_half(p + 2) * float(m);
    return d1 * float(v) - m1;
  } else {  // Q6_K: ql[128], qh[64], int8 scales[16], d
    static_assert(kT == int(GgType::kQ6K), "row_value: unsupported type");
    const uint8_t* p = row + (col / 256) * 210;
    const int c = col % 256, n = c / 128, k = (c % 128) / 32, l = c % 32;
    const uint8_t ql = p[64 * n + 32 * (k & 1) + l];
    const int v = ((k < 2 ? ql & 15 : ql >> 4) | ((p[128 + 32 * n + l] >> (2 * k)) & 3) << 4) - 32;
    return ld_half(p + 208) * float(int8_t(p[192 + 8 * n + l / 16 + 2 * k])) * float(v);
  }
}

template <int kT>
__global__ void __launch_bounds__(256) gg_rows_kernel(const uint8_t* src, int64_t row_bytes, const int32_t* ids, int n,
                                                      int K, int rows_per_cta, float* out) {
  pdl_trigger();
  pdl_wait();
  __shared__ __align__(16) uint8_t st[kRowStageBytes];
  const int r0 = blockIdx.x * rows_per_cta, rows = min(rows_per_cta, n - r0);
  const int wpr = int(row_bytes / 8);
  for (int w = threadIdx.x; w < rows * wpr; w += blockDim.x) {
    const int r = w / wpr, wi = w % wpr;
    reinterpret_cast<uint2*>(st)[w] = reinterpret_cast<const uint2*>(src + int64_t(ids[r0 + r]) * row_bytes)[wi];
  }
  __syncthreads();
  for (int o = threadIdx.x; o < rows * K; o += blockDim.x) {
    const int r = o / K, col = o % K;
    out[int64_t(r0 + r) * K + col] = row_value<kT>(st + r * row_bytes, col);
  }
}

// y [T][N] = x [T][K] . w [N][K]^T in fp32: tiles of 128 tokens x 64 outputs, 256 threads with 8 x 4 outputs each,
// K steps of 16 (the next step's loads in registers while this one runs). K split `splits` ways (the CTAs of split s
// take [s K / splits, (s + 1) K / splits) and write part[s][T][N], summed by linear_reduce_kernel in split order).
// Needs K a multiple of 16 * splits and ldx of 4.
constexpr int kLinBM = 128, kLinBN = 64, kLinBK = 16;
template <class W>
__device__ __forceinline__ float4 wload4(const W* w, int64_t i);
template <>
__device__ __forceinline__ float4 wload4<bf16>(const bf16* w, int64_t i) {
  const uint2 r = __ldg(reinterpret_cast<const uint2*>(w + i));
  const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&r);
  const float2 a = __bfloat1622float2(b[0]), c = __bfloat1622float2(b[1]);
  return make_float4(a.x, a.y, c.x, c.y);
}

template <class W>
__global__ void __launch_bounds__(256) linear_kernel(const float* x, int64_t ldx, const W* w, int T, int N, int K,
                                                     int splits, float* y, float* part) {
  pdl_trigger();
  pdl_wait();
  __shared__ __align__(16) float xs[2][kLinBK][kLinBM + 4];
  __shared__ __align__(16) float ws[2][kLinBK][kLinBN + 4];
  const int n0 = blockIdx.x * kLinBN, t0 = blockIdx.y * kLinBM, sp = blockIdx.z;
  const int tx = threadIdx.x % 16, ty = threadIdx.x / 16;
  const int ks = K / splits, kb = sp * ks;
  // loads: x rows tid / 4 and tid / 4 + 64, w row tid / 4; 4 consecutive k at (tid % 4) * 4
  const int lr = threadIdx.x / 4, lc = (threadIdx.x % 4) * 4;
  const int xr0 = min(t0 + lr, T - 1), xr1 = min(t0 + lr + 64, T - 1), wr = min(n0 + lr, N - 1);
  const float* xp0 = x + int64_t(xr0) * ldx + kb + lc;
  const float* xp1 = x + int64_t(xr1) * ldx + kb + lc;
  const W* wp = w + int64_t(wr) * K + kb + lc;
  float4 ra = *reinterpret_cast<const float4*>(xp0), rb = *reinterpret_cast<const float4*>(xp1);
  float4 rw = wload4<W>(wp, 0);
  auto store = [&](int buf) {
    xs[buf][lc + 0][lr] = ra.x, xs[buf][lc + 1][lr] = ra.y, xs[buf][lc + 2][lr] = ra.z, xs[buf][lc + 3][lr] = ra.w;
    xs[buf][lc + 0][lr + 64] = rb.x, xs[buf][lc + 1][lr + 64] = rb.y;
    xs[buf][lc + 2][lr + 64] = rb.z, xs[buf][lc + 3][lr + 64] = rb.w;
    ws[buf][lc + 0][lr] = rw.x, ws[buf][lc + 1][lr] = rw.y, ws[buf][lc + 2][lr] = rw.z, ws[buf][lc + 3][lr] = rw.w;
  };
  store(0);
  __syncthreads();
  float acc[8][4] = {};
  const int steps = ks / kLinBK;
  for (int st = 0; st < steps; st++) {
    const int buf = st % 2;
    if (st + 1 < steps) {
      const int k = (st + 1) * kLinBK;
      ra = *reinterpret_cast<const float4*>(xp0 + k);
      rb = *reinterpret_cast<const float4*>(xp1 + k);
      rw = wload4<W>(wp, k);
    }
#pragma unroll
    for (int c = 0; c < kLinBK; c++) {
      const float4 a0 = *reinterpret_cast<const float4*>(&xs[buf][c][ty * 8]);
      const float4 a1 = *reinterpret_cast<const float4*>(&xs[buf][c][ty * 8 + 4]);
      const float4 b = *reinterpret_cast<const float4*>(&ws[buf][c][tx * 4]);
      const float a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w}, bb[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
      for (int i = 0; i < 8; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] = fmaf(a[i], bb[j], acc[i][j]);
    }
    if (st + 1 < steps) store(buf ^ 1);
    __syncthreads();
  }
  float* d = splits > 1 ? part + int64_t(sp) * T * N : y;
#pragma unroll
  for (int i = 0; i < 8; i++) {
    const int t = t0 + ty * 8 + i;
    if (t >= T) break;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const int n = n0 + tx * 4 + j;
      if (n < N) d[int64_t(t) * N + n] = acc[i][j];
    }
  }
}

__global__ void linear_reduce_kernel(const float* part, int splits, int64_t n, float* y) {
  pdl_trigger();
  pdl_wait();
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float v = part[i];
  for (int sp = 1; sp < splits; sp++) v += part[sp * n + i];
  y[i] = v;
}

// Few tokens (T <= kGemvMax): a warp per output n, its lanes over K in pieces of 8 weights.
constexpr int kGemvMax = 8;
constexpr int kGemvOuts = 4;  // outputs a CTA for 3 or more tokens (8: slower for a verify block of 8)
constexpr int kGemvRows = 16;  // tokens up to which linear_* runs as gemv calls (the verify block's kSpecMax)
template <class W>
__device__ __forceinline__ void wload(const W* w, int64_t i, float (&v)[8]);
template <>
__device__ __forceinline__ void wload<bf16>(const bf16* w, int64_t i, float (&v)[8]) {
  const uint4 r = __ldg(reinterpret_cast<const uint4*>(w + i));
  const bf16* b = reinterpret_cast<const bf16*>(&r);
#pragma unroll
  for (int j = 0; j < 8; j++) v[j] = __bfloat162float(b[j]);
}

// The warp's sums of N values a lane, N a multiple of 32: by halves, a lane keeping one half of its values and its partner
// the other, so 62 shuffles for 64 sums (warp_sum: 320), the same additions. Lane l has the sums l N / 32 .. in v[0 ..].
template <int N, int kO>
__device__ __forceinline__ void warp_sums(float* v, int lane) {
  static_assert(N % 32 == 0 || kO < 16);
  constexpr int M = N / 2;
  const bool up = lane & kO;
#pragma unroll
  for (int i = 0; i < M; i++) {
    const float a = v[i], b = v[M + i];
    v[i] = (up ? b : a) + __shfl_xor_sync(0xffffffffu, up ? a : b, kO);
  }
  if constexpr (kO > 1) warp_sums<M, kO / 2>(v, lane);
}

// Block per kO outputs n0 .. n0 + kO - 1 (kO > 1: each x load serves kO weight rows; the token rows of x are read once
// a CTA instead of once an output): warp w takes the K quarter [w K / 4, (w + 1) K / 4), lanes 8 values apart. An
// (output, token)'s arithmetic does not depend on kO or kT (the same expression in the same K order, the same sum of
// the warps).
// Grid y: with more than kGemvMax tokens, blocks of kT of them (rows past the last one: its copies, not stored).
template <class W, int kT, int kO, bool kBlocks>
__global__ void __launch_bounds__(128) gemv_kernel(const float* x, int64_t ldx, const W* w, int T, int N, int K, float* y) {
  pdl_trigger();
  pdl_wait();
  const int n0 = blockIdx.x * kO, warp = threadIdx.x / 32, lane = threadIdx.x % 32, kq = K / 4;
  const int t0 = blockIdx.y * kT;
  if (kBlocks) x += t0 * ldx, y += int64_t(t0) * N, T -= t0;
  float acc[kO][kT] = {};
  for (int k = warp * kq + lane * 8; k < (warp + 1) * kq; k += 256) {
    float wv[kO][8];
#pragma unroll
    for (int o = 0; o < kO; o++)
      if (n0 + o < N) wload<W>(w, int64_t(n0 + o) * K + k, wv[o]);
#pragma unroll
    for (int t = 0; t < kT; t++) {
      const float* xt = x + (kBlocks ? min(t, T - 1) : t) * ldx + k;
      const float4 a = *reinterpret_cast<const float4*>(xt), b = *reinterpret_cast<const float4*>(xt + 4);
#pragma unroll
      for (int o = 0; o < kO; o++)
        acc[o][t] += wv[o][0] * a.x + wv[o][1] * a.y + wv[o][2] * a.z + wv[o][3] * a.w + wv[o][4] * b.x +
                     wv[o][5] * b.y + wv[o][6] * b.z + wv[o][7] * b.w;
    }
  }
  constexpr int kAll = kO * kT, kPad = (kAll + 31) / 32 * 32;
  __shared__ float red[4][kO][kT];
  if constexpr (kAll > 8) {
    float v[kPad];
#pragma unroll
    for (int i = 0; i < kPad; i++) v[i] = i < kAll ? acc[i / kT][i % kT] : 0.f;
    warp_sums<kPad, 16>(v, lane);
#pragma unroll
    for (int j = 0; j < kPad / 32; j++)
      if (const int i = lane * (kPad / 32) + j; i < kAll) red[warp][i / kT][i % kT] = v[j];
  } else {
#pragma unroll
    for (int o = 0; o < kO; o++)
#pragma unroll
      for (int t = 0; t < kT; t++) {
        const float v = warp_sum(acc[o][t]);
        if (lane == 0) red[warp][o][t] = v;
      }
  }
  __syncthreads();
  for (int i = threadIdx.x; i < kO * kT; i += blockDim.x) {
    const int o = i / kT, t = i % kT;
    if (n0 + o < N && (!kBlocks || t < T)) y[int64_t(t) * N + n0 + o] = red[0][o][t] + red[1][o][t] + red[2][o][t] + red[3][o][t];
  }
}

template <class W>
void linear_launch(const float* x, int64_t ldx, const W* w, int T, int N, int K, float* y, float* ws, size_t ws_bytes,
                   cudaStream_t s, bool gemv) {
  if (T == 0) return;
  if ((T <= kGemvRows || gemv) && K % 1024 == 0 && ldx % 4 == 0) {
    // (every row the same arithmetic as one token's, so a speculative verify block gives a decode step's results)
#define Q4_GEMV(TT, KO, BL)                                                                                          \
  {                                                                                                                  \
    constexpr int kO = KO;                                                                                           \
    launch_pdl(gemv_kernel<W, TT, kO, BL>, dim3((N + kO - 1) / kO, blocks(T, TT)), dim3(128), 0, s, x, ldx, w, T, N, K, y); \
  }
    if (T > kGemvMax) {
      Q4_GEMV(16, 4, true)
    } else switch (T) {
#define Q4_GEMV_CASE(TT, KO) \
  case TT: Q4_GEMV(TT, KO, false) break;
      Q4_GEMV_CASE(1, 1) Q4_GEMV_CASE(2, 1) Q4_GEMV_CASE(3, kGemvOuts) Q4_GEMV_CASE(4, kGemvOuts)
      Q4_GEMV_CASE(5, kGemvOuts) Q4_GEMV_CASE(6, kGemvOuts) Q4_GEMV_CASE(7, kGemvOuts) Q4_GEMV_CASE(8, kGemvOuts)
#undef Q4_GEMV_CASE
    }
#undef Q4_GEMV
    Q27_CUDA(cudaGetLastError());
  } else {
    Q27_CHECK(K % kLinBK == 0 && ldx % 4 == 0, "linear: K a multiple of 16, ldx of 4");
    const int ctas = blocks(N, kLinBN) * blocks(T, kLinBM);
    const int wave = 2 * device_sms();  // CTAs (2 per SM)
    int splits = 1;  // up to ~2 waves of CTAs, splits of 256 or more
    while (splits < 8 && ctas * splits * 2 <= wave && K % (kLinBK * splits * 2) == 0 && K / (splits * 2) >= 256 &&
           size_t(splits) * 2 * T * N * 4 <= ws_bytes)
      splits *= 2;
    launch_pdl(linear_kernel<W>, dim3(blocks(N, kLinBN), blocks(T, kLinBM), splits), dim3(256), 0, s, x, ldx, w, T, N,
               K, splits, y, ws);
    if (splits > 1) {
      Q27_CUDA(cudaGetLastError());
      const int64_t n = int64_t(T) * N;
      launch_pdl(linear_reduce_kernel, dim3(blocks(n, 256)), dim3(256), 0, s, ws, splits, n, y);
    }
  }
  Q27_CUDA(cudaGetLastError());
}

// ---------------------------------------------------------------- q8_1 epilogues
// A warp's 32 consecutive values v (lane i: value i) of one q8_1 block -> q (lane's byte), ds (lane 0): quant_q8_1's
// arithmetic (d = amax / 127, codes roundf(v / d), (d16, d16 * sum)).
__device__ __forceinline__ void q8_1_warp(float v, int8_t* q, float2* ds) {
  float am = fabsf(v);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
  const float d = am / 127.f;
  const int c = am == 0.f ? 0 : int(roundf(v / d));
  int sum = c;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
  *q = int8_t(c);
  if ((threadIdx.x & 31) == 0) {
    const float d16 = __half2float(__float2half_rn(d));
    *ds = make_float2(d16, d16 * float(sum));
  }
}

// Block per row of kD (256 threads, 8 values each): x / rms(x) * w[r % wrows] as q8_1 (q [rows][kD], ds [rows][kD / 32]:
// rows r = t * kHc + s are the token's [kHc * kD] row), and rinv[r] = 1 / rms(x) (mix_quant recomputes the values).
__global__ void __launch_bounds__(256) rms_quant_kernel(const float* x, int64_t ld, const float* w, int wrows,
                                                        float eps, float* rinv, int8_t* q, float2* ds) {
  pdl_trigger();
  pdl_wait();
  const int r = blockIdx.x, i0 = threadIdx.x * 8;
  const float* xr = x + r * ld;
  const float4 a = *reinterpret_cast<const float4*>(xr + i0), b = *reinterpret_cast<const float4*>(xr + i0 + 4);
  float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
  float ss = 0.f;
#pragma unroll
  for (int j = 0; j < 8; j++) ss += v[j] * v[j];
  const float inv = rsqrtf(block_sum(ss) / kD + eps);
  const float* wr = w + int64_t(r % wrows) * kD + i0;
  float am = 0.f;
#pragma unroll
  for (int j = 0; j < 8; j++) v[j] = v[j] * inv * wr[j], am = fmaxf(am, fabsf(v[j]));
  if (threadIdx.x == 0) rinv[r] = inv;
  // q8_1 blocks of 32: 4 threads
  am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
  am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
  const float d = am / 127.f;
  int sum = 0;
  uint32_t pk[2] = {0, 0};
#pragma unroll
  for (int j = 0; j < 8; j++) {
    const int c = am == 0.f ? 0 : int(roundf(v[j] / d));
    sum += c;
    pk[j / 4] |= uint32_t(uint8_t(int8_t(c))) << (8 * (j % 4));
  }
  sum += __shfl_xor_sync(0xffffffffu, sum, 1);
  sum += __shfl_xor_sync(0xffffffffu, sum, 2);
  *reinterpret_cast<uint2*>(q + int64_t(r) * kD + i0) = make_uint2(pk[0], pk[1]);
  if (threadIdx.x % 4 == 0) {
    const float d16 = __half2float(__float2half_rn(d));
    ds[int64_t(r) * (kD / 32) + threadIdx.x / 4] = make_float2(d16, d16 * float(sum));
  }
}

// The residual update of a sub-layer, then the next read's RMSNorm and q8_1 (rms_quant), block per token t (256
// threads, 8 values each; y read once for the token's rows r = t * kHc + s, or for kHc / gridDim.y of them: few tokens
// spread the rows over blockIdx.y): h[r] += 2 sigmoid(lo[t][kHcRank + s] / kHc)
// * y[t], y the dense output (kMoe false) or the MoE's (hc_combine_moe's y; my.w null: my.ey the experts' sum, a row
// per token); then q / ds / rinv as rms_quant with the weight w (rows kHc).
struct MoeY {
  const float* ey;
  const int32_t* slot;
  const float *w, *sh, *sg;
  int sgld;
};
template <bool kMoe>
__global__ void __launch_bounds__(256) combine_rms_quant_kernel(float* h, const float* y, MoeY my, const float* lo,
                                                                int ld, const float* w, float eps, float* rinv,
                                                                int8_t* q, float2* ds) {
  pdl_trigger();
  pdl_wait();
  const int t = blockIdx.x, i0 = threadIdx.x * 8;
  float yv[8];
  if constexpr (kMoe) {
#pragma unroll
    for (int j = 0; j < 8; j++) yv[j] = my.w ? 0.f : my.ey[int64_t(t) * kD + i0 + j];
#pragma unroll
    for (int e = 0; e < (my.w ? M::kExpertsUsed : 0); e++) {
      const float we = my.w[t * M::kExpertsUsed + e];
      const float* er = my.ey + int64_t(my.slot ? my.slot[t * M::kExpertsUsed + e] : t * M::kExpertsUsed + e) * kD + i0;
      const float4 a = *reinterpret_cast<const float4*>(er), b = *reinterpret_cast<const float4*>(er + 4);
      const float ev[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
      for (int j = 0; j < 8; j++) yv[j] += we * ev[j];
    }
    const float g = sigmoidf(my.sg[int64_t(t) * my.sgld]);
#pragma unroll
    for (int j = 0; j < 8; j++) yv[j] += my.sh[int64_t(t) * kD + i0 + j] * g;
  } else {
#pragma unroll
    for (int j = 0; j < 8; j++) yv[j] = y[int64_t(t) * kD + i0 + j];
  }
  const int per = M::kHc / gridDim.y;
#pragma unroll 1
  for (int sidx = blockIdx.y * per; sidx < (blockIdx.y + 1) * per; sidx++) {
    const int r = t * M::kHc + sidx;
    const float c = 2.f * sigmoidf(lo[int64_t(t) * ld + M::kHcRank + sidx] / M::kHc);
    float* hr = h + int64_t(r) * kD + i0;
    const float4 a = *reinterpret_cast<const float4*>(hr), b = *reinterpret_cast<const float4*>(hr + 4);
    float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
    for (int j = 0; j < 8; j++) v[j] = v[j] + c * yv[j];
    *reinterpret_cast<float4*>(hr) = make_float4(v[0], v[1], v[2], v[3]);
    *reinterpret_cast<float4*>(hr + 4) = make_float4(v[4], v[5], v[6], v[7]);
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < 8; j++) ss += v[j] * v[j];
    const float inv = rsqrtf(block_sum(ss) / kD + eps);
    if (threadIdx.x == 0) rinv[r] = inv;
    const float* wr = w + int64_t(sidx) * kD + i0;
    float am = 0.f;
#pragma unroll
    for (int j = 0; j < 8; j++) v[j] = v[j] * inv * wr[j], am = fmaxf(am, fabsf(v[j]));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
    const float d = am / 127.f;
    int sum = 0;
    uint32_t pk[2] = {0, 0};
#pragma unroll
    for (int j = 0; j < 8; j++) {
      const int cq = am == 0.f ? 0 : int(roundf(v[j] / d));
      sum += cq;
      pk[j / 4] |= uint32_t(uint8_t(int8_t(cq))) << (8 * (j % 4));
    }
    sum += __shfl_xor_sync(0xffffffffu, sum, 1);
    sum += __shfl_xor_sync(0xffffffffu, sum, 2);
    *reinterpret_cast<uint2*>(q + int64_t(r) * kD + i0) = make_uint2(pk[0], pk[1]);
    if (threadIdx.x % 4 == 0) {
      const float d16 = __half2float(__float2half_rn(d));
      ds[int64_t(r) * (kD / 32) + threadIdx.x / 4] = make_float2(d16, d16 * float(sum));
    }
  }
}

// One token (decode): the dense residual update of the previous sub-layer and the next read's RMSNorm
// (combine_rms_quant's arithmetic) in every CTA of hc down (Q8_0 [kHcDownPad][kHD], tiled, one 256-value chunk per
// split = blockIdx.y; gg_vec_kernel's per-row arithmetic), so the down GEMV reads no activation from memory. 64
// threads: a lane per row (rows 64 blockIdx.x + 32 warp + lane), the rows' units loaded before the dependency wait.
// Each CTA recomputes its stream's 1 / rms (block_sum's order: lane l of warp r takes the 8-value groups of virtual
// threads (4 r + g) 32 + l); the updated h goes to h_out (CTAs x = 0, their split's 256 values: the other CTAs still
// read h), rinv[s] from CTA (0, 8 s). Outputs: down's K-split partials part [kHD / 256][N]. sh: the MoE's update,
// y the experts' sum from gg_moe_down_sum (every CTA reading the 8 experts' rows itself is slower than apart).
constexpr int kHcDnThreads = 64, kHcDnU = 272;
__global__ void __launch_bounds__(kHcDnThreads) hc_down_fused_kernel(const float* h, float* h_out, const float* y,
                                                                       const float* lo, int ld,
                                                                       const float* w, float eps, float* rinv,
                                                                       const uint8_t* wt, int N, int chunks,
                                                                       float* part, const float* sh, const float* sg) {
  constexpr int kSteps = 256 / 32;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, j = blockIdx.y;
  const int row = blockIdx.x * 64 + warp * 32 + lane;
  const bool live = row < N;
  uint32_t wu[kHcDnU / 4];
  if (live) {
    const uint4* src =
        reinterpret_cast<const uint4*>(wt + (int64_t(row / 16) * chunks + j) * (16 * kHcDnU) + (row % 16) * kHcDnU);
#pragma unroll
    for (int i = 0; i < kHcDnU / 16; i++) {
      const uint4 v = __ldg(src + i);
      wu[4 * i] = v.x, wu[4 * i + 1] = v.y, wu[4 * i + 2] = v.z, wu[4 * i + 3] = v.w;
    }
  }
  const int sidx = j / 8, off = (j % 8) * 256, vw = j % 8;  // the split's stream, offset, virtual warp
  const bool mine = warp == vw / 4;                          // (this warp holds the split's values, group vw % 4)
  float wn[8];
#pragma unroll
  for (int e = 0; e < 8; e++) wn[e] = mine ? w[sidx * kD + off + lane * 8 + e] : 0.f;
  __shared__ __align__(16) int8_t act[256];
  __shared__ float2 ads[kSteps];
  __shared__ float red[8];
  pdl_trigger();
  pdl_wait();
  const float c = 2.f * sigmoidf(lo[M::kHcRank + sidx] / M::kHc);
  const float sgv = sh ? sigmoidf(*sg) : 0.f;
  float v[4][8], ss[4];
#pragma unroll
  for (int g = 0; g < 4; g++) {
    const int i0 = ((warp * 4 + g) * 32 + lane) * 8;
    const float4 ya = *reinterpret_cast<const float4*>(y + i0), yb = *reinterpret_cast<const float4*>(y + i0 + 4);
    float yv[8] = {ya.x, ya.y, ya.z, ya.w, yb.x, yb.y, yb.z, yb.w};
    if (sh) {
#pragma unroll
      for (int e = 0; e < 8; e++) yv[e] += sh[i0 + e] * sgv;
    }
    const float* hr = h + sidx * kD + i0;
    const float4 a = *reinterpret_cast<const float4*>(hr), b = *reinterpret_cast<const float4*>(hr + 4);
    const float hv[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    ss[g] = 0.f;
#pragma unroll
    for (int e = 0; e < 8; e++) v[g][e] = hv[e] + c * yv[e], ss[g] += v[g][e] * v[g][e];
  }
#pragma unroll
  for (int g = 0; g < 4; g++) ss[g] = warp_sum(ss[g]);
  if (lane == 0) {
#pragma unroll
    for (int g = 0; g < 4; g++) red[warp * 4 + g] = ss[g];
  }
  __syncthreads();
  float tot = 0.f;
  for (int i = 0; i < 8; i++) tot += red[i];
  const float inv = rsqrtf(tot / kD + eps);
  if (mine) {
    float x[8];
#pragma unroll
    for (int e = 0; e < 8; e++) {  // (the group vw % 4 of this warp; constant-index selects)
      const int g = vw % 4;
      x[e] = g == 0 ? v[0][e] : g == 1 ? v[1][e] : g == 2 ? v[2][e] : v[3][e];
    }
    if (blockIdx.x == 0) {
      float* ho = h_out + sidx * kD + off + lane * 8;
      *reinterpret_cast<float4*>(ho) = make_float4(x[0], x[1], x[2], x[3]);
      *reinterpret_cast<float4*>(ho + 4) = make_float4(x[4], x[5], x[6], x[7]);
      if (vw == 0 && lane == 0) rinv[sidx] = inv;
    }
    float am = 0.f;
#pragma unroll
    for (int e = 0; e < 8; e++) x[e] = x[e] * inv * wn[e], am = fmaxf(am, fabsf(x[e]));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
    const float d = am / 127.f;
    int sum = 0;
    uint32_t pk[2] = {0, 0};
#pragma unroll
    for (int e = 0; e < 8; e++) {
      const int cq = am == 0.f ? 0 : int(roundf(x[e] / d));
      sum += cq;
      pk[e / 4] |= uint32_t(uint8_t(int8_t(cq))) << (8 * (e % 4));
    }
    sum += __shfl_xor_sync(0xffffffffu, sum, 1);
    sum += __shfl_xor_sync(0xffffffffu, sum, 2);
    *reinterpret_cast<uint2*>(act + lane * 8) = make_uint2(pk[0], pk[1]);
    if (lane % 4 == 0) {
      const float d16 = __half2float(__float2half_rn(d));
      ads[lane / 4] = make_float2(d16, d16 * float(sum));
    }
  }
  __syncthreads();
  if (!live) return;
  float acc = 0.f;
#pragma unroll
  for (int u = 0; u < kSteps; u++) {
    const uint4* xa = reinterpret_cast<const uint4*>(act + 32 * u);
    const uint4 x0 = xa[0], x1 = xa[1];
    const uint32_t* qw = wu + 4 + 8 * u;
    int cc = 0;
    cc = __dp4a(int(qw[0]), int(x0.x), cc), cc = __dp4a(int(qw[1]), int(x0.y), cc);
    cc = __dp4a(int(qw[2]), int(x0.z), cc), cc = __dp4a(int(qw[3]), int(x0.w), cc);
    cc = __dp4a(int(qw[4]), int(x1.x), cc), cc = __dp4a(int(qw[5]), int(x1.y), cc);
    cc = __dp4a(int(qw[6]), int(x1.z), cc), cc = __dp4a(int(qw[7]), int(x1.w), cc);
    const float s0 = __half2float(reinterpret_cast<const __half*>(wu)[u]);
    acc = fmaf(s0 * ads[u].x, float(cc), acc);
  }
  part[int64_t(j) * N + row] = acc;
}

// q8_1 of silu(lo[t][i] / kHc), i < kHcRank (thread per value).
__global__ void act_quant_kernel(const float* lo, int ld, int T, int8_t* q, float2* ds) {
  pdl_trigger();
  pdl_wait();
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;  // T * kHcRank is a multiple of 256
  const int64_t t = i / M::kHcRank, j = i % M::kHcRank;
  q8_1_warp(siluf(lo[t * ld + j] / M::kHc), q + i, ds + i / 32);
}

// hc_mix of xn = h * rinv * w (as rms_quant computed it), and its output as q8_1 (thread per value).
__global__ void mix_quant_kernel(const float* h, const float* rinv, const float* w, const float* gate, int T,
                                 float* mixed, int8_t* q, float2* ds) {
  pdl_trigger();
  pdl_wait();
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;  // T * kD is a multiple of 256
  const int64_t t = i / kD, n = i % kD;
  float s = 0.f;
#pragma unroll
  for (int k = 0; k < M::kHc; k++) {
    const int64_t j = t * kHD + k * kD + n;
    s += h[j] * rinv[t * M::kHc + k] * w[k * kD + n] * sigmoidf(gate[j]);
  }
  s /= M::kHc;
  mixed[i] = s;
  q8_1_warp(s, q + i, ds + i / 32);
}

// One token (decode): hc down's K-split partials (part [splits][ld], in split order: gg_reduce's sums) -> lo (kept
// for the combine's inject rows), q8_1 of silu(lo / kHc) (act_quant's), hc_up (Q8_0 [kHD][kHcRank], one chunk: row r's
// 272-byte unit at wt + 272 r; gg_vec_kernel's per-row arithmetic) and mix_quant, in one kernel. CTA: 32 outputs n,
// warp k = stream k (lane: row k kD + n0 + lane); the rows' units are loaded before the dependency wait.
constexpr int kHcUpThreads = 64 * M::kHc;  // (warps kHc.. only help with the partials' sums)
// The sum of a value's K-split partials in split order (gg_reduce_kernel's), the loads issued together.
__device__ __forceinline__ float split_sum(const float* part, int splits, int ld, int i) {
  constexpr int kB = 32;
  float v = 0.f;
  int sp = 0;
  for (; sp < splits; sp += kB) {
    float t[kB];
#pragma unroll
    for (int j = 0; j < kB; j++) t[j] = sp + j < splits ? __ldcg(part + int64_t(sp + j) * ld + i) : 0.f;
#pragma unroll
    for (int j = 0; j < kB; j++)
      if (sp + j < splits) v += t[j];
  }
  return v;
}
__global__ void __launch_bounds__(kHcUpThreads) hc_up_fused_kernel(const float* part, int splits, int ld, float* lo,
                                                                     const uint8_t* wt, const float* h, float* h_dst,
                                                                     const float* rinv, const float* w, float* mixed,
                                                                     int8_t* q, float2* ds) {
  constexpr int kU = 272, kSteps = M::kHcRank / 32;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, n0 = blockIdx.x * 32;
  const bool up_warp = warp < M::kHc;
  uint32_t wu[kU / 4];
  if (up_warp) {
    const uint4* src = reinterpret_cast<const uint4*>(wt + int64_t(warp * kD + n0 + lane) * kU);
#pragma unroll
    for (int i = 0; i < kU / 16; i++) {
      const uint4 v = __ldg(src + i);
      wu[4 * i] = v.x, wu[4 * i + 1] = v.y, wu[4 * i + 2] = v.z, wu[4 * i + 3] = v.w;
    }
  }
  float wv[M::kHc];  // (warp 0: the norm weight of the mix, not produced by the predecessors)
#pragma unroll
  for (int k = 0; k < M::kHc; k++) wv[k] = warp == 0 ? w[k * kD + n0 + lane] : 0.f;
  __shared__ __align__(16) int8_t act[M::kHcRank];
  __shared__ float2 ads[kSteps];
  __shared__ float gt[M::kHc][32];
  pdl_trigger();
  pdl_wait();
  float hv[M::kHc], rv[M::kHc];  // (warp 0: the mix's h and rinv, read beside the partials)
#pragma unroll
  for (int k = 0; k < M::kHc; k++) {
    hv[k] = warp == 0 ? h[k * kD + n0 + lane] : 0.f;
    rv[k] = warp == 0 ? rinv[k] : 0.f;
  }
  if (h_dst && warp == 0) {  // (hc_down_fused's updated h, back into the residual)
#pragma unroll
    for (int k = 0; k < M::kHc; k++) h_dst[k * kD + n0 + lane] = hv[k];
  }
  for (int i = threadIdx.x; i < ld; i += kHcUpThreads) {  // (warp-uniform below kHcRank: q8_1_warp's shuffles)
    const float v = split_sum(part, splits, ld, i);
    if (blockIdx.x == 0) lo[i] = v;
    if (i < M::kHcRank) q8_1_warp(siluf(v / M::kHc), act + i, ads + i / 32);
  }
  __syncthreads();
  float acc = 0.f;
#pragma unroll
  for (int u = 0; u < kSteps; u++) {
    if (!up_warp) break;
    const uint4* xa = reinterpret_cast<const uint4*>(act + 32 * u);
    const uint4 x0 = xa[0], x1 = xa[1];
    const uint32_t* qw = wu + 4 + 8 * u;
    int c = 0;
    c = __dp4a(int(qw[0]), int(x0.x), c), c = __dp4a(int(qw[1]), int(x0.y), c);
    c = __dp4a(int(qw[2]), int(x0.z), c), c = __dp4a(int(qw[3]), int(x0.w), c);
    c = __dp4a(int(qw[4]), int(x1.x), c), c = __dp4a(int(qw[5]), int(x1.y), c);
    c = __dp4a(int(qw[6]), int(x1.z), c), c = __dp4a(int(qw[7]), int(x1.w), c);
    const float s0 = __half2float(reinterpret_cast<const __half*>(wu)[u]);
    acc = fmaf(s0 * ads[u].x, float(c), acc);
  }
  if (up_warp) gt[warp][lane] = acc;
  __syncthreads();
  if (warp == 0) {  // mix_quant_kernel's expression and order
    const int n = n0 + lane;
    float sm = 0.f;
#pragma unroll
    for (int k = 0; k < M::kHc; k++) sm += hv[k] * rv[k] * wv[k] * sigmoidf(gt[k][lane]);
    sm /= M::kHc;
    mixed[n] = sm;
    q8_1_warp(sm, q + n, ds + n / 32);
  }
}

// hc_up (Q8_0 [kHD][kHcRank], tiled: with one chunk, row r's 272-byte unit at w + 272 r) and mix_quant in one kernel
// for more than 64 tokens: the gate (32 KB a token) stays in shared memory. CTA (32 outputs n, 64 tokens), 8 warps:
// warp w takes rows k kD + n of stream k = w / 2, n of half w % 2, and the tokens' 8 n8 tiles. The products and their
// fp32 updates are gemm_gg's (gg_many_kernel, Q8_0: acc = fma(s_row d_tok, c, acc) per 32 values in order), and the
// mix the expression of mix_quant_kernel in the same order, so the outputs are the same bit for bit.
constexpr int kUpMixRow = M::kHcRank + 16;
template <int kToks>
__global__ void __launch_bounds__(256) hc_up_mix_kernel(const int8_t* a, const float2* ads, const uint8_t* wt,
                                                        const float* h, const float* rinv, const float* w,
                                                        int T, float* mixed, int8_t* q, float2* ds) {
  pdl_trigger();
  pdl_wait();
  constexpr int kU = 272, kSteps = M::kHcRank / 32, kNT = kToks / 8;
  __shared__ __align__(16) uint8_t sm[kToks * M::kHc * 32 * 4];  // codes + (d, S), then the gate tile
  static_assert(kToks * kUpMixRow + kToks * kSteps * 8 <= int(sizeof(sm)), "hc_up_mix: shared memory");
  int8_t* xs = reinterpret_cast<int8_t*>(sm);
  float2* dss = reinterpret_cast<float2*>(sm + kToks * kUpMixRow);
  const int n0 = blockIdx.x * 32, t0 = blockIdx.y * kToks;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
  for (int i = threadIdx.x; i < kToks * (M::kHcRank / 16); i += 256) {
    const int r = i / (M::kHcRank / 16), p = i % (M::kHcRank / 16);
    const int tok = min(t0 + r, T - 1);
    *reinterpret_cast<uint4*>(xs + r * kUpMixRow + 16 * p) =
        *reinterpret_cast<const uint4*>(a + int64_t(tok) * M::kHcRank + 16 * p);
  }
  for (int i = threadIdx.x; i < kToks * kSteps; i += 256) {
    const int r = i / kSteps, u = i % kSteps;
    dss[u * kToks + r] = ads[int64_t(min(t0 + r, T - 1)) * kSteps + u];
  }
  __syncthreads();
  const int k = warp / 2, row0 = k * kD + n0 + 16 * (warp % 2);
  const uint8_t* u0 = wt + int64_t(row0 + g) * kU;
  const uint8_t* u1 = wt + int64_t(row0 + g + 8) * kU;
  float acc[kNT][4];
#pragma unroll
  for (int nt = 0; nt < kNT; nt++) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.f;
#pragma unroll
  for (int u = 0; u < kSteps; u++) {
    const uint32_t af[4] = {*reinterpret_cast<const uint32_t*>(u0 + 16 + 32 * u + 4 * t),
                            *reinterpret_cast<const uint32_t*>(u1 + 16 + 32 * u + 4 * t),
                            *reinterpret_cast<const uint32_t*>(u0 + 16 + 32 * u + 16 + 4 * t),
                            *reinterpret_cast<const uint32_t*>(u1 + 16 + 32 * u + 16 + 4 * t)};
    const float s0 = __half2float(*reinterpret_cast<const __half*>(u0 + 2 * u));
    const float s1 = __half2float(*reinterpret_cast<const __half*>(u1 + 2 * u));
#pragma unroll
    for (int nt = 0; nt < kNT; nt++) {
      const int8_t* xr = xs + (nt * 8 + g) * kUpMixRow + 32 * u;
      const uint32_t bf[2] = {*reinterpret_cast<const uint32_t*>(xr + 4 * t),
                              *reinterpret_cast<const uint32_t*>(xr + 16 + 4 * t)};
      int c[4];
      asm volatile(
          "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
          "{%10, %10, %10, %10};\n"
          : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
          : "r"(af[0]), "r"(af[1]), "r"(af[2]), "r"(af[3]), "r"(bf[0]), "r"(bf[1]), "r"(0));
      const float2 da = dss[u * kToks + nt * 8 + 2 * t], db = dss[u * kToks + nt * 8 + 2 * t + 1];
      float* a4 = acc[nt];
      a4[0] = fmaf(s0 * da.x, float(c[0]), a4[0]);
      a4[1] = fmaf(s0 * db.x, float(c[1]), a4[1]);
      a4[2] = fmaf(s1 * da.x, float(c[2]), a4[2]);
      a4[3] = fmaf(s1 * db.x, float(c[3]), a4[3]);
    }
  }
  __syncthreads();  // (the codes are read: the gate tile [token][k][32] over them)
  float* gt = reinterpret_cast<float*>(sm);
  const int nl = 16 * (warp % 2) + g;
#pragma unroll
  for (int nt = 0; nt < kNT; nt++) {
    const int tk = nt * 8 + 2 * t;
    gt[(tk * M::kHc + k) * 32 + nl] = acc[nt][0];
    gt[((tk + 1) * M::kHc + k) * 32 + nl] = acc[nt][1];
    gt[(tk * M::kHc + k) * 32 + nl + 8] = acc[nt][2];
    gt[((tk + 1) * M::kHc + k) * 32 + nl + 8] = acc[nt][3];
  }
  __syncthreads();
  const int64_t n = n0 + lane;
  for (int r = warp; r < kToks; r += 8) {  // (warp-uniform: q8_1_warp's shuffles)
    const int64_t tt = t0 + r;
    if (tt >= T) break;
    float sv = 0.f;
#pragma unroll
    for (int kk = 0; kk < M::kHc; kk++) {
      const int64_t j = tt * kHD + kk * kD + n;
      sv += h[j] * rinv[tt * M::kHc + kk] * w[kk * kD + n] * sigmoidf(gt[(r * M::kHc + kk) * 32 + lane]);
    }
    sv /= M::kHc;
    const int64_t i = tt * kD + n;
    mixed[i] = sv;
    q8_1_warp(sv, q + i, ds + i / 32);
  }
}

// ---------------------------------------------------------------- hyper-connections

__global__ void hc_repeat_kernel(const float* x, int T, float* h) {
  pdl_trigger();
  pdl_wait();
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= int64_t(T) * kHD) return;
  const int64_t t = i / kHD, n = i % kD;
  h[i] = x[t * kD + n];
}

__global__ void hc_act_kernel(const float* lo, int ld, int T, float* a) {
  pdl_trigger();
  pdl_wait();
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= int64_t(T) * M::kHcRank) return;
  const int64_t t = i / M::kHcRank, j = i % M::kHcRank;
  a[i] = siluf(lo[t * ld + j] / M::kHc);
}

__global__ void hc_mix_kernel(const float* xn, const float* gate, int T, float* mixed) {
  pdl_trigger();
  pdl_wait();
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= int64_t(T) * kD) return;
  const int64_t t = i / kD, n = i % kD;
  float s = 0.f;
#pragma unroll
  for (int k = 0; k < M::kHc; k++) {
    const int64_t j = t * kHD + k * kD + n;
    s += xn[j] * sigmoidf(gate[j]);
  }
  mixed[i] = s / M::kHc;
}

__global__ void hc_add_kernel(float* h, const float* y, int T) {
  pdl_trigger();
  pdl_wait();
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= int64_t(T) * kHD) return;
  h[i] += y[(i / kHD) * kD + i % kD];
}

__global__ void hc_combine_kernel(float* h, const float* y, const float* lo, int ld, int T) {
  pdl_trigger();
  pdl_wait();
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= int64_t(T) * kHD) return;
  const int64_t t = i / kHD, s = (i / kD) % M::kHc, n = i % kD;
  h[i] += 2.f * sigmoidf(lo[t * ld + M::kHcRank + s] / M::kHc) * y[t * kD + n];
}

// ---------------------------------------------------------------- PLE

__global__ void ple_rows_lanes_kernel(const int32_t* ids, PleRowsLanes L, PleIds p, int32_t* rows) {
  pdl_trigger();
  pdl_wait();
  const PleRowsLanes& D = L.dev ? *L.dev : L;
  const int z = blockIdx.y, t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= D.k[z]) return;
  const int32_t* lids = ids + D.r0[z];
  const int32_t* prev = D.prev[z];
  auto tok = [&](int j) -> int64_t { return j >= 0 ? lids[j] : prev[2 + j]; };
  const int64_t eos = M::kPleEos;
  const int64_t c0 = lids[t];
  int64_t c1 = tok(t - 1);
  bool cut = c1 == eos;
  c1 = cut ? eos : c1;
  int64_t c2 = tok(t - 2);
  cut = cut || c2 == eos;
  c2 = cut ? eos : c2;
  const int64_t v2 = (c0 * p.mult[0]) ^ (c1 * p.mult[1]);
  const int64_t v3 = v2 ^ (c2 * p.mult[2]);
  int32_t* out = rows + int64_t(D.r0[z] + t) * M::kPleHeads;
  for (int h = 0; h < M::kPleHeads; h++) {
    const int64_t v = h < M::kPleHeadsPerNgram ? v2 : v3;
    out[h] = int32_t(v % p.vocab[h] + p.offset[h]);
  }
}

__global__ void add_pos_lanes_kernel(AddPosLanes L) {
  pdl_trigger();
  pdl_wait();
  const AddPosLanes& D = L.dev ? *L.dev : L;
  const int z = threadIdx.x;
  if (z < L.n) *D.pos[z] += D.k[z];
}

__global__ void ple_rows_kernel(const int32_t* ids, int T, const int32_t* prev, PleIds p, int32_t* rows) {
  pdl_trigger();
  pdl_wait();
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= T) return;
  auto tok = [&](int j) -> int64_t { return j >= 0 ? ids[j] : prev[2 + j]; };
  const int64_t eos = M::kPleEos;
  const int64_t c0 = ids[t];
  int64_t c1 = tok(t - 1);
  bool cut = c1 == eos;
  c1 = cut ? eos : c1;
  int64_t c2 = tok(t - 2);
  cut = cut || c2 == eos;
  c2 = cut ? eos : c2;
  const int64_t v2 = (c0 * p.mult[0]) ^ (c1 * p.mult[1]);
  const int64_t v3 = v2 ^ (c2 * p.mult[2]);
  for (int h = 0; h < M::kPleHeads; h++) {
    const int64_t v = h < M::kPleHeadsPerNgram ? v2 : v3;
    rows[int64_t(t) * M::kPleHeads + h] = int32_t(v % p.vocab[h] + p.offset[h]);
  }
}

__global__ void ple_exchange_kernel(const int32_t* rows, int n, int32_t* host_rows, unsigned* req,
                                    const unsigned* done, unsigned* seq) {
  for (int i = threadIdx.x; i < n; i += blockDim.x) host_rows[i] = rows[i];
  __threadfence_system();
  __syncthreads();
  if (threadIdx.x != 0) return;
  const unsigned q = *seq + 1;
  *seq = q;
  volatile unsigned* r = req;
  r[1] = unsigned(n);
  __threadfence_system();
  r[0] = q;
  __threadfence_system();
  const volatile unsigned* d = done;
  while (d[0] != q) __nanosleep(500);
  __threadfence_system();
}

__global__ void ple_prev_kernel(const int32_t* ids, int T, const int32_t* prev, int32_t* prev_out) {
  pdl_trigger();
  pdl_wait();
  if (T == 0) {
    const int32_t a = prev[0], b = prev[1];
    prev_out[0] = a, prev_out[1] = b;
    return;
  }
  const int32_t a = T >= 2 ? ids[T - 2] : prev[1], b = ids[T - 1];
  prev_out[0] = a, prev_out[1] = b;
}

// Block per (t, stream).
__global__ void ple_score_kernel(const float* key, const float* query, int T, float* score) {
  pdl_trigger();
  pdl_wait();
  const int64_t base = int64_t(blockIdx.x) * kD;
  float s = 0.f;
  for (int d = threadIdx.x; d < kD; d += blockDim.x) s += key[base + d] * query[base + d];
  const float g = block_sum(s) / sqrtf(float(kD));
  if (threadIdx.x == 0) {
    const float sg = float(g > 0.f) - float(g < 0.f);
    score[blockIdx.x] = sg * sqrtf(fmaxf(fabsf(g), 1e-6f));
  }
}

__global__ void ple_gate_kernel(const float* value, const float* score, int T, float* gated) {
  pdl_trigger();
  pdl_wait();
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= int64_t(T) * kHD) return;
  const int64_t t = i / kHD, s = (i / kD) % M::kHc, n = i % kD;
  gated[i] = value[t * kD + n] * sigmoidf(score[t * M::kHc + s]);
}

__global__ void ple_out_kernel(float* h, const float* gated, const float* normed, const float* hist, const float* w,
                               int T) {
  pdl_trigger();
  pdl_wait();
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= int64_t(T) * kHD) return;
  const int t = int(i / kHD), c = int(i % kHD);
  float acc = 0.f;
#pragma unroll
  for (int k = 0; k < M::kPleConvK; k++) {
    const int j = t - (M::kPleConvK - 1 - k) * M::kPleNgram;
    const float x = j >= 0 ? normed[int64_t(j) * kHD + c] : hist[int64_t(c) * M::kPleHist + M::kPleHist + j];
    acc += w[c * M::kPleConvK + k] * x;
  }
  h[i] += gated[i] + siluf(acc);
}

// New history: the last kPleHist entries of [hist | normed] into hist_out; thread per channel (in place when
// hist_out == hist: increasing index).
__global__ void ple_hist_kernel(const float* normed, const float* hist, float* hist_out, int T) {
  pdl_trigger();
  pdl_wait();
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= kHD) return;
  const float* hc = hist + int64_t(c) * M::kPleHist;
  float* ho = hist_out + int64_t(c) * M::kPleHist;
  for (int i = 0; i < M::kPleHist; i++) {
    const int j = T + i;
    ho[i] = j < M::kPleHist ? hc[j] : normed[int64_t(j - M::kPleHist) * kHD + c];
  }
}

// ---------------------------------------------------------------- GDN

// The conv states of `layers` layers after n of the raw inputs raw [layer][rs][kConvDim] (blockIdx.y: layer):
// out = the last 3 of [in | raw[0 .. n)] (in / out: kConvDim * 3 per layer).
__global__ void gdn_conv_commit_kernel(const float* raw, int rs, int n, const float* in, float* out) {
  pdl_trigger();
  pdl_wait();
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= M::kConvDim) return;
  constexpr int H = M::kConvK - 1;
  const int64_t z = blockIdx.y;
  const float* st = in + (z * M::kConvDim + c) * H;
  float* so = out + (z * M::kConvDim + c) * H;
  const float* r = raw + z * rs * M::kConvDim + c;
  for (int i = 0; i < H; i++) {
    const int j = n + i;
    so[i] = j < H ? st[j] : r[int64_t(j - H) * M::kConvDim];
  }
}

template <typename E>
__global__ void gdn_state_kernel(const E* qkv, int ld, float* state, int T) {
  pdl_trigger();
  pdl_wait();
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= M::kConvDim) return;
  constexpr int H = M::kConvK - 1;
  float* st = state + c * H;
  for (int i = 0; i < H; i++) {
    const int j = T + i;
    st[i] = j < H ? st[j] : float(qkv[int64_t(j - H) * ld + c]);
  }
}

// Many tokens: the conv and the split (see gdn_conv_split in ops.h) over a tile of kConvTile tokens. Block (tile, y) of 256 threads: y < 16 key head y (threads 0-127: its q
// channels, 128-255: its k channels), y >= 16 value heads 2 (y - 16) and 2 (y - 16) + 1 (tiled; 128 threads each).
// A thread keeps its channel's 3 past inputs in registers, so each input is read once (plus 3 at the tile start).
// The conv state is not written (gdn_state_kernel after).
constexpr int kConvTile = 16;
template <typename E, typename O>
__global__ void __launch_bounds__(256) gdn_conv_split_kernel(const E* qkv, int ld, const float* state,
                                                             const float* w, const E* ba, int ldb, const float* a,
                                                             const float* dt, int T, O* q, O* k, O* v, float* g,
                                                             float* beta) {
  pdl_trigger();
  pdl_wait();
  constexpr int Q = M::kKHeads * M::kKDim, H = M::kConvK - 1;
  const int y = blockIdx.y, j = threadIdx.x, t0 = blockIdx.x * kConvTile;
  const int t1 = min(T, t0 + kConvTile);
  const bool isv = y >= M::kKHeads, isk = !isv && j >= M::kKDim;
  const int d = j % M::kKDim;
  const int hv = isv ? 2 * (y - M::kKHeads) + j / M::kVDim : 0;
  const int c = isv ? 2 * Q + hv * M::kVDim + d : (isk ? Q : 0) + y * M::kKDim + d;
  float hist[H], wc[M::kConvK];
#pragma unroll
  for (int i = 0; i < H; i++) {
    const int tj = t0 - H + i;
    hist[i] = tj >= 0 ? float(qkv[int64_t(tj) * ld + c]) : state[c * H + H + tj];
  }
#pragma unroll
  for (int i = 0; i < M::kConvK; i++) wc[i] = w[c * M::kConvK + i];
  __shared__ float red[2][8];
  for (int t = t0; t < t1; t++) {
    const float in = float(qkv[int64_t(t) * ld + c]);
    float acc = 0.f;
#pragma unroll
    for (int i = 0; i < H; i++) acc += wc[i] * hist[i];
    acc += wc[H] * in;
#pragma unroll
    for (int i = 0; i < H - 1; i++) hist[i] = hist[i + 1];
    hist[H - 1] = in;
    const float x = siluf(acc);
    if (isv) {
      const int gh = (hv % M::kKHeads) * (M::kVHeads / M::kKHeads) + hv / M::kKHeads;
      v[(int64_t(t) * M::kVHeads + gh) * M::kVDim + d] = O(x);
      continue;
    }
    float* rb = red[t & 1];  // double-buffered: one barrier per token
    const float sq0 = warp_sum(x * x);
    if (j % 32 == 0) rb[j / 32] = sq0;
    __syncthreads();
    const float* r = rb + (isk ? 4 : 0);
    const float sq = r[0] + r[1] + r[2] + r[3];
    const float n = x * rsqrtf(sq + 1e-6f);
    if (isk)
      k[(int64_t(t) * M::kKHeads + y) * M::kKDim + d] = O(n);
    else
      q[(int64_t(t) * M::kKHeads + y) * M::kKDim + d] = O(n * rsqrtf(float(M::kKDim)));
    if (y == 0 && j < M::kVHeads) {
      const int h = j, gh = (h % M::kKHeads) * (M::kVHeads / M::kKHeads) + h / M::kKHeads;
      const E* bt = ba + int64_t(t) * ldb;
      const float xa = float(bt[M::kVHeads + h]) + dt[h];
      const float sp = xa > 20.f ? xa : log1pf(expf(xa));
      g[int64_t(t) * M::kVHeads + gh] = sp * a[h];
      beta[int64_t(t) * M::kVHeads + gh] = sigmoidf(float(bt[h]));
    }
  }
}

// Of a value per lane of each of 16 tokens: the warp's sum of token lane % 16 (halving: a quarter of 16 warp_sums' work).
__device__ __forceinline__ float warp_sums16(float* v) {
  const int lane = threadIdx.x % 32;
#pragma unroll
  for (int o = 8; o > 0; o >>= 1)
#pragma unroll
    for (int i = 0; i < o; i++) {
      const bool up = lane & o;
      const float keep = up ? v[i + o] : v[i], send = up ? v[i] : v[i + o];
      v[i] = keep + __shfl_xor_sync(0xffffffffu, send, o);
    }
  return v[0] + __shfl_xor_sync(0xffffffffu, v[0], 16);
}

// gdn_conv_split_kernel in BF16 (prompts' large passes): a thread takes two neighbouring channels, loaded, stored and
// scaled together, and the norms of the tile's 16 tokens are summed at once. Block (tile, y) of 4 warps: y < 16 key
// head y (warps 0-1 its q, 2-3 its k), y >= 16 value heads 2 (y - 16) and 2 (y - 16) + 1.
__global__ void __launch_bounds__(128) gdn_conv_split16_kernel(const bf16* qkv, int ld, const float* state,
                                                               const float* w, const bf16* ba, int ldb, const float* a,
                                                               const float* dt, int T, bf16* q, bf16* k, bf16* v,
                                                               float* g, float* beta) {
  pdl_trigger();
  pdl_wait();
  constexpr int Q = M::kKHeads * M::kKDim, H = M::kConvK - 1, N = kConvTile;
  static_assert(M::kKDim == 128 && M::kVDim == 128 && H == 3 && N == 16, "gdn_conv_split16_kernel");
  const int y = blockIdx.y, warp = threadIdx.x / 32, half = warp / 2, d = 2 * (threadIdx.x % 64);
  const int t0 = blockIdx.x * N, n = min(T - t0, N);
  const bool isv = y >= M::kKHeads;
  const int hv = 2 * (y - M::kKHeads) + half;
  const int c = isv ? 2 * Q + hv * M::kVDim + d : half * Q + y * M::kKDim + d;
  uint32_t in[N];
  const bf16* src = qkv + int64_t(t0) * ld + c;
#pragma unroll
  for (int i = 0; i < N; i++) in[i] = i < n ? *reinterpret_cast<const uint32_t*>(src + int64_t(i) * ld) : 0u;
  float h[H][2];
#pragma unroll
  for (int i = 0; i < H; i++)
    if (t0) {
      const float2 u = unpack2<false>(*reinterpret_cast<const uint32_t*>(src - int64_t(H - i) * ld));
      h[i][0] = u.x, h[i][1] = u.y;
    } else {
      h[i][0] = state[c * H + i], h[i][1] = state[(c + 1) * H + i];
    }
  float4 cw[2];
#pragma unroll
  for (int e = 0; e < 2; e++) cw[e] = reinterpret_cast<const float4*>(w)[c + e];
#pragma unroll
  for (int e = 0; e < 2; e++) cw[e].x *= 0.5f, cw[e].y *= 0.5f, cw[e].z *= 0.5f, cw[e].w *= 0.5f;  // (silu2_approx)
  float x[N][2];
#pragma unroll
  for (int i = 0; i < N; i++) {
    const float2 u = unpack2<false>(in[i]);
    const float now[2] = {u.x, u.y};
#pragma unroll
    for (int e = 0; e < 2; e++) {
      const float s = fmaf(cw[e].w, now[e], fmaf(cw[e].z, h[2][e], fmaf(cw[e].y, h[1][e], cw[e].x * h[0][e])));
      x[i][e] = silu2_approx(s);
      h[0][e] = h[1][e], h[1][e] = h[2][e], h[2][e] = now[e];
    }
  }
  if (isv) {
    const int gh = (hv % M::kKHeads) * (M::kVHeads / M::kKHeads) + hv / M::kKHeads;
    uint32_t* o = reinterpret_cast<uint32_t*>(v + (int64_t(t0) * M::kVHeads + gh) * M::kVDim + d);
#pragma unroll
    for (int i = 0; i < N; i++)
      if (i < n) o[i * (M::kVHeads * M::kVDim / 2)] = pack_bf16(x[i][0], x[i][1]);
    return;
  }
  __shared__ float red[4][N], inv[2][N];
  float sq[N];
#pragma unroll
  for (int i = 0; i < N; i++) sq[i] = fmaf(x[i][1], x[i][1], x[i][0] * x[i][0]);
  const float s16 = warp_sums16(sq);
  const int lane = threadIdx.x % 32;
  if (lane < N) red[warp][lane] = s16;
  __syncthreads();
  if (lane < N && warp % 2 == 0)
    inv[half][lane] = rsqrtf(red[warp][lane] + red[warp + 1][lane] + 1e-6f) * (half ? 1.f : rsqrtf(float(M::kKDim)));
  __syncthreads();
  uint32_t* o = reinterpret_cast<uint32_t*>((half ? k : q) + (int64_t(t0) * M::kKHeads + y) * M::kKDim + d);
#pragma unroll
  for (int i = 0; i < N; i++)
    if (i < n) {
      const float f = inv[half][i];
      o[i * (M::kKHeads * M::kKDim / 2)] = pack_bf16(x[i][0] * f, x[i][1] * f);
    }
  if (y) return;
  for (int i = warp; i < n; i += 4) {  // the gates: a value head a lane
    const int t = t0 + i, gh = (lane % M::kKHeads) * (M::kVHeads / M::kKHeads) + lane / M::kKHeads;
    const bf16* bt = ba + int64_t(t) * ldb;
    const float xa = float(bt[M::kVHeads + lane]) + dt[lane];
    const float sp = xa > 20.f ? xa : log1pf(expf(xa));
    g[int64_t(t) * M::kVHeads + gh] = sp * a[lane];
    beta[int64_t(t) * M::kVHeads + gh] = sigmoidf(float(bt[lane]));
  }
}

// Few tokens: gdn_conv_split_kernel's arithmetic in one block per head over all T tokens. Block y of kKHeads + kVHeads, 256 threads:
// y < 16 key head y (threads 0-127: its q channels, 128-255: its k channels), y >= 16 value head y - 16 (tiled;
// threads 0-127). A thread runs its channel's conv over the T tokens (the 3 past inputs in registers) and writes
// the new state.
__device__ __forceinline__ void gdn_prep_body(const float* qkv, int ld, const float* state, float* state_out,
                                              float* raw, const float* w, const float* ba, int ldb, const float* a,
                                              const float* dt, int T, float* q, float* k, float* v, float* g,
                                              float* beta) {
  constexpr int Q = M::kKHeads * M::kKDim, H = M::kConvK - 1;
  const int y = blockIdx.x, j = threadIdx.x;
  const bool isv = y >= M::kKHeads, isk = !isv && j >= M::kKDim;
  const bool live = !isv || j < M::kVDim;
  const int d = j % M::kKDim;
  const int c = isv ? 2 * Q + (y - M::kKHeads) * M::kVDim + j : (isk ? Q : 0) + y * M::kKDim + d;
  float hist[H] = {}, wc[M::kConvK] = {};
  if (live) {
#pragma unroll
    for (int i = 0; i < H; i++) hist[i] = state[c * H + i];
#pragma unroll
    for (int i = 0; i < M::kConvK; i++) wc[i] = w[c * M::kConvK + i];
  }
  __shared__ float red[8];
  for (int t = 0; t < T; t++) {
    float x = 0.f;
    if (live) {
      const float in = qkv[int64_t(t) * ld + c];
      if (raw) raw[int64_t(t) * M::kConvDim + c] = in;
      float acc = 0.f;
#pragma unroll
      for (int i = 0; i < H; i++) acc += wc[i] * hist[i];
      acc += wc[H] * in;
#pragma unroll
      for (int i = 0; i < H - 1; i++) hist[i] = hist[i + 1];
      hist[H - 1] = in;
      x = siluf(acc);
    }
    if (isv) {
      const int hv = y - M::kKHeads, gh = (hv % M::kKHeads) * (M::kVHeads / M::kKHeads) + hv / M::kKHeads;
      if (live) v[(int64_t(t) * M::kVHeads + gh) * M::kVDim + j] = x;
      continue;
    }
    float sq = warp_sum(x * x);
    __syncthreads();  // (red of the previous token is read)
    if (j % 32 == 0) red[j / 32] = sq;
    __syncthreads();
    const float* r = red + (isk ? 4 : 0);
    sq = r[0] + r[1] + r[2] + r[3];
    const float n = x * rsqrtf(sq + 1e-6f);
    if (isk)
      k[(int64_t(t) * M::kKHeads + y) * M::kKDim + d] = n;
    else
      q[(int64_t(t) * M::kKHeads + y) * M::kKDim + d] = n * rsqrtf(float(M::kKDim));
    if (y == 0 && j < M::kVHeads) {
      const int hv = j, gh = (hv % M::kKHeads) * (M::kVHeads / M::kKHeads) + hv / M::kKHeads;
      const float* bt = ba + int64_t(t) * ldb;
      const float xa = bt[M::kVHeads + hv] + dt[hv];
      const float sp = xa > 20.f ? xa : log1pf(expf(xa));
      g[int64_t(t) * M::kVHeads + gh] = sp * a[hv];
      beta[int64_t(t) * M::kVHeads + gh] = sigmoidf(bt[hv]);
    }
  }
  if (live)
#pragma unroll
    for (int i = 0; i < H; i++) state_out[c * H + i] = hist[i];
}

__global__ void __launch_bounds__(256) gdn_prep_kernel(const float* qkv, int ld, const float* state, float* state_out,
                                                       float* raw, const float* w, const float* ba, int ldb,
                                                       const float* a, const float* dt, int T, float* q, float* k,
                                                       float* v, float* g, float* beta) {
  pdl_trigger();
  pdl_wait();
  gdn_prep_body(qkv, ld, state, state_out, raw, w, ba, ldb, a, dt, T, q, k, v, g, beta);
}

// gdn_prep with a block per (head, token) (blockIdx.y = t): the token's 3 past inputs from the earlier rows of qkv or
// the state, the same expressions in the same order as gdn_prep_body's loop (outputs identical); the block of the last
// token writes the new state. state_out must not alias state (other blocks still read it).
__global__ void __launch_bounds__(256) gdn_prep_rows_kernel(const float* qkv, int ld, const float* state,
                                                            float* state_out, float* raw, const float* w,
                                                            const float* ba, int ldb, const float* a, const float* dt,
                                                            int T, float* q, float* k, float* v, float* g,
                                                            float* beta) {
  pdl_trigger();
  pdl_wait();
  constexpr int Q = M::kKHeads * M::kKDim, H = M::kConvK - 1;
  const int y = blockIdx.x, t = blockIdx.y, j = threadIdx.x;
  const bool isv = y >= M::kKHeads, isk = !isv && j >= M::kKDim;
  const bool live = !isv || j < M::kVDim;
  const int d = j % M::kKDim;
  const int c = isv ? 2 * Q + (y - M::kKHeads) * M::kVDim + j : (isk ? Q : 0) + y * M::kKDim + d;
  float x = 0.f;
  if (live) {
    float hist[H], wc[M::kConvK];
#pragma unroll
    for (int i = 0; i < H; i++) hist[i] = t - H + i >= 0 ? qkv[int64_t(t - H + i) * ld + c] : state[c * H + t + i];
#pragma unroll
    for (int i = 0; i < M::kConvK; i++) wc[i] = w[c * M::kConvK + i];
    const float in = qkv[int64_t(t) * ld + c];
    if (raw) raw[int64_t(t) * M::kConvDim + c] = in;
    float acc = 0.f;
#pragma unroll
    for (int i = 0; i < H; i++) acc += wc[i] * hist[i];
    acc += wc[H] * in;
    x = siluf(acc);
    if (t == T - 1)
#pragma unroll
      for (int i = 0; i < H; i++)
        state_out[c * H + i] = T - H + i >= 0 ? qkv[int64_t(T - H + i) * ld + c] : state[c * H + T + i];
  }
  if (isv) {
    const int hv = y - M::kKHeads, gh = (hv % M::kKHeads) * (M::kVHeads / M::kKHeads) + hv / M::kKHeads;
    if (live) v[(int64_t(t) * M::kVHeads + gh) * M::kVDim + j] = x;
    return;
  }
  __shared__ float red[8];
  float sq = warp_sum(x * x);
  if (j % 32 == 0) red[j / 32] = sq;
  __syncthreads();
  const float* r = red + (isk ? 4 : 0);
  sq = r[0] + r[1] + r[2] + r[3];
  const float n = x * rsqrtf(sq + 1e-6f);
  if (isk)
    k[(int64_t(t) * M::kKHeads + y) * M::kKDim + d] = n;
  else
    q[(int64_t(t) * M::kKHeads + y) * M::kKDim + d] = n * rsqrtf(float(M::kKDim));
  if (y == 0 && j < M::kVHeads) {
    const int hv = j, gh = (hv % M::kKHeads) * (M::kVHeads / M::kKHeads) + hv / M::kKHeads;
    const float* bt = ba + int64_t(t) * ldb;
    const float xa = bt[M::kVHeads + hv] + dt[hv];
    const float sp = xa > 20.f ? xa : log1pf(expf(xa));
    g[int64_t(t) * M::kVHeads + gh] = sp * a[hv];
    beta[int64_t(t) * M::kVHeads + gh] = sigmoidf(bt[hv]);
  }
}

// gdn_prep for every lane (blockIdx.y), each on its rows and its conv state.
__global__ void __launch_bounds__(256) gdn_prep_lanes_kernel(const float* qkv, int ld, GdnLanes L, float* raw,
                                                             const float* w, const float* ba, int ldb, const float* a,
                                                             const float* dt, float* q, float* k, float* v, float* g,
                                                             float* beta) {
  pdl_trigger();
  pdl_wait();
  const int z = blockIdx.y;
  const int64_t r = L.r0[z];
  gdn_prep_body(qkv + r * ld, ld, L.conv[z], L.conv_out[z], raw ? raw + r * M::kConvDim : nullptr, w, ba + r * ldb,
                ldb, a, dt, L.k[z], q + r * M::kKHeads * M::kKDim, k + r * M::kKHeads * M::kKDim,
                v + r * M::kVHeads * M::kVDim, g + r * M::kVHeads, beta + r * M::kVHeads);
}

// Parity-indexed gdn_prep_lanes: selects k/v/g/beta ping-pong slot via prev->cur_par so CUDA graphs stay parity-invariant.
__global__ void __launch_bounds__(256) gdn_prep_lanes_par_kernel(const float* qkv, int ld, GdnLanes L, float* raw,
                                                                 const float* w, const float* ba, int ldb,
                                                                 const float* a, const float* dt, float* q, float* k0,
                                                                 float* k1, float* v0, float* v1, float* g0, float* g1,
                                                                 float* b0, float* b1, const GdnPrev* prev) {
  pdl_trigger();
  pdl_wait();
  const GdnLanes& D = L.dev ? *L.dev : L;
  const int z = blockIdx.y;
  const int64_t r = D.r0[z];
  const int p = prev->cur_par;
  const int64_t coff = L.dev ? int64_t(L.layer) * M::kConvDim * (M::kConvK - 1) : 0;
  gdn_prep_body(qkv + r * ld, ld, D.conv[z] + coff, D.conv_out[z] + coff, raw ? raw + r * M::kConvDim : nullptr, w,
                ba + r * ldb, ldb, a, dt, D.k[z], q + r * M::kKHeads * M::kKDim,
                (p ? k1 : k0) + r * M::kKHeads * M::kKDim, (p ? v1 : v0) + r * M::kVHeads * M::kVDim,
                (p ? g1 : g0) + r * M::kVHeads, (p ? b1 : b0) + r * M::kVHeads);
}

// Block per (t, tiled value head), 128 threads; the output as q8_1 (a warp: one block of 32).
__global__ void gdn_out_norm_kernel(const float* o, const float* z, int ldz, const float* w, float eps, int8_t* q,
                                    float2* ds) {
  pdl_trigger();
  pdl_wait();
  const int t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
  const int gh = (h % M::kKHeads) * (M::kVHeads / M::kKHeads) + h / M::kKHeads;
  const float x = o[(int64_t(t) * M::kVHeads + gh) * M::kVDim + d];
  const float inv = rsqrtf(block_sum(x * x) / M::kVDim + eps);
  const int64_t i = int64_t(t) * M::kVHeads * M::kVDim + h * M::kVDim + d;
  q8_1_warp(x * inv * w[d] * sigmoidf(z[int64_t(t) * ldz + h * M::kVDim + d]), q + i, ds + i / 32);
}

// gdn_prep, gdn_recurrent_to and gdn_out_norm of up to 8 tokens in one kernel, the same operations in the same order
// (the outputs are identical): a CTA a value head, which works on its own channels of the projection only. The state,
// the conv's weights and its history are loaded before the wait, and a token's q, k and v never leave the chip. The
// small grid leaves most SMs to the output projection, whose weights load meanwhile.
constexpr int kStepT = 8, kStepWarps = 16;
template <class St>
__global__ void __launch_bounds__(kStepWarps * 32) gdn_step_kernel(GdnStep p) {
  constexpr int K = M::kKDim, V = M::kVDim, H = M::kConvK - 1, C = 2 * K + V, kR = K / 8, kCh = 32;
  static_assert(K == 128 && V == 128);
  __shared__ float in[H + kStepT][C];                                // the conv's inputs, its history first
  __shared__ float4 wc[C];
  __shared__ __align__(16) float sq[kStepT][K], sk[kStepT][K], sv[kStepT][V];      // sv: v, then the output
  __shared__ float pk[8][V], pq[8][V], red[kStepT][8], sdelta[V], decay[kStepT], beta[kStepT];
  const int j = threadIdx.x, warp = j / 32, lane = j % 32, T = p.T;
  const int gh = blockIdx.x, kh = gh / (M::kVHeads / M::kKHeads), hv = kh + gh % (M::kVHeads / M::kKHeads) * M::kKHeads;
  auto channel = [&](int i) { return i < 2 * K ? (i / K * M::kKHeads + kh) * K + i % K : 2 * M::kKHeads * K + hv * V + i - 2 * K; };
  const int r = warp % 8, c0 = warp / 8 * 2 * kCh + lane;  // this thread: rows 16 r .. of the columns c0, c0 + 32
  float S[2][kR];
  const int64_t base = int64_t(gh) * K * V;
  const St* st_in = static_cast<const St*>(p.st_in) + base;
#pragma unroll
  for (int e = 0; e < 2; e++)
#pragma unroll
    for (int i = 0; i < kR; i++) S[e][i] = ssm_load(st_in + (r * kR + i) * V + c0 + e * kCh);
  if (j < C) {
    const int c = channel(j);
    wc[j] = *reinterpret_cast<const float4*>(p.w + c * M::kConvK);
#pragma unroll
    for (int i = 0; i < H; i++) in[i][j] = p.conv_in[c * H + i];
  }
  const float a = p.a[hv], dt = p.dt[hv];
  float wn[2];
#pragma unroll
  for (int e = 0; e < 2; e++) wn[e] = p.norm[(warp + e * kStepWarps) % 4 * 32 + lane];
  pdl_trigger();
  pdl_wait();
  if (j < C) {
    const int c = channel(j);
    float x[kStepT];
#pragma unroll
    for (int t = 0; t < kStepT; t++) x[t] = t < T ? p.x[int64_t(t) * p.ld + c] : 0.f;
#pragma unroll
    for (int t = 0; t < kStepT; t++) in[H + t][j] = x[t];
  } else if (j - C < T) {
    const int t = j - C;
    const float* bt = p.x + int64_t(t) * p.ld + M::kConvDim + M::kVHeads * V;
    const float bv = bt[hv], xa = bt[M::kVHeads + hv] + dt;
    const float sp = xa > 20.f ? xa : log1pf(expf(xa));
    const float g = sp * a, be = sigmoidf(bv);
    decay[t] = expf(g), beta[t] = be;
    p.g[int64_t(t) * M::kVHeads + gh] = g, p.beta[int64_t(t) * M::kVHeads + gh] = be;
  }
  float z[2] = {};  // (this warp's blocks of 32 outputs: block 4 t + b)
#pragma unroll
  for (int e = 0; e < 2; e++)
    if (const int n = warp + e * kStepWarps; n < 4 * T)
      z[e] = p.x[int64_t(n / 4) * p.ld + M::kConvDim + hv * V + n % 4 * 32 + lane];
  __syncthreads();
  // conv + SiLU; q and k normalized
  constexpr int kItems = kStepT * C / (kStepWarps * 32);
  const bool first = gh % (M::kVHeads / M::kKHeads) == 0;  // (writes what the key head's value heads share)
  float x[kItems];
#pragma unroll
  for (int m = 0; m < kItems; m++) {
    const int n = m * kStepWarps * 32 + j, t = n / C, i = n % C;
    if (t >= T) continue;
    const float hist[H] = {in[t][i], in[t + 1][i], in[t + 2][i]};
    const float4 w4 = wc[i];
    const float w[M::kConvK] = {w4.x, w4.y, w4.z, w4.w};
    const float now = in[t + H][i];
    if (p.raw && (first || i >= 2 * K)) p.raw[int64_t(t) * M::kConvDim + channel(i)] = now;
    float acc = 0.f;
#pragma unroll
    for (int u = 0; u < H; u++) acc += w[u] * hist[u];
    acc += w[H] * now;
    x[m] = siluf(acc);
    if (i >= 2 * K) {
      sv[t][i - 2 * K] = x[m];
      p.v[(int64_t(t) * M::kVHeads + gh) * V + i - 2 * K] = x[m];
    } else {
      const float s = warp_sum(x[m] * x[m]);
      if (lane == 0) red[t][i / 32] = s;
    }
  }
  if (j < C && (first || j >= 2 * K)) {
    const int c = channel(j);
#pragma unroll
    for (int i = 0; i < H; i++) p.conv_out[c * H + i] = in[T + i][j];
  }
  __syncthreads();
#pragma unroll
  for (int m = 0; m < kItems; m++) {
    const int n = m * kStepWarps * 32 + j, t = n / C, i = n % C;
    if (t >= T || i >= 2 * K) continue;
    const float* rr = red[t] + i / K * 4;
    const float ss = rr[0] + rr[1] + rr[2] + rr[3];
    const float y = x[m] * rsqrtf(ss + 1e-6f);
    if (i >= K) {
      sk[t][i - K] = y;
      if (first) p.k[(int64_t(t) * M::kKHeads + kh) * K + i - K] = y;
    } else {
      sq[t][i] = y * rsqrtf(float(K));
    }
  }
  __syncthreads();
  // the delta rule (gdn_recurrent_steps)
  for (int t = 0; t < T; t++) {
    const float dc = decay[t];
    float ak[2] = {}, aq[2] = {}, kr[kR];
#pragma unroll
    for (int b = 0; b < kR / 4; b++) {
      const float4 k4 = reinterpret_cast<const float4*>(sk[t] + r * kR)[b], q4 = reinterpret_cast<const float4*>(sq[t] + r * kR)[b];
      const float kv[4] = {k4.x, k4.y, k4.z, k4.w}, qv[4] = {q4.x, q4.y, q4.z, q4.w};
#pragma unroll
      for (int u = 0; u < 4; u++) {
        kr[4 * b + u] = kv[u];
#pragma unroll
        for (int e = 0; e < 2; e++) {
          S[e][4 * b + u] *= dc;
          ak[e] += S[e][4 * b + u] * kv[u];
          aq[e] += S[e][4 * b + u] * qv[u];
        }
      }
    }
#pragma unroll
    for (int e = 0; e < 2; e++) pk[r][c0 + e * kCh] = ak[e], pq[r][c0 + e * kCh] = aq[e];
    __syncthreads();
    if (r == 0) {
      float kq = 0.f;
#pragma unroll
      for (int i = 0; i < K / 32; i++) kq += sk[t][lane + 32 * i] * sq[t][lane + 32 * i];
      for (int o = 16; o > 0; o >>= 1) kq += __shfl_xor_sync(0xffffffffu, kq, o);
#pragma unroll
      for (int e = 0; e < 2; e++) {
        const int c = c0 + e * kCh;
        float kv = 0.f, qv = 0.f;
#pragma unroll
        for (int i = 0; i < 8; i++) kv += pk[i][c], qv += pq[i][c];
        const float d = (sv[t][c] - kv) * beta[t];
        sdelta[c] = d, sv[t][c] = qv + d * kq;
      }
    }
    __syncthreads();
#pragma unroll
    for (int e = 0; e < 2; e++) {
      const float d = sdelta[c0 + e * kCh];
#pragma unroll
      for (int i = 0; i < kR; i++) {
        S[e][i] += kr[i] * d;
        if constexpr (!std::is_same_v<St, float>) S[e][i] = ssm_round<St>(S[e][i]);
      }
    }
  }
  St* st_out = static_cast<St*>(p.st_out) + base;
#pragma unroll
  for (int e = 0; e < 2; e++)
#pragma unroll
    for (int i = 0; i < kR; i++) ssm_store(st_out + (r * kR + i) * V + c0 + e * kCh, S[e][i]);
  // gdn_out_norm
#pragma unroll
  for (int e = 0; e < 2; e++) {
    const int n = warp + e * kStepWarps;
    if (n >= 4 * T) continue;
    x[e] = sv[n / 4][n % 4 * 32 + lane];
    const float s = warp_sum(x[e] * x[e]);
    if (lane == 0) red[n / 4][n % 4] = s;
  }
  __syncthreads();
#pragma unroll
  for (int e = 0; e < 2; e++) {
    const int n = warp + e * kStepWarps, t = n / 4;
    if (n >= 4 * T) continue;
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < 4; i++) s += red[t][i];
    const float inv = rsqrtf(s / V + p.eps);
    const int64_t i = int64_t(t) * M::kVHeads * V + hv * V + n % 4 * 32 + lane;
    q8_1_warp(x[e] * inv * wn[e] * sigmoidf(z[e]), p.q + i, p.ds + i / 32);
  }
}

// gdn_prep_lanes_par and gdn_recurrent_lanes_fused in one kernel, for lanes of up to kStepT rows: the same operations in
// the same order. A CTA: 32 columns of a value head's state (kCb of a head), a lane. What a batched step does first, the
// last step's accepted rows brought into the state, waits for nothing of this step: it runs while the projection before
// this kernel does. A row's vectors are loaded all at once and stay on the chip.
constexpr int kCb = 4;
template <class St>
__global__ void __launch_bounds__(256) gdn_lanes_step_kernel(GdnLanesStep p) {
  constexpr int K = M::kKDim, V = M::kVDim, H = M::kConvK - 1, kR = K / 8, C = 2 * K + 32;
  __shared__ float in[H + kStepT][C];  // the conv's inputs, its history first
  __shared__ float4 wc[C];
  __shared__ __align__(16) float sq[kStepT][K], sk[kStepT][K];
  __shared__ float sv[kStepT][32], pk[8][32], pq[8][32], red[kStepT][8], sdelta[32], decay[kStepT], beta[kStepT];
  const int j = threadIdx.x, r = j / 32, lane = j % 32;
  const int gh = blockIdx.x, kh = gh / (M::kVHeads / M::kKHeads), hv = kh + gh % (M::kVHeads / M::kKHeads) * M::kKHeads;
  const int cb = blockIdx.y, c0 = 32 * cb, z = blockIdx.z;
  const GdnLanes& D = p.L.dev ? *p.L.dev : p.L;
  const int64_t row = D.r0[z];
  const int T = D.k[z], cur = p.prev->cur_par, old = p.prev->prev_par, pm = p.prev->m[z];
  const int64_t pr = p.prev->r0[z];
  const bool inplace = T == 1;  // (a single row is always kept)
  const bool first = gh % (M::kVHeads / M::kKHeads) == 0 && cb == 0;  // (writes what the key head's CTAs share)
  auto channel = [&](int i) { return i < 2 * K ? (i / K * M::kKHeads + kh) * K + i % K : 2 * M::kKHeads * K + hv * V + c0 + i - 2 * K; };
  St* st = static_cast<St*>(D.ssm[z]) + (p.L.dev ? int64_t(p.L.layer) * M::kVHeads * K * V : 0) + int64_t(gh) * K * V;
  const int64_t coff = p.L.dev ? int64_t(p.L.layer) * M::kConvDim * H : 0;
  float S[kR];
#pragma unroll
  for (int i = 0; i < kR; i++) S[i] = ssm_load(st + (r * kR + i) * V + c0 + lane);
  // The steps of the delta rule on the staged rows (gdn_recurrent_steps).
  auto steps = [&]<bool kOut>(int n) {
    for (int t = 0; t < n; t++) {
      const float dc = decay[t];
      float ak = 0.f, aq = 0.f, kr[kR];
#pragma unroll
      for (int b = 0; b < kR / 4; b++) {
        const float4 k4 = reinterpret_cast<const float4*>(sk[t] + r * kR)[b];
        const float4 q4 = kOut ? reinterpret_cast<const float4*>(sq[t] + r * kR)[b] : k4;
        const float kv[4] = {k4.x, k4.y, k4.z, k4.w}, qv[4] = {q4.x, q4.y, q4.z, q4.w};
#pragma unroll
        for (int u = 0; u < 4; u++) {
          kr[4 * b + u] = kv[u];
          S[4 * b + u] *= dc;
          ak += S[4 * b + u] * kv[u];
          if constexpr (kOut) aq += S[4 * b + u] * qv[u];
        }
      }
      pk[r][lane] = ak;
      if constexpr (kOut) pq[r][lane] = aq;
      __syncthreads();
      if (r == 0) {
        float kv = 0.f, qv = 0.f, kq = 0.f;
#pragma unroll
        for (int i = 0; i < 8; i++) {
          kv += pk[i][lane];
          if constexpr (kOut) qv += pq[i][lane];
        }
        if constexpr (kOut) {
#pragma unroll
          for (int i = 0; i < K / 32; i++) kq += sk[t][lane + 32 * i] * sq[t][lane + 32 * i];
          for (int o = 16; o > 0; o >>= 1) kq += __shfl_xor_sync(0xffffffffu, kq, o);
        }
        const float d = (sv[t][lane] - kv) * beta[t];
        sdelta[lane] = d;
        if constexpr (kOut) p.o[((row + t) * M::kVHeads + gh) * V + c0 + lane] = qv + d * kq;
      }
      __syncthreads();
      const float d = sdelta[lane];
#pragma unroll
      for (int i = 0; i < kR; i++) {
        S[i] += kr[i] * d;
        if constexpr (!std::is_same_v<St, float>) S[i] = ssm_round<St>(S[i]);
      }
    }
  };
  for (int t0 = 0; t0 < pm; t0 += kStepT) {
    const int n = min(pm - t0, kStepT);
    __syncthreads();
    const float *kp = p.k[old] + ((pr + t0) * M::kKHeads + kh) * K, *vp = p.v[old] + ((pr + t0) * M::kVHeads + gh) * V + c0;
    for (int i = j; i < n * K / 4; i += 256)
      *reinterpret_cast<float4*>(sk[i / (K / 4)] + i % (K / 4) * 4) =
          *reinterpret_cast<const float4*>(kp + int64_t(i / (K / 4)) * M::kKHeads * K + i % (K / 4) * 4);
    if (j < n * 32) sv[j / 32][j % 32] = vp[int64_t(j / 32) * M::kVHeads * V + j % 32];
    if (j < n) {
      const int64_t at = (pr + t0 + j) * M::kVHeads + gh;
      decay[j] = expf(p.g[old][at]), beta[j] = p.beta[old][at];
    }
    __syncthreads();
    steps.template operator()<false>(n);
  }
  if (pm > 0 && !inplace)
#pragma unroll
    for (int i = 0; i < kR; i++) ssm_store(st + (r * kR + i) * V + c0 + lane, S[i]);
  for (int i = j; i < C; i += 256) {
    const int c = channel(i);
    wc[i] = *reinterpret_cast<const float4*>(p.w + c * M::kConvK);
#pragma unroll
    for (int e = 0; e < H; e++) in[e][i] = D.conv[z][coff + c * H + e];
  }
  const float a = p.a[hv], dt = p.dt[hv];
  pdl_trigger();
  pdl_wait();
  __syncthreads();
  const float* xr = p.x + row * p.ld;
  constexpr int kItems = kStepT * C / 256;
  for (int i = j; i < C; i += 256) {
    const int c = channel(i);
    float x[kStepT];
#pragma unroll
    for (int t = 0; t < kStepT; t++) x[t] = t < T ? xr[int64_t(t) * p.ld + c] : 0.f;
#pragma unroll
    for (int t = 0; t < kStepT; t++) in[H + t][i] = x[t];
  }
  if (j < T) {
    const float* bt = xr + int64_t(j) * p.ld + M::kConvDim + M::kVHeads * V;
    const float bv = bt[hv], xa = bt[M::kVHeads + hv] + dt;
    const float sp = xa > 20.f ? xa : log1pf(expf(xa));
    const float g = sp * a, be = sigmoidf(bv);
    decay[j] = expf(g), beta[j] = be;
    if (cb == 0) {
      const int64_t at = (row + j) * M::kVHeads + gh;
      p.g[cur][at] = g, p.beta[cur][at] = be;
    }
  }
  __syncthreads();
  // conv + SiLU; q and k normalized
  float x[kItems];
#pragma unroll
  for (int m = 0; m < kItems; m++) {
    const int n = m * 256 + j, t = n / C, i = n % C;
    if (t >= T) continue;
    const float hist[H] = {in[t][i], in[t + 1][i], in[t + 2][i]};
    const float4 w4 = wc[i];
    const float w[M::kConvK] = {w4.x, w4.y, w4.z, w4.w};
    const float now = in[t + H][i];
    if (first || i >= 2 * K) p.raw[(row + t) * M::kConvDim + channel(i)] = now;
    float acc = 0.f;
#pragma unroll
    for (int u = 0; u < H; u++) acc += w[u] * hist[u];
    acc += w[H] * now;
    x[m] = siluf(acc);
    if (i >= 2 * K) {
      sv[t][i - 2 * K] = x[m];
      p.v[cur][((row + t) * M::kVHeads + gh) * V + c0 + i - 2 * K] = x[m];
    } else {
      const float s = warp_sum(x[m] * x[m]);
      if (lane == 0) red[t][i / 32] = s;
    }
  }
  for (int i = j; i < C; i += 256)
    if (first || i >= 2 * K) {
      const int c = channel(i);
#pragma unroll
      for (int e = 0; e < H; e++) D.conv_out[z][coff + c * H + e] = in[T + e][i];
    }
  __syncthreads();
#pragma unroll
  for (int m = 0; m < kItems; m++) {
    const int n = m * 256 + j, t = n / C, i = n % C;
    if (t >= T || i >= 2 * K) continue;
    const float* rr = red[t] + i / K * 4;
    const float ss = rr[0] + rr[1] + rr[2] + rr[3];
    const float y = x[m] * rsqrtf(ss + 1e-6f);
    if (i >= K) {
      sk[t][i - K] = y;
      if (first) p.k[cur][((row + t) * M::kKHeads + kh) * K + i - K] = y;
    } else {
      sq[t][i] = y * rsqrtf(float(K));
    }
  }
  __syncthreads();
  steps.template operator()<true>(T);
  if (inplace)
#pragma unroll
    for (int i = 0; i < kR; i++) ssm_store(st + (r * kR + i) * V + c0 + lane, S[i]);
}

// ---------------------------------------------------------------- sparse attention

__device__ __forceinline__ float rope_inv(int i) {
  return 1.f / powf(M::kRopeTheta, float(2 * i) / float(M::kRotaryDim));
}

// The rotary position of frequency i at sequence position p (Mrope).
__device__ __forceinline__ int mrope_pos(const Mrope& mr, int p, int i) {
  if (!mr.lim) return p;
  if (p >= mr.lim[0]) return p + mr.lim[1];
  const int axis = (i % 3 == 1 && i < 33) ? 1 : (i % 3 == 2 && i < 30) ? 2 : 0;
  return mr.tab[3 * p + axis];
}

// x [D] in shared memory, normalized: rotate its first kRotaryDim dims at position pos (thread d writes out[d]).
__device__ __forceinline__ float rope_at(const float* xs, int d, int pos, const Mrope& mr = {}) {
  constexpr int R = M::kRotaryDim, H = R / 2;
  if (d >= R) return xs[d];
  const int i = d % H;
  const float f = float(mrope_pos(mr, pos, i)) * rope_inv(i);
  const float c = cosf(f), s = sinf(f);
  return d < H ? xs[d] * c - xs[d + H] * s : xs[d] * c + xs[d - H] * s;
}

// Row t of a call (Rows): its lane, its position and its page table.
struct RowAt {
  int z, p;
  const int* pt;
};
__device__ __forceinline__ RowAt row_at(const Rows& R, int t) {
  const Rows& D = R.dev ? *R.dev : R;
  int z = 0;
  for (int i = 1; i < R.n; i++) z = t >= D.r0[i] ? i : z;
  return {z, *D.pos[z] + t - D.r0[z], D.pt[z]};
}

// Block per (t, head), D threads.
template <typename E>
__global__ void norm_rope_kernel(const E* x, int64_t ldx, int hstride, int H, int D, const float* w,
                                 const __grid_constant__ Rows R, float eps, float* out) {
  pdl_trigger();
  pdl_wait();
  __shared__ float xs[256];
  const int t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
  const RowAt ra = row_at(R, t);
  const Rows& RD = R.dev ? *R.dev : R;
  const float v = float(x[int64_t(t) * ldx + int64_t(h) * hstride + d]);
  const float inv = rsqrtf(block_sum(v * v) / D + eps);
  xs[d] = v * inv * w[d];
  __syncthreads();
  out[(int64_t(t) * H + h) * D + d] = rope_at(xs, d, ra.p, RD.mr[ra.z]);
}

// norm_rope_kernel for heads of 256 from BF16 rows of one sequence (prompts' large passes): block (16 tokens, head), a
// thread with dims 64 b + 2 m, + 1, + 32, + 33 of a row: the rotation's pairs share their sine and cosine.
constexpr int kNrTile = 16;
__global__ void __launch_bounds__(64) norm_rope16_kernel(const bf16* x, int64_t ldx, int hstride, int H, int T,
                                                         const float* w, const __grid_constant__ Rows R, float eps,
                                                         float* out) {
  pdl_trigger();
  pdl_wait();
  constexpr int D = 256, N = kNrTile, F = M::kRotaryDim / 2;
  static_assert(F == 32, "norm_rope16_kernel");
  const int t0 = blockIdx.x * N, h = blockIdx.y, b = threadIdx.x / 16, m = threadIdx.x % 16, lane = threadIdx.x % 32;
  const int d = 64 * b + 2 * m, n = min(T - t0, N), warp = threadIdx.x / 32;
  const bf16* src = x + int64_t(t0) * ldx + int64_t(h) * hstride + d;
  float sq[N];
  uint32_t u[N][2];  // (unpacked twice: 64 fp32 values would not stay in registers)
#pragma unroll
  for (int i = 0; i < N; i++)
#pragma unroll
    for (int e = 0; e < 2; e++)
      u[i][e] = i < n ? *reinterpret_cast<const uint32_t*>(src + int64_t(i) * ldx + F * e) : 0u;
  const float ws[4] = {w[d], w[d + 1], w[d + F], w[d + F + 1]};
#pragma unroll
  for (int i = 0; i < N; i++) {
    const float2 p = unpack2<false>(u[i][0]), r = unpack2<false>(u[i][1]);
    sq[i] = fmaf(r.y, r.y, fmaf(r.x, r.x, fmaf(p.y, p.y, p.x * p.x)));
  }
  __shared__ float red[2][N];
  const float s16 = warp_sums16(sq);
  if (lane < N) red[warp][lane] = s16;
  __syncthreads();
  const Rows& RD = R.dev ? *R.dev : R;
  const int p0 = *RD.pos[0] + t0;
  const float fr[2] = {b ? 0.f : rope_inv(2 * m), b ? 0.f : rope_inv(2 * m + 1)};
  float* o = out + (int64_t(t0) * H + h) * D + d;
#pragma unroll 1
  for (int i0 = 0; i0 < N; i0 += 4)
#pragma unroll
    for (int i = i0; i < i0 + 4; i++) {
      if (i >= n) break;
      const float inv = rsqrtf((red[0][i] + red[1][i]) / D + eps);
      const float2 p = unpack2<false>(u[i][0]), r = unpack2<false>(u[i][1]);
      float v[4] = {p.x * inv * ws[0], p.y * inv * ws[1], r.x * inv * ws[2], r.y * inv * ws[3]};
      if (b == 0)
#pragma unroll
        for (int e = 0; e < 2; e++) {
          float sn, cs;
          sincosf(float(mrope_pos(RD.mr[0], p0 + i, 2 * m + e)) * fr[e], &sn, &cs);
          const float lo = v[e], hi = v[e + 2];
          v[e] = lo * cs - hi * sn, v[e + 2] = hi * cs + lo * sn;
        }
      float2* oi = reinterpret_cast<float2*>(o + int64_t(i) * H * D);
      oi[0] = make_float2(v[0], v[1]), oi[F / 2] = make_float2(v[2], v[3]);
    }
}

// The paged KV (pt: the sequence's page table, kPageTokens cells a page; null: cell = position): the cell of a
// position, the pooled row of a group (a page holds whole groups).
__device__ __forceinline__ int64_t pcell(const int* pt, int c) {
  return pt ? (int64_t(pt[c / kPageTokens]) * kPageTokens) | (c % kPageTokens) : c;
}
__device__ __forceinline__ int64_t pgroup(const int* pt, int g) {
  constexpr int GP = kPageTokens / M::kGroup;
  return pt ? (int64_t(pt[g / GP]) * GP) | (g % GP) : g;
}

// The QSA KV cache (KvType, as Qwen3.8-27B's): a K plane and a V plane per layer, row (cell, KV head) =
// cell * kKvHeads + head of kv_bytes(format) bytes: f16 values (kF16), E4M3 (kF8) or NVFP4 (kF4: codes then scales,
// kv_quant.cuh). The attention kernels convert rows to f16 (exact for all three).
enum KvFmt : int { kF16 = 0, kF8 = 1, kF4 = 2 };
template <int F>
constexpr int kv_bytes() {
  return F == kF16 ? 2 * M::kHeadDim : F == kF8 ? M::kHeadDim : M::kHeadDim / 2 + M::kHeadDim / 16;
}
template <int F, class P>
__device__ __forceinline__ P* kv_at(P* plane, int64_t cell, int head) {
  return plane + (cell * M::kKvHeads + head) * kv_bytes<F>();
}
// Dims d0 .. d0 + 7 (d0 % 8 == 0) of a row as 8 f16.
template <int F>
__device__ __forceinline__ uint4 kv_load8(const uint8_t* row, int d0) {
  if constexpr (F == kF16) return *reinterpret_cast<const uint4*>(row + 2 * d0);
  else if constexpr (F == kF8) return fp8x8_to_f16(*reinterpret_cast<const uint2*>(row + d0));
  else return load8_fp4_h<M>(row, d0);
}
// kv_load8 in two halves: the stored bytes, and their f16 values (kF4: codes in x, the scale in y).
template <int F>
using KvRaw = std::conditional_t<F == kF16, uint4, uint2>;
template <int F>
__device__ __forceinline__ KvRaw<F> kv_raw8(const uint8_t* row, int d0) {
  if constexpr (F == kF16) return *reinterpret_cast<const uint4*>(row + 2 * d0);
  else if constexpr (F == kF8) return *reinterpret_cast<const uint2*>(row + d0);
  else return make_uint2(*reinterpret_cast<const uint32_t*>(row + d0 / 2), row[M::kHeadDim / 2 + d0 / 16]);
}
template <int F>
__device__ __forceinline__ uint4 kv_f16(KvRaw<F> w) {
  if constexpr (F == kF16) return w;
  else if constexpr (F == kF8) return fp8x8_to_f16(w);
  else return fp4x8_to_f16(w.x, w.y);
}
// Dim d of a row (thread d of the row's kHeadDim threads; kF4 quantizes over 16 adjacent lanes).
template <int F>
__device__ __forceinline__ void kv_put(uint8_t* row, float x, int d) {
  if constexpr (F == kF16) reinterpret_cast<__half*>(row)[d] = __float2half_rn(x);
  else if constexpr (F == kF8) row[d] = to_kv<uint8_t>(x);
  else store_fp4<M>(row, x, d);
}

// Block per (row t, KV head), kHeadDim threads.
template <int KF, int VF, typename E>
__global__ void kv_store_kernel(const float* k, const E* v, int ldv, const __grid_constant__ Rows R, uint8_t* kc,
                                uint8_t* vc) {
  pdl_trigger();
  pdl_wait();
  constexpr int D = M::kHeadDim;
  const int t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
  const RowAt ra = row_at(R, t);
  const int64_t cell = pcell(ra.pt, ra.p);
  kv_put<KF>(kv_at<KF>(kc, cell, h), k[(int64_t(t) * M::kKvHeads + h) * D + d], d);
  kv_put<VF>(kv_at<VF>(vc, cell, h), float(v[int64_t(t) * ldv + h * D + d]), d);
}

// The indexer's keys (IdxType): raw keys as F32, BF16 or E4M3 (RF), pooled keys F32 (IdxType::F32) or BF16 (PF).
template <int RF>
__device__ __forceinline__ void raw_put(void* raw, int64_t i, float x) {
  if constexpr (RF == int(IdxType::F32)) static_cast<float*>(raw)[i] = x;
  else if constexpr (RF == int(IdxType::BF16)) static_cast<bf16*>(raw)[i] = __float2bfloat16_rn(x);
  else static_cast<uint8_t*>(raw)[i] = to_kv<uint8_t>(x);
}
template <int RF>
__device__ __forceinline__ float raw_get(const void* raw, int64_t i) {
  if constexpr (RF == int(IdxType::F32)) return static_cast<const float*>(raw)[i];
  else if constexpr (RF == int(IdxType::BF16)) return __bfloat162float(static_cast<const bf16*>(raw)[i]);
  else return from_kv(static_cast<const uint8_t*>(raw)[i]);
}
template <int PF>
__device__ __forceinline__ void pooled_put(void* p, int64_t i, float x) {
  if constexpr (PF == int(IdxType::F32)) static_cast<float*>(p)[i] = x;
  else static_cast<bf16*>(p)[i] = __float2bfloat16_rn(x);
}
// Elements i .. i + 3 (i a multiple of 4).
template <int PF>
__device__ __forceinline__ float4 pooled4(const void* p, int64_t i) {
  if constexpr (PF == int(IdxType::F32)) {
    return *reinterpret_cast<const float4*>(static_cast<const float*>(p) + i);
  } else {
    const uint2 u = *reinterpret_cast<const uint2*>(static_cast<const bf16*>(p) + i);
    const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
    const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
    return make_float4(a.x, a.y, b.x, b.y);
  }
}

template <int RF>
__global__ void idx_raw_kernel(const float* k, int T, const __grid_constant__ Rows R, void* raw) {
  pdl_trigger();
  pdl_wait();
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= int64_t(T) * M::kIdxDim) return;
  const RowAt ra = row_at(R, int(i / M::kIdxDim));
  raw_put<RF>(raw, pcell(ra.pt, ra.p) * M::kIdxDim + i % M::kIdxDim, k[i]);
}

// Block per (possibly new group, lane) (k / 4 + 1 blocks a lane: those past the complete ones return), kIdxDim
// threads.
template <int RF, int PF>
__global__ void idx_pool_kernel(const void* raw, const __grid_constant__ Rows R, const float* w, float eps,
                                void* pooled) {
  pdl_trigger();
  pdl_wait();
  __shared__ float xs[M::kIdxDim];
  const Rows& D = R.dev ? *R.dev : R;
  const int z = blockIdx.y, pos0 = *D.pos[z], g = pos0 / M::kGroup + blockIdx.x, d = threadIdx.x;
  const int* pt = D.pt[z];
  const Mrope& mr = D.mr[z];
  if (g >= (pos0 + D.k[z]) / M::kGroup) return;
  const int64_t r = pcell(pt, g * M::kGroup) * M::kIdxDim + d;  // (a group's cells are consecutive)
  float s = 0.f;
#pragma unroll
  for (int i = 0; i < M::kGroup; i++) s += raw_get<RF>(raw, r + i * M::kIdxDim);
  const float m = s / M::kGroup;
  const float inv = rsqrtf(block_sum(m * m) / M::kIdxDim + eps);
  xs[d] = m * inv * w[d];
  __syncthreads();
  pooled_put<PF>(pooled, pgroup(pt, g) * M::kIdxDim + d, rope_at(xs, d, g * M::kGroup, mr));
}

__device__ __forceinline__ uint32_t order_key(float s) {
  if (!(s == s)) return 0u;
  const uint32_t b = __float_as_uint(s + 0.f);
  return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

constexpr int kSelThreads = 256;

// Exclusive scan of one int per thread over the block (kSelThreads); returns this thread's prefix, *total the sum.
__device__ int block_scan(int v, int* total) {
  __shared__ int sc[kSelThreads];
  __syncthreads();
  sc[threadIdx.x] = v;
  __syncthreads();
  for (int o = 1; o < kSelThreads; o <<= 1) {
    const int add = threadIdx.x >= o ? sc[threadIdx.x - o] : 0;
    __syncthreads();
    sc[threadIdx.x] += add;
    __syncthreads();
  }
  *total = sc[kSelThreads - 1];
  return sc[threadIdx.x] - v;
}

// Block per token (row t0 + blockIdx.x of the call), kSelThreads threads. ws: a row of `stride` floats per block.
// Grid (groups / 64, T): warp w of a CTA scores groups 64 x + 8 w .. + 7 of token t (those it has complete):
// order_key(sum_h relu(q[t][h] . pooled[g]) / sqrt(D)) -> keys row t (ws + t * stride).
template <int PF, bool Strided = false>
__global__ void __launch_bounds__(256) qsa_score_kernel(const float* q, const void* pooled, int t0,
                                                        const __grid_constant__ Rows R, float* ws, int64_t stride) {
  pdl_trigger();
  pdl_wait();
  constexpr int D = M::kIdxDim;
  const int t = t0 + blockIdx.y;
  const RowAt ra = row_at(R, t);
  const int p = ra.p, n = (p + 1) / M::kGroup;
  const int* pt = ra.pt;
  if (n <= M::kSelGroups) return;  // (all selected: no scores needed)
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32, g0 = blockIdx.x * 64 + warp * 8;
  if (g0 >= n) return;
  float4 qv[M::kIdxHeads];
#pragma unroll
  for (int h = 0; h < M::kIdxHeads; h++) qv[h] = *reinterpret_cast<const float4*>(q + (int64_t(t) * M::kIdxHeads + h) * D + lane * 4);
  uint32_t* keys = reinterpret_cast<uint32_t*>(ws + int64_t(blockIdx.y) * stride);
  // Graph launches know the pool size, but the live length is per row.
  // A bounded grid must still cover every complete group of longer rows.
  for (int base = g0; base < n; base += int(gridDim.x) * 64) {
#pragma unroll 2
    for (int g = base; g < min(n, base + 8); g++) {
      const float4 k4 = pooled4<PF>(pooled, pgroup(pt, g) * D + lane * 4);
      float score = 0.f;
#pragma unroll
      for (int h = 0; h < M::kIdxHeads; h++) {
        const float dd = warp_sum(k4.x * qv[h].x + k4.y * qv[h].y + k4.z * qv[h].z + k4.w * qv[h].w);
        score += fmaxf(dd, 0.f);
      }
      if (lane == 0) keys[g] = order_key(score / sqrtf(float(D)));
    }
    if constexpr (!Strided) break;
  }
}

// Many tokens: the scores as a tiled fp32 GEMM (as linear_kernel) of the rows (token, head) = q [T][4][128] against
// the pooled keys [g][128]: tiles of 32 tokens x 4 heads by 64 groups; a thread's 8 rows are 2 tokens' 4 heads, so
// it sums the heads' relu itself. Keys of row t0 + i go to ws + i * stride (groups the token has complete only).
template <int PF>
__global__ void __launch_bounds__(256) qsa_score_many_kernel(const float* q, const void* pooled, int t0, int T,
                                                             const int* posp, float* ws, int64_t stride,
                                                             const int* pt) {
  pdl_trigger();
  pdl_wait();
  constexpr int D = M::kIdxDim, H = M::kIdxHeads;
  static_assert(H == 4, "qsa_score_many_kernel: a thread's 8 rows are 2 tokens x 4 heads");
  __shared__ __align__(16) float xs[2][kLinBK][kLinBM + 4];
  __shared__ __align__(16) float ks[2][kLinBK][kLinBN + 4];
  const int pos0 = *posp;
  const int g0 = blockIdx.x * kLinBN, r0 = blockIdx.y * kLinBM;  // r0: row (token t0 + r / 4, head r % 4)
  const int nmax = (pos0 + t0 + min(T, (r0 + kLinBM) / H) - 1 + 1) / M::kGroup;  // the tile's last token's groups
  if (g0 >= nmax || nmax <= M::kSelGroups) return;  // (no group of the tile's tokens past their selections)
  const int tx = threadIdx.x % 16, ty = threadIdx.x / 16;
  const int lr = threadIdx.x / 4, lc = (threadIdx.x % 4) * 4;
  const int R = T * H;
  const float* xp0 = q + int64_t(t0 * H + min(r0 + lr, R - 1)) * D + lc;
  const float* xp1 = q + int64_t(t0 * H + min(r0 + lr + 64, R - 1)) * D + lc;
  const int64_t kp = pgroup(pt, min(g0 + lr, nmax - 1)) * D + lc;
  float4 ra = *reinterpret_cast<const float4*>(xp0), rb = *reinterpret_cast<const float4*>(xp1);
  float4 rw = pooled4<PF>(pooled, kp);
  auto store = [&](int buf) {
    xs[buf][lc + 0][lr] = ra.x, xs[buf][lc + 1][lr] = ra.y, xs[buf][lc + 2][lr] = ra.z, xs[buf][lc + 3][lr] = ra.w;
    xs[buf][lc + 0][lr + 64] = rb.x, xs[buf][lc + 1][lr + 64] = rb.y;
    xs[buf][lc + 2][lr + 64] = rb.z, xs[buf][lc + 3][lr + 64] = rb.w;
    ks[buf][lc + 0][lr] = rw.x, ks[buf][lc + 1][lr] = rw.y, ks[buf][lc + 2][lr] = rw.z, ks[buf][lc + 3][lr] = rw.w;
  };
  store(0);
  __syncthreads();
  float acc[8][4] = {};
  constexpr int steps = D / kLinBK;
#pragma unroll 1
  for (int st = 0; st < steps; st++) {
    const int buf = st % 2;
    if (st + 1 < steps) {
      const int k = (st + 1) * kLinBK;
      ra = *reinterpret_cast<const float4*>(xp0 + k);
      rb = *reinterpret_cast<const float4*>(xp1 + k);
      rw = pooled4<PF>(pooled, kp + k);
    }
#pragma unroll
    for (int c = 0; c < kLinBK; c++) {
      const float4 a0 = *reinterpret_cast<const float4*>(&xs[buf][c][ty * 8]);
      const float4 a1 = *reinterpret_cast<const float4*>(&xs[buf][c][ty * 8 + 4]);
      const float4 b = *reinterpret_cast<const float4*>(&ks[buf][c][tx * 4]);
      const float a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w}, bb[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
      for (int i = 0; i < 8; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] = fmaf(a[i], bb[j], acc[i][j]);
    }
    if (st + 1 < steps) store(buf ^ 1);
    __syncthreads();
  }
  const float inv = 1.f / sqrtf(float(D));
#pragma unroll
  for (int u = 0; u < 2; u++) {
    const int tl = (r0 + ty * 8) / H + u;  // token t0 + tl
    if (tl >= T) break;
    const int n = (pos0 + t0 + tl + 1) / M::kGroup;
    if (n <= M::kSelGroups) continue;
    uint32_t* keys = reinterpret_cast<uint32_t*>(ws + int64_t(tl) * stride);
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const int g = g0 + tx * 4 + j;
      if (g >= n) continue;
      float sc = 0.f;
#pragma unroll
      for (int h = 0; h < H; h++) sc += fmaxf(acc[4 * u + h][j], 0.f);
      keys[g] = order_key(sc * inv);
    }
  }
}

// Few tokens: the scores (order keys) of the groups computed by many CTAs first (qsa_score_kernel, keys true).
template <int PF>
__global__ void __launch_bounds__(kSelThreads) qsa_select_kernel(const float* q, const void* pooled, int t0,
                                                                 const __grid_constant__ Rows R, int32_t* sel,
                                                                 int32_t* nsel, float* ws, int64_t stride,
                                                                 bool keys_in) {
  pdl_trigger();
  pdl_wait();
  constexpr int S = M::kSelGroups, D = M::kIdxDim;
  const int t = t0 + blockIdx.x;
  const RowAt ra = row_at(R, t);
  const int p = ra.p, n = (p + 1) / M::kGroup;
  const int* pt = ra.pt;
  int32_t* out = sel + int64_t(t) * S;
  if (n <= S) {
    for (int g = threadIdx.x; g < n; g += kSelThreads) out[g] = g;
    if (threadIdx.x == 0) nsel[t] = n;
    return;
  }
  __shared__ float qs[M::kIdxHeads * D];
  if (!keys_in)
    for (int i = threadIdx.x; i < M::kIdxHeads * D; i += kSelThreads) qs[i] = q[int64_t(t) * M::kIdxHeads * D + i];
  __syncthreads();
  uint32_t* keys = reinterpret_cast<uint32_t*>(ws + int64_t(blockIdx.x) * stride);
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  for (int g = keys_in ? n : warp; g < n; g += kSelThreads / 32) {
    const float4 k4 = pooled4<PF>(pooled, pgroup(pt, g) * D + lane * 4);
    float score = 0.f;
#pragma unroll
    for (int h = 0; h < M::kIdxHeads; h++) {
      const float* qh = qs + h * D + lane * 4;
      const float dd = warp_sum(k4.x * qh[0] + k4.y * qh[1] + k4.z * qh[2] + k4.w * qh[3]);
      score += fmaxf(dd, 0.f);
    }
    if (lane == 0) keys[g] = order_key(score / sqrtf(float(D)));
  }
  __syncthreads();
  // Radix select of the S-th largest key.
  __shared__ int hist[256];
  __shared__ uint32_t s_prefix;
  __shared__ int s_remaining;
  uint32_t prefix = 0, mask = 0;
  int remaining = S;
  for (int shift = 24; shift >= 0; shift -= 8) {
    for (int i = threadIdx.x; i < 256; i += kSelThreads) hist[i] = 0;
    __syncthreads();
    for (int g = threadIdx.x; g < n; g += kSelThreads) {
      const uint32_t key = keys[g];
      if ((key & mask) == prefix) atomicAdd(&hist[(key >> shift) & 255], 1);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      int cum = 0, d = 255;
      for (; d > 0; d--) {
        if (cum + hist[d] >= remaining) break;
        cum += hist[d];
      }
      s_prefix = prefix | (uint32_t(d) << shift);
      s_remaining = remaining - cum;
    }
    __syncthreads();
    prefix = s_prefix, remaining = s_remaining;
    mask |= 255u << shift;
  }
  // The keys above the threshold, and the first `remaining` (by index) equal to it, in index order.
  const int per = (n + kSelThreads - 1) / kSelThreads, g0 = threadIdx.x * per, g1 = min(n, g0 + per);
  int eq = 0;
  for (int g = g0; g < g1; g++) eq += keys[g] == prefix;
  int tot;
  int eq_rank = block_scan(eq, &tot);
  int cnt = 0;
  for (int g = g0, r = eq_rank; g < g1; g++) {
    const uint32_t key = keys[g];
    if (key > prefix || (key == prefix && r++ < remaining)) cnt++;
  }
  int at = block_scan(cnt, &tot);
  for (int g = g0, r = eq_rank; g < g1; g++) {
    const uint32_t key = keys[g];
    if (key > prefix || (key == prefix && r++ < remaining)) out[at++] = g;
  }
  if (threadIdx.x == 0) nsel[t] = tot;
}

// The indexer of the bulk path: the same scores with q and the pooled keys in BF16 on tensor cores, kept as fp16 codes
// (scores are >= 0: the codes order as the scores do), and the 512 best by those.
constexpr int kScT = 64, kScG = 128, kScRow = M::kIdxDim + 8;  // a tile's tokens and groups; a group's row in halves

__device__ __forceinline__ uint32_t bf16_pair(float a, float b) {
  const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&v);
}

// CTA (groups x, tokens y): warp w holds the q of 4 tokens x 4 heads in registers and scores the tile's 128 groups. Row r
// of its m16 tiles: token r % 4, head r / 4. Codes of token t0 + i to keys + i * stride (a multiple of kScG).
template <int PF>
__global__ void __launch_bounds__(kScT * 8, 2) bulk_score_kernel(const float* q, const void* pooled, int t0, int T,
                                                                 const int* posp, uint16_t* keys, int64_t stride,
                                                                 const int* pt) {
  pdl_trigger();
  pdl_wait();
  constexpr int D = M::kIdxDim, H = M::kIdxHeads;
  static_assert(D == 128 && H == 4, "bulk_score_kernel: 4 heads of 128 dims");
  __shared__ __align__(16) __half ks[kScG][kScRow];
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, g = lane / 4, t = lane % 4;
  const int g0 = blockIdx.x * kScG, tb = blockIdx.y * kScT;
  const int nmax = (*posp + t0 + min(T, tb + kScT)) / M::kGroup;  // the tile's last token's groups
  if (g0 >= nmax || nmax <= M::kSelGroups) return;
#pragma unroll 2
  for (int i = tid; i < kScG * (D / 8); i += kScT * 8) {
    const int r = i / (D / 8), at = i % (D / 8) * 8;
    if (g0 + r >= nmax) break;  // (their codes: whatever the row held)
    const int64_t k = pgroup(pt, g0 + r) * D + at;
    uint4 v;
    if constexpr (PF == int(IdxType::F32)) {
      const float4 a = pooled4<PF>(pooled, k), b = pooled4<PF>(pooled, k + 4);
      v = make_uint4(bf16_pair(a.x, a.y), bf16_pair(a.z, a.w), bf16_pair(b.x, b.y), bf16_pair(b.z, b.w));
    } else {
      v = *reinterpret_cast<const uint4*>(static_cast<const bf16*>(pooled) + k);
    }
    *reinterpret_cast<uint4*>(&ks[r][at]) = v;
  }
  const int tl = tb + warp * 4 + g % 4;  // rows g and g + 8: heads g / 4 and g / 4 + 2 of token t0 + tl
  uint32_t a[D / 16][4];
  {
    const float* qr = q + (int64_t(t0 + min(tl, T - 1)) * H + g / 4) * D + 2 * t;
#pragma unroll
    for (int kk = 0; kk < D / 16; kk++)
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const float2 v = *reinterpret_cast<const float2*>(qr + i % 2 * 2 * D + 16 * kk + i / 2 * 8);
        a[kk][i] = bf16_pair(v.x, v.y);
      }
  }
  __syncthreads();
  const uint32_t kbase = uint32_t(__cvta_generic_to_shared(ks));
  uint16_t* out = keys + int64_t(tl) * stride + g0;
  const float inv = rsqrtf(float(D));
#pragma unroll 1
  for (int nt = 0; nt < kScG / 16; nt++) {
    float acc[2][4] = {};
#pragma unroll
    for (int kk = 0; kk < D / 16; kk++) {
      uint32_t b[4];  // (matrix i: groups 8 (i / 2) .., dims 8 (i % 2) ..)
      ldsm_x4(b, kbase + uint32_t(((nt * 16 + lane / 16 * 8 + lane % 8) * kScRow + kk * 16 + lane / 8 % 2 * 8) * 2));
      mma_bf16_16816(acc[0], a[kk], b);
      mma_bf16_16816(acc[1], a[kk], b + 2);
    }
    float s[2][2];
#pragma unroll
    for (int i = 0; i < 2; i++)
#pragma unroll
      for (int j = 0; j < 2; j++) {
        s[i][j] = fmaxf(acc[i][j], 0.f) + fmaxf(acc[i][2 + j], 0.f);
        s[i][j] += __shfl_xor_sync(0xffffffffu, s[i][j], 16);
      }
    if (tl >= T) continue;
    const int i = lane / 16;  // (lanes 0-15 and 16-31 hold the same tokens: one n8 tile each)
    const __half2 h = __floats2half2_rn(fminf(s[i][0] * inv, 65504.f), fminf(s[i][1] * inv, 65504.f));
    *reinterpret_cast<uint32_t*>(out + nt * 16 + i * 8 + 2 * t) = *reinterpret_cast<const uint32_t*>(&h);
  }
}

// Block per token: its 512 largest codes (ties at the last place: the lower groups), ascending. Two histogram passes
// (11 and 4 bits), one to count, one to write; a thread reads 8 codes at a time.
__global__ void __launch_bounds__(kSelThreads) bulk_select_kernel(const uint16_t* keys, int64_t stride, int t0,
                                                                  const int* posp, int32_t* sel, int32_t* nsel) {
  pdl_trigger();
  pdl_wait();
  constexpr int S = M::kSelGroups, kLow = 4, kBins = 1 << (15 - kLow), kPer = kBins / 64;
  const int tid = threadIdx.x, t = t0 + blockIdx.x, n = (*posp + t + 1) / M::kGroup;
  int32_t* out = sel + int64_t(t) * S;
  if (n <= S) {
    for (int g = tid; g < n; g += kSelThreads) out[g] = g;
    if (tid == 0) nsel[t] = n;
    return;
  }
  __shared__ int hist[kBins], part[64], s_at, s_rem;
#pragma unroll
  for (int i = tid; i < kBins; i += kSelThreads) hist[i] = 0;
  __syncthreads();
  const uint4* kv = reinterpret_cast<const uint4*>(keys + int64_t(blockIdx.x) * stride);
  const int nv = (n + 7) / 8;
  // f(code, group) over the 8 codes of vector i
  auto each = [&](int i, auto f) {
    const uint4 v = kv[i];
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int j = 0; j < 8; j++) {
      const int g = i * 8 + j;
      if (g < n) f((w[j / 2] >> (16 * (j % 2))) & 0xffffu, g);
    }
  };
  for (int i = tid; i < nv; i += kSelThreads) each(i, [&](uint32_t c, int) { atomicAdd(&hist[c >> kLow], 1); });
  __syncthreads();
  if (tid < 64) {
    int sum = 0;
    for (int i = 0; i < kPer; i++) sum += hist[tid * kPer + i];
    part[tid] = sum;
  }
  __syncthreads();
  if (tid == 0) {
    int rem = S, d = 63;
    for (; d > 0 && part[d] < rem; d--) rem -= part[d];
    int b = d * kPer + kPer - 1;
    for (; b > d * kPer && hist[b] < rem; b--) rem -= hist[b];
    s_at = b, s_rem = rem;
  }
  __syncthreads();
  const uint32_t top = s_at;
  __syncthreads();
  if (tid < (1 << kLow)) hist[tid] = 0;
  __syncthreads();
  for (int i = tid; i < nv; i += kSelThreads)
    each(i, [&](uint32_t c, int) {
      if (c >> kLow == top) atomicAdd(&hist[c & ((1 << kLow) - 1)], 1);
    });
  __syncthreads();
  if (tid == 0) {
    int rem = s_rem, d = (1 << kLow) - 1;
    for (; d > 0 && hist[d] < rem; d--) rem -= hist[d];
    s_at = int(top << kLow) | d, s_rem = rem;
  }
  __syncthreads();
  // The codes above the threshold, and the first s_rem (by index) equal to it, in index order.
  const uint32_t th = s_at;
  const int rem = s_rem, per = (nv + kSelThreads - 1) / kSelThreads, i0 = min(nv, tid * per), i1 = min(nv, i0 + per);
  int gt = 0, eq = 0, tot;
  for (int i = i0; i < i1; i++) each(i, [&](uint32_t c, int) { gt += c > th, eq += c == th; });
  int r = block_scan(eq, &tot);
  int at = block_scan(gt, &tot) + min(r, rem);
  if (gt || (eq && r < rem))
    for (int i = i0; i < i1; i++)
      each(i, [&](uint32_t c, int g) {
        if (c > th || (c == th && r++ < rem)) out[at++] = g;
      });
  if (tid == 0) nsel[t] = S;
}

// Few tokens (up to kAttnSplitMax, and every verify): a token's cells (the selected groups' cells, then the incomplete
// group's) in kAttnSplits blocks a KV head, on FP16 tensor cores. Partials (m, l, acc[256]) per (token, head, split),
// then qsa_attn_combine_kernel. The cells in order are cut every kStepCells, whatever their number, so rows that see
// same cells share them: with every group selected (kAll) a block takes up to kStepRows rows of a sequence, a warp a
// row, and reads K and V once for all of them, each row leaving out the cells past its own. With selections a block
// takes one row (warp 0; the others load). Block (row group, KV head, split): tiles of kStepTile cells; a warp has its row's 8 query heads:
// scores K q, softmax over the tiles so far, sums V^T p.
constexpr int kAttnSplits = 32;
constexpr int kAttnSplitMax = 16;  // tokens up to which qsa_attention splits
constexpr int kStepRows = 8, kStepTile = 16, kStepCells = 64, kStepRow = M::kHeadDim + 8;

// Four 8 x 8 blocks of f16 with rows (lane % 8) at the lane's address, transposed.
__device__ __forceinline__ void ldmatrix_x4t(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}

// A tile of kStepTile cells for a warp's 8 query heads: sc, the scores of cells g and g + 8 (in0, in1: the row sees them)
// by heads 2 c and 2 c + 1; the running maximum and sum of the softmax; acc (dims 16 j + g and + 8, the same heads) +=
// V^T p. ps: the warp's scratch; va: the lane's V address for ldmatrix (matrix lane / 8 is dims 0-7 or 8-15 of cells
// 0-7 or 8-15).
template <int D>
__device__ __forceinline__ void step_softmax_sum(const float (&sc)[4], float scale, bool in0, bool in1, float (&m)[2],
                                                 float (&l)[2], __half (&ps)[8][kStepTile], uint32_t va,
                                                 float (&acc)[D / 16][4]) {
  const int lane = threadIdx.x % 32, g = lane / 4, c = lane % 4;
  float corr[2];
#pragma unroll
  for (int b = 0; b < 2; b++) {
    const float s0 = in0 ? sc[b] * scale : -INFINITY, s1 = in1 ? sc[2 + b] * scale : -INFINITY;
    float mx = fmaxf(s0, s1);
#pragma unroll
    for (int o = 4; o < 32; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    const float mn = fmaxf(m[b], mx), ms = mn == -INFINITY ? 0.f : mn;
    corr[b] = expf(m[b] - ms);
    const float p0 = expf(s0 - ms), p1 = expf(s1 - ms);
    float sum = p0 + p1;
#pragma unroll
    for (int o = 4; o < 32; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    l[b] = l[b] * corr[b] + sum;
    m[b] = mn;
    ps[2 * c + b][g] = __float2half_rn(p0), ps[2 * c + b][g + 8] = __float2half_rn(p1);
  }
  __syncwarp();
  const uint32_t pb[2] = {*reinterpret_cast<const uint32_t*>(&ps[g][2 * c]),
                          *reinterpret_cast<const uint32_t*>(&ps[g][8 + 2 * c])};
#pragma unroll
  for (int j = 0; j < D / 16; j++) {
    uint32_t a[4];
    ldmatrix_x4t(a, va + 32 * j);
    acc[j][0] *= corr[0], acc[j][1] *= corr[1], acc[j][2] *= corr[0], acc[j][3] *= corr[1];
    mma_f16_16816(acc[j], a, pb);
  }
  __syncwarp();
}

template <int KF, int VF, bool kAll>
__global__ void __launch_bounds__(256) qsa_attn_steps_kernel(const float* q, const uint8_t* kc,
                                                                        const uint8_t* vc, const int32_t* sel,
                                                                        const int32_t* nsel,
                                                                        const __grid_constant__ Rows R, float* part) {
  pdl_trigger();
  pdl_wait();
  constexpr int D = M::kHeadDim, rep = M::kHeads / M::kKvHeads, G = M::kGroup, kThreads = 256;
  static_assert(D == 256 && rep == 8);
  __shared__ __align__(16) __half ks[kStepTile][kStepRow], vs[kStepTile][kStepRow];
  __shared__ __align__(16) __half ps[kStepRows][rep][kStepTile];
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, g = lane / 4, c = lane % 4;
  const int kvh = blockIdx.y, sp = blockIdx.z;
  const Rows& RD = R.dev ? *R.dev : R;
  int t, rows = 1;
  if constexpr (kAll) {
    const int z = blockIdx.x % RD.n, at = blockIdx.x / RD.n * kStepRows;
    t = RD.r0[z] + at, rows = min(RD.k[z] - at, kStepRows);
    if (rows <= 0) return;
  } else {
    t = blockIdx.x;
  }
  const RowAt ra = row_at(R, t);  // (the positions change between steps)
  const int* pt = ra.pt;
  const int n = (ra.p + 1) / G, nsc = kAll ? 0 : nsel[t] * G;
  const int32_t* st = kAll ? nullptr : sel + int64_t(t) * M::kSelGroups;
  const int cells = kAll ? ra.p + rows : nsc + (ra.p + 1 - n * G);  // the block's; the warp's row: `mine`
  const int mine = kAll ? ra.p + 1 + warp : cells;
  const bool live = warp < rows;
  auto physical = [&](int i) { return pcell(pt, kAll ? i : (i < nsc ? st[i / G] * G + i % G : n * G + (i - nsc))); };
  t += warp;

  // The k positions of the products are a permutation of the dims (q . k does not depend on the order): lane (g, c)
  // has the dims 64 c + 4 kk .. + 3 of step kk, 64 contiguous ones in all.
  uint32_t qb[D / 16][2];
  if (live) {
    const float4* qh = reinterpret_cast<const float4*>(q + (int64_t(t) * M::kHeads + kvh * rep + g) * D + 64 * c);
#pragma unroll
    for (int kk = 0; kk < D / 16; kk++) {
      const float4 x = qh[kk];
      qb[kk][0] = pack_f16(x.x, x.y), qb[kk][1] = pack_f16(x.z, x.w);
    }
  }
  const float scale = rsqrtf(float(D));
  float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};  // (of heads 2 c and 2 c + 1)
  float acc[D / 16][4];
#pragma unroll
  for (int j = 0; j < D / 16; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
  const uint32_t va = uint32_t(__cvta_generic_to_shared(vs)) +
                      uint32_t(((lane % 8 + 8 * (lane / 16)) * kStepRow + 8 * (lane / 8 % 2)) * 2);
  const int end = sp == kAttnSplits - 1 ? cells : min(cells, (sp + 1) * kStepCells);
  constexpr int kLoads = kStepTile * (D / 8) / kThreads, kTiles = kStepCells / kStepTile;
  static_assert(kLoads == 2);
  KvRaw<KF> kr[kTiles][kLoads];
  KvRaw<VF> vr[kTiles][kLoads];
#pragma unroll 1
  for (int i0 = sp * kStepCells; i0 < end; i0 += kStepTile) {
    if (i0 % kStepCells == 0) {  // (the split's cells, all loads on their way at once)
#pragma unroll
      for (int u = 0; u < kTiles; u++)
#pragma unroll
        for (int j = 0; j < kLoads; j++) {
          const int i = i0 + u * kStepTile + j * 8 + warp;
          if (i < end) {
            const int64_t pc = physical(i);
            kr[u][j] = kv_raw8<KF>(kv_at<KF>(kc, pc, kvh), lane * 8);
            vr[u][j] = kv_raw8<VF>(kv_at<VF>(vc, pc, kvh), lane * 8);
          } else {
            kr[u][j] = {}, vr[u][j] = {};
          }
        }
    }
    __syncthreads();  // (the tile before is read)
#pragma unroll
    for (int j = 0; j < kLoads; j++) {
      *reinterpret_cast<uint4*>(&ks[j * 8 + warp][lane * 8]) = kv_f16<KF>(kr[0][j]);
      *reinterpret_cast<uint4*>(&vs[j * 8 + warp][lane * 8]) = kv_f16<VF>(vr[0][j]);
#pragma unroll
      for (int u = 1; u < kTiles; u++) kr[u - 1][j] = kr[u][j], vr[u - 1][j] = vr[u][j];  // (no index: a stack)
    }
    __syncthreads();
    if (!live) continue;
    float sc[4] = {0.f, 0.f, 0.f, 0.f};  // cells g and g + 8 by heads 2 c and 2 c + 1
#pragma unroll
    for (int kk = 0; kk < D / 16; kk += 2) {
      const uint4 u = *reinterpret_cast<const uint4*>(&ks[g][64 * c + 4 * kk]);
      const uint4 v = *reinterpret_cast<const uint4*>(&ks[g + 8][64 * c + 4 * kk]);
      const uint32_t a0[4] = {u.x, v.x, u.y, v.y}, a1[4] = {u.z, v.z, u.w, v.w};
      mma_f16_16816(sc, a0, qb[kk]);
      mma_f16_16816(sc, a1, qb[kk + 1]);
    }
    step_softmax_sum<D>(sc, scale, i0 + g < mine, i0 + g + 8 < mine, m, l, ps[warp], va, acc);
  }
  if (!live) return;
#pragma unroll
  for (int b = 0; b < 2; b++) {
    float* pp = part + ((int64_t(t) * M::kHeads + kvh * rep + 2 * c + b) * kAttnSplits + sp) * (D + 2);
    if (g == 0) pp[0] = m[b], pp[1] = l[b];
    if (sp * kStepCells >= cells) continue;  // (qsa_attn_combine reads no sums of these)
#pragma unroll
    for (int j = 0; j < D / 16; j++) pp[2 + 16 * j + g] = acc[j][b], pp[2 + 16 * j + g + 8] = acc[j][2 + b];
  }
}

// Many tokens (qsa_attn_pair_kernel): tensor cores (mma m16n8k16 f16, fp32 accumulation), tiles of 32 cells, V tiles
// double-buffered in shared memory by cp.async.
constexpr int kMmaTile = 32;
constexpr int kMmaRow = M::kHeadDim + 8;  // V rows in halves (528 B: ldmatrix conflict-free)
constexpr int kMmaSmem = 2 * kMmaTile * kMmaRow * 2;

// Exclusive scan of one int per thread over a block of 128 threads; *total the sum.
__device__ __forceinline__ int scan128(int v, int* total) {
  __shared__ int sw[4];
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  int x = v;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int y = __shfl_up_sync(0xffffffffu, x, o);
    if (lane >= o) x += y;
  }
  __syncthreads();
  if (lane == 31) sw[warp] = x;
  __syncthreads();
  int base = 0;
  for (int w = 0; w < warp; w++) base += sw[w];
  *total = sw[0] + sw[1] + sw[2] + sw[3];
  return base + x - v;
}

constexpr int kPairMax = 2 * M::kSelGroups + 1;  // union entries (groups)

// The union of two tokens' sorted selections (sa, sb) and a's incomplete group na, in ug (kPairMax, shared memory), as
// group << 2 | (selected by a) | (selected by b) << 1; returns its groups. A block of 128 threads; s_nu: shared.
__device__ __forceinline__ int pair_union(const int32_t* sa, int la, const int32_t* sb, int lb, int na, int32_t* ug,
                                          int32_t* s_nu) {
  // The union of the sorted selections: each element's place = its index + the other list's elements below it - the
  // common ones counted twice.
  auto lower = [](const int32_t* s, int n, int x) {
    int lo = 0, hi = n;
    while (lo < hi) {
      const int mid = (lo + hi) / 2;
      if (s[mid] < x) lo = mid + 1; else hi = mid;
    }
    return lo;
  };
  int common;
  {
    const int per = (la + 127) / 128, i0 = min(la, threadIdx.x * per), i1 = min(la, i0 + per);
    int dup = 0;
    for (int i = i0; i < i1; i++) {
      const int r = lower(sb, lb, sa[i]);
      dup += r < lb && sb[r] == sa[i];
    }
    int before = scan128(dup, &common);
    for (int i = i0; i < i1; i++) {
      const int x = sa[i], r = lower(sb, lb, x);
      const bool d = r < lb && sb[r] == x;
      ug[i + r - before] = x << 2 | 1 | (d ? 2 : 0);
      before += d;
    }
  }
  {
    const int per = (lb + 127) / 128, j0 = min(lb, threadIdx.x * per), j1 = min(lb, j0 + per);
    int dup = 0;
    for (int j = j0; j < j1; j++) {
      const int r = lower(sa, la, sb[j]);
      dup += r < la && sa[r] == sb[j];
    }
    int tot;
    int before = scan128(dup, &tot);
    for (int j = j0; j < j1; j++) {
      const int y = sb[j], r = lower(sa, la, y);
      const bool d = r < la && sa[r] == y;
      if (!d) ug[j + r - before] = y << 2 | 2;
      before += d;
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    int nu = la + lb - common;
    if (nu == 0 || (ug[nu - 1] >> 2) != na) ug[nu++] = na << 2;  // the incomplete group (b's may be a's last)
    *s_nu = nu;
  }
  __syncthreads();
  return *s_nu;
}

// Which tokens of the pair (at positions pa, pa + 1) take union cell ci (bits 0 and 1), and its position c.
__device__ __forceinline__ int pair_member(const int32_t* ug, int nuc, int pa, int na, int nb, int ci, int& c) {
  constexpr int G = M::kGroup;
  if (ci >= nuc) { c = pa; return 0; }
  const int e = ug[ci / G], gr = e >> 2;
  c = gr * G + ci % G;
  return ((e & 1) || (gr == na && c <= pa) ? 1 : 0) | ((e & 2) || (gr == nb && c <= pa + 1) ? 2 : 0);
}

// Block per (two neighbouring tokens a = 2 blockIdx.x and b = a + 1, KV head), 4 warps. The two tokens share the
// tiles: rows 0..7 of the A operand are a's 8 query heads, rows 8..15 b's, and the cells are the union of the two
// tokens' cells in ascending order (the selected groups of both, then the incomplete group), each token masking the
// cells it did not select, so the K / V of a cell is read once for both. (PM-21: before, a block per token left rows
// 8..15 zero; the pair takes 2 / 3 of the time. The tiles differ from a token alone's, so the online softmax sums in
// another order: about 2e-4 relative to the former kernel's output.)
// Warp w scores cells 8w..8w+7 with S = Q K^T, where the k positions of a lane are a permutation of the dims (q.k does
// not depend on the order): lane (g, t) holds dims 64t + 4kk .. 64t + 4kk + 3 of k step kk, so its K operand is one
// contiguous 128-byte slice of cell 8w + g's row, loaded from global memory into registers a tile ahead, and its Q
// operands the same slices of head g's q of both tokens (registers for the whole loop). The row maxima / sums meet in
// shared memory, P goes to shared memory as f16, and warp w accumulates dims 64w..64w+63 of P V. Partials as
// qsa_attn_steps_kernel's (one split).

template <int KF, int VF>
__global__ void __launch_bounds__(128, 3) qsa_attn_pair_kernel(const float* q, const uint8_t* kc, const uint8_t* vc,
                                                               const int32_t* sel, const int32_t* nsel, int T,
                                                               const int* posp, float* part, const int* pt) {
  pdl_trigger();
  pdl_wait();
  constexpr int D = M::kHeadDim, rep = M::kHeads / M::kKvHeads, G = M::kGroup;
  static_assert(rep == 8 && D == 256, "qsa_attn_pair_kernel: 8 query heads of 256 dims per KV head");
  extern __shared__ __align__(16) uint8_t smem[];
  __shared__ __align__(16) __half ps[16][kMmaTile + 8];
  __shared__ float red_m[4][16], red_l[4][16];
  __shared__ int32_t ug[kPairMax];  // group << 2 | (selected by a) | (selected by b) << 1
  __shared__ int s_nu;
  const int ta = 2 * blockIdx.x, kvh = blockIdx.y, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const bool hb = ta + 1 < T;
  const int g = lane / 4, tq = lane % 4, c2 = 2 * tq;
  const int pa = *posp + ta, na = (pa + 1) / G, nb = hb ? (pa + 2) / G : -1;
  const int la = nsel[ta], lb = hb ? nsel[ta + 1] : 0;
  const int32_t* sa = sel + int64_t(ta) * M::kSelGroups;
  const int32_t* sb = sa + M::kSelGroups;
  const int nuc = pair_union(sa, la, sb, lb, na, ug, &s_nu) * G;
  auto member = [&](int ci, int& c) { return pair_member(ug, nuc, pa, na, nb, ci, c); };
  // V: f16 rows double-buffered by cp.async (kF16), else the stored rows double-buffered raw (kVRaw bytes from
  // kRawAt) and converted into one f16 buffer per tile.
  constexpr int kVB = kv_bytes<VF>(), kVPieces = kVB / 16, kRawAt = kMmaTile * kMmaRow * 2;
  const uint32_t sbase = uint32_t(__cvta_generic_to_shared(smem));
  auto issue_v = [&](int tile) {
    const int i0 = tile * kMmaTile;
    for (int i = threadIdx.x; i < kMmaTile * kVPieces; i += 128) {
      const int j = i / kVPieces, piece = i % kVPieces;
      int c;
      const int mb = member(i0 + j, c);
      const uint32_t dst = VF == kF16 ? sbase + uint32_t(((tile % 2) * kMmaTile * kMmaRow + j * kMmaRow + piece * 8) * 2)
                                      : sbase + uint32_t(kRawAt + ((tile % 2) * kMmaTile + j) * kVB + piece * 16);
      cp_async16z(dst, kv_at<VF>(vc, pcell(pt, c), kvh) + piece * 16, mb != 0);
    }
    cp_commit();
  };
  // K: this lane's 64 dims 64 tq .. 64 tq + 63 of its cell, as stored (kr: f16 8 words, FP8 4, NVFP4 2 and the 4
  // scales in ksc), converted to f16 (kh) before the tile's MMAs.
  uint4 kr[KF == kF16 ? 8 : KF == kF8 ? 4 : 2];
  uint32_t ksc = 0;
  auto load_k = [&](int tile) {
    int c;
    const int mb = member(tile * kMmaTile + 8 * warp + g, c);
    const uint8_t* row = kv_at<KF>(kc, pcell(pt, c), kvh);
    const uint4* src = reinterpret_cast<const uint4*>(row + (KF == kF16 ? 128 : KF == kF8 ? 64 : 32) * tq);
#pragma unroll
    for (int i = 0; i < int(sizeof(kr) / 16); i++) kr[i] = mb ? __ldg(src + i) : make_uint4(0, 0, 0, 0);
    if constexpr (KF == kF4) ksc = mb ? __ldg(reinterpret_cast<const uint32_t*>(row + D / 2) + tq) : 0u;
  };
  const int tiles = (nuc + kMmaTile - 1) / kMmaTile;
  issue_v(0);
  load_k(0);
  uint32_t qa[D / 16][4];  // rows g (a) and g + 8 (b)
  {
    const float* qh = q + (int64_t(ta) * M::kHeads + kvh * rep + g) * D + 64 * tq;
    const float* qb = qh + M::kHeads * D;
#pragma unroll
    for (int kk = 0; kk < D / 16; kk++) {
      const float4 x = *reinterpret_cast<const float4*>(qh + 4 * kk);
      const float4 y = hb ? *reinterpret_cast<const float4*>(qb + 4 * kk) : make_float4(0.f, 0.f, 0.f, 0.f);
      qa[kk][0] = pack_f16(x.x, x.y), qa[kk][1] = pack_f16(y.x, y.y);
      qa[kk][2] = pack_f16(x.z, x.w), qa[kk][3] = pack_f16(y.z, y.w);
    }
  }
  const float scale = rsqrtf(float(D));
  float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
  float acc[8][4];
#pragma unroll
  for (int j = 0; j < 8; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
  for (int tile = 0; tile < tiles; tile++) {
    uint4 kh[8];
    if constexpr (KF == kF16) {
#pragma unroll
      for (int i = 0; i < 8; i++) kh[i] = kr[i];
    } else if constexpr (KF == kF8) {
#pragma unroll
      for (int i = 0; i < 4; i++)
        kh[2 * i] = fp8x8_to_f16(make_uint2(kr[i].x, kr[i].y)), kh[2 * i + 1] = fp8x8_to_f16(make_uint2(kr[i].z, kr[i].w));
    } else {
#pragma unroll
      for (int b = 0; b < 2; b++) fp4x32_to_f16(reinterpret_cast<const uint32_t*>(&kr[b]), ksc >> (16 * b),
                                                reinterpret_cast<uint32_t*>(&kh[4 * b]));
    }
    float sc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int kk = 0; kk < D / 16; kk++) {
      const uint4 w4 = kh[kk / 2];
      const uint32_t b[2] = {kk % 2 ? w4.z : w4.x, kk % 2 ? w4.w : w4.y};
      mma_f16_16816(sc, qa[kk], b);
    }
    if (tile + 1 < tiles) {
      load_k(tile + 1);
      issue_v(tile + 1);
    }
    const int ci = tile * kMmaTile + 8 * warp + c2;
    int c;
    const int m0 = member(ci, c), m1 = member(ci + 1, c);
    float s[2][2] = {{m0 & 1 ? sc[0] * scale : -INFINITY, m1 & 1 ? sc[1] * scale : -INFINITY},
                     {m0 & 2 ? sc[2] * scale : -INFINITY, m1 & 2 ? sc[3] * scale : -INFINITY}};
#pragma unroll
    for (int r = 0; r < 2; r++) {
      float mx = fmaxf(s[r][0], s[r][1]);
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
      if (tq == 0) red_m[warp][g + 8 * r] = mx;
    }
    __syncthreads();  // (red_m; the previous tile's P read)
    float corr[2];
#pragma unroll
    for (int r = 0; r < 2; r++) {
      const int row = g + 8 * r;
      const float mn = fmaxf(m[r], fmaxf(fmaxf(red_m[0][row], red_m[1][row]), fmaxf(red_m[2][row], red_m[3][row])));
      const float ms = mn == -INFINITY ? 0.f : mn;  // (no cell of this token yet)
      corr[r] = expf(m[r] - ms);
      const float p0 = expf(s[r][0] - ms), p1 = expf(s[r][1] - ms);
      float sm = p0 + p1;
      sm += __shfl_xor_sync(0xffffffffu, sm, 1);
      sm += __shfl_xor_sync(0xffffffffu, sm, 2);
      if (tq == 0) red_l[warp][row] = sm;
      *reinterpret_cast<uint32_t*>(&ps[row][8 * warp + c2]) = pack_f16(p0, p1);
      m[r] = mn;
    }
#pragma unroll
    for (int j = 0; j < 8; j++) acc[j][0] *= corr[0], acc[j][1] *= corr[0], acc[j][2] *= corr[1], acc[j][3] *= corr[1];
    if (tile + 1 < tiles) cp_wait<1>(); else cp_wait<0>();
    __syncthreads();  // (P, red_l; this tile's V in)
#pragma unroll
    for (int r = 0; r < 2; r++) {
      const int row = g + 8 * r;
      l[r] = l[r] * corr[r] + (red_l[0][row] + red_l[1][row]) + (red_l[2][row] + red_l[3][row]);
    }
    if constexpr (VF != kF16) {  // the raw tile to the f16 buffer
      const uint8_t* raw = smem + kRawAt + (tile % 2) * kMmaTile * kVB;
      __half* vh = reinterpret_cast<__half*>(smem);
      for (int i = threadIdx.x; i < kMmaTile * (D / 8); i += 128) {
        const int j = i / (D / 8), piece = i % (D / 8);
        *reinterpret_cast<uint4*>(vh + j * kMmaRow + piece * 8) = kv_load8<VF>(raw + j * kVB, piece * 8);
      }
      __syncthreads();
    }
    const uint32_t vb = sbase + uint32_t((VF == kF16 ? tile % 2 : 0) * kMmaTile * kMmaRow * 2);
#pragma unroll
    for (int kk = 0; kk < kMmaTile / 16; kk++) {
      const uint32_t a[4] = {*reinterpret_cast<const uint32_t*>(&ps[g][16 * kk + c2]),
                             *reinterpret_cast<const uint32_t*>(&ps[g + 8][16 * kk + c2]),
                             *reinterpret_cast<const uint32_t*>(&ps[g][16 * kk + 8 + c2]),
                             *reinterpret_cast<const uint32_t*>(&ps[g + 8][16 * kk + 8 + c2])};
#pragma unroll
      for (int jp = 0; jp < 4; jp++) {
        uint32_t b[4];
        const int row = 16 * kk + (lane % 8) + 8 * ((lane / 8) % 2), col = 64 * warp + 16 * jp + 8 * (lane / 16);
        ldsm_x4_trans(b, vb + uint32_t((row * kMmaRow + col) * 2));
        mma_f16_16816(acc[2 * jp], a, b);
        mma_f16_16816(acc[2 * jp + 1], a, b + 2);
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int r = 0; r < (hb ? 2 : 1); r++) {
    float* pp = part + (int64_t(ta + r) * M::kHeads + kvh * rep + g) * (D + 2);
    if (warp == 0 && tq == 0) pp[0] = m[r], pp[1] = l[r];
#pragma unroll
    for (int j = 0; j < 8; j++)
      *reinterpret_cast<float2*>(pp + 2 + 64 * warp + 8 * j + c2) = make_float2(acc[j][2 * r], acc[j][2 * r + 1]);
  }
}

// qsa_attn_pair_kernel for FP8 K / V with q and P in E4M3 too (m16n8k32): the stored rows are the operands, half the
// MMAs, and four blocks fit on an SM (V in shared memory as stored) instead of two. For prompts' large passes ("bulk").
// P is a cell's softmax weight relative to the running maximum, x 448; the sum that divides the output is that of the
// rounded weights, so it stays a convex combination of the cells.
// V: ldmatrix gives a lane two neighbouring bytes (dims 2g, 2g + 1) of 8 cells; the MMA takes 8 cells of one dim, so
// its k position of cell c = 8b + j (b = 0..3) is 16 (b / 2) + 4 (j / 2) + 2 (b % 2) + j % 2, and P is stored in it.
constexpr int kFp8Row = M::kHeadDim + 16;  // V rows in bytes (ldmatrix conflict-free)
constexpr int kTileGroups = kMmaTile / M::kGroup;

// The union's entries (pair_union) as the loop over the tiles reads them, padded to whole tiles: the group's row in the
// paged KV << 8 | the cells that b takes << 4 | those that a takes. So a cell costs one shared load and a mask instead
// of the page table's division and four comparisons (the kernel's instructions, most of its energy, are 0.38x).
__device__ __forceinline__ void pair_rows(uint32_t* ug, int nu, int pa, int na, int nb, const int* pt) {
  constexpr int G = M::kGroup;
  const int end = (nu + kTileGroups - 1) / kTileGroups * kTileGroups;
  for (int i = threadIdx.x; i < end; i += blockDim.x) {
    uint32_t e = 0;
    if (i < nu) {
      const int u = int(ug[i]), gr = u >> 2;
      uint32_t ca = u & 1 ? (1u << G) - 1 : 0u, cb = u & 2 ? (1u << G) - 1 : 0u;
      if (gr == na) ca |= (1u << (pa + 1 - na * G)) - 1;
      if (gr == nb) cb |= (1u << (pa + 2 - nb * G)) - 1;
      e = uint32_t(pgroup(pt, gr)) << 8 | cb << G | ca;
    }
    ug[i] = e;
  }
  __syncthreads();
}

__global__ void __launch_bounds__(128, 4) qsa_attn_pair_fp8_kernel(const float* q, const uint8_t* kc, const uint8_t* vc,
                                                                   const int32_t* sel, const int32_t* nsel, int T,
                                                                   const int* posp, float* part, const int* pt) {
  pdl_trigger();
  pdl_wait();
  constexpr int D = M::kHeadDim, rep = M::kHeads / M::kKvHeads, G = M::kGroup;
  constexpr uint32_t kGroupB = G * M::kKvHeads * kv_bytes<kF8>();
  static_assert(rep == 8 && D == 256 && G == 4, "qsa_attn_pair_fp8_kernel: 8 query heads of 256 dims per KV head");
  __shared__ __align__(16) uint8_t vs[2 * kMmaTile * kFp8Row];
  __shared__ __align__(16) uint8_t ps[16][kMmaTile + 16];
  __shared__ __align__(16) float red_m[16][4];  // [row][warp]
  __shared__ uint32_t ug[(kPairMax + kTileGroups - 1) / kTileGroups * kTileGroups];
  __shared__ int32_t s_nu;
  const int ta = 2 * blockIdx.x, kvh = blockIdx.y, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const bool hb = ta + 1 < T;
  const int g = lane / 4, tq = lane % 4, c2 = 2 * tq;
  const int pa = *posp + ta, na = (pa + 1) / G, nb = hb ? (pa + 2) / G : -1;
  const int32_t* sa = sel + int64_t(ta) * M::kSelGroups;
  const int nu = pair_union(sa, nsel[ta], sa + M::kSelGroups, hb ? nsel[ta + 1] : 0, na,
                            reinterpret_cast<int32_t*>(ug), &s_nu);
  pair_rows(ug, nu, pa, na, nb, pt);
  const int tiles = (nu + kTileGroups - 1) / kTileGroups;
  // V: thread i copies 16 bytes of cells i / 16 + 8 k of a tile, K: a lane reads 64 of cell 8 warp + g.
  const int vcell = threadIdx.x / (D / 16), vpiece = 16 * (threadIdx.x % (D / 16));
  const uint8_t* vsrc = kv_at<kF8>(vc, vcell % G, kvh) + vpiece;
  const uint8_t* ksrc = kv_at<kF8>(kc, g % G, kvh) + 64 * tq;
  const uint32_t vbase = uint32_t(__cvta_generic_to_shared(vs)), vdst = vbase + uint32_t(vcell * kFp8Row + vpiece);
  const uint32_t vcells = (1u | 1u << G) << (vcell % G);
  auto issue_v = [&](int tile, uint32_t odd) {
    const uint32_t* e = ug + tile * kTileGroups + vcell / G;
#pragma unroll
    for (int i = 0; i < kMmaTile / (128 / (D / 16)); i++) {
      const uint32_t u = e[2 * i];
      cp_async16z(vdst + odd + uint32_t(8 * i * kFp8Row), vsrc + uint64_t(u >> 8) * kGroupB, (u & vcells) != 0);
    }
    cp_commit();
  };
  uint4 kr[D / 64];  // dims 64 tq .. 64 tq + 63 of this lane's cell (the k step kk: 8 of them)
  auto load_k = [&](int tile) {  // (a cell that neither takes: any row, its score is not read)
    const uint32_t u = ug[tile * kTileGroups + 2 * warp + g / G];
    const uint4* src = reinterpret_cast<const uint4*>(ksrc + uint64_t(u >> 8) * kGroupB);
#pragma unroll
    for (int i = 0; i < D / 64; i++) kr[i] = __ldg(src + i);
  };
  issue_v(0, 0);
  load_k(0);
  uint32_t qa[D / 32][4];  // rows g (a) and g + 8 (b)
  {
    const float4* qh =
        reinterpret_cast<const float4*>(q + (int64_t(ta) * M::kHeads + kvh * rep + g) * D + 64 * tq);
#pragma unroll
    for (int kk = 0; kk < D / 32; kk++)
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const float4 x = i % 2 && !hb ? make_float4(0.f, 0.f, 0.f, 0.f) : qh[i % 2 * (M::kHeads * D / 4) + 2 * kk + i / 2];
        qa[kk][i] = fp8x2(x.x, x.y) | fp8x2(x.z, x.w) << 16;
      }
  }
  // Scores and maxima stay q.k; the weights are 2^(kL2 (q.k - max)), 1 / sqrt(D) in kL2.
  constexpr float kScale = 1.f / 16.f, kL2 = 1.44269504f * kScale, kLog448 = 8.80735492f;
  float m[2] = {-INFINITY, -INFINITY};
  float acc[9][4];  // (the last: the weights' sum, their product with ones)
#pragma unroll
  for (int j = 0; j < 9; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
  const int pw = 16 * (warp / 2) + 4 * tq + 2 * (warp % 2);  // k position of this lane's two cells
  const uint32_t va = vbase + uint32_t(lane * kFp8Row + 64 * warp), cell0 = 1u << (c2 % G);
  uint32_t odd = 0;  // the tile's half of vs, in bytes
#pragma unroll 1
  for (int tile = 0; tile < tiles; tile++) {
    float sc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int kk = 0; kk < D / 32; kk++) {
      const uint4 w4 = kr[kk / 2];
      const uint32_t b[2] = {kk % 2 ? w4.z : w4.x, kk % 2 ? w4.w : w4.y};
      mma_e4m3_16832(sc, qa[kk], b);
    }
    const uint32_t u = ug[tile * kTileGroups + 2 * warp + c2 / G];
    const bool more = tile + 1 < tiles;
    if (more) load_k(tile + 1);
#pragma unroll
    for (int i = 0; i < 4; i++)
      if (!(u & cell0 << (i % 2 + i / 2 * G))) sc[i] = -INFINITY;
#pragma unroll
    for (int r = 0; r < 2; r++) {
      float mx = fmaxf(sc[2 * r], sc[2 * r + 1]);
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
      if (tq == 0) red_m[g + 8 * r][warp] = mx;
    }
    __syncthreads();  // (red_m; the previous tile's P and V read)
    if (more) issue_v(tile + 1, odd ^ uint32_t(kMmaTile * kFp8Row));
    float corr[2];
#pragma unroll
    for (int r = 0; r < 2; r++) {
      const int row = g + 8 * r;
      const float4 rm = *reinterpret_cast<const float4*>(red_m[row]);
      const float mn = fmaxf(m[r], fmaxf(fmaxf(rm.x, rm.y), fmaxf(rm.z, rm.w)));
      const float ms = mn == -INFINITY ? 0.f : mn;  // (no cell of this token yet)
      corr[r] = m[r] == mn ? 1.f : ex2_approx(kL2 * (m[r] - ms));
      const float c0 = kLog448 - kL2 * ms;
      const uint32_t p = exp2_e4m3x2(fmaf(sc[2 * r], kL2, c0), fmaf(sc[2 * r + 1], kL2, c0));
      *reinterpret_cast<uint16_t*>(&ps[row][pw]) = uint16_t(p);
      m[r] = mn;
    }
    if (__any_sync(0xffffffffu, corr[0] != 1.f || corr[1] != 1.f)) {  // (a new maximum: rare after the first tiles)
#pragma unroll
      for (int j = 0; j < 9; j++)
        acc[j][0] *= corr[0], acc[j][1] *= corr[0], acc[j][2] *= corr[1], acc[j][3] *= corr[1];
    }
    if (more) cp_wait<1>(); else cp_wait<0>();
    __syncthreads();  // (P; this tile's V in)
    const uint32_t a[4] = {*reinterpret_cast<const uint32_t*>(&ps[g][4 * tq]),
                           *reinterpret_cast<const uint32_t*>(&ps[g + 8][4 * tq]),
                           *reinterpret_cast<const uint32_t*>(&ps[g][16 + 4 * tq]),
                           *reinterpret_cast<const uint32_t*>(&ps[g + 8][16 + 4 * tq])};
    const uint32_t ones[2] = {0x38383838u, 0x38383838u};  // (1.0 in E4M3)
    mma_e4m3_16832(acc[8], a, ones);
#pragma unroll
    for (int jp = 0; jp < 4; jp++) {
      uint32_t r4[4];
      ldsm_x4_trans(r4, va + odd + uint32_t(16 * jp));
      const uint32_t b0[2] = {__byte_perm(r4[0], r4[1], 0x6420), __byte_perm(r4[2], r4[3], 0x6420)};
      const uint32_t b1[2] = {__byte_perm(r4[0], r4[1], 0x7531), __byte_perm(r4[2], r4[3], 0x7531)};
      mma_e4m3_16832(acc[2 * jp], a, b0);
      mma_e4m3_16832(acc[2 * jp + 1], a, b1);
    }
    odd ^= uint32_t(kMmaTile * kFp8Row);
  }
#pragma unroll
  for (int r = 0; r < (hb ? 2 : 1); r++) {
    float* pp = part + (int64_t(ta + r) * M::kHeads + kvh * rep + g) * (D + 2);
    if (warp == 0 && tq == 0) pp[0] = m[r] * kScale, pp[1] = acc[8][2 * r];
#pragma unroll
    for (int jp = 0; jp < 4; jp++) {
      float2* o = reinterpret_cast<float2*>(pp + 2 + 64 * warp + 16 * jp + 2 * c2);
      o[0] = make_float2(acc[2 * jp][2 * r], acc[2 * jp + 1][2 * r]);
      o[1] = make_float2(acc[2 * jp][2 * r + 1], acc[2 * jp + 1][2 * r + 1]);
    }
  }
}

// Block per (t, head), D threads; the output as q8_1.
__global__ void qsa_attn_combine_kernel(const float* part, int splits, const float* qg, int ldg, int8_t* qo,
                                        float2* ds, const __grid_constant__ Rows R) {
  constexpr int D = M::kHeadDim;
  // (the splits that have cells: at most a row's position + 1, or the selection's)
  const int cells = min(row_at(R, blockIdx.x).p + 1, M::kSelGroups * M::kGroup);
  const int used = splits == 1 ? 1 : min(splits, (cells + kStepCells - 1) / kStepCells);
  pdl_trigger();
  pdl_wait();
  const int t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
  const float* pp = part + (int64_t(t) * M::kHeads + h) * splits * (D + 2);
  float pm[kAttnSplits], pl[kAttnSplits], pa[kAttnSplits];  // (all the loads on their way at once)
#pragma unroll
  for (int sp = 0; sp < kAttnSplits; sp++) {
    const float* q = pp + sp * (D + 2);
    const bool in = sp < splits;
    pm[sp] = in ? q[0] : -INFINITY, pl[sp] = in ? q[1] : 0.f, pa[sp] = sp < used ? q[2 + d] : 0.f;
  }
  float mx = -INFINITY;
#pragma unroll
  for (int sp = 0; sp < kAttnSplits; sp++) mx = fmaxf(mx, pm[sp]);
  float l = 0.f, acc = 0.f;
#pragma unroll
  for (int sp = 0; sp < kAttnSplits; sp++) {
    if (pl[sp] == 0.f) continue;
    const float f = expf(pm[sp] - mx);
    l += pl[sp] * f;
    acc += pa[sp] * f;
  }
  const int64_t i = (int64_t(t) * M::kHeads + h) * D + d;
  q8_1_warp(acc / l * sigmoidf(qg[int64_t(t) * ldg + h * 2 * D + D + d]), qo + i, ds + i / 32);
}

// ---------------------------------------------------------------- MoE

// Warp per token: lane l holds experts l + 32 j. Softmax, then 8 rounds of a warp argmax (ties: the lower index).
// The router's product (and the shared expert's gate, its last row) for up to 64 tokens: x and the weights as f16 (the
// weights' 8 bits fit; x's rounding is 2^-12 of a value). Block (64 rows, a part of 256 inputs), all tokens: the weights
// go straight into registers before the wait. The k positions of a lane are a permutation of the inputs, so that its
// operands are one slice of a row: lane (g, c) has the inputs 64 c + 4 kk .. + 3 at step kk. The parts' sums are
// moe_route_kernel's to add.
constexpr int kRtRows = 64, kRtTokens = 64, kRtParts = kD / 256, kRtPad = (M::kExperts + 1 + 15) / 16 * 16;
__global__ void __launch_bounds__(kRtRows * 2) router_kernel(const float* x, const bf16* w, int T, float* part) {
  constexpr int kSteps = 16;
  pdl_trigger();  // (at once: the routing behind it takes its place before the attention's blocks do)
  __shared__ __align__(16) __half xs[kRtTokens][256 + 8];
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, c = lane % 4;
  const int row = blockIdx.x * kRtRows + warp * 16 + g, pt = blockIdx.y;
  const bool live = row / 16 * 16 < kRtPad;
  uint32_t a[kSteps][4];
  if (live) {
#pragma unroll
    for (int h = 0; h < 2; h++) {
      const bool in = row + 8 * h < M::kExperts + 1;
      const uint4* s = reinterpret_cast<const uint4*>(w + int64_t(in ? row + 8 * h : 0) * kD + pt * 256 + 64 * c);
      uint4 v[kSteps / 2];
#pragma unroll
      for (int i = 0; i < kSteps / 2; i++) v[i] = __ldg(s + i);
#pragma unroll
      for (int i = 0; i < kSteps / 2; i++) {
        const uint32_t u[4] = {v[i].x, v[i].y, v[i].z, v[i].w};
#pragma unroll
        for (int j = 0; j < 4; j++) {
          const float2 f = unpack2<false>(u[j]);
          a[2 * i + j / 2][h + 2 * (j % 2)] = in ? pack_f16(f.x, f.y) : 0u;
        }
      }
    }
  }
  pdl_wait();
  for (int i = threadIdx.x; i < T * 32; i += blockDim.x) {
    const float4* s = reinterpret_cast<const float4*>(x + int64_t(i / 32) * kD + pt * 256 + i % 32 * 8);
    const float4 u = s[0], v = s[1];
    reinterpret_cast<uint4*>(xs[i / 32])[i % 32] =
        make_uint4(pack_f16(u.x, u.y), pack_f16(u.z, u.w), pack_f16(v.x, v.y), pack_f16(v.z, v.w));
  }
  __syncthreads();
  if (!live) return;
#pragma unroll 1
  for (int t0 = 0; t0 < T; t0 += 8) {
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    const uint2* b = reinterpret_cast<const uint2*>(&xs[min(t0 + g, kRtTokens - 1)][64 * c]);
#pragma unroll
    for (int kk = 0; kk < kSteps; kk++) {
      const uint2 v = b[kk];
      const uint32_t bw[2] = {v.x, v.y};
      mma_f16_16816(acc, a[kk], bw);
    }
#pragma unroll
    for (int j = 0; j < 2; j++)
      if (const int t = t0 + 2 * c + j; t < T) {
        float* o = part + (int64_t(pt) * T + t) * kRtPad + row;
        o[0] = acc[j], o[8] = acc[2 + j];
      }
  }
}

// gate: with the logits in parts (router_kernel; ld = kRtPad), where the last row's sum goes [T].
__global__ void moe_route_kernel(const float* logits, int ld, int T, int32_t* ids, float* w, const int32_t* perm,
                                 uint32_t* counts, int* now, int layer, float* gate, int gate_ld) {
  constexpr int J = M::kExperts / 32;
  __shared__ int sp[M::kExperts];  // (perm, read before the wait: it does not change within a step)
  if (perm)
    for (int i = threadIdx.x; i < M::kExperts; i += blockDim.x) sp[i] = perm[i];
  pdl_trigger();
  pdl_wait();
  if (perm) __syncthreads();
  const int t = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x % 32;
  if (t >= T) return;
  if (now && t == 0 && lane == 0) *now = layer;
  float v[J];
  float mx = -INFINITY;
#pragma unroll
  for (int j = 0; j < J; j++) v[j] = logits[int64_t(t) * ld + lane + 32 * j];
  if (gate) {
    const int64_t P = int64_t(T) * ld;
    float p[kRtParts - 1][J];  // (all the loads on their way at once)
#pragma unroll
    for (int i = 1; i < kRtParts; i++)
#pragma unroll
      for (int j = 0; j < J; j++) p[i - 1][j] = logits[i * P + int64_t(t) * ld + lane + 32 * j];
#pragma unroll
    for (int i = 1; i < kRtParts; i++)
#pragma unroll
      for (int j = 0; j < J; j++) v[j] += p[i - 1][j];
    if (lane == 0) {
      float s = 0.f;
#pragma unroll
      for (int i = 0; i < kRtParts; i++) s += logits[i * P + int64_t(t) * ld + M::kExperts];
      gate[int64_t(t) * gate_ld] = s;
    }
  }
#pragma unroll
  for (int j = 0; j < J; j++) mx = fmaxf(mx, v[j]);
  for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
  float sum = 0.f;
#pragma unroll
  for (int j = 0; j < J; j++) v[j] = expf(v[j] - mx), sum += v[j];
  sum = warp_sum(sum);
#pragma unroll
  for (int j = 0; j < J; j++) v[j] /= sum;
  float top[M::kExpertsUsed];
  int topi[M::kExpertsUsed];
#pragma unroll
  for (int k = 0; k < M::kExpertsUsed; k++) {
    float bv = -INFINITY;
    int bi = INT_MAX;
#pragma unroll
    for (int j = 0; j < J; j++)
      if (v[j] > bv) bv = v[j], bi = lane + 32 * j;
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (ov > bv || (ov == bv && oi < bi)) bv = ov, bi = oi;
    }
    top[k] = bv, topi[k] = bi;
#pragma unroll
    for (int j = 0; j < J; j++)
      if (lane + 32 * j == bi) v[j] = -INFINITY;
  }
  if (lane == 0) {
    float s = 0.f;
    for (int k = 0; k < M::kExpertsUsed; k++) s += top[k];
    for (int k = 0; k < M::kExpertsUsed; k++) {
      const int id = perm ? sp[topi[k]] : topi[k];
      ids[t * M::kExpertsUsed + k] = id, w[t * M::kExpertsUsed + k] = top[k] / s;
      if (counts) atomicAdd(&counts[id], 1u);
    }
  }
}

// Groups the assignments by expert in one CTA: counts (shared atomics: the order within an expert varies, which no
// output depends on), the groups' offsets, the tile table and, per assignment, its grouped row (slot) and the token of
// each grouped row (map).
constexpr int kGroupThreads = 1024;
__global__ void __launch_bounds__(kGroupThreads) moe_group_kernel(const int32_t* eids, int A, int topk, int E,
                                                                  int tile_rows, int max_tiles, int32_t* slot,
                                                                  int32_t* map, int4* tiles) {
  pdl_trigger();
  pdl_wait();
  extern __shared__ int sh[];  // [E] counts, [E] offsets, [E] tile offsets
  int *cnt = sh, *off = sh + E, *toff = sh + 2 * E;
  int count = 0;  // (the tiles: in every tile's w)
  for (int e = threadIdx.x; e < E; e += blockDim.x) cnt[e] = 0;
  __syncthreads();
  for (int a = threadIdx.x; a < A; a += blockDim.x) slot[a] = atomicAdd(&cnt[eids[a]], 1);
  __syncthreads();
  if (E <= int(blockDim.x)) {  // exclusive scans of the counts and the tile counts across the block
    __shared__ int2 wsum[kGroupThreads / 32];
    __shared__ int2 total;
    const int e = threadIdx.x, lane = e % 32, w = e / 32;
    const int c = e < E ? cnt[e] : 0, tc = (c + tile_rows - 1) / tile_rows;
    int o = c, to = tc;  // (inclusive within the warp)
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int a = __shfl_up_sync(0xffffffffu, o, d), b = __shfl_up_sync(0xffffffffu, to, d);
      if (lane >= d) o += a, to += b;
    }
    if (lane == 31) wsum[w] = make_int2(o, to);
    __syncthreads();
    if (w == 0) {
      const int nw = int(blockDim.x) / 32;
      int2 v = lane < nw ? wsum[lane] : make_int2(0, 0);
      int so = v.x, st = v.y;
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) {
        const int a = __shfl_up_sync(0xffffffffu, so, d), b = __shfl_up_sync(0xffffffffu, st, d);
        if (lane >= d) so += a, st += b;
      }
      if (lane < nw) wsum[lane] = make_int2(so - v.x, st - v.y);  // (exclusive: the warps before)
      if (lane == nw - 1) total = make_int2(so, st);
    }
    __syncthreads();
    if (e < E) off[e] = wsum[w].x + o - c, toff[e] = wsum[w].y + to - tc;
    count = total.y;
    for (int i = total.y + threadIdx.x; i < max_tiles; i += blockDim.x) tiles[i] = make_int4(-1, 0, 0, 0);
  } else if (threadIdx.x == 0) {  // (a serial scan; no count)
    int o = 0, to = 0;
    for (int e = 0; e < E; e++) {
      off[e] = o, toff[e] = to;
      o += cnt[e], to += (cnt[e] + tile_rows - 1) / tile_rows;
    }
    for (int i = to; i < max_tiles; i++) tiles[i] = make_int4(-1, 0, 0, 0);
  }
  __syncthreads();
  for (int e = threadIdx.x; e < E; e += blockDim.x)
    for (int j = 0, r = 0; r < cnt[e]; j++, r += tile_rows)
      tiles[toff[e] + j] = make_int4(e, off[e] + r, off[e] + cnt[e], count);
  for (int a = threadIdx.x; a < A; a += blockDim.x) {
    const int r = off[eids[a]] + slot[a];
    slot[a] = r;
    map[r] = a / topk;
  }
}

__global__ void gather_q8_1_kernel(const int8_t* q, const float2* ds, const int32_t* map, int n, int K, int8_t* dq,
                                   float2* dds) {
  pdl_trigger();
  pdl_wait();
  const int per = K / 16 + K / 32;  // int4 chunks of the codes, then float2 scales
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= int64_t(n) * per) return;
  const int r = int(i / per), j = int(i % per);
  const int64_t src = map[r];
  if (j < K / 16)
    reinterpret_cast<int4*>(dq + int64_t(r) * K)[j] = reinterpret_cast<const int4*>(q + src * K)[j];
  else
    dds[int64_t(r) * (K / 32) + j - K / 16] = ds[src * (K / 32) + j - K / 16];
}

// h[t][s][n] += 2 sigmoid(lo[t][kHcRank + s] / kHc) * y[t][n], y the MoE output: sum_j w[t][j] * ey[slot][n] +
// sh[t][n] * sigmoid(sg[t * sgld]) (slot null: t * 8 + j).
__global__ void hc_combine_moe_kernel(float* h, const float* ey, const int32_t* slot, const float* w, const float* sh,
                                      const float* sg, int sgld, const float* lo, int ld, int T) {
  pdl_trigger();
  pdl_wait();
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;  // (t, n)
  if (i >= int64_t(T) * kD) return;
  const int64_t t = i / kD, n = i % kD;
  float y = 0.f;
#pragma unroll
  for (int j = 0; j < M::kExpertsUsed; j++)
    y += w[t * M::kExpertsUsed + j] *
         ey[int64_t(slot ? slot[t * M::kExpertsUsed + j] : int(t) * M::kExpertsUsed + j) * kD + n];
  y += sh[i] * sigmoidf(sg[t * sgld]);
#pragma unroll
  for (int k = 0; k < M::kHc; k++) h[t * kHD + k * kD + n] += 2.f * sigmoidf(lo[t * ld + M::kHcRank + k] / M::kHc) * y;
}

}  // namespace

// Row i of a vocabulary window: the last `lead` ids (the special tokens'), then the ids from 0.
__device__ __forceinline__ int32_t window_id(int32_t i, int lead) { return i < lead ? M::kVocab - lead + i : i - lead; }

__global__ void window_ids_kernel(int32_t* ids, int n, int lead) {
  pdl_trigger();
  pdl_wait();
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) ids[i] = window_id(ids[i], lead);
}

__global__ void add_pos_kernel(int* pos, int T) {
  pdl_trigger();
  pdl_wait(); *pos += T; }

// Greedy decode: the top-1 of one row and its log-prob. Stage 1: block b of kTop1Blocks takes a slice: its max
// (lowest index on ties) and sum of exp(x - max); stage 2 combines.
constexpr int kTop1Blocks = 120;
__global__ void __launch_bounds__(256) top1_part_kernel(const float* x, int V, float4* part) {
  pdl_trigger();
  pdl_wait();
  x += int64_t(blockIdx.y) * V, part += blockIdx.y * kTop1Blocks;  // (row blockIdx.y)
  const int per = (V + kTop1Blocks - 1) / kTop1Blocks, i0 = blockIdx.x * per, i1 = min(V, i0 + per);
  float m = -INFINITY;
  int mi = INT_MAX;
  for (int i = i0 + threadIdx.x; i < i1; i += 256) {
    const float v = x[i];
    if (v > m) m = v, mi = i;
  }
  __shared__ float sm[8];
  __shared__ int si[8];
  for (int o = 16; o > 0; o >>= 1) {
    const float om = __shfl_xor_sync(0xffffffffu, m, o);
    const int oi = __shfl_xor_sync(0xffffffffu, mi, o);
    if (om > m || (om == m && oi < mi)) m = om, mi = oi;
  }
  if (threadIdx.x % 32 == 0) sm[threadIdx.x / 32] = m, si[threadIdx.x / 32] = mi;
  __syncthreads();
  m = sm[0], mi = si[0];
  for (int w = 1; w < 8; w++)
    if (sm[w] > m || (sm[w] == m && si[w] < mi)) m = sm[w], mi = si[w];
  float e = 0.f;
  for (int i = i0 + threadIdx.x; i < i1; i += 256) e += expf(x[i] - m);
  e = block_sum(e);
  if (threadIdx.x == 0) part[blockIdx.x] = make_float4(m, __int_as_float(mi), e, 0.f);
}

__global__ void top1_final_kernel(const float4* part, int32_t* id, float* logp, int id_stride) {
  pdl_trigger();
  pdl_wait();
  part += blockIdx.x * kTop1Blocks, id += blockIdx.x * id_stride, logp += blockIdx.x * id_stride;  // (row blockIdx.x)
  __shared__ float4 p[kTop1Blocks];
  for (int i = threadIdx.x; i < kTop1Blocks; i += blockDim.x) p[i] = part[i];
  __syncthreads();
  if (threadIdx.x) return;
  float m = -INFINITY;
  int mi = INT_MAX;
  for (int i = 0; i < kTop1Blocks; i++) {
    const int pi = __float_as_int(p[i].y);
    if (p[i].x > m || (p[i].x == m && pi < mi)) m = p[i].x, mi = pi;
  }
  float s = 0.f;
  for (int i = 0; i < kTop1Blocks; i++)
    if (p[i].z > 0.f) s += p[i].z * expf(p[i].x - m);
  *id = mi;
  *logp = -logf(s);
}

// ---------------------------------------------------------------- launchers

void rms_rows(const float* x, int64_t ld, int rows, int D, const float* w, int wrows, float eps, float* out,
              cudaStream_t s) {
  if (rows == 0) return;
  launch_pdl(rms_rows_kernel, dim3(rows), dim3(256), 0, s, x, ld, D, w, wrows, eps, out);
  Q27_CUDA(cudaGetLastError());
}

namespace {
__global__ void mtp_copy_hin_lanes_kernel(const float* h, MtpHinLanes L) {
  pdl_trigger();
  pdl_wait();
  const MtpHinLanes& D = L.dev ? *L.dev : L;
  const int t = blockIdx.x, z = blockIdx.y;
  if (t >= D.k[z]) return;
  const float4* src = reinterpret_cast<const float4*>(h + int64_t(D.r0[z] + t) * kHD);
  float4* dst = reinterpret_cast<float4*>(D.dst[z] + int64_t(t) * kHD);
  for (int i = threadIdx.x; i < kHD / 4; i += blockDim.x) dst[i] = src[i];
}

__global__ void mtp_pack_kernel(const __grid_constant__ MtpLanes lanes, const int4* meta, int* pos, float* h,
                                int32_t* ids) {
  pdl_trigger();
  pdl_wait();
  const MtpLanes& D = lanes.dev ? *lanes.dev : lanes;
  const int z = blockIdx.y, t = blockIdx.x, r = z * gridDim.x + t;
  const int4 m = meta[z];
  // Repeat the last input for padding. Causal attention cannot see the
  // trailing cells, and the next draft overwrites them before reading them.
  const float* src = D.h[z] + min(t, m.x - 1) * kHD;
  for (int i = threadIdx.x; i < kHD / 4; i += blockDim.x)
    reinterpret_cast<float4*>(h + r * kHD)[i] = reinterpret_cast<const float4*>(src)[i];
  if (!threadIdx.x) {
    ids[r] = t < m.x - 1 ? D.ids[z][t] : m.z;
    if (!t) pos[z] = m.y;
  }
}

__global__ void mtp_pick_kernel(const int4* meta, int width, int* pos, const float* h, const int8_t* q,
                                const float2* ds, float* next, int8_t* out, float2* scales) {
  pdl_trigger();
  pdl_wait();
  const int z = blockIdx.x, count = width == 1 ? 1 : meta[z].x, r = z * width + count - 1;
  for (int i = threadIdx.x; i < kHD / 4; i += blockDim.x)
    reinterpret_cast<float4*>(next + z * kHD)[i] = reinterpret_cast<const float4*>(h + r * kHD)[i];
  if (threadIdx.x < kD / 16)
    reinterpret_cast<int4*>(out + z * kD)[threadIdx.x] = reinterpret_cast<const int4*>(q + r * kD)[threadIdx.x];
  if (threadIdx.x < kD / 32) scales[z * (kD / 32) + threadIdx.x] = ds[r * (kD / 32) + threadIdx.x];
  if (!threadIdx.x) pos[z] += count;
}

__global__ void mtp_emit_kernel(const int4* meta, int n, int depth, int j, const int32_t* top, int32_t* drafts,
                                int32_t* ids) {
  pdl_trigger();
  pdl_wait();
  const int z = threadIdx.x;
  if (z >= n) return;
  // Drafts have a uniform stride, target rows are packed by actual depth.
  const int layout = meta[z].w, r = (layout & 0xffff) >> 4, lane = layout >> 16;
  if (!j) ids[r] = meta[z].z;
  if (j < (layout & 15)) ids[r + j + 1] = drafts[lane * depth + j] = top[z];
}
}  // namespace

void mtp_copy_hin_lanes(const float* h, const MtpHinLanes& L, int max_k, cudaStream_t s) {
  if (L.n == 0 || max_k <= 0) return;
  launch_pdl(mtp_copy_hin_lanes_kernel, dim3(max_k, L.n), dim3(256), 0, s, h, L);
  Q27_CUDA(cudaGetLastError());
}

void mtp_pack(const MtpLanes& lanes, const int4* meta, int n, int width, int* pos, float* h, int32_t* ids,
              cudaStream_t s) {
  launch_pdl(mtp_pack_kernel, dim3(width, n), dim3(256), 0, s, lanes, meta, pos, h, ids);
  Q27_CUDA(cudaGetLastError());
}

void mtp_pick(const int4* meta, int n, int width, int* pos, const float* h, const int8_t* q, const float2* ds,
              float* next, int8_t* out, float2* scales, cudaStream_t s) {
  static_assert(kD / 16 <= 256);
  launch_pdl(mtp_pick_kernel, dim3(n), dim3(256), 0, s, meta, width, pos, h, q, ds, next, out, scales);
  Q27_CUDA(cudaGetLastError());
}

void mtp_emit(const int4* meta, int n, int depth, int j, const int32_t* top, int32_t* drafts, int32_t* ids,
              cudaStream_t s) {
  launch_pdl(mtp_emit_kernel, dim3(1), dim3(32), 0, s, meta, n, depth, j, top, drafts, ids);
  Q27_CUDA(cudaGetLastError());
}

void df_rms_drafts(const float* x, int B, int n, int nd, const float* w, float eps, float* out, cudaStream_t s) {
  // Skip the anchor of each B-row block and pack the nd draft rows in lane order.
  static_assert(kD % 1024 == 0);
  launch_pdl(rms_rows_vec_kernel<kD / 1024, true>, dim3(nd, n), dim3(256), 0, s, x + kD, int64_t(B) * kD,
             w, 1, eps, out);
  Q27_CUDA(cudaGetLastError());
}

void df_rms_rows(const float* x, int64_t ld, int rows, int D, const float* w, float eps, float* out, cudaStream_t s) {
  if (rows == 0) return;
  const int wrows = 1;
  // (in place, x == out, is fine: a row's block reads all of it before writing)
  if (D % 1024 == 0 && D <= 8192 && ld % 4 == 0 && reinterpret_cast<uintptr_t>(x) % 16 == 0 &&
      reinterpret_cast<uintptr_t>(out) % 16 == 0) {
    switch (D / 1024) {
#define Q4_RMS(N) \
  case N: launch_pdl(rms_rows_vec_kernel<N>, dim3(rows), dim3(256), 0, s, x, ld, w, wrows, eps, out); break;
      Q4_RMS(1) Q4_RMS(2) Q4_RMS(3) Q4_RMS(4) Q4_RMS(5) Q4_RMS(6) Q4_RMS(7) Q4_RMS(8)
#undef Q4_RMS
    }
    Q27_CUDA(cudaGetLastError());
    return;
  }
  launch_pdl(rms_rows_kernel, dim3(rows), dim3(256), 0, s, x, ld, D, w, wrows, eps, out);
  Q27_CUDA(cudaGetLastError());
}

int64_t gg_row_bytes(int type, int K) {
  switch (type) {
    case int(GgType::kIQ4NL): return K % 32 ? -1 : K / 32 * 18;
    case int(GgType::kQ8_0): return K % 32 ? -1 : K / 32 * 34;
    case kQ5_0: return K % 32 ? -1 : K / 32 * 22;
    case kQ5_1: return K % 32 ? -1 : K / 32 * 24;
    case kRowF16:
    case kRowBf16: return int64_t(K) * 2;
    case int(GgType::kQ5K): return K % 256 ? -1 : K / 256 * 176;
    case int(GgType::kQ6K): return K % 256 ? -1 : K / 256 * 210;
    default: return gg_supported(type) && K % 256 == 0 ? int64_t(K / 256) * gg_source_bytes(GgType(type)) : -1;
  }
}

void gg_rows(int type, const uint8_t* src, int64_t row_bytes, const int32_t* ids, int n, int K, float* out,
             cudaStream_t s) {
  Q27_CHECK(gg_row_bytes(type, K) == row_bytes && row_bytes % 8 == 0 && row_bytes <= kRowStageBytes &&
                reinterpret_cast<uintptr_t>(src) % 8 == 0,
            "gg_rows: a type of gg_row_bytes, rows a multiple of 8 bytes, an 8-byte aligned table");
  if (n == 0) return;
  const int rpc = int(kRowStageBytes / row_bytes);
  const dim3 g((n + rpc - 1) / rpc), b(256);
  switch (type) {
    case int(GgType::kIQ4NL): launch_pdl(gg_rows_kernel<int(GgType::kIQ4NL)>, g, b, 0, s, src, row_bytes, ids, n, K, rpc, out); break;
    case int(GgType::kQ8_0): launch_pdl(gg_rows_kernel<int(GgType::kQ8_0)>, g, b, 0, s, src, row_bytes, ids, n, K, rpc, out); break;
    case kQ5_0: launch_pdl(gg_rows_kernel<kQ5_0>, g, b, 0, s, src, row_bytes, ids, n, K, rpc, out); break;
    case kQ5_1: launch_pdl(gg_rows_kernel<kQ5_1>, g, b, 0, s, src, row_bytes, ids, n, K, rpc, out); break;
    case kRowF16: launch_pdl(gg_rows_kernel<kRowF16>, g, b, 0, s, src, row_bytes, ids, n, K, rpc, out); break;
    case kRowBf16: launch_pdl(gg_rows_kernel<kRowBf16>, g, b, 0, s, src, row_bytes, ids, n, K, rpc, out); break;
    case int(GgType::kQ5K): launch_pdl(gg_rows_kernel<int(GgType::kQ5K)>, g, b, 0, s, src, row_bytes, ids, n, K, rpc, out); break;
    case int(GgType::kQ6K): launch_pdl(gg_rows_kernel<int(GgType::kQ6K)>, g, b, 0, s, src, row_bytes, ids, n, K, rpc, out); break;
    default: gg_gather(GgType(type), src, ids, n, K, row_bytes, out, s);
  }
  Q27_CUDA(cudaGetLastError());
}

void mm_rows(const bf16* mm, const int32_t* ids, int n, int V, int K, float* out, cudaStream_t s) {
  launch_pdl(mm_rows_kernel, dim3(n), dim3(256), 0, s, mm, ids, V, K, out);
  Q27_CUDA(cudaGetLastError());
}

void linear_bf16w(const float* x, int64_t ldx, const bf16* w, int T, int N, int K, float* y, float* ws,
                  size_t ws_bytes, cudaStream_t s, bool gemv) {
  linear_launch<bf16>(x, ldx, w, T, N, K, y, ws, ws_bytes, s, gemv);
}

__global__ void to_bf16_kernel(const float* x, int64_t ldx, int K, int64_t n, bf16* out) {
  pdl_trigger();
  pdl_wait();
  const int64_t i = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) * 4;
  if (i >= n) return;
  const float4 v = *reinterpret_cast<const float4*>(x + i / K * ldx + i % K);
  *reinterpret_cast<__nv_bfloat162*>(out + i) = __floats2bfloat162_rn(v.x, v.y);
  *reinterpret_cast<__nv_bfloat162*>(out + i + 2) = __floats2bfloat162_rn(v.z, v.w);
}

void to_bf16(const float* x, int64_t ldx, int T, int K, bf16* out, cudaStream_t s) {
  Q27_CHECK(K % 4 == 0 && ldx % 4 == 0, "to_bf16: K and ldx multiples of 4");
  const int64_t n = int64_t(T) * K;
  if (n == 0) return;
  launch_pdl(to_bf16_kernel, dim3(unsigned((n / 4 + 255) / 256)), dim3(256), 0, s, x, ldx, K, n, out);
  Q27_CUDA(cudaGetLastError());
}


void rms_quant(const float* x, int64_t ld, int rows, const float* w, int wrows, float eps, float* rinv, int8_t* q,
               float2* ds, cudaStream_t s) {
  if (rows == 0) return;
  Q27_CHECK(ld % 4 == 0, "rms_quant: unaligned rows");
  launch_pdl(rms_quant_kernel, dim3(rows), dim3(256), 0, s, x, ld, w, wrows, eps, rinv, q, ds);
  Q27_CUDA(cudaGetLastError());
}

constexpr int kCombineSpread = 256;  // tokens up to which combine_rms_quant spreads a token's rows over CTAs
void combine_rms_quant(float* h, const float* y, const float* lo, int ld, int T, const float* w, float eps, float* rinv,
                       int8_t* q, float2* ds, cudaStream_t s) {
  if (T == 0) return;
  launch_pdl(combine_rms_quant_kernel<false>, dim3(T, T <= kCombineSpread ? M::kHc : 1), dim3(256), 0, s, h, y, MoeY{},
             lo, ld, w, eps, rinv, q, ds);
  Q27_CUDA(cudaGetLastError());
}

void combine_moe_rms_quant(float* h, const float* ey, const int32_t* slot, const float* ew, const float* sh,
                           const float* sg, int sgld, const float* lo, int ld, int T, const float* w, float eps,
                           float* rinv, int8_t* q, float2* ds, cudaStream_t s) {
  if (T == 0) return;
  launch_pdl(combine_rms_quant_kernel<true>, dim3(T, T <= kCombineSpread ? M::kHc : 1), dim3(256), 0, s, h, nullptr,
             MoeY{ey, slot, ew, sh, sg, sgld}, lo, ld, w, eps, rinv, q, ds);
  Q27_CUDA(cudaGetLastError());
}

void act_quant(const float* lo, int ld, int T, int8_t* q, float2* ds, cudaStream_t s) {
  if (T == 0) return;
  launch_pdl(act_quant_kernel, dim3(T * M::kHcRank / 256), dim3(256), 0, s, lo, ld, T, q, ds);
  Q27_CUDA(cudaGetLastError());
}

void mix_quant(const float* h, const float* rinv, const float* w, const float* gate, int T, float* mixed, int8_t* q,
               float2* ds, cudaStream_t s) {
  if (T == 0) return;
  launch_pdl(mix_quant_kernel, dim3(T * kD / 256), dim3(256), 0, s, h, rinv, w, gate, T, mixed, q, ds);
  Q27_CUDA(cudaGetLastError());
}

void hc_up_mix(const int8_t* a, const float2* ads, const uint8_t* wt, const float* h, const float* rinv,
               const float* w, int T, float* mixed, int8_t* q, float2* ds, cudaStream_t s) {
  if (T == 0) return;
  if (T <= 16)
    launch_pdl(hc_up_mix_kernel<16>, dim3(kD / 32, (T + 15) / 16), dim3(256), 0, s, a, ads, wt, h, rinv, w, T, mixed,
               q, ds);
  else if (T <= 64)
    launch_pdl(hc_up_mix_kernel<32>, dim3(kD / 32, (T + 31) / 32), dim3(256), 0, s, a, ads, wt, h, rinv, w, T, mixed,
               q, ds);
  else
    launch_pdl(hc_up_mix_kernel<64>, dim3(kD / 32, (T + 63) / 64), dim3(256), 0, s, a, ads, wt, h, rinv, w, T, mixed,
               q, ds);
  Q27_CUDA(cudaGetLastError());
}

void hc_up_fused(const float* part, int splits, int ld, float* lo, const uint8_t* wt, const float* h, float* h_dst,
                 const float* rinv, const float* w, float* mixed, int8_t* q, float2* ds, cudaStream_t s) {
  launch_pdl(hc_up_fused_kernel, dim3(kD / 32), dim3(kHcUpThreads), 0, s, part, splits, ld, lo, wt, h, h_dst, rinv, w,
             mixed, q, ds);
  Q27_CUDA(cudaGetLastError());
}

void hc_down_fused(const float* h, float* h_out, const float* y, const float* lo, int ld, const float* w, float eps,
                   float* rinv, const uint8_t* wt, int N, int K, float* part, cudaStream_t s, const float* sh,
                   const float* sg) {
  Q27_CHECK(K == kHD && N <= 64 * 8, "hc_down_fused: kHD inputs");
  launch_pdl(hc_down_fused_kernel, dim3((N + 63) / 64, K / 256), dim3(kHcDnThreads), 0, s, h, h_out, y, lo, ld, w, eps,
             rinv, wt, N, K / 256, part, sh, sg);
  Q27_CUDA(cudaGetLastError());
}

void hc_repeat(const float* x, int T, float* h, cudaStream_t s) {
  launch_pdl(hc_repeat_kernel, dim3(blocks(int64_t(T) * kHD, 256)), dim3(256), 0, s, x, T, h);
  Q27_CUDA(cudaGetLastError());
}

void hc_act(const float* lo, int ld, int T, float* a, cudaStream_t s) {
  launch_pdl(hc_act_kernel, dim3(blocks(int64_t(T) * M::kHcRank, 256)), dim3(256), 0, s, lo, ld, T, a);
  Q27_CUDA(cudaGetLastError());
}

void hc_mix(const float* xn, const float* gate, int T, float* mixed, cudaStream_t s) {
  launch_pdl(hc_mix_kernel, dim3(blocks(int64_t(T) * kD, 256)), dim3(256), 0, s, xn, gate, T, mixed);
  Q27_CUDA(cudaGetLastError());
}

void hc_add(float* h, const float* y, int T, cudaStream_t s) {
  launch_pdl(hc_add_kernel, dim3(blocks(int64_t(T) * kHD, 256)), dim3(256), 0, s, h, y, T);
  Q27_CUDA(cudaGetLastError());
}

void hc_combine(float* h, const float* y, const float* lo, int ld, int T, cudaStream_t s) {
  launch_pdl(hc_combine_kernel, dim3(blocks(int64_t(T) * kHD, 256)), dim3(256), 0, s, h, y, lo, ld, T);
  Q27_CUDA(cudaGetLastError());
}

void ple_rows_lanes(const int32_t* ids, const PleRowsLanes& L, const PleIds& p, int32_t* rows, int max_k,
                    cudaStream_t s) {
  if (L.n == 0 || max_k == 0) return;
  launch_pdl(ple_rows_lanes_kernel, dim3(blocks(max_k, 32), L.n), dim3(32), 0, s, ids, L, p, rows);
  Q27_CUDA(cudaGetLastError());
}

void add_pos_lanes(const AddPosLanes& L, cudaStream_t s) {
  if (L.n == 0) return;
  launch_pdl(add_pos_lanes_kernel, dim3(1), dim3(32), 0, s, L);
  Q27_CUDA(cudaGetLastError());
}

void ple_rows(const int32_t* ids, int T, const int32_t* prev, int32_t* prev_out, const PleIds& p, int32_t* rows,
              cudaStream_t s) {
  if (T == 0) return;
  launch_pdl(ple_rows_kernel, dim3(blocks(T, 128)), dim3(128), 0, s, ids, T, prev, p, rows);
  Q27_CUDA(cudaGetLastError());
  launch_pdl(ple_prev_kernel, dim3(1), dim3(1), 0, s, ids, T, prev, prev_out);
  Q27_CUDA(cudaGetLastError());
}

void ple_score(const float* key, const float* query, int T, float* score, cudaStream_t s) {
  launch_pdl(ple_score_kernel, dim3(T * M::kHc), dim3(256), 0, s, key, query, T, score);
  Q27_CUDA(cudaGetLastError());
}

void ple_gate(const float* value, const float* score, int T, float* gated, cudaStream_t s) {
  launch_pdl(ple_gate_kernel, dim3(blocks(int64_t(T) * kHD, 256)), dim3(256), 0, s, value, score, T, gated);
  Q27_CUDA(cudaGetLastError());
}

void ple_out(float* h, const float* gated, const float* normed, const float* hist, float* hist_out, const float* w,
             int T, cudaStream_t s) {
  launch_pdl(ple_out_kernel, dim3(blocks(int64_t(T) * kHD, 256)), dim3(256), 0, s, h, gated, normed, hist, w, T);
  Q27_CUDA(cudaGetLastError());
  launch_pdl(ple_hist_kernel, dim3(blocks(kHD, 256)), dim3(256), 0, s, normed, hist, hist_out, T);
  Q27_CUDA(cudaGetLastError());
}

void ple_commit(const int32_t* ids, int n, const int32_t* prev, int32_t* prev_out, const float* normed,
                const float* hist, float* hist_out, cudaStream_t s) {
  launch_pdl(ple_prev_kernel, dim3(1), dim3(1), 0, s, ids, n, prev, prev_out);
  Q27_CUDA(cudaGetLastError());
  launch_pdl(ple_hist_kernel, dim3(blocks(kHD, 256)), dim3(256), 0, s, normed, hist, hist_out, n);
  Q27_CUDA(cudaGetLastError());
}

void ple_exchange(const int32_t* rows, int n, int32_t* host_rows, unsigned* req, const unsigned* done,
                  unsigned* seq, cudaStream_t s) {
  ple_exchange_kernel<<<1, 1024, 0, s>>>(rows, n, host_rows, req, done, seq);
  Q27_CUDA(cudaGetLastError());
}

void gdn_conv_commit(const float* raw, int rs, int n, const float* in, float* out, int layers, cudaStream_t s) {
  launch_pdl(gdn_conv_commit_kernel, dim3(blocks(M::kConvDim, 256), layers), dim3(256), 0, s, raw, rs, n, in, out);
  Q27_CUDA(cudaGetLastError());
}

template <typename O>
void gdn_conv_split(FMat qkv, int ld, float* state, const float* w, FMat ba, int ldb, const float* a, const float* dt,
                    int T, O* q, O* k, O* v, float* g, float* beta, cudaStream_t s) {
  if (T == 0) return;
  by_type(qkv, [&](auto* p) {
    using E = std::decay_t<decltype(*p)>;
    const dim3 grid((T + kConvTile - 1) / kConvTile, M::kKHeads + M::kVHeads / 2);
    if constexpr (std::is_same_v<E, bf16> && std::is_same_v<O, bf16>)
      launch_pdl(gdn_conv_split16_kernel, grid, dim3(128), 0, s, p, ld, state, w, static_cast<const bf16*>(ba.p), ldb,
                 a, dt, T, q, k, v, g, beta);
    else
      launch_pdl(gdn_conv_split_kernel<E, O>, grid, dim3(256), 0, s, p, ld, state, w, static_cast<const E*>(ba.p), ldb,
                 a, dt, T, q, k, v, g, beta);
    Q27_CUDA(cudaGetLastError());
    launch_pdl(gdn_state_kernel<E>, dim3(blocks(M::kConvDim, 256)), dim3(256), 0, s, p, ld, state, T);
  });
  Q27_CUDA(cudaGetLastError());
}
template void gdn_conv_split(FMat, int, float*, const float*, FMat, int, const float*, const float*, int, float*, float*,
                             float*, float*, float*, cudaStream_t);
template void gdn_conv_split(FMat, int, float*, const float*, FMat, int, const float*, const float*, int, bf16*, bf16*,
                             bf16*, float*, float*, cudaStream_t);

void gdn_conv_state(FMat qkv, int ld, float* state, int T, cudaStream_t s) {
  by_type(qkv, [&](auto* p) {
    using E = std::decay_t<decltype(*p)>;
    launch_pdl(gdn_state_kernel<E>, dim3(blocks(M::kConvDim, 256)), dim3(256), 0, s, p, ld, state, T);
  });
  Q27_CUDA(cudaGetLastError());
}

void gdn_prep(const float* qkv, int ld, const float* state, float* state_out, float* raw, const float* w,
              const float* ba, int ldb, const float* a, const float* dt, int T, float* q, float* k, float* v, float* g,
              float* beta, cudaStream_t s) {
  if (T == 0) return;
  if (T > 1 && state != state_out) {  // (a verify block: a block per (head, token) instead of a loop over the tokens)
    launch_pdl(gdn_prep_rows_kernel, dim3(M::kKHeads + M::kVHeads, T), dim3(256), 0, s, qkv, ld, state, state_out,
               raw, w, ba, ldb, a, dt, T, q, k, v, g, beta);
    Q27_CUDA(cudaGetLastError());
    return;
  }
  launch_pdl(gdn_prep_kernel, dim3(M::kKHeads + M::kVHeads), dim3(256), 0, s, qkv, ld, state, state_out, raw, w, ba,
             ldb, a, dt, T, q, k, v, g, beta);
  Q27_CUDA(cudaGetLastError());
}

void gdn_lanes_step(const GdnLanesStep& p, cudaStream_t s, SsmType stype) {
  if (p.L.n == 0) return;
  switch (stype) {
    case SsmType::kF32: launch_pdl(gdn_lanes_step_kernel<float>, dim3(M::kVHeads, kCb, p.L.n), dim3(256), 0, s, p); break;
    case SsmType::kF16: launch_pdl(gdn_lanes_step_kernel<__half>, dim3(M::kVHeads, kCb, p.L.n), dim3(256), 0, s, p); break;
    case SsmType::kBf16: launch_pdl(gdn_lanes_step_kernel<__nv_bfloat16>, dim3(M::kVHeads, kCb, p.L.n), dim3(256), 0, s, p); break;
  }
  Q27_CUDA(cudaGetLastError());
}
int gdn_lanes_step_rows() { return kStepT; }

bool gdn_step(const GdnStep& p, cudaStream_t s, SsmType stype) {
  if (p.T < 1 || p.T > kStepT) return false;
  switch (stype) {
    case SsmType::kF32: launch_pdl(gdn_step_kernel<float>, dim3(M::kVHeads), dim3(kStepWarps * 32), 0, s, p); break;
    case SsmType::kF16: launch_pdl(gdn_step_kernel<__half>, dim3(M::kVHeads), dim3(kStepWarps * 32), 0, s, p); break;
    case SsmType::kBf16: launch_pdl(gdn_step_kernel<__nv_bfloat16>, dim3(M::kVHeads), dim3(kStepWarps * 32), 0, s, p); break;
  }
  Q27_CUDA(cudaGetLastError());
  return true;
}

void gdn_prep_lanes(const float* qkv, int ld, const GdnLanes& L, float* raw, const float* w, const float* ba, int ldb,
                    const float* a, const float* dt, float* q, float* k, float* v, float* g, float* beta,
                    cudaStream_t s) {
  if (L.n == 0) return;
  launch_pdl(gdn_prep_lanes_kernel, dim3(M::kKHeads + M::kVHeads, L.n), dim3(256), 0, s, qkv, ld, L, raw, w, ba, ldb,
             a, dt, q, k, v, g, beta);
  Q27_CUDA(cudaGetLastError());
}

void gdn_prep_lanes_par(const float* qkv, int ld, const GdnLanes& L, float* raw, const float* w, const float* ba,
                        int ldb, const float* a, const float* dt, float* q, float* k0, float* k1, float* v0, float* v1,
                        float* g0, float* g1, float* b0, float* b1, const GdnPrev* prev, cudaStream_t s) {
  if (L.n == 0) return;
  launch_pdl(gdn_prep_lanes_par_kernel, dim3(M::kKHeads + M::kVHeads, L.n), dim3(256), 0, s, qkv, ld, L, raw, w, ba, ldb,
             a, dt, q, k0, k1, v0, v1, g0, g1, b0, b1, prev);
  Q27_CUDA(cudaGetLastError());
}

void gdn_out_norm(const float* o, const float* z, int ldz, const float* w, int T, float eps, int8_t* q, float2* ds,
                  cudaStream_t s) {
  launch_pdl(gdn_out_norm_kernel, dim3(T, M::kVHeads), dim3(M::kVDim), 0, s, o, z, ldz, w, eps, q, ds);
  Q27_CUDA(cudaGetLastError());
}

Rows Rows::one(int T, const int* pos, const int* pt, Mrope mr) {
  Rows r;
  r.n = 1, r.k[0] = T, r.pos[0] = pos, r.pt[0] = pt, r.mr[0] = mr;
  return r;
}

void norm_rope(FMat x, int64_t ldx, int hstride, int H, int D, const float* w, const Rows& R, float eps,
               float* out, cudaStream_t s) {
  Q27_CHECK(D % 32 == 0 && D <= 256 && D >= M::kRotaryDim, "norm_rope: D");
  if (R.rows() == 0) return;
  by_type(x, [&](auto* p) {
    if constexpr (std::is_same_v<std::decay_t<decltype(*p)>, bf16>)
      if (D == 256 && R.n == 1)
        return launch_pdl(norm_rope16_kernel, dim3((R.rows() + kNrTile - 1) / kNrTile, H), dim3(64), 0, s, p, ldx,
                          hstride, H, R.rows(), w, R, eps, out);
    launch_pdl(norm_rope_kernel<std::decay_t<decltype(*p)>>, dim3(R.rows(), H), dim3(D), 0, s, p, ldx, hstride, H, D, w,
               R, eps, out);
  });
  Q27_CUDA(cudaGetLastError());
}

template <int KF, int VF>
void pair_smem_once() {
  static const bool set = [] {
    Q27_CUDA(cudaFuncSetAttribute(qsa_attn_pair_kernel<KF, VF>, cudaFuncAttributeMaxDynamicSharedMemorySize, kMmaSmem));
    return true;
  }();
  (void)set;
}

// The kernel template of a KvType: f(KF, VF) with the K / V formats as integral constants.
template <class F>
void kv_dispatch(KvType t, F&& f) {
  switch (t) {
    case KvType::BF16: f(std::integral_constant<int, kF16>{}, std::integral_constant<int, kF16>{}); break;
    case KvType::FP8: f(std::integral_constant<int, kF8>{}, std::integral_constant<int, kF8>{}); break;
    case KvType::NVFP4: f(std::integral_constant<int, kF4>{}, std::integral_constant<int, kF4>{}); break;
    case KvType::FP8_NVFP4: f(std::integral_constant<int, kF8>{}, std::integral_constant<int, kF4>{}); break;
  }
}

// (a function, not a lambda in kv_store's: MSVC does not take KF and VF there)
template <int KF, int VF>
void kv_store_t(const float* k, FMat v, int ldv, const Rows& R, uint8_t* kc, uint8_t* vc, cudaStream_t s) {
  by_type(v, [&](auto* p) {
    launch_pdl(kv_store_kernel<KF, VF, std::decay_t<decltype(*p)>>, dim3(R.rows(), M::kKvHeads), dim3(M::kHeadDim), 0,
               s, k, p, ldv, R, kc, vc);
  });
}

void kv_store(const float* k, FMat v, int ldv, const Rows& R, uint8_t* kc, uint8_t* vc, KvType kv,
              cudaStream_t s) {
  if (R.rows() == 0) return;
  kv_dispatch(kv, [&](auto KF, auto VF) { kv_store_t<KF, VF>(k, v, ldv, R, kc, vc, s); });
  Q27_CUDA(cudaGetLastError());
}

// The kernel template of an IdxType: f(RF, PF) with the raw / pooled formats as integral constants.
template <class F>
void idx_dispatch(IdxType t, F&& f) {
  constexpr int F32 = int(IdxType::F32), B16 = int(IdxType::BF16), E4 = int(IdxType::FP8);
  switch (t) {
    case IdxType::F32: f(std::integral_constant<int, F32>{}, std::integral_constant<int, F32>{}); break;
    case IdxType::BF16: f(std::integral_constant<int, B16>{}, std::integral_constant<int, B16>{}); break;
    case IdxType::FP8: f(std::integral_constant<int, E4>{}, std::integral_constant<int, B16>{}); break;
  }
}

void idx_store(const float* k, const Rows& R, void* raw, const float* w, float eps, void* pooled, IdxType it,
               cudaStream_t s) {
  const int T = R.rows();
  if (T == 0) return;
  idx_dispatch(it, [&](auto RF, auto PF) {
    launch_pdl(idx_raw_kernel<RF>, dim3(blocks(int64_t(T) * M::kIdxDim, 256)), dim3(256), 0, s, k, T, R, raw);
    Q27_CUDA(cudaGetLastError());
    launch_pdl(idx_pool_kernel<RF, PF>, dim3(R.kmax() / M::kGroup + 1, R.n), dim3(M::kIdxDim), 0, s,
               static_cast<const void*>(raw), R, w, eps, pooled);
    Q27_CUDA(cudaGetLastError());
  });
}

namespace {
constexpr size_t kSelWsBytes = size_t(64) << 20;
}

size_t qsa_select_ws_bytes(int T, int L) {
  const size_t row = (size_t(L / M::kGroup) + 1) * 4;
  return std::max(row, std::min(size_t(T) * row, kSelWsBytes));
}

template <int PF>
void qsa_select_t(const float* q, const void* pooled, const Rows& R, int L, int32_t* sel, int32_t* nsel, float* ws,
                  cudaStream_t s) {
  const int T = R.rows();
  if (T == 0) return;
  const int64_t stride = L / M::kGroup + 1;  // floats per row (the groups of the longest row, and one)
  const int rows = int(std::max<int64_t>(1, std::min<int64_t>(T, int64_t(kSelWsBytes) / (stride * 4))));
  if (R.kmax() <= kAttnSplitMax || R.steps) {
    // At long contexts a wide batch can exceed the score workspace. Keep
    // global row indices for lane lookup but reuse the workspace per chunk.
    static const int cap = [] {
      const char* e = getenv("QWEN4_QSA_SCORE_BLOCKS");  // (0: a block per 64 groups of the KV pool)
      return e && *e ? atoi(e) : 64;
    }();
    const int blocks = (L / M::kGroup + 63) / 64;
    for (int t0 = 0; t0 < T; t0 += rows) {
      const int n = std::min(rows, T - t0);
      const int grid = cap > 0 && n >= 16 ? std::min(cap, blocks) : blocks;
      auto score = grid < blocks ? qsa_score_kernel<PF, true> : qsa_score_kernel<PF>;
      launch_pdl(score, dim3(unsigned(grid), unsigned(n)), dim3(256), 0, s, q,
                 pooled, t0, R, ws, stride);
      launch_pdl(qsa_select_kernel<PF>, dim3(n), dim3(kSelThreads), 0, s, q, pooled, t0, R, sel, nsel, ws, stride, true);
    }
    return;
  }
  Q27_CHECK(R.n == 1, "qsa_select: many tokens of one sequence only");
  const int* pos = R.pos[0];
  const int* pt = R.pt[0];
  for (int t0 = 0; t0 < T; t0 += rows) {  // many tokens: the scores as a GEMM (qsa_score_many_kernel), then selections
    const int n = std::min(rows, T - t0);
    launch_pdl(qsa_score_many_kernel<PF>, dim3(unsigned((L / M::kGroup + kLinBN - 1) / kLinBN),
                                           unsigned((n * M::kIdxHeads + kLinBM - 1) / kLinBM)),
               dim3(256), 0, s, q, pooled, t0, n, pos, ws, stride, pt);
    Q27_CUDA(cudaGetLastError());
    launch_pdl(qsa_select_kernel<PF>, dim3(n), dim3(kSelThreads), 0, s, q, pooled, t0, R, sel, nsel, ws, stride, true);
    Q27_CUDA(cudaGetLastError());
  }
}

void bulk_select(const float* q, const void* pooled, IdxType it, const Rows& R, int end, int L, int32_t* sel,
                 int32_t* nsel, float* ws, cudaStream_t s) {
  Q27_CHECK(R.n == 1, "bulk_select: one sequence");
  const int T = R.rows(), groups = end / M::kGroup;
  const int64_t stride = (groups + kScG - 1) / kScG * kScG;
  uint16_t* keys = reinterpret_cast<uint16_t*>(ws);
  // (the workspace holds a row of L / 4 + 1 fp32 keys at least: two rows of codes)
  const int64_t fit = int64_t(qsa_select_ws_bytes(T, L)) / 2 / std::max<int64_t>(stride, 1);
  const int rows = fit >= kScT ? int(std::min<int64_t>(T, fit / kScT * kScT)) : int(std::max<int64_t>(1, fit));
  for (int t0 = 0; t0 < T; t0 += rows) {
    const int n = std::min(rows, T - t0);
    if (groups > M::kSelGroups) {
      const dim3 grid(unsigned(stride / kScG), unsigned((n + kScT - 1) / kScT));
      idx_dispatch(it, [&](auto, auto PF) {
        launch_pdl(bulk_score_kernel<PF>, grid, dim3(kScT * 8), 0, s, q, pooled, t0, n, R.pos[0], keys, stride, R.pt[0]);
      });
      Q27_CUDA(cudaGetLastError());
    }
    launch_pdl(bulk_select_kernel, dim3(n), dim3(kSelThreads), 0, s, keys, stride, t0, R.pos[0], sel, nsel);
    Q27_CUDA(cudaGetLastError());
  }
}

void qsa_select(const float* q, const void* pooled, IdxType it, const Rows& R, int L, int32_t* sel, int32_t* nsel,
                float* ws, cudaStream_t s) {
  idx_dispatch(it, [&](auto, auto PF) { qsa_select_t<PF>(q, pooled, R, L, sel, nsel, ws, s); });
}

namespace {
// The partials of many tokens of one sequence, one split each. fp8: FP8 K / V by the E4M3 kernel.
void qsa_attn_many(const float* q, const uint8_t* kc, const uint8_t* vc, KvType kv, const int32_t* sel,
                   const int32_t* nsel, const Rows& R, bool fp8, float* ws, cudaStream_t s) {
  Q27_CHECK(R.n == 1 && sel, "qsa_attention: many tokens require an index selection for a single sequence");
  const int T = R.rows();
  const dim3 grid((T + 1) / 2, M::kKvHeads);
  if (fp8 && kv == KvType::FP8) {
    launch_pdl(qsa_attn_pair_fp8_kernel, grid, dim3(128), 0, s, q, kc, vc, sel, nsel, T, R.pos[0], ws, R.pt[0]);
  } else {
    kv_dispatch(kv, [&](auto KF, auto VF) {
      pair_smem_once<KF, VF>();
      launch_pdl(qsa_attn_pair_kernel<KF, VF>, grid, dim3(128), kMmaSmem, s, q, kc, vc, sel, nsel, T, R.pos[0], ws,
                 R.pt[0]);
    });
  }
  Q27_CUDA(cudaGetLastError());
}
}  // namespace

void bulk_attention(const float* q, FMat qg, int ldg, const uint8_t* kc, const uint8_t* vc, KvType kv,
                    const int32_t* sel, const int32_t* nsel, const Rows& R, int8_t* o, float* os, float* ws,
                    cudaStream_t s) {
  qsa_attn_many(q, kc, vc, kv, sel, nsel, R, true, ws, s);
  bulk_attn_out(ws, qg, ldg, R.rows(), o, os, s);
}

void qsa_attention(const float* q, const float* qg, int ldg, const uint8_t* kc, const uint8_t* vc, KvType kv,
                   const int32_t* sel, const int32_t* nsel, const Rows& R, int8_t* qo, float2* ds, float* ws,
                   cudaStream_t s) {
  const int T = R.rows();
  if (T == 0) return;
  const int splits = R.kmax() <= kAttnSplitMax || R.steps ? kAttnSplits : 1;  // (as each lane alone)
  if (splits > 1) {
    kv_dispatch(kv, [&](auto KF, auto VF) {
      auto kernel = sel ? qsa_attn_steps_kernel<KF, VF, false> : qsa_attn_steps_kernel<KF, VF, true>;
      const int groups = sel ? T : R.n * blocks(R.kmax(), kStepRows);
      launch_pdl(kernel, dim3(groups, M::kKvHeads, splits), dim3(256), 0, s, q, kc, vc, sel, nsel, R, ws);
    });
  } else {
    qsa_attn_many(q, kc, vc, kv, sel, nsel, R, false, ws, s);
  }
  Q27_CUDA(cudaGetLastError());
  launch_pdl(qsa_attn_combine_kernel, dim3(T, M::kHeads), dim3(M::kHeadDim), 0, s, ws, splits, qg, ldg, qo, ds, R);
  Q27_CUDA(cudaGetLastError());
}
namespace {
__global__ void qsa_page_hits_kernel(const int32_t* sel, const int32_t* nsel, int* counts) {
  const int t = blockIdx.x;
  for (int i = threadIdx.x; i < nsel[t]; i += blockDim.x)
    atomicAdd(&counts[sel[int64_t(t) * M::kSelGroups + i] / (kPageTokens / M::kGroup)], 1);
}
}  // namespace

void qsa_page_hits(const int32_t* sel, const int32_t* nsel, int T, int* counts, cudaStream_t s) {
  if (T > 0) qsa_page_hits_kernel<<<T, 256, 0, s>>>(sel, nsel, counts);
}

size_t qsa_attention_ws_bytes(int T, int lane_rows) {
  return size_t(std::max({kAttnSplitMax * kAttnSplits, T, lane_rows * kAttnSplits})) * M::kHeads * (M::kHeadDim + 2) *
         4;
}

namespace {
// One CTA of 256 threads: counts[e] += the assignments to expert e; uni[0] += the distinct experts, uni[1] += 1.
__global__ void moe_count_kernel(const int32_t* eids, int A, uint32_t* counts, unsigned long long* uni) {
  __shared__ int seen[M::kExperts];
  pdl_trigger();
  pdl_wait();
  for (int e = threadIdx.x; e < M::kExperts; e += blockDim.x) seen[e] = 0;
  __syncthreads();
  for (int a = threadIdx.x; a < A; a += blockDim.x) {
    const int e = eids[a];
    atomicAdd(&counts[e], 1u);
    seen[e] = 1;
  }
  __syncthreads();
  if (uni && threadIdx.x < 32) {
    int n = 0;
    for (int e = threadIdx.x; e < M::kExperts; e += 32) n += seen[e];
    n = __reduce_add_sync(0xffffffffu, n);
    if (threadIdx.x == 0 && uni) atomicAdd(&uni[0], (unsigned long long)n), atomicAdd(&uni[1], 1ull);
  }
}
}  // namespace

void moe_count(const int32_t* eids, int A, uint32_t* counts, unsigned long long* uni, cudaStream_t s) {
  if (A == 0) return;
  launch_pdl(moe_count_kernel, dim3(1), dim3(256), 0, s, eids, A, counts, uni);
  Q27_CUDA(cudaGetLastError());
}

void moe_route(const float* logits, int ld, int T, int32_t* ids, float* w, cudaStream_t s, const int32_t* perm,
               uint32_t* counts, int* now, int layer) {
  launch_pdl(moe_route_kernel, dim3(blocks(T, 4)), dim3(128), 0, s, logits, ld, T, ids, w, perm, counts, now, layer,
             static_cast<float*>(nullptr), 0);
  Q27_CUDA(cudaGetLastError());
}

size_t moe_router_ws_bytes(int T) { return size_t(kRtParts) * T * kRtPad * sizeof(float); }

void moe_router(const float* x, const bf16* w, int T, int32_t* ids, float* ew, float* gate, int gate_ld, float* ws,
                cudaStream_t s, const int32_t* perm, uint32_t* counts, int* now, int layer) {
  Q27_CHECK(T >= 1 && T <= kRtTokens, "moe_router: 1..64 tokens");
  launch_pdl(router_kernel, dim3(blocks(kRtPad, kRtRows), kRtParts), dim3(kRtRows * 2), 0, s, x, w, T, ws);
  launch_pdl(moe_route_kernel, dim3(blocks(T, 4)), dim3(128), 0, s, static_cast<const float*>(ws), kRtPad, T, ids, ew, perm,
             counts, now, layer, gate, gate_ld);
  Q27_CUDA(cudaGetLastError());
}

void moe_group(const int32_t* eids, int A, int topk, int E, int tile_rows, int max_tiles, int32_t* slot, int32_t* map,
               int4* tiles, cudaStream_t s) {
  launch_pdl(moe_group_kernel, dim3(1), dim3(kGroupThreads), size_t(3 * E) * 4, s, eids, A, topk, E, tile_rows,
             max_tiles, slot, map, tiles);
  Q27_CUDA(cudaGetLastError());
}

void gather_q8_1(const int8_t* q, const float2* ds, const int32_t* map, int n, int K, int8_t* dq, float2* dds,
                 cudaStream_t s) {
  if (n == 0) return;
  launch_pdl(gather_q8_1_kernel, dim3(blocks(int64_t(n) * (K / 16 + K / 32), 256)), dim3(256), 0, s, q, ds, map, n, K, dq, dds);
  Q27_CUDA(cudaGetLastError());
}

void hc_combine_moe(float* h, const float* ey, const int32_t* slot, const float* w, const float* sh, const float* sg,
                    int sgld, const float* lo, int ld, int T, cudaStream_t s) {
  if (T == 0) return;
  launch_pdl(hc_combine_moe_kernel, dim3(blocks(int64_t(T) * kD, 256)), dim3(256), 0, s, h, ey, slot, w, sh, sg, sgld, lo, ld, T);
  Q27_CUDA(cudaGetLastError());
}

void window_ids(int32_t* ids, int n, int lead, cudaStream_t s) {
  launch_pdl(window_ids_kernel, dim3(blocks(n, 128)), dim3(128), 0, s, ids, n, lead);
  Q27_CUDA(cudaGetLastError());
}

void add_pos(int* pos, int T, cudaStream_t s) {
  launch_pdl(add_pos_kernel, dim3(1), dim3(1), 0, s, pos, T);
  Q27_CUDA(cudaGetLastError());
}

void top1_logsoftmax(const float* logits, int V, int32_t* id, float* logp, float* ws, cudaStream_t s) {
  top1_logsoftmax_rows(logits, 1, V, id, logp, 1, ws, s);
}

void top1_logsoftmax_rows(const float* logits, int rows, int V, int32_t* id, float* logp, int stride, float* ws,
                          cudaStream_t s) {
  float4* part = reinterpret_cast<float4*>(ws);
  launch_pdl(top1_part_kernel, dim3(kTop1Blocks, rows), dim3(256), 0, s, logits, V, part);
  Q27_CUDA(cudaGetLastError());
  launch_pdl(top1_final_kernel, dim3(rows), dim3(128), 0, s, part, id, logp, stride);
  Q27_CUDA(cudaGetLastError());
}

size_t top1_logsoftmax_ws_bytes(int rows) { return size_t(rows) * kTop1Blocks * sizeof(float4); }

// ---------------------------------------------------------------- DFlash 2 drafter

namespace {

using DF = Qwen4DFlash2;

__global__ void df_post_kernel(const int32_t* drafts, const float* conf, int32_t* host) {
  pdl_trigger();
  pdl_wait();
  volatile int32_t* o = host;
  for (int i = 0; i < DF::kDraft; i++) o[i] = drafts[i], o[DF::kDraft + i] = __float_as_int(conf[i]);
  __threadfence_system();
  o[2 * DF::kDraft] = o[2 * DF::kDraft] + 1;
}

// host: a count of the results posted, then out itself.
__global__ void df_chain_kernel(const int32_t* out, int pos, int32_t* anchor, int* pos_d, int32_t* host) {
  pdl_trigger();
  pdl_wait();
  const int m = out[0];
  *anchor = out[m], *pos_d = pos + m;
  volatile int32_t* o = host;
  for (int i = 0; i <= m; i++) o[1 + i] = out[i];
  __threadfence_system();
  o[0] = o[0] + 1;
}

__global__ void df_conv_kernel(const float* h, const float* coef, int side, const float* base, int T, float* out,
                               bool acc, int blk) {
  pdl_trigger();
  pdl_wait();
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= int64_t(T) * DF::kHidden) return;
  const int n = int(i / DF::kHidden), d = int(i % DF::kHidden), g = d / DF::kConvGroup;
  const float* cf = coef + int64_t(n) * DF::kCoef + side * 2 * DF::kGroups;
  const float c0 = base[(side * 2 + 0) * DF::kHidden + d] + cf[g];
  const float c1 = base[(side * 2 + 1) * DF::kHidden + d] + cf[DF::kGroups + g];
  float v = c0 * h[i];
  if (n % blk > 0) v += c1 * h[i - DF::kHidden];
  out[i] = acc ? out[i] + v : v;
}

__device__ __forceinline__ void bf16x8(const bf16* p, float* v) {
  const uint4 r = __ldg(reinterpret_cast<const uint4*>(p));
  const bf16* b = reinterpret_cast<const bf16*>(&r);
#pragma unroll
  for (int j = 0; j < 8; j++) v[j] = __bfloat162float(b[j]);
}

// One sequence's block (T <= 8 rows h [T][2048]) in fewer, larger kernels: a chain of small ones costs its latencies (about
// 2 us each), not its work. CTA b: kO outputs of the BF16 matrix w for every row (y [T][N], rows of w: out_row), and the
// 32 inputs from 32 b on quantized to q8_1 (q, ds), warp t row t.
//   kConv: w is a convolution's kernel_projection; the outputs are the coefficients of the groups 2 b and 2 b + 1 (both
//     sides), and what is quantized is df_conv's side 0 of h by them (base: its 4 rows).
//   else: the outputs kO b .. (the selector's hidden projection), and h itself.
template <int kO, bool kConv>
__global__ void __launch_bounds__(256) df_proj_quant_kernel(const float* h, const bf16* w, const float* base, int T,
                                                            float* y, int N, int8_t* q, float2* ds) {
  pdl_trigger();
  pdl_wait();
  constexpr int kT = DF::kBlock, K = DF::kHidden, kN = kO * kT;
  static_assert(kN == 64 || kN == 32);
  static_assert(K == 8 * 32 * 8);
  __shared__ float red[8][kN], sum[kN];
  const int b = blockIdx.x, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  auto out_row = [&](int o) { return kConv ? (o / 2) * DF::kGroups + 2 * b + o % 2 : kO * b + o; };
  const float* own = h + int64_t(warp) * K + b * 32 + lane;
  const float h0 = warp < T ? *own : 0.f, h1 = kConv && warp > 0 && warp < T ? own[-K] : 0.f;
  // the products: warp and lane an eighth of a 256th of the inputs each
  const int k = warp * 256 + lane * 8;
  float wv[kO][8], v[kN];
#pragma unroll
  for (int o = 0; o < kO; o++) bf16x8(w + int64_t(out_row(o)) * K + k, wv[o]);
#pragma unroll
  for (int t = 0; t < kT; t++) {
    float4 a = {}, c = {};
    if (t < T) a = *reinterpret_cast<const float4*>(h + t * K + k), c = *reinterpret_cast<const float4*>(h + t * K + k + 4);
#pragma unroll
    for (int o = 0; o < kO; o++)
      v[o * kT + t] = wv[o][0] * a.x + wv[o][1] * a.y + wv[o][2] * a.z + wv[o][3] * a.w + wv[o][4] * c.x + wv[o][5] * c.y +
                      wv[o][6] * c.z + wv[o][7] * c.w;
  }
  warp_sums<kN, 16>(v, lane);
#pragma unroll
  for (int i = 0; i < kN / 32; i++) red[warp][lane * (kN / 32) + i] = v[i];
  __syncthreads();
  if (threadIdx.x < kN) {
    const int i = threadIdx.x;
    float s = 0.f;
#pragma unroll
    for (int j = 0; j < 8; j++) s += red[j][i];
    sum[i] = s;
    if (i % kT < T) y[int64_t(i % kT) * N + out_row(i / kT)] = s;
  }
  __syncthreads();
  if (warp >= T) return;
  float x = h0;
  if constexpr (kConv) {
    const int d = b * 32 + lane, j = lane / 16;
    x = (base[d] + sum[j * kT + warp]) * h0;
    if (warp > 0) x += (base[K + d] + sum[(2 + j) * kT + warp]) * h1;
  }
  q8_1_warp(x, q + int64_t(warp) * K + b * 32 + lane, ds + int64_t(warp) * (K / 32) + b);
}

// df_conv's side 1 of y added to x, then rms_rows of the new x by w for the rows from `skip` on (packed). CTA a row.
__global__ void __launch_bounds__(256) df_conv_norm_kernel(const float* y, const float* coef, const float* base, float* x,
                                                           const float* w, float eps, int skip, float* out) {
  pdl_trigger();
  pdl_wait();
  constexpr int K = DF::kHidden, J = K / 1024;
  const int n = blockIdx.x, tid = threadIdx.x;
  const float* cf = coef + int64_t(n) * DF::kCoef + 2 * DF::kGroups;
  auto at = [&](const float* p, int j) { return reinterpret_cast<const float4*>(p)[j * 256 + tid]; };
  float4 v[J];
  float ss = 0.f;
#pragma unroll
  for (int j = 0; j < J; j++) {
    const int g = (j * 1024 + tid * 4) / DF::kConvGroup;
    const float c0 = cf[g], c1 = cf[DF::kGroups + g];
    const float4 a = at(y + int64_t(n) * K, j), b0 = at(base + 2 * K, j), b1 = at(base + 3 * K, j), o = at(x + int64_t(n) * K, j);
    const float4 p = n > 0 ? at(y + int64_t(n - 1) * K, j) : float4{};
    v[j] = make_float4(o.x + (b0.x + c0) * a.x + (b1.x + c1) * p.x, o.y + (b0.y + c0) * a.y + (b1.y + c1) * p.y,
                       o.z + (b0.z + c0) * a.z + (b1.z + c1) * p.z, o.w + (b0.w + c0) * a.w + (b1.w + c1) * p.w);
    reinterpret_cast<float4*>(x + int64_t(n) * K)[j * 256 + tid] = v[j];
    ss += v[j].x * v[j].x + v[j].y * v[j].y + v[j].z * v[j].z + v[j].w * v[j].w;
  }
  const float inv = rsqrtf(block_sum(ss) / K + eps);
  if (n < skip) return;
#pragma unroll
  for (int j = 0; j < J; j++) {
    const float4 wv = at(w, j);
    reinterpret_cast<float4*>(out + int64_t(n - skip) * K)[j * 256 + tid] =
        make_float4(v[j].x * inv * wv.x, v[j].y * inv * wv.y, v[j].z * inv * wv.z, v[j].w * inv * wv.w);
  }
}

// RMSNorm over 128 then RoPE (NeoX halves of the whole head) of one head row; thread d.
__device__ __forceinline__ float df_norm_rope(float x, const float* w, int pos, float* xs) {
  const int d = threadIdx.x;
  const float ss = block_sum(x * x);
  x = x * rsqrtf(ss / DF::kHeadDim + DF::kEps) * w[d];
  xs[d] = x;
  __syncthreads();
  constexpr int half = DF::kHeadDim / 2;
  const float inv_freq = 1.f / powf(DF::kRopeTheta, float(2 * (d % half)) / float(DF::kHeadDim));
  const float f = float(pos) * inv_freq;
  const float rot = d < half ? -xs[d + half] : xs[d - half];
  return x * cosf(f) + rot * sinf(f);
}

template <DfRingType RT>
__device__ __forceinline__ void df_ring_store(void* ring, int64_t c, float v) {
  if constexpr (RT == DfRingType::kF16)
    static_cast<__half*>(ring)[c] = __float2half_rn(v);
  else
    static_cast<float*>(ring)[c] = v;
}

template <DfRingType RT>
__device__ __forceinline__ float4 df_ring_load4(const void* ring, int64_t c) {
  if constexpr (RT == DfRingType::kF16) {
    const uint2 u = *reinterpret_cast<const uint2*>(static_cast<const __half*>(ring) + c);
    const __half2 h0 = *reinterpret_cast<const __half2*>(&u.x);
    const __half2 h1 = *reinterpret_cast<const __half2*>(&u.y);
    const float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
    return make_float4(f0.x, f0.y, f1.x, f1.y);
  } else {
    return *reinterpret_cast<const float4*>(static_cast<const float*>(ring) + c);
  }
}

// Block (row t, head slot): slots < nq the query heads, then the key heads (with their values).
template <DfRingType RT>
__global__ void __launch_bounds__(DF::kHeadDim) df_qk_kernel(const float* x, int64_t ld, int nq, int koff, int voff,
                                                             const float* q_norm, const float* k_norm,
                                                             const int* pos_d, int pos_add, float* q, void* ring_k,
                                                             void* ring_v) {
  pdl_trigger();
  __shared__ float xs[DF::kHeadDim];
  const int t = blockIdx.x, slot = blockIdx.y, d = threadIdx.x;
  pdl_wait();
  const int pos = *pos_d + pos_add + t;
  const float* row = x + t * ld;
  if (slot < nq) {
    q[(int64_t(t) * nq + slot) * DF::kHeadDim + d] = df_norm_rope(row[slot * DF::kHeadDim + d], q_norm, pos, xs);
  } else {
    const int h = slot - nq;
    const float k = df_norm_rope(row[koff + h * DF::kHeadDim + d], k_norm, pos, xs);
    const int64_t c = (int64_t(pos % DF::kRing) * DF::kKvHeads + h) * DF::kHeadDim + d;
    df_ring_store<RT>(ring_k, c, k);
    df_ring_store<RT>(ring_v, c, row[voff + h * DF::kHeadDim + d]);
  }
}

template <DfRingType RT>
__global__ void __launch_bounds__(DF::kHeadDim) df_qk_lanes_kernel(const float* x, int64_t ld, int nq, int koff,
                                                                   int voff, const float* q_norm, const float* k_norm,
                                                                   DfLanes L, int B, float* q) {
  pdl_trigger();
  __shared__ float xs[DF::kHeadDim];
  const int t = blockIdx.x, slot = blockIdx.y, z = blockIdx.z, d = threadIdx.x;
  pdl_wait();
  const DfLanes& D = L.dev ? *L.dev : L;
  const int pos = *D.pos[z] + t;
  const int64_t r = int64_t(z) * B + t;
  const float* row = x + r * ld;
  if (slot < nq) {
    q[(r * nq + slot) * DF::kHeadDim + d] = df_norm_rope(row[slot * DF::kHeadDim + d], q_norm, pos, xs);
  } else {
    const int h = slot - nq;
    const float k = df_norm_rope(row[koff + h * DF::kHeadDim + d], k_norm, pos, xs);
    const int64_t c = (int64_t(pos % DF::kRing) * DF::kKvHeads + h) * DF::kHeadDim + d;
    df_ring_store<RT>(D.rk[z], c, k);
    df_ring_store<RT>(D.rv[z], c, row[voff + h * DF::kHeadDim + d]);
  }
}

// The drafter's causal sliding-window attention, as qsa_attn_steps_kernel: block (KV head, key split, sequence), a warp
// per row of the sequence's block (its 8 query heads of the KV head), K and V of 64 cells read once for all rows. The
// keys: positions lo .. p0 + 7 of a whole block (a trimmed block's rows are the same as the whole block's), cut every
// kStepCells; a row leaves out those past its own.
constexpr int kDfSplits = DF::kWindow / kStepCells;
constexpr int kDfPart = DF::kHeadDim + 4;
__device__ __forceinline__ int df_first_key(int p0) { return max(0, p0 + DF::kBlock - DF::kWindow); }

// 8 dims of a cell as f16.
template <DfRingType RT>
__device__ __forceinline__ uint4 df_ring_load8(const void* ring, int64_t c) {
  if constexpr (RT == DfRingType::kF16) return *reinterpret_cast<const uint4*>(static_cast<const __half*>(ring) + c);
  const float4* x = reinterpret_cast<const float4*>(static_cast<const float*>(ring) + c);
  const float4 u = x[0], v = x[1];
  return make_uint4(pack_f16(u.x, u.y), pack_f16(u.z, u.w), pack_f16(v.x, v.y), pack_f16(v.z, v.w));
}

template <DfRingType RT>
__global__ void __launch_bounds__(256) df_attn_kernel(const float* q, DfLanes L, int B, float* part, int64_t stride) {
  pdl_trigger();
  pdl_wait();
  constexpr int D = DF::kHeadDim, rep = DF::kHeads / DF::kKvHeads, kRow = D + 8, kTiles = kStepCells / kStepTile;
  static_assert(D == 128 && rep == 8 && DF::kBlock == 8);
  __shared__ __align__(16) __half ks[kStepTile][kRow], vs[kStepTile][kRow];
  __shared__ __align__(16) __half ps[DF::kBlock][rep][kStepTile];
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, c = lane % 4;
  const int kvh = blockIdx.x, sp = blockIdx.y, z = blockIdx.z;
  const DfLanes& X = L.dev ? *L.dev : L;
  const int p0 = *X.pos[z], first = df_first_key(p0) + sp * kStepCells, last = min(first + kStepCells, p0 + B);
  const int mine = p0 + warp;  // (the row's last key)
  const bool live = warp < B;
  uint32_t qb[D / 16][2];  // (the dims 32 c + 4 kk .. + 3 at step kk)
  if (live) {
    const float4* qh = reinterpret_cast<const float4*>(q + ((int64_t(z) * B + warp) * DF::kHeads + kvh * rep + g) * D + 32 * c);
#pragma unroll
    for (int kk = 0; kk < D / 16; kk++) {
      const float4 x = qh[kk];
      qb[kk][0] = pack_f16(x.x, x.y), qb[kk][1] = pack_f16(x.z, x.w);
    }
  }
  uint4 kr[kTiles], vr[kTiles];  // the thread's 8 values of a cell of each tile, all loads on their way at once
#pragma unroll
  for (int u = 0; u < kTiles; u++) {
    const int p = first + u * kStepTile + threadIdx.x / 16;
    kr[u] = vr[u] = make_uint4(0, 0, 0, 0);
    if (p < last) {
      const int64_t at = (int64_t(p % DF::kRing) * DF::kKvHeads + kvh) * D + threadIdx.x % 16 * 8;
      kr[u] = df_ring_load8<RT>(X.rk[z], at), vr[u] = df_ring_load8<RT>(X.rv[z], at);
    }
  }
  const float scale = rsqrtf(float(D));
  float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};  // (of heads 2 c and 2 c + 1)
  float acc[D / 16][4];
#pragma unroll
  for (int j = 0; j < D / 16; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
  const uint32_t va = uint32_t(__cvta_generic_to_shared(vs)) +
                      uint32_t(((lane % 8 + 8 * (lane / 16)) * kRow + 8 * (lane / 8 % 2)) * 2);
#pragma unroll 1
  for (int i0 = first; i0 < last; i0 += kStepTile) {
    __syncthreads();  // (the tile before is read)
    *reinterpret_cast<uint4*>(&ks[threadIdx.x / 16][threadIdx.x % 16 * 8]) = kr[0];
    *reinterpret_cast<uint4*>(&vs[threadIdx.x / 16][threadIdx.x % 16 * 8]) = vr[0];
#pragma unroll
    for (int u = 1; u < kTiles; u++) kr[u - 1] = kr[u], vr[u - 1] = vr[u];
    __syncthreads();
    if (!live) continue;
    float sc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int kk = 0; kk < D / 16; kk += 2) {
      const uint4 u = *reinterpret_cast<const uint4*>(&ks[g][32 * c + 4 * kk]);
      const uint4 v = *reinterpret_cast<const uint4*>(&ks[g + 8][32 * c + 4 * kk]);
      const uint32_t a0[4] = {u.x, v.x, u.y, v.y}, a1[4] = {u.z, v.z, u.w, v.w};
      mma_f16_16816(sc, a0, qb[kk]);
      mma_f16_16816(sc, a1, qb[kk + 1]);
    }
    step_softmax_sum<D>(sc, scale, i0 + g <= mine, i0 + g + 8 <= mine, m, l, ps[warp], va, acc);
  }
  if (!live) return;
#pragma unroll
  for (int b = 0; b < 2; b++) {
    float* o = part + z * stride + ((int64_t(sp) * B + warp) * DF::kHeads + kvh * rep + 2 * c + b) * kDfPart;
    if (g == 0) o[D] = m[b], o[D + 1] = l[b];
    if (first >= last) continue;
#pragma unroll
    for (int j = 0; j < D / 16; j++) o[16 * j + g] = acc[j][b], o[16 * j + g + 8] = acc[j][2 + b];
  }
}

// Block (row t, head h, sequence z), thread d: the splits' partials combined to out, or (oq) as q8_1.
__global__ void __launch_bounds__(DF::kHeadDim) df_attn_combine_kernel(const float* part, DfLanes L, int B, int64_t stride,
                                                                       float* out, int8_t* oq, float2* ods) {
  const int t = blockIdx.x, h = blockIdx.y, z = blockIdx.z, d = threadIdx.x;
  __shared__ float sm[kDfSplits], sl[kDfSplits];
  const int p0 = *(L.dev ? *L.dev : L).pos[z], used = (p0 + B - df_first_key(p0) + kStepCells - 1) / kStepCells;
  pdl_trigger();
  pdl_wait();
  auto at = [&](int sp) { return part + z * stride + ((int64_t(sp) * B + t) * DF::kHeads + h) * kDfPart; };
  if (d < kDfSplits) sm[d] = d < used ? at(d)[DF::kHeadDim] : -INFINITY, sl[d] = d < used ? at(d)[DF::kHeadDim + 1] : 0.f;
  float acc[kDfSplits];  // (all the loads on their way at once)
#pragma unroll
  for (int sp = 0; sp < kDfSplits; sp++) acc[sp] = sp < used ? at(sp)[d] : 0.f;
  __syncthreads();
  float mx = -INFINITY, l = 0.f, a = 0.f;
#pragma unroll
  for (int sp = 0; sp < kDfSplits; sp++) mx = fmaxf(mx, sm[sp]);
  __syncthreads();
  if (d < kDfSplits) sm[d] = expf(sm[d] - mx);
  __syncthreads();
#pragma unroll
  for (int sp = 0; sp < kDfSplits; sp++) l += sl[sp] * sm[sp], a += acc[sp] * sm[sp];
  const int64_t i = ((int64_t(z) * B + t) * DF::kHeads + h) * DF::kHeadDim + d;
  if (oq)
    q8_1_warp(a / l, oq + i, ods + i / 32);
  else
    out[i] = a / l;
}

// Top-16 of rows of logits [rows][V]: stage 1, block (chunk c, row r) over 2048 values (warp top-16s, merged) -> 16
// (value, id); stage 2, block r over the chunks' 16s (at most 128 chunks: 8 a thread). Order: value descending, then
// the lower id. 16 rounds of a block argmax.
constexpr int kDfTopChunk = 2048, kDfTopChunksMax = 128;
__device__ __forceinline__ bool df_better(float a, int ia, float b, int ib) { return a > b || (a == b && ia < ib); }
__device__ void df_block_top16(float (&v)[8], int (&id)[8], int nv, float* out_v, int32_t* out_i) {
  __shared__ float sv[8];
  __shared__ int si[8], sw[8];
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  for (int r = 0; r < DF::kSelK; r++) {
    float bv = -INFINITY;
    int bi = INT_MAX, bj = -1;
    for (int j = 0; j < nv; j++)
      if (df_better(v[j], id[j], bv, bi)) bv = v[j], bi = id[j], bj = j;
    float wv = bv;
    int wi = bi;
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, wv, o);
      const int oi = __shfl_xor_sync(0xffffffffu, wi, o);
      if (df_better(ov, oi, wv, wi)) wv = ov, wi = oi;
    }
    if (lane == 0) sv[warp] = wv, si[warp] = wi;
    __syncthreads();
    if (threadIdx.x == 0) {
      float b = sv[0];
      int bi2 = si[0];
      for (int w = 1; w < 8; w++)
        if (df_better(sv[w], si[w], b, bi2)) b = sv[w], bi2 = si[w];
      out_v[r] = b, out_i[r] = bi2, sw[0] = bi2;
    }
    __syncthreads();
    if (bj >= 0 && id[bj] == sw[0]) v[bj] = -INFINITY, id[bj] = INT_MAX;
    __syncthreads();
  }
}

// The warp's top-16 of its lanes' n values each (removed as taken) -> out (lane i < 16 holds entry i).
template <int N>
__device__ __forceinline__ void df_warp_top16(float (&v)[N], int (&id)[N], float& out_v, int& out_i) {
  const int lane = threadIdx.x % 32;
  out_v = -INFINITY, out_i = INT_MAX;
  for (int r = 0; r < DF::kSelK; r++) {
    float bv = -INFINITY;
    int bi = INT_MAX;
#pragma unroll
    for (int j = 0; j < N; j++)
      if (df_better(v[j], id[j], bv, bi)) bv = v[j], bi = id[j];
    float wv = bv;
    int wi = bi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, wv, o);
      const int oi = __shfl_xor_sync(0xffffffffu, wi, o);
      if (df_better(ov, oi, wv, wi)) wv = ov, wi = oi;
    }
    if (lane == r) out_v = wv, out_i = wi;
#pragma unroll
    for (int j = 0; j < N; j++)  // (ids are distinct: only the owner matches)
      if (id[j] == wi) v[j] = -INFINITY, id[j] = INT_MAX;
  }
}

// Stage 1, block (chunk c, row r) of 4 warps: each warp the top-16 of its 512 values (16 a lane), then warp 0 the
// top-16 of the 4 x 16.
__global__ void __launch_bounds__(128) df_top1_kernel(const float* logits, int V, float* pv, int32_t* pi) {
  pdl_trigger();
  pdl_wait();
  const int c = blockIdx.x, r = blockIdx.y, nc = gridDim.x, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int b = c * kDfTopChunk + warp * (kDfTopChunk / 4);
  const float* x = logits + int64_t(r) * V;
  float v[16];
  int id[16];
#pragma unroll
  for (int j = 0; j < 16; j++) {
    const int i = b + j * 32 + lane;
    v[j] = i < V ? x[i] : -INFINITY, id[j] = i < V ? i : INT_MAX;
  }
  float wv;
  int wi;
  df_warp_top16(v, id, wv, wi);
  __shared__ float sv[4 * DF::kSelK];
  __shared__ int si[4 * DF::kSelK];
  if (lane < DF::kSelK) sv[warp * DF::kSelK + lane] = wv, si[warp * DF::kSelK + lane] = wi;
  __syncthreads();
  if (warp != 0) return;
  float v2[2] = {sv[lane], sv[32 + lane]};
  int id2[2] = {si[lane], si[32 + lane]};
  df_warp_top16(v2, id2, wv, wi);
  if (lane < DF::kSelK) {
    pv[(int64_t(r) * nc + c) * DF::kSelK + lane] = wv;
    pi[(int64_t(r) * nc + c) * DF::kSelK + lane] = wi;
  }
}

__global__ void __launch_bounds__(256) df_top2_kernel(const float* pv, const int32_t* pi, int nc, float* out_v,
                                                      int32_t* out_i) {
  pdl_trigger();
  pdl_wait();
  const int r = blockIdx.x, N = nc * DF::kSelK;
  float v[8];
  int id[8];
  for (int j = 0; j < 8; j++) v[j] = -INFINITY, id[j] = INT_MAX;
  for (int j = 0; j < 8 && j * 256 + int(threadIdx.x) < N; j++) {
    v[j] = pv[int64_t(r) * N + j * 256 + threadIdx.x];
    id[j] = pi[int64_t(r) * N + j * 256 + threadIdx.x];
  }
  df_block_top16(v, id, 8, out_v + r * DF::kSelK, out_i + r * DF::kSelK);
}

__global__ void df_silu_mul_kernel(const float* gu, int T, float* out) {
  pdl_trigger();
  pdl_wait();
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= int64_t(T) * DF::kInter) return;
  const int64_t t = i / DF::kInter, j = i % DF::kInter;
  out[i] = siluf(gu[t * 2 * DF::kInter + j]) * gu[t * 2 * DF::kInter + DF::kInter + j];
}

// Block e: lattice[e][p][c] = unary[e][c] + sum_r pred[prev(e, p)][r] hp[e][r] succ[cand[e][c]][r], prev(0, .) the
// anchor (p = 0 only), prev(e, p) = cand[e - 1][p]. lead > 0: cand_i holds rows of a vocabulary window (window_id),
// which are the codebooks' too; the anchor is a token id, `lead` rows further.
__global__ void __launch_bounds__(256) df_lattice_kernel(const float* cand_v, const int32_t* cand_i, const float* hp,
                                                         const bf16* pred_cb, const bf16* succ_cb,
                                                         const int32_t* anchor, float* lattice,
                                                         int lead) {
  pdl_trigger();
  pdl_wait();
  constexpr int K = DF::kSelK, R = DF::kSelRank;
  __shared__ float s_succ[K][R], s_pred[K][R];
  const int e = blockIdx.x, tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  const int np = e == 0 ? 1 : K;
  const float hpv = hp[e * R + tid];
  for (int i = tid; i < K * R / 8; i += blockDim.x) {
    const int c = i / (R / 8), r8 = (i % (R / 8)) * 8;
    bf16x8(succ_cb + int64_t(cand_i[e * K + c]) * R + r8, &s_succ[c][r8]);
    if (c < np) {
      if (e == 0) {
        bf16x8(pred_cb + int64_t(*anchor + lead) * R + r8, &s_pred[c][r8]);
      } else {
        bf16x8(pred_cb + int64_t(cand_i[(e - 1) * K + c]) * R + r8, &s_pred[c][r8]);
      }
    }
  }
  __syncthreads();
  for (int p = 0; p < np; p++) s_pred[p][tid] *= hpv;
  __syncthreads();
  for (int pc = warp; pc < np * K; pc += blockDim.x / 32) {
    const int p = pc / K, c = pc % K;
    float acc = 0.f;
#pragma unroll
    for (int j = 0; j < R / 32; j++) acc += s_pred[p][lane + 32 * j] * s_succ[c][lane + 32 * j];
    acc = warp_sum(acc);
    if (lane == 0) lattice[(e * K + p) * K + c] = cand_v[e * K + c] + acc;
  }
}

// The greedy walk (one warp): at position e the best candidate of the row of the previous choice (ties: the lower
// index).
// conf (or null): the choices' shares of the softmax over their row's candidates.
__global__ void df_walk_kernel(const float* lattice, const int32_t* cand_i, int32_t* out, int nd,
                               int lead, float* conf) {
  pdl_trigger();
  pdl_wait();
  constexpr int K = DF::kSelK;
  const int lane = threadIdx.x;
  int prev = 0;
  for (int e = 0; e < nd; e++) {
    const float own = lane < K ? lattice[(e * K + prev) * K + lane] : -INFINITY;
    float v = own;
    int idx = lane;
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, v, o);
      const int oi = __shfl_xor_sync(0xffffffffu, idx, o);
      if (ov > v || (ov == v && oi < idx)) v = ov, idx = oi;
    }
    prev = idx;
    if (lane == 0) {
      const int32_t id = cand_i[e * K + idx];
      out[e] = lead ? window_id(id, lead) : id;
    }
    if (conf) {
      const float z = warp_sum(expf(own - v));
      if (lane == 0) conf[e] = 1.f / z;
    }
  }
}

}  // namespace

void df_post(const int32_t* drafts, const float* conf, int32_t* host, cudaStream_t s) {
  launch_pdl(df_post_kernel, dim3(1), dim3(1), 0, s, drafts, conf, host);
  Q27_CUDA(cudaGetLastError());
}

void df_chain(const int32_t* out, int pos, int32_t* anchor, int* pos_d, int32_t* host, cudaStream_t s) {
  launch_pdl(df_chain_kernel, dim3(1), dim3(1), 0, s, out, pos, anchor, pos_d, host);
  Q27_CUDA(cudaGetLastError());
}

void df_conv(const float* h, const float* coef, int side, const float* base, int T, float* out, bool acc,
             cudaStream_t s, int blk) {
  launch_pdl(df_conv_kernel, dim3(blocks(int64_t(T) * DF::kHidden, 256)), dim3(256), 0, s, h, coef, side, base, T, out,
             acc, blk > 0 ? blk : DF::kBlock);
  Q27_CUDA(cudaGetLastError());
}

void df_proj_conv_quant(const float* h, const bf16* w, const float* base, int T, float* coef, int8_t* q, float2* ds,
                        cudaStream_t s) {
  Q27_CHECK(T >= 1 && T <= DF::kBlock, "df_proj_conv_quant: 1..8 rows");
  launch_pdl(df_proj_quant_kernel<8, true>, dim3(DF::kHidden / 32), dim3(256), 0, s, h, w, base, T, coef, int(DF::kCoef), q, ds);
  Q27_CUDA(cudaGetLastError());
}

void df_proj_quant(const float* h, const bf16* w, int T, float* y, int8_t* q, float2* ds, cudaStream_t s) {
  static_assert(DF::kSelRank == 4 * (DF::kHidden / 32));
  Q27_CHECK(T >= 1 && T <= DF::kBlock, "df_proj_quant: 1..8 rows");
  launch_pdl(df_proj_quant_kernel<4, false>, dim3(DF::kHidden / 32), dim3(256), 0, s, h, w, static_cast<const float*>(nullptr),
             T, y, int(DF::kSelRank), q, ds);
  Q27_CUDA(cudaGetLastError());
}

void df_conv_norm(const float* y, const float* coef, const float* base, int T, float* x, const float* w, float eps, int skip,
                  float* out, cudaStream_t s) {
  launch_pdl(df_conv_norm_kernel, dim3(T), dim3(256), 0, s, y, coef, base, x, w, eps, skip, out);
  Q27_CUDA(cudaGetLastError());
}

void df_qk(const float* x, int64_t ld, int nq, int koff, int voff, const float* q_norm, const float* k_norm,
           const int* pos_d, int pos_add, int T, float* q, void* ring_k, void* ring_v, cudaStream_t s, DfRingType rt) {
  if (T == 0) return;
  const dim3 g(T, nq + DF::kKvHeads), b(DF::kHeadDim);
  if (rt == DfRingType::kF16)
    launch_pdl(df_qk_kernel<DfRingType::kF16>, g, b, 0, s, x, ld, nq, koff, voff, q_norm, k_norm, pos_d, pos_add, q,
               ring_k, ring_v);
  else
    launch_pdl(df_qk_kernel<DfRingType::kF32>, g, b, 0, s, x, ld, nq, koff, voff, q_norm, k_norm, pos_d, pos_add, q,
               ring_k, ring_v);
  Q27_CUDA(cudaGetLastError());
}

void df_qk_lanes(const float* x, int64_t ld, int nq, int koff, int voff, const float* q_norm, const float* k_norm,
                 const DfLanes& L, int B, float* q, cudaStream_t s, DfRingType rt) {
  if (L.n == 0 || B == 0) return;
  const dim3 g(B, nq + DF::kKvHeads, L.n), b(DF::kHeadDim);
  if (rt == DfRingType::kF16)
    launch_pdl(df_qk_lanes_kernel<DfRingType::kF16>, g, b, 0, s, x, ld, nq, koff, voff, q_norm, k_norm, L, B, q);
  else
    launch_pdl(df_qk_lanes_kernel<DfRingType::kF32>, g, b, 0, s, x, ld, nq, koff, voff, q_norm, k_norm, L, B, q);
  Q27_CUDA(cudaGetLastError());
}

void df_attn_lanes(const float* q, const DfLanes& L, int B, float* out, float* ws, cudaStream_t s, DfRingType rt,
                   int8_t* oq, float2* ods) {
  if (L.n == 0) return;
  Q27_CHECK(B >= 1 && B <= DF::kBlock, "df_attn_lanes: 1..8 rows");
  const int64_t stride = int64_t(df_attn_ws_floats());
  auto kernel = rt == DfRingType::kF16 ? df_attn_kernel<DfRingType::kF16> : df_attn_kernel<DfRingType::kF32>;
  launch_pdl(kernel, dim3(DF::kKvHeads, kDfSplits, L.n), dim3(256), 0, s, q, L, B, ws, stride);
  Q27_CUDA(cudaGetLastError());
  launch_pdl(df_attn_combine_kernel, dim3(B, DF::kHeads, L.n), dim3(DF::kHeadDim), 0, s, ws, L, B, stride, out, oq, ods);
  Q27_CUDA(cudaGetLastError());
}

void df_attn(const float* q, void* ring_k, void* ring_v, const int* pos_d, int T, float* out, float* ws, cudaStream_t s,
             DfRingType rt, int8_t* oq, float2* ods) {
  DfLanes L{};
  L.n = 1, L.pos[0] = pos_d, L.rk[0] = ring_k, L.rv[0] = ring_v;
  df_attn_lanes(q, L, T, out, ws, s, rt, oq, ods);
}

size_t df_attn_ws_floats() { return size_t(kDfSplits) * DF::kBlock * DF::kHeads * kDfPart; }

void df_top16(const float* logits, int rows, int V, float* vals, int32_t* ids, float* ws, cudaStream_t s) {
  const int nc = blocks(V, kDfTopChunk);
  Q27_CHECK(nc <= kDfTopChunksMax, "df_top16: V up to 128 x 2048");
  float* pv = ws;
  int32_t* pi = reinterpret_cast<int32_t*>(ws + size_t(rows) * nc * DF::kSelK);
  launch_pdl(df_top1_kernel, dim3(nc, rows), dim3(128), 0, s, logits, V, pv, pi);
  Q27_CUDA(cudaGetLastError());
  launch_pdl(df_top2_kernel, dim3(rows), dim3(256), 0, s, pv, pi, nc, vals, ids);
  Q27_CUDA(cudaGetLastError());
}

size_t df_top16_ws_floats(int rows) { return size_t(rows) * kDfTopChunksMax * DF::kSelK * 2; }

void df_silu_mul(const float* gu, int T, float* out, cudaStream_t s) {
  launch_pdl(df_silu_mul_kernel, dim3(blocks(int64_t(T) * DF::kInter, 256)), dim3(256), 0, s, gu, T, out);
  Q27_CUDA(cudaGetLastError());
}

void df_select(const float* cand_v, const int32_t* cand_i, const float* hp, const bf16* pred_cb, const bf16* succ_cb,
               const int32_t* anchor, float* lattice, int32_t* out, cudaStream_t s, int nd, int lead,
               float* conf) {
  launch_pdl(df_lattice_kernel, dim3(nd), dim3(256), 0, s, cand_v, cand_i, hp, pred_cb, succ_cb, anchor,
             lattice, lead);
  Q27_CUDA(cudaGetLastError());
  launch_pdl(df_walk_kernel, dim3(1), dim3(32), 0, s, lattice, cand_i, out, nd, lead, conf);
  Q27_CUDA(cudaGetLastError());
}

namespace {
__global__ void df_lanes_ids_kernel(const int32_t* anc, int n, int B, int32_t mask, int32_t* lids) {
  pdl_trigger();
  pdl_wait();
  const int i = threadIdx.x;
  if (i < n * B) lids[i] = i % B == 0 ? anc[i / B] : mask;
}

__global__ void df_lanes_rows_kernel(const int32_t* lids, int B, const int32_t* drafts, int nd, DfLaneRows L, int n,
                                     int32_t* ids) {
  pdl_trigger();
  pdl_wait();
  const DfLaneRows& D = L.dev ? *L.dev : L;
  const int z = threadIdx.x / 32, i = threadIdx.x % 32;
  if (z >= n) return;
  if (i == 0) ids[D.r[z]] = lids[z * B];
  if (i < D.D[z]) ids[D.r[z] + 1 + i] = drafts[z * nd + i];
}
}  // namespace

void df_lanes_ids(const int32_t* anc, int n, int B, int32_t mask, int32_t* lids, cudaStream_t s) {
  Q27_CHECK(n * B <= 1024, "df_lanes_ids: at most 1024 rows");
  launch_pdl(df_lanes_ids_kernel, dim3(1), dim3(n * B), 0, s, anc, n, B, mask, lids);
  Q27_CUDA(cudaGetLastError());
}

void df_lanes_rows(const int32_t* lids, int B, const int32_t* drafts, int nd, const DfLaneRows& L, int n, int32_t* ids,
                   cudaStream_t s) {
  Q27_CHECK(n <= kMaxLanes && nd <= 32, "df_lanes_rows: lanes / drafts");
  launch_pdl(df_lanes_rows_kernel, dim3(1), dim3(32 * n), 0, s, lids, B, drafts, nd, L, n, ids);
  Q27_CUDA(cudaGetLastError());
}

// Batched lattice across n lanes: blockIdx.x = e (0..nd-1), blockIdx.y = z (0..n-1).
__global__ void __launch_bounds__(256) df_lattice_lanes_kernel(const float* cand_v, const int32_t* cand_i,
                                                               const float* hp, const bf16* pred_cb,
                                                               const bf16* succ_cb, const int32_t* ids, int B, int nd,
                                                               float* lattice, int lead) {
  pdl_trigger();
  pdl_wait();
  constexpr int K = DF::kSelK, R = DF::kSelRank;
  __shared__ float s_succ[K][R], s_pred[K][R];
  const int e = blockIdx.x, z = blockIdx.y, tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  const size_t c0 = size_t(z) * nd;
  const float* cv = cand_v + c0 * K;
  const int32_t* ci = cand_i + c0 * K;
  const float* h = hp + c0 * R;
  const int32_t* anchor = ids + size_t(z) * B;
  float* lat = lattice + size_t(z) * DF::kDraft * K * K;
  const int np = e == 0 ? 1 : K;
  const float hpv = h[e * R + tid];
  for (int i = tid; i < K * R / 8; i += blockDim.x) {
    const int c = i / (R / 8), r8 = (i % (R / 8)) * 8;
    bf16x8(succ_cb + int64_t(ci[e * K + c]) * R + r8, &s_succ[c][r8]);
    if (c < np) {
      if (e == 0) {
        bf16x8(pred_cb + int64_t(*anchor + lead) * R + r8, &s_pred[c][r8]);
      } else {
        bf16x8(pred_cb + int64_t(ci[(e - 1) * K + c]) * R + r8, &s_pred[c][r8]);
      }
    }
  }
  __syncthreads();
  for (int p = 0; p < np; p++) s_pred[p][tid] *= hpv;
  __syncthreads();
  for (int pc = warp; pc < np * K; pc += blockDim.x / 32) {
    const int p = pc / K, c = pc % K;
    float acc = 0.f;
#pragma unroll
    for (int j = 0; j < R / 32; j++) acc += s_pred[p][lane + 32 * j] * s_succ[c][lane + 32 * j];
    acc = warp_sum(acc);
    if (lane == 0) lat[(e * K + p) * K + c] = cv[e * K + c] + acc;
  }
}

__global__ void df_walk_lanes_kernel(const float* lattice, const int32_t* cand_i, int32_t* out, int nd,
                                     int lead, float* conf) {
  pdl_trigger();
  pdl_wait();
  constexpr int K = DF::kSelK;
  const int z = blockIdx.x, lane = threadIdx.x;
  const size_t c0 = size_t(z) * nd;
  const float* lat = lattice + size_t(z) * DF::kDraft * K * K;
  const int32_t* ci = cand_i + c0 * K;
  int32_t* o = out + c0;
  int prev = 0;
  for (int e = 0; e < nd; e++) {
    const float own = lane < K ? lat[(e * K + prev) * K + lane] : -INFINITY;
    float v = own;
    int idx = lane;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, v, off);
      const int oi = __shfl_xor_sync(0xffffffffu, idx, off);
      if (ov > v || (ov == v && oi < idx)) v = ov, idx = oi;
    }
    prev = idx;
    if (lane == 0) {
      const int32_t id = ci[e * K + prev];
      o[e] = lead ? window_id(id, lead) : id;
    }
    const float sum = warp_sum(expf(own - v));
    if (lane == 0) conf[c0 + e] = 1.f / sum;
  }
}

void df_select_lanes(const float* cand_v, const int32_t* cand_i, const float* hp, const bf16* pred_cb,
                     const bf16* succ_cb, const int32_t* ids, int B, int n, int nd, float* lattice, int32_t* out,
                     float* conf, cudaStream_t s, int lead) {
  if (n <= 0 || nd <= 0) return;
  launch_pdl(df_lattice_lanes_kernel, dim3(nd, n), dim3(256), 0, s, cand_v, cand_i, hp, pred_cb, succ_cb, ids, B, nd,
             lattice, lead);
  Q27_CUDA(cudaGetLastError());
  launch_pdl(df_walk_lanes_kernel, dim3(n), dim3(32), 0, s, lattice, cand_i, out, nd, lead, conf);
  Q27_CUDA(cudaGetLastError());
}

namespace {
constexpr int kArgmaxSplits = 16;

__global__ void __launch_bounds__(256) argmax_stage1_kernel(const float* logits, int V, float* pv, int32_t* pi) {
  pdl_trigger();
  pdl_wait();
  const int sp = blockIdx.x, row = blockIdx.y, tid = threadIdx.x;
  const float* x = logits + int64_t(row) * V;
  const int v4 = V / 4;
  const int per = (v4 + kArgmaxSplits - 1) / kArgmaxSplits;
  const int c0 = sp * per, c1 = min(v4, c0 + per);
  float bv = -INFINITY;
  int bi = INT_MAX;
  const float4* x4 = reinterpret_cast<const float4*>(x);
  for (int i = c0 + tid; i < c1; i += 256) {
    const float4 v = __ldg(x4 + i);
    const int base = i * 4;
    if (v.x > bv || (v.x == bv && base < bi)) bv = v.x, bi = base;
    if (v.y > bv || (v.y == bv && base + 1 < bi)) bv = v.y, bi = base + 1;
    if (v.z > bv || (v.z == bv && base + 2 < bi)) bv = v.z, bi = base + 2;
    if (v.w > bv || (v.w == bv && base + 3 < bi)) bv = v.w, bi = base + 3;
  }
  if (sp == kArgmaxSplits - 1) {
    for (int i = v4 * 4 + tid; i < V; i += 256) {
      const float v = x[i];
      if (v > bv || (v == bv && i < bi)) bv = v, bi = i;
    }
  }
  // Warp reduce
  const int warp = tid / 32, lane = tid % 32;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
    const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
    if (ov > bv || (ov == bv && oi < bi)) bv = ov, bi = oi;
  }
  __shared__ float sv[8];
  __shared__ int si[8];
  if (lane == 0) sv[warp] = bv, si[warp] = bi;
  __syncthreads();
  if (warp == 0) {
    bv = lane < 8 ? sv[lane] : -INFINITY;
    bi = lane < 8 ? si[lane] : INT_MAX;
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (ov > bv || (ov == bv && oi < bi)) bv = ov, bi = oi;
    }
    if (lane == 0) {
      pv[row * kArgmaxSplits + sp] = bv;
      pi[row * kArgmaxSplits + sp] = bi;
    }
  }
}

__global__ void argmax_stage2_kernel(const float* pv, const int32_t* pi, int32_t* out_i) {
  pdl_trigger();
  pdl_wait();
  const int row = blockIdx.x, lane = threadIdx.x;
  float bv = lane < kArgmaxSplits ? pv[row * kArgmaxSplits + lane] : -INFINITY;
  int bi = lane < kArgmaxSplits ? pi[row * kArgmaxSplits + lane] : INT_MAX;
#pragma unroll
  for (int o = 8; o > 0; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
    const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
    if (ov > bv || (ov == bv && oi < bi)) bv = ov, bi = oi;
  }
  if (lane == 0) out_i[row] = bi;
}
}  // namespace

__global__ void gdn_conv_commit_lanes_kernel(const float* raw, int rs, CommitConvLanes L) {
  pdl_trigger();
  pdl_wait();
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= M::kConvDim) return;
  constexpr int H = M::kConvK - 1;
  const int64_t layer = blockIdx.y;
  const int z = blockIdx.z;
  const int n = L.m[z];
  float* st = L.conv[z] + (layer * M::kConvDim + c) * H;
  const float* r = raw + (layer * rs + L.r0[z]) * M::kConvDim + c;
  for (int i = 0; i < H; i++) {
    const int j = n + i;
    st[i] = j < H ? st[j] : r[int64_t(j - H) * M::kConvDim];
  }
}

__global__ void ple_prev_pos_lanes_kernel(const int32_t* ids, CommitPleLanes L) {
  pdl_trigger();
  pdl_wait();
  const int z = threadIdx.x;
  if (z >= L.n) return;
  *L.pos_d[z] = L.pos_new[z];
  const int n = L.m[z];
  int32_t* prev = L.prev[z];
  if (n > 0) {
    const int32_t* row = ids + L.r0[z];
    if (L.mtp_tokens[z])
      for (int i = 1; i < n; ++i) L.mtp_tokens[z][i - 1] = row[i];
    const int32_t a = n >= 2 ? row[n - 2] : prev[1], b = row[n - 1];
    prev[0] = a, prev[1] = b;
  }
}

__global__ void ple_hist_lanes_kernel(const float* normed, CommitPleLanes L) {
  pdl_trigger();
  pdl_wait();
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= kHD) return;
  const int z = blockIdx.y;
  const int n = L.m[z];
  float* hc = L.hist[z] + int64_t(c) * M::kPleHist;
  const float* nr = normed + int64_t(L.r0[z]) * kHD + c;
  for (int i = 0; i < M::kPleHist; i++) {
    const int j = n + i;
    hc[i] = j < M::kPleHist ? hc[j] : nr[int64_t(j - M::kPleHist) * kHD];
  }
}

template <DfRingType RT>
__global__ void __launch_bounds__(DF::kHeadDim) df_ctx_store_lanes_kernel(const float* df_kv, CommitDfLanes L) {
  pdl_trigger();
  __shared__ float xs[DF::kHeadDim];
  const int t = blockIdx.x, lh = blockIdx.y, z = blockIdx.z, d = threadIdx.x;
  pdl_wait();
  if (t >= L.m[z]) return;
  const int l = lh / DF::kKvHeads, h = lh % DF::kKvHeads;
  const int pos = L.pos0[z] + t;
  constexpr int KV = DF::kLayers * DF::kKv;
  const float* row = df_kv + int64_t(L.r0[z] + t) * KV + l * DF::kKv;
  const float k = df_norm_rope(row[h * DF::kHeadDim + d], L.k_norm[l], pos, xs);
  const int64_t c = (int64_t(pos % DF::kRing) * DF::kKvHeads + h) * DF::kHeadDim + d;
  const size_t ring = size_t(DF::kRing) * DF::kKvHeads * DF::kHeadDim;
  df_ring_store<RT>(L.rk[z], int64_t(l) * ring + c, k);
  df_ring_store<RT>(L.rv[z], int64_t(l) * ring + c, row[DF::kKvHeads * DF::kHeadDim + h * DF::kHeadDim + d]);
}

__global__ void ple_out_lanes_kernel(float* h, const float* gated, const float* normed, PleLanes L, const float* w) {
  pdl_trigger();
  pdl_wait();
  const PleLanes& D = L.dev ? *L.dev : L;
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= kHD) return;
  const int t = blockIdx.y, z = blockIdx.z;
  if (t >= D.k[z]) return;
  const int r0 = D.r0[z];
  const float* hist = D.hist[z];
  float acc = 0.f;
#pragma unroll
  for (int k = 0; k < M::kPleConvK; k++) {
    const int j = t - (M::kPleConvK - 1 - k) * M::kPleNgram;
    const float x = j >= 0 ? normed[int64_t(r0 + j) * kHD + c] : hist[int64_t(c) * M::kPleHist + M::kPleHist + j];
    acc += w[c * M::kPleConvK + k] * x;
  }
  const int64_t idx = int64_t(r0 + t) * kHD + c;
  h[idx] += gated[idx] + siluf(acc);
}

void ple_out_lanes(float* h, const float* gated, const float* normed, const PleLanes& L, const float* w, int max_k,
                   cudaStream_t s) {
  if (L.n == 0 || max_k <= 0) return;
  launch_pdl(ple_out_lanes_kernel, dim3(blocks(kHD, 256), max_k, L.n), dim3(256), 0, s, h, gated, normed, L, w);
  Q27_CUDA(cudaGetLastError());
}

void gdn_conv_commit_lanes(const float* raw, int rs, int layers, const CommitConvLanes& L, cudaStream_t s) {
  if (L.n == 0 || layers == 0) return;
  launch_pdl(gdn_conv_commit_lanes_kernel, dim3(blocks(M::kConvDim, 256), layers, L.n), dim3(256), 0, s, raw, rs, L);
  Q27_CUDA(cudaGetLastError());
}

void ple_commit_lanes(const int32_t* ids, const float* normed, const CommitPleLanes& L, cudaStream_t s) {
  if (L.n == 0) return;
  launch_pdl(ple_prev_pos_lanes_kernel, dim3(1), dim3(L.n), 0, s, ids, L);
  Q27_CUDA(cudaGetLastError());
  launch_pdl(ple_hist_lanes_kernel, dim3(blocks(kHD, 256), L.n), dim3(256), 0, s, normed, L);
  Q27_CUDA(cudaGetLastError());
}

void df_ctx_store_lanes(const float* df_kv, int max_m, const CommitDfLanes& L, cudaStream_t s, DfRingType rt) {
  if (L.n == 0 || max_m <= 0) return;
  const dim3 g(max_m, DF::kLayers * DF::kKvHeads, L.n), b(DF::kHeadDim);
  if (rt == DfRingType::kF16)
    launch_pdl(df_ctx_store_lanes_kernel<DfRingType::kF16>, g, b, 0, s, df_kv, L);
  else
    launch_pdl(df_ctx_store_lanes_kernel<DfRingType::kF32>, g, b, 0, s, df_kv, L);
  Q27_CUDA(cudaGetLastError());
}

void argmax_rows(const float* logits, int rows, int V, int32_t* out_i, void* ws, cudaStream_t s) {
  if (rows <= 0) return;
  float* pv = static_cast<float*>(ws);
  int32_t* pi = reinterpret_cast<int32_t*>(pv + size_t(rows) * kArgmaxSplits);
  launch_pdl(argmax_stage1_kernel, dim3(kArgmaxSplits, rows), dim3(256), 0, s, logits, V, pv, pi);
  Q27_CUDA(cudaGetLastError());
  launch_pdl(argmax_stage2_kernel, dim3(rows), dim3(32), 0, s, pv, pi, out_i);
  Q27_CUDA(cudaGetLastError());
}

// ---------------------------------------------------------------- speculative sampling

namespace {

// The sampler's distribution over a sorted list v [K] (descending): p (unnormalized) after the temperature, min_p and
// top-p cuts; returns the entries kept, their mass in `mass` (common/sampling.cu's target_dist).
__device__ int chain_dist(const float* v, int K, float temperature, float top_p, float min_p, float* p, float& mass) {
  float total = 0.f;
  for (int i = 0; i < K; i++) total += p[i] = expf((v[i] - v[0]) / temperature);
  if (min_p > 0.f) {
    int m = 1;
    while (m < K && p[m] >= min_p) m++;
    if (m < K) {
      K = m, total = 0.f;
      for (int i = 0; i < K; i++) total += p[i];
    }
  }
  int n = K;
  float cum = 0.f;
  for (int i = 0; i < K; i++) {
    cum += p[i] / total;
    if (cum >= top_p) {
      n = i + 1;
      break;
    }
  }
  mass = 0.f;
  for (int i = 0; i < n; i++) mass += p[i];
  return n;
}

// Row r's token: the greedy one, or the position-keyed draw (common/spec.h's race_pick) of the token at sequence index
// pos0 + r; draft r is accepted while it is that token. The tokens are the target's own draws whatever was drafted.
__device__ __forceinline__ void spec_chain_accept_body(const float* tv, const int32_t* ti, int K, int ld,
                                                       const int32_t* drafts, int D, float temperature, float top_p,
                                                       float min_p, uint64_t seed, int64_t pos0, int32_t* out) {
  float p[64];
  for (int r = 0;; r++) {
    int32_t t = ti[r * ld];
    if (temperature > 0.f) {
      float mass;
      const int m = chain_dist(tv + r * ld, K, temperature, top_p, min_p, p, mass);
      t = q27::race_pick(p, m, ti + r * ld, q27::sample_key(seed, pos0 + r));
    }
    out[1 + r] = t;
    if (r < D && t == drafts[r]) continue;
    out[0] = r + 1;
    return;
  }
}

__global__ void spec_chain_accept_kernel(const float* tv, const int32_t* ti, int K, int ld, const int32_t* drafts,
                                         int D, float temperature, float top_p, float min_p, uint64_t seed,
                                         int64_t pos0, int32_t* out) {
  pdl_trigger();
  pdl_wait();
  if (threadIdx.x != 0) return;
  spec_chain_accept_body(tv, ti, K, ld, drafts, D, temperature, top_p, min_p, seed, pos0, out);
}

__global__ void spec_chain_accept_lanes_kernel(const float* tv, const int32_t* ti, int K, int ld, const int32_t* ids,
                                               AcceptLanes L, int32_t* out_all, int out_stride) {
  if (threadIdx.x != 0) return;
  const int z = blockIdx.x;
  const int r0 = L.r0[z];
  spec_chain_accept_body(tv + int64_t(r0) * ld, ti + int64_t(r0) * ld, K, ld, ids + r0 + 1, L.D[z], L.temp[z],
                         L.topp[z], L.minp[z], L.seed[z], L.pos[z], out_all + size_t(z) * out_stride);
}

}  // namespace

void spec_chain_accept(const float* tv, const int32_t* ti, int K, int ld, const int32_t* drafts, int D,
                       float temperature, float top_p, float min_p, uint64_t seed, int64_t pos0, int32_t* out,
                       cudaStream_t s) {
  Q27_CHECK(K >= 1 && K <= 64 && ld >= K && D >= 0 && D < 32, "spec_chain_accept: K 1..64, D 0..31");
  launch_pdl(spec_chain_accept_kernel, dim3(1), dim3(32), 0, s, tv, ti, K, ld, drafts, D, temperature, top_p, min_p, seed,
             pos0, out);
  Q27_CUDA(cudaGetLastError());
}

void spec_chain_accept_lanes(const float* tv, const int32_t* ti, int K, int ld, const int32_t* ids,
                             const AcceptLanes& L, int32_t* out, int out_stride, cudaStream_t s) {
  if (L.n == 0) return;
  Q27_CHECK(K >= 1 && K <= 64 && ld >= K, "spec_chain_accept_lanes: K 1..64");
  spec_chain_accept_lanes_kernel<<<L.n, 32, 0, s>>>(tv, ti, K, ld, ids, L, out, out_stride);
  Q27_CUDA(cudaGetLastError());
}

namespace {

__global__ void bias_rows_kernel(float* logits, int V, const int32_t* ids, const float* vals, int n,
                                 const int32_t* eos, int neos, int eos_before, int first_pos) {
  const int r = blockIdx.x;
  float* row = logits + size_t(r) * V;
  for (int i = threadIdx.x; i < n; i += blockDim.x) row[ids[i]] += vals[i];
  __syncthreads();
  if (threadIdx.x < neos && first_pos + r < eos_before) row[eos[threadIdx.x]] = -INFINITY;
}

// One block of 64 threads per row: thread i's entry gets its penalty, then goes to its rank.
__global__ void penalize_chain_kernel(float* tv, int32_t* ti, const uint32_t* counts, const int32_t* chain,
                                      float presence, float frequency) {
  const int r = blockIdx.x, i = threadIdx.x;
  __shared__ float v[64];
  __shared__ int32_t id[64];
  const int32_t t = ti[r * 64 + i];
  int c = int(counts[t]);
  for (int j = 1; j <= r; j++) c += chain[j] == t;
  v[i] = tv[r * 64 + i] - (presence * (c > 0) + frequency * float(c));
  id[i] = t;
  __syncthreads();
  int rank = 0;
  for (int j = 0; j < 64; j++) rank += v[j] > v[i] || (v[j] == v[i] && j < i);
  tv[r * 64 + rank] = v[i];
  ti[r * 64 + rank] = id[i];
}

__global__ void chain_count_kernel(uint32_t* counts, const int32_t* out, int delta) {
  if (threadIdx.x != 0) return;
  for (int i = 0; i < out[0]; i++) counts[out[1 + i]] += uint32_t(delta);
}

__global__ void chain_logprobs_kernel(const float* logits, int V, const int32_t* li, const float* ll, int top,
                                      const int32_t* out, Logprobs* dst) {
  const int j = threadIdx.x, n = out[0];
  if (j == 0) dst->n = n, dst->top = top;
  if (j >= n) return;
  const float* row = logits + size_t(j) * V;
  const float lse = row[li[j * kMaxTopLogprobs]] - ll[j * kMaxTopLogprobs];  // (logit - log-prob of the top entry)
  dst->lp[j] = row[out[1 + j]] - lse;
  for (int e = 0; e < top; e++) {
    dst->top_id[j][e] = li[j * kMaxTopLogprobs + e];
    dst->top_lp[j][e] = ll[j * kMaxTopLogprobs + e];
  }
}

}  // namespace

void bias_rows(float* logits, int V, int k, const int32_t* ids, const float* vals, int n, const int32_t* eos, int neos,
               int eos_before, int first_pos, cudaStream_t s) {
  Q27_CHECK(k >= 1 && neos <= 32, "bias_rows: out of range");
  bias_rows_kernel<<<k, 128, 0, s>>>(logits, V, ids, vals, n, eos, neos, eos_before, first_pos);
  Q27_CUDA(cudaGetLastError());
}

void penalize_chain(float* tv, int32_t* ti, int k, const uint32_t* counts, const int32_t* chain, float presence,
                    float frequency, cudaStream_t s) {
  penalize_chain_kernel<<<k, 64, 0, s>>>(tv, ti, counts, chain, presence, frequency);
  Q27_CUDA(cudaGetLastError());
}

void chain_count(uint32_t* counts, const int32_t* out, int delta, cudaStream_t s) {
  chain_count_kernel<<<1, 32, 0, s>>>(counts, out, delta);
  Q27_CUDA(cudaGetLastError());
}

void chain_logprobs(const float* logits, int V, const int32_t* li, const float* ll, int top, const int32_t* out,
                    Logprobs* dst, cudaStream_t s) {
  Q27_CHECK(top >= 0 && top <= kMaxTopLogprobs, "chain_logprobs: top 0..20");
  chain_logprobs_kernel<<<1, kLogprobTokens, 0, s>>>(logits, V, li, ll, top, out, dst);
  Q27_CUDA(cudaGetLastError());
}

}  // namespace q27::qw4
