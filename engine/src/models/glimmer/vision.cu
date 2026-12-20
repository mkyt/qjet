// Muse Glimmer's vision tower (see vision.h; the reference is reference/glimmer/vision.py, after transformers'
// modeling_muse_glimmer.py).
//
// GEMMs are gemm_bf16 (fp32 out) on chunks of kRows rows where a GEMM needs a wide temporary. Each layer's matrices
// are dequantized into BF16 scratch first (VISION=host: the layer's quantized span is copied from pinned memory on a
// side stream while the previous layer computes). Attention is non-causal over segments of rows (the windows, or the
// frames): a flash-attention kernel with BF16 mma.sync, head_dim 96.
#include "vision.h"

#include <cuda_fp8.h>

#include <algorithm>
#include <cmath>
#include <vector>

#include "common.h"
#include "mma.cuh"

namespace q27 {
namespace glimmer {
namespace {

using namespace gv;

constexpr int kRows = 2048;  // rows per GEMM chunk (a multiple of 4)
constexpr int kQkv = 3 * kHidden;

constexpr size_t align256(size_t n) { return (n + 255) / 256 * 256; }

// The BF16 scratch of one layer's matrices: q | k | v [4608][1536], proj [1536][1536], fc1 [8960][1536], fc2
// [1536][8960].
constexpr size_t kWqkv = align256(size_t(kQkv) * kHidden * 2), kWproj = align256(size_t(kHidden) * kHidden * 2),
                 kWfc = align256(size_t(kInter) * kHidden * 2);

struct Ws {
  float* x;        // [P][1536] residual stream (window order)
  bf16* ln;        // [P][1536] LayerNorm output
  bf16* heads;     // [3][16][P][96] q, k, v per head; the patches [P][1176] first; the folded rows [P / 4][6144] last
  bf16* o;         // [P][1536] attention output
  float* tmp;      // [kRows][8960]
  bf16* tmp2;      // [kRows][8960]
  bf16* w;         // the layer's BF16 matrices
  int32_t* idx;    // [P] order (row -> patch), [P] inverse, [P + 1] window bounds, [frames + 1] frame bounds
  uint8_t* pix;    // a frame's pixels (and its second frame)
  char* stage[2];  // VISION=host: a layer's quantized span
  size_t bytes;
};

Ws carve(void* base, int P, size_t max_span) {
  Ws w{};
  size_t off = 0;
  auto take = [&](size_t n) {
    const size_t at = off;
    off += align256(n);
    return static_cast<char*>(base) + at;
  };
  w.x = reinterpret_cast<float*>(take(size_t(P) * kHidden * 4));
  w.ln = reinterpret_cast<bf16*>(take(size_t(P) * kHidden * 2));
  w.heads = reinterpret_cast<bf16*>(take(std::max(size_t(3) * P * kHidden, size_t(P) * kPatchDim) * 2));
  w.o = reinterpret_cast<bf16*>(take(size_t(P) * kHidden * 2));
  w.tmp = reinterpret_cast<float*>(take(size_t(kRows) * kInter * 4));
  w.tmp2 = reinterpret_cast<bf16*>(take(size_t(kRows) * kInter * 2));
  w.w = reinterpret_cast<bf16*>(take(kWqkv + kWproj + 2 * kWfc));
  w.idx = reinterpret_cast<int32_t*>(take(size_t(4 * P + 8) * 4));
  w.pix = reinterpret_cast<uint8_t*>(take(size_t(2) * P * kPatch * kPatch * 3));
  for (int i = 0; i < 2; i++) w.stage[i] = max_span ? take(max_span) : nullptr;
  w.bytes = off;
  return w;
}

int grid_for(int64_t n) { return int(std::min<int64_t>((n + 255) / 256, 8192)); }
__device__ __forceinline__ float bf16r(float v) { return __bfloat162float(__float2bfloat16(v)); }
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return uint32_t(__cvta_generic_to_shared(p)); }

// ---------------------------------------------------------------- weights

// out = bf16(e4m3 w * 2^(e8m0 - 127)) (exact), 8 values a thread step (in a multiple of 32).
__global__ void mx8_dequant_kernel(const uint8_t* w, const uint8_t* sc, int64_t n, int in, bf16* out) {
  for (int64_t i = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) * 8; i < n; i += int64_t(gridDim.x) * blockDim.x * 8) {
    const uint2 v = *reinterpret_cast<const uint2*>(w + i);
    const int64_t row = i / in;
    const float s = exp2f(float(sc[row * (in / 32) + (i % in) / 32]) - 127.f);
    uint32_t o[4];
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const uint32_t word = k < 2 ? v.x : v.y;
      const __half2_raw h2 = __nv_cvt_fp8x2_to_halfraw2(__nv_fp8x2_storage_t(word >> (16 * (k % 2))), __NV_E4M3);
      const float2 f = __half22float2(__half2(h2));
      o[k] = pack_bf16(f.x * s, f.y * s);
    }
    *reinterpret_cast<uint4*>(out + i) = make_uint4(o[0], o[1], o[2], o[3]);
  }
}

void mx8_dequant(const Mx8& m, const char* span, const char* staged, bf16* out, cudaStream_t s) {
  auto at = [&](const uint8_t* p) {
    return staged ? reinterpret_cast<const uint8_t*>(staged + (reinterpret_cast<const char*>(p) - span)) : p;
  };
  const int64_t n = int64_t(m.out) * m.in;
  mx8_dequant_kernel<<<grid_for(n / 8), 256, 0, s>>>(at(m.w), at(m.sc), n, m.in, out);
}

// ---------------------------------------------------------------- pixels, positions

// Rows [r0, r0 + rows) (window order) of one frame: element e = (t, c, y, x) of the patch at order[r] (its frame's
// raster index p % pi): pixel (14 row + y, 14 col + x) of channel c of frame t (pix2: frame 1), (v - mean) / std in
// fp32 (a subtraction and a division, round-to-nearest), BF16.
struct PixelNorm {
  float mean[3], std[3];
};
__global__ void patches_kernel(const uint8_t* pix, const uint8_t* pix2, const int32_t* order, int r0, int rows, int pi,
                               int gw, PixelNorm nm, bf16* out) {
  constexpr int kPP = kPatch * kPatch, kPerT = 3 * kPP;
  const int64_t n = int64_t(rows) * kPatchDim;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += int64_t(gridDim.x) * blockDim.x) {
    const int r = r0 + int(i / kPatchDim), e = int(i % kPatchDim);
    const int t = e / kPerT, c = (e % kPerT) / kPP, q = e % kPP;
    const int p = order[r] % pi, row = p / gw, col = p % gw;
    const int y = row * kPatch + q / kPatch, x = col * kPatch + q % kPatch;
    const float v = float((t ? pix2 : pix)[(int64_t(y) * gw * kPatch + x) * 3 + c]);
    out[int64_t(r) * kPatchDim + e] = __float2bfloat16_rn(__fdiv_rn(__fsub_rn(v, nm.mean[c]), nm.std[c]));
  }
}

// x[r] = bf16(bf16(x[r]) + bf16(position table resampled at the patch)): bilinear, align_corners false, taps outside
// the table weighted 0. Block per row.
__global__ void pos_embed_kernel(float* x, const bf16* table, const int32_t* order, int pi, int gh, int gw) {
  const int r = blockIdx.x, p = order[r] % pi;
  auto taps = [](int i, int n, int* t, float* w) {
    const float src = (float(i) + 0.5f) * float(kPosSide) / float(n) - 0.5f;
    const float f = floorf(src);
    const int a = int(f);
    t[0] = min(max(a, 0), kPosSide - 1), t[1] = min(max(a + 1, 0), kPosSide - 1);
    w[0] = (a >= 0 && a <= kPosSide - 1) ? 1.f - (src - f) : 0.f;
    w[1] = (a + 1 >= 0 && a + 1 <= kPosSide - 1) ? src - f : 0.f;
  };
  int ht[2], wt[2];
  float hw[2], ww[2];
  taps(p / gw, gh, ht, hw);
  taps(p % gw, gw, wt, ww);
  float* xr = x + int64_t(r) * kHidden;
  for (int c = threadIdx.x; c < kHidden; c += blockDim.x) {
    float pe = 0.f;
#pragma unroll
    for (int a = 0; a < 2; a++)
#pragma unroll
      for (int b = 0; b < 2; b++) pe += __bfloat162float(table[(ht[a] * kPosSide + wt[b]) * kHidden + c]) * (hw[a] * ww[b]);
    xr[c] = bf16r(bf16r(xr[c]) + bf16r(pe));
  }
}

// ---------------------------------------------------------------- per-row ops

// LayerNorm (eps 1e-5) of rows of 1536 fp32 -> BF16 (and back into x when back: the pre-norm's output is the
// residual stream). 256 threads, 6 values each.
__global__ void __launch_bounds__(256) layernorm_kernel(float* x, const bf16* w, const bf16* b, bf16* out, bool back) {
  constexpr int kPer = kHidden / 256;
  float* xr = x + int64_t(blockIdx.x) * kHidden;
  float v[kPer], s = 0.f;
#pragma unroll
  for (int i = 0; i < kPer; i++) v[i] = xr[threadIdx.x + i * 256], s += v[i];
  __shared__ float red[8];
  auto block_sum = [&](float a) {
    for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
    __syncthreads();
    if (threadIdx.x % 32 == 0) red[threadIdx.x / 32] = a;
    __syncthreads();
    float t = 0.f;
#pragma unroll
    for (int k = 0; k < 8; k++) t += red[k];
    return t;
  };
  const float mean = block_sum(s) / kHidden;
  float q = 0.f;
#pragma unroll
  for (int i = 0; i < kPer; i++) v[i] -= mean, q += v[i] * v[i];
  const float rstd = rsqrtf(block_sum(q) / kHidden + 1e-5f);
  bf16* o = out + int64_t(blockIdx.x) * kHidden;
#pragma unroll
  for (int i = 0; i < kPer; i++) {
    const int c = threadIdx.x + i * 256;
    const bf16 y = __float2bfloat16(v[i] * rstd * __bfloat162float(w[c]) + __bfloat162float(b[c]));
    o[c] = y;
    if (back) xr[c] = __bfloat162float(y);
  }
}

// Rows r0 .. r0 + rows - 1 of q | k | v ([rows][3][16][96] fp32): bf16(+ bias), then the 2D RoPE on q and k in fp32
// with cos / sin rounded to BF16 (rotate_half over 96: frequency j < 24 of the 48 takes the patch's column + 1, the
// rest its row + 1), BF16 into heads [3][16][P][96].
__global__ void qkv_rope_kernel(const float* qkv, const bf16* qb, const bf16* kb, const bf16* vb, const int32_t* order,
                                int r0, int P, int pi, int gw, bf16* heads) {
  const int r = r0 + blockIdx.x, p = order[r] % pi;
  const float pos[2] = {float(p % gw + 1), float(p / gw + 1)};
  const float* src = qkv + int64_t(blockIdx.x) * kQkv;
  auto val = [&](int e) {
    const int which = e / kHidden;
    const bf16* b = which == 0 ? qb : which == 1 ? kb : vb;
    return bf16r(src[e] + __bfloat162float(b[e % kHidden]));
  };
  constexpr int half = kHeadDim / 2, quarter = kHeadDim / 4;
  for (int e = threadIdx.x; e < kQkv; e += blockDim.x) {
    const int which = e / kHidden, hd = (e % kHidden) / kHeadDim, d = e % kHeadDim;
    float x = val(e);
    if (which < 2) {
      const float y = val(d < half ? e + half : e - half);
      const int j = d % half;
      const float inv = 1.f / powf(10000.f, float(2 * (j % quarter)) / float(half));
      float sn, cs;
      sincosf(pos[j < quarter ? 0 : 1] * inv, &sn, &cs);
      x = x * bf16r(cs) + (d < half ? -y : y) * bf16r(sn);
    }
    heads[((int64_t(which) * kHeads + hd) * P + r) * kHeadDim + d] = __float2bfloat16(x);
  }
}

// x[r][c] += bf16(t[r][c] + bias[c]) (a block's output rounded as the reference's BF16 linear, then the residual).
__global__ void add_out_kernel(float* x, const float* t, const bf16* bias, int64_t n) {
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n * kHidden; i += int64_t(gridDim.x) * blockDim.x)
    x[i] += bf16r(t[i] + __bfloat162float(bias[i % kHidden]));
}

// out = bf16(gelu(bf16(t + bias))) (erf GELU; bias nullptr: none), rows of N.
__global__ void gelu_kernel(const float* t, const bf16* bias, int64_t n, int N, bf16* out) {
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n * N; i += int64_t(gridDim.x) * blockDim.x) {
    const float v = bf16r(t[i] + (bias ? __bfloat162float(bias[i % N]) : 0.f));
    out[i] = __float2bfloat16(0.5f * v * (1.f + erff(v * 0.7071067811865476f)));
  }
}

// Merged rows m0 .. m0 + rows - 1 (frame-major, raster over gh / 2 x gw / 2): element c * 4 + k = ln[the row of block
// patch k = 2 dy + dx][c] (inv: patch -> row; nullptr: the rows are the patches in raster order).
__global__ void fold_kernel(const bf16* ln, const int32_t* inv, int m0, int pi, int gw, bf16* out) {
  const int m = m0 + blockIdx.x, mi = pi / 4, f = m / mi, mm = m % mi, bw = gw / 2;
  const int mh = mm / bw, mw = mm % bw;
  int rows[4];
#pragma unroll
  for (int k = 0; k < 4; k++) {
    const int p = f * pi + (2 * mh + k / 2) * gw + 2 * mw + k % 2;
    rows[k] = inv ? inv[p] : p;
  }
  bf16* o = out + int64_t(blockIdx.x) * kMergedDim;
  for (int e = threadIdx.x; e < kMergedDim; e += blockDim.x) o[e] = ln[int64_t(rows[e % 4]) * kHidden + e / 4];
}

// A video's pooled rows (frame-major, raster over gh / 2 x gw / 2): out[r][c] = bf16(mean of the 2 x 2 patches'
// ln[row][c] in FP32). One block per pooled row.
__global__ void pool_kernel(const bf16* ln, const int32_t* inv, int pi, int gh, int gw, bf16* out) {
  const int r = blockIdx.x, qi = pi / 4, f = r / qi, q = r % qi, ph = q / (gw / 2), pw = q % (gw / 2);
  int rows[4];
#pragma unroll
  for (int k = 0; k < 4; k++) rows[k] = inv[f * pi + (2 * ph + k / 2) * gw + 2 * pw + k % 2];
  for (int c = threadIdx.x; c < kHidden; c += blockDim.x) {
    float v = 0.f;
#pragma unroll
    for (int k = 0; k < 4; k++) v += __bfloat162float(ln[int64_t(rows[k]) * kHidden + c]);
    out[int64_t(r) * kHidden + c] = __float2bfloat16(v * 0.25f);
  }
}

// out row = bf16(v / sqrt(mean(v^2) + 1e-5)), v = bf16(t row) (the projection's BF16 output; the RMSNorm without
// weight in fp32). Rows of 6656, 256 threads.
__global__ void __launch_bounds__(256) out_norm_kernel(const float* t, bf16* out) {
  const float* tr = t + int64_t(blockIdx.x) * kOut;
  float q = 0.f;
  for (int c = threadIdx.x; c < kOut; c += 256) {
    const float v = bf16r(tr[c]);
    q += v * v;
  }
  __shared__ float red[8];
  for (int o = 16; o > 0; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
  if (threadIdx.x % 32 == 0) red[threadIdx.x / 32] = q;
  __syncthreads();
  float tot = 0.f;
#pragma unroll
  for (int k = 0; k < 8; k++) tot += red[k];
  const float sc = powf(tot / kOut + 1e-5f, -0.5f);
  bf16* o = out + int64_t(blockIdx.x) * kOut;
  for (int c = threadIdx.x; c < kOut; c += 256) o[c] = __float2bfloat16(bf16r(tr[c]) * sc);
}

// ---------------------------------------------------------------- attention

constexpr int kBm = 64, kBn = 64;  // queries per CTA (16 per warp), keys per tile
constexpr int kStr = kHeadDim + 8;  // shared row stride (208 bytes: conflict-free ldmatrix)
constexpr int kKSteps = kHeadDim / 16, kDTiles = kHeadDim / 8;
constexpr size_t kAttnSmem = size_t(kBm + 4 * kBn) * kStr * sizeof(bf16);

// Grid (ceil(longest segment / 64), 16 heads, segments), 128 threads: each segment's rows attend to its rows. q, k, v
// [16][P][96] BF16; out [P][16 * 96] BF16.
__global__ void __launch_bounds__(128) attn_kernel(const bf16* q, const bf16* k, const bf16* v, int P,
                                                   const int32_t* bounds, float scale_log2, bf16* out) {
  extern __shared__ __align__(16) bf16 sm[];
  const int base = bounds[blockIdx.z], L = bounds[blockIdx.z + 1] - base;
  const int h = blockIdx.y, m0 = blockIdx.x * kBm;
  if (m0 >= L) return;
  bf16* sQ = sm;
  bf16* sK = sQ + kBm * kStr;  // [2][kBn][kStr]
  bf16* sV = sK + 2 * kBn * kStr;
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  const bf16* qh = q + (int64_t(h) * P + base) * kHeadDim;
  const bf16* kh = k + (int64_t(h) * P + base) * kHeadDim;
  const bf16* vh = v + (int64_t(h) * P + base) * kHeadDim;
  auto load = [&](bf16* dst, const bf16* src, int r0) {
    constexpr int kChunks = kHeadDim / 8;
    for (int c = tid; c < kBn * kChunks; c += 128) {
      const int r = c / kChunks, ch = c % kChunks;
      const bool ok = r0 + r < L;
      cp_async16z(smem_u32(dst + r * kStr + ch * 8), src + int64_t(ok ? r0 + r : 0) * kHeadDim + ch * 8, ok);
    }
  };
  load(sQ, qh, m0);
  load(sK, kh, 0);
  load(sV, vh, 0);
  cp_commit();
  const int nblk = (L + kBn - 1) / kBn;
  float o[kDTiles][4] = {};
  float mrow[2] = {-INFINITY, -INFINITY}, lrow[2] = {0.f, 0.f};
  uint32_t qf[kKSteps][4];
  for (int j = 0; j < nblk; j++) {
    const int buf = j & 1;
    if (j + 1 < nblk) {
      load(sK + (buf ^ 1) * kBn * kStr, kh, (j + 1) * kBn);
      load(sV + (buf ^ 1) * kBn * kStr, vh, (j + 1) * kBn);
    }
    cp_commit();
    cp_wait<1>();
    __syncthreads();
    if (j == 0)
#pragma unroll
      for (int kk = 0; kk < kKSteps; kk++)
        ldsm_x4(qf[kk], smem_u32(sQ + (warp * 16 + lane % 16) * kStr + kk * 16 + (lane / 16) * 8));
    const bf16* tK = sK + buf * kBn * kStr;
    const bf16* tV = sV + buf * kBn * kStr;
    float s[8][4] = {};
#pragma unroll
    for (int kk = 0; kk < kKSteps; kk++)
#pragma unroll
      for (int np = 0; np < 4; np++) {
        uint32_t b[4];
        ldsm_x4(b, smem_u32(tK + (np * 16 + lane % 8 + (lane / 16) * 8) * kStr + kk * 16 + ((lane / 8) % 2) * 8));
        mma_bf16_16816(s[2 * np], qf[kk], b);
        mma_bf16_16816(s[2 * np + 1], qf[kk], b + 2);
      }
    const int kbase = j * kBn + 2 * (lane % 4);
#pragma unroll
    for (int hf = 0; hf < 2; hf++) {
      float mx = -INFINITY;
#pragma unroll
      for (int nt = 0; nt < 8; nt++)
#pragma unroll
        for (int e = 0; e < 2; e++) {
          float& sv = s[nt][hf * 2 + e];
          sv = kbase + nt * 8 + e < L ? sv * scale_log2 : -INFINITY;
          mx = fmaxf(mx, sv);
        }
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
      const float mnew = fmaxf(mrow[hf], mx);
      const float alpha = exp2f(mrow[hf] - mnew);
      mrow[hf] = mnew;
      float sum = 0.f;
#pragma unroll
      for (int nt = 0; nt < 8; nt++)
#pragma unroll
        for (int e = 0; e < 2; e++) {
          float& sv = s[nt][hf * 2 + e];
          sv = exp2f(sv - mnew);
          sum += sv;
        }
      lrow[hf] = lrow[hf] * alpha + sum;
#pragma unroll
      for (int dt = 0; dt < kDTiles; dt++) o[dt][hf * 2] *= alpha, o[dt][hf * 2 + 1] *= alpha;
    }
#pragma unroll
    for (int kk = 0; kk < kBn / 16; kk++) {
      const uint32_t a[4] = {pack_bf16(s[2 * kk][0], s[2 * kk][1]), pack_bf16(s[2 * kk][2], s[2 * kk][3]),
                             pack_bf16(s[2 * kk + 1][0], s[2 * kk + 1][1]), pack_bf16(s[2 * kk + 1][2], s[2 * kk + 1][3])};
#pragma unroll
      for (int dp = 0; dp < kDTiles / 2; dp++) {
        uint32_t b[4];
        ldsm_x4_trans(b, smem_u32(tV + (kk * 16 + lane % 8 + ((lane / 8) % 2) * 8) * kStr + dp * 16 + (lane / 16) * 8));
        mma_bf16_16816(o[2 * dp], a, b);
        mma_bf16_16816(o[2 * dp + 1], a, b + 2);
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int hf = 0; hf < 2; hf++) {
    float l = lrow[hf];
    l += __shfl_xor_sync(0xffffffffu, l, 1);
    l += __shfl_xor_sync(0xffffffffu, l, 2);
    const float inv = 1.f / l;
    const int row = m0 + warp * 16 + lane / 4 + hf * 8;
    if (row >= L) continue;
    bf16* orow = out + int64_t(base + row) * kHidden + h * kHeadDim;
#pragma unroll
    for (int dt = 0; dt < kDTiles; dt++)
      *reinterpret_cast<__nv_bfloat162*>(orow + dt * 8 + 2 * (lane % 4)) =
          __floats2bfloat162_rn(o[dt][hf * 2] * inv, o[dt][hf * 2 + 1] * inv);
  }
}

// The rows' order (window order: frames, then the 32 x 32 windows of each row-major, then their patches row-major),
// its inverse, the windows' and the frames' bounds.
struct Order {
  std::vector<int32_t> order, inv, win, frame;
  int longest_win = 0;
};
Order make_order(int n, int gh, int gw) {
  Order o;
  const int pi = gh * gw;
  o.order.reserve(size_t(n) * pi);
  o.win.push_back(0);
  o.frame.push_back(0);
  for (int f = 0; f < n; f++) {
    for (int wy = 0; wy < gh; wy += kWindow)
      for (int wx = 0; wx < gw; wx += kWindow) {
        for (int y = wy; y < std::min(gh, wy + kWindow); y++)
          for (int x = wx; x < std::min(gw, wx + kWindow); x++) o.order.push_back(f * pi + y * gw + x);
        o.longest_win = std::max(o.longest_win, int(o.order.size()) - o.win.back());
        o.win.push_back(int(o.order.size()));
      }
    o.frame.push_back(int(o.order.size()));
  }
  o.inv.resize(o.order.size());
  for (size_t r = 0; r < o.order.size(); r++) o.inv[size_t(o.order[r])] = int32_t(r);
  return o;
}

// The layers' BF16 matrices: VISION=host copies layer i's span into stage[i % 2] on a side stream (two layers ahead)
// and the dequantization waits for it.
class Stager {
 public:
  Stager(const VisionWeights& W, const Ws& ws, cudaStream_t s) : W_(W), ws_(ws), s_(s) {
    if (!W.host) return;
    static cudaStream_t cs = nullptr;
    static cudaEvent_t ready[2], freed[2];
    if (!cs) {
      Q27_CUDA(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking));
      for (int i = 0; i < 2; i++) {
        Q27_CUDA(cudaEventCreateWithFlags(&ready[i], cudaEventDisableTiming));
        Q27_CUDA(cudaEventCreateWithFlags(&freed[i], cudaEventDisableTiming));
      }
    }
    cs_ = cs;
    for (int i = 0; i < 2; i++) ready_[i] = ready[i], freed_[i] = freed[i];
    Q27_CUDA(cudaEventRecord(freed_[0], s_));  // (the copies start after the work queued on s)
    Q27_CUDA(cudaStreamWaitEvent(cs_, freed_[0]));
    issue(0);
    issue(1);
  }
  // Layer i's matrices dequantized into ws.w (q | k | v, proj, fc1, fc2).
  void dequant(int i) {
    const VisionLayer& L = W_.layers[i];
    const char* staged = nullptr;
    if (W_.host) {
      Q27_CUDA(cudaStreamWaitEvent(s_, ready_[i % 2]));
      staged = ws_.stage[i % 2];
    }
    bf16* w = ws_.w;
    const size_t m = size_t(kHidden) * kHidden;
    mx8_dequant(L.q, L.span, staged, w, s_);
    mx8_dequant(L.k, L.span, staged, w + m, s_);
    mx8_dequant(L.v, L.span, staged, w + 2 * m, s_);
    mx8_dequant(L.proj, L.span, staged, wproj(), s_);
    Fp4Rows f = L.fc1;
    if (staged) {
      f.w = reinterpret_cast<const uint8_t*>(staged + (reinterpret_cast<const char*>(L.fc1.w) - L.span));
      f.sf = reinterpret_cast<const uint8_t*>(staged + (reinterpret_cast<const char*>(L.fc1.sf) - L.span));
    }
    dequant_fp4_rows(f, 0, kInter, wfc1(), s_);
    mx8_dequant(L.fc2, L.span, staged, wfc2(), s_);
    Q27_CUDA(cudaGetLastError());
    if (W_.host) {
      Q27_CUDA(cudaEventRecord(freed_[i % 2], s_));
      if (i + 2 < kLayers) issue(i + 2);
    }
  }
  bf16* wqkv() const { return ws_.w; }
  bf16* wproj() const { return reinterpret_cast<bf16*>(reinterpret_cast<char*>(ws_.w) + kWqkv); }
  bf16* wfc1() const { return reinterpret_cast<bf16*>(reinterpret_cast<char*>(ws_.w) + kWqkv + kWproj); }
  bf16* wfc2() const { return reinterpret_cast<bf16*>(reinterpret_cast<char*>(ws_.w) + kWqkv + kWproj + kWfc); }

 private:
  void issue(int i) {
    const VisionLayer& L = W_.layers[i];
    if (i >= 2) Q27_CUDA(cudaStreamWaitEvent(cs_, freed_[i % 2]));
    Q27_CUDA(cudaMemcpyAsync(ws_.stage[i % 2], L.span, L.span_bytes, cudaMemcpyHostToDevice, cs_));
    Q27_CUDA(cudaEventRecord(ready_[i % 2], cs_));
  }
  const VisionWeights& W_;
  const Ws& ws_;
  cudaStream_t s_, cs_ = nullptr;
  cudaEvent_t ready_[2] = {}, freed_[2] = {};
};

}  // namespace

namespace {
__global__ void put_rows_kernel(float* x, const int32_t* rows, const bf16* table) {
  const int r = rows[blockIdx.x];
  if (r < 0) return;
  const bf16* src = table + int64_t(r) * kOut;
  float* dst = x + int64_t(blockIdx.x) * kOut;
  for (int c = threadIdx.x * 8; c < kOut; c += blockDim.x * 8) {
    const uint4 v = *reinterpret_cast<const uint4*>(src + c);
    const bf16* b = reinterpret_cast<const bf16*>(&v);
#pragma unroll
    for (int k = 0; k < 8; k++) dst[c + k] = __bfloat162float(b[k]);
  }
}
}  // namespace

void put_image_rows(float* x, const int32_t* rows, int T, const bf16* table, cudaStream_t s) {
  if (T == 0) return;
  put_rows_kernel<<<T, 256, 0, s>>>(x, rows, table);
  Q27_CUDA(cudaGetLastError());
}

size_t vision_ws_bytes(int max_patches, bool host, size_t max_span) {
  return carve(nullptr, max_patches, host ? max_span : 0).bytes;
}

void vision_encode(const VisionWeights& W, const VisionFrame* frames, int n, int gh, int gw, bf16* out, void* base,
                   size_t ws_bytes, cudaStream_t s, int pool) {
  Q27_CHECK(pool == 1 || pool == kVideoPool, "vision: pool 1 or 2");
  Q27_CHECK(gh > 0 && gw > 0 && gh % (kMerge * pool) == 0 && gw % (kMerge * pool) == 0,
            "vision: the patch grid must be a multiple of 2 (a video's: of 4)");
  Q27_CHECK(n > 0 && int64_t(n) * gh * gw < (int64_t(1) << 30), "vision: bad frame count");
  const int pi = gh * gw, P = n * pi;
  const Ws w = carve(base, P, W.host ? W.max_span : 0);
  Q27_CHECK(w.bytes <= ws_bytes, "vision: image larger than the workspace (IMAGE_MAX_PIXELS)");
  static bool attr = false;
  if (!attr) {
    Q27_CUDA(cudaFuncSetAttribute(attn_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(kAttnSmem)));
    attr = true;
  }
  Stager st(W, w, s);

  // The rows' order and bounds: [P] order, [P] inverse, windows, frames.
  const Order ord = make_order(n, gh, gw);
  const int nwin = int(ord.win.size()) - 1;
  std::vector<int32_t> idx;
  idx.reserve(size_t(2) * P + nwin + n + 2);
  idx.insert(idx.end(), ord.order.begin(), ord.order.end());
  idx.insert(idx.end(), ord.inv.begin(), ord.inv.end());
  idx.insert(idx.end(), ord.win.begin(), ord.win.end());
  idx.insert(idx.end(), ord.frame.begin(), ord.frame.end());
  Q27_CUDA(cudaMemcpyAsync(w.idx, idx.data(), idx.size() * 4, cudaMemcpyHostToDevice, s));
  const int32_t *d_order = w.idx, *d_inv = w.idx + P, *d_win = w.idx + 2 * P, *d_frame = d_win + nwin + 1;

  // Patches (in heads), each frame's pixels through w.pix.
  const size_t fbytes = size_t(pi) * kPatch * kPatch * 3;
  for (int f = 0; f < n; f++) {
    const VisionFrame& fr = frames[f];
    Q27_CUDA(cudaMemcpyAsync(w.pix, fr.rgb, fbytes, cudaMemcpyHostToDevice, s));
    if (fr.rgb2) Q27_CUDA(cudaMemcpyAsync(w.pix + fbytes, fr.rgb2, fbytes, cudaMemcpyHostToDevice, s));
    PixelNorm nm;
    for (int c = 0; c < 3; c++) nm.mean[c] = fr.mean[c], nm.std[c] = fr.std[c];
    patches_kernel<<<grid_for(int64_t(pi) * kPatchDim), 256, 0, s>>>(w.pix, fr.rgb2 ? w.pix + fbytes : w.pix, d_order,
                                                                     f * pi, pi, pi, gw, nm, w.heads);
    Q27_CUDA(cudaStreamSynchronize(s));  // (the caller's host memory, and w.pix again for the next frame)
  }
  gemm_bf16(P, kHidden, kPatchDim, w.heads, W.patch, 1.f, nullptr, 0.f, w.x, s);
  pos_embed_kernel<<<P, 256, 0, s>>>(w.x, W.pos, d_order, pi, gh, gw);
  layernorm_kernel<<<P, 256, 0, s>>>(w.x, W.ln_pre_w, W.ln_pre_b, w.ln, true);
  Q27_CUDA(cudaGetLastError());

  const int64_t hs = int64_t(kHeads) * P * kHeadDim;  // one of q / k / v
  const float scale_log2 = 1.4426950408889634f / sqrtf(float(kHeadDim));
  for (int i = 0; i < kLayers; i++) {
    const VisionLayer& L = W.layers[i];
    st.dequant(i);
    layernorm_kernel<<<P, 256, 0, s>>>(w.x, L.ln1_w, L.ln1_b, w.ln, false);
    for (int r0 = 0; r0 < P; r0 += kRows) {
      const int rows = std::min(kRows, P - r0);
      gemm_bf16(rows, kQkv, kHidden, w.ln + int64_t(r0) * kHidden, st.wqkv(), 1.f, nullptr, 0.f, w.tmp, s);
      qkv_rope_kernel<<<rows, 256, 0, s>>>(w.tmp, L.q_b, L.k_b, L.v_b, d_order, r0, P, pi, gw, w.heads);
    }
    const bool full = is_full(i);
    const int nseg = full ? n : nwin, longest = full ? pi : ord.longest_win;
    attn_kernel<<<dim3((longest + kBm - 1) / kBm, kHeads, nseg), 128, kAttnSmem, s>>>(
        w.heads, w.heads + hs, w.heads + 2 * hs, P, full ? d_frame : d_win, scale_log2, w.o);
    Q27_CUDA(cudaGetLastError());
    for (int r0 = 0; r0 < P; r0 += kRows) {
      const int rows = std::min(kRows, P - r0);
      gemm_bf16(rows, kHidden, kHidden, w.o + int64_t(r0) * kHidden, st.wproj(), 1.f, nullptr, 0.f, w.tmp, s);
      add_out_kernel<<<grid_for(int64_t(rows) * kHidden), 256, 0, s>>>(w.x + int64_t(r0) * kHidden, w.tmp, L.proj_b, rows);
    }
    layernorm_kernel<<<P, 256, 0, s>>>(w.x, L.ln2_w, L.ln2_b, w.ln, false);
    for (int r0 = 0; r0 < P; r0 += kRows) {
      const int rows = std::min(kRows, P - r0);
      gemm_bf16(rows, kInter, kHidden, w.ln + int64_t(r0) * kHidden, st.wfc1(), L.fc1.global, nullptr, 0.f, w.tmp, s);
      gelu_kernel<<<grid_for(int64_t(rows) * kInter), 256, 0, s>>>(w.tmp, L.fc1_b, rows, kInter, w.tmp2);
      gemm_bf16(rows, kHidden, kInter, w.tmp2, st.wfc2(), 1.f, nullptr, 0.f, w.tmp, s);
      add_out_kernel<<<grid_for(int64_t(rows) * kHidden), 256, 0, s>>>(w.x + int64_t(r0) * kHidden, w.tmp, L.fc2_b, rows);
    }
    Q27_CUDA(cudaGetLastError());
  }

  // ln_post, the 2x2 blocks folded (into heads), the adapter, the projection and its norm.
  layernorm_kernel<<<P, 256, 0, s>>>(w.x, W.ln_post_w, W.ln_post_b, w.ln, false);
  // (a video: the 2 x 2 means in raster order in w.o, folded over the pooled grid)
  const bf16* src = w.ln;
  const int32_t* src_inv = d_inv;
  int fpi = pi, fgw = gw;
  if (pool > 1) {
    pool_kernel<<<P / 4, 256, 0, s>>>(w.ln, d_inv, pi, gh, gw, w.o);
    src = w.o, src_inv = nullptr, fpi = pi / 4, fgw = gw / 2;
  }
  const int M = n * fpi / 4;
  bf16* folded = w.heads;
  for (int m0 = 0; m0 < M; m0 += 4096) fold_kernel<<<std::min(4096, M - m0), 256, 0, s>>>(src, src_inv, m0, fpi, fgw,
                                                                                          folded + int64_t(m0) * kMergedDim);
  for (int m0 = 0; m0 < M; m0 += kRows) {
    const int m = std::min(kRows, M - m0);
    gemm_bf16(m, kAdapter, kMergedDim, folded + int64_t(m0) * kMergedDim, W.ad_fc1, 1.f, nullptr, 0.f, w.tmp, s);
    gelu_kernel<<<grid_for(int64_t(m) * kAdapter), 256, 0, s>>>(w.tmp, nullptr, m, kAdapter, w.tmp2);
    gemm_bf16(m, kAdapter, kAdapter, w.tmp2, W.ad_fc2, 1.f, nullptr, 0.f, w.tmp, s);
    gelu_kernel<<<grid_for(int64_t(m) * kAdapter), 256, 0, s>>>(w.tmp, nullptr, m, kAdapter, w.tmp2);
    gemm_bf16(m, kOut, kAdapter, w.tmp2, W.proj, 1.f, nullptr, 0.f, w.tmp, s);
    out_norm_kernel<<<m, 256, 0, s>>>(w.tmp, out + int64_t(m0) * kOut);
  }
  Q27_CUDA(cudaGetLastError());
}

}  // namespace glimmer
}  // namespace q27
