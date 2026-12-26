// NemoChonk's vision tower on the GPU (vision.h).
#include "vision.h"

#include <algorithm>
#include <cmath>

#include "common.h"
#include "kernels.h"
#include "vit_attention.cuh"

namespace q27::nc {
namespace {

using namespace pv;

constexpr int kRows = 2048;  // rows per product
constexpr size_t align256(size_t n) { return (n + 255) / 256 * 256; }

struct Ws {
  float* x;       // [P][2048] residual stream
  bf16* ln;       // [P][2048] a norm's output
  bf16* heads;    // [3][16][P][128] q, k, v; the patches first, the folded rows last
  bf16* o;        // [P][2048] attention output
  float* tmp;     // [kRows][2 x 6144]
  bf16* tmp2;     // [kRows][6144]
  bf16* w;        // a span of weights
  int32_t* seg;   // {0, P}
  size_t bytes;
};

Ws carve(void* base, int P) {
  Ws w{};
  size_t off = 0;
  auto take = [&](size_t n) {
    const size_t at = off;
    off += align256(n);
    return static_cast<char*>(base) + at;
  };
  const size_t p = size_t(P), h = kHidden;
  w.x = reinterpret_cast<float*>(take(p * h * 4));
  w.ln = reinterpret_cast<bf16*>(take(p * h * 2));
  w.heads = reinterpret_cast<bf16*>(take(3 * p * h * 2));
  w.o = reinterpret_cast<bf16*>(take(p * h * 2));
  w.tmp = reinterpret_cast<float*>(take(size_t(kRows) * 2 * kInter * 4));
  w.tmp2 = reinterpret_cast<bf16*>(take(size_t(kRows) * kInter * 2));
  w.w = reinterpret_cast<bf16*>(take(size_t(std::max({kFirstValues, kLayerValues, kLastValues})) * 2));
  w.seg = reinterpret_cast<int32_t*>(take(8));
  w.bytes = off;
  return w;
}

int grid_for(int64_t n) { return int(std::min<int64_t>((n + 255) / 256, 8192)); }

// Rows of 2048: out = bf16(x / sqrt(mean(x^2) + eps) * w); back: into x too. 256 threads, 8 values each.
__global__ void __launch_bounds__(256) rms_kernel(float* x, const bf16* w, bf16* out, bool back) {
  constexpr int kPer = kHidden / 256;
  float* xr = x + int64_t(blockIdx.x) * kHidden + threadIdx.x * kPer;
  float v[kPer], q = 0.f;
#pragma unroll
  for (int i = 0; i < kPer; i++) v[i] = xr[i], q += v[i] * v[i];
  __shared__ float red[8];
  for (int o = 16; o > 0; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
  if (threadIdx.x % 32 == 0) red[threadIdx.x / 32] = q;
  __syncthreads();
  float t = 0.f;
#pragma unroll
  for (int k = 0; k < 8; k++) t += red[k];
  const float r = rsqrtf(t / kHidden + kEps);
  bf16* o = out + int64_t(blockIdx.x) * kHidden + threadIdx.x * kPer;
  w += threadIdx.x * kPer;
#pragma unroll
  for (int i = 0; i < kPer; i++) {
    const bf16 y = __float2bfloat16(v[i] * r * __bfloat162float(w[i]));
    o[i] = y;
    if (back) xr[i] = __bfloat162float(y);
  }
}

// Rows r0 .. of q | k | v ([rows][3][16][128] fp32) -> heads [3][16][P][128]; q and k turned: pair j < 32 of the 64 by the
// patch's row * theta^(-4 j / 128), pair 32 + j by its column * theta^(-(4 j + 2) / 128). A block a row.
__global__ void qkv_kernel(const float* qkv, int r0, int P, int gw, bf16* heads) {
  constexpr int kPairs = kHeadDim / 2, kE = 3 * kHidden / 2;
  const int r = r0 + blockIdx.x;
  const float* src = qkv + int64_t(blockIdx.x) * 3 * kHidden;
  for (int e = threadIdx.x; e < kE; e += blockDim.x) {
    const int which = e / (kHidden / 2), hd = e % (kHidden / 2) / kPairs, j = e % kPairs;
    float a = src[2 * e], b = src[2 * e + 1];
    if (which < 2) {
      const bool col = j >= kPairs / 2;
      const int f = 2 * (j % (kPairs / 2)) + col;
      const float th = float(col ? r % gw : r / gw) * powf(kTheta, -float(2 * f) / kHeadDim);
      float sn, cs;
      sincosf(th, &sn, &cs);
      const float x = a * cs - b * sn;
      b = a * sn + b * cs, a = x;
    }
    *reinterpret_cast<__nv_bfloat162*>(heads + ((int64_t(which) * kHeads + hd) * P + r) * kHeadDim + 2 * j) =
        __floats2bfloat162_rn(a, b);
  }
}

__global__ void add_kernel(float* x, const float* t, int64_t n) {
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += int64_t(gridDim.x) * blockDim.x) x[i] += t[i];
}

// [rows][w1 | w3] -> bf16(silu(w1) * w3).
__global__ void glu_kernel(const float* t, int64_t rows, bf16* out) {
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < rows * kInter; i += int64_t(gridDim.x) * blockDim.x) {
    const float* row = t + i / kInter * 2 * kInter;
    const float g = row[i % kInter];
    out[i] = __float2bfloat16(g / (1.f + expf(-g)) * row[kInter + i % kInter]);
  }
}

// The adapter's GELU (projector_gelu_tanh_approximate), or a plain rounding.
__global__ void bf16_kernel(const float* t, int64_t n, bool gelu, bf16* out) {
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += int64_t(gridDim.x) * blockDim.x) {
    float v = t[i];
    if (gelu) v = 0.5f * v * (1.f + tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v)));
    out[i] = __float2bfloat16(v);
  }
}

// Folded row m of the raster of 2 x 2 blocks: element c * 4 + 2 dy + dx = the patch (2 r + dy, 2 c + dx)'s value c.
__global__ void fold_kernel(const bf16* ln, int m0, int gw, bf16* out) {
  const int m = m0 + blockIdx.x, bw = gw / 2, p = m / bw * 2 * gw + m % bw * 2;
  bf16* o = out + int64_t(blockIdx.x) * kMergedDim;
  for (int e = threadIdx.x; e < kMergedDim; e += blockDim.x)
    o[e] = ln[int64_t(p + (e % 4) / 2 * gw + e % 2) * kHidden + e / 4];
}

// Block m's row -> table row m + m / (gw / 2).
__global__ void table_kernel(const float* t, int m0, int bw, bf16* out) {
  const int m = m0 + blockIdx.x;
  const float* tr = t + int64_t(blockIdx.x) * kOut;
  bf16* o = out + int64_t(m + m / bw) * kOut;
  for (int c = threadIdx.x * 2; c < kOut; c += blockDim.x * 2)
    *reinterpret_cast<__nv_bfloat162*>(o + c) = __floats2bfloat162_rn(tr[c], tr[c + 1]);
}

}  // namespace

size_t vision_ws_bytes(int max_patches) { return carve(nullptr, max_patches).bytes; }

void vision_encode(TowerSource& W, const bf16* patches, int gh, int gw, bf16* out, void* base, size_t ws_bytes, cudaStream_t s) {
  Q27_CHECK(gh > 0 && gw > 0 && gh % 2 == 0 && gw % 2 == 0, "vision: the patch grid must be even");
  const int P = gh * gw;
  const Ws w = carve(base, P);
  Q27_CHECK(w.bytes <= ws_bytes, "vision: image larger than the workspace");
  static bool attr = false;
  if (!attr) {
    Q27_CUDA(cudaFuncSetAttribute(vit_attn_kernel<kHeads, kHeadDim>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  int(vit_attn_smem(kHeadDim))));
    attr = true;
  }
  auto span = [&](int k) {
    const bf16* h = W.get(k);
    Q27_CUDA(cudaMemcpyAsync(w.w, h, size_t(span_values(k)) * 2, cudaMemcpyHostToDevice, s));
    W.release(k, s);
  };
  const int32_t seg[2] = {0, P};
  Q27_CUDA(cudaMemcpyAsync(w.seg, seg, sizeof(seg), cudaMemcpyHostToDevice, s));
  Q27_CUDA(cudaMemcpyAsync(w.heads, patches, size_t(P) * kPatchPad * 2, cudaMemcpyHostToDevice, s));
  span(0);
  gemm_bf16(P, kHidden, kPatchPad, w.heads, w.w, 1.f, nullptr, 0.f, w.x, s);
  rms_kernel<<<P, 256, 0, s>>>(w.x, w.w + int64_t(kHidden) * kPatchPad, w.ln, true);
  Q27_CUDA(cudaGetLastError());

  const int64_t hs = int64_t(P) * kHidden;
  const float scale_log2 = 1.4426950408889634f / sqrtf(float(kHeadDim));
  const bf16 *n1 = w.w, *n2 = n1 + kHidden, *qkv = n2 + kHidden, *wo = qkv + 3 * kM, *w13 = wo + kM, *w2 = w13 + 2 * kF;
  for (int i = 0; i < kLayers; i++) {
    span(1 + i);
    rms_kernel<<<P, 256, 0, s>>>(w.x, n1, w.ln, false);
    for (int r0 = 0; r0 < P; r0 += kRows) {
      const int rows = std::min(kRows, P - r0);
      gemm_bf16(rows, 3 * kHidden, kHidden, w.ln + int64_t(r0) * kHidden, qkv, 1.f, nullptr, 0.f, w.tmp, s);
      qkv_kernel<<<rows, 256, 0, s>>>(w.tmp, r0, P, gw, w.heads);
    }
    vit_attn_kernel<kHeads, kHeadDim><<<dim3((P + kVitBm - 1) / kVitBm, kHeads, 1), 128, vit_attn_smem(kHeadDim), s>>>(
        w.heads, w.heads + hs, w.heads + 2 * hs, P, w.seg, scale_log2, w.o);
    Q27_CUDA(cudaGetLastError());
    for (int r0 = 0; r0 < P; r0 += kRows) {
      const int rows = std::min(kRows, P - r0);
      gemm_bf16(rows, kHidden, kHidden, w.o + int64_t(r0) * kHidden, wo, 1.f, nullptr, 0.f, w.tmp, s);
      add_kernel<<<grid_for(int64_t(rows) * kHidden), 256, 0, s>>>(w.x + int64_t(r0) * kHidden, w.tmp, int64_t(rows) * kHidden);
    }
    rms_kernel<<<P, 256, 0, s>>>(w.x, n2, w.ln, false);
    for (int r0 = 0; r0 < P; r0 += kRows) {
      const int rows = std::min(kRows, P - r0);
      gemm_bf16(rows, 2 * kInter, kHidden, w.ln + int64_t(r0) * kHidden, w13, 1.f, nullptr, 0.f, w.tmp, s);
      glu_kernel<<<grid_for(int64_t(rows) * kInter), 256, 0, s>>>(w.tmp, rows, w.tmp2);
      gemm_bf16(rows, kHidden, kInter, w.tmp2, w2, 1.f, nullptr, 0.f, w.tmp, s);
      add_kernel<<<grid_for(int64_t(rows) * kHidden), 256, 0, s>>>(w.x + int64_t(r0) * kHidden, w.tmp, int64_t(rows) * kHidden);
    }
    Q27_CUDA(cudaGetLastError());
  }

  span(kSpans - 1);
  const bf16 *n3 = w.w, *merge = n3 + kHidden, *in = merge + int64_t(kHidden) * kMergedDim, *o = in + int64_t(kOut) * kHidden;
  rms_kernel<<<P, 256, 0, s>>>(w.x, n3, w.ln, false);
  const int M = P / 4;
  for (int m0 = 0; m0 < M; m0 += kRows) {
    const int m = std::min(kRows, M - m0);
    fold_kernel<<<m, 256, 0, s>>>(w.ln, m0, gw, w.heads);
    gemm_bf16(m, kHidden, kMergedDim, w.heads, merge, 1.f, nullptr, 0.f, w.tmp, s);
    bf16_kernel<<<grid_for(int64_t(m) * kHidden), 256, 0, s>>>(w.tmp, int64_t(m) * kHidden, false, w.tmp2);
    gemm_bf16(m, kOut, kHidden, w.tmp2, in, 1.f, nullptr, 0.f, w.tmp, s);
    bf16_kernel<<<grid_for(int64_t(m) * kOut), 256, 0, s>>>(w.tmp, int64_t(m) * kOut, true, w.tmp2);
    gemm_bf16(m, kOut, kOut, w.tmp2, o, 1.f, nullptr, 0.f, w.tmp, s);
    table_kernel<<<m, 256, 0, s>>>(w.tmp, m0, gw / 2, out);
  }
  Q27_CUDA(cudaGetLastError());
}

}  // namespace q27::nc
