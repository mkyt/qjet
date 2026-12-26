// Full attention of the vision towers with heads of 96 or 128 (Muse Glimmer's, NemoChonk's): non-causal over segments of
// rows (windows, or whole images), a flash-attention kernel with BF16 mma.sync.
#pragma once

#include <cstddef>
#include <cstdint>

#include "mma.cuh"

namespace q27 {

constexpr int kVitBm = 64, kVitBn = 64;  // queries per CTA (16 per warp), keys per tile
// (rows of head_dim + 8 values, for conflict-free ldmatrix)
constexpr size_t vit_attn_smem(int head_dim) { return size_t(kVitBm + 4 * kVitBn) * size_t(head_dim + 8) * sizeof(bf16); }
static __device__ __forceinline__ uint32_t vit_smem(const void* p) { return uint32_t(__cvta_generic_to_shared(p)); }

// Grid (ceil(longest segment / 64), kHeads, segments), 128 threads: each segment's rows attend to its rows. q, k, v
// [kHeads][P][kHeadDim] BF16; out [P][kHeads * kHeadDim] BF16.
template <int kHeads, int kHeadDim>
__global__ void __launch_bounds__(128) vit_attn_kernel(const bf16* q, const bf16* k, const bf16* v, int P,
                                                       const int32_t* bounds, float scale_log2, bf16* out) {
  constexpr int kBm = kVitBm, kBn = kVitBn, kStr = kHeadDim + 8, kKSteps = kHeadDim / 16, kDTiles = kHeadDim / 8;
  constexpr int kHidden = kHeads * kHeadDim;
  static_assert(kHeadDim % 32 == 0);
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
      cp_async16z(vit_smem(dst + r * kStr + ch * 8), src + int64_t(ok ? r0 + r : 0) * kHeadDim + ch * 8, ok);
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
        ldsm_x4(qf[kk], vit_smem(sQ + (warp * 16 + lane % 16) * kStr + kk * 16 + (lane / 16) * 8));
    const bf16* tK = sK + buf * kBn * kStr;
    const bf16* tV = sV + buf * kBn * kStr;
    float s[8][4] = {};
#pragma unroll
    for (int kk = 0; kk < kKSteps; kk++)
#pragma unroll
      for (int np = 0; np < 4; np++) {
        uint32_t b[4];
        ldsm_x4(b, vit_smem(tK + (np * 16 + lane % 8 + (lane / 16) * 8) * kStr + kk * 16 + ((lane / 8) % 2) * 8));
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
        ldsm_x4_trans(b, vit_smem(tV + (kk * 16 + lane % 8 + ((lane / 8) % 2) * 8) * kStr + dp * 16 + (lane / 16) * 8));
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

}  // namespace q27
