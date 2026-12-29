// GGUF block weights, one product of 9 to 64 tokens (skinny_gg of gguf.cu). Its kernels are a third of all those on
// GGUF weights, so gguf_stream_a.cu and gguf_stream_b.cu each compile half of the types.
#pragma once

#include "gguf_decode.cuh"

namespace q27 {
namespace {

// ---------------------------------------------------------------- 9 to 64 tokens, a CTA an SM
//
// gg_skinny_kernel's partial sums bit for bit (gg_reduce_kernel follows). There a CTA is 64 rows of a split, two or
// three chunks of weights that wait for DRAM one after the other, and its copy of the activations leaves room for one
// CTA an SM. Here a CTA stays on its split: the tokens' values of it are staged once, and its warps stream the tiles of
// their 16-row groups, kStreamSlots - 1 of them on their way at any time.
constexpr int kStreamWarps = 4;
struct StreamPlan {
  int splits;          // CTA x: split x % splits
  int per;             // CTAs a split
  int ds, ring;        // offsets in shared memory
};

template <GgType kT, int kG, int kS>
__global__ void __launch_bounds__(kStreamWarps * 32, 1) gg_stream_kernel(GgParams p, StreamPlan f) {
  constexpr int U = gg_unit_bytes(kT), kTile = 16 * U, kMp = 8 * kG, kDs = kHasMin<kT> ? 2 : 1;
  extern __shared__ __align__(16) uint8_t smem[];
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, t = lane % 4, threads = blockDim.x;
  const int split = blockIdx.x % f.splits, c0 = split * p.chunks_per_split;
  const int n = min(p.chunks, c0 + p.chunks_per_split) - c0;
  const int arow = n * kChunk + 16, stride = f.per * kStreamWarps, groups = p.N / 16;
  int group = blockIdx.x / f.splits * kStreamWarps + warp;
  const int steps = group < groups ? (groups - group + stride - 1) / stride * n : 0;
  float* dsc = reinterpret_cast<float*>(smem + f.ds);  // [n * 8][kMp] d, then the sums
  uint8_t* ring = smem + f.ring + warp * kS * kTile;
  const uint32_t ringa = uint32_t(__cvta_generic_to_shared(ring));
  int gi = group, gc = 0, left = steps;  // the group and chunk issued next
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
#pragma unroll
  for (int i = 0; i < kS; i++) issue(i);
  pdl_trigger();
  pdl_wait();
  for (int i = threadIdx.x; i < p.M * n * (kChunk / 16); i += threads) {
    const int tok = i / (n * (kChunk / 16)), at = i % (n * (kChunk / 16));
    reinterpret_cast<uint4*>(smem + tok * arow)[at] =
        reinterpret_cast<const uint4*>(p.a + int64_t(tok) * p.K + c0 * kChunk)[at];
  }
  for (int i = threadIdx.x; i < p.M * n * 8; i += threads) {
    const int tok = i / (n * 8), u = i % (n * 8);
    const float2 v = p.ds[int64_t(tok) * (p.K / kQ8Block) + c0 * 8 + u];
    dsc[u * kMp + tok] = v.x;
    if constexpr (kDs == 2) dsc[(n * 8 + u) * kMp + tok] = v.y;
  }
  __syncthreads();
  float acc[kG][4];
#pragma unroll
  for (int i = 0; i < kG; i++) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
  int ch = 0;
#pragma unroll 1
  for (int s = 0; s < steps; s++) {
    cp_async_wait<kS - 1>();
    __syncwarp();
    const uint8_t *r0 = ring + (s % kS) * kTile + g * U, *r1 = r0 + 8 * U;
#pragma unroll
    for (int u = 0; u < kChunk / 32; u++) {
      const Frag f0 = decode<kT>(r0, u, t), f1 = decode<kT>(r1, u, t);
      const float2* du = reinterpret_cast<const float2*>(dsc + (ch * 8 + u) * kMp + 2 * t);
      const float2* su = reinterpret_cast<const float2*>(dsc + ((n + ch) * 8 + u) * kMp + 2 * t);
      const uint8_t* xu = smem + g * arow + ch * kChunk + 32 * u + 4 * t;
#pragma unroll
      for (int i = 0; i < kG; i++) {
        const uint8_t* xb = xu + 8 * i * arow;
        const uint32_t b[2] = {ld32(xb), ld32(xb + 16)};
        const float2 d = du[4 * i];
        frag_products<kT>(f0, f1, b, d, kHasMin<kT> ? su[4 * i] : make_float2(0.f, 0.f), acc[i]);
      }
    }
    __syncwarp();  // (the slot is read: the tile kS steps on takes it)
    issue(s % kS);
    if (++ch < n) continue;
    ch = 0;
#pragma unroll
    for (int i = 0; i < kG; i++)
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const int row = group * 16 + g + 8 * (j / 2), tok = 8 * i + 2 * t + j % 2;
        if (tok < p.M) {
          const int64_t at = int64_t(tok) * p.N + row;
          if (p.splits > 1)
            p.part[int64_t(split) * p.M * p.N + at] = acc[i][j];
          else
            p.d[at] = p.c ? fmaf(p.beta, p.c[at], acc[i][j]) : acc[i][j];
        }
        acc[i][j] = 0.f;
      }
    group += stride;
  }
  cp_async_wait<0>();
}

template <GgType kT, int kG, int kS>
bool launch_stream_g(const GgParams& p, cudaStream_t s) {
  constexpr int kTile = 16 * gg_unit_bytes(kT), kMp = 8 * kG, kMax = 99 * 1024;
  const int groups = p.N / 16, n = p.chunks_per_split;
  StreamPlan f{};
  f.splits = p.splits;
  f.per = std::min(device_sms() / p.splits, (groups + kStreamWarps - 1) / kStreamWarps);
  f.ds = kMp * (n * kChunk + 16);
  f.ring = f.ds + kMp * n * 8 * 4 * (kHasMin<kT> ? 2 : 1);
  const int smem = f.ring + kStreamWarps * kS * kTile;
  if (f.per < 1 || smem > kMax) return false;
  static const bool set = [] {
    Q27_CUDA(cudaFuncSetAttribute(gg_stream_kernel<kT, kG, kS>, cudaFuncAttributeMaxDynamicSharedMemorySize, kMax));
    return true;
  }();
  (void)set;
  launch_pdl(gg_stream_kernel<kT, kG, kS>, dim3(unsigned(f.per * f.splits)), dim3(kStreamWarps * 32), size_t(smem), s, p,
             f);
  return true;
}

template <GgType kT>
bool launch_stream(const GgParams& p, cudaStream_t s) {
  switch ((p.M + 7) / 8) {
#define Q27_GS_CASE(G) \
  case G: return launch_stream_g<kT, G, 3>(p, s) || launch_stream_g<kT, G, 2>(p, s);
    Q27_GS_CASE(2) Q27_GS_CASE(3) Q27_GS_CASE(4) Q27_GS_CASE(5) Q27_GS_CASE(6) Q27_GS_CASE(7) Q27_GS_CASE(8)
#undef Q27_GS_CASE
  }
  return false;
}

}  // namespace
}  // namespace q27
