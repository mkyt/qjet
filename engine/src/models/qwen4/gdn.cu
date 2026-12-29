// The shared delta-rule kernels (common/gdn.cuh) instantiated for Qwen4-35B-A3B: only the chunked and the recurrent
// rule (the pre / post processing is Qwen4's own, kernels.cu: sigmoid output gate, tiled value heads, GGUF weights).
#include "gdn.cuh"
#include "ops.h"
#include "qwen4.h"

namespace q27 {
template void gdn_recurrent<Qwen4_35B_A3B>(const float*, const float*, const float*, const float*, const float*, int,
                                           float*, float*, cudaStream_t);
template void gdn_recurrent_to<Qwen4_35B_A3B>(const float*, const float*, const float*, const float*, const float*,
                                              int, int64_t, const float*, float*, int64_t, int, float*, cudaStream_t, int);
template size_t gdn_chunk_ws_bytes<Qwen4_35B_A3B>(int);
template void gdn_chunked<Qwen4_35B_A3B>(const float*, const float*, float*, const float*, const float*, int, int,
                                         float*, float*, void*, cudaStream_t, float*, int);
template void gdn_chunked16<Qwen4_35B_A3B>(const bf16*, const bf16*, const bf16*, const float*, const float*, int, int,
                                           float*, bf16*, void*, cudaStream_t, float*, int);

namespace {
using M4 = Qwen4_35B_A3B;
template <bool kInPlace>
__global__ void __launch_bounds__(256) gdn_recurrent_lanes_kernel(const float* q, const float* k, const float* v,
                                                                  const float* g, const float* beta, qw4::GdnLanes L,
                                                                  float* o) {
  pdl_trigger();
  pdl_wait();
  const int z = blockIdx.z;
  const int64_t r = L.r0[z];
  gdn_recurrent_body<M4, true>(blockIdx.x, blockIdx.y * kCols, q + r * M4::kKHeads * M4::kKDim, k + r * M4::kKHeads * M4::kKDim,
                               v + r * M4::kVHeads * M4::kVDim, g + r * M4::kVHeads, beta + r * M4::kVHeads, L.k[z],
                               L.ssm[z], (kInPlace || L.k[z] == 1) ? L.ssm[z] : nullptr, o + r * M4::kVHeads * M4::kVDim);
}
template <bool kInPlace>
__global__ void __launch_bounds__(256) gdn_recurrent_lanes_fused_kernel(
    const float* q, const float* k0, const float* k1, const float* v0, const float* v1, const float* g0,
    const float* g1, const float* b0, const float* b1, const qw4::GdnPrev* prev, qw4::GdnLanes L, float* o) {
  constexpr int kRows = M4::kKDim / kGroups;
  const qw4::GdnLanes& D = L.dev ? *L.dev : L;
  const int z = blockIdx.z;
  const int h = blockIdx.x, c0 = blockIdx.y * kCols;
  const int c = threadIdx.x % kCols, r = threadIdx.x / kCols;
  const int64_t row = D.r0[z];
  const int lk = D.k[z];
  const int p = prev->cur_par;
  const int pb = prev->prev_par;
  const int pm = prev->m[z];
  const int64_t pr = prev->r0[z];
  const float* k = p ? k1 : k0;
  const float* v = p ? v1 : v0;
  const float* g = p ? g1 : g0;
  const float* beta = p ? b1 : b0;
  const bool cur_inplace = kInPlace || lk == 1;
  __shared__ float sk[M4::kKDim], sq[M4::kKDim], pk_s[kGroups][kCols], pq_s[kGroups][kCols], sdelta[kCols];
  float S[kRows];
  const int64_t soff = L.dev ? int64_t(L.layer) * M4::kVHeads * M4::kKDim * M4::kVDim : 0;
  float* st = D.ssm[z] + soff + int64_t(h) * M4::kKDim * M4::kVDim;
#pragma unroll
  for (int i = 0; i < kRows; i++) S[i] = st[(r * kRows + i) * M4::kVDim + c0 + c];  // (the step before's: no wait)
  pdl_trigger();
  pdl_wait();
  if (pm > 0) {
    const float* pk = pb ? k1 : k0;
    const float* pv = pb ? v1 : v0;
    const float* pg = pb ? g1 : g0;
    const float* pbeta = pb ? b1 : b0;
    gdn_recurrent_steps<M4, false>(h, c0, nullptr, pk + pr * M4::kKHeads * M4::kKDim,
                                   pv + pr * M4::kVHeads * M4::kVDim, pg + pr * M4::kVHeads, pbeta + pr * M4::kVHeads,
                                   pm, S, nullptr, sk, sq, pk_s, pq_s, sdelta);
    if (!cur_inplace) {
#pragma unroll
      for (int i = 0; i < kRows; i++) st[(r * kRows + i) * M4::kVDim + c0 + c] = S[i];
    }
  }
  gdn_recurrent_steps<M4, true>(h, c0, q + row * M4::kKHeads * M4::kKDim, k + row * M4::kKHeads * M4::kKDim,
                                v + row * M4::kVHeads * M4::kVDim, g + row * M4::kVHeads, beta + row * M4::kVHeads, lk,
                                S, o + row * M4::kVHeads * M4::kVDim, sk, sq, pk_s, pq_s, sdelta);
  if (cur_inplace) {
#pragma unroll
    for (int i = 0; i < kRows; i++) st[(r * kRows + i) * M4::kVDim + c0 + c] = S[i];
  }
}
__global__ void __launch_bounds__(256) gdn_recurrent_commit_lanes_kernel(const float* q, const float* k, const float* v,
                                                                         const float* g, const float* beta,
                                                                         int64_t in_stride, int64_t stride, int layers,
                                                                         qw4::CommitSsmLanes L) {
  pdl_trigger();
  pdl_wait();
  const int layer = blockIdx.z % layers, z = blockIdx.z / layers;
  const int64_t tk = int64_t(layer) * in_stride + L.r0[z];
  float* st = L.ssm[z] + int64_t(layer) * stride;
  gdn_recurrent_body<M4, false>(blockIdx.x, blockIdx.y * kCols, q ? q + tk * M4::kKHeads * M4::kKDim : nullptr,
                                k + tk * M4::kKHeads * M4::kKDim,
                                v + tk * M4::kVHeads * M4::kVDim, g + tk * M4::kVHeads, beta + tk * M4::kVHeads, L.m[z],
                                st, st, nullptr);
}
}  // namespace

void qw4::gdn_recurrent_lanes(const float* q, const float* k, const float* v, const float* g, const float* beta,
                              const GdnLanes& L, float* o, cudaStream_t s, bool inplace) {
  if (L.n == 0) return;
  if (inplace)
    launch_pdl(gdn_recurrent_lanes_kernel<true>, dim3(M4::kVHeads, M4::kVDim / kCols, L.n), dim3(256), 0, s, q, k, v, g,
               beta, L, o);
  else
    launch_pdl(gdn_recurrent_lanes_kernel<false>, dim3(M4::kVHeads, M4::kVDim / kCols, L.n), dim3(256), 0, s, q, k, v,
               g, beta, L, o);
  Q27_CUDA(cudaGetLastError());
}

void qw4::gdn_recurrent_lanes_fused(const float* q, const float* k0, const float* k1, const float* v0, const float* v1,
                                    const float* g0, const float* g1, const float* b0, const float* b1,
                                    const GdnPrev* prev, const GdnLanes& L, float* o, cudaStream_t s, bool inplace) {
  if (L.n == 0) return;
  if (inplace)
    launch_pdl(gdn_recurrent_lanes_fused_kernel<true>, dim3(M4::kVHeads, M4::kVDim / kCols, L.n), dim3(256), 0, s, q,
               k0, k1, v0, v1, g0, g1, b0, b1, prev, L, o);
  else
    launch_pdl(gdn_recurrent_lanes_fused_kernel<false>, dim3(M4::kVHeads, M4::kVDim / kCols, L.n), dim3(256), 0, s, q,
               k0, k1, v0, v1, g0, g1, b0, b1, prev, L, o);
  Q27_CUDA(cudaGetLastError());
}

void qw4::gdn_recurrent_commit_lanes(const float* q, const float* k, const float* v, const float* g, const float* beta,
                                     int64_t in_stride, int64_t stride, int layers, const CommitSsmLanes& L,
                                     cudaStream_t s) {
  if (L.n == 0 || layers == 0) return;
  launch_pdl(gdn_recurrent_commit_lanes_kernel, dim3(M4::kVHeads, M4::kVDim / kCols, layers * L.n), dim3(256), 0, s, q,
             k, v, g, beta, in_stride, stride, layers, L);
  Q27_CUDA(cudaGetLastError());
}
}  // namespace q27
