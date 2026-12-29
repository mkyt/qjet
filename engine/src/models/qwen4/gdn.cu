// The shared delta-rule kernels (common/gdn.cuh) instantiated for Qwen4-35B-A3B: only the chunked and the recurrent
// rule (the pre / post processing is Qwen4's own, kernels.cu: sigmoid output gate, tiled value heads, GGUF weights).
#include "gdn.cuh"
#include "ops.h"
#include "qwen4.h"

namespace q27 {
template size_t gdn_chunk_ws_bytes<Qwen4_35B_A3B>(int);

namespace {
using M4 = Qwen4_35B_A3B;

template <bool kInPlace, class St>
__global__ void __launch_bounds__(256) gdn_recurrent_lanes_kernel(const float* q, const float* k, const float* v,
                                                                  const float* g, const float* beta, qw4::GdnLanes L,
                                                                  float* o) {
  pdl_trigger();
  pdl_wait();
  const int z = blockIdx.z;
  const int64_t r = L.r0[z];
  St* st = static_cast<St*>(L.ssm[z]);
  gdn_recurrent_body<M4, true, GdnNow, St>(blockIdx.x, blockIdx.y * kCols, q + r * M4::kKHeads * M4::kKDim,
                                           k + r * M4::kKHeads * M4::kKDim, v + r * M4::kVHeads * M4::kVDim,
                                           g + r * M4::kVHeads, beta + r * M4::kVHeads, L.k[z], st,
                                           (kInPlace || L.k[z] == 1) ? st : nullptr, o + r * M4::kVHeads * M4::kVDim);
}

template <bool kInPlace, class St>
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
  St* st = static_cast<St*>(D.ssm[z]) + soff + int64_t(h) * M4::kKDim * M4::kVDim;
#pragma unroll
  for (int i = 0; i < kRows; i++) S[i] = ssm_load(st + (r * kRows + i) * M4::kVDim + c0 + c);  // (the step before's: no wait)
  pdl_trigger();
  pdl_wait();
  if (pm > 0) {
    const float* pk = pb ? k1 : k0;
    const float* pv = pb ? v1 : v0;
    const float* pg = pb ? g1 : g0;
    const float* pbeta = pb ? b1 : b0;
    gdn_recurrent_steps<M4, false, St>(h, c0, nullptr, pk + pr * M4::kKHeads * M4::kKDim,
                                       pv + pr * M4::kVHeads * M4::kVDim, pg + pr * M4::kVHeads,
                                       pbeta + pr * M4::kVHeads, pm, S, nullptr, sk, sq, pk_s, pq_s, sdelta);
    if (!cur_inplace) {
#pragma unroll
      for (int i = 0; i < kRows; i++) ssm_store(st + (r * kRows + i) * M4::kVDim + c0 + c, S[i]);
    }
  }
  gdn_recurrent_steps<M4, true, St>(h, c0, q + row * M4::kKHeads * M4::kKDim, k + row * M4::kKHeads * M4::kKDim,
                                    v + row * M4::kVHeads * M4::kVDim, g + row * M4::kVHeads, beta + row * M4::kVHeads,
                                    lk, S, o + row * M4::kVHeads * M4::kVDim, sk, sq, pk_s, pq_s, sdelta);
  if (cur_inplace) {
#pragma unroll
    for (int i = 0; i < kRows; i++) ssm_store(st + (r * kRows + i) * M4::kVDim + c0 + c, S[i]);
  }
}

template <class St>
__global__ void __launch_bounds__(256) gdn_recurrent_commit_lanes_kernel(const float* q, const float* k, const float* v,
                                                                         const float* g, const float* beta,
                                                                         int64_t in_stride, int64_t stride, int layers,
                                                                         qw4::CommitSsmLanes L) {
  pdl_trigger();
  pdl_wait();
  const int layer = blockIdx.z % layers, z = blockIdx.z / layers;
  const int64_t tk = int64_t(layer) * in_stride + L.r0[z];
  St* st = static_cast<St*>(L.ssm[z]) + int64_t(layer) * stride;
  gdn_recurrent_body<M4, false, GdnNow, St>(blockIdx.x, blockIdx.y * kCols,
                                            q ? q + tk * M4::kKHeads * M4::kKDim : nullptr,
                                            k + tk * M4::kKHeads * M4::kKDim, v + tk * M4::kVHeads * M4::kVDim,
                                            g + tk * M4::kVHeads, beta + tk * M4::kVHeads, L.m[z], st, st, nullptr);
}

template <class St>
void launch_lanes(const float* q, const float* k, const float* v, const float* g, const float* beta,
                  const qw4::GdnLanes& L, float* o, cudaStream_t s, bool inplace) {
  if (inplace)
    launch_pdl(gdn_recurrent_lanes_kernel<true, St>, dim3(M4::kVHeads, M4::kVDim / kCols, L.n), dim3(256), 0, s, q, k,
               v, g, beta, L, o);
  else
    launch_pdl(gdn_recurrent_lanes_kernel<false, St>, dim3(M4::kVHeads, M4::kVDim / kCols, L.n), dim3(256), 0, s, q, k,
               v, g, beta, L, o);
}

template <class St>
void launch_lanes_fused(const float* q, const float* k0, const float* k1, const float* v0, const float* v1,
                        const float* g0, const float* g1, const float* b0, const float* b1, const qw4::GdnPrev* prev,
                        const qw4::GdnLanes& L, float* o, cudaStream_t s, bool inplace) {
  if (inplace)
    launch_pdl(gdn_recurrent_lanes_fused_kernel<true, St>, dim3(M4::kVHeads, M4::kVDim / kCols, L.n), dim3(256), 0, s,
               q, k0, k1, v0, v1, g0, g1, b0, b1, prev, L, o);
  else
    launch_pdl(gdn_recurrent_lanes_fused_kernel<false, St>, dim3(M4::kVHeads, M4::kVDim / kCols, L.n), dim3(256), 0, s,
               q, k0, k1, v0, v1, g0, g1, b0, b1, prev, L, o);
}

template <class St>
void launch_commit_lanes(const float* q, const float* k, const float* v, const float* g, const float* beta,
                         int64_t in_stride, int64_t stride, int layers, const qw4::CommitSsmLanes& L, cudaStream_t s) {
  launch_pdl(gdn_recurrent_commit_lanes_kernel<St>, dim3(M4::kVHeads, M4::kVDim / kCols, layers * L.n), dim3(256), 0, s,
             q, k, v, g, beta, in_stride, stride, layers, L);
}
}  // namespace

void qw4::gdn_recurrent(const float* q, const float* k, const float* v, const float* g, const float* beta, int T,
                        void* state, float* o, SsmType stype, cudaStream_t s) {
  switch (stype) {
    case SsmType::kF32: gdn_recurrent_t<M4, float>(q, k, v, g, beta, T, static_cast<float*>(state), o, s); break;
    case SsmType::kF16: gdn_recurrent_t<M4, __half>(q, k, v, g, beta, T, static_cast<__half*>(state), o, s); break;
    case SsmType::kBf16:
      gdn_recurrent_t<M4, __nv_bfloat16>(q, k, v, g, beta, T, static_cast<__nv_bfloat16*>(state), o, s);
      break;
  }
}

void qw4::gdn_recurrent_to(const float* q, const float* k, const float* v, const float* g, const float* beta, int T,
                           int64_t in_stride, const void* st_in, void* st_out, int64_t stride, int layers, float* o,
                           SsmType stype, cudaStream_t s, int few) {
  switch (stype) {
    case SsmType::kF32:
      gdn_recurrent_to_t<M4, float>(q, k, v, g, beta, T, in_stride, static_cast<const float*>(st_in),
                                    static_cast<float*>(st_out), stride, layers, o, s, few);
      break;
    case SsmType::kF16:
      gdn_recurrent_to_t<M4, __half>(q, k, v, g, beta, T, in_stride, static_cast<const __half*>(st_in),
                                     static_cast<__half*>(st_out), stride, layers, o, s, few);
      break;
    case SsmType::kBf16:
      gdn_recurrent_to_t<M4, __nv_bfloat16>(q, k, v, g, beta, T, in_stride, static_cast<const __nv_bfloat16*>(st_in),
                                            static_cast<__nv_bfloat16*>(st_out), stride, layers, o, s, few);
      break;
  }
}

void qw4::gdn_chunked(const float* q, const float* k, float* v, const float* g, const float* beta, int T, int pos0,
                      void* state, float* o, void* ws, SsmType stype, cudaStream_t s, void* snap, int snap_row) {
  switch (stype) {
    case SsmType::kF32:
      gdn_chunked_t<M4, float>(q, k, v, g, beta, T, pos0, static_cast<float*>(state), o, ws, s,
                               static_cast<float*>(snap), snap_row);
      break;
    case SsmType::kF16:
      gdn_chunked_t<M4, __half>(q, k, v, g, beta, T, pos0, static_cast<__half*>(state), o, ws, s,
                                static_cast<__half*>(snap), snap_row);
      break;
    case SsmType::kBf16:
      gdn_chunked_t<M4, __nv_bfloat16>(q, k, v, g, beta, T, pos0, static_cast<__nv_bfloat16*>(state), o, ws, s,
                                       static_cast<__nv_bfloat16*>(snap), snap_row);
      break;
  }
}

void qw4::gdn_chunked16(const bf16* q, const bf16* k, const bf16* v, const float* g, const float* beta, int T, int pos0,
                        void* state, bf16* o, void* ws, SsmType stype, cudaStream_t s, void* snap, int snap_row) {
  switch (stype) {
    case SsmType::kF32:
      gdn_chunked16_t<M4, float>(q, k, v, g, beta, T, pos0, static_cast<float*>(state), o, ws, s,
                                 static_cast<float*>(snap), snap_row);
      break;
    case SsmType::kF16:
      gdn_chunked16_t<M4, __half>(q, k, v, g, beta, T, pos0, static_cast<__half*>(state), o, ws, s,
                                  static_cast<__half*>(snap), snap_row);
      break;
    case SsmType::kBf16:
      gdn_chunked16_t<M4, __nv_bfloat16>(q, k, v, g, beta, T, pos0, static_cast<__nv_bfloat16*>(state), o, ws, s,
                                         static_cast<__nv_bfloat16*>(snap), snap_row);
      break;
  }
}

void qw4::gdn_recurrent_lanes(const float* q, const float* k, const float* v, const float* g, const float* beta,
                              const GdnLanes& L, float* o, cudaStream_t s, bool inplace, SsmType stype) {
  if (L.n == 0) return;
  switch (stype) {
    case SsmType::kF32: launch_lanes<float>(q, k, v, g, beta, L, o, s, inplace); break;
    case SsmType::kF16: launch_lanes<__half>(q, k, v, g, beta, L, o, s, inplace); break;
    case SsmType::kBf16: launch_lanes<__nv_bfloat16>(q, k, v, g, beta, L, o, s, inplace); break;
  }
  Q27_CUDA(cudaGetLastError());
}

void qw4::gdn_recurrent_lanes_fused(const float* q, const float* k0, const float* k1, const float* v0, const float* v1,
                                    const float* g0, const float* g1, const float* b0, const float* b1,
                                    const GdnPrev* prev, const GdnLanes& L, float* o, cudaStream_t s, bool inplace,
                                    SsmType stype) {
  if (L.n == 0) return;
  switch (stype) {
    case SsmType::kF32: launch_lanes_fused<float>(q, k0, k1, v0, v1, g0, g1, b0, b1, prev, L, o, s, inplace); break;
    case SsmType::kF16: launch_lanes_fused<__half>(q, k0, k1, v0, v1, g0, g1, b0, b1, prev, L, o, s, inplace); break;
    case SsmType::kBf16:
      launch_lanes_fused<__nv_bfloat16>(q, k0, k1, v0, v1, g0, g1, b0, b1, prev, L, o, s, inplace);
      break;
  }
  Q27_CUDA(cudaGetLastError());
}

void qw4::gdn_recurrent_commit_lanes(const float* q, const float* k, const float* v, const float* g, const float* beta,
                                     int64_t in_stride, int64_t stride, int layers, const CommitSsmLanes& L,
                                     cudaStream_t s, SsmType stype) {
  if (L.n == 0 || layers == 0) return;
  switch (stype) {
    case SsmType::kF32: launch_commit_lanes<float>(q, k, v, g, beta, in_stride, stride, layers, L, s); break;
    case SsmType::kF16: launch_commit_lanes<__half>(q, k, v, g, beta, in_stride, stride, layers, L, s); break;
    case SsmType::kBf16: launch_commit_lanes<__nv_bfloat16>(q, k, v, g, beta, in_stride, stride, layers, L, s); break;
  }
  Q27_CUDA(cudaGetLastError());
}
}  // namespace q27
