// The delta rule of a few steps on one block (gdn.cuh).
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <type_traits>

#include "common.h"

namespace q27 {
namespace {

template <class T>
struct GdnId {
  using type = T;
};

__device__ __forceinline__ float ssm_load(const float* p) { return *p; }
__device__ __forceinline__ float ssm_load(const __half* p) { return __half2float(*p); }
__device__ __forceinline__ float ssm_load(const __nv_bfloat16* p) { return __bfloat162float(*p); }

__device__ __forceinline__ void ssm_store(float* p, float v) { *p = v; }
__device__ __forceinline__ void ssm_store(__half* p, float v) { *p = __float2half_rn(v); }
__device__ __forceinline__ void ssm_store(__nv_bfloat16* p, float v) { *p = __float2bfloat16_rn(v); }

template <class St>
__device__ __forceinline__ float ssm_round(float v) {
  if constexpr (std::is_same_v<St, __half>) return __half2float(__float2half_rn(v));
  else if constexpr (std::is_same_v<St, __nv_bfloat16>) return __bfloat162float(__float2bfloat16_rn(v));
  else return v;
}

// Block per (value head, 32 dv columns); thread (r, c) holds S[16r .. 16r+15][c] in registers.
// Per token: S *= exp(g); kv = S^T k; sq = S^T q; delta = (v - kv) * beta; o = sq + delta (k.q);
// S += k delta^T.
constexpr int kCols = 32, kGroups = 8;
// (st_in / st_out: the state before / after the T tokens; the same pointer updates it in place; st_out null: not
// written.)
struct GdnNow {
  __device__ __forceinline__ void operator()() const {}
};
template <class M, bool kOut = true, class St = float>
__device__ __forceinline__ void gdn_recurrent_steps(int h, int c0, const float* q, const float* k, const float* v,
                                                    const float* g, const float* beta, int T,
                                                    float (&S)[M::kKDim / kGroups], float* o, float (&sk)[M::kKDim],
                                                    float (&sq)[M::kKDim], float (&pk)[kGroups][kCols],
                                                    float (&pq)[kGroups][kCols], float (&sdelta)[kCols]) {
  constexpr int kRows = M::kKDim / kGroups;
  const int c = threadIdx.x % kCols, r = threadIdx.x / kCols;
  const int kh = h / (M::kVHeads / M::kKHeads);
  for (int t = 0; t < T; t++) {
    __syncthreads();
    if (threadIdx.x < M::kKDim)
      sk[threadIdx.x] = k[(int64_t(t) * M::kKHeads + kh) * M::kKDim + threadIdx.x];
    else if constexpr (kOut)
      sq[threadIdx.x - M::kKDim] = q[(int64_t(t) * M::kKHeads + kh) * M::kKDim + threadIdx.x - M::kKDim];
    __syncthreads();
    float decay = expf(g[int64_t(t) * M::kVHeads + h]);
    float ak = 0.f, aq = 0.f;
#pragma unroll
    for (int i = 0; i < kRows; i++) {
      S[i] *= decay;
      ak += S[i] * sk[r * kRows + i];
      if constexpr (kOut) aq += S[i] * sq[r * kRows + i];
    }
    pk[r][c] = ak;
    if constexpr (kOut) pq[r][c] = aq;
    __syncthreads();
    if (r == 0) {
      float kv = 0.f, qv = 0.f, kq = 0.f;
#pragma unroll
      for (int i = 0; i < kGroups; i++) {
        kv += pk[i][c];
        if constexpr (kOut) qv += pq[i][c];
      }
      if constexpr (kOut) {
#pragma unroll
        for (int i = 0; i < M::kKDim / 32; i++) kq += sk[c + 32 * i] * sq[c + 32 * i];
        for (int s = 16; s > 0; s >>= 1) kq += __shfl_xor_sync(0xffffffffu, kq, s);
      }
      int64_t vi = (int64_t(t) * M::kVHeads + h) * M::kVDim + c0 + c;
      float d = (v[vi] - kv) * beta[int64_t(t) * M::kVHeads + h];
      sdelta[c] = d;
      if constexpr (kOut) o[vi] = qv + d * kq;
    }
    __syncthreads();
    float d = sdelta[c];
#pragma unroll
    for (int i = 0; i < kRows; i++) {
      S[i] += sk[r * kRows + i] * d;
      if constexpr (!std::is_same_v<St, float>) S[i] = ssm_round<St>(S[i]);
    }
  }
}

// (ready: called between the load of the state and the first use of the tokens)
template <class M, bool kOut = true, class W = GdnNow, class St = float>
__device__ __forceinline__ void gdn_recurrent_body(int h, int c0, const float* q, const float* k, const float* v,
                                                   const float* g, const float* beta, int T, const St* st_in,
                                                   typename GdnId<St>::type* st_out, float* o, const W& ready = W()) {
  constexpr int kRows = M::kKDim / kGroups;
  int c = threadIdx.x % kCols, r = threadIdx.x / kCols;
  __shared__ float sk[M::kKDim], sq[M::kKDim], pk[kGroups][kCols], pq[kGroups][kCols], sdelta[kCols];
  float S[kRows];
  const St* st = st_in + int64_t(h) * M::kKDim * M::kVDim;
#pragma unroll
  for (int i = 0; i < kRows; i++) S[i] = ssm_load(st + (r * kRows + i) * M::kVDim + c0 + c);
  ready();
  gdn_recurrent_steps<M, kOut, St>(h, c0, q, k, v, g, beta, T, S, o, sk, sq, pk, pq, sdelta);
  if (!st_out) return;  // (the output only: a batched step's verify, its commit replays)
  St* so = st_out + int64_t(h) * M::kKDim * M::kVDim;
#pragma unroll
  for (int i = 0; i < kRows; i++) ssm_store(so + (r * kRows + i) * M::kVDim + c0 + c, S[i]);
}

}  // namespace
}  // namespace q27
