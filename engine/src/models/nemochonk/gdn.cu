// The shared delta-rule kernels (common/gdn.cuh) for NemoChonk's GDP layers: a token is kUpdates of their steps (the
// decay in the first, the query in the last; gdp_prep lays them out); and the same rule over the lanes of a decode step.
#include "gdn.cuh"
#include "nemochonk.h"
#include "ops.h"

namespace q27 {
template void gdn_recurrent<NemoChonk95B>(const float*, const float*, const float*, const float*, const float*, int,
                                          float*, float*, cudaStream_t);
template size_t gdn_chunk_ws_bytes<NemoChonk95B>(int);
template void gdn_chunked<NemoChonk95B>(const float*, const float*, float*, const float*, const float*, int, int,
                                        float*, float*, void*, cudaStream_t, float*, int);

namespace nc {
namespace {

// Blocks (value head, 32 columns, lane).
__global__ void __launch_bounds__(256) steps_kernel(const float* q, const float* k, const float* v, const float* g,
                                                    const float* beta, const LaneMap* lm, const float* ssm,
                                                    int64_t stride, float* o) {
  pdl_trigger();
  pdl_wait();
  const int z = blockIdx.z;
  const int64_t r = int64_t(lm->first[z]) * M::kUpdates;
  const int T = (lm->first[z + 1] - lm->first[z]) * M::kUpdates;
  gdn_recurrent_body<M>(blockIdx.x, blockIdx.y * kCols, q + r * M::kQ, k + r * M::kQ, v + r * M::kGv, g + r * M::kVHeads, beta + r * M::kVHeads, T,
                        ssm + lm->lane_slot[z] * stride, nullptr, o + r * M::kGv);
}

// Blocks (value head, 32 columns, layer + layers * lane): the kept rows' steps onto the slot's state.
__global__ void __launch_bounds__(256) replay_kernel(const float* k, const float* v, const float* g, const float* beta,
                                                     int rows, int layers, const LaneMap* lm, const int32_t* keep,
                                                     float* ssm, int64_t stride) {
  pdl_trigger();
  pdl_wait();
  const int l = blockIdx.z % layers, z = blockIdx.z / layers;
  if (keep[z] <= 0) return;
  const int64_t r = (int64_t(l) * rows + lm->first[z]) * M::kUpdates;
  float* st = ssm + lm->lane_slot[z] * stride + l * kSsmState;
  gdn_recurrent_body<M, false>(blockIdx.x, blockIdx.y * kCols, k + r * M::kQ, k + r * M::kQ, v + r * M::kGv, g + r * M::kVHeads, beta + r * M::kVHeads,
                               keep[z] * M::kUpdates, st, st, nullptr);
}

}  // namespace

void gdp_steps(const float* q, const float* k, const float* v, const float* g, const float* beta, const LaneMap* lm,
               int lanes, const float* ssm, int64_t stride, float* o, cudaStream_t s) {
  launch_pdl(steps_kernel, dim3(M::kVHeads, M::kVDim / kCols, lanes), dim3(256), 0, s, q, k, v, g, beta, lm, ssm, stride, o);
  Q27_CUDA(cudaGetLastError());
}

void gdp_replay(const float* k, const float* v, const float* g, const float* beta, int rows, int layers,
                const LaneMap* lm, const int32_t* keep, int lanes, float* ssm, int64_t stride, cudaStream_t s) {
  launch_pdl(replay_kernel, dim3(M::kVHeads, M::kVDim / kCols, layers * lanes), dim3(256), 0, s, k, v, g, beta, rows,
             layers, lm, keep, ssm, stride);
  Q27_CUDA(cudaGetLastError());
}

}  // namespace nc
}  // namespace q27
