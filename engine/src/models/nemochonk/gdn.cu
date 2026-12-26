// The shared delta-rule kernels (common/gdn.cuh) for NemoChonk's GDP layers: a token is kUpdates of their steps (the
// decay in the first, the query in the last; gdp_prep lays them out).
#include "gdn.cuh"
#include "nemochonk.h"

namespace q27 {
template void gdn_recurrent<NemoChonk95B>(const float*, const float*, const float*, const float*, const float*, int,
                                          float*, float*, cudaStream_t);
template void gdn_recurrent_to<NemoChonk95B>(const float*, const float*, const float*, const float*, const float*, int,
                                             int64_t, const float*, float*, int64_t, int, float*, cudaStream_t);
template size_t gdn_chunk_ws_bytes<NemoChonk95B>(int);
template void gdn_chunked<NemoChonk95B>(const float*, const float*, float*, const float*, const float*, int, int,
                                        float*, float*, void*, cudaStream_t);
}  // namespace q27
