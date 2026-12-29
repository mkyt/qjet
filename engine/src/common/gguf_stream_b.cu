// gguf_stream.cuh for half of the types (Q27_GG_TYPES_B).
#include "gguf_stream.cuh"

namespace q27 {

bool gg_stream_b(GgType type, const GgParams& p, cudaStream_t s) {
  switch (type) {
#define Q27_GG_STREAM(T) \
  case T: return launch_stream<T>(p, s);
    Q27_GG_TYPES_B(Q27_GG_STREAM)
#undef Q27_GG_STREAM
    default: return false;
  }
}

}  // namespace q27
