// The shared RMSNorm + activation quantization kernels (common/norm.cuh) instantiated for Muse Glimmer.
#include "glimmer.h"
#include "norm.cuh"

namespace q27 {
Q27_INSTANTIATE_NORM(Glimmer30B)
}  // namespace q27
