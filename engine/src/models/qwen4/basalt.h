// A single-file Basalt v2 pack of Qwen4-35B-A3B with NVFP4 experts (v6), shown as the GGUF's tensors, so that one loader
// reads both.
#pragma once

#include "../../common/basalt.h"

namespace q27::qw4 {

// Adds views of the pack's sections to f (an open pack: common/basalt.h) under the GGUF's tensor names.
void map_basalt(SafeTensors& f);

}  // namespace q27::qw4
