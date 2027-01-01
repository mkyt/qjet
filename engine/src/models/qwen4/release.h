// The safetensors release of Qwen4-35B-A3B with NVFP4 routed experts (RadixArk/Qwen4-35B-A3B-NVFP4), shown as the GGUF's
// tensors, so that one loader reads both.
#pragma once

#include <memory>
#include <string>

#include "../../common/safetensors.h"

namespace q27::qw4 {

// Map the sections of a Basalt pack into the same tensor names.
void map_basalt(SafeTensors& f);

// A directory with the release (its config.json and shard index).
bool is_release(const std::string& path);

// The release with views under the GGUF's tensor names: blk.<0..39>.* and the output's, or, with mtp, the MTP block's
// (blk.40.*). The experts keep their NVFP4 values (GgType::kNVFP4); the BF16 projections become Q8_0; norms, routers
// and the small BF16 tensors are the GGUF's bit for bit. The n-gram table has no view (its shards may be missing).
std::unique_ptr<SafeTensors> open_release(const std::string& path, bool mtp);

}  // namespace q27::qw4
