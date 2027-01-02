// GGUF files (llama.cpp's format, v2 / v3): the header as tensors and metadata, which SafeTensors shows like a checkpoint's.
// What the tensors mean is read by each model's directory. (The kernels of the ggml types are in gguf*.cu.)
#pragma once

#include <map>
#include <string>
#include <utility>

#include "json.h"
#include "safetensors.h"

namespace q27 {

// Whether the path names a GGUF file (by its suffix).
bool is_gguf(const std::string& path);

// The single file of a model that a model path stands for: itself (a .gguf file or a .basalt pack), or the "gguf" of a
// directory's config.json (the server's directory of a GGUF, qjet/model_dirs.py gguf_model_dir); empty for a safetensors
// checkpoint.
std::string gguf_of(const std::string& model);

// ggml type id -> (values, bytes) per block; 0 for the types this runtime does not read.
std::pair<int, int> ggml_block(int type);

struct GgufFile {
  Json meta;  // key -> number / string / bool (arrays are skipped)
  std::map<std::string, TensorInfo> tensors;
  std::map<std::string, SafeTensors::Fill> views;  // ggml's NVFP4 tensors (type 40) as the engine's rows (type 200)
};
// The GGUF in the bytes [begin, end) of an open file: all of it, or a section of a Basalt pack (begin > 0), whose
// tensors must then lie inside. path: for the errors.
GgufFile open_gguf(int fd, int64_t begin, int64_t end, const std::string& path);

}  // namespace q27
