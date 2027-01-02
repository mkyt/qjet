// The container of a single-file Basalt v2 pack (.basalt): its sections, its metadata and the tensors of its raw pool.
// Nothing here knows a model; what the sections hold is read by the model's directory (models/qwen4/basalt.cc).
#pragma once

#include <functional>
#include <map>
#include <string>
#include <vector>

#include "json.h"
#include "safetensors.h"

namespace q27 {

// Whether the path names a pack (by its suffix, in any case).
bool is_basalt(const std::string& path);

// Reads len bytes of the pack at off into dst, or throws.
using BasaltRead = std::function<void(void* dst, int64_t len, int64_t off)>;

struct BasaltSection {
  std::string name;
  int64_t start, bytes;
};

// The pack's directory. Throws unless the file (size bytes) is a complete v2 pack.
std::vector<BasaltSection> basalt_sections(int64_t size, const BasaltRead& read);

// A pack as SafeTensors shows it: every section as the U8 tensor "basalt/<section>", and every tensor of the raw pool
// (the section "gguf", whose directory is in the metadata) as "pool/<name>" in its ggml type.
struct BasaltPack {
  Json config;  // the section "meta"
  Json kv;      // its GGUF keys: number / string / bool (arrays are skipped)
  std::map<std::string, TensorInfo> tensors;
};
BasaltPack open_basalt(int fd, int64_t size, const BasaltRead& read);

// A section of an open pack as text, of at most limit bytes.
std::string basalt_text(const SafeTensors& f, const std::string& section, int64_t limit);

}  // namespace q27
