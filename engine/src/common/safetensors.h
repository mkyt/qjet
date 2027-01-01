// Reads tensors from a (sharded) safetensors checkpoint with pread, into caller-provided host memory. A path ending
// in ".gguf" opens a GGUF file (llama.cpp's format, v2 / v3) instead: its tensors by their GGUF names, dtype "GGML"
// with the ggml type id in `ggml` (NVFP4, type 40, reads as the engine's NVFP4 rows, id 200), the shape row-major (the reverse of GGUF's), and no config.json (gguf_meta() has the
// file's scalar metadata). A directory in Mistral's layout (params.json, consolidated*.safetensors) reads the same way,
// with params.json as config(). A path ending in ".safetensors" is that one file, without a config().
#pragma once

#include <cctype>
#include <functional>
#include <map>
#include <string>
#include <vector>

#include "json.h"

namespace q27 {

struct TensorInfo {
  std::string dtype;            // "BF16", "F32", "F8_E4M3", "U8", ...
  std::vector<int64_t> shape;
  int fd = -1;                  // shard file
  int64_t offset = 0;           // absolute byte offset in the shard file
  int64_t nbytes = 0;
  int64_t file_size = 0;        // checked before a read; plans may use header-only files
  int ggml = -1;                // GGUF: the ggml type id
  int64_t row_bytes = 0;        // GGUF: bytes of a row (the last dimension) in its blocks

  int64_t numel() const;
};

inline bool is_basalt(const std::string& path) {
  if (path.size() < 7) return false;
  auto suffix = path.substr(path.size() - 7);
  for (auto& c : suffix) c = char(std::tolower(static_cast<unsigned char>(c)));
  return suffix == ".basalt";
}

class SafeTensors {
 public:
  // skip_missing: shards that are not there are left out (their tensors are then not in the checkpoint).
  // section: non-empty opens a GGUF stored inside that section of a single-file Basalt pack.
  explicit SafeTensors(const std::string& dir, bool skip_missing = false, const std::string& section = {});
  ~SafeTensors();
  SafeTensors(const SafeTensors&) = delete;
  SafeTensors& operator=(const SafeTensors&) = delete;

  const Json& config() const { return config_; }
  bool gguf() const { return gguf_; }
  const Json& gguf_meta() const { return meta_; }
  bool has(const std::string& name) const { return tensors_.count(name) != 0; }
  const TensorInfo& info(const std::string& name) const;
  const std::map<std::string, TensorInfo>& tensors() const { return tensors_; }

  // Reads the whole tensor into dst (info(name).nbytes bytes).
  void read(const std::string& name, void* dst) const;
  // Reads a byte range of the tensor.
  void read_range(const std::string& name, int64_t begin, int64_t len, void* dst) const;
  // Adds a tensor computed from others: read / read_range call fill(begin, len, dst) for its bytes.
  using Fill = std::function<void(int64_t, int64_t, void*)>;
  void add_view(const std::string& name, TensorInfo info, Fill fill);
  // Expose an existing file-backed tensor under a model-specific name.
  void add_alias(const std::string& name, const std::string& source);
  std::string section_text(const std::string& name, int64_t limit) const;
  // Advises the OS to drop a read range from the page cache (Linux; a no-op elsewhere): for data copied into memory
  // the process keeps (e.g. a pinned table), so that it does not take the RAM twice.
  void drop_cache(const std::string& name, int64_t begin, int64_t len) const;
  // The same for every tensor (after a load that keeps its own copies).
  void drop_cache_all() const;

 private:
  std::string dir_;
  Json config_;
  bool gguf_ = false;
  Json meta_;  // GGUF: key -> number / string / bool (arrays are skipped)
  void open_gguf(const std::string& path, const std::string& section = {});
  void open_basalt(const std::string& path);
  void view_nvfp4(const std::string& name);  // a GGUF NVFP4 tensor as the engine's rows (type 200)
  std::vector<int> fds_;
  std::map<std::string, TensorInfo> tensors_;
  std::map<std::string, Fill> views_;
};

}  // namespace q27
