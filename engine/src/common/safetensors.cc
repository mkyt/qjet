#include "safetensors.h"

#include <algorithm>
#include <fstream>
#include <limits>
#include <set>

#include "basalt.h"
#include "check.h"
#include "file_io.h"
#include "fs.h"
#include "gguf_file.h"

namespace q27 {
namespace {

int dtype_bytes(const std::string& dtype) {
  if (dtype == "BOOL" || dtype == "U8" || dtype == "I8" || dtype == "F8_E4M3" || dtype == "F8_E5M2") return 1;
  if (dtype == "BF16" || dtype == "F16" || dtype == "I16" || dtype == "U16") return 2;
  if (dtype == "F32" || dtype == "I32" || dtype == "U32") return 4;
  if (dtype == "F64" || dtype == "I64" || dtype == "U64") return 8;
  fail("unsupported safetensors dtype: " + dtype);
}

}  // namespace

int64_t TensorInfo::numel() const {
  int64_t n = 1;
  // Check nonzero dimensions too when an empty tensor has a zero dimension.
  for (auto d : shape) {
    Q27_CHECK(d >= 0 && (!d || n <= std::numeric_limits<int64_t>::max() / d), "invalid tensor shape");
    if (d) n *= d;
  }
  if (std::find(shape.begin(), shape.end(), 0) != shape.end()) return 0;
  return n;
}

void SafeTensors::add_alias(const std::string& name, const std::string& source) {
  const auto& t = info(source);
  Q27_CHECK(t.fd >= 0 && tensors_.emplace(name, t).second, "invalid tensor alias: " + name);
}

SafeTensors::SafeTensors(const std::string& dir, bool skip_missing, const std::string& section) : dir_(dir) {
  try {
    if (!section.empty() || is_gguf(dir) || is_basalt(dir)) {
      const int fd = open_ro(dir);
      if (fd < 0) fail("cannot open " + dir);
      fds_.push_back(fd);
      gguf_ = true;
      int64_t begin = 0, end = file_size(fd);
      if (section.empty() && is_basalt(dir)) {
        BasaltPack p = open_basalt(fd, end);
        config_ = std::move(p.config), meta_ = std::move(p.kv), tensors_ = std::move(p.tensors);
        return;
      }
      if (!section.empty()) {
        const auto all = basalt_sections(fd, end);
        const auto s = std::find_if(all.begin(), all.end(), [&](const BasaltSection& x) { return x.name == section; });
        Q27_CHECK(s != all.end(), dir + ": the pack has no section " + section);
        begin = s->start, end = s->start + s->bytes;
      }
      GgufFile g = open_gguf(fd, begin, end, dir);
      meta_ = std::move(g.meta), tensors_ = std::move(g.tensors), views_ = std::move(g.views);
      return;
    }
    std::vector<std::string> shards;
    std::string base = dir;
    if (dir.size() > 12 && dir.compare(dir.size() - 12, 12, ".safetensors") == 0) {  // (one file, no config.json)
      const size_t cut = dir.find_last_of("/\\");
      base = cut == std::string::npos ? "." : dir.substr(0, cut);
      shards.push_back(cut == std::string::npos ? dir : dir.substr(cut + 1));
    } else {
      // (Mistral's own layout: params.json and consolidated*.safetensors)
      const bool mistral = !std::ifstream(fs_path(dir + "/config.json")) && std::ifstream(fs_path(dir + "/params.json"));
      config_ = Json::parse(slurp(dir + (mistral ? "/params.json" : "/config.json")));
      const std::string stem = mistral ? "consolidated.safetensors" : "model.safetensors";
      std::ifstream idx(fs_path(dir + "/" + stem + ".index.json"));
      if (idx) {
        std::set<std::string> uniq;
        Json index = Json::parse(slurp(dir + "/" + stem + ".index.json"));
        for (auto& [name, file] : index["weight_map"].obj) uniq.insert(file.as_str());
        shards.assign(uniq.begin(), uniq.end());
      } else {
        shards.push_back(stem);
      }
    }
    for (auto& shard : shards) {
      const auto relative = fs_path(shard);
      Q27_CHECK(!shard.empty() && !relative.is_absolute() && shard.find_first_of("\\:") == std::string::npos,
                "invalid shard path");
      for (const auto& component : relative)
        Q27_CHECK(component != ".." && component != ".", "invalid shard path");
      std::string path = base + "/" + shard;
      std::error_code ec;
      if (skip_missing && !std::filesystem::exists(fs_path(path), ec)) continue;
      int fd = open_ro(path);
      if (fd < 0) fail("cannot open " + path);
      fds_.push_back(fd);
      const int64_t size = file_size(fd);
      Q27_CHECK(size >= 8, "truncated safetensors header");
      uint64_t hlen = 0;
      pread_all(fd, &hlen, 8, 0);
      Q27_CHECK(hlen <= 100000000 && hlen <= uint64_t(size - 8), "invalid safetensors header length");
      std::string header(hlen, '\0');
      pread_all(fd, header.data(), int64_t(hlen), 8);
      Json h = Json::parse(header);
      Q27_CHECK(h.kind == Json::Object, "safetensors header must be an object");
      std::vector<std::pair<int64_t, int64_t>> ranges;
      for (auto& [name, t] : h.obj) {
        if (name == "__metadata__") continue;
        TensorInfo ti;
        ti.dtype = t["dtype"].as_str();
        Q27_CHECK(t["shape"].kind == Json::Array && t["data_offsets"].kind == Json::Array &&
                      t["data_offsets"].arr.size() == 2, "invalid tensor metadata: " + name);
        for (auto& d : t["shape"].arr) ti.shape.push_back(d.as_int());
        ti.fd = fd;
        int64_t b = t["data_offsets"][0].as_int(), e = t["data_offsets"][1].as_int();
        Q27_CHECK(b >= 0 && e >= b && e <= std::numeric_limits<int64_t>::max() - 8 - int64_t(hlen),
                  "invalid tensor offsets: " + name);
        const int64_t elements = ti.numel(), item_bytes = dtype_bytes(ti.dtype);
        Q27_CHECK(elements <= std::numeric_limits<int64_t>::max() / item_bytes &&
                      e - b == elements * item_bytes, "tensor shape / dtype / byte size mismatch: " + name);
        ti.offset = 8 + int64_t(hlen) + b;
        ti.nbytes = e - b;
        ti.file_size = size;
        Q27_CHECK(tensors_.emplace(name, std::move(ti)).second, "duplicate tensor: " + name);
        ranges.emplace_back(b, e);
      }
      std::sort(ranges.begin(), ranges.end());
      int64_t end = 0;
      for (auto [b, e] : ranges) {
        Q27_CHECK(b == end, "overlapping or noncontiguous tensors");
        end = e;
      }
    }
  } catch (...) {
    for (int fd : fds_) close_fd(fd);
    throw;
  }
}

SafeTensors::~SafeTensors() {
  for (int fd : fds_) close_fd(fd);
}

const TensorInfo& SafeTensors::info(const std::string& name) const {
  auto it = tensors_.find(name);
  if (it == tensors_.end()) fail("tensor not in checkpoint: " + name);
  return it->second;
}

void SafeTensors::read(const std::string& name, void* dst) const {
  const auto& t = info(name);
  read_range(name, 0, t.nbytes, dst);
}

void SafeTensors::read_range(const std::string& name, int64_t begin, int64_t len, void* dst) const {
  const auto& t = info(name);
  Q27_CHECK(begin >= 0 && len >= 0 && begin <= t.nbytes && len <= t.nbytes - begin,
            "read_range out of bounds: " + name);
  if (const auto v = views_.find(name); v != views_.end()) {
    if (len) v->second(begin, len, dst);
    return;
  }
  Q27_CHECK(t.offset <= t.file_size && begin <= t.file_size - t.offset && len <= t.file_size - t.offset - begin,
            "truncated tensor data: " + name);
  pread_all(t.fd, dst, len, t.offset + begin);
}

void SafeTensors::add_view(const std::string& name, TensorInfo info, Fill fill) {
  info.fd = -1;
  Q27_CHECK(tensors_.emplace(name, std::move(info)).second, "duplicate tensor: " + name);
  views_.emplace(name, std::move(fill));
}

void SafeTensors::drop_cache(const std::string& name, int64_t begin, int64_t len) const {
  const auto& t = info(name);
  if (t.fd >= 0) drop_cached(t.fd, t.offset + begin, len);
}

void SafeTensors::drop_cache_all() const {
  for (const auto& [name, t] : tensors_)
    if (t.fd >= 0) drop_cached(t.fd, t.offset, t.nbytes);
}

}  // namespace q27
