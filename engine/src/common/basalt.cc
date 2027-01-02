#include "basalt.h"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <set>

#include "check.h"
#include "file_io.h"
#include "gguf_file.h"

namespace q27 {

bool is_basalt(const std::string& path) {
  if (path.size() < 7) return false;
  auto suffix = path.substr(path.size() - 7);
  for (auto& c : suffix) c = char(std::tolower(static_cast<unsigned char>(c)));
  return suffix == ".basalt";
}

std::vector<BasaltSection> basalt_sections(int fd, int64_t size) {
  struct Header { char magic[8]; uint32_t version, count; int64_t bytes; } h;
  pread_all(fd, &h, sizeof(h), 0);
  Q27_CHECK(!std::memcmp(h.magic, "BASALTMF", 8) && h.version == 2 && h.count <= 511 && size == h.bytes,
            "expected complete single-file Basalt v2 model");
  std::vector<BasaltSection> out;
  std::set<std::string> seen;
  for (uint32_t i = 0; i < h.count; ++i) {
    struct Entry { char name[64]; int64_t start, bytes; } e;
    pread_all(fd, &e, sizeof(e), 64 + 128 * int64_t(i));
    const std::string name(e.name, std::find(e.name, e.name + 64, char(0)));
    Q27_CHECK(!name.empty() && seen.insert(name).second && e.start >= 65536 && e.start <= size && e.bytes >= 0 &&
                  e.bytes <= size - e.start,
              "bad Basalt section " + name);
    out.push_back({name, e.start, e.bytes});
  }
  return out;
}

BasaltPack open_basalt(int fd, int64_t size) {
  BasaltPack p;
  for (const auto& [name, start, bytes] : basalt_sections(fd, size))
    p.tensors["basalt/" + name] = {"U8", {bytes}, fd, start, bytes, size};
  auto section = [&](const std::string& name) -> const TensorInfo& {
    const auto it = p.tensors.find("basalt/" + name);
    Q27_CHECK(it != p.tensors.end(), "the pack has no section " + name);
    return it->second;
  };
  const TensorInfo& meta = section("meta");
  Q27_CHECK(meta.nbytes > 0 && meta.nbytes <= 32 << 20, "invalid Basalt section size: meta");
  std::string text(size_t(meta.nbytes), '\0');
  pread_all(fd, text.data(), meta.nbytes, meta.offset);
  p.config = Json::parse(text);
  p.kv.kind = Json::Object;
  for (const auto& [key, value] : p.config["gguf_kv"].obj)
    if (value.kind != Json::Array) p.kv.obj[key] = value;

  const TensorInfo pool = section("gguf");
  for (const auto& [name, entry] : p.config["tensors"].obj) {
    TensorInfo t = pool;
    t.dtype = "GGML";
    t.ggml = int(entry["type_id"].as_int());
    const auto [values, bytes] = ggml_block(t.ggml);
    t.shape.clear();
    for (const auto& d : entry["shape"].arr) t.shape.push_back(d.as_int());
    std::reverse(t.shape.begin(), t.shape.end());
    const int64_t off = entry["offset"].as_int(), len = entry["bytes"].as_int();
    Q27_CHECK(values && !t.shape.empty() && t.numel() > 0 && t.shape.back() % values == 0 && off >= 0 &&
                  off <= pool.nbytes && len > 0 && len <= pool.nbytes - off && len % bytes == 0 &&
                  len / bytes == t.numel() / values,
              "invalid or unsupported Basalt tensor " + name + " (" + entry["type"].as_str() + ")");
    t.offset += off;
    t.nbytes = len;
    t.row_bytes = t.shape.back() / values * bytes;
    p.tensors.emplace("pool/" + name, std::move(t));
  }
  return p;
}

std::string basalt_text(const SafeTensors& f, const std::string& section, int64_t limit) {
  const std::string name = "basalt/" + section;
  const int64_t len = f.info(name).nbytes;
  Q27_CHECK(len > 0 && len <= limit, "invalid Basalt section size: " + section);
  std::string s(size_t(len), '\0');
  f.read(name, s.data());
  return s;
}

}  // namespace q27
