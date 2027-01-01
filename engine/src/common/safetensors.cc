#include "safetensors.h"

#include <fcntl.h>
#include <sys/stat.h>
#ifdef _WIN32
#include <io.h>
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <unistd.h>
#endif

#include <cstring>
#include <algorithm>
#include <fstream>
#include <limits>
#include <set>
#include <sstream>

#include "check.h"
#include "fs.h"

namespace q27 {
namespace {

constexpr int kGgmlNvfp4 = 40, kGgmlNvfp4Rows = 200;  // ggml's NVFP4; the engine's (GgType::kNVFP4)

std::string slurp(const std::string& path) {
  std::ifstream f(fs_path(path), std::ios::binary);
  if (!f) fail("cannot open " + path);
  std::stringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

#ifdef _WIN32
// pread for a CRT descriptor: a positioned ReadFile on its OS handle (does not move the file pointer
// for other readers; the handle is not opened for overlapped I/O, so the call is synchronous).
int64_t pread_once(int fd, char* p, int64_t len, int64_t off) {
  OVERLAPPED ov{};
  ov.Offset = DWORD(uint64_t(off));
  ov.OffsetHigh = DWORD(uint64_t(off) >> 32);
  DWORD n = 0;
  if (!ReadFile(HANDLE(_get_osfhandle(fd)), p, DWORD(len), &n, &ov)) return -1;
  return int64_t(n);
}
int open_ro(const std::string& path) {
  return ::_wopen(fs_path(path).c_str(), _O_RDONLY | _O_BINARY | _O_NOINHERIT);
}
void close_fd(int fd) { ::_close(fd); }
void drop_cached(int, int64_t, int64_t) {}  // (Windows: no per-range cache advice)
int64_t file_size(int fd) {
  struct _stat64 s{};
  Q27_CHECK(::_fstat64(fd, &s) == 0, "cannot stat checkpoint");
  return s.st_size;
}
#else
int64_t pread_once(int fd, char* p, int64_t len, int64_t off) { return ::pread(fd, p, size_t(len), off); }
int open_ro(const std::string& path) { return ::open(path.c_str(), O_RDONLY | O_CLOEXEC); }
void close_fd(int fd) { ::close(fd); }
void drop_cached(int fd, int64_t off, int64_t len) { (void)::posix_fadvise(fd, off, len, POSIX_FADV_DONTNEED); }
int64_t file_size(int fd) {
  struct stat s{};
  Q27_CHECK(::fstat(fd, &s) == 0, "cannot stat checkpoint");
  return s.st_size;
}
#endif

int dtype_bytes(const std::string& dtype) {
  if (dtype == "BOOL" || dtype == "U8" || dtype == "I8" || dtype == "F8_E4M3" || dtype == "F8_E5M2") return 1;
  if (dtype == "BF16" || dtype == "F16" || dtype == "I16" || dtype == "U16") return 2;
  if (dtype == "F32" || dtype == "I32" || dtype == "U32") return 4;
  if (dtype == "F64" || dtype == "I64" || dtype == "U64") return 8;
  fail("unsupported safetensors dtype: " + dtype);
}

void pread_all(int fd, void* dst, int64_t len, int64_t off) {
  char* p = static_cast<char*>(dst);
  while (len > 0) {
    // Bounded requests: very large single reads are slow on virtiofs / 9p.
    int64_t n = pread_once(fd, p, std::min<int64_t>(len, 64 << 20), off);
    if (n <= 0) fail("pread failed: " + std::string(strerror(errno)));
    p += n;
    off += n;
    len -= n;
  }
}

// ggml type id -> (values, bytes) per block; 0 for the types this runtime does not read.
std::pair<int, int> ggml_block(int type) {
  switch (type) {
    case 0: return {1, 4};      // F32
    case 1: return {1, 2};      // F16
    case 30: return {1, 2};     // BF16
    case 8: return {32, 34};    // Q8_0
    case 6: return {32, 22};    // Q5_0 (such a table in others' files)
    case 7: return {32, 24};    // Q5_1 (the n-gram table of unsloth's UD-Q5_* of Qwen4-35B-A3B)
    case 20: return {32, 18};   // IQ4_NL
    case 11: return {256, 110}; // Q3_K
    case 12: return {256, 144}; // Q4_K
    case 13: return {256, 176}; // Q5_K
    case 14: return {256, 210}; // Q6_K
    case 23: return {256, 136}; // IQ4_XS
    case 2: return {32, 18};    // Q4_0
    case 3: return {32, 20};    // Q4_1
    case 10: return {256, 84};  // Q2_K
    case 16: return {256, 66};  // IQ2_XXS
    case 17: return {256, 74};  // IQ2_XS
    case 22: return {256, 82};  // IQ2_S
    case 18: return {256, 98};  // IQ3_XXS
    case 21: return {256, 110}; // IQ3_S
    case 19: return {256, 50};  // IQ1_S
    case 29: return {256, 56};  // IQ1_M
    case 39: return {32, 17};   // MXFP4 (an E8M0 scale and 32 E2M1 codes)
    case 15: return {256, 292}; // Q8_K
    case 43: return {1, 1};     // F8_E4M3 (its scale: the tensor .scale)
    case kGgmlNvfp4: return {64, 36};  // NVFP4 (4 E4M3 scales, one per 16 values, and 64 E2M1 codes)
  }
  return {0, 0};
}

// Sequential reads of a GGUF header through a window of the file.
struct GgufCursor {
  int fd;
  int64_t size, pos = 0, base = 0;
  std::vector<char> buf;
  const char* take(int64_t n) {
    Q27_CHECK(n >= 0 && n <= size - pos, "truncated GGUF header");
    if (pos < base || pos + n > base + int64_t(buf.size())) {
      base = pos;
      buf.resize(size_t(std::min<int64_t>(std::max<int64_t>(n, 4 << 20), size - pos)));
      pread_all(fd, buf.data(), int64_t(buf.size()), base);
    }
    const char* p = buf.data() + (pos - base);
    pos += n;
    return p;
  }
  template <class T>
  T get() {
    T v;
    std::memcpy(&v, take(sizeof(T)), sizeof(T));
    return v;
  }
  std::string str() {
    const uint64_t n = get<uint64_t>();
    Q27_CHECK(n < (1u << 30), "invalid GGUF string");
    const char* p = take(int64_t(n));
    return std::string(p, size_t(n));
  }
  // A value of GGUF type t (arrays are skipped: the result is null).
  Json value(uint32_t t) {
    Json j;
    auto num = [&](double v) { j.kind = Json::Number, j.num = v; };
    switch (t) {
      case 0: num(get<uint8_t>()); break;
      case 1: num(get<int8_t>()); break;
      case 2: num(get<uint16_t>()); break;
      case 3: num(get<int16_t>()); break;
      case 4: num(get<uint32_t>()); break;
      case 5: num(get<int32_t>()); break;
      case 6: num(get<float>()); break;
      case 7: j.kind = Json::Bool, j.b = get<uint8_t>() != 0; break;
      case 8: j.kind = Json::String, j.str = str(); break;
      case 9: {
        const uint32_t et = get<uint32_t>();
        const uint64_t n = get<uint64_t>();
        static const int fixed[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
        Q27_CHECK(et <= 12 && et != 9, "invalid GGUF array type");
        if (et == 8) {
          for (uint64_t i = 0; i < n; i++) take(int64_t(get<uint64_t>()));
        } else {
          Q27_CHECK(n <= uint64_t(size), "invalid GGUF array");
          for (uint64_t done = 0; done < n;) {  // (in pieces: the window holds a few MB)
            const uint64_t k = std::min<uint64_t>(n - done, 1 << 20);
            take(int64_t(k) * fixed[et]);
            done += k;
          }
        }
        break;
      }
      case 10: num(double(get<uint64_t>())); break;
      case 11: num(double(get<int64_t>())); break;
      case 12: num(get<double>()); break;
      default: fail("invalid GGUF value type " + std::to_string(t));
    }
    return j;
  }
};

struct Section {
  std::string name;
  int64_t start, bytes;
};

// The directory of a single-file Basalt v2 pack.
std::vector<Section> basalt_sections(int fd) {
  const int64_t size = file_size(fd);
  struct Header { char magic[8]; uint32_t version, count; int64_t bytes; } h;
  pread_all(fd, &h, sizeof(h), 0);
  Q27_CHECK(!std::memcmp(h.magic, "BASALTMF", 8) && h.version == 2 && h.count <= 511 && size == h.bytes,
            "expected complete single-file Basalt v2 model");
  std::vector<Section> out;
  std::set<std::string> seen;
  for (uint32_t i = 0; i < h.count; ++i) {
    struct Entry { char name[64]; int64_t start, bytes; } e;
    pread_all(fd, &e, sizeof(e), 64 + 128 * i);
    const std::string name(e.name, std::find(e.name, e.name + 64, char(0)));
    Q27_CHECK(!name.empty() && seen.insert(name).second && e.start >= 65536 && e.start <= size && e.bytes >= 0 && e.bytes <= size - e.start,
              "bad Basalt section " + name);
    out.push_back({name, e.start, e.bytes});
  }
  return out;
}

}  // namespace

void SafeTensors::open_gguf(const std::string& path, const std::string& section) {
  gguf_ = true;
  meta_.kind = Json::Object;
  const int fd = open_ro(path);
  if (fd < 0) fail("cannot open " + path);
  fds_.push_back(fd);
  GgufCursor c{fd, file_size(fd)};
  int64_t base = 0;  // (the GGUF's first byte: its section's in a Basalt pack)
  if (!section.empty()) {
    const auto all = basalt_sections(fd);
    const auto s = std::find_if(all.begin(), all.end(), [&](const Section& x) { return x.name == section; });
    Q27_CHECK(s != all.end(), path + ": the pack has no section " + section);
    base = s->start, c.pos = base, c.size = base + s->bytes;
  }
  Q27_CHECK(std::memcmp(c.take(4), "GGUF", 4) == 0, path + ": not a GGUF file");
  const uint32_t version = c.get<uint32_t>();
  Q27_CHECK(version == 2 || version == 3, path + ": GGUF version " + std::to_string(version));
  const uint64_t n_tensors = c.get<uint64_t>(), n_kv = c.get<uint64_t>();
  Q27_CHECK(n_tensors < (1u << 20) && n_kv < (1u << 20), path + ": invalid GGUF header");
  for (uint64_t i = 0; i < n_kv; i++) {
    std::string key = c.str();
    Json v = c.value(c.get<uint32_t>());
    if (v.kind != Json::Null) meta_.obj[key] = std::move(v);
  }
  struct Raw {
    std::string name;
    std::vector<int64_t> shape;
    int type;
    uint64_t offset;
  };
  std::vector<Raw> raw;
  for (uint64_t i = 0; i < n_tensors; i++) {
    Raw r;
    r.name = c.str();
    const uint32_t nd = c.get<uint32_t>();
    Q27_CHECK(nd >= 1 && nd <= 4, path + ": invalid tensor rank: " + r.name);
    for (uint32_t d = 0; d < nd; d++) r.shape.insert(r.shape.begin(), int64_t(c.get<uint64_t>()));
    while (r.shape.size() > 1 && r.shape[0] == 1) r.shape.erase(r.shape.begin());  // (some files write all four)
    r.type = int(c.get<uint32_t>());
    r.offset = c.get<uint64_t>();
    raw.push_back(std::move(r));
  }
  int64_t align = 32;
  if (meta_.has("general.alignment")) align = meta_["general.alignment"].as_int();
  Q27_CHECK(align > 0 && align <= 65536, path + ": invalid alignment");
  const int64_t data = base + (c.pos - base + align - 1) / align * align;
  for (auto& r : raw) {
    TensorInfo ti;
    ti.dtype = "GGML";
    ti.ggml = r.type;
    ti.shape = r.shape;
    ti.fd = fd;
    ti.file_size = c.size;
    const auto [bv, bb] = ggml_block(r.type);
    const int64_t elements = ti.numel(), row = r.shape.back();
    if (bv) {
      Q27_CHECK(row % bv == 0, "GGUF tensor rows are not whole blocks: " + r.name);
      ti.row_bytes = row / bv * bb;
      ti.nbytes = row ? elements / row * ti.row_bytes : 0;
    }  // (other types: listed, never read)
    Q27_CHECK(r.offset <= uint64_t(c.size - base), "invalid GGUF tensor offset: " + r.name);
    if (!section.empty())
      Q27_CHECK(data <= c.size && r.offset <= uint64_t(c.size - data) &&
                    ti.nbytes <= c.size - data - int64_t(r.offset), "tensor exceeds section: " + r.name);
    ti.offset = data + int64_t(r.offset);
    Q27_CHECK(tensors_.emplace(r.name, std::move(ti)).second, "duplicate tensor: " + r.name);
  }
  for (const auto& r : raw)
    if (r.type == kGgmlNvfp4) view_nvfp4(r.name);
}

namespace {

// The low nibbles of 8 bytes (or the high ones, shifted down) as 4: nibble 2 i of the result is byte i's.
uint32_t pack_nibbles(uint64_t x) {
  x &= 0x0F0F0F0F0F0F0F0Full;
  x = (x | (x >> 4)) & 0x00FF00FF00FF00FFull;
  x = (x | (x >> 8)) & 0x0000FFFF0000FFFFull;
  return uint32_t(x | (x >> 16));
}

}  // namespace

// ggml's NVFP4 (blocks of 64 values: 4 E4M3 scales, one per 16, then the codes; of each 16, byte j has value j in its
// low nibble and value 8 + j in its high one) as the engine's rows (kernels.h GgType::kNVFP4: per 256 values 128 bytes
// of codes, the even value in the low nibble, the 16 scales and the matrix's fp32 scale). The file's scale is the
// tensor "<name without .weight>.scale" (one value, or one per expert of a 3-d tensor; none: 1).
void SafeTensors::view_nvfp4(const std::string& name) {
  TensorInfo& t = tensors_.at(name);
  const int64_t cols = t.shape.back(), rows = cols ? t.numel() / cols : 0;
  Q27_CHECK(cols % 256 == 0, "NVFP4 rows are not a multiple of 256 values: " + name);
  Q27_CHECK(t.offset <= t.file_size && t.nbytes <= t.file_size - t.offset, "truncated tensor data: " + name);
  const size_t dot = name.rfind(".weight");
  const std::string sname = (dot == std::string::npos ? name : name.substr(0, dot)) + ".scale";
  std::vector<float> scales{1.f};
  if (has(sname)) {
    const TensorInfo& s = info(sname);
    const int64_t n = s.numel();
    Q27_CHECK(s.ggml == 0 && (n == 1 || (t.shape.size() == 3 && n == t.shape[0])),
              sname + ": expected F32, one value or one per expert");
    scales.resize(size_t(n));
    read(sname, scales.data());
  }
  // (the tiles hold a scale as f16 * 2^-12: a normal f16)
  for (float g : scales) Q27_CHECK(g == 0.f || (g * 4096.f >= 6.2e-5f && g * 4096.f <= 65000.f), sname + ": out of range");
  const int fd = t.fd;
  const int64_t at0 = t.offset, src_row = t.row_bytes, row = cols / 256 * 148;
  const int64_t per_scale = scales.size() > 1 ? rows / int64_t(scales.size()) : rows;
  t.fd = -1, t.ggml = kGgmlNvfp4Rows, t.row_bytes = row, t.nbytes = rows * row;
  views_.emplace(name, [=, scales = std::move(scales)](int64_t begin, int64_t len, void* dst) {
    Q27_CHECK(begin % row == 0 && len % row == 0, "NVFP4 view: whole rows");
    const int64_t r0 = begin / row, n = len / row;
    const int64_t chunk = std::max<int64_t>(1, (4 << 20) / std::max<int64_t>(1, src_row));
    std::vector<uint8_t> raw;
    uint8_t* o = static_cast<uint8_t*>(dst);
    for (int64_t done = 0; done < n; done += chunk) {
      const int64_t k = std::min(chunk, n - done);
      raw.resize(size_t(k * src_row));
      pread_all(fd, raw.data(), k * src_row, at0 + (r0 + done) * src_row);
      drop_cached(fd, at0 + (r0 + done) * src_row, k * src_row);
      const uint8_t* s = raw.data();
      for (int64_t r = r0 + done; r < r0 + done + k; r++) {
        const float g = scales[size_t(per_scale ? r / per_scale : 0)];
        for (int64_t u = 0; u < cols / 256; u++, o += 148, s += 4 * 36) {
          for (int b = 0; b < 4; b++) {
            const uint8_t* blk = s + 36 * b;
            for (int q = 0; q < 4; q++) {
              // (unsigned scales; 0x7F is no number and counts as 0, as ggml's)
              const uint8_t e = blk[q] & 0x7F;
              o[128 + 4 * b + q] = e == 0x7F ? 0 : e;
              uint64_t x;
              std::memcpy(&x, blk + 4 + 8 * q, 8);
              const uint32_t lo = pack_nibbles(x), hi = pack_nibbles(x >> 4);
              std::memcpy(o + 32 * b + 8 * q, &lo, 4);
              std::memcpy(o + 32 * b + 8 * q + 4, &hi, 4);
            }
          }
          std::memcpy(o + 144, &g, 4);
        }
      }
    }
  });
}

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

void SafeTensors::open_basalt(const std::string& path) {
  const int fd = open_ro(path);
  Q27_CHECK(fd >= 0, "cannot open " + path);
  fds_.push_back(fd);
  const int64_t size = file_size(fd);
  for (const auto& [name, start, bytes] : basalt_sections(fd)) {
    tensors_["basalt/" + name] = {"U8", {bytes}, fd, start, bytes, size};
  }
  config_ = Json::parse(section_text("basalt/meta", 32 << 20));
  gguf_ = true;
  meta_.kind = Json::Object;
  for (const auto& [key, value] : config_["gguf_kv"].obj)
    if (value.kind != Json::Array) meta_.obj[key] = value;

  // "gguf" is a raw pool. Its directory lives in meta, not in the pool itself.
  for (const auto& [name, entry] : config_["tensors"].obj) {
    TensorInfo t = info("basalt/gguf");
    t.dtype = "GGML";
    t.ggml = int(entry["type_id"].as_int());
    const auto [values, bytes] = ggml_block(t.ggml);
    t.shape.clear();
    for (const auto& d : entry["shape"].arr) t.shape.push_back(d.as_int());
    std::reverse(t.shape.begin(), t.shape.end());
    const auto off = entry["offset"].as_int(), len = entry["bytes"].as_int();
    Q27_CHECK(values && !t.shape.empty() && t.numel() > 0 && t.shape.back() % values == 0 &&
                  off >= 0 && off <= t.nbytes && len > 0 && len <= t.nbytes - off &&
                  len % bytes == 0 && len / bytes == t.numel() / values,
              "invalid or unsupported Basalt tensor " + name + " (" + entry["type"].as_str() + ")");
    t.offset += off;
    t.nbytes = len;
    t.row_bytes = t.shape.back() / values * bytes;
    tensors_.emplace("pool/" + name, std::move(t));
  }
}

std::string SafeTensors::section_text(const std::string& name, int64_t limit) const {
  const auto len = info(name).nbytes;
  Q27_CHECK(len > 0 && len <= limit, "invalid section size: " + name);
  std::string s(size_t(len), '\0');
  read(name, s.data());
  return s;
}

void SafeTensors::add_alias(const std::string& name, const std::string& source) {
  const auto& t = info(source);
  Q27_CHECK(t.fd >= 0 && tensors_.emplace(name, t).second, "invalid tensor alias: " + name);
}

SafeTensors::SafeTensors(const std::string& dir, bool skip_missing, const std::string& section) : dir_(dir) {
  try {
    if (!section.empty()) {
      open_gguf(dir, section);
      return;
    }
    if (is_basalt(dir)) {
      open_basalt(dir);
      return;
    }
    if (dir.size() > 5 && dir.compare(dir.size() - 5, 5, ".gguf") == 0) {
      open_gguf(dir);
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
