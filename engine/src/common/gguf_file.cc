#include "gguf_file.h"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <iterator>
#include <vector>

#include "basalt.h"
#include "check.h"
#include "file_io.h"
#include "fs.h"

namespace q27 {
namespace {

constexpr int kGgmlNvfp4 = 40, kGgmlNvfp4Rows = 200;  // ggml's NVFP4; the engine's (GgType::kNVFP4)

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

// The low nibbles of 8 bytes (or the high ones, shifted down) as 4: nibble 2 i of the result is byte i's.
uint32_t pack_nibbles(uint64_t x) {
  x &= 0x0F0F0F0F0F0F0F0Full;
  x = (x | (x >> 4)) & 0x00FF00FF00FF00FFull;
  x = (x | (x >> 8)) & 0x0000FFFF0000FFFFull;
  return uint32_t(x | (x >> 16));
}

// ggml's NVFP4 (blocks of 64 values: 4 E4M3 scales, one per 16, then the codes; of each 16, byte j has value j in its
// low nibble and value 8 + j in its high one) as the engine's rows (kernels.h GgType::kNVFP4: per 256 values 128 bytes
// of codes, the even value in the low nibble, the 16 scales and the matrix's fp32 scale). The file's scale is the
// tensor "<name without .weight>.scale" (one value, or one per expert of a 3-d tensor; none: 1).
void view_nvfp4(GgufFile& g, const std::string& name) {
  TensorInfo& t = g.tensors.at(name);
  const int64_t cols = t.shape.back(), rows = cols ? t.numel() / cols : 0;
  Q27_CHECK(cols % 256 == 0, "NVFP4 rows are not a multiple of 256 values: " + name);
  Q27_CHECK(t.offset <= t.file_size && t.nbytes <= t.file_size - t.offset, "truncated tensor data: " + name);
  const size_t dot = name.rfind(".weight");
  const std::string sname = (dot == std::string::npos ? name : name.substr(0, dot)) + ".scale";
  std::vector<float> scales{1.f};
  if (const auto it = g.tensors.find(sname); it != g.tensors.end()) {
    const TensorInfo& s = it->second;
    const int64_t n = s.numel();
    Q27_CHECK(s.ggml == 0 && (n == 1 || (t.shape.size() == 3 && n == t.shape[0])),
              sname + ": expected F32, one value or one per expert");
    scales.resize(size_t(n));
    Q27_CHECK(s.offset <= s.file_size && s.nbytes <= s.file_size - s.offset, "truncated tensor data: " + sname);
    pread_all(s.fd, scales.data(), s.nbytes, s.offset);
  }
  // (the tiles hold a scale as f16 * 2^-12: a normal f16)
  for (float x : scales) Q27_CHECK(x == 0.f || (x * 4096.f >= 6.2e-5f && x * 4096.f <= 65000.f), sname + ": out of range");
  const int fd = t.fd;
  const int64_t at0 = t.offset, src_row = t.row_bytes, row = cols / 256 * 148;
  const int64_t per_scale = scales.size() > 1 ? rows / int64_t(scales.size()) : rows;
  t.fd = -1, t.ggml = kGgmlNvfp4Rows, t.row_bytes = row, t.nbytes = rows * row;
  g.views.emplace(name, [=, scales = std::move(scales)](int64_t begin, int64_t len, void* dst) {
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
        const float scale = scales[size_t(per_scale ? r / per_scale : 0)];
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
          std::memcpy(o + 144, &scale, 4);
        }
      }
    }
  });
}

}  // namespace

bool is_gguf(const std::string& path) { return path.size() > 5 && path.compare(path.size() - 5, 5, ".gguf") == 0; }

std::string gguf_of(const std::string& model) {
  if (is_gguf(model) || is_basalt(model)) return model;
  std::ifstream f(fs_path(model + "/config.json"));
  if (!f) return {};
  const Json c = Json::parse(std::string(std::istreambuf_iterator<char>(f), {}));
  return c.kind == Json::Object && c.has("gguf") && c["gguf"].kind == Json::String ? c["gguf"].as_str() : std::string();
}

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

GgufFile open_gguf(int fd, int64_t begin, int64_t end, const std::string& path) {
  GgufFile g;
  g.meta.kind = Json::Object;
  GgufCursor c{fd, end, begin};
  Q27_CHECK(std::memcmp(c.take(4), "GGUF", 4) == 0, path + ": not a GGUF file");
  const uint32_t version = c.get<uint32_t>();
  Q27_CHECK(version == 2 || version == 3, path + ": GGUF version " + std::to_string(version));
  const uint64_t n_tensors = c.get<uint64_t>(), n_kv = c.get<uint64_t>();
  Q27_CHECK(n_tensors < (1u << 20) && n_kv < (1u << 20), path + ": invalid GGUF header");
  for (uint64_t i = 0; i < n_kv; i++) {
    std::string key = c.str();
    Json v = c.value(c.get<uint32_t>());
    if (v.kind != Json::Null) g.meta.obj[key] = std::move(v);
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
  if (g.meta.has("general.alignment")) align = g.meta["general.alignment"].as_int();
  Q27_CHECK(align > 0 && align <= 65536, path + ": invalid alignment");
  const int64_t data = begin + (c.pos - begin + align - 1) / align * align;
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
    Q27_CHECK(r.offset <= uint64_t(c.size - begin), "invalid GGUF tensor offset: " + r.name);
    if (begin)
      Q27_CHECK(data <= c.size && r.offset <= uint64_t(c.size - data) &&
                    ti.nbytes <= c.size - data - int64_t(r.offset), "tensor exceeds section: " + r.name);
    ti.offset = data + int64_t(r.offset);
    Q27_CHECK(g.tensors.emplace(r.name, std::move(ti)).second, "duplicate tensor: " + r.name);
  }
  for (const auto& r : raw)
    if (r.type == kGgmlNvfp4) view_nvfp4(g, r.name);
  return g;
}

}  // namespace q27
