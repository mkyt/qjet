// Qwen4 views of a Basalt v2 pack. Keep the table file-backed for PleIo.
#include "basalt.h"

#include "weight_rows.h"

#include <array>
#include <sstream>

#include "check.h"
#include "kernels.h"

namespace q27::qw4 {
namespace {

constexpr int kF32 = 0, kQ8_0 = int(GgType::kQ8_0), kNv = int(GgType::kNVFP4);
constexpr int kLayers = 40, kExperts = 256;
constexpr int64_t kExpertStride = 1769488;  // an expert: 3 matrices of 16384 blocks of 36 bytes, then their scales

struct I8Entry {
  std::string section;
  int64_t offset = 0, scales_offset = 0, n = 0, k = 0;
};

struct HcFp8Entry {
  int64_t codes = 0, scales = 0, n = 0, k = 0;
};

void read_i8_rows(const SafeTensors& f, const I8Entry& e, int64_t r0, int64_t nr, uint8_t* dst) {
  const int64_t rb = e.k / 32 * 34;
  std::vector<float> scales(size_t(nr), 0.f);
  f.read_range(e.section, e.scales_offset + r0 * 4, nr * 4, scales.data());
  std::vector<uint8_t> codes(size_t(std::min<int64_t>(nr, 1024) * e.k));
  for (int64_t i = 0; i < nr; ++i) {
    if (i % 1024 == 0) {
      const int64_t batch = std::min<int64_t>(1024, nr - i);
      f.read_range(e.section, e.offset + (r0 + i) * e.k, batch * e.k, codes.data());
    }
    const __half scale = __float2half(scales[size_t(i)]);
    uint8_t* out = dst + i * rb;
    const uint8_t* row = codes.data() + (i % 1024) * e.k;
    for (int64_t j = 0; j < e.k; j += 32, out += 34) {
      std::memcpy(out, &scale, 2);
      std::memcpy(out + 2, row + j, 32);
    }
  }
}

const float* fp8_e4m3_lut() {
  static const auto lut = [] {
    std::array<float, 256> t{};
    for (int i = 0; i < 256; ++i) {
      const int e = (i >> 3) & 15;
      t[size_t(i)] = std::ldexp(float((i & 7) + (e ? 8 : 0)), std::max(e, 1) - 10) * (i >= 128 ? -1.f : 1.f);
    }
    return t;
  }();
  return lut.data();
}

void read_hc_fp8_rows(const SafeTensors& f, const HcFp8Entry& e, int64_t r0, int64_t nr, uint8_t* dst) {
  const float* lut = fp8_e4m3_lut();
  const int64_t rb = e.k / 32 * 34;
  std::vector<uint8_t> codes(size_t(nr * e.k));
  std::vector<uint16_t> scales(size_t(nr), 0);
  f.read_range("basalt/hc_fp8", e.codes + r0 * e.k, nr * e.k, codes.data());
  f.read_range("basalt/hc_fp8", e.scales + r0 * 2, nr * 2, scales.data());
  for (int64_t i = 0; i < nr; ++i) {
    const float sc = bf16_float(scales[size_t(i)]);
    uint8_t* out = dst + i * rb;
    const uint8_t* row = codes.data() + i * e.k;
    for (int64_t j = 0; j < e.k; j += 32, out += 34) {
      float v[32];
      for (int c = 0; c < 32; ++c) v[c] = lut[row[j + c]] * sc;
      q8_0_row(v, 32, out);
    }
  }
}

// GDN loads QKV, gate, beta and alpha as one matrix. Some packs store QKV and
// gate as Q6_K but beta and alpha as BF16. Adapt only these rows to Q8_0.
void q6_row(const uint8_t* src, int64_t k, uint8_t* dst) {
  for (int64_t col = 0; col < k; col += 256, src += 210, dst += 272) {
    __half d;
    std::memcpy(&d, src + 208, 2);
    float v[256];
    for (int i = 0; i < 256; ++i) {
      const int half = i / 128, group = i / 32 % 4, lane = i % 32;
      const int lo = src[half * 64 + group % 2 * 32 + lane] >> (group / 2 * 4);
      const int hi = src[128 + half * 32 + lane] >> (group * 2);
      const int q = ((lo & 15) | ((hi & 3) << 4)) - 32;
      v[i] = __half2float(d) * int8_t(src[192 + i / 16]) * q;
    }
    q8_0_row(v, 256, dst);
  }
}

void combine(SafeTensors& f, const std::string& name, const std::string& first, const std::string& second) {
  const auto& a = f.info(first);
  const auto& b = f.info(second);
  Q27_CHECK(a.shape.size() == 2 && b.shape.size() == 2 &&
                a.ggml == kQ8_0 && b.ggml == kQ8_0 && a.row_bytes == b.row_bytes, name + ": expected Q8_0 rows");
  TensorInfo t = a;
  t.shape[0] += b.shape[0];
  t.nbytes += b.nbytes;
  f.add_view(name, t, [&f, first, second, split = a.nbytes](int64_t at, int64_t len, void* dst) {
    const auto n = std::clamp<int64_t>(split - at, 0, len);
    if (n) f.read_range(first, at, n, dst);
    if (n < len) f.read_range(second, at + n - split, len - n, static_cast<uint8_t*>(dst) + n);
  });
}

bool fits(const SafeTensors& f, const std::string& section, int64_t off, int64_t bytes) {
  return off >= 0 && bytes >= 0 && off <= f.info(section).nbytes - bytes;
}

// A Q8_0 matrix [n][k] whose rows [r, r + nr) fill(r, nr, dst) makes.
template <class F>
void add_q8(SafeTensors& f, const std::string& name, int64_t n, int64_t k, F fill) {
  Q27_CHECK(n > 0 && n <= 248320 && k > 0 && k <= 8192 && k % 32 == 0, "bad Basalt matrix " + name);
  const int64_t rb = k / 32 * 34;
  TensorInfo t{"GGML", {n, k}, -1, 0, n * rb, 0, kQ8_0, rb};
  f.add_view(name, t, [fill, rb](int64_t at, int64_t len, void* dst) {
    Q27_CHECK(at % rb == 0 && len % rb == 0, "Basalt view: expected whole rows");
    fill(at / rb, len / rb, static_cast<uint8_t*>(dst));
  });
}

// The type and the layout of the experts: NVFP4 (v6), every layer's at its place.
void check_experts(const SafeTensors& f) {
  const auto& m = f.config();
  // (the packs with STQ experts keep "nvfp4" as the checkpoint's format, and have a table "stq")
  Q27_CHECK(!m.has("stq"), "unsupported Basalt expert type: STQ");
  if (m.has("checkpoint") && m["checkpoint"].has("experts")) {
    const auto& format = m["checkpoint"]["experts"]["format"].as_str();
    Q27_CHECK(format == "nvfp4", "unsupported Basalt expert type: " + format);
  }
  std::istringstream layout(basalt_text(f, "experts.layout", 65536));
  std::string line;
  std::getline(layout, line);
  Q27_CHECK(line.starts_with("# experts v6:") && f.info("basalt/experts").nbytes == kLayers * kExperts * kExpertStride,
            "expected Basalt v6 NVFP4 experts");
  for (int i = 0; i < kLayers; ++i) {
    int l, gu, d;
    int64_t offset, bytes;
    Q27_CHECK((layout >> l >> gu >> d >> offset >> bytes) && l == i && gu == 40 && d == 40 &&
                  offset == int64_t(i) * kExperts * kExpertStride && bytes == kExpertStride,
              "invalid Basalt type-40 expert layout");
  }
}

// The matrices with a scale per row: INT8 (dense_i8, head_i8) and FP8 (hc_fp8). A pack may lack any of the three.
void map_scaled_rows(SafeTensors& f) {
  const auto& m = f.config();
  auto i8 = [&](const std::string& name, const Json& t, const std::string& section) {
    if (name.starts_with("mtp.") || name.find("indexer.") != std::string::npos) return;
    const I8Entry e{section, t.has("offset") ? t["offset"].as_int() : 0, t["scales_offset"].as_int(),
                    t["out"].as_int(), t["in"].as_int()};
    Q27_CHECK(e.n > 0 && e.n <= 248320 && e.k > 0 && e.k <= 8192 &&
                  fits(f, section, e.offset, e.n * e.k) && fits(f, section, e.scales_offset, e.n * 4),
              "invalid Basalt i8 tensor: " + name);
    add_q8(f, name, e.n, e.k, [&f, e](auto r, auto n, auto dst) { read_i8_rows(f, e, r, n, dst); });
  };
  if (m.has("dense_i8"))
    for (const auto& [name, t] : m["dense_i8"]["tensors"].obj) i8(name, t, "basalt/dense_i8");
  if (m.has("head_i8")) i8("output.weight", m["head_i8"], "basalt/head_i8");
  if (m.has("hc_fp8")) {
    for (const auto& [name, t] : m["hc_fp8"]["tensors"].obj) {
      if (name.starts_with("mtp.")) continue;
      const HcFp8Entry e{t["codes"].as_int(), t["scales"].as_int(), t["rows"].as_int(), t["cols"].as_int()};
      Q27_CHECK(((e.n == 256 && e.k == 8192) || (e.n == 8192 && e.k == 256)) &&
                    fits(f, "basalt/hc_fp8", e.codes, e.n * e.k) && fits(f, "basalt/hc_fp8", e.scales, e.n * 2),
                "invalid Basalt FP8 tensor: " + name);
      add_q8(f, name, e.n, e.k, [&f, e](auto r, auto n, auto dst) { read_hc_fp8_rows(f, e, r, n, dst); });
    }
  }
}

// The dense index may reference the raw pool (kind 0), or a materialized copy.
void map_dense(SafeTensors& f) {
  std::string line;
  std::istringstream index(basalt_text(f, "dense.index", 1 << 20));
  while (std::getline(index, line)) {
    if (line.empty() || line[0] == '#' || line.starts_with("token_embd.weight ")) continue;
    std::istringstream row(line);
    std::string name;
    int flags, kind;
    int64_t off, bytes, aux, auxbytes, k, n;
    Q27_CHECK((row >> name >> flags >> kind >> off >> bytes >> aux >> auxbytes >> k >> n) &&
                  (name.starts_with("blk.") || name.starts_with("output")),
              "bad Basalt dense index");
    if (!kind) continue;
    if (!n) n = 1;
    const int type = kind == 2 ? 0 : kind == 4 ? 30 : 1;
    Q27_CHECK((kind == 2 || kind == 4 || kind == 5) && k > 0 && k <= 8192 && n > 0 && n <= 248320 &&
                  bytes == n * k * (type == 0 ? 4 : 2),
              "unsupported Basalt dense tensor: " + name);

    Q27_CHECK(fits(f, "basalt/dense", off, bytes), "invalid dense offset: " + name);
    if (f.has(name)) continue;
    if (kind == 4 && name.find("ffn_gate_inp") != std::string::npos) {
      TensorInfo t{"GGML", {n, k}, -1, 0, n * k * 4, 0, kF32, k * 4};
      f.add_view(name, t, [&f, off](int64_t at, int64_t len, void* dst) {
        Q27_CHECK(at % 4 == 0 && len % 4 == 0, "Basalt router view: float alignment");
        std::vector<uint16_t> src(size_t(len / 4));
        f.read_range("basalt/dense", off + at / 2, len / 2, src.data());
        for (size_t i = 0; i < src.size(); ++i) static_cast<float*>(dst)[i] = bf16_float(src[i]);
      });
    } else if (kind == 4 && (name.find("hc_") != std::string::npos || name.ends_with("ssm_beta.weight") ||
                             name.ends_with("ssm_alpha.weight"))) {
      add_q8(f, name, n, k, [&f, off, k](int64_t r, int64_t nr, uint8_t* dst) {
        std::vector<uint16_t> src(size_t(nr * k));
        f.read_range("basalt/dense", off + r * k * 2, nr * k * 2, src.data());
        for (int64_t j = 0; j < nr * k; j += 32, dst += 34) {
          float v[32];
          for (int c = 0; c < 32; ++c) v[c] = bf16_float(src[size_t(j + c)]);
          q8_0_row(v, 32, dst);
        }
      });
    } else {
      TensorInfo t{"GGML", {n, k}, -1, 0, bytes, 0, type, bytes / n};
      f.add_view(name, t, [&f, off](int64_t at, int64_t len, void* dst) {
        f.read_range("basalt/dense", off + at, len, dst);
      });
    }
  }
}

// The tensors of the raw pool that no section before gave.
void map_pool(SafeTensors& f) {
  for (const auto& [name, entry] : f.config()["tensors"].obj) {
    if (f.has(name)) continue;
    const auto source = "pool/" + name;
    const auto& t = f.info(source);
    if (name.ends_with(".attn_qkv.weight") || name.ends_with(".attn_gate.weight")) {
      Q27_CHECK(t.shape.size() == 2 && (t.ggml == 14 || t.ggml == kQ8_0), "unsupported Basalt GDN type: " + name);
      if (t.ggml == 14) {
        add_q8(f, name, t.shape[0], t.shape[1], [&f, source, t](int64_t r, int64_t nr, uint8_t* dst) {
          std::vector<uint8_t> data(size_t(nr * t.row_bytes));
          f.read_range(source, r * t.row_bytes, nr * t.row_bytes, data.data());
          parallel(nr, kLoadThreads, [&](int64_t i) {
            q6_row(data.data() + i * t.row_bytes, t.shape[1], dst + i * (t.shape[1] / 32 * 34));
          });
        });
        continue;
      }
    }
    f.add_alias(name, source);
  }
}

// The matrices the engine keeps as one.
void map_combined(SafeTensors& f) {
  for (int i = 0; i < kLayers; ++i) {
    const std::string b = "blk." + std::to_string(i) + ".";
    if (f.has(b + "attn_qkv.weight")) {
      combine(f, b + "attn_qkv_gate.weight", b + "attn_qkv.weight", b + "attn_gate.weight");
      combine(f, b + "ssm_beta_alpha.weight", b + "ssm_beta.weight", b + "ssm_alpha.weight");
    }
    for (const auto& stem : {b + "hc_attn", b + "hc_ffn"})
      combine(f, stem + "_down_inject.weight", stem + "_down.weight", stem + "_inject.weight");
  }
}

// Routed experts (basalt/experts, type-40 v6) -> GgType::kNVFP4 views (148 bytes per 256 values).
// Each v6 64-value block is 4 E4M3 scales + 32 bytes in GGML split-half nibble order (low=0..7, high=8..15 per
// 16-value sub-block); GgType::kNVFP4 expects interleaved pair order (low=2i, high=2i+1), 16 scales, float alpha.
void map_experts(SafeTensors& f) {
  static constexpr const char* kExpNames[3] = {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"};
  for (int layer = 0; layer < kLayers; ++layer) {
    const std::string b = "blk." + std::to_string(layer) + ".";
    for (int mat = 0; mat < 3; ++mat) {
      const int64_t rows = mat == 2 ? 2048 : 512;
      const int64_t cols = mat == 2 ? 512 : 2048;
      const int64_t rb = (cols / 256) * 148;
      TensorInfo ti{"GGML", {kExperts, rows, cols}, -1, 0, kExperts * rows * rb, 0, kNv, rb};
      f.add_view(b + kExpNames[mat], std::move(ti), [&f, layer, mat, rows, cols, rb](int64_t at, int64_t len, void* dst) {
        Q27_CHECK(at % rb == 0 && len % rb == 0, "basalt experts view: whole rows");
        const int64_t r0 = at / rb, r1 = r0 + len / rb;
        const int64_t e0 = r0 / rows, e1 = (r1 + rows - 1) / rows;
        const int64_t chunks = cols / 64, units_per_row = cols / 256;
        parallel(e1 - e0, kLoadThreads, [&](int64_t idx) {
          const int64_t e = e0 + idx;
          const int64_t a = std::max(r0, e * rows) - e * rows;
          const int64_t nr = std::min(r1, (e + 1) * rows) - (e * rows + a);
          const int64_t blob_off = (int64_t(layer) * kExperts + e) * kExpertStride;
          float alpha = 0.f;
          f.read_range("basalt/experts", blob_off + 1769472 + int64_t(mat) * 4, 4, &alpha);
          Q27_CHECK(alpha == 0.f || (alpha * 4096.f >= 6.2e-5f && alpha * 4096.f <= 65000.f),
                    "basalt expert alpha out of kNVFP4 f16*2^-12 range");
          std::vector<uint8_t> raw(size_t(nr * chunks * 36));
          f.read_range("basalt/experts", blob_off + (int64_t(mat) * 16384 + a * chunks) * 36, int64_t(raw.size()),
                     raw.data());
          uint8_t* out = static_cast<uint8_t*>(dst) + (e * rows + a - r0) * rb;
          const int64_t n_units = nr * units_per_row;
          for (int64_t u = 0; u < n_units; ++u, out += 148) {
            const uint8_t* blk = raw.data() + u * 144;
            for (int q = 0; q < 4; ++q) {
              const uint8_t* sb = blk + q * 36;
              std::memcpy(out + 128 + q * 4, sb, 4);
              for (int s = 0; s < 4; ++s) {
                const uint8_t* p = sb + 4 + s * 8;
                uint8_t* d = out + q * 32 + s * 8;
                d[0] = uint8_t((p[0] & 0xF) | ((p[1] & 0xF) << 4));
                d[1] = uint8_t((p[2] & 0xF) | ((p[3] & 0xF) << 4));
                d[2] = uint8_t((p[4] & 0xF) | ((p[5] & 0xF) << 4));
                d[3] = uint8_t((p[6] & 0xF) | ((p[7] & 0xF) << 4));
                d[4] = uint8_t((p[0] >> 4) | (p[1] & 0xF0));
                d[5] = uint8_t((p[2] >> 4) | (p[3] & 0xF0));
                d[6] = uint8_t((p[4] >> 4) | (p[5] & 0xF0));
                d[7] = uint8_t((p[6] >> 4) | (p[7] & 0xF0));
              }
            }
            std::memcpy(out + 144, &alpha, 4);
          }
        });
      });
    }
  }
}

}  // namespace

void map_basalt(SafeTensors& f) {
  check_experts(f);
  map_scaled_rows(f);  // (first: these win over the dense section's and the pool's copies)
  map_dense(f);
  map_pool(f);
  map_combined(f);
  map_experts(f);
}

}  // namespace q27::qw4
