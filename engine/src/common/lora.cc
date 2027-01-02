#include "lora.h"

#include <cmath>
#include <cstring>
#include <fstream>
#include <iterator>
#include <regex>

#include "common.h"
#include "fs.h"
#include "gguf_file.h"

namespace q27 {
namespace {

bool ends_with(const std::string& s, const std::string& e) {
  return s.size() >= e.size() && s.compare(s.size() - e.size(), e.size(), e) == 0;
}
bool starts_with(const std::string& s, const std::string& b) { return s.compare(0, b.size(), b) == 0; }

float half_value(uint16_t h) {
  const int e = (h >> 10) & 31, m = h & 1023;
  const float f = e == 0 ? std::ldexp(float(m), -24) : std::ldexp(float(m + 1024), e - 25);
  return h & 0x8000 ? -f : f;
}
float bf16_to_float(uint16_t v) {
  const uint32_t bits = uint32_t(v) << 16;
  float f;
  std::memcpy(&f, &bits, 4);
  return f;
}
uint16_t to_bf16(float f) {  // (nearest, ties to even)
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return uint16_t((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}

// A whole tensor as fp32: F32, F16, BF16, or a GGUF's Q8_0.
std::vector<float> read_floats(const SafeTensors& t, const std::string& name) {
  const TensorInfo& i = t.info(name);
  const bool f32 = i.dtype == "F32" || i.ggml == 0, f16 = i.dtype == "F16" || i.ggml == 1,
             b16 = i.dtype == "BF16" || i.ggml == 30, q8 = i.ggml == 8;
  Q27_CHECK(f32 || f16 || b16 || q8, name + ": an adapter's tensors are F32, F16, BF16 or Q8_0");
  std::vector<uint8_t> raw(size_t(i.nbytes));
  t.read(name, raw.data());
  std::vector<float> v(size_t(i.numel()));
  if (f32) {
    std::memcpy(v.data(), raw.data(), raw.size());
  } else if (q8) {
    for (size_t k = 0; k < v.size(); k++) {
      const uint8_t* p = raw.data() + k / 32 * 34;
      uint16_t d;
      std::memcpy(&d, p, 2);
      v[k] = half_value(d) * float(int8_t(p[2 + k % 32]));
    }
  } else {
    for (size_t k = 0; k < v.size(); k++) {
      uint16_t h;
      std::memcpy(&h, raw.data() + 2 * k, 2);
      v[k] = f16 ? half_value(h) : bf16_to_float(h);
    }
  }
  return v;
}

// PEFT's rule for a pattern dictionary (rank_pattern, alpha_pattern): the module's name ends in the key, itself a
// regular expression, after a dot or from its start.
const Json* pattern(const Json& cfg, const char* dict, const std::string& module) {
  if (!cfg.has(dict) || cfg[dict].kind != Json::Object) return nullptr;
  for (const auto& [key, value] : cfg[dict].obj) {
    if (module == key || ends_with(module, "." + key)) return &value;
    try {
      if (std::regex_match(module, std::regex("(.*\\.)?(" + key + ")"))) return &value;
    } catch (const std::regex_error&) {  // (not a regular expression: the plain comparison was all)
    }
  }
  return nullptr;
}

// "base_model.model.model.language_model.layers.3.mlp.up_proj" -> "layers.3.mlp.up_proj".
std::string plain_name(std::string n) {
  for (const char* p : {"base_model.model.", "model.", "language_model.", "model."})
    if (starts_with(n, p)) n = n.substr(std::strlen(p));
  return n;
}

}  // namespace

std::string lora_env() { return env_path("QJET_LORA"); }

int64_t tiled_row(int64_t r, int64_t rows, int64_t v0, int vheads, int kheads) {
  if (r < v0) return r;
  const int64_t hd = (rows - v0) / vheads, per = vheads / kheads, h = (r - v0) / hd;
  return v0 + ((h % per) * kheads + h / per) * hd + (r - v0) % hd;
}
int64_t grouped_row(int64_t r, int64_t rows, int64_t v0, int vheads, int kheads) {
  return tiled_row(r, rows, v0, vheads, vheads / kheads);  // (the transposed grid)
}

LoraSet::LoraSet(const std::string& spec, const std::string& arch) {
  for (size_t at = 0; at < spec.size();) {
    const size_t end = std::min(spec.find(';', at), spec.size());
    std::string path = spec.substr(at, end - at);
    at = end + 1;
    if (path.empty()) continue;
    float weight = 1.f;
    if (const size_t star = path.rfind('*'); star != std::string::npos) {
      weight = float(atof(path.c_str() + star + 1));
      path.resize(star);
    }
    auto f = std::make_unique<File>();
    f->gguf = is_gguf(path);
    if (!f->gguf && !ends_with(path, ".safetensors")) path += "/adapter_model.safetensors";
    f->path = path;
    f->t = std::make_unique<SafeTensors>(path);
    Json cfg;
    if (f->gguf) {
      const Json& m = f->t->gguf_meta();
      Q27_CHECK(m.has("adapter.type") && m["adapter.type"].as_str() == "lora" && m.has("adapter.lora.alpha"),
                path + ": not a LoRA adapter");
      Q27_CHECK(m.has("general.architecture") && m["general.architecture"].as_str() == arch,
                path + ": an adapter of another model (" +
                    (m.has("general.architecture") ? m["general.architecture"].as_str() : "?") + ", not " + arch + ")");
    } else {
      const std::string c = path.substr(0, path.find_last_of("/\\") + 1) + "adapter_config.json";
      std::ifstream in(fs_path(c));
      Q27_CHECK(bool(in), c + ": missing (an adapter's scale is in it)");
      cfg = Json::parse(std::string(std::istreambuf_iterator<char>(in), {}));
      Q27_CHECK(cfg.has("lora_alpha") && cfg.has("r"), c + ": not a LoRA adapter");
      for (const char* k : {"use_dora", "fan_in_fan_out", "lora_bias"})
        Q27_CHECK(!cfg.has(k) || !cfg[k].b, path + ": " + k + " is not supported");
    }
    for (const auto& [name, info] : f->t->tensors()) {
      std::string mod;
      bool is_a = false;
      for (const auto& [mark, a] : {std::pair<const char*, bool>{".lora_A", true}, {".lora_B", false}, {".lora_a", true},
                                    {".lora_b", false}})
        if (const size_t p = name.find(mark); p != std::string::npos) mod = name.substr(0, p), is_a = a;
      Q27_CHECK(!mod.empty() && name.find("lora_embedding") == std::string::npos,
                path + ": " + name + " is not a LoRA matrix (whole layers, embeddings, biases and DoRA are not supported)");
      if (ends_with(mod, ".weight")) mod.resize(mod.size() - 7);
      File::Mod& m = f->mods[f->gguf ? mod : plain_name(mod)];
      (is_a ? m.a : m.b) = name;
      Q27_CHECK(info.shape.size() == 2, path + ": " + name + ": expected a matrix");
      (is_a ? m.in : m.out) = info.shape[is_a ? 1 : 0];
      const int64_t r = info.shape[is_a ? 0 : 1];
      Q27_CHECK(m.r == 0 || m.r == r, path + ": " + name + ": the ranks of its two matrices differ");
      m.r = r;
      if (f->gguf) {
        m.scale = float(f->t->gguf_meta()["adapter.lora.alpha"].as_num()) / float(r);
      } else {
        const Json* p = pattern(cfg, "alpha_pattern", mod);
        const double alpha = (p ? *p : cfg["lora_alpha"]).as_num();
        m.scale = float(cfg.has("use_rslora") && cfg["use_rslora"].b ? alpha / std::sqrt(double(r)) : alpha / double(r));
      }
      m.scale *= weight;
    }
    for (const auto& [name, m] : f->mods)
      Q27_CHECK(!m.a.empty() && !m.b.empty(), path + ": " + name + " has one of its two matrices only");
    Q27_CHECK(!f->mods.empty(), path + ": no LoRA matrices");
    log("lora: %s: %zu matrices%s", path.c_str(), f->mods.size(),
        weight == 1.f ? "" : (", scale " + std::to_string(weight)).c_str());
    files_.push_back(std::move(f));
  }
}

void LoraSet::add(const std::string& what, int out, int in, std::vector<Module> modules, std::vector<View> views) {
  Mat m{what, out, in, 0, std::move(modules), std::move(views), {}};
  for (int j = 0; j < int(m.modules.size()); j++)
    for (int f = 0; f < int(files_.size()); f++) {
      const Module& d = m.modules[size_t(j)];
      const auto it = files_[size_t(f)]->mods.find(files_[size_t(f)]->gguf ? d.gg : d.hf);
      if (it == files_[size_t(f)]->mods.end()) continue;
      File::Mod& mod = it->second;
      Q27_CHECK(mod.in == in && mod.out == d.out, files_[size_t(f)]->path + ": " + it->first + " is " +
                std::to_string(mod.out) + " x " + std::to_string(mod.in) + ", the model's " + std::to_string(d.out) + " x " +
                std::to_string(in));
      mod.taken = true;
      m.parts.push_back({f, j, m.rb, &mod});
      m.rb += int(round_up(mod.r, 8));  // (the kernels take ranks by eight)
    }
  if (m.parts.empty()) return;
  max_rank_ = std::max(max_rank_, m.rb);
  mats_.push_back(std::move(m));
}

void LoraSet::plan(Pool& dev) {
  for (const auto& f : files_) {
    std::string left;
    int n = 0;
    for (const auto& [name, m] : f->mods)
      if (!m.taken && n++ < 3) left += (n > 1 ? ", " : "") + name;
    Q27_CHECK(n == 0, f->path + ": " + std::to_string(n) + " of its matrices have no place in this model or are not " +
                          "supported: " + left + (n > 3 ? ", ..." : ""));
  }
  dev_ = &dev;
  size_t bytes = 0;
  for (Mat& m : mats_) {
    m.off_a = dev.add("lora " + m.what + " A", size_t(m.rb) * m.in * 2);
    m.off_b = dev.add("lora " + m.what + " B", size_t(m.rb) * m.out * 2);
    bytes += size_t(m.rb) * (size_t(m.in) + size_t(m.out)) * 2;
  }
  if (on()) log("lora: %zu matrices of the model, %.0f MiB of VRAM", mats_.size(), bytes / 1048576.0);
}

void LoraSet::load(cudaStream_t s) {
  for (Mat& m : mats_) {
    std::vector<uint16_t> a(size_t(m.rb) * m.in, 0), b(size_t(m.rb) * m.out, 0);
    for (const Part& p : m.parts) {
      const File& f = *files_[size_t(p.file)];
      const Module& d = m.modules[size_t(p.module)];
      const std::vector<float> fa = read_floats(*f.t, p.mod->a), fb = read_floats(*f.t, p.mod->b);
      const RowMap &col = f.gguf ? d.gg_col : d.hf_col, &row = f.gguf ? d.gg_row : d.hf_row;
      const int64_t r = p.mod->r;
      for (int64_t q = 0; q < r; q++)
        for (int64_t c = 0; c < m.in; c++)
          a[size_t((p.first + q) * m.in + c)] = to_bf16(fa[size_t(q * m.in + (col ? col(c) : c))]);
      const float scale = p.mod->scale / (d.div ? *d.div : 1.f);
      for (int64_t n = 0; n < d.out; n++) {
        const int64_t to = d.dst ? d.dst(n) : n, from = row ? row(n) : n;
        for (int64_t q = 0; q < r; q++) b[size_t(to * m.rb + p.first + q)] = to_bf16(fb[size_t(from * r + q)] * scale);
      }
    }
    bf16 *da = dev_->at<bf16>(m.off_a), *db = dev_->at<bf16>(m.off_b);
    Q27_CUDA(cudaMemcpyAsync(da, a.data(), a.size() * 2, cudaMemcpyHostToDevice, s));
    Q27_CUDA(cudaMemcpyAsync(db, b.data(), b.size() * 2, cudaMemcpyHostToDevice, s));
    Q27_CUDA(cudaStreamSynchronize(s));
    for (const View& v : m.views) {
      int first = m.rb, last = 0;
      for (const Part& p : m.parts)
        if (v.module < 0 || p.module == v.module)
          first = std::min(first, p.first), last = std::max(last, p.first + int(round_up(p.mod->r, 8)));
      if (last > first) *v.m = {da, db + size_t(v.row0) * m.rb, m.in, v.out, m.rb, first, last - first};
    }
  }
}

}  // namespace q27
