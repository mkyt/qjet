#include "weights.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <map>
#include <thread>

#include "nemochonk.h"
#include "prefetch.h"

namespace q27::nc {
namespace {

using M = NemoChonk95B;
constexpr int kF32 = 0, kF16 = 1, kBf16 = 30, kMxfp4 = 39;  // ggml type ids

const std::map<std::string, std::string> kTop = {{"token_embd.weight", "tok_embeddings.weight"},
                                                 {"output.weight", "output.weight"},
                                                 {"output_norm.weight", "norm.weight"},
                                                 {"hc_head_read.weight", "wide_residual_readout.read_logit"}};
const std::map<std::string, std::string> kMixer = {
    {"attn_norm.weight", "attention_norm.weight"},
    {"attn_q.weight", "attention.wq.weight"},
    {"attn_k.weight", "attention.wk.weight"},
    {"attn_v.weight", "attention.wv.weight"},
    {"attn_output.weight", "attention.wo.weight"},
    {"attn_gate.weight", "attention.wo_gate.weight"},
    {"ssm_alpha.weight", "attention.w_decay.weight"},
    {"ssm_beta.weight", "attention.w_beta.weight"},
    {"ssm_a.weight", "attention.decay.A_log"},
    {"ssm_dt.bias", "attention.decay.dt_bias"},
    {"ssm_norm.weight", "attention.o_norm.weight"},
    {"indexer.attn_k.weight", "attention.indexer.wk.weight"},
    {"indexer.attn_q_b.weight", "attention.indexer.wq_b.weight"},
    {"indexer.proj.weight", "attention.indexer.weights_proj.weight"},
    {"indexer.k_norm.weight", "attention.indexer.k_norm.weight"},
    {"indexer.k_norm.bias", "attention.indexer.k_norm.bias"},
    {"indexer.q_norm.weight", "attention.indexer.q_input_norm.weight"},
    {"indexer.q_norm.bias", "attention.indexer.q_input_norm.bias"},
    {"hc_attn_read.weight", "attention_connection.reader.read_logit"},
    {"hc_attn_write.weight", "attention_connection.writer.write_logit"},
    {"hc_attn_mix.weight", "attention_connection.writer.discount.retention_logit"}};
const std::map<std::string, std::string> kNextn = {{"nextn.eh_proj.weight", "mtp_linear.weight"},
                                                   {"nextn.enorm.weight", "mtp_norm_e.weight"},
                                                   {"nextn.hnorm.weight", "mtp_norm_h.weight"},
                                                   {"nextn.shared_head_norm.weight", "mtp_norm.weight"}};
const std::map<std::string, std::string> kFf = {
    {"ffn_norm.weight", "ffn_norm.weight"},
    {"ffn_up.weight", "ffn.ffn.w1.weight"},
    {"ffn_down.weight", "ffn.ffn.w2.weight"},
    {"ffn_up_shexp.weight", "shared_experts.w1.weight"},
    {"ffn_down_shexp.weight", "shared_experts.w2.weight"},
    {"ffn_gate_inp.weight", "gate.weight"},
    {"exp_probs_b.bias", "router_biases"},
    {"ffn_latent_down.weight", "routed_expert_down_proj.weight"},
    {"ffn_latent_up.weight", "routed_expert_up_proj.weight"},
    {"ffn_pre_exp_norm.weight", "shortcut_moe_pre_norm.weight"},
    {"ffn_routed_norm.weight", "routed_expert_norm.weight"},
    {"hc_moe_read.weight", "shortcut_moe_reader.read_logit"},
    {"hc_ffn_read.weight", "ffn_connection.reader.read_logit"},
    {"hc_ffn_write.weight", "ffn_connection.writer.write_logit"},
    {"hc_ffn_mix.weight", "ffn_connection.writer.discount.retention_logit"}};

float bf16_to_f32(uint16_t b) {
  const uint32_t u = uint32_t(b) << 16;
  float f;
  memcpy(&f, &u, 4);
  return f;
}
float f16_to_f32(uint16_t h) {
  const int e = (h >> 10) & 31, m = h & 1023;
  const float v = e == 0 ? std::ldexp(float(m), -24) : e == 31 ? (m ? NAN : INFINITY) : std::ldexp(float(m | 1024), e - 25);
  return (h & 0x8000) ? -v : v;
}
uint16_t f32_to_bf16(float f) {  // round to nearest even
  uint32_t u;
  memcpy(&u, &f, 4);
  if ((u & 0x7fffffffu) > 0x7f800000u) return uint16_t(u >> 16 | 0x40);
  return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
float sigmoid(float x) { return 1.f / (1.f + std::exp(-x)); }

constexpr int kMtp = 1 << 20;  // (the MTP block's sublayer: one name prefix for both)
std::string sublayer(int i) { return i == kMtp ? "mtp_layers.0." : "layers." + std::to_string(i) + "."; }

void split_name(const std::string& name, int* block, std::string* rest) {
  *block = -1, *rest = name;
  if (name.rfind("blk.", 0) != 0) return;
  const size_t dot = name.find('.', 4);
  *block = atoi(name.c_str() + 4), *rest = name.substr(dot + 1);
}
int64_t rows_of(const TensorInfo& t) { return t.shape.size() > 1 ? t.numel() / t.shape.back() : 1; }

}  // namespace

Weights::Weights(const std::string& path) {
  const std::string part = "-00001-of-";
  const size_t at = path.rfind(part);
  files_.push_back(std::make_unique<SafeTensors>(path));
  release_ = !files_[0]->gguf();
  if (!release_) {
    if (at != std::string::npos) {
      const int n = atoi(path.c_str() + at + part.size());
      for (int i = 2; i <= n; i++) {
        char num[16];
        snprintf(num, sizeof num, "-%05d-of-", i);
        std::string p = path;
        files_.push_back(std::make_unique<SafeTensors>(p.replace(at, part.size(), num)));
      }
    }
    const Json& m = files_[0]->gguf_meta();
    Q27_CHECK(m.has("general.architecture") && m["general.architecture"].as_str() == "nemochonk",
              path + ": not a GGUF of architecture nemochonk");
    auto want = [&](const char* k, int64_t v) {
      const std::string key = std::string("nemochonk.") + k;
      Q27_CHECK(m.has(key) && m[key].as_int() == v, path + ": " + key + " is not " + std::to_string(v));
    };
    want("embedding_length", M::kHidden), want("expert_count", M::kExperts), want("expert_used_count", M::kExpertsUsed);
    want("moe_latent_size", M::kLatent), want("hyper_connection.count", M::kStreams);
    want("ssm.group_count", M::kKHeads), want("ssm.state_size", M::kKDim), want("ssm.inner_size", M::kGv);
    want("attention.head_count", M::kHeads), want("attention.key_length", M::kHeadDim);
    want("attention.indexer.top_k", M::kIdxTopK);
    return;
  }
  const Json& c = files_[0]->config();
  Q27_CHECK(c.has("hybrid_layer_pattern") && c.has("gdp"), path + ": not a NemoChonk release (params.json)");
  Q27_CHECK(c["dim"].as_int() == M::kHidden && c["vocab_size"].as_int() == M::kVocab &&
                c["moe"]["num_experts"].as_int() == M::kExperts && c["moe"]["expert_latent_dim"].as_int() == M::kLatent &&
                c["gdp"]["num_householder"].as_int() == M::kUpdates && c["dsa"]["topk"].as_int() == M::kIdxTopK,
            path + ": the dimensions are not NemoChonk Nano 95B A7B's");
  const std::string p = c["hybrid_layer_pattern"].as_str();
  for (size_t i = 0; i < p.size();) {
    gdp_.push_back(p[i] == 'M');
    mixer_.push_back(int(i)), i++;
    const bool ff = i < p.size() && (p[i] == '-' || p[i] == 'E');
    // (an MoE's tensors have its mixer's layer number, a dense MLP's its own)
    ff_.push_back(ff ? (p[i] == 'E' ? mixer_.back() : int(i)) : -1), i += ff;
  }
  Q27_CHECK(int(mixer_.size()) == M::kLayers, path + ": hybrid_layer_pattern");
  if (files_[0]->has("mtp_linear.weight")) gdp_.push_back(false), mixer_.push_back(kMtp), ff_.push_back(kMtp);
}

void Weights::add_mtp(const std::string& model_gguf) {
  const std::string probe = "blk." + std::to_string(M::kLayers) + ".nextn.eh_proj.weight";
  if (release_ || has(probe)) return;
  namespace fs = std::filesystem;
  std::vector<std::string> found;
  std::error_code ec;
  for (const auto& e : fs::directory_iterator(fs::path(model_gguf).parent_path(), ec)) {
    const std::string n = e.path().filename().string();
    if (n.rfind("mtp-", 0) == 0 && e.path().extension() == ".gguf") found.push_back(e.path().string());
  }
  if (found.empty()) return;
  const std::string p = *std::min_element(found.begin(), found.end());
  auto f = std::make_unique<SafeTensors>(p);
  const Json& m = f->gguf_meta();
  Q27_CHECK(m.has("general.architecture") && m["general.architecture"].as_str() == "nemochonk" && f->has(probe),
            p + ": not NemoChonk Nano's MTP block");
  files_.push_back(std::move(f));  // (its embeddings and output are the model's own: file() finds those first)
  log("nemochonk: MTP block of %s", fs::path(p).filename().string().c_str());
}

Weights::~Weights() {
  if (host_) cudaFreeHost(host_);
  if (dev_) cudaFree(dev_);
}

void Weights::free_stage() {
  if (host_) Q27_CUDA(cudaFreeHost(host_));
  if (dev_) Q27_CUDA(cudaFree(dev_));
  host_ = dev_ = nullptr, stage_bytes_ = 0;
}

void Weights::stage(size_t bytes) {
  if (bytes <= stage_bytes_) return;
  free_stage();
  Q27_CUDA(cudaHostAlloc(reinterpret_cast<void**>(&host_), bytes, cudaHostAllocDefault));
  Q27_CUDA(cudaMalloc(&dev_, bytes));
  stage_bytes_ = bytes;
}

const SafeTensors& Weights::file(const std::string& name) const {
  for (const auto& f : files_)
    if (f->has(name)) return *f;
  fail("tensor not in checkpoint: " + name);
}

Weights::Src Weights::source(const std::string& name) const {
  int i;
  std::string rest;
  split_name(name, &i, &rest);
  if (i < 0) {
    const auto it = kTop.find(name);
    return {it == kTop.end() ? "" : it->second, 1};
  }
  if (i >= int(mixer_.size())) return {};
  Src s;
  if (const auto n = kNextn.find(rest); n != kNextn.end()) {
    if (mixer_[i] == kMtp) s.name = n->second;
  } else if (const auto a = kMixer.find(rest); a != kMixer.end()) {
    s.name = sublayer(mixer_[i]) + a->second;
    if (gdp_[i] && (rest == "attn_k.weight" || rest == "attn_v.weight" || rest == "ssm_beta.weight")) s.updates = M::kUpdates;
  } else if (const auto b = kFf.find(rest); b != kFf.end() && ff_[i] >= 0) {
    s.name = sublayer(ff_[i]) + b->second;
  }
  return s;
}

bool Weights::has(const std::string& name) const {
  if (!release_) {
    for (const auto& f : files_)
      if (f->has(name)) return true;
    return false;
  }
  int i;
  std::string rest;
  split_name(name, &i, &rest);
  if (rest.find("_exps.") != std::string::npos)
    return i < int(ff_.size()) && ff_[i] >= 0 && files_[0]->has(sublayer(ff_[i]) + "experts.0.w1.weight");
  const Src s = source(name);
  return !s.name.empty() && files_[0]->has(s.name);
}

Linear Weights::info(const std::string& name) const {
  Linear l;
  int i;
  std::string rest;
  split_name(name, &i, &rest);
  if (!release_) {
    const TensorInfo& t = file(name).info(name);
    const bool ex = t.shape.size() == 3;
    l.K = int(t.shape.back()), l.N = int(rows_of(t) / (ex ? t.shape[0] : 1));
    if (t.ggml == kF32 || t.ggml == kF16 || t.ggml == kBf16) return l;
    if (t.ggml == kMxfp4) {
      l.f = Mx::W4;
      return l;
    }
    Q27_CHECK(gg_supported(t.ggml), name + ": GGUF block type " + std::to_string(t.ggml) + " is not supported");
    l.mx = false, l.gt = GgType(t.ggml);
    return l;
  }
  if (rest.find("_exps.") != std::string::npos) {
    const bool down = rest.find("down") != std::string::npos;
    l.f = Mx::W4, l.N = down ? M::kLatent : M::kExpertInter, l.K = down ? M::kExpertInter : M::kLatent;
    return l;
  }
  const Src s = source(name);
  const TensorInfo& t = file(s.name).info(s.name);
  l.K = int(t.shape.back()), l.N = int(rows_of(t));
  const std::string q = s.name.substr(0, s.name.size() - 6) + "qscale_weight";
  // MXFP8 where the release stores block scales; the GDP's projections and the output, BF16 there, are rounded to it too
  // (as BF16 they would add 2.3 GiB to the weights, and to what every token reads).
  const bool gdp = i >= 0 && gdp_[i] && rest.rfind("attn_", 0) == 0;
  l.f = files_[0]->has(q) || gdp || name == "output.weight" ? Mx::W8 : Mx::B16;
  return l;
}

std::vector<float> Weights::f32(const std::string& name, int64_t expect) {
  auto raw = [&](const std::string& n) {
    const SafeTensors& f = file(n);
    const TensorInfo& t = f.info(n);
    std::vector<uint8_t> b(size_t(t.nbytes));
    f.read(n, b.data());
    std::vector<float> v(size_t(t.numel()));
    const bool f32t = t.dtype == "F32" || t.ggml == kF32, f16t = t.dtype == "F16" || t.ggml == kF16;
    Q27_CHECK(f32t || f16t || t.dtype == "BF16" || t.ggml == kBf16, n + ": expected a floating-point tensor");
    const uint16_t* h = reinterpret_cast<const uint16_t*>(b.data());
    if (f32t) memcpy(v.data(), b.data(), b.size());
    else
      for (size_t k = 0; k < v.size(); k++) v[k] = f16t ? f16_to_f32(h[k]) : bf16_to_f32(h[k]);
    return v;
  };
  std::vector<float> v;
  int i;
  std::string rest;
  split_name(name, &i, &rest);
  if (!release_) {
    v = raw(name);
  } else if (rest == "ssm_conv1d.weight") {
    const std::string p = "layers." + std::to_string(mixer_[i]) + ".attention.";
    v = raw(p + "q_conv1d.weight");
    for (const char* n : {"k_conv1d.weight", "v_conv1d.weight"}) {
      const std::vector<float> x = raw(p + n);
      const size_t R = M::kUpdates, H = M::kKHeads, d = x.size() / (R * H);  // [head][update][dim x 4]
      for (size_t u = 0; u < R; u++)
        for (size_t h = 0; h < H; h++) v.insert(v.end(), x.begin() + (h * R + u) * d, x.begin() + (h * R + u + 1) * d);
    }
  } else {
    v = raw(source(name).name);
    auto ends = [&](const char* e) { return rest.size() >= strlen(e) && rest.compare(rest.size() - strlen(e), strlen(e), e) == 0; };
    if (ends("_read.weight")) {
      for (float& x : v) x = sigmoid(x);
    } else if (ends("_write.weight")) {
      for (float& x : v) x = 2.f * sigmoid(x);
    } else if (ends("_mix.weight")) {
      const float forget = float(files_[0]->config()["residual"]["wide_residual"]["retention"]["max_forget"].as_num());
      std::vector<float> m(M::kStreams * M::kStreams, 0.f);
      for (int k = 0; k < M::kStreams; k++) m[k * (M::kStreams + 1)] = 1.f - forget * sigmoid(-v[k]);
      v = m;
    } else if (rest == "ssm_a.weight") {
      for (float& x : v) x = -std::exp(x);
    }
  }
  Q27_CHECK(int64_t(v.size()) == expect, name + ": unexpected shape");
  return v;
}

void Weights::load(const std::string& name, int pad, uint8_t* dst, cudaStream_t s) {
  const Linear l = info(name);
  const Src src = release_ ? source(name) : Src{name, 1};
  const SafeTensors& f = file(src.name);
  const TensorInfo& t = f.info(src.name);
  Q27_CHECK(pad >= l.N && pad % 16 == 0, name + ": padded rows");
  const int64_t rb = t.nbytes / l.N;  // stored bytes a row
  const bool bf16_src = l.mx;
  const std::string qs = src.name.substr(0, src.name.size() - 6) + "qscale_weight";
  const bool scales = release_ && l.f == Mx::W8 && f.has(qs);
  Q27_CHECK(l.f != Mx::W4 || !l.mx, name + ": MXFP4 outside the experts");
  const int64_t drb = bf16_src ? int64_t(l.K) * 2 : rb, srb = scales ? l.K / 32 : 0;
  constexpr int64_t kStep = 4096;  // rows a round
  stage(size_t(std::max<int64_t>(size_t(64) << 20, kStep * (drb + srb))));
  std::vector<uint8_t> tmp;
  std::vector<float> sc;
  // (a permuted matrix is read whole: at most 9,216 x 3,072 BF16 values)
  std::vector<uint8_t> whole;
  if (src.updates > 1) {
    whole.resize(size_t(t.nbytes));
    f.read(src.name, whole.data());
    Q27_CHECK(!scales, name + ": block scales of a permuted matrix");
  }
  for (int64_t r0 = 0; r0 < pad; r0 += kStep) {
    const int64_t n = std::min<int64_t>(kStep, pad - r0), have = std::clamp<int64_t>(l.N - r0, 0, n);
    uint8_t* hs = host_ + n * drb;
    memset(host_, 0, size_t(n * drb));
    if (srb) memset(hs, 1, size_t(n * srb));
    if (have > 0) {
      const uint8_t* from = nullptr;
      if (src.updates > 1) {
        const int64_t d = l.N / (M::kUpdates * M::kKHeads);
        for (int64_t k = 0; k < have; k++) {
          const int64_t r = r0 + k, u = r / (M::kKHeads * d), h = r / d % M::kKHeads;
          memcpy(host_ + k * rb, whole.data() + ((h * M::kUpdates + u) * d + r % d) * rb, size_t(rb));
        }
      } else if (rb == drb && (!bf16_src || t.ggml == kBf16 || t.dtype == "BF16")) {
        f.read_range(src.name, r0 * rb, have * rb, host_);
      } else {
        tmp.resize(size_t(have * rb));
        f.read_range(src.name, r0 * rb, have * rb, tmp.data());
        from = tmp.data();
      }
      if (from) {  // fp32 / f16 -> BF16
        uint16_t* o = reinterpret_cast<uint16_t*>(host_);
        const bool f32t = t.ggml == kF32 || t.dtype == "F32";
        for (int64_t k = 0; k < have * l.K; k++)
          o[k] = f32_to_bf16(f32t ? reinterpret_cast<const float*>(from)[k]
                                  : f16_to_f32(reinterpret_cast<const uint16_t*>(from)[k]));
      }
      if (scales) {
        sc.resize(size_t(have * srb));
        f.read_range(qs, r0 * srb * 4, have * srb * 4, sc.data());
        for (int64_t k = 0; k < have * srb; k++) {
          uint32_t u;
          memcpy(&u, &sc[size_t(k)], 4);
          Q27_CHECK((u & 0x807fffffu) == 0 && u != 0, qs + ": not a power of two");
          hs[k] = uint8_t(u >> 23);
        }
      }
    }
    Q27_CUDA(cudaMemcpyAsync(dev_, host_, size_t(n * (drb + srb)), cudaMemcpyHostToDevice, s));
    if (l.mx)
      mx_tile(l.f, MxSrc::BF16, dev_, srb ? dev_ + n * drb : nullptr, n, l.K, dst + mx_bytes(l.f, r0, l.K), s);
    else
      gg_tile(dev_, l.gt, int(n), l.K, rb, dst + gg_tiled_bytes(l.gt, r0, l.K), s);
    Q27_CUDA(cudaStreamSynchronize(s));
  }
  f.drop_cache(src.name, 0, t.nbytes);
}

void Weights::embedding(bf16* dst, int64_t rows, int64_t cols, cudaStream_t s) {
  const std::string n = release_ ? source("token_embd.weight").name : "token_embd.weight";
  const SafeTensors& f = file(n);
  const TensorInfo& t = f.info(n);
  Q27_CHECK(t.numel() == rows * cols && t.shape.back() == cols, n + ": unexpected shape");
  if (t.dtype == "BF16" || t.ggml == kBf16) {
    f.read(n, dst);
  } else {
    Q27_CHECK(t.ggml >= 0 && gg_supported(t.ggml), n + ": BF16 or a supported GGUF block type");
    constexpr int64_t kStep = 4096;
    const size_t in = size_t(kStep * t.row_bytes);
    stage(in + size_t(kStep * cols * 2) + 256);
    uint8_t* out = dev_ + (in + 255) / 256 * 256;
    for (int64_t r0 = 0; r0 < rows; r0 += kStep) {
      const int64_t k = std::min(kStep, rows - r0);
      f.read_range(n, r0 * t.row_bytes, k * t.row_bytes, host_);
      Q27_CUDA(cudaMemcpyAsync(dev_, host_, size_t(k * t.row_bytes), cudaMemcpyHostToDevice, s));
      gg_dequant(GgType(t.ggml), dev_, int(k), int(cols), t.row_bytes, reinterpret_cast<bf16*>(out), s);
      Q27_CUDA(cudaMemcpyAsync(dst + r0 * cols, out, size_t(k * cols * 2), cudaMemcpyDeviceToHost, s));
      Q27_CUDA(cudaStreamSynchronize(s));
    }
  }
  f.drop_cache(n, 0, t.nbytes);
}

namespace {
std::string experts_name(int i, bool down) {
  return "blk." + std::to_string(i) + (down ? ".ffn_down_exps.weight" : ".ffn_up_exps.weight");
}
}  // namespace

int64_t Weights::stored_expert_bytes(int i, bool down) const {
  const std::string name = experts_name(i, down);
  if (!release_) return file(name).info(name).nbytes / M::kExperts;
  const Linear l = info(name);
  return int64_t(l.N) * l.K / 2 + int64_t(l.N) * l.K / 32;
}

void Weights::read_experts(int i, bool down, int e0, int n, uint8_t* host) const {
  const std::string name = experts_name(i, down);
  struct Read {
    const SafeTensors* f;
    std::string name;
    int64_t begin, len;
    uint8_t* dst;
  };
  std::vector<Read> reads;
  if (release_) {  // (one after the other: every expert's codes, then every expert's scales)
    const Linear l = info(name);
    const int64_t cb = int64_t(l.N) * l.K / 2, sb = int64_t(l.N) * l.K / 32;
    for (int k = 0; k < n; k++) {
      const std::string w = sublayer(ff_[i]) + "experts." + std::to_string(e0 + k) + (down ? ".w2" : ".w1") + ".weight";
      Q27_CHECK(files_[0]->info(w).nbytes == cb && files_[0]->info(w + "_scale").nbytes == sb, w + ": unexpected shape");
      reads.push_back({files_[0].get(), w, 0, cb, host + k * cb});
      reads.push_back({files_[0].get(), w + "_scale", 0, sb, host + n * cb + k * sb});
    }
  } else {
    const SafeTensors& f = file(name);
    const int64_t eb = f.info(name).nbytes / M::kExperts;
    for (int k = 0; k < n; k++) reads.push_back({&f, name, (e0 + k) * eb, eb, host + k * eb});
  }
  std::atomic<size_t> next{0};
  std::atomic<bool> bad{false};
  std::string err;
  auto work = [&] {
    try {
      for (size_t k; (k = next++) < reads.size() && !bad;) {
        const Read& r = reads[k];
        r.f->read_range(r.name, r.begin, r.len, r.dst);
        r.f->drop_cache(r.name, r.begin, r.len);
      }
    } catch (const std::exception& e) {
      if (!bad.exchange(true)) err = e.what();
    }
  };
  std::vector<std::thread> pool;
  for (int k = 1; k < load_threads(); k++) pool.emplace_back(work);
  work();
  for (auto& t : pool) t.join();
  Q27_CHECK(!bad, err);
}

void Weights::tile_experts(int i, bool down, int n, const uint8_t* dev, uint8_t* dst, cudaStream_t s) const {
  const std::string name = experts_name(i, down);
  const Linear l = info(name);
  const int64_t rows = int64_t(n) * l.N;
  if (release_) {
    mx_tile(l.f, MxSrc::MXFP4, dev, dev + rows * l.K / 2, rows, l.K, dst, s);
  } else if (l.mx) {
    Q27_CHECK(l.f == Mx::W4, name + ": MXFP4 or a GGUF block type");
    mx_tile(l.f, MxSrc::GGML_MXFP4, dev, nullptr, rows, l.K, dst, s);
  } else {
    gg_tile(dev, l.gt, int(rows), l.K, file(name).info(name).row_bytes, dst, s);
  }
}

void Weights::drop_cache() const {
  for (const auto& f : files_) f->drop_cache_all();
}

}  // namespace q27::nc
