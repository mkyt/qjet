#include "release.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <exception>
#include <filesystem>
#include <mutex>
#include <thread>
#include <vector>

#include "../../common/common.h"
#include "../../common/kernels.h"
#include "../../common/fs.h"
#include "qwen4.h"

namespace q27::qw4 {

namespace {

using M = Qwen4_35B_A3B;
constexpr int64_t kD = M::kHidden, kHD = kD * M::kHc;
constexpr int kF32 = 0, kQ8_0 = int(GgType::kQ8_0), kBf16 = 30, kNv = int(GgType::kNVFP4);
constexpr int kThreads = 8;

// fn(i) for i = 0 .. n - 1 on up to kThreads threads (the first exception is rethrown).
template <class F>
void parallel(int64_t n, F fn) {
  const int nt = int(std::min<int64_t>(n, kThreads));
  if (nt <= 1) {
    for (int64_t i = 0; i < n; i++) fn(i);
    return;
  }
  std::vector<std::thread> th;
  std::exception_ptr err;
  std::mutex mu;
  for (int t = 0; t < nt; t++)
    th.emplace_back([&, t] {
      try {
        for (int64_t i = t; i < n; i += nt) fn(i);
      } catch (...) {
        std::lock_guard<std::mutex> g(mu);
        err = std::current_exception();
      }
    });
  for (auto& x : th) x.join();
  if (err) std::rethrow_exception(err);
}

float bf16_float(uint16_t v) {
  const uint32_t b = uint32_t(v) << 16;
  float f;
  std::memcpy(&f, &b, 4);
  return f;
}

// n (a multiple of 32) values as ggml's Q8_0 blocks (quantize_row_q8_0_ref).
void q8_0_row(const float* x, int64_t n, uint8_t* out) {
  for (int64_t b = 0; b < n / 32; b++, x += 32, out += 34) {
    float am = 0.f;
    for (int j = 0; j < 32; j++) am = std::max(am, std::fabs(x[j]));
    const float d = am / 127.f, id = d != 0.f ? 1.f / d : 0.f;
    const __half h = __float2half(d);
    std::memcpy(out, &h, 2);
    for (int j = 0; j < 32; j++) out[2 + j] = uint8_t(int8_t(std::round(x[j] * id)));
  }
}

// Rows [r0, r1) of a BF16 tensor of the release.
struct Part {
  std::string name;
  int64_t r0, r1;
};

class Views {
 public:
  Views(SafeTensors& f) : f_(f) {}

  // The parts' rows one after the other. perm (heads): row blocks of the view, each a head's rows, from the heads they
  // name; cperm: the same for the columns. add: to every value.
  struct Dense {
    std::vector<Part> parts;
    std::vector<int> perm;   // (over the rows of the view; the block is rows / perm.size())
    std::vector<int> cperm;  // (over the columns)
    float add = 0.f;
    bool neg_exp = false;    // -exp(v)
  };

  static Part whole(const std::string& n) { return {n, 0, -1}; }

  void dense(const std::string& name, Dense d, int type, std::vector<int64_t> shape) {
    const int64_t cols = shape.back();
    int64_t rows = 1;
    for (size_t i = 0; i + 1 < shape.size(); i++) rows *= shape[i];
    int64_t have = 0;
    for (Part& p : d.parts) {
      const TensorInfo& t = f_.info(p.name);
      if (p.r1 < 0) p.r1 = t.numel() / cols;
      Q27_CHECK(t.dtype == "BF16" && t.numel() % cols == 0 && p.r1 * cols <= t.numel(), p.name + ": unexpected tensor");
      have += p.r1 - p.r0;
    }
    Q27_CHECK(have == rows, name + ": unexpected shapes in the release");
    TensorInfo info;
    info.dtype = "GGML", info.ggml = type, info.shape = std::move(shape);
    info.row_bytes = type == kF32 ? 4 * cols : type == kBf16 ? 2 * cols : cols / 32 * 34;
    info.nbytes = info.row_bytes * rows;
    const int64_t rb = info.row_bytes;
    f_.add_view(name, info, [this_f = &f_, d = std::move(d), rows, cols, rb, type](int64_t at, int64_t len, void* dst) {
      Q27_CHECK(at % rb == 0 && len % rb == 0, "release view: whole rows");
      read_dense(*this_f, d, rows, cols, type, at / rb, len / rb, static_cast<uint8_t*>(dst), rb);
    });
  }

  // The routed experts of one kind (prefix "<layer>.mlp.experts.", gate_proj / up_proj / down_proj): [E][rows][cols] in
  // kNVFP4 rows (kernels.h: per 256 values the codes, the 16 scales and the expert's scale).
  void experts(const std::string& name, const std::string& prefix, const std::string& proj, int64_t rows, int64_t cols) {
    TensorInfo info;
    info.dtype = "GGML", info.ggml = kNv, info.shape = {M::kExperts, rows, cols};
    info.row_bytes = cols / 256 * gg_source_bytes(GgType::kNVFP4);
    info.nbytes = info.row_bytes * rows * M::kExperts;
    const int64_t rb = info.row_bytes;
    for (int e = 0; e < M::kExperts; e++) {
      const std::string p = prefix + std::to_string(e) + "." + proj;
      const TensorInfo &w = f_.info(p + ".weight"), &s = f_.info(p + ".weight_scale"), &g = f_.info(p + ".weight_scale_2");
      Q27_CHECK(w.dtype == "U8" && w.nbytes == rows * cols / 2 && s.dtype == "F8_E4M3" && s.nbytes == rows * cols / 16 &&
                    g.dtype == "F32" && g.nbytes == 4,
                p + ": not NVFP4 of the expected shape");
    }
    f_.add_view(name, info, [f = &f_, prefix, proj, rows, cols, rb](int64_t at, int64_t len, void* dst) {
      Q27_CHECK(at % rb == 0 && len % rb == 0, "release view: whole rows");
      const int64_t r0 = at / rb, r1 = r0 + len / rb, e0 = r0 / rows;
      parallel((r1 + rows - 1) / rows - e0, [&](int64_t i) {
        const int64_t e = e0 + i, a = std::max(r0, e * rows) - e * rows, b = std::min(r1, (e + 1) * rows) - e * rows;
        const std::string p = prefix + std::to_string(e) + "." + proj;
        std::vector<uint8_t> w(size_t((b - a) * cols / 2)), s(size_t((b - a) * cols / 16));
        f->read_range(p + ".weight", a * cols / 2, int64_t(w.size()), w.data());
        f->read_range(p + ".weight_scale", a * cols / 16, int64_t(s.size()), s.data());
        float g = 0.f;
        f->read(p + ".weight_scale_2", &g);
        // (the tiles hold it as f16 * 2^-12: a normal f16)
        Q27_CHECK(g == 0.f || (g * 4096.f >= 6.2e-5f && g * 4096.f <= 65000.f), p + ": weight_scale_2 out of range");
        for (uint8_t v : s) Q27_CHECK(!(v & 0x80), p + ": a negative scale");
        uint8_t* o = static_cast<uint8_t*>(dst) + (e * rows + a - r0) * rb;
        for (int64_t u = 0; u < (b - a) * cols / 256; u++, o += 148) {
          std::memcpy(o, w.data() + u * 128, 128);
          std::memcpy(o + 128, s.data() + u * 16, 16);
          std::memcpy(o + 144, &g, 4);
        }
      });
    });
  }

 private:
  static void read_dense(const SafeTensors& f, const Dense& d, int64_t rows, int64_t cols, int type, int64_t r0,
                         int64_t n, uint8_t* dst, int64_t rb) {
    // the view's rows in runs of consecutive source rows
    struct Run {
      const Part* p;
      int64_t src, at, n;
    };
    const int64_t kMax = std::max<int64_t>(1, (int64_t(4) << 20) / (2 * cols));  // (rows of a run: 4 MiB)
    std::vector<Run> runs;
    for (int64_t r = r0; r < r0 + n; r++) {
      int64_t s = r;
      if (!d.perm.empty()) {
        const int64_t h = rows / int64_t(d.perm.size());
        s = d.perm[size_t(r / h)] * h + r % h;
      }
      const Part* p = d.parts.data();
      while (s >= p->r1 - p->r0) s -= p->r1 - p->r0, p++;
      s += p->r0;
      if (!runs.empty() && runs.back().p == p && runs.back().src + runs.back().n == s && runs.back().n < kMax)
        runs.back().n++;
      else
        runs.push_back({p, s, r - r0, 1});
    }
    parallel(int64_t(runs.size()), [&](int64_t i) {
      const Run& u = runs[size_t(i)];
      std::vector<uint16_t> raw(size_t(u.n * cols));
      f.read_range(u.p->name, u.src * cols * 2, u.n * cols * 2, raw.data());
      std::vector<float> v(static_cast<size_t>(cols));
      for (int64_t r = 0; r < u.n; r++) {
        const uint16_t* x = raw.data() + r * cols;
        uint8_t* o = dst + (u.at + r) * rb;
        if (type == kBf16) {
          std::memcpy(o, x, size_t(rb));
          continue;
        }
        const int64_t h = d.cperm.empty() ? cols : cols / int64_t(d.cperm.size());
        for (int64_t c = 0; c < cols; c++) {
          const float y = bf16_float(x[d.cperm.empty() ? c : d.cperm[size_t(c / h)] * h + c % h]);
          v[size_t(c)] = d.neg_exp ? -std::exp(y) : y + d.add;
        }
        if (type == kF32)
          std::memcpy(o, v.data(), size_t(rb));
        else
          q8_0_row(v.data(), cols, o);
      }
    });
  }

  SafeTensors& f_;
};

// The GGUF's order of the GDN's value heads (llama.cpp's: the k heads' first value heads, then their second ones) in
// the release's (a k head's value heads side by side).
std::vector<int> value_heads() {
  std::vector<int> p;
  constexpr int per = M::kVHeads / M::kKHeads;
  for (int j = 0; j < per; j++)
    for (int k = 0; k < M::kKHeads; k++) p.push_back(k * per + j);
  return p;
}

void layer_views(Views& v, const SafeTensors& f, const std::string& src, int i) {
  constexpr int64_t D = kD, HD = kHD;
  const std::string b = "blk." + std::to_string(i) + ".";
  auto W = Views::whole;
  auto norm = [&](const std::string& n, const std::string& s, int64_t dim, float add = 1.f) {
    v.dense(b + n, {{W(src + s)}, {}, {}, add}, kF32, {dim});
  };
  for (const auto& [g, h] : {std::pair<std::string, std::string>{"hc_attn_", "attn_hyper_connection."},
                             std::pair<std::string, std::string>{"hc_ffn_", "mlp_hyper_connection."}}) {
    norm(g + "norm.weight", h + "hc_norm.weight", HD);
    v.dense(b + g + "down_inject.weight",
            {{W(src + h + "input_mix_weight_down.weight"), W(src + h + "block_inject_weight.weight")}}, kQ8_0,
            {M::kHcRank + M::kHc, HD});
    v.dense(b + g + "up.weight", {{W(src + h + "input_mix_weight_up.weight")}}, kQ8_0, {HD, M::kHcRank});
  }
  if (f.has(src + "self_attn.q_proj.weight")) {
    const std::string a = src + "self_attn.";
    const int64_t H = M::kHeadDim, X = M::kIdxDim, qi = int64_t(M::kIdxHeads) * X;
    for (const auto& [g, s] : {std::pair<const char*, const char*>{"attn_q", "q_proj"}, {"attn_k", "k_proj"},
                               {"attn_v", "v_proj"}, {"attn_output", "o_proj"}}) {
      const TensorInfo& t = f.info(a + s + ".weight");
      v.dense(b + g + ".weight", {{W(a + s + ".weight")}}, kQ8_0, t.shape);
    }
    norm("attn_q_norm.weight", "self_attn.q_norm.weight", H);
    norm("attn_k_norm.weight", "self_attn.k_norm.weight", H);
    v.dense(b + "indexer.q_proj.weight", {{{a + "indexer.index_qk_proj.weight", 0, qi}}}, kBf16, {qi, D});
    v.dense(b + "indexer.k_proj.weight", {{{a + "indexer.index_qk_proj.weight", qi, qi + X}}}, kBf16, {X, D});
    norm("indexer.q_norm.weight", "self_attn.indexer.q_layernorm.weight", X);
    norm("indexer.k_norm.weight", "self_attn.indexer.k_layernorm.weight", X);
  } else {
    const std::string a = src + "linear_attn.";
    const std::vector<int> vh = value_heads();
    const int64_t K = int64_t(M::kKHeads) * M::kKDim, V = int64_t(M::kVHeads) * M::kVDim;
    // q and k [2 K], then the value heads of v and of z in the GGUF's order: blocks of kVDim rows (K a multiple)
    std::vector<int> rows;
    const int qk = int(2 * K / M::kVDim);
    for (int r = 0; r < qk; r++) rows.push_back(r);
    std::vector<int> conv = rows;
    for (int h : vh) rows.push_back(qk + h), conv.push_back(qk + h);
    for (int h : vh) rows.push_back(qk + M::kVHeads + h);
    v.dense(b + "attn_qkv_gate.weight", {{W(a + "in_proj_qkv.weight"), W(a + "in_proj_z.weight")}, rows}, kQ8_0,
            {2 * K + 2 * V, D});
    std::vector<int> ba = vh;
    for (int h : vh) ba.push_back(M::kVHeads + h);
    v.dense(b + "ssm_beta_alpha.weight", {{W(a + "in_proj_b.weight"), W(a + "in_proj_a.weight")}, ba}, kQ8_0,
            {2 * M::kVHeads, D});
    v.dense(b + "ssm_out.weight", {{W(a + "out_proj.weight")}, {}, vh}, kQ8_0, {D, V});
    v.dense(b + "ssm_conv1d.weight", {{W(a + "conv1d.weight")}, conv}, kF32, {2 * K + V, M::kConvK});
    v.dense(b + "ssm_a", {{W(a + "A_log")}, {}, vh, 0.f, true}, kF32, {M::kVHeads});
    v.dense(b + "ssm_dt.bias", {{W(a + "dt_bias")}, {}, vh}, kF32, {M::kVHeads});
    norm("ssm_norm.weight", "linear_attn.norm.weight", M::kVDim, 0.f);
  }
  const std::string m = src + "mlp.";
  const int64_t I = M::kExpertInter, E = M::kExperts;
  v.dense(b + "ffn_gate_inp.weight", {{W(m + "gate.weight")}}, kF32, {E, D});
  v.dense(b + "ffn_gate_inp_shexp.weight", {{W(m + "shared_expert_gate.weight")}}, kF32, {D});
  for (const char* p : {"gate", "up", "down"}) {
    const bool down = p[0] == 'd';
    const int64_t S = M::kSharedInter;
    v.dense(b + "ffn_" + p + "_shexp.weight", {{W(m + "shared_expert." + p + "_proj.weight")}}, kQ8_0,
            {down ? D : S, down ? S : D});
    const std::string g = b + "ffn_" + p + "_exps.weight";
    if (f.has(m + "experts.gate_up_proj")) {  // (the MTP block's: BF16 [E][2 I][D] and [E][D][I])
      std::vector<Part> parts;
      if (down) {
        parts.push_back(W(m + "experts.down_proj"));
      } else {
        for (int64_t e = 0; e < E; e++)
          parts.push_back({m + "experts.gate_up_proj", (2 * e + (p[0] == 'u')) * I, (2 * e + (p[0] == 'u') + 1) * I});
      }
      v.dense(g, {parts}, kQ8_0, {E, down ? D : I, down ? I : D});
    } else {
      v.experts(g, m + "experts.", std::string(p) + "_proj", down ? D : I, down ? I : D);
    }
  }
  if (f.has(src + "ple.key_proj.weight")) {
    v.dense(b + "ple_key.weight", {{W(src + "ple.key_proj.weight")}}, kBf16, {HD, D});
    v.dense(b + "ple_value.weight", {{W(src + "ple.value_proj.weight")}}, kBf16, {D, D});
    norm("ple_norm_key.weight", "ple.norm_key.weight", HD);
    norm("ple_norm_query.weight", "ple.norm_query.weight", HD);
    norm("ple_norm_conv.weight", "ple.norm_conv.weight", HD);
    v.dense(b + "ple_conv1d.weight", {{W(src + "ple.conv1d.weight")}}, kF32, {HD, M::kPleConvK});
  }
}

}  // namespace

bool is_release(const std::string& path) {
  const auto p = fs_path(path);
  std::error_code ec;
  return std::filesystem::is_regular_file(p / "config.json", ec) &&
         std::filesystem::is_regular_file(p / "model.safetensors.index.json", ec);
}

std::unique_ptr<SafeTensors> open_release(const std::string& path, bool mtp) {
  auto f = std::make_unique<SafeTensors>(path, /*skip_missing=*/true);
  const Json& c = f->config();
  Q27_CHECK(c.has("model_type") && c["model_type"].as_str() == "qwen4_moe" && c.has("text_config"),
            path + ": not a checkpoint of Qwen4-35B-A3B");
  const Json& t = c["text_config"];
  for (const auto& [k, want] :
       {std::pair<const char*, int64_t>{"hidden_size", M::kHidden}, {"num_hidden_layers", M::kLayers},
        {"num_experts", M::kExperts}, {"num_experts_per_tok", M::kExpertsUsed}, {"num_attention_heads", M::kHeads},
        {"num_key_value_heads", M::kKvHeads}, {"hc_count", M::kHc}, {"vocab_size", M::kVocab},
        {"moe_intermediate_size", M::kExpertInter}, {"linear_num_value_heads", M::kVHeads}})
    Q27_CHECK(t.has(k) && t[k].as_int() == want,
              path + ": not Qwen4-35B-A3B (" + k + "; the dimensions this runtime is built for)");
  Views v(*f);
  constexpr int64_t D = kD, HD = kHD;
  auto W = Views::whole;
  auto mixer = [&](const std::string& src, const std::string& n, const std::string& dn, const std::string& un) {
    v.dense(n, {{W(src + "hc_norm.weight")}, {}, {}, 1.f}, kF32, {HD});
    v.dense(dn, {{W(src + "input_mix_weight_down.weight")}}, kQ8_0, {M::kHcRank, HD});
    v.dense(un, {{W(src + "input_mix_weight_up.weight")}}, kQ8_0, {HD, M::kHcRank});
  };
  if (mtp) {
    layer_views(v, *f, "mtp.layers.0.", M::kLayers);
    const std::string b = "blk." + std::to_string(M::kLayers) + ".nextn.";
    v.dense(b + "enorm.weight", {{W("mtp.pre_fc_norm_embedding.weight")}, {}, {}, 1.f}, kF32, {D});
    v.dense(b + "hnorm.weight", {{W("mtp.pre_fc_norm_hidden.weight")}, {}, {}, 1.f}, kF32, {HD});
    mixer("mtp.hyper_connection_mixer.", b + "hc_head_norm.weight", b + "hc_head_down.weight", b + "hc_head_up.weight");
    v.dense(b + "eh_embedding.weight", {{W("mtp.fc_embedding.weight")}}, kQ8_0, {D, D});
    v.dense(b + "eh_hidden.weight", {{W("mtp.fc_hidden.weight")}}, kQ8_0, {D, D});
    return f;
  }
  const std::string lm = "model.language_model.";
  for (int i = 0; i < M::kLayers; i++) layer_views(v, *f, lm + "layers." + std::to_string(i) + ".", i);
  mixer(lm + "hyper_connection_mixer.", "output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight");
  v.dense("output.weight", {{W("lm_head.weight")}}, kQ8_0, {M::kVocab, D});
  v.dense("token_embd.weight", {{W(lm + "embed_tokens.weight")}}, kQ8_0, {M::kVocab, D});
  return f;
}

}  // namespace q27::qw4
