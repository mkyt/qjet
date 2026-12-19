// Muse Glimmer's weights (see weights.h).
#include "weights.h"

#include <chrono>
#include <cmath>
#include <cstring>
#include <deque>

#include "common.h"
#include "prefetch.h"

namespace q27 {
namespace glimmer {
namespace {

const std::string kLM = "model.language_model";

// Bytes [off, off + len) of the gate (half 0) or the up (half 1), in buf, to their places in the interleaved
// gate | up at dst: blocks of 64 rows (block bytes each), the gate's block b at 2 b, the up's at 2 b + 1.
void copy_glu(char* dst, size_t off, const void* buf, size_t len, size_t block, int half, cudaStream_t s) {
  const char* src = static_cast<const char*>(buf);
  auto at = [&](size_t o) { return dst + (2 * (o / block) + half) * block + o % block; };
  const size_t end = off + len;
  if (off % block) {
    const size_t n = std::min(end, (off / block + 1) * block) - off;
    Q27_CUDA(cudaMemcpyAsync(at(off), src, n, cudaMemcpyHostToDevice, s));
    src += n, off += n;
  }
  if (const size_t rows = (end - off) / block) {
    Q27_CUDA(cudaMemcpy2DAsync(at(off), 2 * block, src, block, block, rows, cudaMemcpyHostToDevice, s));
    src += rows * block, off += rows * block;
  }
  if (off < end) Q27_CUDA(cudaMemcpyAsync(at(off), src, end - off, cudaMemcpyHostToDevice, s));
}

// The global scales of a group of W4A16 layers stored as one matrix (checked equal at load).
struct GlobalGroup {
  std::vector<std::string> names;
  std::vector<float> values;
  Fp4Rows* m;
};
std::deque<GlobalGroup> g_groups;  // (one model per process plans at a time; cleared by plan)

}  // namespace

size_t Weights::tensor(const std::string& name, const void** dst, int sf_rows, int sf_kblocks) {
  const auto& info = ckpt_->info(name);
  const size_t bytes = sf_rows ? size_t(sf_bytes(sf_rows, sf_kblocks)) : size_t(info.nbytes);
  const size_t off = dev_->add(name, bytes);
  jobs_.push_back({name, off, sf_rows, sf_kblocks});
  if (dst) ptrs_.push_back({dst, off});
  return off;
}

void Weights::rows(const std::vector<std::string>& prefixes, Fp4Rows& m, int rows, int K) {
  int total = 0;
  GlobalGroup g;
  g.m = &m;
  for (size_t i = 0; i < prefixes.size(); i++) {
    const std::string& p = prefixes[i];
    const auto& info = ckpt_->info(p + ".weight");
    Q27_CHECK(info.dtype == "U8" && info.shape.size() == 2 && info.shape[1] * 2 == K, p + ": expected NVFP4 [rows][K/2]");
    Q27_CHECK(!ckpt_->has(p + ".input_scale"), p + ": expected a W4A16 layer (no input_scale)");
    tensor(p + ".weight", i == 0 ? reinterpret_cast<const void**>(&m.w) : nullptr);
    total += int(info.shape[0]);
    g.names.push_back(p + ".weight_scale_2");
  }
  Q27_CHECK(total == rows, prefixes.front() + ": unexpected rows");
  for (size_t i = 0; i < prefixes.size(); i++) {
    const auto& si = ckpt_->info(prefixes[i] + ".weight_scale");
    Q27_CHECK(si.dtype == "F8_E4M3" && si.shape.size() == 2 && si.shape[1] * 16 == K, prefixes[i] + ": scale shape");
    tensor(prefixes[i] + ".weight_scale", i == 0 ? reinterpret_cast<const void**>(&m.sf) : nullptr);
  }
  m.rows = rows, m.K = K;
  g.values.resize(prefixes.size());
  g_groups.push_back(std::move(g));
}

void Weights::fp4(const std::string& p, LinearFp4& l, int out, int in, int glu, size_t* offs) {
  const auto& info = ckpt_->info(p + ".weight");
  Q27_CHECK(info.dtype == "U8" && info.shape.size() == 2 && info.shape[0] == out && info.shape[1] * 2 == in,
            p + ": expected NVFP4 [" + std::to_string(out) + "][" + std::to_string(in / 2) + "]");
  l.out = out, l.in = in;
  scalar(p + ".weight_scale_2", &l.w_scale2);
  scalar(p + ".input_scale", &l.in_scale);
  if (!glu) {
    tensor(p + ".weight", reinterpret_cast<const void**>(&l.w));
    tensor(p + ".weight_scale", reinterpret_cast<const void**>(&l.sf), out, in / 16);
    return;
  }
  // gate (glu 1) reserves the interleaved gate | up; up (glu 2) is written into it.
  if (glu == 1) {
    offs[0] = dev_->add(p + " gate_up (interleaved)", size_t(2) * out * in / 2);
    offs[1] = dev_->add(p + " gate_up scales", size_t(sf_bytes(2 * out, in / 16)));
  }
  jobs_.push_back({p + ".weight", offs[0], 0, 0, glu});
  jobs_.push_back({p + ".weight_scale", offs[1], out, in / 16, glu});
}

void Weights::plan(const SafeTensors& ckpt, Pool& dev) {
  ckpt_ = &ckpt, dev_ = &dev;
  g_groups.clear();
  using GM = Glimmer30B;
  const Json& cfg = ckpt.config();
  const Json& t = cfg.has("text_config") ? cfg["text_config"] : cfg;
  auto expect = [&](const char* key, double v) {
    Q27_CHECK(t.has(key) && t[key].as_num() == v, std::string("config.json: unexpected ") + key);
  };
  expect("hidden_size", GM::kHidden);
  expect("intermediate_size", GM::kInter);
  expect("num_hidden_layers", GM::kLayers);
  expect("num_attention_heads", GM::kHeads);
  expect("num_key_value_heads", GM::kKvHeads);
  expect("head_dim", GM::kHeadDim);
  expect("vocab_size", GM::kVocab);
  expect("sliding_window", GM::kWindow);
  Q27_CHECK(std::fabs(t["qk_scale_factor"].as_num() - GM::kQkScale) < 1e-6, "config.json: unexpected qk_scale_factor");
  Q27_CHECK(t["final_logit_softcapping"].as_num() == GM::kSoftcap, "config.json: unexpected final_logit_softcapping");
  const Json& lt = t["layer_types"];
  for (int i = 0; i < GM::kLayers; i++)
    Q27_CHECK((lt[i].as_str() == "full_attention") == GM::is_global(i), "config.json: unexpected layer_types");
  out_mult = float(t["output_multiplier"].as_num());

  layers.resize(GM::kLayers);
  rows({kLM + ".embed_tokens"}, embed, GM::kVocab, GM::kHidden);
  for (int i = 0; i < GM::kLayers; i++) {
    LayerWeights& L = layers[i];
    const std::string p = kLM + ".layers." + std::to_string(i);
    tensor(p + ".input_layernorm.weight", reinterpret_cast<const void**>(&L.in_norm));
    tensor(p + ".post_attention_layernorm.weight", reinterpret_cast<const void**>(&L.post_attn_norm));
    tensor(p + ".pre_feedforward_layernorm.weight", reinterpret_cast<const void**>(&L.pre_ff_norm));
    tensor(p + ".post_feedforward_layernorm.weight", reinterpret_cast<const void**>(&L.post_ff_norm));
    const std::string a = p + ".self_attn";
    rows({a + ".q_proj", a + ".k_proj", a + ".v_proj", a + ".gate_proj"}, L.qkvg, GM::kQkvg, GM::kHidden);
    rows({a + ".o_proj"}, L.o, GM::kHidden, GM::kHeads * GM::kHeadDim);
    const std::string m = p + ".mlp";
    size_t offs[2];
    fp4(m + ".gate_proj", L.gate, GM::kInter, GM::kHidden, 1, offs);
    fp4(m + ".up_proj", L.up, GM::kInter, GM::kHidden, 2, offs);
    L.gate_up.w = nullptr;
    ptrs_.push_back({reinterpret_cast<const void**>(&L.gate_up.w), offs[0]});
    ptrs_.push_back({reinterpret_cast<const void**>(&L.gate_up.sf), offs[1]});
    fp4(m + ".down_proj", L.down, GM::kHidden, GM::kInter);
  }
  tensor(kLM + ".norm.weight", reinterpret_cast<const void**>(&final_norm));
  rows({"lm_head"}, lm_head, GM::kVocab, GM::kHidden);
}

void Weights::load(cudaStream_t s) {
  auto t0 = std::chrono::steady_clock::now();
  for (auto& [dst, off] : ptrs_) *dst = dev_->at<void>(off);
  constexpr int64_t kChunk = Prefetcher::kSlotBytes;
  std::vector<Prefetcher::Read> plan;
  // The scalars: the layers' weight_scale_2 / input_scale (F32, [] or [1]), the groups' global scales.
  std::vector<std::pair<std::string, float*>> sc;
  for (auto& sj : scalars_) sc.push_back({sj.name, sj.dst});
  for (auto& g : g_groups)
    for (size_t i = 0; i < g.names.size(); i++) sc.push_back({g.names[i], &g.values[i]});
  for (auto& [name, dst] : sc) {
    const auto& info = ckpt_->info(name);
    Q27_CHECK(info.dtype == "F32" && info.nbytes == 4, name + ": expected one F32 scale");
    plan.push_back({ckpt_, name, 0, 4, dst});
  }
  for (auto& j : jobs_) {
    const auto& info = ckpt_->info(j.name);
    if (j.sf_rows) {
      Q27_CHECK(Prefetcher::fits(info.nbytes), j.name + ": scale factors larger than a prefetch slot");
      plan.push_back({ckpt_, j.name, 0, info.nbytes, nullptr});
      continue;
    }
    for (int64_t off = 0; off < info.nbytes; off += kChunk)
      plan.push_back({ckpt_, j.name, off, std::min<int64_t>(kChunk, info.nbytes - off), nullptr});
  }
  Prefetcher pf(std::move(plan));
  size_t ri = 0;
  for (auto& [name, dst] : sc) pf.get(ri++, name, 0);
  size_t total = 0;
  for (auto& j : jobs_) {
    const auto& info = ckpt_->info(j.name);
    total += size_t(info.nbytes);
    char* dst = dev_->at<char>(j.offset);
    if (j.sf_rows) {
      swizzle_sf(static_cast<uint8_t*>(pf.get(ri, j.name, 0)), j.sf_rows, j.sf_kblocks, reinterpret_cast<uint8_t*>(dst),
                 s, j.glu - 1);
      pf.release(ri++, s);
      continue;
    }
    for (int64_t off = 0; off < info.nbytes; off += kChunk) {
      void* buf = pf.get(ri, j.name, off);
      const size_t len = size_t(std::min<int64_t>(kChunk, info.nbytes - off));
      if (j.glu)
        copy_glu(dst, size_t(off), buf, len, size_t(info.shape[1]) * 64, j.glu - 1, s);
      else
        Q27_CUDA(cudaMemcpyAsync(dst + off, buf, len, cudaMemcpyHostToDevice, s));
      pf.release(ri++, s);
    }
  }
  Q27_CUDA(cudaStreamSynchronize(s));
  for (auto& g : g_groups) {
    for (float v : g.values)
      Q27_CHECK(v == g.values[0], g.names[0] + ": the fused layers' global scales differ");
    g.m->global = g.values[0];
  }
  for (auto& L : layers) {
    Q27_CHECK(L.gate.in_scale == L.up.in_scale, "MLP gate / up input scales differ");
    L.gate.alpha = AlphaSegments::one(L.gate.in_scale * L.gate.w_scale2);
    L.up.alpha = AlphaSegments::one(L.up.in_scale * L.up.w_scale2);
    L.down.alpha = AlphaSegments::one(L.down.in_scale * L.down.w_scale2);
    L.gate_up.out = 2 * L.gate.out, L.gate_up.in = L.gate.in;
    L.gate_up.in_scale = L.gate.in_scale;
    L.gate_up.alpha = AlphaSegments::one(1.f);
  }
  const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  log("loaded %.2f GB of weights in %.1f s (%.2f GB/s)", total / 1e9, sec, total / 1e9 / sec);
}

}  // namespace glimmer
}  // namespace q27
