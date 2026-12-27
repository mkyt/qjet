// Muse Glimmer's weights from a GGUF (llama.cpp's architecture muse-glimmer) and its vision tower from the mmproj GGUF
// (projector muse-glimmer-1.5); see weights.h. What llama.cpp's converter changes is undone here: the four norms of a
// layer are stored as 1 + w, and the rows of q and k (the tower's too, their biases with them) are, within each head,
// in the order its rotary embedding takes them: ours 0, d / 2, 1, d / 2 + 1, ... (d a head's size).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>

#include "common.h"
#include "prefetch.h"
#include "weights.h"

namespace q27 {
namespace glimmer {
namespace {

using GM = Glimmer30B;
constexpr int kF32 = 0, kF16 = 1, kBF16 = 30;

bool is_float(int ggml) { return ggml == kF32 || ggml == kF16 || ggml == kBF16; }

float half_float(uint16_t h) {
  const uint32_t sign = uint32_t(h & 0x8000) << 16, e = (h >> 10) & 31, m = h & 1023;
  uint32_t u = sign | ((e + 112) << 23) | (m << 13);
  float v;
  if (e == 31) u = sign | 0x7f800000u | (m << 13);
  if (e == 0) {
    v = std::ldexp(float(m), -24);
    return sign ? -v : v;
  }
  memcpy(&v, &u, 4);
  return v;
}

// n values of a float type at buf -> BF16 in place (no type is narrower than BF16).
void to_bf16(void* buf, int ggml, int64_t n, float add) {
  bf16* o = static_cast<bf16*>(buf);
  if (ggml == kBF16) {
    if (add != 0.f)
      for (int64_t i = 0; i < n; i++) o[i] = __float2bfloat16(__bfloat162float(o[i]) + add);
    return;
  }
  for (int64_t i = 0; i < n; i++) {
    float v;
    if (ggml == kF32) {
      memcpy(&v, static_cast<const char*>(buf) + i * 4, 4);
    } else {
      uint16_t h;
      memcpy(&h, static_cast<const char*>(buf) + i * 2, 2);
      v = half_float(h);
    }
    o[i] = __float2bfloat16(v + add);
  }
}

// Rows (rb bytes each) of whole heads of `head` rows, from llama.cpp's rotary order to ours, in place.
void unrotate(char* buf, int64_t rows, int64_t rb, int head, std::vector<char>& tmp) {
  tmp.resize(size_t(head) * size_t(rb));
  for (int64_t h = 0; h < rows; h += head) {
    char* p = buf + h * rb;
    memcpy(tmp.data(), p, tmp.size());
    for (int i = 0; i < head; i++) memcpy(p + (i / 2 + (i % 2) * (head / 2)) * rb, tmp.data() + i * rb, size_t(rb));
  }
}

}  // namespace

// names: matrices [rows[i]][K]; heads: the first `heads` of them are q and k (rows in llama.cpp's rotary order).
void Weights::gg_rows(const SafeTensors& gg, const std::vector<std::string>& names, const std::vector<int>& rows, int K,
                      GgRows& m, int heads) {
  m.n = 0, m.rows = 0, m.K = K;
  for (size_t i = 0; i < names.size();) {
    const int type = gg.info(names[i]).ggml;
    size_t end = i;
    int total = 0;
    for (; end < names.size() && gg.info(names[end]).ggml == type; end++) {
      const auto& info = gg.info(names[end]);
      Q27_CHECK(info.shape.size() == 2 && info.shape[0] == rows[end] && info.shape[1] == K,
                names[end] + ": expected [" + std::to_string(rows[end]) + "][" + std::to_string(K) + "]");
      total += rows[end];
    }
    Q27_CHECK(gg_supported(type), names[i] + ": a GGUF block type the engine does not run (" + std::to_string(type) + ")");
    Q27_CHECK(m.n < GgRows::kMaxParts, "gg_rows: too many parts");
    LinearGg& l = m.part[m.n];
    l.type = GgType(type), l.out = total, l.in = K;
    const size_t off = dev_->add(names[i] + (end - i > 1 ? " ..." : ""), size_t(gg_tiled_bytes(l.type, total, K)));
    ptrs_.push_back({reinterpret_cast<const void**>(&l.w), off});
    m.row0[m.n++] = m.rows;
    for (int r = 0; i < end; i++) {
      gg_jobs_.push_back({&gg, names[i], GgKind::kTile, rows[i], K, dev_, off + size_t(gg_tiled_bytes(l.type, r, K))});
      if (int(i) < heads) gg_jobs_.back().head = GM::kHeadDim;
      r += rows[i];
    }
    m.rows += total;
  }
}

size_t Weights::gg_bf16(const SafeTensors& gg, const std::string& name, int64_t rows, int64_t K, const bf16** dst, float add,
                        int head) {
  const auto& info = gg.info(name);
  Q27_CHECK(info.numel() == rows * K && (rows == 1 || K == 1 || (info.shape.size() == 2 && info.shape[0] == rows)),
            name + ": unexpected shape");
  Q27_CHECK(is_float(info.ggml) || (gg_supported(info.ggml) && add == 0.f && K % 256 == 0),
            name + ": unsupported type (" + std::to_string(info.ggml) + ")");
  const size_t off = dev_->add(name, size_t(rows * K) * 2);
  gg_jobs_.push_back({&gg, name, GgKind::kBf16, rows, K, dev_, off});
  gg_jobs_.back().add = add;
  gg_jobs_.back().head = head;
  ptrs_.push_back({reinterpret_cast<const void**>(dst), off});
  return off;
}

void Weights::plan_gguf(const SafeTensors& gg, Pool& dev, Pool& host) {
  ckpt_ = &gg, dev_ = &dev, gguf = true;
  const Json& m = gg.gguf_meta();
  Q27_CHECK(m.has("general.architecture") && m["general.architecture"].as_str() == "muse-glimmer",
            "not a Muse Glimmer GGUF (general.architecture)");
  auto expect = [&](const std::string& key, double v) {
    const std::string k = "muse-glimmer." + key;
    Q27_CHECK(m.has(k) && std::fabs(m[k].as_num() - v) <= 1e-6 * std::fabs(v), "GGUF: unexpected " + k);
  };
  expect("embedding_length", GM::kHidden);
  expect("feed_forward_length", GM::kInter);
  expect("block_count", GM::kLayers);
  expect("attention.head_count", GM::kHeads);
  expect("attention.head_count_kv", GM::kKvHeads);
  expect("attention.key_length", GM::kHeadDim);
  expect("attention.sliding_window", GM::kWindow);
  expect("rope.freq_base", GM::kRopeTheta);
  expect("final_logit_softcapping", GM::kSoftcap);
  out_mult = float(m["muse-glimmer.logit_scale"].as_num());

  const std::string e = "token_embd.weight";
  const auto& ei = gg.info(e);
  Q27_CHECK(ei.shape.size() == 2 && ei.shape[0] == GM::kVocab && ei.shape[1] == GM::kHidden && gg_supported(ei.ggml) &&
                ei.row_bytes % 4 == 0,
            e + ": expected blocks [" + std::to_string(GM::kVocab) + "][" + std::to_string(GM::kHidden) + "]");
  embed_type = GgType(ei.ggml), embed_row_bytes = ei.row_bytes;
  const size_t eoff = host.add(e, size_t(ei.nbytes));
  gg_jobs_.push_back({&gg, e, GgKind::kRaw, GM::kVocab, GM::kHidden, &host, eoff});
  pool_ptrs_.push_back({reinterpret_cast<const void**>(&embed_g), &host, eoff});

  layers.resize(GM::kLayers);
  constexpr int kQ = GM::kHeads * GM::kHeadDim, kKv = GM::kKvHeads * GM::kHeadDim;
  for (int i = 0; i < GM::kLayers; i++) {
    LayerWeights& L = layers[i];
    const std::string b = "blk." + std::to_string(i) + ".";
    gg_bf16(gg, b + "attn_norm.weight", 1, GM::kHidden, &L.in_norm, -1.f);
    gg_bf16(gg, b + "post_attention_norm.weight", 1, GM::kHidden, &L.post_attn_norm, -1.f);
    gg_bf16(gg, b + "ffn_norm.weight", 1, GM::kHidden, &L.pre_ff_norm, -1.f);
    gg_bf16(gg, b + "post_ffw_norm.weight", 1, GM::kHidden, &L.post_ff_norm, -1.f);
    gg_consts_.push_back({&gg, {b + "attn_q_norm.weight", GM::kQkScale}});
    gg_consts_.push_back({&gg, {b + "attn_k_norm.weight", 1.f}});
    gg_rows(gg, {b + "attn_q.weight", b + "attn_k.weight", b + "attn_v.weight", b + "attn_gate.weight"}, {kQ, kKv, kKv, kQ},
            GM::kHidden, L.qkvg_g, 2);
    gg_rows(gg, {b + "attn_output.weight"}, {GM::kHidden}, kQ, L.o_g);
    gg_rows(gg, {b + "ffn_gate.weight", b + "ffn_up.weight"}, {GM::kInter, GM::kInter}, GM::kHidden, L.glu_g);
    gg_rows(gg, {b + "ffn_down.weight"}, {GM::kHidden}, GM::kInter, L.down_g);
  }
  gg_bf16(gg, "output_norm.weight", 1, GM::kHidden, &final_norm);
  gg_rows(gg, {"output.weight"}, {GM::kVocab}, GM::kHidden, head_g);
  log("text model: GGUF blocks (%s)", m.has("general.name") ? m["general.name"].as_str().c_str() : "unnamed");
}

void Weights::plan_mmproj(const std::string& path, Pool& big) {
  using namespace gv;
  mmproj_ = std::make_unique<SafeTensors>(path);
  const SafeTensors& f = *mmproj_;
  Q27_CHECK(f.gguf(), path + ": not a GGUF file");
  const Json& m = f.gguf_meta();
  auto is = [&](const char* k, int v) { return m.has(k) && m[k].as_num() == v; };
  Q27_CHECK(m.has("clip.vision.projector_type") && m["clip.vision.projector_type"].as_str() == "muse-glimmer-1.5" &&
                is("clip.vision.embedding_length", kHidden) && is("clip.vision.block_count", kLayers) &&
                is("clip.vision.attention.head_count", kHeads) && is("clip.vision.feed_forward_length", kInter) &&
                is("clip.vision.patch_size", kPatch) && is("clip.vision.projection_dim", kOut),
            path + ": not Muse Glimmer's vision tower (projector muse-glimmer-1.5, 50 blocks 1536 wide)");
  VisionWeights& W = vision;
  W.host = big.host();
  big_ = &big;
  auto vec = [&](const std::string& name, int64_t n, const bf16** dst, int head = 0) {
    gg_bf16(f, name, head ? n : 1, head ? 1 : n, dst, 0.f, head);
  };
  // The patch embedding's two temporal halves, F32 [1536][3][14][14] each -> [1536][2 x 588].
  const size_t poff = dev_->add("v.patch_embd.weight", size_t(kHidden) * kPatchDim * 2);
  ptrs_.push_back({reinterpret_cast<const void**>(&W.patch), poff});
  for (int t = 0; t < 2; t++) {
    const std::string n = t ? "v.patch_embd.weight.1" : "v.patch_embd.weight";
    Q27_CHECK(is_float(f.info(n).ggml) && f.info(n).numel() == int64_t(kHidden) * kPatchDim / 2, n + ": unexpected shape");
    gg_jobs_.push_back({&f, n, GgKind::kBf16, kHidden, kPatchDim / 2, dev_, poff + size_t(t) * kPatchDim});
    gg_jobs_.back().dst_ld = kPatchDim;
  }
  vec("v.position_embd.weight", int64_t(kPosSide) * kPosSide * kHidden, &W.pos);
  vec("v.pre_ln.weight", kHidden, &W.ln_pre_w), vec("v.pre_ln.bias", kHidden, &W.ln_pre_b);
  vec("v.post_ln.weight", kHidden, &W.ln_post_w), vec("v.post_ln.bias", kHidden, &W.ln_post_b);
  gg_bf16(f, "mm.0.weight", kAdapter, kMergedDim, &W.ad_fc1);
  gg_bf16(f, "mm.1.weight", kAdapter, kAdapter, &W.ad_fc2);
  gg_bf16(f, "mm.2.weight", kOut, kAdapter, &W.proj);
  for (int i = 0; i < kLayers; i++) {
    VisionLayer& L = W.layers[i];
    const std::string b = "v.blk." + std::to_string(i) + ".";
    vec(b + "ln1.weight", kHidden, &L.ln1_w), vec(b + "ln1.bias", kHidden, &L.ln1_b);
    vec(b + "ln2.weight", kHidden, &L.ln2_w), vec(b + "ln2.bias", kHidden, &L.ln2_b);
    vec(b + "attn_q.bias", kHidden, &L.q_b, kHeadDim), vec(b + "attn_k.bias", kHidden, &L.k_b, kHeadDim);
    vec(b + "attn_v.bias", kHidden, &L.v_b), vec(b + "attn_out.bias", kHidden, &L.proj_b);
    vec(b + "ffn_up.bias", kInter, &L.fc1_b), vec(b + "ffn_down.bias", kHidden, &L.fc2_b);
    size_t first = 0, end = 0;
    auto mx8 = [&](const std::string& name, Mx8& x, int out, int in, int head = 0) {
      const auto& info = f.info(name);
      Q27_CHECK(info.shape.size() == 2 && info.shape[0] == out && info.shape[1] == in &&
                    (is_float(info.ggml) || gg_supported(info.ggml)),
                name + ": unexpected shape or type (" + std::to_string(info.ggml) + ")");
      const size_t w = big.add(name, size_t(out) * in), sc = big.add(name + " scales", size_t(out) * in / 32);
      gg_jobs_.push_back({&f, name, GgKind::kMx8, out, in, &big, w, sc});
      gg_jobs_.back().head = head;
      pool_ptrs_.push_back({reinterpret_cast<const void**>(&x.w), &big, w});
      pool_ptrs_.push_back({reinterpret_cast<const void**>(&x.sc), &big, sc});
      if (!end) first = w;
      end = sc + size_t(out) * in / 32;
      x.out = out, x.in = in;
    };
    mx8(b + "attn_q.weight", L.q, kHidden, kHidden, kHeadDim);
    mx8(b + "attn_k.weight", L.k, kHidden, kHidden, kHeadDim);
    mx8(b + "attn_v.weight", L.v, kHidden, kHidden);
    mx8(b + "attn_out.weight", L.proj, kHidden, kHidden);
    mx8(b + "ffn_up.weight", L.fc1_m, kInter, kHidden);
    mx8(b + "ffn_down.weight", L.fc2, kHidden, kInter);
    spans_.push_back({first, end});
    W.max_span = std::max(W.max_span, end - first);
  }
}

void Weights::load_gguf(cudaStream_t s) {
  const auto t0 = std::chrono::steady_clock::now();
  point();
  for (auto& [src, c] : gg_consts_) {
    const auto& info = src->info(c.first);
    Q27_CHECK(info.ggml == kF32, c.first + ": expected F32");
    std::vector<float> v(size_t(info.numel()));
    src->read(c.first, v.data());
    for (float x : v) Q27_CHECK(std::fabs(x - c.second) < 1e-3f, c.first + ": not " + std::to_string(c.second));
  }
  // Runs of rows: at most a prefetch slot in the file, on the device and in BF16; a multiple of 16 (the tiles) and of
  // a head's rows.
  constexpr int64_t kSlot = Prefetcher::kSlotBytes;
  struct Run {
    const GgJob* j;
    int64_t r0, n;
  };
  auto row_bytes = [](const GgJob& j) { return j.src->info(j.name).nbytes / j.rows; };
  std::vector<Run> runs;
  std::vector<Prefetcher::Read> plan;
  int64_t total = 0;
  for (const GgJob& j : gg_jobs_) {
    const int64_t rb = row_bytes(j), unit = j.head ? std::max(j.head, 16) * (j.head % 16 ? 16 : 1) : 16;
    const int64_t widest = j.kind == GgKind::kBf16 || j.kind == GgKind::kMx8 ? std::max(rb, j.K * 2) : rb;
    int64_t step = j.rows;
    if (j.rows * widest > kSlot) step = kSlot / widest / unit * unit;
    Q27_CHECK(step > 0, j.name + ": rows longer than a prefetch slot");
    for (int64_t r0 = 0; r0 < j.rows; r0 += step) {
      const int64_t n = std::min(step, j.rows - r0);
      runs.push_back({&j, r0, n});
      plan.push_back({j.src, j.name, r0 * rb, n * rb, j.kind == GgKind::kRaw ? j.pool->at<char>(j.off) + r0 * rb : nullptr});
    }
    total += j.rows * rb;
  }
  // Device temporaries: the file's bytes, their BF16 values, MXFP8 on its way to big. (A kernel reading the pinned slot
  // itself would read it over PCIe a few bytes at a time.)
  uint8_t *raw = nullptr, *mx = nullptr;
  bf16* dec = nullptr;
  Q27_CUDA(cudaMalloc(&raw, size_t(kSlot)));
  if (mmproj_) {
    Q27_CUDA(cudaMalloc(&dec, size_t(kSlot)));
    Q27_CUDA(cudaMalloc(&mx, size_t(kSlot)));
  }
  std::vector<char> tmp;
  Prefetcher pf(std::move(plan));
  for (size_t i = 0; i < runs.size(); i++) {
    const GgJob& j = *runs[i].j;
    const int64_t r0 = runs[i].r0, n = runs[i].n, rb = row_bytes(j);
    char* buf = static_cast<char*>(pf.get(i, j.name, r0 * rb));
    if (j.kind == GgKind::kRaw) continue;
    if (j.head) unrotate(buf, n, rb, j.head, tmp);
    const int ggml = j.src->info(j.name).ggml;
    if (j.kind == GgKind::kTile) {
      const GgType t = GgType(ggml);
      Q27_CUDA(cudaMemcpyAsync(raw, buf, size_t(n * rb), cudaMemcpyHostToDevice, s));
      gg_tile(raw, t, int(n), int(j.K), rb, j.pool->at<uint8_t>(j.off) + gg_tiled_bytes(t, r0, j.K), s);
      pf.release(i, s);
      continue;
    }
    const bool to_mx = j.kind == GgKind::kMx8;
    const int64_t ld = j.dst_ld ? j.dst_ld : j.K;
    bf16* out = to_mx ? dec : j.pool->at<bf16>(j.off) + r0 * ld;
    if (is_float(ggml)) {
      to_bf16(buf, ggml, n * j.K, j.add);
      Q27_CUDA(cudaMemcpy2DAsync(out, size_t(to_mx ? j.K : ld) * 2, buf, size_t(j.K) * 2, size_t(j.K) * 2, size_t(n),
                                 cudaMemcpyHostToDevice, s));
    } else {
      Q27_CUDA(cudaMemcpyAsync(raw, buf, size_t(n * rb), cudaMemcpyHostToDevice, s));
      gg_dequant(GgType(ggml), raw, int(n), int(j.K), rb, out, s);
    }
    if (to_mx) {
      uint8_t* sc = mx + n * j.K;
      mx8_quant(dec, n, j.K, mx, sc, s);
      Q27_CUDA(cudaMemcpyAsync(j.pool->at<uint8_t>(j.off) + r0 * j.K, mx, size_t(n * j.K), cudaMemcpyDefault, s));
      Q27_CUDA(cudaMemcpyAsync(j.pool->at<uint8_t>(j.off2) + r0 * j.K / 32, sc, size_t(n * j.K / 32), cudaMemcpyDefault, s));
    }
    pf.release(i, s);
  }
  Q27_CUDA(cudaStreamSynchronize(s));
  for (void* p : {static_cast<void*>(raw), static_cast<void*>(dec), static_cast<void*>(mx)})
    if (p) Q27_CUDA(cudaFree(p));
  const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  log("loaded %.2f GB of weights in %.1f s (%.2f GB/s)", total / 1e9, sec, total / 1e9 / sec);
}

}  // namespace glimmer
}  // namespace q27
