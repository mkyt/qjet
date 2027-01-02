// The weights of Qwen4 onto the device: the GGUF's tensors (a Basalt pack's and the release's under the same names), the
// n-gram table, the adapters, the drafters' head. The routed experts are in experts.cc, the drafters in mtp.cc and dflash.cc.
#include "model.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <memory>

#include "basalt.h"
#include "dims.h"
#include "memory.h"
#include "parallel.h"
#include "release.h"
#include "safetensors.h"

namespace q27 {

namespace {

constexpr size_t kStage = size_t(64) << 20;
constexpr int kGgmlF32 = 0, kGgmlF16 = 1, kGgmlBf16 = 30;

bool is_prime(int64_t n) {
  if (n < 2) return false;
  for (int64_t i = 2; i * i <= n; i++)
    if (n % i == 0) return false;
  return true;
}

}  // namespace

void Qwen4Model::load_linear(const SafeTensors& f, const std::string& name, LinearGg& l, int pad_rows, int lead) {
  load_linear_cat(f, {name}, l, pad_rows, lead);
}

// The tensors' rows one after the other in one tiled matrix (the same block type and columns; the rows of all but
// the last a multiple of 16), padded with zero rows to pad_rows.
void Qwen4Model::load_linear_cat(const SafeTensors& f, const std::vector<std::string>& names, LinearGg& l,
                                 int pad_rows, int lead) {
  int64_t total = 0, cols = 0;
  for (size_t j = 0; j < names.size(); j++) {
    const TensorInfo& info = f.info(names[j]);
    Q27_CHECK(info.ggml >= 0 && gg_supported(info.ggml), names[j] + ": not a supported GGUF block type");
    int64_t rows = 1;
    for (size_t i = 0; i + 1 < info.shape.size(); i++) rows *= info.shape[i];
    Q27_CHECK(j == 0 || (GgType(info.ggml) == l.type && info.shape.back() == cols), names[j] + ": type or width");
    Q27_CHECK(j + 1 == names.size() || rows % 16 == 0, names[j] + ": rows a multiple of 16");
    l.type = GgType(info.ggml), cols = info.shape.back();
    total += rows;
  }
  const int64_t alloc_rows = pad_rows ? pad_rows : total;
  Q27_CHECK(alloc_rows >= total && alloc_rows % 16 == 0 && cols % 256 == 0 && alloc_rows <= INT32_MAX,
            names[0] + ": rows a multiple of 16, columns of 256");
  l.out = int(alloc_rows), l.in = int(cols);
  Q27_CHECK(lead % 16 == 0 && lead <= alloc_rows, names[0] + ": lead");
  const size_t front = lead ? size_t(gg_tiled_bytes(l.type, lead, cols)) : 0;
  uint8_t* dst = static_cast<uint8_t*>(dalloc(front + size_t(gg_tiled_bytes(l.type, alloc_rows, cols)))) + front;
  l.w = dst;
  int64_t at = 0;
  for (size_t j = 0; j < names.size(); j++) {
    const TensorInfo& info = f.info(names[j]);
    int64_t rows = 1;
    for (size_t i = 0; i + 1 < info.shape.size(); i++) rows *= info.shape[i];
    const int64_t room = j + 1 == names.size() ? alloc_rows - at : rows;
    tile_rows(f, names[j], rows, cols, info.row_bytes, l.type, room, dst + gg_tiled_bytes(l.type, at, cols));
    at += room;
  }
  if (lead)
    Q27_CUDA(cudaMemcpyAsync(dst - front, dst + gg_tiled_bytes(l.type, alloc_rows - lead, cols), front,
                             cudaMemcpyDeviceToDevice, s_));
}

// rows of the tensor `name` (rb bytes each) tiled into dst, then zero rows up to alloc_rows (a multiple of 16).
void Qwen4Model::tile_rows(const SafeTensors& f, const std::string& name, int64_t rows, int64_t cols, int64_t rb,
                           GgType type, int64_t alloc_rows, uint8_t* dst) {
  static uint8_t* stage = nullptr;
  static uint8_t* tmp = nullptr;
  if (!stage) {
    Q27_CUDA(cudaMallocHost(&stage, kStage));
    Q27_CUDA(cudaMalloc(&tmp, kStage));
  }
  const int64_t step = std::max<int64_t>(16, int64_t(kStage) / rb / 16 * 16);
  for (int64_t r0 = 0; r0 < alloc_rows; r0 += step) {
    const int64_t n = std::min(step, alloc_rows - r0), nsrc = std::clamp<int64_t>(rows - r0, 0, n);
    if (nsrc < n) Q27_CUDA(cudaMemsetAsync(tmp, 0, size_t(n * rb), s_));
    if (nsrc > 0) {
      f.read_range(name, r0 * rb, nsrc * rb, stage);
      Q27_CUDA(cudaMemcpyAsync(tmp, stage, size_t(nsrc * rb), cudaMemcpyHostToDevice, s_));
    }
    gg_tile(tmp, type, int(n), int(cols), rb, dst + gg_tiled_bytes(type, r0, cols), s_);
    Q27_CUDA(cudaStreamSynchronize(s_));
  }
}

const float* Qwen4Model::load_f32(const SafeTensors& f, const std::string& name, int64_t expect) {
  const TensorInfo& info = f.info(name);
  Q27_CHECK(info.numel() == expect, name + ": unexpected size");
  std::vector<float> v(expect);
  if (info.ggml == kGgmlF32) {
    f.read(name, v.data());
  } else if (info.ggml == kGgmlF16) {
    std::vector<__half> h(expect);
    f.read(name, h.data());
    for (int64_t i = 0; i < expect; i++) v[i] = __half2float(h[i]);
  } else {
    fail(name + ": expected F32 or F16");
  }
  float* d = dalloc_t<float>(expect);
  Q27_CUDA(cudaMemcpy(d, v.data(), expect * 4, cudaMemcpyHostToDevice));
  return d;
}

// The router | the shared expert's gate (F32) as BF16 [kRouterPad][kD] (rows past kRouter zero). (PM-21: the same
// quality-gate KL as F32 against llama.cpp; half the bytes a decode step reads, and tensor cores in prefill.)
const bf16* Qwen4Model::load_router(const SafeTensors& f, const std::vector<std::string>& names) {
  std::vector<float> all;
  for (const auto& n : names) {
    const TensorInfo& info = f.info(n);
    Q27_CHECK(info.ggml == kGgmlF32, n + ": expected F32");
    const size_t at = all.size();
    all.resize(at + size_t(info.nbytes / 4));
    f.read(n, all.data() + at);
  }
  Q27_CHECK(int64_t(all.size()) == int64_t(kRouter) * kD, names[0] + ": unexpected size");
  std::vector<bf16> v(size_t(kRouterPad) * kD, __float2bfloat16_rn(0.f));
  for (size_t i = 0; i < all.size(); i++) v[i] = __float2bfloat16_rn(all[i]);
  bf16* d = dalloc_t<bf16>(v.size());
  Q27_CUDA(cudaMemcpy(d, v.data(), v.size() * 2, cudaMemcpyHostToDevice));
  return d;
}

const bf16* Qwen4Model::load_bf16(const SafeTensors& f, const std::string& name, int64_t expect) {
  const TensorInfo& info = f.info(name);
  const bool blocks = info.ggml >= 0 && gg_supported(info.ggml) && info.shape.back() % 256 == 0;
  Q27_CHECK(info.numel() == expect && (blocks || info.ggml == kGgmlBf16),
            name + ": expected BF16 or a GGUF block type, of the expected size");
  bf16* d = dalloc_t<bf16>(expect);
  if (blocks) {  // (others' quantizations have these small matrices in block types too: widened)
    std::vector<uint8_t> raw(size_t(info.nbytes));
    f.read(name, raw.data());
    void* tmp = nullptr;
    Q27_CUDA(cudaMalloc(&tmp, raw.size()));
    Q27_CUDA(cudaMemcpyAsync(tmp, raw.data(), raw.size(), cudaMemcpyHostToDevice, s_));  // (on s_: see tile_host)
    gg_dequant(GgType(info.ggml), static_cast<uint8_t*>(tmp), int(expect / info.shape.back()), int(info.shape.back()),
               info.row_bytes, d, s_);
    Q27_CUDA(cudaStreamSynchronize(s_));
    Q27_CUDA(cudaFree(tmp));
    return d;
  }
  std::vector<uint16_t> v(expect);
  f.read(name, v.data());
  Q27_CUDA(cudaMemcpy(d, v.data(), expect * 2, cudaMemcpyHostToDevice));
  return d;
}

void Qwen4Model::load_table(const SafeTensors& f, const std::string& path) {
  const std::string name = "per_layer_token_embd.weight";
  Q27_CHECK(f.has(name), path + ": no n-gram table (" + name + "); QWEN4_PLE_TABLE names the GGUF file of one");
  const TensorInfo& info = f.info(name);
  Q27_CHECK(info.shape.size() == 2 && info.shape[0] == M::kPleRows && info.shape[1] == M::kPleHeadDim &&
                qw4::gg_row_bytes(info.ggml, M::kPleHeadDim) == info.row_bytes && info.row_bytes % 8 == 0,
            name + ": expected [160003584][128] in IQ4_NL, Q5_0, Q5_1, Q8_0, F16 or BF16");
  table_type_ = info.ggml, table_row_bytes_ = info.row_bytes;
  const char* io = getenv("QWEN4_PLE_IO");
  const std::string mode = io && *io ? io : "ssd";  // (host RAM goes to QWEN4_EXPERTS_RAM_GIB first)
  Q27_CHECK(mode == "ram" || mode == "ssd", "QWEN4_PLE_IO: ram or ssd");
  if (mode == "ssd") {  // (PleIo opens it once the largest forward is known)
    table_path_ = path, table_offset_ = info.offset;
    return;
  }
  const size_t bytes = size_t(info.nbytes);
  host_ram_check(bytes, "QWEN4_PLE_IO=ram (the n-gram table; ssd reads it from its file)");  // (Q5_1 15.4, Q8_0 21.8 GB)
  Q27_CUDA(cudaHostAlloc(&table_host_, bytes, cudaHostAllocMapped | cudaHostAllocPortable));
  table_bytes_ = bytes;
  const size_t part = size_t(256) << 20;
  parallel(int64_t((bytes + part - 1) / part), 8, [&](int64_t i) {
    const size_t off = size_t(i) * part;
    const int64_t len = int64_t(std::min(part, bytes - off));
    f.read_range(name, int64_t(off), len, static_cast<uint8_t*>(table_host_) + off);
    f.drop_cache(name, int64_t(off), len);  // (the pinned copy is the one kept: not twice 11.5 GB of RAM)
  });
  void* dp = nullptr;
  Q27_CUDA(cudaHostGetDevicePointer(&dp, table_host_, 0));
  table_ = static_cast<const uint8_t*>(dp);
  log("qwen4: n-gram table %.2f GB in pinned host memory", bytes / 1e9);
}

void Qwen4Model::load(const std::string& model_path, const std::string& table_path) {
  const std::unique_ptr<SafeTensors> file =
      qw4::is_release(model_path) ? qw4::open_release(model_path, false) : std::make_unique<SafeTensors>(model_path);
  if (is_basalt(model_path)) qw4::map_basalt(*file);
  const SafeTensors& f = *file;
  const Json& m = f.gguf_meta();
  auto meta_int = [&](const std::string& k) {
    Q27_CHECK(m.has(k), model_path + ": no " + k);
    return m[k].as_int();
  };
  Q27_CHECK(!f.gguf() || (m.has("general.architecture") && m["general.architecture"].as_str() == "qwen4exp"),
            model_path + ": not a qwen4exp GGUF");
  Q27_CHECK(!f.gguf() ||  // (open_release checked the release's)
            (meta_int("qwen4exp.embedding_length") == kD && meta_int("qwen4exp.block_count") >= M::kLayers &&
                meta_int("qwen4exp.expert_count") == M::kExperts &&
                meta_int("qwen4exp.expert_used_count") == M::kExpertsUsed &&
                meta_int("qwen4exp.attention.head_count") == M::kHeads &&
                meta_int("qwen4exp.attention.head_count_kv") == M::kKvHeads &&
                meta_int("qwen4exp.hyper_connection.count") == M::kHc &&
                meta_int("qwen4exp.attention.indexer.top_k") == M::kIdxTopK &&
                meta_int("qwen4exp.ple.eos_token_id") == M::kPleEos),
            model_path + ": not Qwen4-35B-A3B (the dimensions this runtime is built for)");
  // n-gram ids: the multipliers (checked against the checkpoint's buffers) and the 16 heads' sizes, the
  // primes above the vocabulary base, with their running offsets.
  ple_ids_.mult[0] = 23703573157769LL, ple_ids_.mult[1] = 20109073645365LL, ple_ids_.mult[2] = 8052911324071LL;
  int64_t n = M::kPleVocabBase - 1, off = 0;
  for (int h = 0; h < M::kPleHeads; h++) {
    do n++;
    while (!is_prime(n));
    ple_ids_.vocab[h] = int32_t(n), ple_ids_.offset[h] = int32_t(off);
    off += n;
  }
  Q27_CHECK(off <= M::kPleRows && (off + 511) / 512 * 512 == M::kPleRows, "n-gram table: unexpected head sizes");

  const auto t0 = std::chrono::steady_clock::now();
  layers_.resize(M::kLayers);
  plan_experts(f);
  for (int i = 0; i < M::kLayers; i++) load_layer(f, i, layers_[i]);
  if (ex_scratch_) {
    Q27_CUDA(cudaFree(ex_scratch_));
    ex_scratch_ = nullptr, ex_scratch_bytes_ = 0;
  }
  ex_stage_init();
  out_norm_ = load_f32(f, "output_hc_norm.weight", kHD);
  load_linear(f, "output_hc_down.weight", out_down_);
  load_linear(f, "output_hc_up.weight", out_up_);
  load_linear(f, "output.weight", lm_head_, 0, kDvLead);
  Q27_CHECK(lm_head_.out == M::kVocab && out_down_.out == M::kHcRank, "output: unexpected shapes");
  const char* hs = getenv("QWEN4_HEAD_SCREEN");
  if (lm_head_.type == GgType::kQ8_0 && gg_splits(M::kVocab, kD) == 1 && (!hs || !*hs || atoi(hs))) {
    uint8_t* hi = static_cast<uint8_t*>(dalloc(head_screen_bytes(kDvLead + M::kVocab, kD)));
    head_ws_ = dalloc(head_screen_ws_bytes());
    head_screen_make(lm_head_.w - gg_tiled_bytes(lm_head_.type, kDvLead, kD), kDvLead + M::kVocab, kD, hi, head_ws_, s_);
    head_hi_ = head_bits_from(head_bits(hi, kDvLead + M::kVocab, kD), kDvLead, kD);
  }
  {
    const TensorInfo& info = f.info("token_embd.weight");
    Q27_CHECK(info.shape.size() == 2 && info.shape[0] == M::kVocab && info.shape[1] == kD &&
                  qw4::gg_row_bytes(info.ggml, kD) == info.row_bytes && info.row_bytes % 8 == 0,
              "token_embd.weight: expected [248320][2048] in a GGUF block type, F16 or BF16");
    embed_type_ = info.ggml, embed_row_bytes_ = info.row_bytes;
    std::vector<uint8_t> v(size_t(info.nbytes));
    f.read("token_embd.weight", v.data());
    uint8_t* d = dalloc_t<uint8_t>(v.size());
    Q27_CUDA(cudaMemcpy(d, v.data(), v.size(), cudaMemcpyHostToDevice));
    embed_ = d;
  }
  const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  log("qwen4: weights loaded in %.1f s", s);
  f.drop_cache_all();  // (the device copies are the ones kept: no 25 GB of page cache beside the pinned table)
  if (table_path == model_path) load_table(f, table_path);
  else load_table(SafeTensors(table_path), table_path);
}

// The adapters (lora.h). The engine's matrices are the GGUF's: value heads tiled, qkv | z | b | a in one.
void Qwen4Model::load_lora(const std::string& spec) {
  using Map = LoraSet::RowMap;
  dtag(kPoolWeights, "LoRA adapters");
  lora_ = std::make_unique<LoraSet>(spec, "qwen4exp");
  auto grouped = [](int rows, int v0) -> Map {
    return [=](int64_t r) { return grouped_row(r, rows, v0, M::kVHeads, M::kKHeads); };
  };
  auto at = [](int row0) -> Map { return [=](int64_t r) { return row0 + r; }; };
  constexpr int V = M::kVHeads * M::kVDim, H = M::kVHeads;
  for (int i = 0; i < M::kLayers; i++) {
    Layer& L = layers_[size_t(i)];
    const std::string h = "layers." + std::to_string(i) + ".", g = "blk." + std::to_string(i) + ".";
    if (M::is_attn(i)) {
      const std::string a = h + "self_attn.";
      constexpr int Q = kQg, K = kKv;
      lora_->add(h + "qkv", kQkv, kD,
                 {{a + "q_proj", g + "attn_q", Q}, {a + "k_proj", g + "attn_k", K, at(Q)}, {a + "v_proj", g + "attn_v", K, at(Q + K)}},
                 {{&L.qkv.lora, 0, kQkv, -1}});
      lora_->add(h + "o", kD, L.o.in, {{a + "o_proj", g + "attn_output", kD}}, {{&L.o.lora, 0, kD, -1}});
    } else {
      const std::string a = h + "linear_attn.";
      constexpr int C = M::kConvDim;
      lora_->add(h + "qkvzba", kGdnIn, kD,
                 {{a + "in_proj_qkv", "", C, {}, grouped(C, C - V)},
                  {a + "in_proj_z", "", V, at(C), grouped(V, 0)},
                  {a + "in_proj_b", "", H, at(kQkvz), grouped(H, 0)},
                  {a + "in_proj_a", "", H, at(kQkvz + H), grouped(H, 0)},
                  {"", g + "attn_qkv_gate", kQkvz},
                  {"", g + "ssm_beta_alpha", 2 * H, at(kQkvz)}},
                 {{&L.qkvzba.lora, 0, kGdnIn, -1}});
      lora_->add(h + "gdn out", kD, V, {{a + "out_proj", g + "ssm_out", kD, {}, {}, {}, grouped(V, 0)}},
                 {{&L.ssm_out.lora, 0, kD, -1}});
    }
    const std::string e = h + "mlp.shared_expert.";
    constexpr int I = M::kSharedInter;
    lora_->add(h + "shared gate | up", 2 * I, kD,
               {{e + "gate_proj", g + "ffn_gate_shexp", I}, {e + "up_proj", g + "ffn_up_shexp", I, at(I)}},
               {{&L.sh_gu.lora, 0, 2 * I, -1}});
    lora_->add(h + "shared down", kD, I, {{e + "down_proj", g + "ffn_down_shexp", kD}}, {{&L.sh_down.lora, 0, kD, -1}});
  }
  lora_->add("lm_head", M::kVocab, kD, {{"lm_head", "output", M::kVocab}}, {{&lm_head_.lora, 0, M::kVocab, -1}});
  lora_->plan(lora_pool_);
  lora_pool_.commit();
  dev_bytes_ += lora_pool_.size(), dmem_[dpool_][ditem_] += lora_pool_.size();
  lora_->load(s_);
  dtag(kPoolAct, "LoRA work area");
  lora_ws_ = dalloc(lora_ws_bytes(std::max(chunk_, 128), lora_->max_rank()));
}

// rows x cols of a GGUF block type from host memory (rb bytes a row) into a new tiled matrix l.
void Qwen4Model::tile_host(const uint8_t* src, int64_t rows, int64_t cols, int64_t rb, GgType type, LinearGg& l) {
  Q27_CHECK(rows % 16 == 0 && cols % 256 == 0, "tile_host: rows a multiple of 16, columns of 256");
  l.type = type, l.out = int(rows), l.in = int(cols);
  uint8_t* dst = static_cast<uint8_t*>(dalloc(size_t(gg_tiled_bytes(type, rows, cols))));
  l.w = dst;
  uint8_t* tmp = dalloc_t<uint8_t>(size_t(rows * rb));
  // (on s_: a cudaMemcpy from pageable memory may return before its DMA lands, and s_ does not wait for the legacy
  // stream; the tiling then read a partly copied source)
  Q27_CUDA(cudaMemcpyAsync(tmp, src, size_t(rows * rb), cudaMemcpyHostToDevice, s_));
  gg_tile(tmp, type, int(rows), int(cols), rb, dst, s_);
  Q27_CUDA(cudaStreamSynchronize(s_));
  Q27_CUDA(cudaFree(tmp));
  allocs_.pop_back();
  dev_bytes_ -= std::max<size_t>(size_t(rows * rb), 256), dmem_[dpool_][ditem_] -= std::max<size_t>(size_t(rows * rb), 256);
}

void Qwen4Model::draft_vocab_env() {
  // QWEN4_MTP_VOCAB: unset / "auto" the window while it covers the output, "none" always the whole vocabulary, a
  // number: always the first that many ids (and the special tokens)
  const char* e = getenv("QWEN4_MTP_VOCAB");
  const std::string v = e ? e : "";
  if (v.empty() || v == "auto") return;
  if (v == "none") {
    dv_win_ = 0;
    return;
  }
  char* end = nullptr;
  const long n = std::strtol(v.c_str(), &end, 10);
  if (*end) {
    log("qwen4: QWEN4_MTP_VOCAB=%s: files of token ids are no longer used; the draft vocabulary is chosen by the output",
        v.c_str());
    return;
  }
  Q27_CHECK(n >= 4096 && n <= M::kVocab - kDvLead && n % 128 == 0,
            "QWEN4_MTP_VOCAB: auto, none or a number of ids (a multiple of 128, 4096..247808)");
  dv_win_ = int(n), dv_fixed_ = true;
}

LinearGg Qwen4Model::dv_head() const {
  LinearGg h = lm_head_;
  h.lora = {};  // (the drafters were trained with the model's own head)
  if (!dv_full_) h.w -= gg_tiled_bytes(h.type, kDvLead, kD), h.out = kDvLead + dv_win_;
  return h;
}

void Qwen4Model::dv_full_lanes() {
  dv_full_ = false;
  each_lane([&](int, int, int) { dv_full_ = dv_full_ || dv_wants_full(); });
}

void Qwen4Model::dv_seen(const int32_t* t, int n) {
  if (!dv_win_) return;
  for (int i = 0; i < n; i++)
    ad_.out += kDvAlpha * ((t[i] >= dv_win_ && t[i] < M::kVocab - kDvLead ? 1.f : 0.f) - ad_.out);
  ad_.out = std::min(ad_.out, kDvCap);  // (back in the window after ~120 tokens inside it)
}

// Layer i's tensors blk.<i>.* (i = kLayers: the MTP block, a sparse attention layer with the MoE).
void Qwen4Model::load_layer(const SafeTensors& f, int i, Layer& L) {
  {
    const std::string b = "blk." + std::to_string(i) + ".";
    const bool attn = i == M::kLayers || M::is_attn(i);
    L.hc_attn_norm = load_f32(f, b + "hc_attn_norm.weight", kHD);
    L.hc_ffn_norm = load_f32(f, b + "hc_ffn_norm.weight", kHD);
    load_linear(f, b + "hc_attn_down_inject.weight", L.hc_attn_down, M::kHcDownPad);
    load_linear(f, b + "hc_attn_up.weight", L.hc_attn_up);
    load_linear(f, b + "hc_ffn_down_inject.weight", L.hc_ffn_down, M::kHcDownPad);
    load_linear(f, b + "hc_ffn_up.weight", L.hc_ffn_up);
    if (attn) {
      load_linear_cat(f, {b + "attn_q.weight", b + "attn_k.weight", b + "attn_v.weight"}, L.qkv);
      load_linear(f, b + "attn_output.weight", L.o);
      L.q_norm = load_f32(f, b + "attn_q_norm.weight", M::kHeadDim);
      L.k_norm = load_f32(f, b + "attn_k_norm.weight", M::kHeadDim);
      L.idx_q = load_bf16(f, b + "indexer.q_proj.weight", int64_t(M::kIdxHeads) * M::kIdxDim * kD);
      L.idx_k = load_bf16(f, b + "indexer.k_proj.weight", int64_t(M::kIdxDim) * kD);
      L.idx_q_norm = load_f32(f, b + "indexer.q_norm.weight", M::kIdxDim);
      L.idx_k_norm = load_f32(f, b + "indexer.k_norm.weight", M::kIdxDim);
      Q27_CHECK(f.info(b + "attn_q.weight").shape[0] == kQg && f.info(b + "attn_k.weight").shape[0] == kKv &&
                    L.qkv.out == kQkv && L.o.in == M::kHeads * M::kHeadDim,
                b + ": unexpected attention shapes");
    } else {
      load_linear_cat(f, {b + "attn_qkv_gate.weight", b + "ssm_beta_alpha.weight"}, L.qkvzba);
      load_linear(f, b + "ssm_out.weight", L.ssm_out);
      L.conv_w = load_f32(f, b + "ssm_conv1d.weight", int64_t(M::kConvDim) * M::kConvK);
      L.ssm_a = load_f32(f, b + "ssm_a", M::kVHeads);
      L.dt = load_f32(f, b + "ssm_dt.bias", M::kVHeads);
      L.ssm_norm = load_f32(f, b + "ssm_norm.weight", M::kVDim);
      Q27_CHECK(f.info(b + "attn_qkv_gate.weight").shape[0] == kQkvz && L.qkvzba.out == kGdnIn &&
                    L.ssm_out.in == M::kVHeads * M::kVDim,
                b + ": unexpected GDN shapes");
    }
    L.router = load_router(f, {b + "ffn_gate_inp.weight", b + "ffn_gate_inp_shexp.weight"});
    if (!load_experts(f, i, L)) {
      dtag(kPoolWeights, "routed experts");
      load_linear(f, b + "ffn_gate_exps.weight", L.gate_e);
      load_linear(f, b + "ffn_up_exps.weight", L.up_e);
      load_linear(f, b + "ffn_down_exps.weight", L.down_e);
      dtag(kPoolWeights, "main model");
    }
    load_linear_cat(f, {b + "ffn_gate_shexp.weight", b + "ffn_up_shexp.weight"}, L.sh_gu);
    load_linear(f, b + "ffn_down_shexp.weight", L.sh_down);
    Q27_CHECK(L.gate_e.out == M::kExperts * M::kExpertInter && L.down_e.out == M::kExperts * kD &&
                  L.down_e.in == M::kExpertInter && L.sh_gu.out == 2 * M::kSharedInter,
              b + ": unexpected MoE shapes");
    if (i == M::kPleLayer) {
      L.ple_key = load_bf16(f, b + "ple_key.weight", int64_t(kHD) * kD);
      L.ple_value = load_bf16(f, b + "ple_value.weight", int64_t(kD) * kD);
      L.ple_nk = load_f32(f, b + "ple_norm_key.weight", kHD);
      L.ple_nq = load_f32(f, b + "ple_norm_query.weight", kHD);
      L.ple_nc = load_f32(f, b + "ple_norm_conv.weight", kHD);
      L.ple_conv = load_f32(f, b + "ple_conv1d.weight", int64_t(kHD) * M::kPleConvK);
    }
  }
}

}  // namespace q27
