#include "draft.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <fstream>

#include "common.h"
#include "fs.h"
#include "prefetch.h"

namespace q27 {

using namespace ddims;

// Rows of the attention buffers (q, kb, vb, partials) for B block rows: a block runs on the kernel of the next size
// (8 or 16), whose rows past it are read (a batched step's last lane: up to 7 rows past the step's).
static int attn_rows(int B) { return std::max(B + kBlock, kMaxBlock); }

void Draft::tensor(const std::string& name, const bf16** dst, int64_t rows, int64_t cols) {
  const auto& info = ckpt_->info(name);
  Q27_CHECK(info.dtype == "BF16", name + ": expected BF16");
  if (rows >= 0) Q27_CHECK(info.shape.size() >= 1 && info.shape[0] == rows, name + ": unexpected shape");
  if (cols >= 0) Q27_CHECK(info.shape.size() == 2 && info.shape[1] == cols, name + ": unexpected shape");
  plain_.push_back({name, wpool_.add("draft " + name, size_t(info.nbytes)), reinterpret_cast<const void**>(dst)});
}

void Draft::linear(DLinear& l, const std::vector<std::string>& parts, int K, bool keep_bf16) {
  // A layer already NVFP4 in the checkpoint (Glimmer's drafter) keeps its values: packed rows, block scales
  // swizzled, the tensor's global scale as every row's scale.
  const bool nvfp4 = ckpt_->info(parts[0]).dtype == "U8";
  Q27_CHECK(!nvfp4 || (!keep_bf16 && quant_ == DraftQuant::kFp4), parts[0] + ": an NVFP4 layer needs Q27_DRAFT_QUANT fp4");
  const DraftQuant q = keep_bf16 ? DraftQuant::kBf16 : quant_;
  int N = 0;
  for (auto& p : parts) {
    const auto& info = ckpt_->info(p);
    Q27_CHECK(info.dtype == (nvfp4 ? "U8" : "BF16") && info.shape.size() == 2 && info.shape[1] * (nvfp4 ? 2 : 1) == K,
              p + ": unexpected tensor");
    Q27_CHECK(!nvfp4 || N % 128 == 0, p + ": NVFP4 parts must start at a multiple of 128 rows");
    N += int(info.shape[0]);
  }
  Q27_CHECK(N % 128 == 0 && K % 64 == 0, parts[0] + ": shape not supported by the skinny GEMMs");
  l.N = N, l.K = K;
  const std::string what = "draft " + parts[0];
  size_t w_off = 0, sf_off = 0, scale_off = 0;
  if (q == DraftQuant::kBf16) {
    w_off = wpool_.add(what, size_t(N) * K * 2);
  } else if (q == DraftQuant::kFp8) {
    w_off = wpool_.add(what, size_t(N) * K);
    scale_off = wpool_.add(what + " scales", size_t(N) * 4);
  } else {
    w_off = wpool_.add(what, size_t(N) * K / 2);
    sf_off = wpool_.add(what + " block scales", size_t(sf_bytes(N, K / 16)));
    scale_off = wpool_.add(what + " scales", size_t(N) * 4);
  }
  int row0 = 0;
  for (auto& p : parts) {
    lin_.push_back({p, &l, row0, w_off, sf_off, scale_off, nvfp4});
    row0 += int(ckpt_->info(p).shape[0]);
  }
  // The format of a kept-BF16 layer is recorded through its (absent) scales.
  if (keep_bf16) lin_.back().scale_off = size_t(-1);
}

Draft::Draft(const std::string& dir, Pool& weights, Pool& act, Pool& host, int max_ctx_rows, int lanes, bool own_ring)
    : wpool_(weights), apool_(act), hpool_(host), own_ring_(own_ring), lanes_(lanes) {
  Q27_CHECK(lanes >= 1 && lanes <= kMaxLanes, "draft: 1..16 lanes");
  ckpt_ = std::make_unique<SafeTensors>(dir);
  const Json& cfg = ckpt_->config();
  const Json& dc = cfg["dflash_config"];
  kind_ = dc.has("selected_prefix_code_bridge") ? DraftKind::kDSpine : DraftKind::kDFlash2;
  Q27_CHECK(cfg["hidden_size"].as_int() == kHidden && cfg["num_hidden_layers"].as_int() == kLayers &&
                cfg["num_attention_heads"].as_int() == kHeads && cfg["num_key_value_heads"].as_int() == kKvHeads &&
                cfg["head_dim"].as_int() == kHeadDim && cfg["intermediate_size"].as_int() == kInter &&
                dc["mask_token_id"].as_int() == kMaskId,
            "draft config.json does not match the draft dimensions this runtime is built for");
  if (!dspine()) {
    const int block = int(dc["block_size"].as_int());  // (a causal block's first rows do not see the rest: a longer one's are used)
    Q27_CHECK(cfg["sliding_window"].as_int() == kWindow && (block == kBlock || (kCausal && block > kBlock)) &&
                  dc["selector_top_k"].as_int() >= kSelK && dc["selector_rank"].as_int() == kSelRank &&
                  dc["conv_kernel_size"].as_int() == kTaps && dc["conv_group_size"].as_int() == kHidden / kGroups,
              "draft config.json does not match the DFlash2 dimensions this runtime is built for");
    Q27_CHECK(!cfg.has("is_causal") || cfg["is_causal"].b == kCausal, "draft config.json: unexpected is_causal");
    const Json& rope = cfg.has("rope_theta") ? cfg : cfg["rope_parameters"];
    Q27_CHECK(!rope.has("rope_theta") || float(rope["rope_theta"].as_num()) == kRopeTheta, "draft config.json: another rope_theta");
    Q27_CHECK(!cfg.has("rms_norm_eps") || float(cfg["rms_norm_eps"].as_num()) == kEps, "draft config.json: another rms_norm_eps");
    Q27_CHECK(!cfg.has("no_rope_layers") || cfg["no_rope_layers"].arr.empty(), "draft config.json: layers without rotary positions");
    std::copy(kCtxLayers, kCtxLayers + kCtxFeatures, ctx_layers_);
  } else {
    const Json& br = dc["selected_prefix_code_bridge"];
    const Json& rf = dc["selected_prefix_last_write_refine"];
    Q27_CHECK(cfg["sliding_window"].as_int() == kDSpineWindow && cfg["block_size"].as_int() == kMaxBlock &&
                  br["code_size"].as_int() == kCode && br["rank"].as_int() == kBridgeRank &&
                  rf["head_topk"].as_int() == kSelK && dc["draft_block_causal"].b &&
                  !dc["selected_prefix_terminal"].b && dc["selected_prefix_feature_layers"][kLayers - 1].as_int() == kLayers,
              "draft config.json does not match the DSpine dimensions this runtime is built for");
    std::copy(kDSpineCtxLayers, kDSpineCtxLayers + kCtxFeatures, ctx_layers_);
    // Served block (Q27_DRAFT_BLOCK, 2..16; trained 16) and window (Q27_DRAFT_WINDOW, <= 8192, trained 8192). The
    // window defaults to DFlash2's 2,048: at a 32K context the trained 8,192 accepted no more and its ring (160 MiB
    // per sequence instead of 40) made the steps 0.2-0.3 ms longer.
    block_ = kMaxBlock, window_ = kWindow;
    if (const char* e = getenv("Q27_DRAFT_BLOCK"); e && *e) block_ = atoi(e);
    Q27_CHECK(block_ >= 2 && block_ <= kMaxBlock, "Q27_DRAFT_BLOCK must be 2..16");
    if (const char* e = getenv("Q27_DRAFT_WINDOW"); e && *e) window_ = atoi(e);
    Q27_CHECK(window_ >= 256 && window_ <= kDSpineWindow, "Q27_DRAFT_WINDOW must be 256..8192");
  }
  for (int i = 0; i < kCtxFeatures; i++)
    Q27_CHECK(dc["target_layer_ids"][i].as_int() == ctx_layers_[i], "unexpected draft target_layer_ids");
  max_ctx_rows_ = std::max({max_ctx_rows, block_, batch_row_budget(lanes)});
  if (const char* e = getenv("Q27_DRAFT_QUANT")) {
    if (!strcmp(e, "bf16"))
      quant_ = DraftQuant::kBf16;
    else if (!strcmp(e, "fp8"))
      quant_ = DraftQuant::kFp8;
    else if (!strcmp(e, "fp4"))
      quant_ = DraftQuant::kFp4;
    else
      fail(std::string("Q27_DRAFT_QUANT must be bf16, fp8 or fp4 (got ") + e + ")");
  }
  log("draft: %s, block %d, window %d, linear layers %s", dspine() ? "DSpine" : "DFlash2", block_, window_,
      quant_ == DraftQuant::kBf16 ? "bf16" : quant_ == DraftQuant::kFp8 ? "fp8" : "nvfp4");

  layers_.resize(kLayers);
  for (int i = 0; i < kLayers; i++) {
    auto& L = layers_[i];
    const std::string p = "layers." + std::to_string(i);
    tensor(p + ".input_layernorm.weight", &L.in_norm, kHidden);
    tensor(p + ".post_attention_layernorm.weight", &L.post_norm, kHidden);
    if (!dspine()) {
      tensor(p + ".attention_conv.base_kernel", &L.attn_base, 2);
      tensor(p + ".mlp_conv.base_kernel", &L.mlp_base, 2);
    }
    tensor(p + ".self_attn.q_norm.weight", &L.q_norm, kHeadDim);
    tensor(p + ".self_attn.k_norm.weight", &L.k_norm, kHeadDim);
    if (!dspine()) {
      linear(L.attn_kproj, {p + ".attention_conv.kernel_projection.weight"}, kHidden);
      linear(L.mlp_kproj, {p + ".mlp_conv.kernel_projection.weight"}, kHidden);
    }
    linear(L.qkv, {p + ".self_attn.q_proj.weight", p + ".self_attn.k_proj.weight", p + ".self_attn.v_proj.weight"},
           kHidden);
    linear(L.o, {p + ".self_attn.o_proj.weight"}, kHeads * kHeadDim);
    linear(L.gate_up, {p + ".mlp.gate_proj.weight", p + ".mlp.up_proj.weight"}, kHidden);
    linear(L.down, {p + ".mlp.down_proj.weight"}, kInter);
  }
  linear(fc_, {"fc.weight"}, kCtxFeatures * kHidden);
  tensor("hidden_norm.weight", &hidden_norm_, kHidden);
  tensor("norm.weight", &norm_, kHidden);
  if (!dspine()) {
    linear(hproj_, {"candidate_selector.hidden_projection.weight"}, kHidden, true);
    tensor("candidate_selector.predecessor_codebook", &pred_cb_, -1, kSelRank);
    tensor("candidate_selector.successor_codebook", &succ_cb_, -1, kSelRank);
  } else {
    const std::string b = "selected_prefix_bridge.";
    tensor(b + "early_read_weights", &early_read_, kLayers - 1);
    tensor(b + "read_weight", &last_read_, kCode, kHidden);
    tensor(b + "feature_write_weights", &write_w_, kLayers);
    tensor(b + "gate.bias", &gate_b_, kBridgeRank);
    linear(packed_, {b + "gate.weight", b + "predecessor_gate.weight", b + "prev.weight"}, kCode, true);
    const auto& cb = ckpt_->info(b + "codebook");
    Q27_CHECK(cb.dtype == "BF16" && cb.shape.size() == 2 && cb.shape[0] == dims::kVocab && cb.shape[1] == kCode,
              "draft codebook: unexpected tensor");
    codebook_off_ = hpool_.add("draft codebook", size_t(cb.nbytes));
  }

  if (const std::string vf = env_path(kVocabEnv); !vf.empty()) {
    std::ifstream in(fs_path(vf));
    Q27_CHECK(in.good(), std::string("cannot read the draft vocabulary ") + vf);
    for (int64_t id; in >> id;) {
      Q27_CHECK(id >= 0 && id < dims::kVocab, "draft vocabulary: id out of range");
      vocab_.push_back(int32_t(id));
    }
    std::sort(vocab_.begin(), vocab_.end());
    vocab_.erase(std::unique(vocab_.begin(), vocab_.end()), vocab_.end());
    Q27_CHECK(!vocab_.empty() && vocab_.size() % 128 == 0, "draft vocabulary: the id count must be a multiple of 128");
    const int n = int(vocab_.size());
    vocab_ids_off_ = wpool_.add("draft vocabulary ids", size_t(n) * 4);
    vocab_w_off_ = wpool_.add("draft vocabulary head", size_t(n) * kHidden / 2);
    vocab_sf_off_ = wpool_.add("draft vocabulary head scales", size_t(sf_bytes(n, kHidden / 16)));
    log("draft vocabulary: %d ids (%s)", n, vf.c_str());
    if (dspine()) tsv_off_ = wpool_.add("draft sender table", size_t(n) * 2 * kBridgeRank * 2);
  }

  const int R = max_ctx_rows_;
  const int B = std::max(block_, batch_row_budget(lanes));  // block rows of a (batched) step
  auto f32 = [&](const char* what, int64_t n) { return act.add(std::string("draft ") + what, size_t(n) * 4); };
  auto b16 = [&](const char* what, int64_t n) { return act.add(std::string("draft ") + what, size_t(n) * 2); };
  const int BQ = attn_rows(B);
  off_.x = f32("x", B * kHidden);
  off_.h = f32("h", B * kHidden);
  off_.act_q = act.add("draft GEMM input", size_t(B) * kMaxK * 2);
  off_.act_sf = act.add("draft GEMM input scales", size_t(sf_bytes(B, kMaxK / 16)));
  off_.act_scale = f32("GEMM input row scales", B);
  off_.qkv = f32("qkv", B * kQkv);
  off_.q = f32("q", BQ * kHeads * kHeadDim);
  off_.kb = f32("kb", BQ * kKvHeads * kHeadDim);
  off_.vb = f32("vb", BQ * kKvHeads * kHeadDim);
  off_.part = f32("attention partials", int64_t(draft_attention_part_floats(BQ)));
  off_.o32 = f32("attention out", B * kHeads * kHeadDim);
  off_.y = f32("y", B * kHidden);
  off_.gu = f32("gate_up", B * 2 * kInter);
  ring_bytes_ = size_t(window_ + kRingPad) * kKvHeads * kHeadDim * 2;  // (kRingPad: a dropped step's rows)
  if (own_ring_) {
    off_.ring_k = act.add("draft ring K", ring_bytes_ * kLayers);
    off_.ring_v = act.add("draft ring V", ring_bytes_ * kLayers);
  }
  off_.ctx = f32("ctx", int64_t(R) * kHidden);
  off_.ctxb = b16("ctx bf16", int64_t(R) * kHidden);
  off_.kv = f32("ctx kv", int64_t(R) * 2 * kKvHeads * kHeadDim);
  // Candidates: a batched step computes them on every block row (lane z: the rows after its first), one block on its
  // drafted rows.
  const int ND = block_ - 1;
  const int SR = lanes > 1 ? std::max(B, ND) : ND;
  off_.cand_v = f32("candidates", SR * kSelK);
  off_.cand_i = act.add("draft candidate ids", SR * kSelK * 4);
  off_.choice_q = f32("choice q", kMaxDraft * kSelK);
  off_.choice_path = act.add("draft choice path", kMaxDraft * 4);
  off_.choice_src = act.add("draft choice source", 4);
  const int NP = std::max(lanes > 1 ? B : 0, ND);  // drafted positions of a (batched) step, at most
  off_.lattice = f32("lattice", int64_t(NP) * kSelK * kSelK);
  off_.sel_cnt = act.add("draft selector counter", lanes * 4);
  off_.src_lanes = act.add("draft choice source of the lanes", kMaxLanes * 4);
  if (!dspine()) {
    off_.hb = b16("hb", B * kHidden);
    off_.coef = f32("coef", B * kCoef);
    off_.hp = f32("selector hidden", SR * kSelRank);
  } else {
    const int E = NP * kSelK;  // refinement rows (position, sender)
    off_.code = f32("bridge read", B * kCode);
    off_.codeb = b16("bridge codes", B * kCode);
    off_.pk = f32("bridge projections", B * 3 * kBridgeRank);
    off_.msg = b16("bridge messages", B * kBridgeRank);
    off_.delta = f32("bridge writes", B * kHidden);
    off_.raw = f32("last layer output", B * kHidden);
    off_.rms = f32("last layer rms", B);
    off_.cand_c = act.add("draft candidate head rows", size_t(SR) * kSelK * 4);
    off_.sid = act.add("refinement senders", size_t(E) * 4);
    off_.ecode = b16("refinement codes", int64_t(E) * kCode);
    off_.egv = f32("refinement gates", int64_t(E) * 2 * kBridgeRank);
    off_.emsg = b16("refinement messages", int64_t(E) * kBridgeRank);
    off_.refined = f32("refinement writes", int64_t(E) * kHidden);
  }
}

void Draft::bind() {
  for (auto& j : plain_) *j.dst = wpool_.at<void>(j.offset);
  for (auto& j : lin_) {
    j.dst->w = wpool_.at<void>(j.w_off);
    const bool bf = j.scale_off == size_t(-1) || quant_ == DraftQuant::kBf16;
    j.dst->scale = bf ? nullptr : wpool_.at<float>(j.scale_off);
    j.dst->sf = !bf && quant_ == DraftQuant::kFp4 ? wpool_.at<uint8_t>(j.sf_off) : nullptr;
  }
  x_ = apool_.at<float>(off_.x), h_ = apool_.at<float>(off_.h);
  act_q_ = apool_.at<void>(off_.act_q), act_sf_ = apool_.at<uint8_t>(off_.act_sf);
  act_scale_ = apool_.at<float>(off_.act_scale);
  qkv_ = apool_.at<float>(off_.qkv), q_ = apool_.at<float>(off_.q), kb_ = apool_.at<float>(off_.kb);
  vb_ = apool_.at<float>(off_.vb), part_ = apool_.at<float>(off_.part), o32_ = apool_.at<float>(off_.o32);
  y_ = apool_.at<float>(off_.y), gu_ = apool_.at<float>(off_.gu);
  if (own_ring_) ring_k_ = apool_.at<bf16>(off_.ring_k), ring_v_ = apool_.at<bf16>(off_.ring_v);
  ctx_ = apool_.at<float>(off_.ctx), ctxb_ = apool_.at<bf16>(off_.ctxb), kv_ = apool_.at<float>(off_.kv);
  cand_v_ = apool_.at<float>(off_.cand_v), cand_i_ = apool_.at<int32_t>(off_.cand_i);
  if (!dspine()) {
    hb_ = apool_.at<bf16>(off_.hb), coef_ = apool_.at<float>(off_.coef), hp_ = apool_.at<float>(off_.hp);
  } else {
    code_ = apool_.at<float>(off_.code), codeb_ = apool_.at<bf16>(off_.codeb), pk_ = apool_.at<float>(off_.pk);
    msg_ = apool_.at<bf16>(off_.msg), delta_ = apool_.at<float>(off_.delta), raw_ = apool_.at<float>(off_.raw);
    rms_ = apool_.at<float>(off_.rms), cand_c_ = apool_.at<int32_t>(off_.cand_c), sid_ = apool_.at<int32_t>(off_.sid);
    ecode_ = apool_.at<bf16>(off_.ecode), egv_ = apool_.at<float>(off_.egv), emsg_ = apool_.at<bf16>(off_.emsg);
    refined_ = apool_.at<float>(off_.refined);
    codebook_ = hpool_.at<bf16>(codebook_off_);
    if (!vocab_.empty()) tsv_ = wpool_.at<bf16>(tsv_off_);
  }
  lattice_ = apool_.at<float>(off_.lattice);
  choice.cand = cand_i_;
  choice.q = apool_.at<float>(off_.choice_q);
  choice.path = apool_.at<int32_t>(off_.choice_path);
  choice.src = apool_.at<int32_t>(off_.choice_src);
  sel_cnt_ = apool_.at<int32_t>(off_.sel_cnt);
  Q27_CUDA(cudaMemset(sel_cnt_, 0, size_t(lanes_) * 4));
  src_lanes_ = apool_.at<int32_t>(off_.src_lanes);
  if (!vocab_.empty()) {
    vocab_ids_ = wpool_.at<int32_t>(vocab_ids_off_);
    vocab_w_ = wpool_.at<uint8_t>(vocab_w_off_);
    vocab_sf_ = wpool_.at<uint8_t>(vocab_sf_off_);
  }
  const int B = std::max(block_, batch_row_budget(lanes_));
  Q27_CUDA(cudaMemset(act_sf_, 0, size_t(sf_bytes(B, kMaxK / 16))));
  // (attention of a block shorter than its kernel's rows reads the rows past it: finite values, see draft_attention)
  Q27_CUDA(cudaMemset(q_, 0, size_t(attn_rows(B)) * kHeads * kHeadDim * 4));
  Q27_CUDA(cudaMemset(kb_, 0, size_t(attn_rows(B)) * kKvHeads * kHeadDim * 4));
  Q27_CUDA(cudaMemset(vb_, 0, size_t(attn_rows(B)) * kKvHeads * kHeadDim * 4));
}

void Draft::load(cudaStream_t s) {
  auto t0 = std::chrono::steady_clock::now();
  constexpr int64_t kChunk = Prefetcher::kSlotBytes;
  // Every tensor in slot-sized chunks, read ahead by several threads (prefetch.h), in the order uploaded below.
  std::vector<Prefetcher::Read> plan;
  auto plan_tensor = [&](const std::string& name) {
    const int64_t n = ckpt_->info(name).nbytes;
    for (int64_t off = 0; off < n; off += kChunk) plan.push_back({ckpt_.get(), name, off, std::min(kChunk, n - off), nullptr});
  };
  for (auto& j : plain_) plan_tensor(j.name);
  for (auto& j : lin_) {
    plan_tensor(j.name);
    if (j.nvfp4) plan_tensor(j.name + "_scale");
  }
  Prefetcher pf(std::move(plan));
  size_t ri = 0, total = 0;
  // Streams one tensor into device memory at dst through the prefetcher's pinned slots.
  auto upload = [&](const std::string& name, char* dst) {
    const auto& info = ckpt_->info(name);
    total += size_t(info.nbytes);
    for (int64_t off = 0; off < info.nbytes; off += kChunk) {
      void* buf = pf.get(ri, name, off);
      Q27_CUDA(cudaMemcpyAsync(dst + off, buf, size_t(std::min(kChunk, info.nbytes - off)), cudaMemcpyHostToDevice, s));
      pf.release(ri++, s);
    }
  };
  for (auto& j : plain_) upload(j.name, wpool_.at<char>(j.offset));
  if (dspine()) {  // the codebook: straight into pinned host memory
    const std::string cb = "selected_prefix_bridge.codebook";
    ckpt_->read(cb, hpool_.at<char>(codebook_off_));
    total += size_t(ckpt_->info(cb).nbytes);
  }
  // Linear layers: BF16 straight into place; quantized ones through a temporary BF16 copy.
  size_t tmp_bytes = 0;
  for (auto& j : lin_) tmp_bytes = std::max(tmp_bytes, size_t(ckpt_->info(j.name).nbytes));
  bf16* tmp = nullptr;
  if (quant_ != DraftQuant::kBf16) Q27_CUDA(cudaMalloc(&tmp, tmp_bytes));
  for (auto& j : lin_) {
    const auto& info = ckpt_->info(j.name);
    const int n = int(info.shape[0]);
    if (j.nvfp4) {
      const int K = j.dst->K;
      upload(j.name, static_cast<char*>(const_cast<void*>(j.dst->w)) + size_t(j.row0) * K / 2);
      upload(j.name + "_scale", reinterpret_cast<char*>(tmp));
      swizzle_sf(reinterpret_cast<const uint8_t*>(tmp), n, K / 16,
                 const_cast<uint8_t*>(j.dst->sf) + sf_offset(j.row0, 0, K / 16), s);
      float g = 0.f;
      Q27_CHECK(ckpt_->info(j.name + "_scale_2").nbytes == 4, j.name + "_scale_2: expected one float");
      ckpt_->read(j.name + "_scale_2", &g);
      const std::vector<float> rows(size_t(n), g);
      Q27_CUDA(cudaMemcpyAsync(const_cast<float*>(j.dst->scale) + j.row0, rows.data(), size_t(n) * 4,
                               cudaMemcpyHostToDevice, s));
      Q27_CUDA(cudaStreamSynchronize(s));  // (tmp and rows)
      continue;
    }
    if (!j.dst->scale) {  // BF16
      upload(j.name, static_cast<char*>(const_cast<void*>(j.dst->w)) + size_t(j.row0) * j.dst->K * 2);
      continue;
    }
    upload(j.name, reinterpret_cast<char*>(tmp));
    draft_quant_weight(tmp, n, j.dst->K, quant_, *j.dst, j.row0, s);
    Q27_CUDA(cudaStreamSynchronize(s));  // tmp is reused by the next tensor
  }
  Q27_CUDA(cudaStreamSynchronize(s));
  if (tmp) Q27_CUDA(cudaFree(tmp));
  double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  log("loaded the draft (%.2f GB) in %.1f s", total / 1e9, sec);
}

void Draft::build_vocab_head(const uint8_t* lm_w, const uint8_t* lm_sf, cudaStream_t s) {
  if (vocab_.empty()) return;
  const int n = int(vocab_.size());
  Q27_CUDA(cudaMemcpyAsync(vocab_ids_, vocab_.data(), size_t(n) * 4, cudaMemcpyHostToDevice, s));
  Q27_CUDA(cudaMemsetAsync(vocab_sf_, 0, size_t(sf_bytes(n, kHidden / 16)), s));
  draft_gather_head(lm_w, lm_sf, vocab_ids_, n, kHidden, vocab_w_, vocab_sf_, s);
  Q27_CUDA(cudaStreamSynchronize(s));
  if (!tsv_) return;
  // DSpine's sender table: the codebook rows of the vocabulary in chunks (UVA), times G_p | A, rounded to BF16.
  constexpr int kRows = 8192;
  bf16 *codes = nullptr, *gv16 = nullptr;
  float* gv = nullptr;
  Q27_CUDA(cudaMalloc(&codes, size_t(kRows) * kCode * 2));
  Q27_CUDA(cudaMalloc(&gv, size_t(kRows) * 2 * kBridgeRank * 4));
  const bf16* gv_w = static_cast<const bf16*>(packed_.w) + size_t(kBridgeRank) * kCode;  // G_p | A
  for (int c = 0; c < n; c += kRows) {
    const int m = std::min(kRows, n - c);
    dspine_gather_codes(codebook_, vocab_ids_ + c, m, codes, s);
    gemm_bf16(m, 2 * kBridgeRank, kCode, codes, gv_w, 1.f, nullptr, 0.f, gv, s);
    draft_round_bf16(gv, int64_t(m) * 2 * kBridgeRank, tsv_ + size_t(c) * 2 * kBridgeRank, s);
  }
  Q27_CUDA(cudaStreamSynchronize(s));
  Q27_CUDA(cudaFree(codes));
  Q27_CUDA(cudaFree(gv));
  (void)gv16;
}

std::vector<float> Draft::norm_weight() const {
  std::vector<bf16> w(static_cast<size_t>(kHidden));
  ckpt_->read("norm.weight", w.data());
  std::vector<float> f;
  for (const bf16& x : w) f.push_back(__bfloat162float(x));
  return f;
}

void Draft::reset(cudaStream_t s) {
  // The ring only ever serves positions that were written; nothing to clear but the selector counters.
  Q27_CUDA(cudaMemsetAsync(sel_cnt_, 0, size_t(lanes_) * 4, s));
}

ActOut Draft::act() const { return ActOut{int(quant_), act_q_, act_sf_, act_scale_}; }

// GEMM on the activation in act() (M <= 8 rows; a batched step 8 per lane).
void Draft::gemm(int M, const DLinear& l, float* d, void* ws, size_t ws_bytes, cudaStream_t s) const {
  if (!l.scale) {
    skinny_bf16(M, l.N, l.K, static_cast<const bf16*>(act_q_), static_cast<const bf16*>(l.w), 1.f, nullptr, 0.f, d,
                ws, ws_bytes, s);
  } else if (quant_ == DraftQuant::kFp8) {
    skinny_fp8_scaled(M, l.N, l.K, static_cast<const uint8_t*>(act_q_), act_scale_, static_cast<const uint8_t*>(l.w),
                      l.scale, d, ws, ws_bytes, s);
  } else {
    skinny_fp4_scaled(M, l.N, l.K, static_cast<const uint8_t*>(act_q_), act_sf_, act_scale_,
                      static_cast<const uint8_t*>(l.w), l.sf, l.scale, d, ws, ws_bytes, s);
  }
}

namespace {
// Rows r0 .. r0 + n of a layer as a layer of its own (r0 a multiple of 128).
DLinear rows_of(const DLinear& l, DraftQuant q, int r0, int n) {
  DLinear r = l;
  r.N = n;
  if (!l.scale) {
    r.w = static_cast<const bf16*>(l.w) + size_t(r0) * l.K;
    return r;
  }
  r.scale = l.scale + r0;
  if (q == DraftQuant::kFp8) {
    r.w = static_cast<const uint8_t*>(l.w) + size_t(r0) * l.K;
  } else {
    r.w = static_cast<const uint8_t*>(l.w) + size_t(r0) * l.K / 2;
    r.sf = l.sf + sf_bytes(r0, l.K / 16);
  }
  return r;
}
}  // namespace

void Draft::use_gg_head(const LinearGg& head) {
  Q27_CHECK(vocab_.empty() && !dspine() && head.out >= kHeadRows && head.in == kHidden,
            "the drafter takes a GGUF head of the whole vocabulary only");
  gg_head_ = head;
  gg_head_.out = kHeadRows;  // (tiles of 16 rows: the first ones are a matrix of their own)
}

// logits [T][V] of the target's head (with a draft vocabulary its rows only) for the drafter's output rows h.
void Draft::head(const float* h, int T, const uint8_t* lm_w, const uint8_t* lm_sf, float lm_in_scale, float lm_alpha,
                 uint8_t* aq, uint8_t* asf, float* logits, void* ws, size_t ws_bytes, cudaStream_t s) const {
  if (gg_head_.w) {
    int8_t* q = reinterpret_cast<int8_t*>(aq);
    float2* ds = reinterpret_cast<float2*>(asf);
    quant_q8_1(h, kHidden, T, kHidden, q, ds, s);
    skinny_gg(gg_head_.type, T, gg_head_.out, gg_head_.in, q, ds, gg_head_.w, nullptr, 0.f, logits, ws, ws_bytes, s);
    return;
  }
  const bool voc = !vocab_.empty();
  quant_fp4(h, T, kHidden, lm_in_scale, aq, asf, s);
  skinny_fp4(T, voc ? int(vocab_.size()) : kHeadRows, kHidden, aq, asf, voc ? vocab_w_ : lm_w, voc ? vocab_sf_ : lm_sf,
             AlphaSegments::one(lm_alpha), nullptr, 0.f, logits, ws, ws_bytes, s);
}

void Draft::use_basis(const std::string& file) {
  Q27_CHECK(vocab_.empty() && !dspine(), "a draft basis takes DFlash 2 without a draft vocabulary");
  std::ifstream in(fs_path(file), std::ios::binary);
  int32_t head[4] = {};
  in.read(reinterpret_cast<char*>(head), sizeof head);
  Q27_CHECK(in.good() && head[0] == 0x42444a51 && head[1] == 1, "not a draft basis file: " + file);  // "QJDB"
  Q27_CHECK(head[2] >= 128 && head[2] <= 2048 && head[2] % 128 == 0 && head[3] == kHidden,
            "draft basis: unexpected rank or hidden size: " + file);
  const int R = head[2];
  basis_file_.resize(size_t(R) * kHidden + size_t(R) * 4);
  in.read(reinterpret_cast<char*>(basis_file_.data()), std::streamsize(basis_file_.size()));
  Q27_CHECK(in.good(), "draft basis: truncated file: " + file);
  basis_rank_ = R;
  basis_off_ = wpool_.add("draft basis", size_t(R) * kHidden * 2);
  basis_w_off_ = wpool_.add("draft projected head", size_t(kHeadRows) * R / 2);
  basis_sf_off_ = wpool_.add("draft projected head scales", size_t(sf_bytes(kHeadRows, R / 16)));
  basis_h_off_ = apool_.add("draft projected rows", size_t(std::max(block_, batch_row_budget(lanes_))) * R * 4);
  log("draft candidates: through %d of %d directions (%s)", R, kHidden, file.c_str());
}

void Draft::basis_rows(const bf16* w, int r0, int n, float* scratch, cudaStream_t s) {
  const int R = basis_rank_;
  bf16* basis = wpool_.at<bf16>(basis_off_);
  if (!basis_file_.empty()) {
    std::vector<bf16> b(size_t(R) * kHidden);
    const float* scale = reinterpret_cast<const float*>(basis_file_.data() + size_t(R) * kHidden);
    for (int r = 0; r < R; r++)
      for (int k = 0; k < kHidden; k++)
        b[size_t(r) * kHidden + k] = __float2bfloat16(float(basis_file_[size_t(r) * kHidden + k]) * scale[r]);
    Q27_CUDA(cudaMemcpyAsync(basis, b.data(), b.size() * 2, cudaMemcpyHostToDevice, s));
    Q27_CUDA(cudaMemsetAsync(wpool_.at<uint8_t>(basis_sf_off_), 0, size_t(sf_bytes(kHeadRows, R / 16)), s));
    Q27_CUDA(cudaStreamSynchronize(s));
    basis_file_ = {};
  }
  Q27_CHECK(r0 % 128 == 0, "draft basis: slices start at a multiple of 128 rows");
  n = std::min(n, kHeadRows - r0);
  if (n <= 0) return;
  gemm_bf16(n, R, kHidden, w, basis, 1.f, nullptr, 0.f, scratch, s);
  bf16* p = reinterpret_cast<bf16*>(scratch + int64_t(n) * R);  // (the same values in BF16, behind them)
  draft_round_bf16(scratch, int64_t(n) * R, p, s);
  if (r0 == 0) {  // one global scale: the block scales' range has room for rows larger than the first slice's
    unsigned m = 0, *dm = reinterpret_cast<unsigned*>(sel_cnt_);
    Q27_CUDA(cudaMemsetAsync(dm, 0, 4, s));
    amax_bf16(p, int64_t(n) * R, dm, s);
    Q27_CUDA(cudaMemcpyAsync(&m, dm, 4, cudaMemcpyDeviceToHost, s));
    Q27_CUDA(cudaMemsetAsync(dm, 0, 4, s));
    Q27_CUDA(cudaStreamSynchronize(s));
    float a;
    std::memcpy(&a, &m, 4);
    basis_global_ = 4.f * a / 2688.f;
    Q27_CHECK(basis_global_ > 0.f, "draft basis: the projected head is zero");
  }
  quant_fp4_weight(p, n, R, basis_global_, wpool_.at<uint8_t>(basis_w_off_) + int64_t(r0) * R / 2,
                   wpool_.at<uint8_t>(basis_sf_off_) + sf_bytes(r0, R / 16), s);
  Q27_CUDA(cudaStreamSynchronize(s));
}

void Draft::basis_head(const uint8_t* w, const uint8_t* sf, float global) {
  basis_lm_w_ = w, basis_lm_sf_ = sf, basis_alpha_ = global;
}

void Draft::candidates(const float* h, const bf16* hb, int T, const uint8_t* lm_w, const uint8_t* lm_sf, float lm_in_scale,
                       float lm_alpha, uint8_t* aq, uint8_t* asf, float* logits, void* ws, size_t ws_bytes,
                       cudaStream_t s) const {
  if (candidates_fn_) return candidates_fn_(h, T, cand_v_, cand_i_, s);
  if (has_basis()) {
    const int R = basis_rank_;
    float* p = apool_.at<float>(basis_h_off_);
    skinny_bf16(T, R, kHidden, hb, wpool_.at<bf16>(basis_off_), 1.f, nullptr, 0.f, p, ws, ws_bytes, s);
    quant_fp4(p, T, R, lm_in_scale, aq, asf, s);
    skinny_fp4(T, kHeadRows, R, aq, asf, wpool_.at<uint8_t>(basis_w_off_), wpool_.at<uint8_t>(basis_sf_off_),
               AlphaSegments::one(1.f), nullptr, 0.f, logits, ws, ws_bytes, s);
    draft_head_rescore(logits, T, kHeadRows, h, basis_lm_w_, basis_lm_sf_, basis_alpha_, cand_v_, cand_i_, s);
    return;
  }
  head(h, T, lm_w, lm_sf, lm_in_scale, lm_alpha, aq, asf, logits, ws, ws_bytes, s);
  topk_rows(logits, T, vocab_.empty() ? kHeadRows : int(vocab_.size()), kSelK, cand_v_, cand_i_, s,
            vocab_.empty() ? nullptr : vocab_ids_);
}

void Draft::propose(const int32_t* block_ids, const int32_t* pos, const bf16* embed, const uint8_t* lm_w,
                    const uint8_t* lm_sf, float lm_in_scale, float lm_alpha, const SpecSampling& smp,
                    const uint64_t* rng, int32_t* ids_out, uint8_t* aq, uint8_t* asf, float* logits, void* ws,
                    size_t ws_bytes, const Lookup& lk, cudaStream_t s, int rows) {
  if (dspine()) {
    Q27_CHECK(rows <= block_, "draft propose: more rows than the draft's block");
    propose_dspine(LaneRows::one(rows > 0 ? rows : block_), DraftLanes{1, pos, {ring_k_}, {ring_v_}}, block_ids, embed,
                   lm_w, lm_sf, lm_in_scale, lm_alpha, &smp, nullptr, rng, ids_out, choice.tree, aq, asf, logits, ws,
                   ws_bytes, s);
    return;
  }
  constexpr int T = kBlock;
  const ActOut ao = act();
  if (embed) embed_gather(embed, block_ids, T, kHidden, x_, s);  // (null: the caller wrote x_rows())
  draft_norm(x_, layers_[0].in_norm, T, h_, ao, nullptr, s);
  for (int l = 0; l < kLayers; l++) {
    const auto& L = layers_[l];
    bf16* rk = ring_k_ + ring_bytes_ / 2 * l;
    bf16* rv = ring_v_ + ring_bytes_ / 2 * l;
    gemm(T, L.attn_kproj, coef_, ws, ws_bytes, s);
    draft_conv_in(h_, coef_, L.attn_base, T, ao, s);
    gemm(T, L.qkv, qkv_, ws, ws_bytes, s);
    draft_qk_prep(qkv_, L.q_norm, L.k_norm, pos, q_, kb_, vb_, s);
    draft_attention(q_, kb_, vb_, rk, rv, pos, part_, o32_, s, T, kWindow, kCausal);
    draft_quant_rows(o32_, T, kHeads * kHeadDim, ao, s);
    gemm(T, L.o, y_, ws, ws_bytes, s);
    draft_conv_out_norm(y_, coef_, L.attn_base, T, x_, L.post_norm, h_, ao, nullptr, s);
    gemm(T, L.mlp_kproj, coef_, ws, ws_bytes, s);
    draft_conv_in(h_, coef_, L.mlp_base, T, ao, s);
    gemm(T, L.gate_up, gu_, ws, ws_bytes, s);
    draft_silu_mul(gu_, 2 * kInter, T, kInter, ao, s);
    gemm(T, L.down, y_, ws, ws_bytes, s);
    const bool last = l + 1 == kLayers;
    draft_conv_out_norm(y_, coef_, L.mlp_base, T, x_, last ? norm_ : layers_[l + 1].in_norm, h_,
                        last ? ActOut{int(DraftQuant::kBf16), act_q_, nullptr, nullptr} : ao, last ? hb_ : nullptr, s);
  }
  // Candidates from the target head on rows 1..7 (row 0 is the anchor).
  // With a draft vocabulary, only its rows (compact head; ids mapped back in the top-k).
  candidates(h_ + kHidden, hb_ + kHidden, kDraft, lm_w, lm_sf, lm_in_scale, lm_alpha, aq, asf, logits, ws, ws_bytes, s);
  skinny_bf16(kDraft, kSelRank, kHidden, hb_ + kHidden, static_cast<const bf16*>(hproj_.w), 1.f, nullptr, 0.f, hp_, ws,
              ws_bytes, s);
  draft_select(cand_v_, cand_i_, hp_, pred_cb_, succ_cb_, block_ids, smp, rng, ids_out, choice, lattice_, sel_cnt_, lk,
               s);
}

void Draft::propose_again(const int32_t* block_ids, const SpecSampling& smp, const uint64_t* rng, int32_t* ids_out,
                          cudaStream_t s) {
  Q27_CHECK(!dspine(), "draft propose_again: DFlash 2 only");
  draft_select(cand_v_, cand_i_, hp_, pred_cb_, succ_cb_, block_ids, smp, rng, ids_out, choice, lattice_, sel_cnt_,
               Lookup{}, s);
}

// The layer-l slice of the lanes' context rings.
static DraftLanes ring_layer(const DraftLanes& lanes, size_t elems, int l) {
  DraftLanes r = lanes;
  if (r.ring_k_dev) {
    r.ring_off = elems * l;
  } else {
    for (int z = 0; z < lanes.n; z++) r.ring_k[z] += elems * l, r.ring_v[z] += elems * l;
  }
  return r;
}

void Draft::propose_lanes(const DraftLanes& lanes, const int32_t* block_ids, const bf16* embed, const uint8_t* lm_w,
                          const uint8_t* lm_sf, float lm_in_scale, float lm_alpha, const SelectLanes& smp,
                          const uint64_t* rng, int32_t* ids_out, SpecTree* trees, uint8_t* aq, uint8_t* asf,
                          float* logits, void* ws, size_t ws_bytes, cudaStream_t s) {
  Q27_CHECK(lanes.n >= 1 && lanes.n <= lanes_ && lanes.lr.n == lanes.n &&
                lanes.lr.total() <= std::max(block_, batch_row_budget(lanes_)),
            "draft propose_lanes: more lanes or rows than planned");
  if (dspine()) {
    propose_dspine(lanes.lr, lanes, block_ids, embed, lm_w, lm_sf, lm_in_scale, lm_alpha, nullptr, &smp, rng, ids_out,
                   trees, aq, asf, logits, ws, ws_bytes, s);
    return;
  }
  lanes_forward(lanes, block_ids, embed, lm_w, lm_sf, lm_in_scale, lm_alpha, aq, asf, logits, ws, ws_bytes, s);
  lanes_select(block_ids, smp, rng, ids_out, trees, s);
}

void Draft::backbone(const DraftLanes& lanes, bool drafts, void* ws, size_t ws_bytes, cudaStream_t s) {
  const int B = lanes.lr.rows(0), T = B * lanes.n;
  Q27_CHECK(!dspine() && T <= std::max(block_, batch_row_budget(lanes_)), "draft backbone: rows");
  for (int z = 0; z < lanes.n; z++)
    Q27_CHECK(lanes.lr.rows(z) == B && (B == kBlock || (kCausal && B >= 2 && B < kBlock)),
              "draft backbone: whole DFlash2 blocks, or the first rows of causal ones");
  const ActOut ao = act();
  draft_norm(x_, layers_[0].in_norm, T, h_, ao, nullptr, s);
  for (int l = 0; l < kLayers; l++) {
    const auto& L = layers_[l];
    gemm(T, L.attn_kproj, coef_, ws, ws_bytes, s);
    draft_conv_in(h_, coef_, L.attn_base, T, ao, s, B);
    gemm(T, L.qkv, qkv_, ws, ws_bytes, s);
    draft_qk_prep_lanes(lanes, qkv_, L.q_norm, L.k_norm, q_, kb_, vb_, s);
    draft_attention_lanes(ring_layer(lanes, ring_bytes_ / 2, l), q_, kb_, vb_, part_, o32_, s, kWindow, kCausal);
    draft_quant_rows(o32_, T, kHeads * kHeadDim, ao, s);
    gemm(T, L.o, y_, ws, ws_bytes, s);
    draft_conv_out_norm(y_, coef_, L.attn_base, T, x_, L.post_norm, h_, ao, nullptr, s, B);
    gemm(T, L.mlp_kproj, coef_, ws, ws_bytes, s);
    draft_conv_in(h_, coef_, L.mlp_base, T, ao, s, B);
    gemm(T, L.gate_up, gu_, ws, ws_bytes, s);
    draft_silu_mul(gu_, 2 * kInter, T, kInter, ao, s);
    gemm(T, L.down, y_, ws, ws_bytes, s);
    const bool last = l + 1 == kLayers;
    draft_conv_out_norm(y_, coef_, L.mlp_base, T, x_, last ? norm_ : layers_[l + 1].in_norm, h_,
                        last ? ActOut{int(DraftQuant::kBf16), act_q_, nullptr, nullptr} : ao, last ? hb_ : nullptr, s, B,
                        last && drafts);
  }
}

void Draft::lanes_forward(const DraftLanes& lanes, const int32_t* block_ids, const bf16* embed, const uint8_t* lm_w,
                          const uint8_t* lm_sf, float lm_in_scale, float lm_alpha, uint8_t* aq, uint8_t* asf,
                          float* logits, void* ws, size_t ws_bytes, cudaStream_t s) {
  for (int z = 0; z < lanes.n; z++) Q27_CHECK(lanes.lr.rows(z) == kBlock, "draft propose_lanes: whole DFlash2 blocks");
  const int T = kBlock * lanes.n;
  Q27_CHECK(!dspine() && T <= std::max(block_, batch_row_budget(lanes_)), "draft lanes_forward: rows");
  if (embed) embed_gather(embed, block_ids, T, kHidden, x_, s);  // (null: the caller wrote x_rows())
  backbone(lanes, false, ws, ws_bytes, s);
  // Candidates of every block row (the anchor rows' are not used; the rows do not depend on each other).
  candidates(h_, hb_, T, lm_w, lm_sf, lm_in_scale, lm_alpha, aq, asf, logits, ws, ws_bytes, s);
  skinny_bf16(T, kSelRank, kHidden, hb_, static_cast<const bf16*>(hproj_.w), 1.f, nullptr, 0.f, hp_, ws, ws_bytes, s);
}

void Draft::lanes_select(const int32_t* block_ids, const SelectLanes& smp, const uint64_t* rng, int32_t* ids_out,
                         SpecTree* trees, cudaStream_t s) {
  DraftChoice ch = choice;
  ch.tree = trees, ch.src = src_lanes_;
  draft_select_lanes(smp, cand_v_, cand_i_, hp_, pred_cb_, succ_cb_, block_ids, rng, ids_out, ch, lattice_,
                     sel_cnt_, s);
}

void Draft::append_ctx_lanes(const DraftLanes& lanes, const bf16* cap, const int32_t* n_dev, const int32_t* rowmap,
                             void* ws, size_t ws_bytes, cudaStream_t s) {
  const int rows = lanes.lr.total();
  const ActOut ao = act();
  draft_quant_rows_lanes(cap, lanes.lr, kCtxFeatures * kHidden, ao, s, rowmap);
  gemm(rows, fc_, ctx_, ws, ws_bytes, s);
  draft_norm(ctx_, hidden_norm_, rows, nullptr, ao, nullptr, s);
  for (int l = 0; l < kLayers; l++) {
    const auto& L = layers_[l];
    gemm(rows, rows_of(L.qkv, quant_, kHeads * kHeadDim, 2 * kKvHeads * kHeadDim), kv_, ws, ws_bytes, s);
    draft_ctx_write_lanes(ring_layer(lanes, ring_bytes_ / 2, l), kv_, L.k_norm, n_dev, s, window_);
  }
}

void Draft::append_ctx(const bf16* cap, int rows, const int32_t* pos, int pos_add, const int32_t* n_dev, void* ws,
                       size_t ws_bytes, void* scratch, size_t scratch_bytes, cudaStream_t s, const int32_t* rowmap) {
  if (rows == 0) return;
  Q27_CHECK(rows <= max_ctx_rows_, "draft append_ctx: too many rows");
  const ActOut ao = act();
  if (rows <= block_) {  // decode step: skinny GEMMs on the draft's format
    draft_quant_rows(cap, rows, kCtxFeatures * kHidden, ao, s, rowmap);
    gemm(rows, fc_, ctx_, ws, ws_bytes, s);
    draft_norm(ctx_, hidden_norm_, rows, nullptr, ao, nullptr, s);
    for (int l = 0; l < kLayers; l++) {
      const auto& L = layers_[l];
      gemm(rows, rows_of(L.qkv, quant_, kHeads * kHeadDim, 2 * kKvHeads * kHeadDim), kv_, ws, ws_bytes, s);
      draft_ctx_write(kv_, rows, L.k_norm, pos, pos_add, n_dev, ring_k_ + ring_bytes_ / 2 * l,
                      ring_v_ + ring_bytes_ / 2 * l, s, window_);
    }
    return;
  }
  Q27_CHECK(!rowmap, "draft append_ctx: rowmap needs a block's rows at most");
  // Prompt: BF16 GEMMs (gemm_bf16), quantized weights dequantized slice by slice into scratch.
  // fc: column slices of the output need a strided store; use whole-output slices when possible.
  if (!fc_.scale || size_t(fc_.N) * fc_.K * 2 <= scratch_bytes) {
    big_gemm(fc_, 0, fc_.N, cap, rows, ctx_, scratch, scratch_bytes, s);
  } else {
    // Slice by output rows of fc: D[:, c..c+m] written with a row stride -> compute into kv_ then copy.
    const int slice = std::min(2 * kKvHeads * kHeadDim, int(scratch_bytes / (size_t(fc_.K) * 2)) / 128 * 128);
    for (int c = 0; c < fc_.N; c += slice) {
      const int m = std::min(slice, fc_.N - c);
      draft_dequant_weight(fc_, quant_, c, m, static_cast<bf16*>(scratch), s);
      gemm_bf16(rows, m, fc_.K, cap, static_cast<const bf16*>(scratch), 1.f, nullptr, 0.f, kv_, s);
      Q27_CUDA(cudaMemcpy2DAsync(ctx_ + c, size_t(fc_.N) * 4, kv_, size_t(m) * 4, size_t(m) * 4, rows,
                                 cudaMemcpyDeviceToDevice, s));
    }
  }
  append_rows(ctx_, rows, pos, pos_add, scratch, scratch_bytes, s, n_dev);
}

void Draft::big_gemm(const DLinear& l, int r0, int n, const bf16* a, int rows, float* d, void* scratch,
                     size_t scratch_bytes, cudaStream_t s) const {
  if (!l.scale) {
    gemm_bf16(rows, n, l.K, a, static_cast<const bf16*>(l.w) + size_t(r0) * l.K, 1.f, nullptr, 0.f, d, s);
    return;
  }
  Q27_CHECK(size_t(n) * size_t(l.K) * 2 <= scratch_bytes, "draft: dequantization scratch too small");
  draft_dequant_weight(l, quant_, r0, n, static_cast<bf16*>(scratch), s);
  gemm_bf16(rows, n, l.K, a, static_cast<const bf16*>(scratch), 1.f, nullptr, 0.f, d, s);
}

void Draft::context_part(int f, const bf16* x, int rows, float* acc, bool first, void* scratch, cudaStream_t s) {
  Q27_CHECK(f >= 0 && f < kCtxFeatures && !dspine(), "draft context_part: the feature");
  draft_dequant_cols(fc_, quant_, f * kHidden, kHidden, static_cast<bf16*>(scratch), s);
  gemm_bf16(rows, kHidden, kHidden, x, static_cast<const bf16*>(scratch), 1.f, first ? nullptr : acc, first ? 0.f : 1.f,
            acc, s);
}

void Draft::append_rows(const float* acc, int rows, const int32_t* pos, int pos_add, void* scratch, size_t scratch_bytes,
                        cudaStream_t s, const int32_t* n_dev) {
  Q27_CHECK(rows <= max_ctx_rows_, "draft append_rows: too many rows");
  draft_norm(acc, hidden_norm_, rows, nullptr, ActOut{int(DraftQuant::kBf16), ctxb_, nullptr, nullptr}, nullptr, s);
  for (int l = 0; l < kLayers; l++) {
    const auto& L = layers_[l];
    big_gemm(L.qkv, kHeads * kHeadDim, 2 * kKvHeads * kHeadDim, ctxb_, rows, kv_, scratch, scratch_bytes, s);
    draft_ctx_write(kv_, rows, L.k_norm, pos, pos_add, n_dev, ring_k_ + ring_bytes_ / 2 * l,
                    ring_v_ + ring_bytes_ / 2 * l, s, window_);
  }
}

// DSpine: the blocks of lr (one sequence: one block with its position and ring in lanes; a batched step: the
// lanes'). smp (one block) or sl (lanes): the walks' sampling.
void Draft::propose_dspine(const LaneRows& lr, const DraftLanes& lanes, const int32_t* block_ids, const bf16* embed,
                           const uint8_t* lm_w, const uint8_t* lm_sf, float lm_in_scale, float lm_alpha,
                           const SpecSampling* smp, const SelectLanes* sl, const uint64_t* rng, int32_t* ids_out,
                           SpecTree* trees, uint8_t* aq, uint8_t* asf, float* logits, void* ws, size_t ws_bytes,
                           cudaStream_t s) {
  const int R = lr.total(), T = lr.rows(0), nd = T - 1;  // (T, nd: one block's)
  const bool batched = sl != nullptr;
  const ActOut ao = act();
  embed_gather(embed, block_ids, R, kHidden, x_, s);
  draft_norm(x_, layers_[0].in_norm, R, nullptr, ao, nullptr, s);
  for (int l = 0; l < kLayers; l++) {
    const auto& L = layers_[l];
    const bool last = l + 1 == kLayers;
    gemm(R, L.qkv, qkv_, ws, ws_bytes, s);
    if (batched) {
      draft_qk_prep_lanes(lanes, qkv_, L.q_norm, L.k_norm, q_, kb_, vb_, s);
      draft_attention_lanes(ring_layer(lanes, ring_bytes_ / 2, l), q_, kb_, vb_, part_, o32_, s, window_, true);
    } else {
      draft_qk_prep(qkv_, L.q_norm, L.k_norm, lanes.pos, q_, kb_, vb_, s, T);
      draft_attention(q_, kb_, vb_, ring_k_ + ring_bytes_ / 2 * l, ring_v_ + ring_bytes_ / 2 * l, lanes.pos, part_, o32_,
                      s, T, window_, true);
    }
    draft_quant_rows(o32_, R, kHeads * kHeadDim, ao, s);
    gemm(R, L.o, y_, ws, ws_bytes, s);
    dspine_add_norm(y_, x_, L.post_norm, R, ao, s);
    gemm(R, L.gate_up, gu_, ws, ws_bytes, s);
    draft_silu_mul(gu_, 2 * kInter, R, kInter, ao, s);
    gemm(R, L.down, y_, ws, ws_bytes, s);
    // The code bridge: read each row's code, the anchor's from the codebook; write the predecessor's message.
    bf16* nrm = static_cast<bf16*>(act_q_);  // (free until the write below)
    dspine_read(y_, x_, last ? raw_ : nullptr, rms_, nrm, R, s);
    const bf16* rw = last ? last_read_ : early_read_ + size_t(l) * kCode * kHidden;
    skinny_bf16(R, kCode, kHidden, nrm, rw, 1.f, nullptr, 0.f, code_, ws, ws_bytes, s);
    dspine_codes(code_, block_ids, codebook_, lr, codeb_, s);
    skinny_bf16(R, 3 * kBridgeRank, kCode, codeb_, static_cast<const bf16*>(packed_.w), 1.f, nullptr, 0.f, pk_, ws,
                ws_bytes, s);
    dspine_msg(pk_, gate_b_, lr, msg_, s);
    skinny_bf16(R, kHidden, kBridgeRank, msg_, write_w_ + size_t(l) * kHidden * kBridgeRank, 1.f, nullptr, 0.f,
                delta_, ws, ws_bytes, s);
    dspine_write_norm(delta_, rms_, lr, x_, last ? norm_ : layers_[l + 1].in_norm, last ? h_ : nullptr,
                      last ? ActOut{int(DraftQuant::kBf16), act_q_, nullptr, nullptr} : ao, s);
  }
  // Candidates: the top 16 of the target head (one block: its drafted rows; batched: every row), as head rows.
  const bool voc = !vocab_.empty();
  const int V = voc ? int(vocab_.size()) : kHeadRows;
  const uint8_t* hw = voc ? vocab_w_ : lm_w;
  const uint8_t* hsf = voc ? vocab_sf_ : lm_sf;
  const int nc = batched ? R : nd;
  head(batched ? h_ : h_ + kHidden, nc, lm_w, lm_sf, lm_in_scale, lm_alpha, aq, asf, logits, ws, ws_bytes, s);
  topk_rows(logits, nc, V, kSelK, cand_v_, cand_c_, s);
  // The refinement: the last write redone with each candidate of the predecessor as the sender (its codebook
  // row as the code), giving the 16 x 16 logits per position the selector walks.
  dspine_cand(lr, batched, cand_c_, voc ? vocab_ids_ : nullptr, block_ids, cand_i_, sid_, s);
  const int nb = lr.n, E = (R - nb) * kSelK;
  constexpr int kChunk = 64;  // (the skinny GEMMs take up to 64 rows)
  const bf16* gv_w = static_cast<const bf16*>(packed_.w) + size_t(kBridgeRank) * kCode;  // G_p | A
  if (tsv_) {  // the candidates' from the sender table; the anchors' (sid of (z, 0, 0)) computed here
    dspine_gather_anchor_codes(codebook_, sid_, lr, ecode_, s);
    skinny_bf16(nb, 2 * kBridgeRank, kCode, ecode_, gv_w, 1.f, nullptr, 0.f, egv_, ws, ws_bytes, s);
  } else {
    dspine_gather_codes(codebook_, sid_, E, ecode_, s);
    for (int c = 0; c < E; c += kChunk)
      skinny_bf16(std::min(kChunk, E - c), 2 * kBridgeRank, kCode, ecode_ + size_t(c) * kCode, gv_w, 1.f, nullptr, 0.f,
                  egv_ + size_t(c) * 2 * kBridgeRank, ws, ws_bytes, s);
  }
  dspine_emsg(lr, batched, egv_, pk_, gate_b_, emsg_, s, tsv_, cand_c_);
  const bf16* ww = write_w_ + size_t(kLayers - 1) * kHidden * kBridgeRank;
  for (int c = 0; c < E; c += kChunk)
    skinny_bf16(std::min(kChunk, E - c), kHidden, kBridgeRank, emsg_ + size_t(c) * kBridgeRank, ww, 1.f, nullptr, 0.f,
                refined_ + size_t(c) * kHidden, ws, ws_bytes, s);
  dspine_table(lr, batched, raw_, rms_, refined_, norm_, cand_c_, hw, hsf, lm_alpha / lm_in_scale, lattice_, s);
  DraftChoice ch = choice;
  ch.tree = trees;
  if (batched) ch.src = src_lanes_;
  dspine_select(nd, sl, smp ? *smp : SpecSampling{}, cand_i_, block_ids, rng, ids_out, ch, lattice_, s);
}

}  // namespace q27
