// Muse Glimmer 1.5 30B runner (see model.h): construction, the forward pass, logits. The sequences, the prefix cache
// and sampling are seqs.cc.
#include "model.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <sstream>

#include "common.h"
#include "fs.h"
#include "gguf_file.h"
#include "kernels.h"
#include "mmproj.h"

namespace q27 {

using namespace glimmer;

namespace {

const char* const kKvNames[] = {"bf16", "fp8", "nvfp4", "fp8k_nvfp4v", "int8"};  // (by KvType)

constexpr double kGiB = 1073741824.0;
// Device memory outside the pools (cuBLAS workspaces, the kernels' lazy areas, later the CUDA graphs).
constexpr size_t kReserve = size_t(512) << 20;

}  // namespace

GlimmerModel::GlimmerModel(const Options& opt) : opt_(opt) {
  const KvType kv = opt_.kv;
  Q27_CHECK(int(kv) >= 0 && int(kv) <= int(KvType::INT8), "glimmer: KV type bf16, fp8, int8, nvfp4 or fp8k_nvfp4v");
  gk_type_ = kv == KvType::FP8_NVFP4 ? KvType::FP8 : kv, gv_type_ = kv == KvType::FP8_NVFP4 ? KvType::NVFP4 : kv;
  Q27_CHECK(opt_.prefill_chunk >= 1 && opt_.max_tokens >= 1, "glimmer: bad sizes");
  Q27_CHECK(opt_.max_seqs >= 1 && opt_.max_seqs <= kMaxLanes, "glimmer: MAX_SEQS 1..16");
  Q27_CHECK(opt_.checkpoint_interval == 0 || opt_.checkpoint_interval >= kPageTokens,
            "glimmer: CHECKPOINT_INTERVAL of 64 tokens at least, or 0");
  opt_.max_tokens = int(round_up(opt_.max_tokens, kPageTokens));
  configure();
  vram_ = opt_.plan_only ? budget_for(opt_.plan_free, opt_.plan_total) : make_budget();
  const std::string gguf = gguf_of(opt_.model_dir);  // (empty: a safetensors checkpoint)
  const bool gg = !gguf.empty();
  ckpt_ = std::make_unique<SafeTensors>(gg ? gguf : opt_.model_dir);
  if (gg)
    w_.plan_gguf(*ckpt_, dev_weights_, ehost_);
  else
    w_.plan(*ckpt_, dev_weights_);
  if (!opt_.lora.empty()) {
    lora_ = std::make_unique<LoraSet>(opt_.lora, "muse-glimmer");
    w_.plan_lora(*lora_, dev_weights_);
  }
  if (const char* v = getenv("VISION"); v && *v && std::string(v) != "off") {  // (unset: off; the server sets it)
    const std::string vm = v;
    // (fp8 and bf16, the server's choices of Qwen3.8-27B's VRAM modes: here the checkpoint's matrices in VRAM)
    Q27_CHECK(vm == "host" || vm == "gpu" || vm == "fp8" || vm == "bf16", "VISION: off, host or gpu (Muse Glimmer)");
    // (at most the processor's 4,096 merged tokens of 28 x 28 pixels: the workspace of a larger cap stays unused)
    if (const char* p = getenv("IMAGE_MAX_PIXELS"); p && *p) image_max_pixels_ = std::min(atoi(p), 4096 * 784);
    if (const char* p = getenv("IMAGE_TOKENS"); p && *p) image_tokens_ = atoi(p);
    Q27_CHECK(image_max_pixels_ >= 65536 && image_tokens_ >= 256, "IMAGE_MAX_PIXELS >= 65536, IMAGE_TOKENS >= 256");
    Pool& big = vm == "host" ? vhost_ : dev_weights_;
    if (gg)
      w_.plan_mmproj(mmproj_file(gguf), big);
    else
      w_.plan_vision(big);
    vision_ = true;
  }
  size_t o_lmsf = 0;
  if (!opt_.draft_dir.empty()) {  // (its weights and buffers in this model's pools)
    // (lanes: its batch rows, batch_row_budget(MAX_SEQS), take draft_lanes_ blocks of 16 at a time)
    draft_ = std::make_unique<Draft>(opt_.draft_dir, dev_weights_, act_, host_, std::max(opt_.prefill_chunk, kSpecBlock),
                                     opt_.max_seqs);
    draft_lanes_ = std::max(1, batch_row_budget(opt_.max_seqs) / kSpecBlock);
    const std::string basis = env_path(ddims::kBasisEnv);  // (the drafter's candidates through a projected head)
    if (!gg && !basis.empty() && basis != "none" && !draft_->has_vocab())
      draft_->use_basis(basis);
    else if (!gg)
      o_lmsf = dev_weights_.add("lm_head block scales, swizzled (the drafter's candidates)",
                                size_t(sf_bytes(M::kVocab, M::kHidden / 16)));
  }

  // Activations, sampling and the bookkeeping buffers (the page tables for max_tokens; MAX_TOKENS_FIT only lowers
  // it).
  areas_.resize(size_t(opt_.max_seqs - 1));
  const int A = 1 + int(areas_.size());
  max_pages_ = opt_.max_tokens / kPageTokens + 1;  // (+1: the speculative rows past the end, later)
  const int C = opt_.prefill_chunk, R = std::max(C, opt_.max_seqs > 1 ? kGemvLaneRows : 64);
  const int R128 = int(round_up(R, 128)), S = std::min(R, int(kGgMlpRows));
  spage_bytes_ = size_t(kPageTokens) * M::kKvHeads * kv_row_bytes(KvType::BF16);
  gkpage_bytes_ = size_t(kPageTokens) * M::kKvHeads * kv_row_bytes(gk_type_);
  gvpage_bytes_ = size_t(kPageTokens) * M::kKvHeads * kv_row_bytes(gv_type_);
  auto add = [&](const char* what, size_t bytes) { return act_.add(what, bytes); };
  const size_t o_gpt = add("page tables", size_t(max_pages_) * 4 * 2), o_pos = add("position", 4),
               o_ids = add("ids", size_t(R) * 4), o_x = add("x", size_t(R) * M::kHidden * 4),
               o_y = add("y", size_t(R) * M::kHidden * 4), o_p = add("q|k|v|gate", size_t(R) * M::kQkvg * 4),
               o_q = add("q", size_t(R) * M::kHeads * M::kHeadDim * 4),
               o_gu = add(gg ? "gate|up" : "gate|up (decode)", size_t(gg || lora_ ? S : 64) * 2 * M::kInter * 4),
               o_lws = lora_ ? add("lora workspace", lora_ws_bytes(R, lora_->max_rank())) : 0,
               o_pfw = add("prefill attention partials", prefill_attention_ws_bytes(R)),
               o_logits = add("logits", size_t(kLogitRows) * M::kVocab * 4),
               o_head = add("lm_head slice", size_t(kLogitRows) * kHeadSlice * 4),
               o_xb = add("x bf16", size_t(R) * M::kHidden * 2),
               o_ob = add("attention out bf16", size_t(R) * M::kHeads * M::kHeadDim * 2),
               o_w16 = add(gg ? "drafter weights as bf16" : "W4A16 weights as bf16",
                           gg && !draft_ ? 16
                                         : size_t(std::max(M::kQkvg, kHeadSlice)) *
                                               std::max(M::kHidden, M::kHeads * M::kHeadDim) * 2),
               o_aq = add(gg ? "activations q8_1" : "activations nvfp4", size_t(R) * M::kHidden / (gg ? 1 : 2)),
               o_asf = add("activation scales",
                           gg ? size_t(R) * M::kHidden / 32 * 8 : size_t(sf_bytes(R128, M::kHidden / 16))),
               o_mq = add(gg ? "mlp activations q8_1" : "mlp activations nvfp4 (and the projections' two terms)",
                         gg ? size_t(S) * M::kInter : std::max(size_t(R) * M::kInter / 2, size_t(R128) * M::kHidden)),
               o_msf = add("mlp activation scales",
                           gg ? size_t(S) * M::kInter / 32 * 8 : size_t(sf_bytes(R128, M::kInter / 16))),
               o_rs = add("activation row scales (W4A4 projections)", size_t(R128) * 4),
               o_ws = add("skinny workspace", kSkinnyWsBytes), o_aws = add("decode attention partials", attention_dec_ws_bytes()), o_ti = add("top-k ids", size_t(kLogitRows) * 64 * 4),
               o_tl = add("top-k logp", size_t(kLogitRows) * 64 * 4),
               o_wp = add("window pages", size_t(kWindowPages) * 4),
               o_mmr = vision_ ? add("image rows of a chunk", size_t(R) * 4) : 0,
               o_vis = vision_ ? add("vision work area", vision_ws_bytes(image_max_pixels_ / (gv::kPatch * gv::kPatch),
                                                                         w_.vision.host, w_.vision.max_span))
                               : 0,
               o_stage = add("sliding window stage (prefix cache)",
                             opt_.state_cache_gib > 0 ? size_t(2 * M::kSwaLayers) * kWindowPages * spage_bytes_ : 16),
               o_planes = add("sliding planes", size_t(2 * M::kSwaLayers) * sizeof(char*)),
               o_pen = add("penalty counts", size_t(A) * M::kVocab * 4), o_bias = add("logit bias", A * sizeof(BiasList)),
               o_mask = add("grammar masks", size_t(kMaskRows) * kMaskWords * 4), o_lp = add("logprobs", kMaxLanes * sizeof(Logprobs)),
               o_lpv = add("logprob scratch", kMaxTopLogprobs * 8), o_key = add("draw key", 8),
               o_smp = add("sampled", 4);
  size_t o_cap = 0, o_vids = 0, o_bids = 0, o_vkeys = 0, o_vtok = 0, o_rng = 0, o_tree = 0, o_src = 0, o_kept = 0;
  size_t o_lio = 0, o_ldraft = 0, o_ltok = 0, o_lmap = 0, o_lkept = 0, o_lrng = 0, o_ltrees = 0, o_lkeep = 0, o_lpath = 0;
  if (opt_.max_seqs > 1) {  // batched steps
    lio_bytes_ = sizeof(LaneIo) + size_t(2 * opt_.max_seqs) * max_pages_ * 4;
    o_lio = add("batched step upload (page tables, rows)", lio_bytes_);
    o_ltok = add("batched step tokens", size_t(kGemvLaneRows) * 4);
    if (draft_) {
      o_ldraft = add("batched drafts", size_t(kGemvLaneRows) * 4);
      o_lmap = add("batched draft row map", size_t(kMaxLanes) * kLaneSlot * 4), o_lkept = add("rows kept", kMaxLanes * 4);
      o_lrng = add("batched selector rng", kMaxLanes * 16), o_ltrees = add("batched draft trees", kMaxLanes * sizeof(SpecTree));
      o_lkeep = add("batched kept paths", kMaxLanes * sizeof(glimmer::TreeKept));
      o_lpath = add("batched kept rows", size_t(kMaxLanes) * kLaneSlot * 4);
    }
  }
  if (draft_) {
    o_cap = add("drafter context features", size_t(R) * size_t(ddims::kCtxFeatures * M::kHidden) * 2);
    o_vids = add("verify ids", kSpecMax * 4), o_bids = add("draft block ids", kSpecBlock * 4);
    o_vkeys = add("verify draw keys", kSpecMax * 8), o_vtok = add("verify tokens", kSpecMax * 4);
    o_rng = add("selector rng", 16), o_tree = add("draft tree", sizeof(SpecTree)), o_src = add("draft source", 4);
    o_kept = add("kept tree path", sizeof(glimmer::TreeKept));
    ring_bytes_ = 2 * draft_->ring_layers_bytes();
    for (auto& a : areas_) a.ring = add("parked drafter ring", ring_bytes_);
  }

  // The KV pools. Sliding: a window (+ the page being filled) per sequence and the pages of one prefill chunk.
  // Global: KV_POOL_TOKENS, else what the budget leaves.
  const int spages = opt_.max_seqs * (kWindowPages + 1) + (C + kPageTokens - 1) / kPageTokens + 2;
  const size_t sbytes = size_t(spages) * spage_bytes_ * 2 * M::kSwaLayers;
  const size_t gpp = (gkpage_bytes_ + gvpage_bytes_) * M::kGlobalLayers;  // (one page of every global layer, K and V)
  int gpages = 0;
  if (opt_.kv_pool_tokens > 0) {
    gpages = (opt_.kv_pool_tokens + kPageTokens - 1) / kPageTokens + 1;
  } else {
    const size_t used = dev_weights_.size() + act_.size() + sbytes + kReserve;
    gpages = vram_.budget > used ? int(std::min<size_t>((vram_.budget - used) / gpp, size_t(1) << 30)) : 0;
  }
  if ((gpages - 1) * kPageTokens < opt_.max_tokens) {
    const int L = std::max(0, gpages - 1) * kPageTokens / 1024 * 1024;
    Q27_CHECK(opt_.fit_max_tokens && L >= std::max(1024, C),
              "not enough VRAM: a context of " + std::to_string(opt_.max_tokens) + " tokens needs " +
                  std::to_string(opt_.max_tokens / kPageTokens) + " KV pages of " + std::to_string(gpp >> 10) +
                  " KiB, the budget leaves " + std::to_string(std::max(0, gpages - 1)) +
                  " (MAX_TOKENS_FIT=1 lowers MAX_TOKENS)");
    log("glimmer: max_tokens %d does not fit the KV pool: lowered to %d (MAX_TOKENS_FIT)", opt_.max_tokens, L);
    opt_.max_tokens = L;
  }
  gpool_.init(gpages);
  spool_.init(spages);
  std::vector<std::pair<size_t, size_t>> kvo;
  for (int i = 0; i < M::kLayers; i++) {
    const bool g = M::is_global(i);
    const size_t kplane = g ? size_t(gpages) * gkpage_bytes_ : size_t(spages) * spage_bytes_;
    const size_t vplane = g ? size_t(gpages) * gvpage_bytes_ : size_t(spages) * spage_bytes_;
    const std::string n = (g ? "global layer " : "sliding layer ") + std::to_string(i);
    kvo.push_back({kv_.add(n + " K", kplane), kv_.add(n + " V", vplane)});
  }

  // The prefix cache: pinned slots of one sliding window each, allocated as needed.
  cache_on_ = opt_.state_cache_gib > 0;
  ckpts_.set_interval(opt_.checkpoint_interval);
  slot_bytes_ = size_t(2 * M::kSwaLayers) * kWindowPages * spage_bytes_ + ring_bytes_;  // (and the drafter's ring)
  ckpt_slots_.init(cache_on_ ? std::max(1, int(opt_.state_cache_gib * kGiB / double(slot_bytes_))) : 0, [this](int) {
    return host_alloc_optional(slot_bytes_, cudaHostAllocDefault, "another prefix cache slot (STATE_HOST_CACHE)");
  });

  if (cache_on_) init_host_pages(gpool_, gpp);

  // Every pool is sized above; the plan stops here (nothing allocated or loaded: Options::plan_only).
  if (opt_.plan_only) return;
  check_and_log(vram_, {&dev_weights_, &kv_, &act_});
  dev_weights_.commit();
  if (vhost_.size()) vhost_.commit();
  if (ehost_.size()) ehost_.commit();
  Q27_CUDA(cudaStreamCreateWithFlags(&s_, cudaStreamNonBlocking));
  w_.load(s_);
  if (lora_) lora_->load(s_);

  act_.commit();
  gpt_ = act_.at<int32_t>(o_gpt), spt_ = gpt_ + max_pages_;
  pos_dev_ = act_.at<int32_t>(o_pos), ids_ = act_.at<int32_t>(o_ids);
  x_ = act_.at<float>(o_x), y_ = act_.at<float>(o_y), p_ = act_.at<float>(o_p), q_ = act_.at<float>(o_q);
  gu_ = act_.at<float>(o_gu), logits_ = act_.at<float>(o_logits), head_tmp_ = act_.at<float>(o_head);
  if (lora_) lora_ws_ = act_.at<void>(o_lws);
  pf_ws_ = act_.at<float>(o_pfw);
  xb_ = act_.at<bf16>(o_xb), ob_ = act_.at<bf16>(o_ob), w16_ = act_.at<bf16>(o_w16);
  aq_ = act_.at<uint8_t>(o_aq), asf_ = act_.at<uint8_t>(o_asf), mq_ = act_.at<uint8_t>(o_mq);
  rs_ = act_.at<float>(o_rs);
  msf_ = act_.at<uint8_t>(o_msf), skinny_ws_ = act_.at<void>(o_ws), attn_ws_ = act_.at<float>(o_aws);
  topk_ids_ = act_.at<int32_t>(o_ti), topk_logp_ = act_.at<float>(o_tl);
  pages_dev_ = act_.at<int32_t>(o_wp), stage_ = act_.at<char>(o_stage), splanes_ = act_.at<char*>(o_planes);
  pen_ = act_.at<uint32_t>(o_pen), bias_ = act_.at<BiasList>(o_bias), mask_dev_ = act_.at<uint32_t>(o_mask);
  lp_dev_ = act_.at<Logprobs>(o_lp), lpv_ = act_.at<float>(o_lpv);
  lpi_ = reinterpret_cast<int32_t*>(lpv_ + kMaxTopLogprobs);
  skey_ = act_.at<uint64_t>(o_key), sampled_ = act_.at<int32_t>(o_smp);
  if (vision_) {
    mm_rows_ = act_.at<int32_t>(o_mmr), vis_ws_ = act_.at<void>(o_vis);
    vis_ws_bytes_ = vision_ws_bytes(image_max_pixels_ / (gv::kPatch * gv::kPatch), w_.vision.host, w_.vision.max_span);
    void* p = nullptr;
    Q27_CUDA(cudaHostAlloc(&p, size_t(image_tokens_) * M::kHidden * 2, cudaHostAllocMapped | cudaHostAllocPortable));
    mm_host_ = static_cast<bf16*>(p);
    void* dp = nullptr;
    Q27_CUDA(cudaHostGetDevicePointer(&dp, p, 0));
    mm_ = static_cast<bf16*>(dp);
    log("glimmer: vision tower (VISION=%s, %.2f GB of its layers' weights), workspace %.0f MiB for %d pixels, image "
        "table %d tokens", w_.vision.host ? "host" : "gpu", vhost_.size() / 1e9, vis_ws_bytes_ / 1048576.0,
        image_max_pixels_, image_tokens_);
  }
  if (opt_.max_seqs > 1) {
    lio_dev_ = act_.at<LaneIo>(o_lio), ltok_ = act_.at<int32_t>(o_ltok);
    Q27_CUDA(cudaHostAlloc(&lio_host_, lio_bytes_, cudaHostAllocDefault));
    memset(lio_host_, 0, lio_bytes_);
    if (draft_) {
      ldraft_ = act_.at<int32_t>(o_ldraft), lmap_ = act_.at<int32_t>(o_lmap), lkept_ = act_.at<int32_t>(o_lkept);
      lrng_ = act_.at<uint64_t>(o_lrng), ltrees_ = act_.at<SpecTree>(o_ltrees);
      lkeep_ = act_.at<glimmer::TreeKept>(o_lkeep), lpath_ = act_.at<int32_t>(o_lpath);
      Q27_CUDA(cudaHostAlloc(&lres_, kMaxLanes * sizeof(glimmer::TreeResult), cudaHostAllocMapped));
      memset(static_cast<void*>(lres_), 0, kMaxLanes * sizeof(glimmer::TreeResult));
      Q27_CUDA(cudaHostGetDevicePointer(&lres_dev_, lres_, 0));
      std::vector<int32_t> ident(size_t(kMaxLanes) * kLaneSlot);
      for (size_t i = 0; i < ident.size(); i++) ident[i] = int32_t(i % kLaneSlot);
      Q27_CUDA(cudaMemcpy(lmap_, ident.data(), ident.size() * 4, cudaMemcpyHostToDevice));
      Q27_CUDA(cudaMemset(lrng_, 0, kMaxLanes * 16));
      Q27_CUDA(cudaMemset(ltrees_, 0, kMaxLanes * sizeof(SpecTree)));
    }
  }
  if (draft_) {
    cap_ = act_.at<bf16>(o_cap), vids_ = act_.at<int32_t>(o_vids), bids_ = act_.at<int32_t>(o_bids);
    vkeys_ = act_.at<uint64_t>(o_vkeys), vtok_ = act_.at<int32_t>(o_vtok), rng_ = act_.at<uint64_t>(o_rng);
    tree_ = act_.at<SpecTree>(o_tree), src_ = act_.at<int32_t>(o_src);
    kept_ = act_.at<glimmer::TreeKept>(o_kept);
    if (host_.size()) host_.commit();
    draft_->bind();
    draft_->choice.tree = tree_, draft_->choice.src = src_;
    draft_->load(s_);
    if (gg) {
      draft_->use_gg_head(w_.head_g.part[0]);
    } else if (draft_->has_basis()) {
      for (int r0 = 0; r0 < M::kVocab; r0 += kHeadSlice) {
        const int n = std::min(kHeadSlice, M::kVocab - r0);
        dequant_fp4_rows(w_.lm_head, r0, n, w16_, s_);
        draft_->basis_rows(w16_, r0, n, logits_, s_);
      }
      draft_->basis_head(w_.lm_head.w, w_.lm_head.sf, w_.lm_head.global);
    } else {
      lm_sfz_ = dev_weights_.at<uint8_t>(o_lmsf);
      Q27_CUDA(cudaMemsetAsync(lm_sfz_, 0, size_t(sf_bytes(M::kVocab, M::kHidden / 16)), s_));
      swizzle_sf(w_.lm_head.sf, M::kVocab, M::kHidden / 16, lm_sfz_, s_);
      // (GLIMMER_DRAFT_VOCAB: the candidates' compact head, the vocabulary's rows of the head with swizzled scales)
      draft_->build_vocab_head(w_.lm_head.w, lm_sfz_, s_);
    }
    Q27_CUDA(cudaMemsetAsync(rng_, 0, 16, s_));
    draft_->reset(s_);
    Q27_CUDA(cudaHostAlloc(&io_, kIoInts * 4, cudaHostAllocDefault));
    Q27_CUDA(cudaHostAlloc(&tree_res_, sizeof(glimmer::TreeResult), cudaHostAllocMapped));
    *tree_res_ = glimmer::TreeResult{};
    Q27_CUDA(cudaHostGetDevicePointer(&tree_res_dev_, tree_res_, 0));
  }
  Q27_CUDA(cudaMemsetAsync(skinny_ws_, 0, kSkinnyWsBytes, s_));
  if (!gg) {
    Q27_CUDA(cudaMemsetAsync(asf_, 0, size_t(sf_bytes(R128, M::kHidden / 16)), s_));
    Q27_CUDA(cudaMemsetAsync(msf_, 0, size_t(sf_bytes(R128, M::kInter / 16)), s_));
  }
  Q27_CUDA(cudaMemsetAsync(gpt_, 0, size_t(max_pages_) * 4 * 2, s_));
  Q27_CUDA(cudaMemsetAsync(pen_, 0, size_t(A) * M::kVocab * 4, s_));
  Q27_CUDA(cudaMemsetAsync(bias_, 0, A * sizeof(BiasList), s_));
  Q27_CUDA(cudaHostAlloc(&mask_host_, size_t(kMaskRows) * kMaskWords * 4, cudaHostAllocDefault));
  memset(mask_host_, 0xFF, size_t(kMaskRows) * kMaskWords * 4);
  Q27_CUDA(cudaHostAlloc(&lp_, kMaxLanes * sizeof(Logprobs), cudaHostAllocDefault));

  kv_.commit();
  std::vector<char*> planes;
  for (int i = 0; i < M::kLayers; i++) {
    kv_k_.push_back(kv_.at<char>(kvo[i].first)), kv_v_.push_back(kv_.at<char>(kvo[i].second));
    if (!M::is_global(i)) planes.push_back(kv_k_.back()), planes.push_back(kv_v_.back());
  }
  Q27_CUDA(cudaMemcpyAsync(splanes_, planes.data(), planes.size() * sizeof(char*), cudaMemcpyHostToDevice, s_));
  sync();
  seq_ = new_seq();
  for (auto& a : areas_) a.seq = new_seq();
  reset();
  const std::string cache =
      cache_on_ ? std::to_string(ckpt_slots_.max()) + " slots of " + std::to_string(slot_bytes_ >> 20) + " MiB" : "off";
  log("glimmer: %d tokens, prefill chunk %d, global KV %s, %d sequences; KV pools: global %d pages (%d tokens, "
      "%.2f GiB), sliding %d pages (%.2f GiB); prefix cache %s",
      opt_.max_tokens, C, kKvNames[int(kv)], opt_.max_seqs, gpages - 1,
      (gpages - 1) * kPageTokens, double(gpages) * double(gpp) / kGiB, spages, double(sbytes) / kGiB, cache.c_str());
}

GlimmerModel::~GlimmerModel() {
  if (s_) {
    cudaStreamSynchronize(s_);
    cudaStreamDestroy(s_);
  }
  for (char* m : ckpt_slots_.memory()) cudaFreeHost(m);
  free_host_pages(gpool_);
  if (mask_host_) cudaFreeHost(mask_host_);
  if (lp_) cudaFreeHost(lp_);
  clear_graphs();
  if (io_) cudaFreeHost(io_);
  if (tree_res_) cudaFreeHost(tree_res_);
  if (lres_) cudaFreeHost(lres_);
  if (lio_host_) cudaFreeHost(lio_host_);
  if (mm_host_) cudaFreeHost(mm_host_);
}

void GlimmerModel::configure() {
  const char* ad = getenv("GLIMMER_ATTN_DEC");  // (A/B: 0 = the prefill attention in decode too)
  attn_dec_on_ = !(ad && *ad == '0');
  const char* fa = getenv("GLIMMER_PREFILL_FA");  // (A/B: 0 = the CUDA-core prefill attention)
  prefill_fa_ = !(fa && *fa == '0');
  const char* f8 = getenv("GLIMMER_ATTN_FP8");  // (FP8 KV: 0 = the keys converted to BF16 MMAs)
  prefill_f8_ = !(f8 && *f8 == '0');
  const char* e = getenv("GLIMMER_GEMV");  // (A/B: 0 = the dequantize + BF16 GEMM path in decode too, 1 = CUDA cores)
  gemv_on_ = !(e && *e == '0');
  gemv_tc_ = !(e && *e == '1');
  if (const char* h = getenv("GLIMMER_DRAFT_HEAD_SCALE"); h && *h) lm_in_scale_ = float(atof(h));
  if (const char* l = getenv("GLIMMER_LANE_ROWS"); l && *l) lane_rows_ = std::max(0, atoi(l));
  if (const char* x = getenv("GLIMMER_LANE_SHARE"); x && *x) lane_share_ = atoi(x) != 0, share_rows_ = atoi(x) > 1 ? atoi(x) : 0;
  if (const char* x = getenv("GLIMMER_SPEC_EXTEND"); x && *x) ext_max_ = std::clamp(atoi(x), 0, kSpecMax - kSpecBlock);
  if (const char* x = getenv("GLIMMER_SPEC_TREE"); x && *x) tree_rows_ = std::clamp(atoi(x), 0, int(kSpecMax));
  if (tree_rows_ == 1) tree_rows_ = 0;
  if (const char* x = getenv("GLIMMER_SPEC_CHAIN"); x && *x) chain_on_ = atoi(x) != 0;
  const char* sg = getenv("GLIMMER_SPEC_GRAPH");
  graphs_on_ = !(sg && *sg == '0');
  clear_graphs();  // (captured with the settings above)
  const char* tc = getenv("GLIMMER_DEC_TC");  // (0: the decode attention on CUDA cores, the earlier numerics)
  set_dec_tc(!(tc && *tc == '0'));
  const char* fn = getenv("GLIMMER_FUSE_NORM");  // (A/B: 0 = the post norms and the next norms as separate kernels)
  fuse_norm_ = !(fn && *fn == '0');
  const char* pw = getenv("GLIMMER_PREFILL_W4A4");  // (0: the prefill projections W4A16, BF16 GEMMs)
  w4a4_ = !(pw && *pw == '0');
  const char* px = getenv("GLIMMER_PREFILL_X2");  // (A/B: two activation terms: 0 none, 1 the o projection, 2 both)
  x2_ = px && *px ? atoi(px) : 1;
  const char* sw = getenv("GLIMMER_PREFILL_SWA");  // (the sliding layers' prefill attention: int8 | fp8 | bf16)
  const std::string swa = sw && *sw ? sw : "int8";
  Q27_CHECK(swa == "int8" || swa == "fp8" || swa == "bf16", "GLIMMER_PREFILL_SWA: int8, fp8 or bf16");
  set_prefill_swa(swa == "int8" ? KvType::INT8 : swa == "fp8" ? KvType::FP8 : KvType::BF16);
  const char* cs = getenv("GLIMMER_PREFILL_CTX_SKIP");  // (0: every prompt chunk into the drafter's context)
  ctx_skip_ = !(cs && *cs == '0');
  const char* en = getenv("GLIMMER_DRAFT_EMBED_NORM");
  draft_embed_norm_ = en && *en == '1';
}

void GlimmerModel::sync() const { Q27_CUDA(cudaStreamSynchronize(s_)); }

GKv GlimmerModel::kv_of(int i) const {
  GKv kv;
  kv.k = kv_k_[i], kv.v = kv_v_[i];
  kv.tree = fwd_tree_;
  if (M::is_global(i)) kv.ktype = gk_type_, kv.vtype = gv_type_;  // (sliding: BF16)
  kv.pages = M::is_global(i) ? gpt_ : spt_;
  if (lanes_fwd_) {  // (a batched step: the lanes' tables in the upload)
    kv.pages = lio_dev_->tables() + (M::is_global(i) ? 0 : size_t(opt_.max_seqs) * max_pages_);
    kv.rlane = lanes_kv_.rlane, kv.lfirst = lanes_kv_.lfirst, kv.lgroup = lanes_kv_.lgroup;
    kv.lane_stride = lanes_kv_.lane_stride, kv.ngroups = lanes_kv_.ngroups, kv.pass_groups = lanes_kv_.pass_groups;
  }
  return kv;
}

void GlimmerModel::lora(const LoraMat& m, const LoraAct& x, int T, float* out, int64_t ld) {
  lora_apply(m, x, T, out, ld, lora_ws_, s_, lanes_fwd_ || wide_fwd_);
}

void GlimmerModel::w4a16(const Fp4Rows& m, const bf16* x, int T, float* out) {
  w4a16_base(m, x, T, out);
  if (m.lora) lora(m.lora, {LoraAct::kBf16, x}, T, out, m.rows);
}

void GlimmerModel::w4a16_base(const Fp4Rows& m, const bf16* x, int T, float* out) {
  if ((T <= kGemvMaxRows || lanes_fwd_ || wide_fwd_) && gemv_on_) {
    (gemv_tc_ ? gemv_fp4_tc : gemv_fp4_bf16)(m, x, T, out, m.rows, s_);
    return;
  }
  const bool qkvg = m.K == M::kHidden;  // (else the o projection)
  if (w4a4_) {
    // (prefill: NVFP4 activations with a scale per row, the weight's scales swizzled per use into w16_; x2: two
    // terms, the second the quantization of what the first left, in the MLP's activation buffers, free here)
    uint8_t* wsf = reinterpret_cast<uint8_t*>(w16_);
    swizzle_sf(m.sf, m.rows, m.K / 16, wsf, s_);
    if (qkvg ? x2_ >= 2 : x2_ >= 1) {
      const int row2 = int(round_up(T, 128));
      quant_fp4_rows(x, m.K, T, m.K, mq_, msf_, rs_, s_, row2);
      gemm_fp4_rows(T, m.rows, m.K, mq_, msf_, rs_, m.w, wsf, m.global, out, s_);
      gemm_fp4_rows(T, m.rows, m.K, mq_ + size_t(row2) * m.K / 2, msf_ + sf_bytes(row2, m.K / 16), rs_, m.w, wsf,
                    m.global, out, s_, true);
      return;
    }
    quant_fp4_rows(x, m.K, T, m.K, aq_, asf_, rs_, s_);
    gemm_fp4_rows(T, m.rows, m.K, aq_, asf_, rs_, m.w, wsf, m.global, out, s_);
    return;
  }
  dequant_fp4_rows(m, 0, m.rows, w16_, s_);
  gemm_bf16(T, m.rows, m.K, x, w16_, m.global, nullptr, 0.f, out, s_);
}

// normed: xb_ already holds the input norm (fused into the previous layer's last kernel). Returns whether aq_ / asf_
// hold the MLP's quantized input (the pre-feedforward norm fused into the post-attention add).
bool GlimmerModel::attn(int i, int T, bool normed) {
  if (w_.gguf) return attn_gg(i, T, normed);
  const auto& L = w_.layers[i];
  if (!normed) norm_bf16(x_, L.in_norm, T, M::kEps, true, xb_, s_);
  w4a16(L.qkvg, xb_, T, p_);
  attend(i, T);
  w4a16(L.o, ob_, T, y_);
  if (fuse_norm_ && (!lanes_fwd_ || T <= 64)) {  // (more rows: the MLP input is quantized in slices of 64)
    post_add_norm_quant(x_, y_, L.post_attn_norm, L.pre_ff_norm, T, L.gate.in_scale, aq_, asf_, s_);
    return true;
  }
  post_norm_add(x_, y_, L.post_attn_norm, T, s_);
  return false;
}

void GlimmerModel::attend(int i, int T) {
  const bool global = M::is_global(i);
  const GKv kv = kv_of(i);
  const int32_t* pos = lanes_fwd_ ? lio_dev_->pos : pos_dev_;
  qk_prep(p_, M::kQkvg, T, pos, !global, kv, q_, s_);
  const float* gate = p_ + (M::kHeads + 2 * M::kKvHeads) * M::kHeadDim;
  if ((T <= kGemvMaxRows || lanes_fwd_ || wide_fwd_) && attn_dec_on_)  // (decode, verify, batched: split over the keys)
    attention_dec(q_, gate, M::kQkvg, T, pos, global ? 0 : M::kWindow, kv, lanes_fwd_ ? lio_host_->lgroup : nullptr,
                  ob_, attn_ws_, s_);
  else if (prefill_fa_)  // (prefill: tensor cores; the long tiles' partials in pf_ws_)
    prefill_attention(q_, gate, M::kQkvg, T, seq_.pos, global ? 0 : M::kWindow, kv, ob_, pf_ws_, s_, prefill_f8_);
  else
    attention(q_, gate, M::kQkvg, T, pos, global ? 0 : M::kWindow, kv, ob_, s_);
}

// Up to 64 rows (and every row of a batched step, 64 at a time) skinny_gg, whose outputs do not depend on the other
// rows; prompt chunks gemm_gg. Parts of different block types go through y_ (T > 1), unused while they run.
void GlimmerModel::gg_mul(const GgRows& m, const int8_t* a, const float2* ds, int T, float* out) {
  const bool few = T <= 64 || lanes_fwd_ || wide_fwd_;
  for (int p = 0; p < m.n; p++) {
    const LinearGg& l = m.part[p];
    const bool direct = m.n == 1 || T == 1;
    float* d = direct ? out + m.row0[p] : y_;
    for (int t0 = 0; t0 < T; t0 += few ? 64 : T) {
      const int8_t* at = a + size_t(t0) * l.in;
      const float2* dt = ds + size_t(t0) * (l.in / 32);
      if (few)
        skinny_gg(l.type, std::min(64, T - t0), l.out, l.in, at, dt, l.w, nullptr, 0.f, d + size_t(t0) * l.out, skinny_ws_,
                  kSkinnyWsBytes, s_);
      else
        gemm_gg(l.type, T, l.out, l.in, at, dt, l.w, nullptr, 0.f, d, s_);
    }
    if (!direct)
      Q27_CUDA(cudaMemcpy2DAsync(out + m.row0[p], size_t(m.rows) * 4, d, size_t(l.out) * 4, size_t(l.out) * 4, size_t(T),
                                 cudaMemcpyDeviceToDevice, s_));
  }
  if (m.lora) lora(m.lora, {LoraAct::kQ8_1, a, nullptr, ds}, T, out, m.rows);
}

// normed: gg_a() / gg_ds() hold the quantized input norm. Leaves the MLP's quantized input there.
bool GlimmerModel::attn_gg(int i, int T, bool normed) {
  const auto& L = w_.layers[i];
  if (!normed) norm_q8(x_, L.in_norm, T, M::kEps, true, gg_a(), gg_ds(), s_);
  gg_mul(L.qkvg_g, gg_a(), gg_ds(), T, p_);
  attend(i, T);
  quant_q8_bf16(ob_, T, M::kHeads * M::kHeadDim, gg_a(), gg_ds(), s_);
  gg_mul(L.o_g, gg_a(), gg_ds(), T, y_);
  post_add_norm_q8(x_, y_, L.post_attn_norm, L.pre_ff_norm, T, M::kEps, gg_a(), gg_ds(), s_);
  return true;
}

bool GlimmerModel::mlp_gg(int i, int T, const bf16* next_norm) {
  const auto& L = w_.layers[i];
  int8_t* q = reinterpret_cast<int8_t*>(mq_);
  float2* ds = reinterpret_cast<float2*>(msf_);
  const int step = lanes_fwd_ ? 64 : kGgMlpRows;
  for (int r0 = 0; r0 < T; r0 += step) {
    const int n = std::min(step, T - r0);
    const int8_t* a = gg_a() + size_t(r0) * M::kHidden;
    const float2* ad = gg_ds() + size_t(r0) * (M::kHidden / 32);
    const float *gate = gu_, *up = gu_ + M::kInter;  // (rows of gate | up)
    int64_t ld = 2 * M::kInter;
    if (L.glu_g.n == 1) {
      gg_mul(L.glu_g, a, ad, n, gu_);
    } else {  // (two block types: a matrix each)
      ld = M::kInter, up = gu_ + size_t(n) * M::kInter;
      for (int p = 0; p < 2; p++) {
        GgRows one;
        one.part[0] = L.glu_g.part[p], one.n = 1, one.rows = M::kInter, one.K = M::kHidden, one.lora = L.lora_glu[p];
        gg_mul(one, a, ad, n, gu_ + size_t(p) * n * M::kInter);
      }
    }
    silu_mul_quant_q8_1(gate, up, ld, n, M::kInter, q, ds, s_);
    gg_mul(L.down_g, q, ds, n, y_ + size_t(r0) * M::kHidden);
  }
  if (!next_norm) {
    post_norm_add(x_, y_, L.post_ff_norm, T, s_);
    return false;
  }
  post_add_norm_q8(x_, y_, L.post_ff_norm, next_norm, T, M::kEps, gg_a(), gg_ds(), s_);
  return true;
}

// x: the tokens' embedding rows (normed: as the first layer reads them). T: at most the rows of a chunk.
void GlimmerModel::embed(const int32_t* ids, int T, float* x, bool normed) {
  if (!w_.gguf) return embed_fp4(w_.embed, ids, T, x, s_, normed);
  embed_gg(w_.embed_type, w_.embed_g, w_.embed_row_bytes, ids, T, reinterpret_cast<uint8_t*>(y_), xb_, x, s_, normed);
}

void GlimmerModel::mlp_rows(int i, int r0, int T) {
  const auto& L = w_.layers[i];
  norm_quant_fp4(x_ + size_t(r0) * M::kHidden, L.pre_ff_norm, T, L.gate.in_scale, aq_, asf_, s_);
  const float ag = L.gate.alpha.alpha[0], au = L.up.alpha.alpha[0];
  skinny_fp4(T, 2 * M::kInter, M::kHidden, aq_, asf_, L.gate_up.w, L.gate_up.sf, L.gate_up.alpha, nullptr, 0.f, gu_,
             skinny_ws_, kSkinnyWsBytes, s_);
  mlp_lora(L.gate_up, aq_, asf_, T, gu_);
  silu_quant_fp4(gu_, T, ag, au, L.down.in_scale, mq_, msf_, s_);
  skinny_fp4(T, M::kHidden, M::kInter, mq_, msf_, L.down.w, L.down.sf, L.down.alpha, nullptr, 0.f,
             y_ + size_t(r0) * M::kHidden, skinny_ws_, kSkinnyWsBytes, s_);
  mlp_lora(L.down, mq_, msf_, T, y_ + size_t(r0) * M::kHidden);
}

void GlimmerModel::mlp_lora(const LinearFp4& l, const uint8_t* q, const uint8_t* sf, int T, float* out) {
  if (l.lora) lora(l.lora, {LoraAct::kFp4, q, sf, nullptr, nullptr, l.in_scale}, T, out, l.out);
}

// quantized: aq_ / asf_ already hold the input (attn's return). next_norm: the next layer's input norm, fused into the
// post-feedforward add (xb_), or null. Returns whether xb_ holds it.
bool GlimmerModel::mlp(int i, int T, bool quantized, const bf16* next_norm) {
  if (w_.gguf) return mlp_gg(i, T, next_norm);
  const auto& L = w_.layers[i];
  if (lanes_fwd_ && T > 64) {  // (a batched step: slices of 64 rows on the decode kernels, each row as in a step alone)
    for (int r0 = 0; r0 < T; r0 += 64) mlp_rows(i, r0, std::min(64, T - r0));
    return post_ff(i, T, next_norm);
  }
  // (the NVFP4 activations are quantized from BF16-rounded values, as the BF16 activations of the vendor's engines)
  if (!quantized) norm_quant_fp4(x_, L.pre_ff_norm, T, L.gate.in_scale, aq_, asf_, s_);
  const float ag = L.gate.alpha.alpha[0], au = L.up.alpha.alpha[0];
  if (T > 64 && (L.gate_up.lora || L.down.lora)) {  // (a slice at a time: gate | up in fp32)
    for (int r0 = 0; r0 < T; r0 += kGgMlpRows) {
      const int n = std::min(int(kGgMlpRows), T - r0);
      const uint8_t *q = aq_ + size_t(r0) * M::kHidden / 2, *sf = asf_ + sf_bytes(r0, M::kHidden / 16);
      float* y = y_ + size_t(r0) * M::kHidden;
      gemm_fp4(n, 2 * M::kInter, M::kHidden, q, sf, L.gate_up.w, L.gate_up.sf, 1.f, nullptr, 0.f, gu_, s_);
      mlp_lora(L.gate_up, q, sf, n, gu_);
      silu_quant_fp4(gu_, n, ag, au, L.down.in_scale, mq_, msf_, s_);
      gemm_fp4(n, M::kHidden, M::kInter, mq_, msf_, L.down.w, L.down.sf, L.down.alpha.alpha[0], nullptr, 0.f, y, s_);
      mlp_lora(L.down, mq_, msf_, n, y);
    }
  } else if (T > 64) {  // (silu(gate) * up NVFP4-quantized in the gate | up GEMM's epilogue, with silu_quant_fp4's roundings)
    gemm_fp4_glu(T, M::kInter, M::kHidden, aq_, asf_, L.gate_up.w, L.gate_up.sf, ag, au, L.down.in_scale, mq_, msf_, s_,
                 true);
    gemm_fp4(T, M::kHidden, M::kInter, mq_, msf_, L.down.w, L.down.sf, L.down.alpha.alpha[0], nullptr, 0.f, y_, s_);
  } else {
    skinny_fp4(T, 2 * M::kInter, M::kHidden, aq_, asf_, L.gate_up.w, L.gate_up.sf, L.gate_up.alpha, nullptr, 0.f, gu_,
               skinny_ws_, kSkinnyWsBytes, s_);
    mlp_lora(L.gate_up, aq_, asf_, T, gu_);
    silu_quant_fp4(gu_, T, ag, au, L.down.in_scale, mq_, msf_, s_);
    skinny_fp4(T, M::kHidden, M::kInter, mq_, msf_, L.down.w, L.down.sf, L.down.alpha, nullptr, 0.f, y_, skinny_ws_,
               kSkinnyWsBytes, s_);
    mlp_lora(L.down, mq_, msf_, T, y_);
  }
  return post_ff(i, T, next_norm);
}

bool GlimmerModel::post_ff(int i, int T, const bf16* next_norm) {
  const auto& L = w_.layers[i];
  if (fuse_norm_ && next_norm) {
    post_add_norm_bf16(x_, y_, L.post_ff_norm, next_norm, T, M::kEps, true, xb_, s_);
    return true;
  }
  post_norm_add(x_, y_, L.post_ff_norm, T, s_);
  return false;
}

void GlimmerModel::chunk(int T, int last_layer) {
  unchain();
  embed(ids_, T, x_);
  if (mm_chunk_) put_image_rows(x_, mm_rows_, T, mm_, s_);
  bool normed = false;
  for (int i = 0; i <= last_layer; i++) {
    const bool quantized = attn(i, T, normed);
    normed = mlp(i, T, quantized, i < last_layer ? w_.layers[i + 1].in_norm : nullptr);
    if (draft_ && ctx_on_)  // (the drafter's context: the outputs of its target layers)
      for (int f = 0; f < ddims::kCtxFeatures; f++)
        if (ddims::kCtxLayers[f] == i)
          rows_bf16(x_, T, M::kHidden, cap_ + size_t(f) * M::kHidden, int64_t(ddims::kCtxFeatures) * M::kHidden, s_);
  }
  if (!lanes_fwd_) add_pos(pos_dev_, T, s_);
}

void GlimmerModel::logits(const float* x_rows, int rows) {
  if (w_.gguf) {
    norm_q8(x_rows, w_.final_norm, rows, M::kEps, false, gg_a(), gg_ds(), s_);
    gg_mul(w_.head_g, gg_a(), gg_ds(), rows, logits_);
    softcap(logits_, int64_t(rows) * M::kVocab, w_.out_mult, s_);
    return;
  }
  norm_bf16(x_rows, w_.final_norm, rows, M::kEps, false, xb_, s_);
  const Fp4Rows& h = w_.lm_head;
  if ((rows <= kGemvMaxRows || lanes_fwd_ || wide_fwd_) && gemv_on_) {
    (gemv_tc_ ? gemv_fp4_tc : gemv_fp4_bf16)(h, xb_, rows, logits_, M::kVocab, s_);
    if (h.lora) lora(h.lora, {LoraAct::kBf16, xb_}, rows, logits_, M::kVocab);
    softcap(logits_, int64_t(rows) * M::kVocab, w_.out_mult, s_);
    return;
  }
  for (int r0 = 0; r0 < M::kVocab; r0 += kHeadSlice) {
    const int n = std::min(kHeadSlice, M::kVocab - r0);
    dequant_fp4_rows(h, r0, n, w16_, s_);
    gemm_bf16(rows, n, M::kHidden, xb_, w16_, h.global, nullptr, 0.f, head_tmp_, s_);
    Q27_CUDA(cudaMemcpy2DAsync(logits_ + r0, size_t(M::kVocab) * 4, head_tmp_, size_t(n) * 4, size_t(n) * 4, rows,
                               cudaMemcpyDeviceToDevice, s_));
  }
  if (h.lora) lora(h.lora, {LoraAct::kBf16, xb_}, rows, logits_, M::kVocab);
  softcap(logits_, int64_t(rows) * M::kVocab, w_.out_mult, s_);
}

// One forward chunk of T tokens at seq_.pos (the pages first; a checkpoint after it when the plan says so).
void GlimmerModel::run(const int32_t* ids, int T) {
  Q27_CHECK(seq_.pos + T <= opt_.max_tokens, "sequence longer than max_tokens");
  ensure_pages(seq_.pos + T);
  upload_ids(ids, T);
  // The drafter's context is a ring of its window: the rows of a prompt chunk before the window of the prompt's end
  // and of every planned checkpoint are left out of it (their K / V would be overwritten unread).
  ctx_on_ = bool(draft_);
  int r0 = 0;
  if (ctx_on_ && ctx_skip_) {
    int first = prompt_end_ - ddims::kWindow;
    for (int p : seq_.plan)
      if (p > seq_.pos) first = std::min(first, p - ddims::kWindow);
    ctx_on_ = seq_.pos + T > first;
    r0 = std::max(0, first - seq_.pos);
  }
  chunk(T);
  mm_chunk_ = false;
  if (ctx_on_) draft_ctx(T, -T, r0);
  ctx_on_ = true;  // (the other forwards: spec steps, batched steps, forward_hidden)
  seq_.pos += T;
  seq_.ids.insert(seq_.ids.end(), ids, ids + T);
  release_behind(seq_);
  while (!seq_.plan.empty() && seq_.plan.front() <= seq_.pos) {
    if (seq_.plan.front() == seq_.pos) save_checkpoint(seq_);
    seq_.plan.erase(seq_.plan.begin());
  }
}

int GlimmerModel::chunk_cut(int T) const {
  for (int p : seq_.plan)
    if (p > seq_.pos) return std::min(T, p - seq_.pos);
  return T;
}

void GlimmerModel::forward_topk(const int32_t* ids, int n, int k,
                                const std::function<void(int, const int32_t*, const float*)>& sink, bool last_only) {
  Q27_CHECK(k >= 1 && k <= 64, "top-k: k 1..64");
  std::vector<int32_t> hid(size_t(kLogitRows) * k);
  std::vector<float> hlp(hid.size());
  prompt_end_ = seq_.pos + n;
  for (int c0 = 0, T = 0; c0 < n; c0 += T) {
    T = chunk_cut(std::min(opt_.prefill_chunk, n - c0));
    const int p0 = seq_.pos;
    run(ids + c0, T);
    const int first = last_only ? (c0 + T == n ? T - 1 : T) : 0;
    for (int r0 = first; r0 < T; r0 += kLogitRows) {
      const int rows = std::min(kLogitRows, T - r0);
      logits(x_ + size_t(r0) * M::kHidden, rows);
      logsoftmax_topk(logits_, rows, M::kVocab, k, topk_ids_, topk_logp_, s_);
      Q27_CUDA(cudaMemcpyAsync(hid.data(), topk_ids_, size_t(rows) * k * 4, cudaMemcpyDeviceToHost, s_));
      Q27_CUDA(cudaMemcpyAsync(hlp.data(), topk_logp_, size_t(rows) * k * 4, cudaMemcpyDeviceToHost, s_));
      sync();
      for (int r = 0; r < rows; r++) sink(p0 + r0 + r, hid.data() + size_t(r) * k, hlp.data() + size_t(r) * k);
    }
  }
  sync();
}

int GlimmerModel::prefill(const int32_t* ids, int n, int budget) {
  prompt_end_ = seq_.pos + n;
  int done = 0;
  while (n - done > opt_.prefill_chunk && done < budget) {
    const int T = chunk_cut(opt_.prefill_chunk);
    run(ids + done, T);
    done += T;
  }
  sync();
  return done;
}

void GlimmerModel::forward_hidden(const int32_t* ids, int n, int layer, float* out) {
  Q27_CHECK(n >= 1 && n <= opt_.prefill_chunk && layer >= -1 && layer < M::kLayers, "forward_hidden: bad arguments");
  reset();
  ensure_pages(n);
  Q27_CUDA(cudaMemcpyAsync(ids_, ids, size_t(n) * 4, cudaMemcpyHostToDevice, s_));
  chunk(n, layer);
  Q27_CUDA(cudaMemcpyAsync(out, x_, size_t(n) * M::kHidden * 4, cudaMemcpyDeviceToHost, s_));
  sync();
  reset();
}

std::string GlimmerModel::memory_report() const {
  std::ostringstream o;
  for (const Pool* p : {&dev_weights_, &kv_, &act_, &vhost_, &ehost_}) {
    if (p->host() && !p->size()) continue;
    o << "pool\t" << p->name() << "\t" << (p->host() ? 1 : 0) << "\t" << p->size() << "\n";
    for (auto& [what, bytes] : p->items()) o << "item\t" << p->name() << "\t" << what << "\t" << bytes << "\n";
  }
  const size_t slots = size_t(ckpt_slots_.max()) * slot_bytes_;
  o << "pool\tstate cache\t1\t" << slots << "\n";
  if (slots) o << "item\tstate cache\tprefix cache sliding windows (STATE_HOST_CACHE)\t" << slots << "\n";
  o << host_pages_report(gpool_);
  o << "slots\t" << ckpt_slots_.max() << "\t" << slot_bytes_ << "\n";
  o << "kvpage\t" << (gkpage_bytes_ + gvpage_bytes_) * M::kGlobalLayers << "\n";
  return o.str();
}

void GlimmerModel::device_memory(int64_t* out) const {
  size_t fr = vram_.free_at_start, tot = vram_.total;
  if (!opt_.plan_only) Q27_CUDA(cudaMemGetInfo(&fr, &tot));
  out[0] = int64_t(fr), out[1] = int64_t(tot), out[2] = int64_t(vram_.free_at_start);
  out[3] = int64_t(vram_.budget);
}

}  // namespace q27
