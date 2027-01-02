#include "model.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>

#include "memory.h"

namespace q27 {

template <class Mt>
size_t gdn_chunk_ws_bytes(int T);
template <class Mt>
void gdn_chunked(const float* q, const float* k, float* v, const float* g, const float* beta, int T, int pos0,
                 float* state, float* o, void* ws, cudaStream_t s, float* snap, int snap_row);
template <class Mt>
void gdn_recurrent(const float* q, const float* k, const float* v, const float* g, const float* beta, int T,
                   float* state, float* o, cudaStream_t s);

using nc::Linear;
using nc::Mx;
using nc::Part;

namespace {
using M = NemoChonk95B;
constexpr int kD = M::kHidden, kE = M::kExperts, kA = M::kExpertsUsed;
constexpr int kStepT = 16;   // tokens up to which the delta rule runs step by step
constexpr int kFewT = 32;    // tokens up to which each expert assignment is a product of its own
constexpr double kGiB = 1073741824.0;
constexpr size_t kServerRam = size_t(3) << 30;  // host memory better left to the server's processes and the prefix cache
}  // namespace

NemoChonkModel::NemoChonkModel(const Options& opt)
    : opt_(opt), max_tokens_(int(round_up(opt.max_tokens, kPageTokens))), chunk_(opt.prefill_chunk) {
  Q27_CHECK(opt.max_tokens >= 16 && chunk_ >= 64 && chunk_ % 64 == 0 && chunk_ <= kMaxPass,
            "max_tokens >= 16, prefill_chunk a multiple of 64 up to 16384");
  Q27_CUDA(cudaStreamCreateWithFlags(&s_, cudaStreamNonBlocking));
  size_t tot0 = 0;
  Q27_CUDA(cudaMemGetInfo(&free_at_start_, &tot0));
  const auto t0 = std::chrono::steady_clock::now();
  configure();
  w_ = std::make_unique<nc::Weights>(opt_.path);
  const std::string mb = "blk." + std::to_string(M::kLayers) + ".";
  const char* nd = getenv("NEMOCHONK_DRAFTS");
  const bool dflash = !opt_.draft_dir.empty();
  drafts_ = dflash ? 0 : std::clamp(nd && *nd ? atoi(nd) : M::kDrafts, 0, M::kDrafts);
  if (drafts_ > 0) w_->add_mtp(opt_.path);
  if (!w_->has(mb + "nextn.eh_proj.weight")) drafts_ = 0;
  const char* lk = getenv("NEMOCHONK_LOOKUP");
  lookup_on_ = (drafts_ > 0 || dflash) && (!lk || !*lk || atoi(lk) != 0);
  const int blocks = M::kLayers + (drafts_ > 0);
  layers_.resize(size_t(blocks));
  for (int i = 0; i < blocks; i++) load_layer(i);
  if (drafts_ > 0) {
    mtp_ = &layers_.back();
    load_mat({mb + "nextn.eh_proj.weight"}, eh_);
    enorm_ = load_f32(mb + "nextn.enorm.weight", kD), hnorm_ = load_f32(mb + "nextn.hnorm.weight", kD);
    mtp_norm_ = load_f32(mb + "nextn.shared_head_norm.weight", kD);
  }
  if (dflash) load_drafter(), drafts_ = ddims::kDraft;
  head_norm_ = load_f32("output_norm.weight", kD);
  const std::vector<float> r = w_->f32("hc_head_read.weight", M::kStreams);
  std::copy(r.begin(), r.end(), head_read_);
  load_mat({"output.weight"}, lm_head_);
  const char* sf = getenv("NEMOCHONK_SIFT");
  if ((!sf || !*sf || atoi(sf) != 0) && lm_head_.size() == 1 &&
      (lm_head_[0].l.mx ? lm_head_[0].l.f == Mx::W8 : nc::sift_takes(lm_head_[0].l.gt))) {
    const std::vector<float> n0 = w_->f32("output_norm.weight", kD);
    const std::vector<float> n1 = drafter_ ? drafter_->norm_weight() : drafts_ > 0 ? w_->f32(mb + "nextn.shared_head_norm.weight", kD) : n0;
    const float* norms[2] = {n0.data(), n1.data()};
    uint8_t* mem = dalloc_t<uint8_t>(nc::sift_bytes(), "output matrix, 2-bit copy");
    sift_ = nc::sift_build(lm_head_[0].l.w, lm_head_[0].l.mx ? nullptr : &lm_head_[0].l.gt, mem, dalloc_t<uint8_t>(nc::sift_ws_bytes(), "output matrix, 2-bit copy"), norms, 2, s_);
  }
  host_ram_check(size_t(M::kVocab) * kD * 2, "the token embedding");
  Q27_CUDA(cudaHostAlloc(reinterpret_cast<void**>(&embed_h_), size_t(M::kVocab) * kD * 2, cudaHostAllocMapped));
  w_->embedding(embed_h_, M::kVocab, kD, s_);
  void* dp = nullptr;
  Q27_CUDA(cudaHostGetDevicePointer(&dp, embed_h_, 0));
  embed_ = static_cast<const bf16*>(dp);
  log("nemochonk: %.2f GiB of dense weights in VRAM", dev_bytes_ / kGiB);
  init_vision();
  alloc_buffers();
  place_experts();
  configure();
  w_->drop_cache();
  w_.reset();
  reset();
  size_t fr = 0;
  Q27_CUDA(cudaMemGetInfo(&fr, &tot0));
  log("nemochonk: loaded in %.0f s; %.2f GiB of VRAM allocated, %.2f of %.2f GiB free",
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), dev_bytes_ / kGiB, fr / kGiB,
      free_at_start_ / kGiB);
}

NemoChonkModel::~NemoChonkModel() {
  if (s_) cudaStreamSynchronize(s_);
  tier_.reset();
  clear_graphs();
  for (char* p : ckpt_slots_.memory()) cudaFreeHost(p);
  free_host_pages(pool_);
  if (mask_host_) cudaFreeHost(mask_host_);
  if (lp_) cudaFreeHost(lp_);
  if (prob_) cudaFreeHost(prob_);
  if (lattice_) cudaFreeHost(lattice_);
  if (trees_) cudaFreeHost(trees_);
  for (void* p : {static_cast<void*>(io_), static_cast<void*>(keep_), static_cast<void*>(tok_), static_cast<void*>(draft_)})
    if (p) cudaFreeHost(p);
  for (void* p : owned_) cudaFree(p);
  if (embed_h_) cudaFreeHost(embed_h_);
  if (mm_host_) cudaFreeHost(mm_host_);
  if (ex_host_) cudaFreeHost(ex_host_);
  if (ids_h_) cudaFreeHost(ids_h_);
  if (pass_) cudaFreeHost(pass_);
  if (s_) cudaStreamDestroy(s_);
}

void* NemoChonkModel::dalloc(size_t bytes, const char* what) {
  void* p = nullptr;
  bytes = size_t(round_up(int64_t(bytes), 256));
  size_t fr = 0, tot = 0;
  Q27_CUDA(cudaMemGetInfo(&fr, &tot));
  // (WDDM would silently spill into shared memory instead of failing)
  Q27_CHECK(bytes + (size_t(256) << 20) <= fr, std::string("out of VRAM: ") + what + " needs " +
                                                   std::to_string(bytes >> 20) + " MiB, " + std::to_string(fr >> 20) + " MiB free");
  Q27_CUDA(cudaMalloc(&p, bytes));
  owned_.push_back(p);
  dev_bytes_ += bytes;
  items_.emplace_back(what, bytes);
  return p;
}

// ---------------------------------------------------------------- loading

const float* NemoChonkModel::load_f32(const std::string& name, int64_t n) {
  const std::vector<float> v = w_->f32(name, n);
  float* d = dalloc_t<float>(size_t(n), name.c_str());
  Q27_CUDA(cudaMemcpy(d, v.data(), size_t(n) * 4, cudaMemcpyHostToDevice));
  return d;
}

// The matrices of one input: neighbours of one format in one device matrix (one product).
void NemoChonkModel::load_mat(const std::vector<std::string>& names, Mat& m) {
  int at = 0;
  for (size_t j = 0; j < names.size();) {
    Piece p;
    p.l = w_->info(names[j]);
    p.at = at;
    std::vector<int> rows{p.l.N};
    size_t e = j + 1;
    for (; e < names.size() && rows.back() % 16 == 0; e++) {
      const Linear o = w_->info(names[e]);
      if (!o.same_format(p.l)) break;
      rows.push_back(o.N);
    }
    int total = 0;
    for (int r : rows) total += r;
    p.n = total;
    p.l.N = int(round_up(total, 16));
    if (!p.l.mx) p.l.N = int(round_up(total, 32));
    uint8_t* d = static_cast<uint8_t*>(dalloc(size_t(p.l.bytes()), names[j].c_str()));
    p.l.w = d;
    int r0 = 0;
    for (size_t k = j; k < e; k++) {
      const int n = rows[k - j], pad = k + 1 == e ? p.l.N - r0 : n;
      w_->load(names[k], pad, d + (p.l.mx ? nc::mx_bytes(p.l.f, r0, p.l.K) : gg_tiled_bytes(p.l.gt, r0, p.l.K)), s_);
      r0 += n;
    }
    m.push_back(p);
    at += total, j = e;
  }
}

void NemoChonkModel::load_port(const std::string& pre, Port& p) {
  const auto r = w_->f32(pre + "_read.weight", M::kStreams), w = w_->f32(pre + "_write.weight", M::kStreams),
             x = w_->f32(pre + "_mix.weight", M::kStreams * M::kStreams);
  std::copy(r.begin(), r.end(), p.read), std::copy(w.begin(), w.end(), p.write), std::copy(x.begin(), x.end(), p.mix);
}

void NemoChonkModel::load_layer(int i) {
  Layer& L = layers_[size_t(i)];
  const std::string p = "blk." + std::to_string(i) + ".";
  L.gdp = w_->has(p + "ssm_a.weight");
  L.moe = w_->has(p + "ffn_up_exps.weight");
  L.mlp = !L.moe && w_->has(p + "ffn_up.weight");
  const bool mtp = i >= M::kLayers;  // (one stream: no residual ports)
  if (!mtp) load_port(p + "hc_attn", L.mixer);
  L.norm = load_f32(p + "attn_norm.weight", kD);
  if (L.gdp) {
    L.state = gdps_++;
    load_mat({p + "attn_q.weight", p + "attn_k.weight", p + "attn_v.weight", p + "attn_gate.weight"}, L.in);
    load_mat({p + "ssm_alpha.weight"}, L.ab), load_mat({p + "ssm_beta.weight"}, L.ab);
    L.ab[1].at = M::kKHeads;
    L.conv_w = load_f32(p + "ssm_conv1d.weight", int64_t(M::kConvDim) * M::kConvK);
    L.a = load_f32(p + "ssm_a.weight", M::kKHeads), L.dt = load_f32(p + "ssm_dt.bias", M::kKHeads);
    L.o_norm = load_f32(p + "ssm_norm.weight", M::kGv);
  } else {
    L.state = mqas_++;
    load_mat({p + "attn_q.weight", p + "attn_k.weight", p + "attn_v.weight"}, L.in);
    load_mat({p + "indexer.attn_k.weight"}, L.idx_k), load_mat({p + "indexer.attn_q_b.weight"}, L.idx_q);
    load_mat({p + "indexer.proj.weight"}, L.idx_w);
    L.ikn_w = load_f32(p + "indexer.k_norm.weight", M::kIdxDim), L.ikn_b = load_f32(p + "indexer.k_norm.bias", M::kIdxDim);
    L.iqn_w = load_f32(p + "indexer.q_norm.weight", kD), L.iqn_b = load_f32(p + "indexer.q_norm.bias", kD);
  }
  load_mat({p + "attn_output.weight"}, L.out);
  if (!L.moe && !L.mlp) return;
  if (!mtp) load_port(p + "hc_ffn", L.ff);
  L.ff_norm = load_f32(p + "ffn_norm.weight", kD);
  const std::string x = L.moe ? "_shexp.weight" : ".weight";
  load_mat({p + "ffn_up" + x}, L.up), load_mat({p + "ffn_down" + x}, L.down);
  if (!L.moe) return;
  if (!mtp) {
    const auto r = w_->f32(p + "hc_moe_read.weight", M::kStreams);
    std::copy(r.begin(), r.end(), L.moe_read);
  }
  load_mat({p + "ffn_gate_inp.weight"}, L.gate);
  load_mat({p + "ffn_latent_down.weight"}, L.lat_down), load_mat({p + "ffn_latent_up.weight"}, L.lat_up);
  L.bias = load_f32(p + "exp_probs_b.bias", kE);
  L.pre_norm = load_f32(p + "ffn_pre_exp_norm.weight", kD), L.routed_norm = load_f32(p + "ffn_routed_norm.weight", M::kLatent);
  for (int d = 0; d < 2; d++) {
    L.ex[d] = w_->info(p + (d ? "ffn_down_exps.weight" : "ffn_up_exps.weight"));
    Q27_CHECK(L.ex[d].N == (d ? M::kLatent : M::kExpertInter) && L.ex[d].K == (d ? M::kExpertInter : M::kLatent),
              p + "ffn_*_exps.weight: unexpected shape");
  }
}

size_t NemoChonkModel::scratch_need(int pass) const {
  if (passes_ && pass > kChunk) return std::max(scratch_need(kChunk), pass_need(pass));
  const size_t T = size_t(pass);
  // The largest phase: the experts' hidden rows of a chunk (fp32 products, then their activations), the GDP's steps, the
  // cell selection, or the lm_head's partials.
  const size_t A = T * kA;
  const size_t experts = passes_ ? pass_need(pass) : A * (size_t(M::kExpertInter) * 11 + size_t(M::kLatent) * 4) + T * kD * 24;
  const size_t R = M::kUpdates, steps = T * R;
  const size_t gdp = T * (size_t(M::kGdpIn) * 4 * 2 + size_t(kD) * 24 + 4096) +
                     steps * (2 * size_t(M::kQ) + 2 * size_t(M::kGv) + 64) * 4 + gdn_chunk_ws_bytes<M>(int(steps));
  const size_t mqa = T * (size_t(kD) * 40 + size_t(M::kIdxTopK) * 4 + 4608 * 8) + nc::select_ws_bytes(int(T), max_tokens_) +
                     nc::attention_ws_bytes(int(T));
  const size_t head = size_t(kHeadRows) * (size_t(M::kVocab) * 4 * 6 + size_t(kD) * 24);
  return std::max({experts, gdp, mqa, head, tower_ ? nc::vision_ws_bytes(nc::pv::kMaxPatches) : 0}) + (size_t(16) << 20);
}

// routed_pass's: its rows' choices and results, and the larger of the parts beside them.
size_t NemoChonkModel::pass_need(int T) const {
  const size_t t = size_t(T), A = t * kA, D = size_t(kD), rows = std::min<size_t>(A, kExpertRows);
  size_t eb = 0;
  for (const Layer& L : layers_)
    if (L.moe) eb = std::max(eb, size_t(L.ex[0].bytes() + L.ex[1].bytes()));
  // (rows in q8_1: fp32 and the codes, 5.25 bytes a value; MXFP8 and the like: 2 at most)
  const size_t gg = lm_head_.empty() || lm_head_[0].l.mx ? 0 : 4;
  const size_t kept = A * (16 + size_t(M::kLatent) * 4) + t * size_t(M::kLatent) * (2 + gg) + (size_t(1) << 20);
  const size_t before = t * (D * (4 + gg) + (size_t(kE) + size_t(M::kLatent)) * 4), after = t * (size_t(M::kLatent) * (4 + gg) + D * 4);
  return kept + std::max({before, after, rows * size_t(M::kExpertInter) * 6 + kStaged * eb * 3 / 2});
}

// VRAM of a pass's buffers.
size_t NemoChonkModel::chunk_bytes(int chunk) const {
  const size_t T = size_t(chunk);
  const size_t rows = passes_ ? std::min<size_t>(T, kChunk) : T;
  return drafter_chunk_bytes(chunk) + scratch_need(chunk) + ((rows + 1) * kD + T * M::kStreams * kD + T * kD + T) * 4;
}

void NemoChonkModel::alloc_buffers() {
  stride_ = int64_t(gdps_) * (nc::kConvState + nc::kSsmState) + (drafter_ ? int64_t(drafter_->ring_layers_bytes() / 2) : int64_t(nc::kStepRows) * kD);
  slots_ = static_cast<float*>(dalloc(state_bytes() * size_t(opt_.max_seqs), "GDP states"));
  areas_.resize(size_t(opt_.max_seqs - 1));
  // (the experts took what host memory there was: past a few slots, some is left for the server)
  ckpts_.set_interval(opt_.checkpoint_interval);
  ckpt_slots_.init(int(opt_.state_cache_gib * kGiB / double(state_bytes())), [this](int have) {
    constexpr int kFewSlots = 12;
    constexpr size_t kRoom = size_t(3) << 29;
    return host_alloc_optional(state_bytes(), cudaHostAllocDefault, "another prefix cache slot (STATE_HOST_CACHE)",
                               have < kFewSlots ? 0 : kRoom);
  });
  pages_ = max_tokens_ / kPageTokens;
  Q27_CHECK(opt_.kv != KvType::BF16, "NemoChonk's KV cache is FP8, NVFP4 or FP8 K with NVFP4 V");
  kvl_ = nc::kv_layout(opt_.kv);
  // (the pool: one full sequence at least; with other sequences or checkpoints 32K tokens more, and page 0)
  const int more = opt_.max_seqs > 1 || ckpt_slots_.max() > 0 ? 32768 : 0;
  const int pool = std::max(pages_, (opt_.kv_pool_tokens > 0 ? opt_.kv_pool_tokens : max_tokens_ + more) / kPageTokens) + 1;
  pool_.init(pool);
  if (ckpt_slots_.max() > 0) init_host_pages(pool_, size_t(mqas_) * size_t(kvl_.bytes));
  kv_ = dalloc_t<uint8_t>(size_t(mqas_) * size_t(pool) * size_t(kvl_.bytes), "KV cache");
  const size_t rows = size_t(opt_.max_seqs);
  pt_ = dalloc_t<int>(rows * size_t(pages_), "page table");
  Q27_CUDA(cudaMemset(pt_, 0, rows * size_t(pages_) * 4));
  seq_.pages.assign(size_t(pages_), 0);
  for (size_t a = 0; a < areas_.size(); a++) areas_[a].seq.pages.assign(size_t(pages_), 0), areas_[a].seq.slot = int(a) + 1;
  // Decode steps
  auto pinned = [](auto*& p, size_t n) { Q27_CUDA(cudaHostAlloc(reinterpret_cast<void**>(&p), n * sizeof(*p), cudaHostAllocDefault)); };
  pinned(io_, 1), pinned(keep_, kMaxLanes), pinned(tok_, nc::kStepRows), pinned(draft_, size_t(M::kDrafts) * kMaxLanes);
  Q27_CUDA(cudaHostAlloc(reinterpret_cast<void**>(&prob_), 4, cudaHostAllocMapped));
  Q27_CUDA(cudaHostGetDevicePointer(reinterpret_cast<void**>(&prob_d_), prob_, 0));
  io_d_ = dalloc_t<Io>(1, "decode steps"), keep_d_ = dalloc_t<int32_t>(kMaxLanes, "decode steps");
  tok_d_ = dalloc_t<int32_t>(nc::kStepRows, "decode steps");
  counters_ = dalloc_t<int32_t>(kCounters, "decode steps");
  Q27_CUDA(cudaMemset(counters_, 0, size_t(kCounters) * 4));
  flow_ctl_ = dalloc_t<int32_t>(size_t(kFlows) * nc::Flow::kCtl, "decode steps");
  draft_d_ = dalloc_t<int32_t>(size_t(M::kDrafts) * kMaxLanes, "decode steps");
  rep_rows_ = lookup_on_ || drafter_ ? nc::kStepRows : max_lanes() * (1 + drafts_);
  const size_t rr = size_t(gdps_) * size_t(rep_rows_), rs = rr * M::kUpdates;
  rep_x_ = dalloc_t<float>(rr * M::kGdpIn, "decode steps");
  rep_k_ = dalloc_t<float>(rs * M::kQ, "decode steps"), rep_v_ = dalloc_t<float>(rs * M::kGv, "decode steps");
  rep_g_ = dalloc_t<float>(rs * M::kKHeads, "decode steps"), rep_b_ = dalloc_t<float>(rs * M::kKHeads, "decode steps");
  mtp_x_ = dalloc_t<float>(size_t(kMaxLanes) * kD, "MTP"), mtp_r_ = dalloc_t<float>(size_t(kMaxLanes) * kD, "MTP");
  mtp_h_ = dalloc_t<float>(size_t(kMaxLanes) * kD, "MTP");
  pen_ = dalloc_t<uint32_t>(rows * M::kVocab, "sampling"), bias_ = dalloc_t<BiasList>(rows, "sampling");
  mask_dev_ = dalloc_t<uint32_t>(size_t(kMaskRows) * kMaskWords, "sampling");
  lpv_ = dalloc_t<float>(kMaxTopLogprobs, "sampling"), lpi_ = dalloc_t<int32_t>(kMaxTopLogprobs, "sampling");
  lp_dev_ = dalloc_t<Logprobs>(kMaxLanes, "sampling");
  Q27_CUDA(cudaHostAlloc(reinterpret_cast<void**>(&mask_host_), size_t(kMaskRows) * kMaskWords * 4, cudaHostAllocDefault));
  Q27_CUDA(cudaHostAlloc(reinterpret_cast<void**>(&lp_), kMaxLanes * sizeof(Logprobs), cudaHostAllocDefault));
  Q27_CUDA(cudaMemset(pen_, 0, rows * M::kVocab * 4));
  Q27_CUDA(cudaMemset(bias_, 0, rows * sizeof(BiasList)));
  logits_ = dalloc_t<float>(size_t(kHeadRows) * M::kVocab, "logits");
  top_i_ = dalloc_t<int32_t>(size_t(kHeadRows) * 64, "top-k"), top_l_ = dalloc_t<float>(size_t(kHeadRows) * 64, "top-k");
  // The prompt chunks'. When the experts would not fit in host memory beside them, shorter chunks leave them more VRAM.
  w_->free_stage();
  size_t fr = 0, tot = 0;
  Q27_CUDA(cudaMemGetInfo(&fr, &tot));
  auto fits = [&](size_t more) {
    const size_t n = chunk_bytes(chunk_);
    return n < fr && host_ram_fits(split_experts(fr - n).host() + more);
  };
  passes_ = true;
  for (const Layer& L : layers_)
    if (L.moe) passes_ = passes_ && (L.ex[0].mx ? L.ex[0].f == Mx::W4 && L.ex[1].mx && L.ex[1].f == Mx::W4 : !L.ex[1].mx);
  if (!passes_) chunk_ = std::min(chunk_, 2048);
  const int asked = chunk_;
  // (passes of 4096 tokens take little more than chunks: 0.2 GiB)
  while (chunk_ >= (passes_ ? 8192 : 2048) && !fits(kServerRam)) chunk_ /= 2;
  while (chunk_ >= 512 && !fits(0)) chunk_ /= 2;
  if (!fits(0)) chunk_ = asked;  // (place_experts says what is missing)
  if (chunk_ != asked) log("nemochonk: prompts in passes of %d tokens instead of %d: host memory is short", chunk_, asked);
  const size_t T = size_t(chunk_);
  scratch_bytes_ = scratch_need(chunk_);
  if (drafter_) alloc_drafter(chunk_);
  hid_ = dalloc_t<float>((passes_ ? std::min<size_t>(T, kChunk) + 1 : T + 1) * kD, "MTP");
  if (passes_) Q27_CUDA(cudaHostAlloc(reinterpret_cast<void**>(&pass_), sizeof(PassHost), cudaHostAllocDefault));
  ids_d_ = dalloc_t<int32_t>(T, "token ids");
  h_ = dalloc_t<float>(T * M::kStreams * kD, "residual"), routed_ = dalloc_t<float>(T * kD, "routed output");
  Q27_CUDA(cudaHostAlloc(reinterpret_cast<void**>(&ids_h_), T * 4, cudaHostAllocDefault));
  scratch_ = dalloc_t<uint8_t>(scratch_bytes_, "scratch");
  log("nemochonk: KV %s %.2f GiB (%d tokens), buffers %.2f GiB", opt_.kv == KvType::FP8 ? "fp8" : opt_.kv == KvType::NVFP4 ? "nvfp4" : "fp8k_nvfp4v",
      double(mqas_) * pool * kvl_.bytes / kGiB, (pool - 1) * kPageTokens,
      (scratch_bytes_ + T * kD * 16 + size_t(kHeadRows) * M::kVocab * 4) / kGiB);
}

// ---------------------------------------------------------------- products

void* NemoChonkModel::scratch(size_t bytes) {
  void* p = scratch_ + used_;
  used_ += size_t(round_up(int64_t(bytes), 256));
  peak_ = std::max(peak_, used_);
  Q27_CHECK(used_ <= scratch_bytes_, "nemochonk: the scratch is too small");
  return p;
}

unsigned NemoChonkModel::needs(const Linear& l) { return !l.mx ? unsigned(kQ8) : l.f == Mx::B16 ? unsigned(kBf16) : l.f == Mx::W4 ? unsigned(kMi8) : unsigned(kMx8); }
unsigned NemoChonkModel::needs(const Mat& m) {
  unsigned n = 0;
  for (const Piece& p : m) n |= needs(p.l);
  return n;
}

NemoChonkModel::In NemoChonkModel::in(int T, int K, unsigned need) {
  In x;
  const size_t n = size_t(T) * size_t(K);
  x.K = K;
  if (need & (kF32 | kQ8)) x.o.x = static_cast<float*>(scratch(n * 4));
  if (need & kMx8) x.o.a.q = static_cast<uint8_t*>(scratch(n)), x.o.a.e = static_cast<uint8_t*>(scratch(n / 32));
  if (need & kBf16) x.o.a.b = static_cast<bf16*>(scratch(n * 2));
  if (need & kMi8) x.o.a.i = static_cast<int8_t*>(scratch(n)), x.o.a.ie = static_cast<uint8_t*>(scratch(n / 32));
  if (need & kQ8) x.q8 = static_cast<int8_t*>(scratch(n)), x.ds = static_cast<float2*>(scratch(n / 32 * 8));
  return x;
}

NemoChonkModel::In NemoChonkModel::in_step(int T, int K, unsigned need) {
  In x = in(T, K, need & ~unsigned(kQ8));
  const size_t n = size_t(T) * size_t(K);
  if (need & kQ8) x.q8 = x.o.g = static_cast<int8_t*>(scratch(n)), x.ds = x.o.gs = static_cast<float2*>(scratch(n / 32 * 8));
  return x;
}

void NemoChonkModel::ready(const In& x, int T) {
  if (x.q8) quant_q8_1(x.o.x, x.K, T, x.K, x.q8, x.ds, s_);
}

Part NemoChonkModel::mul(const Linear& l, const In& x, int T, int row0) {
  Part p;
  p.rows = T, p.N = l.N;
  const int64_t r = int64_t(row0) * x.K;
  if (l.mx) {
    float* d = static_cast<float*>(scratch(size_t(nc::mx_splits(l.f, T, l.K)) * size_t(T) * size_t(l.N) * 4));
    nc::MxAct a = x.o.a;
    if (a.q) a.q += r, a.e += r / 32;
    if (a.b) a.b += r;
    if (a.i) a.i += r, a.ie += r / 32;
    p.splits = nc::mx_gemm(l.f, T, l.N, l.K, a, l.w, d, s_);
    p.p = d;
    return p;
  }
  float* d = static_cast<float*>(scratch(size_t(T) * size_t(l.N) * 4));
  if (T <= 64 && !in_pass_) {
    const size_t ws = size_t(gg_splits(l.N, l.K)) * size_t(T) * size_t(l.N) * 4;
    skinny_gg(l.gt, T, l.N, l.K, x.q8 + r, x.ds + r / 32, l.w, nullptr, 0.f, d, scratch(ws), ws, s_);
  } else {
    gemm_gg(l.gt, T, l.N, l.K, x.q8 + r, x.ds + r / 32, l.w, nullptr, 0.f, d, s_);
  }
  p.p = d;
  return p;
}

Part NemoChonkModel::mul(const Mat& m, const In& x, int T) {
  if (m.size() == 1) return mul(m[0].l, x, T);
  Part p;
  p.rows = T;
  for (const Piece& q : m) p.N = std::max(p.N, q.at + q.n);
  float* d = static_cast<float*>(scratch(size_t(T) * size_t(p.N) * 4));
  for (const Piece& q : m) {
    const Part y = mul(q.l, x, T);
    nc::copy_cols(y, q.n, d, p.N, q.at, s_);
  }
  p.p = d;
  return p;
}

const float* NemoChonkModel::dense(const Part& p) {
  if (p.splits == 1) return p.p;
  nc::Out o;
  o.x = static_cast<float*>(scratch(size_t(p.rows) * size_t(p.N) * 4));
  nc::reduce(p, false, o, s_);
  return o.x;
}

// ---------------------------------------------------------------- forward

nc::ExpertLink NemoChonkModel::expert_link(const Layer& L) const {
  nc::ExpertLink k = tier_->link(L.at);
  k.layer = L.at, k.tab = L.tab[0], k.host = ex_host_, k.host_bytes = ex_host_bytes_;
  return k;
}

void NemoChonkModel::expect(int first, int count, int T) {
  if (tier_ && T <= kFewT) tier_->check(), tier_->expect(first, count, T, s_);
}

NemoChonkModel::Routed NemoChonkModel::routed_begin(const Layer& L, const In& x, int T) {
  const int A = T * kA;
  const Linear &gate = L.gate[0].l, &lower = L.lat_down[0].l;
  auto fits = [](const Linear& l) { return l.mx ? l.f == Mx::B16 : nc::step_gg_type(l.gt); };
  if (T <= kFewT && !L.ex[0].mx && !L.ex[1].mx && fits(L.ex[0]) && fits(L.ex[1]) && L.gate.size() == 1 && L.lat_down.size() == 1 && fits(gate) && fits(lower)) {
    nc::Flow f;
    Chosen c = choose(f, L, x, T, -1, true);
    experts(f, L, c, T, false, true), experts(f, L, c, T, true, true);
    int32_t* ctl = flow_ctl_ + (kFlows - 1) * nc::Flow::kCtl;
    Q27_CUDA(cudaMemsetAsync(ctl, 0, size_t(nc::Flow::kCtl) * 4, s_));
    f.launch(ctl, s_);
    Routed r;
    r.y.p = c.y, r.y.rows = A, r.y.N = M::kLatent, r.ids = c.ids, r.w = c.w, r.cpu = tier_ != nullptr;
    return r;
  }
  int32_t* eids = static_cast<int32_t*>(scratch(size_t(A) * 4));
  float* ew = static_cast<float*>(scratch(size_t(A) * 4));
  nc::route(mul(L.gate, x, T), L.bias, T, eids, ew, s_);
  const Linear &up = L.ex[0], &dn = L.ex[1];
  const bool cpu = tier_ && T <= kFewT;
  Q27_CHECK(cpu || !tier_ || !passes_, "routed_begin: more rows than a step's");  // (those are a pass's)
  if (exchange_ && adapt_)
    nc::exchange_experts(eids, T, L.tab[0], up.bytes(), up.bytes() + dn.bytes(), ex_host_, expert_ram_,
                         prio_ + size_t(L.at) * size_t(kE), exchange_ + L.at, s_);
  In lat = in(T, M::kLatent, needs(up));
  nc::reduce(mul(L.lat_down, x, T), false, lat.o, s_);
  ready(lat, T);
  if (cpu) {
    nc::Out rows = lat.o;
    rows.g = lat.q8, rows.gs = lat.ds;
    nc::publish(eids, rows, T, expert_link(L), s_);
  }
  Part y;
  y.rows = A, y.N = M::kLatent;
  int32_t* slot = nullptr;
  if (T <= kFewT && up.mx && dn.mx) {
    Part u;
    u.rows = A, u.N = M::kExpertInter;
    float* up_p = static_cast<float*>(scratch(size_t(nc::mx_splits(up.f, 1, up.K)) * size_t(A) * size_t(up.N) * 4));
    u.splits = nc::mx_experts_each(up.f, A, up.N, up.K, lat.o.a, kA, eids, L.tab[0], up_p, s_, false,
                                   cpu ? ex_host_ : nullptr, cpu ? ex_host_bytes_ : 0), u.p = up_p;
    In mid = in(A, M::kExpertInter, needs(dn));
    nc::reduce(u, true, mid.o, s_);
    float* dn_p = static_cast<float*>(scratch(size_t(nc::mx_splits(dn.f, 1, dn.K)) * size_t(A) * size_t(dn.N) * 4));
    y.splits = nc::mx_experts_each(dn.f, A, dn.N, dn.K, mid.o.a, 1, eids, L.tab[1], dn_p, s_, dn.f == nc::Mx::W4,
                                   cpu ? ex_host_ : nullptr, cpu ? ex_host_bytes_ : 0), y.p = dn_p;
  } else {
    slot = static_cast<int32_t*>(scratch(size_t(A) * 4));
    int32_t* map = static_cast<int32_t*>(scratch(size_t(A) * 4));
    const bool mx = up.mx && dn.mx;
    // (a step's few rows an expert: small tiles, each row's sums the same whatever shares its tile)
    const bool few = T <= kFewT;
    const int tr = mx ? nc::kMxGroupRows : few ? gg_moe_vec_tile_rows() : gg_moe_tile_rows();
    const int nt = mx ? nc::group_tiles(A, tr) : few ? gg_moe_vec_tiles(A, kE) : gg_moe_tiles(A, kE);
    auto gg = [&](const Linear& l, const int8_t* q, const float2* ds, const int4* tiles_of, const uint8_t* const* tab, float* d) {
      if (few) gg_moe_grouped_vec_down(l.gt, A, kE, l.N, l.K, q, ds, tiles_of, nullptr, d, s_, tab);
      else gg_moe_grouped(l.gt, A, kE, l.N, l.K, q, ds, tiles_of, nullptr, d, s_, tab);
    };
    int4* tiles = static_cast<int4*>(scratch(size_t(nt) * sizeof(int4)));
    nc::group(eids, A, tr, nt, slot, map, tiles, s_, cpu ? expert_link(L) : nc::ExpertLink{});
    float* u = static_cast<float*>(scratch(size_t(A) * M::kExpertInter * 4));
    if (up.mx) {
      nc::mx_experts_grouped(up.f, nt, up.N, up.K, lat.o.a, map, tiles, L.tab[0], u, s_);
    } else {
      int8_t* gq = static_cast<int8_t*>(scratch(size_t(A) * M::kLatent));
      float2* gs = static_cast<float2*>(scratch(size_t(A) * (M::kLatent / 32) * 8));
      nc::gather_q8(lat.q8, lat.ds, map, A, M::kLatent, gq, gs, s_);
      gg(up, gq, gs, tiles, L.tab[0], u);
    }
    Part up_out;
    up_out.p = u, up_out.rows = A, up_out.N = M::kExpertInter;
    In mid;
    mid.K = M::kExpertInter;
    if (dn.mx) {
      mid = in(A, M::kExpertInter, needs(dn));
    } else {  // (fp32 in place, then q8_1)
      mid.o.x = u;
      mid.q8 = static_cast<int8_t*>(scratch(size_t(A) * M::kExpertInter));
      mid.ds = static_cast<float2*>(scratch(size_t(A) * (M::kExpertInter / 32) * 8));
    }
    nc::reduce(up_out, true, mid.o, s_);
    ready(mid, A);
    float* d = static_cast<float*>(scratch(size_t(A) * M::kLatent * 4));
    if (dn.mx) nc::mx_experts_grouped(dn.f, nt, dn.N, dn.K, mid.o.a, nullptr, tiles, L.tab[1], d, s_, dn.f == nc::Mx::W4);
    else gg(dn, mid.q8, mid.ds, tiles, L.tab[1], d);
    y.p = d;
  }
  return {y, slot, eids, ew, cpu};
}

void NemoChonkModel::routed_end(const Layer& L, const Routed& r, int T) {
  In z = in(T, M::kLatent, needs(L.lat_up));
  nc::combine(r.y, r.slot, r.w, L.routed_norm, T, z.o, s_, r.cpu ? expert_link(L) : nc::ExpertLink{}, r.ids);
  ready(z, T);
  nc::Out o;
  o.x = routed_;
  nc::reduce(mul(L.lat_up, z, T), false, o, s_);
}

Part NemoChonkModel::gdp(const Layer& L, const View& w) {
  const int T = w.T;
  In x = in(T, kD, needs(L.in) | needs(L.ab) | tapped(L));
  tap_before(L, x, w);
  nc::read_norm(h_ + int64_t(w.at) * M::kStreams * kD, T, L.mixer.read, L.norm, x.o, s_);
  ready(x, T);
  tap_after(L, x, w);
  constexpr int R = M::kUpdates;
  const int S = T * R;
  const Part in_p = mul(L.in, x, T), ab = mul(L.ab, x, T);
  auto f = [&](size_t n) { return static_cast<float*>(scratch(n * 4)); };
  float *q = f(size_t(S) * M::kQ), *o = f(size_t(S) * M::kGv);
  float *conv = w.conv + L.state * nc::kConvState, *ssm = w.ssm + L.state * nc::kSsmState;
  const float* qkvz;
  if (w.sq.lm) {
    const int64_t r = int64_t(L.state) * rep_rows_, r3 = r * R;
    nc::Out raw;
    raw.x = rep_x_ + r * M::kGdpIn, qkvz = raw.x;
    nc::reduce(in_p, false, raw, s_);
    float *k = rep_k_ + r3 * M::kQ, *v = rep_v_ + r3 * M::kGv, *g = rep_g_ + r3 * M::kKHeads, *b = rep_b_ + r3 * M::kKHeads;
    nc::gdp_prep(qkvz, M::kGdpIn, ab, conv, L.conv_w, L.a, L.dt, T, q, k, v, g, b, s_, w.sq.lm, stride_);
    nc::gdp_steps(q, k, v, g, b, w.sq.lm, w.lanes, ssm, stride_, o, s_);
  } else {
    qkvz = dense(in_p);
    float *k = f(size_t(S) * M::kQ), *v = f(size_t(S) * M::kGv), *g = f(size_t(S) * M::kKHeads), *b = f(size_t(S) * M::kKHeads);
    nc::gdp_prep(qkvz, M::kGdpIn, ab, conv, L.conv_w, L.a, L.dt, T, q, k, v, g, b, s_);
    nc::gdp_conv_state(qkvz, M::kGdpIn, T, conv, conv, s_);
    if (T <= kStepT) gdn_recurrent<M>(q, k, v, g, b, S, ssm, o, s_);
    else gdn_chunked<M>(q, k, v, g, b, S, w.pos * R, ssm, o, scratch(gdn_chunk_ws_bytes<M>(S)), s_);
  }
  In y = in(T, M::kGv, needs(L.out));
  nc::gdp_out(o, qkvz + M::kConvDim, M::kGdpIn, L.o_norm, T, y.o, s_);
  ready(y, T);
  return mul(L.out, y, T);
}

// x: the normed residual, with its fp32 rows.
Part NemoChonkModel::mqa(const Layer& L, const In& x, const View& w, bool kv_only) {
  constexpr int Q = M::kHeads * M::kHeadDim, W = Q + 2 * M::kHeadDim;
  const int T = w.T, len = w.len;
  const float* qkv = dense(mul(L.in, x, T));
  uint8_t* pool = kv_of(L.state);
  nc::Seq sq = w.sq;
  sq.kv = kvl_;
  nc::kv_store(qkv, W, Q, Q + M::kHeadDim, mul(L.idx_k, x, T), L.ikn_w, L.ikn_b, T, sq, pool, s_);
  if (kv_only) return {};
  In iq = in(T, kD, needs(L.idx_q));
  nc::layer_norm(x.o.x, T, L.iqn_w, L.iqn_b, iq.o, s_);
  ready(iq, T);
  int32_t* sel = static_cast<int32_t*>(scratch(size_t(T) * M::kIdxTopK * 4));
  int32_t* nsel = static_cast<int32_t*>(scratch(size_t(T) * 4));
  nc::select_cells(mul(L.idx_q, iq, T), mul(L.idx_w, x, T), T, len, sq, pool, sel, nsel,
                   scratch(nc::select_ws_bytes(T, len)), s_);
  In y = in(T, Q, needs(L.out));
  nc::attention(qkv, W, T, sel, nsel, sq, pool, y.o, scratch(nc::attention_ws_bytes(T)), s_);
  ready(y, T);
  return mul(L.out, y, T);
}

Part NemoChonkModel::mlp(const Layer& L, const In& x, int T) {
  const Part u = mul(L.up, x, T);
  In mid = in(T, u.N, needs(L.down));
  nc::reduce(u, true, mid.o, s_);
  ready(mid, T);
  return mul(L.down, mid, T);
}

void NemoChonkModel::forward(const View& v) {
  const int T = v.T;
  if (step_joined_ && v.sq.lm && T <= kFewT) return forward_step(v);
  nc::embed(embed_, mm_, ids_d_, T, h_, s_);
  const bool step = T <= kFewT;  // (a step's buffers fit side by side)
  for (int i = 0; i < M::kLayers; i++) {
    const Layer& L = layers_[size_t(i)];
    phase();
    Routed ro;
    if (L.moe) {
      In x = in(T, kD, needs(L.gate) | needs(L.lat_down));
      nc::read_norm(h_, T, L.moe_read, L.pre_norm, x.o, s_);
      ready(x, T);
      ro = routed_begin(L, x, T);
      if (!step) routed_end(L, ro, T), phase();
    }
    mix(L, v, step ? &ro : nullptr);
  }
}

// The DFlash2 drafter's features: the BF16 rows a mixer reads. A step's go to taps_, a pass's into acc_.
void NemoChonkModel::tap_before(const Layer& L, In& x, const View& v) {
  if (L.tap >= 0 && v.sq.lm) x.o.a.b = tap_at(L.tap);
}
void NemoChonkModel::tap_after(const Layer& L, const In& x, const View& v) {
  if (L.tap >= 0 && !v.sq.lm) tap_rows(L.tap, x.o.a.b, v.at, v.T);
}

// ro: the routed experts' branch still to end (null: routed_ has it, and the scratch is free between the parts).
void NemoChonkModel::mix(const Layer& L, const View& v, const Routed* ro) {
  const int T = v.T;
  float* h = h_ + int64_t(v.at) * M::kStreams * kD;
  Part y;
  if (L.gdp) {
    y = gdp(L, v);
  } else {
    In x = in(T, kD, needs(L.in) | needs(L.idx_k) | needs(L.idx_w) | kF32 | tapped(L));
    tap_before(L, x, v);
    nc::read_norm(h, T, L.mixer.read, L.norm, x.o, s_);
    ready(x, T);
    tap_after(L, x, v);
    y = mqa(L, x, v);
  }
  nc::write_back(h, T, L.mixer.mix, L.mixer.write, y, Part(), s_);
  if (!L.moe && !L.mlp) return;
  if (L.moe && ro) routed_end(L, *ro, T);
  if (!ro) phase();
  In x = in(T, kD, needs(L.up));
  nc::read_norm(h, T, L.ff.read, L.ff_norm, x.o, s_);
  ready(x, T);
  Part r;
  if (L.moe) r.p = routed_ + int64_t(v.at) * kD, r.rows = T, r.N = kD;
  nc::write_back(h, T, L.ff.mix, L.ff.write, mlp(L, x, T), r, s_);
}

// ---------------------------------------------------------------- a prompt's pass

std::vector<int> NemoChonkModel::chunk_cuts(int pos, int n, const std::vector<Mark>& marks) const {
  std::vector<int> c = {0};
  const int most = passes_ ? kChunk : n;
  size_t k = 0;
  while (c.back() < n) {
    int to = std::min(n, c.back() + most - (pos + c.back()) % 64);
    while (k < marks.size() && marks[k].at <= c.back()) k++;
    if (k < marks.size()) to = std::min(to, marks[k].at);
    c.push_back(to);
  }
  return c;
}

NemoChonkModel::View NemoChonkModel::part(const View& v, const std::vector<int>& cuts, int j) const {
  View w = v;
  w.at = cuts[size_t(j)], w.T = cuts[size_t(j) + 1] - w.at, w.pos = v.pos + w.at, w.len = w.pos + w.T;
  w.sq.pos0 = &io_d_->cut[j];
  return w;
}

void NemoChonkModel::forward_pass(const View& v, const std::vector<int>& cuts, const std::vector<Mark>& marks) {
  nc::embed(embed_, mm_, ids_d_, v.T, h_, s_);
  for (int i = 0; i < M::kLayers; i++) {
    const Layer& L = layers_[size_t(i)];
    if (L.moe) routed_pass(L, v.T);
    size_t k = 0;
    for (int j = 0; j + 1 < int(cuts.size()); j++) {
      phase(), mix(L, part(v, cuts, j), nullptr);
      if (k == marks.size() || marks[k].at != cuts[size_t(j) + 1]) continue;
      float* to = reinterpret_cast<float*>(ckpt_slots_[marks[k++].slot]);
      if (!L.gdp) continue;
      const int64_t conv = L.state * nc::kConvState, ssm = int64_t(gdps_) * nc::kConvState + L.state * nc::kSsmState;
      Q27_CUDA(cudaMemcpyAsync(to + conv, v.conv + conv, size_t(nc::kConvState) * 4, cudaMemcpyDeviceToHost, s_));
      Q27_CUDA(cudaMemcpyAsync(to + ssm, v.conv + ssm, size_t(nc::kSsmState) * 4, cudaMemcpyDeviceToHost, s_));
    }
  }
}

// The routed experts of T rows -> routed_: the bits of routed_begin and routed_end's grouped products.
void NemoChonkModel::routed_pass(const Layer& L, int T) {
  const Linear &up = L.ex[0], &dn = L.ex[1];
  const bool mx = up.mx;
  const int A = T * kA, tr = mx ? nc::kMxGroupRows : gg_moe_tile_rows(), nt = mx ? nc::group_tiles(A, tr) : gg_moe_tiles(A, kE);
  Q27_CHECK(tr >= kFewestRows && T <= kMaxPass, "routed_pass: tiles");
  phase();
  auto i32 = [&](size_t n) { return static_cast<int32_t*>(scratch(n * 4)); };
  int32_t *eids = i32(size_t(A)), *slot = i32(size_t(A)), *map = i32(size_t(A));
  float* ew = static_cast<float*>(scratch(size_t(A) * 4));
  int4* tiles = static_cast<int4*>(scratch(size_t(nt) * sizeof(int4)));
  auto** tab = static_cast<const uint8_t**>(scratch(sizeof(pass_->staged)));
  const In lat = in(T, M::kLatent, needs(up));
  float* y = static_cast<float*>(scratch(size_t(A) * M::kLatent * 4));
  const size_t mark = used_;
  const In x = in(T, kD, needs(L.gate) | needs(L.lat_down));
  nc::read_norm(h_, T, L.moe_read, L.pre_norm, x.o, s_);
  ready(x, T);
  nc::route(mul(L.gate, x, T), L.bias, T, eids, ew, s_);
  nc::reduce(mul(L.lat_down, x, T), false, lat.o, s_);
  ready(lat, T);
  nc::group(eids, A, tr, nt, slot, map, tiles, s_);
  // Which experts run, and where they are
  Q27_CUDA(cudaMemcpyAsync(pass_->tiles, tiles, size_t(nt) * sizeof(int4), cudaMemcpyDeviceToHost, s_));
  Q27_CUDA(cudaMemcpyAsync(pass_->tab, L.tab[0], sizeof(pass_->tab), cudaMemcpyDeviceToHost, s_));
  sync();
  used_ = mark;
  const size_t ub = size_t(up.bytes()), eb = ub + size_t(dn.bytes());
  uint8_t* stage = static_cast<uint8_t*>(scratch(kStaged * eb));
  float* u = static_cast<float*>(scratch(size_t(std::min(A, kExpertRows)) * M::kExpertInter * 4));
  const size_t most = size_t(std::min(A, kExpertRows));
  In mid, picked;  // (GGUF: the activation function's results in place, then q8_1; the first product's rows, by expert)
  if (mx) {
    mid = in(int(most), M::kExpertInter, needs(dn));
  } else {
    mid.K = M::kExpertInter, mid.o.x = u;
    mid.q8 = static_cast<int8_t*>(scratch(most * M::kExpertInter)), mid.ds = static_cast<float2*>(scratch(most * (M::kExpertInter / 32) * 8));
    picked.q8 = static_cast<int8_t*>(scratch(most * M::kLatent)), picked.ds = static_cast<float2*>(scratch(most * (M::kLatent / 32) * 8));
  }
  struct Batch {
    int t0, t1;                  // tiles
    std::vector<const uint8_t*> from;  // the experts to copy, stage slot k from[k]
  };
  std::vector<Batch> todo;
  memcpy(pass_->staged, pass_->tab, sizeof(pass_->tab));
  const int4* t = pass_->tiles;
  auto last = [&](int i) { return std::min(t[i].y + tr, t[i].z); };
  for (int i = 0; i < nt && t[i].x >= 0;) {
    Batch b;
    b.t0 = i;
    const int row0 = t[i].y;
    // (an expert's tiles stay together: its copy is overwritten by the next batch's)
    while (i < nt && t[i].x >= 0) {
      int j = i;
      while (j < nt && t[j].x == t[i].x) j++;
      const uint8_t* p = pass_->tab[t[i].x];
      const bool far = p >= ex_host_ && p < ex_host_ + ex_host_bytes_;
      if (i > b.t0 && (last(j - 1) - row0 > kExpertRows || (far && int(b.from.size()) == kStaged))) break;
      if (far) {
        uint8_t* q = stage + b.from.size() * eb;
        pass_->staged[t[i].x] = q, pass_->staged[kE + t[i].x] = q + ub;
        b.from.push_back(p);
      }
      i = j;
    }
    b.t1 = i;
    todo.push_back(std::move(b));
  }
  Q27_CUDA(cudaMemcpyAsync(tab, pass_->staged, sizeof(pass_->staged), cudaMemcpyHostToDevice, s_));
  for (const Batch& b : todo) {
    for (size_t k = 0; k < b.from.size();) {
      size_t m = k + 1;
      while (m < b.from.size() && b.from[m] == b.from[k] + (m - k) * eb) m++;
      Q27_CUDA(cudaMemcpyAsync(stage + k * eb, b.from[k], (m - k) * eb, cudaMemcpyHostToDevice, s_));
      k = m;
    }
    // (an expert with more rows than a batch holds: a few tiles at a time)
    for (int i = b.t0; i < b.t1;) {
      int j = i;
      while (j < b.t1 && last(j) - t[i].y <= kExpertRows) j++;
      const int row0 = t[i].y, rows = last(j - 1) - row0;
      float* to = u - int64_t(row0) * up.N;
      if (mx) {
        nc::mx_experts_grouped(up.f, j - i, up.N, up.K, lat.o.a, map, tiles + i, tab, to, s_);
      } else {
        nc::gather_q8(lat.q8, lat.ds, map + row0, rows, up.K, picked.q8, picked.ds, s_);
        gg_moe_grouped(up.gt, A, kE, up.N, up.K, picked.q8 - int64_t(row0) * up.K, picked.ds - int64_t(row0) * (up.K / 32), tiles + i, nullptr, to,
                       s_, tab, j - i);
      }
      Part p;
      p.p = u, p.rows = rows, p.N = up.N;
      nc::reduce(p, true, mid.o, s_);
      ready(mid, rows);
      nc::MxAct a;
      if (mx) a.i = mid.o.a.i - int64_t(row0) * dn.K, a.ie = mid.o.a.ie - int64_t(row0) * (dn.K / 32);
      if (mx)
        nc::mx_experts_grouped(dn.f, j - i, dn.N, dn.K, a, nullptr, tiles + i, tab + kE, y, s_, true);
      else
        gg_moe_grouped(dn.gt, A, kE, dn.N, dn.K, mid.q8 - int64_t(row0) * dn.K, mid.ds - int64_t(row0) * (dn.K / 32), tiles + i, nullptr, y, s_,
                       tab + kE, j - i);
      i = j;
    }
  }
  used_ = mark;
  Routed r;
  r.y.p = y, r.y.rows = A, r.y.N = M::kLatent, r.slot = slot, r.w = ew;
  routed_end(L, r, T);
}

// ---------------------------------------------------------------- a decode step

nc::Product NemoChonkModel::product(const Linear& l, const In& x, int T, const nc::Out& out, bool relu2, int ld) {
  nc::Product p;
  p.f = l.f, p.rows = T, p.N = l.N, p.K = l.K, p.a = x.o.a, p.w = l.w, p.relu2 = relu2, p.out = out;
  p.gg = !l.mx, p.gt = l.gt, p.gq = x.q8, p.gs = x.ds, p.ld = ld;
  if (!p.gg) finish_product(p);
  return p;
}

void NemoChonkModel::finish_product(nc::Product& p) {
  p.part = static_cast<float*>(scratch(size_t(nc::product_splits(p)) * size_t(p.rows) * size_t(p.N) * 4));
  const int c = nc::product_counters(p);
  if (counters_at_ + c > kCounters) counters_at_ = 0;
  p.counters = counters_ + counters_at_, counters_at_ += c;
}

NemoChonkModel::Chosen NemoChonkModel::choose(nc::Flow& f, const Layer& L, const In& x, int T, int after, bool gg) {
  const int A = T * kA;
  Chosen c;
  nc::Out logits;
  logits.x = static_cast<float*>(scratch(size_t(T) * size_t(kE) * 4));
  c.lat = flow_in(gg, T, M::kLatent, needs(L.ex[0]));
  const int gate = f.add(product(L.gate[0].l, x, T, logits), {after});
  c.lowered = f.add(product(L.lat_down[0].l, x, T, c.lat.o), {after});
  c.ids = static_cast<int32_t*>(scratch(size_t(A) * 4)), c.w = static_cast<float*>(scratch(size_t(A) * 4));
  c.work = static_cast<nc::ExpertWork*>(scratch(size_t(A) * sizeof(nc::ExpertWork))), c.nwork = static_cast<int32_t*>(scratch(4));
  nc::Route r;
  r.logits = logits.x, r.bias = L.bias, r.tab = L.tab[0], r.T = T, r.ids = c.ids, r.w = c.w, r.work = c.work, r.nwork = c.nwork;
  if (tier_) r.skip = ex_host_, r.skip_bytes = ex_host_bytes_;
  if (counters_at_ == kCounters) counters_at_ = 0;
  r.counter = counters_ + counters_at_++;
  c.route = f.add(r, {gate});
  if (tier_) {
    nc::Publish u;
    c.link = expert_link(L), u.ids = c.ids, u.lat = c.lat.o, u.T = T, u.link = c.link;
    c.published = f.add(u, {c.route, c.lowered});
  }
  return c;
}

void NemoChonkModel::experts(nc::Flow& f, const Layer& L, Chosen& c, int T, bool down, bool gg) {
  const int A = T * kA;
  nc::Experts e;
  if (down) e.out.x = c.y = static_cast<float*>(scratch(size_t(A) * M::kLatent * 4));
  else c.mid = flow_in(gg, A, M::kExpertInter, needs(L.ex[1])), e.out = c.mid.o;
  const In& x = down ? c.mid : c.lat;
  e.work = c.work, e.nwork = c.nwork, e.down = down, e.T = T, e.ids = c.ids, e.tab = L.tab[0], e.in = x.o.a;
  if (tier_) e.skip = ex_host_, e.skip_bytes = ex_host_bytes_;
  e.gg = !L.ex[down].mx, e.gt = L.ex[down].gt, e.gq = x.q8, e.gs = x.ds;
  if (down) c.routed = f.add(e, {c.routed});
  else c.routed = f.add(e, {c.route, c.lowered});
}

// The layers between two attention layers as one launch (step.h).
void NemoChonkModel::forward_step(const View& v) {
  const int T = v.T, A = T * kA;
  constexpr int R = M::kUpdates;
  const nc::LaneMap* lm = v.sq.lm;
  const size_t half = scratch_bytes_ / 2 / 256 * 256;
  // (GGUF weights: a launch writes none of its buffers twice, step_gg.cuh. MXFP4's: a block's go over those before last.)
  const bool gg = step_gg_;
  auto in = [&](int rows, int K, unsigned need) { return flow_in(gg, rows, K, need); };
  auto f32 = [&](size_t n) { return static_cast<float*>(scratch(n * 4)); };
  auto rows = [&](const float* p) {
    Part r;
    r.p = p, r.rows = T, r.N = kD;
    return r;
  };
  auto to = [](float* x) {
    nc::Out o;
    o.x = x;
    return o;
  };
  // What a block's first products read, written with the block before.
  struct Ins {
    In mix, moe, iq;
  } cur, nxt;
  auto reads = [&](int i, nc::PortWork& w, Ins& o) {
    if (!gg) used_ = i % 2 ? half : 0;
    if (i >= M::kLayers) return;
    const Layer& L = layers_[size_t(i)];
    o = {};
    o.mix = L.gdp ? in(T, kD, needs(L.in) | needs(L.ab)) : in(T, kD, needs(L.in) | needs(L.idx_k) | needs(L.idx_w));
    tap_before(L, o.mix, v);
    w.read[0] = L.mixer.read, w.norm[0] = L.norm, w.out[0] = o.mix.o, w.reads = 1;
    if (!L.gdp) o.iq = in(T, kD, needs(L.idx_q)), w.ln_w = L.iqn_w, w.ln_b = L.iqn_b, w.ln = o.iq.o;
    if (L.moe) o.moe = in(T, kD, needs(L.gate) | needs(L.lat_down)), w.read[1] = L.moe_read, w.norm[1] = L.pre_norm, w.out[1] = o.moe.o, w.reads = 2;
  };
  used_ = 0;
  nc::embed(embed_, mm_, ids_d_, T, h_, s_);
  Q27_CUDA(cudaMemsetAsync(flow_ctl_, 0, size_t(kFlows) * nc::Flow::kCtl * 4, s_));
  nc::Flow f;
  int flows = 0;
  auto go = [&] {
    Q27_CHECK(flows < kFlows - 1, "too many flows");
    f.moves(tier_ ? tier_->moves() : nc::MovesLink{});
    f.launch(flow_ctl_ + flows++ * nc::Flow::kCtl, s_);
    if (!gg) return;
    Q27_CHECK(used_ <= half || flows % 2 == 0, "nemochonk: the scratch is too small");
    used_ = flows % 2 ? half : 0;
  };
  nc::PortWork first;
  first.h = h_, first.T = T;
  reads(0, first, cur);
  int at = f.add(first, {});  // the task that wrote cur
  for (int i = 0; i < M::kLayers; i++) {
    const Layer& L = layers_[size_t(i)];
    Chosen ch;
    if (L.moe) ch = choose(f, L, cur.moe, T, at, gg);  // (first: the longest chain of short tasks)
    // (last among what can run: they fill the waits of the chain mixer - shared expert)
    auto experts_up = [&] {
      if (L.moe) experts(f, L, ch, T, false, gg);
    };
    float* y = f32(size_t(T) * kD);
    int mixed;
    if (L.gdp) {
      const int64_t r = int64_t(L.state) * rep_rows_, r3 = r * R;
      nc::GdpPrep g;
      float* x = rep_x_ + r * M::kGdpIn;
      float *al = f32(size_t(T) * size_t(L.ab[0].l.N)), *be = f32(size_t(T) * size_t(L.ab[1].l.N));
      const int a0 = f.add(product(L.ab[0].l, cur.mix, T, to(al)), {at}), a1 = f.add(product(L.ab[1].l, cur.mix, T, to(be)), {at});
      int pin[4] = {-1, -1, -1, -1};
      for (size_t j = 0; j < L.in.size(); j++) pin[j] = f.add(product(L.in[j].l, cur.mix, T, to(x + L.in[j].at), false, M::kGdpIn), {at});
      g.x = x, g.alpha = al, g.beta = be, g.ld_a = L.ab[0].l.N, g.ld_b = L.ab[1].l.N;
      g.conv = v.conv + L.state * nc::kConvState, g.conv_w = L.conv_w, g.a = L.a, g.dt = L.dt, g.T = T;
      g.k = rep_k_ + r3 * M::kQ, g.v = rep_v_ + r3 * M::kGv, g.g = rep_g_ + r3 * M::kKHeads;
      g.b = rep_b_ + r3 * M::kKHeads, g.lm = lm, g.stride = stride_;
      nc::GdpSteps t;
      t.q = g.q, t.k = g.k, t.v = g.v, t.g = g.g, t.b = g.b, t.lm = lm, t.lanes = v.lanes, t.ssm = v.ssm + L.state * nc::kSsmState;
      t.stride = stride_;
      const In o = in(T, M::kGv, needs(L.out));
      nc::GdpOut u;
      u.z = x + M::kConvDim, u.ldz = M::kGdpIn, u.w = L.o_norm, u.T = T, u.out = o.o;
      int gated;
      if (T <= nc::Flow::kFewRows) {
        gated = f.add(nc::Gdp{g, t, u}, {pin[0], a0, a1, pin[1], pin[2], pin[3]});
      } else {
        t.q = g.q = f32(size_t(T) * R * M::kQ), u.o = t.o = f32(size_t(T) * R * M::kGv);
        gated = f.add(u, {f.add(t, {f.add(g, {pin[0], a0, a1, pin[1], pin[2], pin[3]})})});
      }
      mixed = f.add(product(L.out[0].l, o, T, to(y)), {gated});
    } else {
      // (q, k and v side by side, by products of GGUF weights alone when they are several matrices; else q and the two others)
      constexpr int Q = M::kHeads * M::kHeadDim;
      const bool apart = L.in.size() == 2 && (L.in[0].l.mx || L.in[1].l.mx);
      const int W = apart ? L.in[0].l.N : L.in.back().at + L.in.back().l.N;
      float *x = f32(size_t(T) * size_t(W)), *kv = apart ? f32(size_t(T) * 2 * M::kHeadDim) : x, *ik = f32(size_t(T) * size_t(L.idx_k[0].l.N)), *iw = f32(size_t(T) * size_t(L.idx_w[0].l.N));
      float* iq = f32(size_t(T) * size_t(L.idx_q[0].l.N));
      int pin[3] = {-1, -1, -1};
      for (size_t j = 0; j < L.in.size(); j++)
        pin[j] = f.add(product(L.in[j].l, cur.mix, T, to(apart && j ? kv : x + L.in[j].at), false, apart || L.in.size() == 1 ? 0 : W), {at});
      const int a1 = f.add(product(L.idx_k[0].l, cur.mix, T, to(ik)), {at});
      f.add(product(L.idx_w[0].l, cur.mix, T, to(iw)), {at}), f.add(product(L.idx_q[0].l, cur.iq, T, to(iq)), {at});
      experts_up();
      auto part = [&](const float* q, const Mat& m) {
        Part o;
        o.p = q, o.rows = T, o.N = m[0].l.N;
        return o;
      };
      nc::KvStore k;
      k.x = kv, k.ld = apart ? 2 * M::kHeadDim : W, k.k_at = apart ? 0 : Q, k.v_at = k.k_at + M::kHeadDim, k.ik = part(ik, L.idx_k), k.nw = L.ikn_w, k.nb = L.ikn_b, k.T = T;
      k.sq = v.sq, k.sq.kv = kvl_, k.pool = kv_of(L.state);
      f.add(k, {pin[0], a1, pin[1], pin[2]});
      go();
      int32_t *sel = static_cast<int32_t*>(scratch(size_t(T) * M::kIdxTopK * 4)), *nsel = static_cast<int32_t*>(scratch(size_t(T) * 4));
      nc::select_cells(part(iq, L.idx_q), part(iw, L.idx_w), T, v.len, k.sq, k.pool, sel, nsel, scratch(nc::select_ws_bytes(T, v.len)), s_);
      const In o = this->in(T, Q, needs(L.out));
      nc::attention(x, W, T, sel, nsel, k.sq, k.pool, o.o, scratch(nc::attention_ws_bytes(T)), s_);
      ready(o, T);
      ch.routed = ch.published = -1;  // (of the launch before)
      mixed = f.add(product(L.out[0].l, o, T, to(y)), {});
    }
    nc::PortWork w;
    w.h = h_, w.T = T, w.mix = L.mixer.mix, w.write = L.mixer.write, w.y0 = rows(y);
    if (L.moe || L.mlp) {
      const In x = in(T, kD, needs(L.up)), a = in(T, L.up[0].l.N, needs(L.down));
      w.reads = 1, w.read[0] = L.ff.read, w.norm[0] = L.ff_norm, w.out[0] = x.o;
      const int read = f.add(w, {mixed});
      float *d = f32(size_t(T) * kD), *z = f32(size_t(T) * kD);
      int lifted = -1;
      const int up = f.add(product(L.up[0].l, x, T, a.o, true), {read});
      const int down = f.add(product(L.down[0].l, a, T, to(d)), {up});
      if (L.moe) {
        if (L.gdp) experts_up();
        experts(f, L, ch, T, true, gg);
        const In zi = in(T, M::kLatent, needs(L.lat_up));
        nc::Combine c;
        c.y = ch.y, c.w = ch.w, c.nw = L.routed_norm, c.T = T, c.out = zi.o, c.link = ch.link, c.ids = ch.ids;
        lifted = f.add(product(L.lat_up[0].l, zi, T, to(z)), {f.add(c, {ch.routed, ch.published})});
      }
      w = {};
      w.h = h_, w.T = T, w.mix = L.ff.mix, w.write = L.ff.write, w.y0 = rows(d);
      if (L.moe) w.y1 = rows(z);
      reads(i + 1, w, nxt);
      at = f.add(w, {down, lifted});
    } else {
      reads(i + 1, w, nxt);
      at = f.add(w, {mixed});
    }
    cur = nxt;
  }
  go();
  used_ = 0;
}

// ---------------------------------------------------------------- the MTP block

void NemoChonkModel::mtp_context(const int32_t* ids, const float* hid, const View& v) {
  const Layer& L = *mtp_;
  const int T = v.T;
  phase();
  In e = in(T, 2 * kD, needs(eh_));
  nc::mtp_input(embed_, mm_, ids, hid, enorm_, hnorm_, T, e.o, s_);
  ready(e, T);
  In x = in(T, kD, needs(L.in) | needs(L.idx_k));
  nc::add_norm(mul(eh_, e, T), {}, {}, L.norm, nullptr, x.o, s_);
  ready(x, T);
  mqa(L, x, v, true);
}

void NemoChonkModel::mtp_forward(const int32_t* ids, const float* hid, const View& v) {
  const Layer& L = *mtp_;
  const int T = v.T;
  auto rows = [&](const float* p) {
    Part r;
    r.p = p, r.rows = T, r.N = kD;
    return r;
  };
  phase();
  In e = in(T, 2 * kD, needs(eh_));
  nc::mtp_input(embed_, mm_, ids, hid, enorm_, hnorm_, T, e.o, s_);
  ready(e, T);
  In m = in(T, kD, needs(L.gate) | needs(L.lat_down));
  nc::add_norm(mul(eh_, e, T), {}, {}, L.pre_norm, mtp_x_, m.o, s_);
  ready(m, T);
  const Routed ro = routed_begin(L, m, T);
  In x = in(T, kD, needs(L.in) | needs(L.idx_k) | needs(L.idx_w) | kF32);
  nc::add_norm(rows(mtp_x_), {}, {}, L.norm, nullptr, x.o, s_);
  ready(x, T);
  const Part a = mqa(L, x, v);
  In f = in(T, kD, needs(L.up));
  nc::add_norm(rows(mtp_x_), a, {}, L.ff_norm, mtp_r_, f.o, s_);
  ready(f, T);
  const Part d = mlp(L, f, T);
  routed_end(L, ro, T);
  nc::Out o;
  o.x = mtp_h_;
  nc::add_norm(rows(mtp_r_), d, rows(routed_), mtp_norm_, nullptr, o, s_);
}

void NemoChonkModel::mtp_head(int T, const float* margin) {
  phase();
  In x = in(T, kD, needs(lm_head_));
  x.o.x = mtp_h_;
  nc::mx_quant(mtp_h_, kD, T, kD, x.o.a, s_);
  ready(x, T);
  if (margin) return nc::sift_head(sift_, mtp_h_, sift_act(x), T, margin, nullptr, logits_, s_);
  nc::Out o;
  o.x = logits_;
  nc::reduce(mul(lm_head_, x, T), false, o, s_);
}

bool NemoChonkModel::raced(const Sampling& p) {
  return p.temperature > 0.f && (p.top_k < 1 || p.top_k >= M::kVocab) && p.top_p >= 1.f && p.min_p <= 0.f && !p.biased && !p.masked &&
         p.presence == 0.f && p.frequency == 0.f && p.logprobs < 0;
}

float NemoChonkModel::sift_margin(const Sampling& p) const {
  if (sift_.on() && raced(p)) return -p.temperature;
  if (!sift_.on() || p.biased || p.masked || p.presence != 0.f || p.frequency != 0.f || p.logprobs >= 0) return kAll;
  if (p.temperature <= 0.f || p.top_k == 1) return 0.f;
  return p.min_p >= 0.001f ? -p.temperature * std::log(std::min(p.min_p, 1.f)) + 0.01f : kAll;
}

void NemoChonkModel::head(int row0, int T, float* logits, const float* margin, const uint64_t* keys) {
  phase();
  In x = in(T, kD, needs(lm_head_) | (margin ? unsigned(kF32) : 0u));
  nc::read_norm(h_ + int64_t(row0) * M::kStreams * kD, T, head_read_, head_norm_, x.o, s_);
  ready(x, T);
  if (margin) return nc::sift_head(sift_, x.o.x, sift_act(x), T, margin, keys, logits, s_);
  nc::Out o;
  o.x = logits;
  nc::reduce(mul(lm_head_, x, T), false, o, s_);
}

int NemoChonkModel::chunk_cut(int n) const {
  int T = std::min(n, chunk_ - seq_.pos % 64);  // (a pass ends where one of its chunks does)
  // (a pass keeps the states of the checkpoints inside it; shorter ones end there)
  int inside = passes_ && T > kFewT ? kMaxMarks : 0;
  for (int p : seq_.plan)
    if (p > seq_.pos && inside-- == 0) {
      T = std::min(T, p - seq_.pos);
      break;
    }
  return drafter_ && T > kFewT ? context_cut(T) : T;
}

void NemoChonkModel::run_chunk(const int32_t* ids, int n) {
  const int P = seq_.pos;
  Q27_CHECK(P + n <= max_tokens_, "the sequence is full (max_tokens)");
  std::vector<int32_t> run(ids, ids + n);
  std::vector<Mark> kept;
  const bool images = map_ids(ids, P, n, run.data());
  ensure_pages(seq_, P + n);
  plan_.ready = false;
  sync();  // (the pinned buffers may still be read)
  if (n == 1 && !images) {  // (a decode step's kernels: each token's result is theirs whatever the step's shape)
    if (mtp_) flush_pending(seq_);
    const View v = lane_view({{seq_.slot, P, 1, 0}}, &io_->ver, &io_d_->ver);
    io_->last[0] = io_->ctx_ids[0] = ids[0], io_->end = P + 1, keep_[0] = 1;
    // (the pending hidden row's token is this one)
    View c;
    const bool ctx = mtp_ && seq_.pend == 1;
    if (ctx) c = lane_view({{seq_.slot, P - 1, 1, 0}}, &io_->ctx, &io_d_->ctx);
    Q27_CUDA(cudaMemcpyAsync(io_d_, io_, sizeof(Io), cudaMemcpyHostToDevice, s_));
    if (ctx) step_graph(kGraphCtx, c, [&] {
      nc::lane_hidden(hid_, &io_d_->ctx, 1, pend_at(0), stride_, false, s_);
      mtp_context(io_d_->ctx_ids, hid_, c);
    });
    expect_model(1);
    step_graph(kGraphStep, v, [&] {
      nc::verify_ids(&io_d_->ver, 1, io_d_->last, draft_d_, nullptr, 0, ids_d_, s_);
      forward(v);
      if (has_draft()) keep_hidden(v);
    });
    commit(v);
    if (mtp_) seq_.pend = 1;
    const int32_t first = 0, one = 1;
    if (drafter_) append_step(1, &first, &seq_.slot, &P, &one);
  } else {
    if (mtp_) flush_pending(seq_);
    sync();
    memcpy(ids_h_, run.data(), size_t(n) * 4);
    io_->pos = P, io_->mpos = P > 0 ? P - 1 : 0, io_->end = P + n;
    const bool pass = passes_ && n > kFewT;
    if (pass) kept = marks(ids, n);
    const std::vector<int> cuts = pass ? chunk_cuts(P, n, kept) : std::vector<int>{0, n};
    const int parts = int(cuts.size()) - 1;
    const int skip = seq_.pend ? 0 : 1;  // (no row pending: the sequence's start)
    for (int j = 0; j < parts; j++) io_->cut[j] = P + cuts[size_t(j)], io_->mcut[j] = std::max(0, io_->cut[j] - 1);
    Q27_CUDA(cudaMemcpyAsync(ids_d_, ids_h_, size_t(n) * 4, cudaMemcpyHostToDevice, s_));
    Q27_CUDA(cudaMemcpyAsync(io_d_, io_, sizeof(Io), cudaMemcpyHostToDevice, s_));
    View v;
    v.T = n, v.len = P + n, v.pos = P;
    v.sq.pos0 = &io_d_->pos, v.sq.pt = pt_ + size_t(seq_.slot) * size_t(pages_);
    v.conv = slot_at(seq_.slot), v.ssm = v.conv + int64_t(gdps_) * nc::kConvState;
    expect_model(n);
    if (drafter_) {
      std::vector<int> ends;
      for (const Mark& x : kept) ends.push_back(x.at);
      ctx_rows_ = context_rows(ends, n);
    }
    in_pass_ = pass;
    if (pass) forward_pass(v, cuts, kept);
    else forward(v);
    if (mtp_) {
      // The MTP block's KV of positions P - 1 .. P + n - 2: their hidden rows and the tokens after them.
      if (!skip) Q27_CUDA(cudaMemcpyAsync(hid_, pend_at(seq_.slot), size_t(kD) * 4, cudaMemcpyDeviceToDevice, s_));
      for (int j = 0; j < parts; j++) {
        const int at = cuts[size_t(j)], m = cuts[size_t(j) + 1] - at, k = j == 0 ? skip : 0;
        nc::Out o;
        o.x = hid_ + kD;
        nc::read_norm(h_ + int64_t(at) * M::kStreams * kD, m, head_read_, head_norm_, o, s_);
        if (m > k) {
          View c = v;
          c.T = m - k, c.pos = P + at, c.len = P + at + m, c.sq.pos0 = &io_d_->mcut[j];
          mtp_context(ids_d_ + at + k, hid_ + k * kD, c);
        }
        float* to = j + 1 < parts ? hid_ : pend_at(seq_.slot);
        Q27_CUDA(cudaMemcpyAsync(to, hid_ + int64_t(m) * kD, size_t(kD) * 4, cudaMemcpyDeviceToDevice, s_));
        for (const Mark& x : kept)
          if (x.at == at + m)
            Q27_CUDA(cudaMemcpyAsync(reinterpret_cast<float*>(ckpt_slots_[x.slot]) + (pend_at(0) - slot_at(0)), hid_ + int64_t(m) * kD, size_t(kD) * 4,
                                     cudaMemcpyDeviceToHost, s_));
      }
      seq_.pend = 1;
    }
    in_pass_ = false;
    if (drafter_) append_pass(cuts, kept);
  }
  for (const Mark& x : kept) add_checkpoint(seq_, ids, P + x.at, x.slot);
  seq_.pos += n;
  seq_.ids.insert(seq_.ids.end(), ids, ids + n);
  while (!seq_.plan.empty() && seq_.plan.front() <= seq_.pos) {
    const bool at = seq_.plan.front() == seq_.pos;
    seq_.plan.erase(seq_.plan.begin());
    if (at) save_checkpoint(seq_);
  }
}

void NemoChonkModel::clear_graphs() {
  for (auto& [k, g] : graphs_)
    if (g.exec) cudaGraphExecDestroy(g.exec);
  graphs_.clear();
}

void NemoChonkModel::configure() {
  const char* g = getenv("NEMOCHONK_GRAPH");
  graphs_on_ = !g || !*g || atoi(g) != 0;
  const char* sure = getenv("NEMOCHONK_DRAFT_SURE");
  sure_ = sure && *sure ? float(atof(sure)) : 0.35f;
  const char* a = getenv("NEMOCHONK_ADAPT");
  const bool adapt = !a || !*a || atoi(a) != 0;
  if (adapt != adapt_) sync(), clear_graphs();
  adapt_ = adapt;
  if (tier_) tier_->set_moves(adapt);
  const char* j = getenv("NEMOCHONK_JOIN");
  bool join = !j || !*j || atoi(j) != 0;
  const bool mx = join && joins(false), gg = join && !mx && joins(true);
  if ((mx || gg) != step_joined_) sync(), clear_graphs();
  step_joined_ = mx || gg, step_gg_ = gg;
}

bool NemoChonkModel::joins(bool gg) const {
  if (layers_.size() < size_t(M::kLayers)) return false;
  auto fits = [&](const Linear& l) { return gg ? (l.mx ? l.f == Mx::B16 : nc::step_gg_type(l.gt)) : l.mx; };
  for (int i = 0; i < M::kLayers; i++) {
    const Layer& L = layers_[size_t(i)];
    for (const Mat* m : {&L.out, &L.idx_k, &L.idx_q, &L.idx_w, &L.up, &L.down, &L.gate, &L.lat_down, &L.lat_up})
      if (m->size() > 1 || (!m->empty() && !fits((*m)[0].l))) return false;
    for (const Piece& p : L.in)
      if (!fits(p.l)) return false;
    // (several pieces are written side by side, by products of GGUF weights alone; or an attention layer's q and the others apart)
    bool beside = true;
    for (const Piece& p : L.in) beside = beside && !p.l.mx && p.l.N == p.n;
    if (L.in.size() > 1 && !beside && (L.gdp || L.in.size() != 2 || L.in[0].n != M::kHeads * M::kHeadDim || L.in[0].l.N != L.in[0].n)) return false;
    if (L.gdp && (L.ab.size() != 2 || !fits(L.ab[0].l) || !fits(L.ab[1].l))) return false;
    if (!L.moe) continue;
    if (gg ? L.ex[0].mx || L.ex[1].mx || !fits(L.ex[0]) || !fits(L.ex[1]) : !L.ex[0].mx || L.ex[0].f != Mx::W4) return false;
  }
  return true;
}

void NemoChonkModel::forward_topk(const int32_t* ids, int n, int k, const TopkFn& f, bool last_only) {
  Q27_CHECK(n >= 1 && k >= 1 && k <= 64, "forward_topk: n >= 1, k 1..64");
  std::vector<int32_t> ti(size_t(kHeadRows) * size_t(k));
  std::vector<float> tl(ti.size());
  for (int i = 0; i < n;) {
    const int m = chunk_cut(n - i), p0 = seq_.pos;
    run_chunk(ids + i, m);
    i += m;
    for (int r = last_only ? (i == n ? m - 1 : m) : 0; r < m; r += kHeadRows) {
      const int c = std::min(kHeadRows, m - r);
      head(r, c, logits_);
      logsoftmax_topk(logits_, c, M::kVocab, k, top_i_, top_l_, s_);
      Q27_CUDA(cudaMemcpyAsync(ti.data(), top_i_, size_t(c * k) * 4, cudaMemcpyDeviceToHost, s_));
      Q27_CUDA(cudaMemcpyAsync(tl.data(), top_l_, size_t(c * k) * 4, cudaMemcpyDeviceToHost, s_));
      sync();
      for (int j = 0; j < c; j++) f(p0 + r + j, ti.data() + j * k, tl.data() + j * k);
    }
  }
}

int NemoChonkModel::prefill(const int32_t* ids, int n, int budget) {
  int done = 0;
  // (in passes: as few as possible, none for what a chunk's rounding left of the budget)
  const int most = passes_ ? std::min(chunk_, int(round_up(budget, kChunk))) : chunk_;
  while (n - done > most && done < budget && (!passes_ || done == 0 || budget - done >= kChunk)) {
    const int T = chunk_cut(passes_ ? std::min(most, int(round_up(budget - done, kChunk))) - seq_.pos % 64 : n - done);
    run_chunk(ids + done, T);
    done += T;
  }
  sync();
  return done;
}

int32_t NemoChonkModel::forward_sample(const int32_t* ids, int n, const Sampling& smp) {
  Q27_CHECK(n >= 1, "forward_sample: no tokens");
  int T = 0;
  io_->keys[0] = sample_key(smp.seed, seq_.pos + n);  // (each chunk uploads it)
  for (int i = 0; i < n; i += T) T = chunk_cut(n - i), run_chunk(ids + i, T);
  const float margin = sift_margin(smp);
  head(T - 1, 1, logits_, margin != kAll ? &margin : nullptr, io_d_->keys);
  Seq& q = seq_;
  const Sampling before = q.smp;
  q.smp = smp;
  if (smp.masked)
    Q27_CUDA(cudaMemcpyAsync(mask_dev_, mask_host_, size_t(kMaskWords) * 4, cudaMemcpyHostToDevice, s_));
  sync();
  io_->ver.end[0] = q.pos, io_->keys[0] = sample_key(smp.seed, q.pos);
  Q27_CUDA(cudaMemcpyAsync(io_d_, io_, sizeof(Io), cudaMemcpyHostToDevice, s_));
  sample_rows(logits_, 0, 1, q, 0, io_d_->keys, tok_d_, margin != kAll);
  q.smp = before;
  Q27_CUDA(cudaMemcpyAsync(tok_, tok_d_, 4, cudaMemcpyDeviceToHost, s_));
  if (smp.logprobs >= 0) Q27_CUDA(cudaMemcpyAsync(lp_, lp_dev_, sizeof(Logprobs), cudaMemcpyDeviceToHost, s_));
  sync();
  last_lp_[0] = smp.logprobs >= 0 ? *lp_ : Logprobs{};
  return tok_[0];
}

}  // namespace q27
