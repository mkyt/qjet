// Speculative decoding of the Glimmer runner (GlimmerModel::spec_begin / spec_step): the DFlash2 drafter (src/drafter, with
// the dimensions of draft_dims.h) drafts 15 tokens after the last one in one pass over its context
// (the target's layers 1 / 13 / 25 / 37 / 49 of every position run), the target verifies the chain in one forward of
// 16 rows, and every row's token is drawn with its position's key (spec.h's sample_key), so the output is the one
// forward_sample gives token by token whatever was drafted. One host sync per step.
#include <algorithm>
#include <atomic>
#include <climits>
#include <cstdlib>
#include <cstring>

#include "model.h"

namespace q27 {

namespace {
bool is_eos(int32_t t) { return t == Glimmer30B::kEos[0] || t == Glimmer30B::kEos[1]; }
constexpr size_t kW16Bytes =
    size_t(std::max(Glimmer30B::kQkvg, 8192)) * std::max(Glimmer30B::kHidden, Glimmer30B::kHeads * Glimmer30B::kHeadDim) * 2;
}  // namespace

void GlimmerModel::draft_ctx(int rows, int pos_add, int r0) {
  if (r0 > 0) {  // (rows r0 .. of a prompt chunk: the BF16 GEMMs for more than a block, else the decode path)
    const size_t ld = size_t(ddims::kCtxFeatures) * M::kHidden;
    draft_->append_ctx(cap_ + ld * r0, rows - r0, pos_dev_, pos_add + r0, nullptr, skinny_ws_, kSkinnyWsBytes, w16_,
                       kW16Bytes, s_);
    return;
  }
  // (w16_: the dequantization scratch of a prompt chunk's BF16 GEMMs; nothing else uses it meanwhile)
  if (rows > kSpecBlock && rows <= kSpecMax) {  // (a step with a lookup extension: the decode path, a block at a time)
    const size_t ld = size_t(ddims::kCtxFeatures) * M::kHidden;
    for (int r0 = 0; r0 < rows; r0 += kSpecBlock)
      draft_->append_ctx(cap_ + ld * r0, std::min(kSpecBlock, rows - r0), pos_dev_, pos_add + r0, nullptr, skinny_ws_,
                         kSkinnyWsBytes, w16_, kW16Bytes, s_);
    return;
  }
  draft_->append_ctx(cap_, rows, pos_dev_, pos_add, nullptr, skinny_ws_, kSkinnyWsBytes, w16_, kW16Bytes, s_);
}

void GlimmerModel::ring_copy(int a, int dir) {
  if (!draft_) return;
  const size_t half = ring_bytes_ / 2;
  char* area = act_.at<char>(areas_[size_t(a)].ring);
  char* k = static_cast<char*>(draft_->ring_k());
  char* v = static_cast<char*>(draft_->ring_v());
  if (dir == 2) {
    swap_bytes(k, area, half, s_);
    swap_bytes(v, area + half, half, s_);
    return;
  }
  Q27_CUDA(cudaMemcpyAsync(dir ? k : area, dir ? area : k, half, cudaMemcpyDeviceToDevice, s_));
  Q27_CUDA(cudaMemcpyAsync(dir ? v : area + half, dir ? area + half : v, half, cudaMemcpyDeviceToDevice, s_));
}

int32_t GlimmerModel::spec_begin(const int32_t* ids, int n, const Sampling& smp, int max_new, int until,
                                 bool ignore_eos) {
  const int32_t first = forward_sample(ids, n, smp);
  seq_.smp = smp, seq_.until = until, seq_.ignore_eos = ignore_eos;
  seq_.last = first;
  seq_.left = max_new > 0 ? max_new - 1 : INT_MAX;
  seq_.uid = ++next_uid_;
  seq_.ext_reach = false, seq_.ext_prev = seq_.ext_wait = seq_.ext_fails = 0, seq_.ext_win = kExtFirst;
  if (!ignore_eos && is_eos(first)) seq_.left = 0;
  last_block_ = 1;
  drafted_pos_ = -1;
  return first;
}

// Runs ops on s_: eagerly the first time a shape (key) is seen, then from its captured graph.
void GlimmerModel::step_graph(const std::string& key, const std::function<void()>& ops) {
  ++graph_calls_;
  auto it = graphs_.find(key);
  if (it == graphs_.end()) {
    static const size_t cap = [] {
      const char* e = getenv("GLIMMER_GRAPH_CAP");
      int v = (e && *e) ? atoi(e) : 64;  // (a graph takes 1 to 2 MiB of VRAM)
      return size_t(std::max(16, v));
    }();
    if (graphs_.size() >= cap) {
      auto victim = std::min_element(graphs_.begin(), graphs_.end(),
                                     [](const auto& a, const auto& b) { return a.second.used < b.second.used; });
      if (victim->second.exec) Q27_CUDA(cudaGraphExecDestroy(victim->second.exec));
      graphs_.erase(victim);
    }
    graphs_[key].used = graph_calls_;
    ops();
    return;
  }
  StepGraph& g = it->second;
  g.used = graph_calls_;
  if (!g.exec) {
    cudaGraph_t graph = nullptr;
    Q27_CUDA(cudaStreamBeginCapture(s_, cudaStreamCaptureModeThreadLocal));
    ops();
    Q27_CUDA(cudaStreamEndCapture(s_, &graph));
    Q27_CUDA(cudaGraphInstantiate(&g.exec, graph, 0));
    Q27_CUDA(cudaGraphDestroy(graph));
  }
  Q27_CUDA(cudaGraphLaunch(g.exec, s_));
}

void GlimmerModel::clear_graphs() {
  for (auto& [k, v] : graphs_)
    if (v.exec) cudaGraphExecDestroy(v.exec);
  graphs_.clear();
}

glimmer::KvPlanes GlimmerModel::kv_planes() const {
  glimmer::KvPlanes p{};
  for (int i = 0; i < M::kLayers; i++) {
    const glimmer::GKv kv = kv_of(i);
    p.k[i] = kv.k, p.v[i] = kv.v, p.pages[i] = kv.pages;
    p.ktype[i] = uint8_t(kv.ktype), p.vtype[i] = uint8_t(kv.vtype);
  }
  return p;
}

void GlimmerModel::draft_block(bool tree) {
  draft_block_host();
  set_pos_dev();
  Q27_CUDA(cudaMemcpyAsync(bids_, io_, kSpecBlock * 4, cudaMemcpyHostToDevice, s_));
  draft_block_ops(tree);
}

void GlimmerModel::draft_block_host() {
  int32_t* h = io_;
  h[0] = seq_.last;
  for (int i = 1; i < kSpecBlock; i++) h[i] = M::kMask;
}

void GlimmerModel::draft_block_ops(bool tree) {
  // The block bids_ (anchor, mask x 15) at the anchor's position; its rows are the embedding's (not normed).
  unchain();
  embed(bids_, kSpecBlock, draft_->x_rows(), draft_embed_norm_);
  Q27_CUDA(cudaMemcpyAsync(vids_, bids_, 4, cudaMemcpyDeviceToDevice, s_));
  SpecSampling sp;
  if (tree) sp.tree = tree_rows_;
  draft_->propose(bids_, pos_dev_, nullptr, w_.lm_head.w, lm_sfz_, lm_in_scale_, lm_in_scale_ * w_.lm_head.global,
                  sp, rng_, vids_, aq_, asf_, logits_, skinny_ws_, kSkinnyWsBytes, Lookup{}, s_);
}

namespace {
// The drafts of a step at position P (0: one token): a block's, cut at the context's and the output's end.
int step_drafts(int P, int max_tokens, int left) { return std::min({kSpecBlock - 1, max_tokens - P - 1, left - 1}); }
}  // namespace

// The lookup extension's rows for a step of D drafts at q.pos (GLIMMER_SPEC_EXTEND): S = q.ids, then the anchor.
int GlimmerModel::ext_plan(Seq& q, int D, int left) {
  if (ext_max_ <= 0) return 0;
  if (q.ext_wait > 0) {
    q.ext_wait--;
    return 0;
  }
  if (!q.ext_reach) return 0;
  const int E = std::min({ext_max_, q.ext_win, kSpecMax - 1 - D, opt_.max_tokens - q.pos - 1 - D, left - 1 - D});
  if (E <= 0) return 0;
  constexpr int kKeys[2] = {kExtMinMatch, kExtStartMatch};
  constexpr uint32_t kMask = (1u << kExtTabBits) - 1;
  const std::vector<int32_t>& h = q.ids;
  const int64_t L = int64_t(h.size());
  auto S = [&](int64_t i) { return i < L ? h[size_t(i)] : q.last; };
  auto key = [&](int64_t end, int n) {  // (the n tokens ending at S[end])
    uint64_t x = 0x9E3779B97F4A7C15ull * uint64_t(n);
    for (int j = 0; j < n; j++) x = (x ^ uint64_t(uint32_t(S(end - j)))) * 0x100000001B3ull;
    return uint32_t(x ^ (x >> 29)) & kMask;
  };
  if (ext_tab_[0].empty())
    for (auto& t : ext_tab_) t.assign(size_t(1) << kExtTabBits, 0);
  if (ext_gen_ == 0 || ext_owner_ != q.uid || int64_t(ext_indexed_) > L) {  // (indexed again: a new generation)
    ext_indexed_ = 0, ext_owner_ = q.uid;
    if (++ext_gen_ == 0)  // (wrapped: clear once)
      for (auto& t : ext_tab_) std::fill(t.begin(), t.end(), 0), ext_gen_ = 1;
  }
  const uint64_t gen = uint64_t(ext_gen_) << 32;
  for (int64_t i = int64_t(ext_indexed_); i < L; i++)
    for (int t = 0; t < 2; t++)
      if (i + 1 >= kKeys[t]) ext_tab_[t][key(i, kKeys[t])] = gen | uint64_t(uint32_t(i));
  ext_indexed_ = size_t(L);
  int64_t best = -1;
  int bm = 0;
  for (int t = 1; t >= 0 && bm < kExtStartMatch; t--) {
    if (L + 1 < kKeys[t]) continue;
    const uint64_t v = ext_tab_[t][key(L, kKeys[t])];
    const int64_t p = (v >> 32) == ext_gen_ ? int64_t(uint32_t(v)) : -1;
    if (p < 0 || p >= L) continue;
    int m = 0;
    while (m < kExtMatchMax && p - m >= 0 && S(p - m) == S(L - m)) m++;
    if (m > bm) bm = m, best = p;
  }
  if (bm < (q.ext_prev > 0 ? kExtMinMatch : kExtStartMatch)) return 0;
  const int64_t c0 = best + 1 + D;  // (S[best + 1 ..] continues S[.. L]: past the drafts' positions)
  int n = 0;  // (up to an image's ids, >= kVocab)
  for (; n < E && c0 + n <= L && S(c0 + n) >= 0 && S(c0 + n) < M::kVocab; n++) ext_tok_[n] = S(c0 + n);
  return n;
}

// The step's result: D drafts and E continuation rows verified, m tokens accepted (the bonus included).
void GlimmerModel::ext_result(Seq& q, int D, int E, int m) {
  if (E > 0 && m - 1 >= D) {  // (the walk reached the continuation)
    const int took = m - 1 - D;
    if (took >= std::max(2, (m - took) / 4)) {
      q.ext_fails = 0;
    } else {
      q.ext_fails = std::min(q.ext_fails + 1, 6);
      q.ext_wait = 1 << q.ext_fails;
    }
  }
  q.ext_reach = m == D + E + 1;
  if (E > 0) q.ext_win = q.ext_reach ? std::min(2 * q.ext_win, int(kSpecMax)) : kExtFirst;
  q.ext_prev = E;
}

void GlimmerModel::spec_draft(int32_t* chain) {
  Q27_CHECK(seq_.last >= 0, "spec_draft: spec_begin first");
  for (int i = 0; i < kSpecBlock; i++) chain[i] = -1;
  chain[0] = seq_.last;
  drafted_pos_ = -1;
  const int D = step_drafts(seq_.pos, opt_.max_tokens, seq_.left);
  if (no_drafts(seq_.smp) || D < 1) return;
  draft_block();
  Q27_CUDA(cudaMemcpyAsync(io_, vids_, size_t(D + 1) * 4, cudaMemcpyDeviceToHost, s_));
  sync();
  memcpy(chain, io_, size_t(D + 1) * 4);
  drafted_pos_ = seq_.pos;
}

void GlimmerModel::debug_draft_tables(int32_t* cand, float* lattice) {
  Q27_CHECK(draft_ != nullptr, "debug_draft_tables: no drafter");
  constexpr int nd = kSpecBlock - 1;
  Q27_CUDA(cudaMemcpyAsync(cand, draft_->lane_cand(), size_t(nd) * ddims::kSelK * 4, cudaMemcpyDeviceToHost, s_));
  Q27_CUDA(cudaMemcpyAsync(lattice, draft_->lane_lattice(), size_t(nd) * ddims::kSelK * ddims::kSelK * 4,
                           cudaMemcpyDeviceToHost, s_));
  sync();
}

void GlimmerModel::debug_draft_hidden(bf16* rows) {
  Q27_CHECK(draft_ != nullptr, "debug_draft_hidden: no drafter");
  Q27_CUDA(cudaMemcpyAsync(rows, draft_->hidden_rows(), size_t(kSpecBlock) * M::kHidden * 2, cudaMemcpyDeviceToHost, s_));
  sync();
}

void GlimmerModel::spec_set_masked(int area) {
  Q27_CHECK(area >= -1 && area < park_slots() && (area < 0 || areas_[size_t(area)].used), "spec_set_masked: no such sequence");
  Seq& q = area < 0 ? seq_ : areas_[size_t(area)].seq;
  q.smp.masked = true, q.until = -1;
  if (area < 0) drafted_pos_ = -1;
}

// The host's wait for a tree step's result (tree_accept's write to mapped memory; the stream runs on behind it).
void GlimmerModel::tree_wait(glimmer::TreeResult& res, int32_t seq) {
  for (uint32_t n = 1; std::atomic_ref<int32_t>(res.seq).load(std::memory_order_acquire) != seq; n++)
    if (n % (1u << 16) == 0 && cudaStreamQuery(s_) != cudaErrorNotReady) {  // (done, or an error to report)
      Q27_CUDA(cudaStreamSynchronize(s_));
      break;
    }
}

int GlimmerModel::spec_step(int32_t* out, bool ahead) {
  Q27_CHECK(seq_.last >= 0, "spec_step: spec_begin first");
  Q27_CHECK(seq_.left > 0, "spec_step: max_new tokens already output, or an end-of-sequence id");
  if (seq_.pos >= opt_.max_tokens) throw KvFull("glimmer: the sequence would exceed max_tokens");
  const Sampling smp = seq_.smp;
  const int P = seq_.pos;
  const int D = step_drafts(P, opt_.max_tokens, seq_.left);
  // (a masked step is drafted only by spec_draft: its mask rows follow the drafts)
  const bool drafted = drafted_pos_ == P;
  drafted_pos_ = -1;
  const bool plain = no_drafts(smp) || D < 1 || (smp.masked && !drafted);
  int m = 0;
  bool tree = false, chain = false;
  if (plain) {  // one token, as forward_sample
    out[0] = forward_sample(&seq_.last, 1, smp);
    m = 1;
    last_block_ = 1;
  } else {
    // Verify: anchor, D drafts and E continuation rows at P .., each row's token drawn with its position's key (and
    // its mask row). Or (PU-22) the drafter's best-first tree of tree_rows_ nodes, each row drawn at its depth.
    const int E = smp.masked ? 0 : ext_plan(seq_, D, seq_.left);
    tree = !drafted && !smp.masked && E == 0 && tree_rows_ > 1 && D == kSpecBlock - 1;
    const int T = tree ? tree_rows_ : D + 1 + E;
    // Host side first (pinned io_, read by the stream when it runs), then the step's stream work, which depends on
    // nothing else the host holds: a CUDA graph per shape (GLIMMER_SPEC_GRAPH; a shape's first step runs eagerly).
    // A tree step finds the kept path itself, commits it and (GLIMMER_SPEC_CHAIN) drafts the next step's tree: the
    // host reads the tokens and launches the next verify while that draft runs. A draft launched this way that the
    // step does not verify as a tree (a lookup extension) is walked again as a chain.
    ensure_pages(P + T);
    const bool on_tree = chained_ && chained_uid_ == seq_.uid && !drafted && D == kSpecBlock - 1;
    chain = tree && chain_on_ && ahead && seq_.left >= 2 * kSpecBlock + 1 && P + 2 * kSpecBlock + tree_rows_ <= opt_.max_tokens;
    if (E) memcpy(io_ + 4 * kSpecMax, ext_tok_, size_t(E) * 4);
    uint64_t* keys = reinterpret_cast<uint64_t*>(io_ + 2 * kSpecMax);
    if (tree)
      keys[kSpecMax - 1] = smp.seed;  // (tree_keys reads the seed from the last key slot)
    else
      for (int r = 0; r < T; r++) keys[r] = sample_key(smp.seed, uint64_t(P + 1 + r));
    const bool graph = graphs_on_ && !drafted && !smp.masked;
    auto run = [&](const char* key, auto&& ops) {
      if (graph)
        step_graph(key, ops);
      else
        ops();
    };
    if (!drafted && !on_tree) {
      draft_block_host();
      set_pos_dev();
      run(tree ? "draft tree" : "draft", [&] {
        Q27_CUDA(cudaMemcpyAsync(bids_, io_, kSpecBlock * 4, cudaMemcpyHostToDevice, s_));
        draft_block_ops(tree);
      });
    } else if (on_tree && !tree) {
      draft_->propose_again(bids_, SpecSampling{}, rng_, vids_, s_);
    }
    auto ops = [&] {
      if (E) Q27_CUDA(cudaMemcpyAsync(vids_ + 1 + D, io_ + 4 * kSpecMax, size_t(E) * 4, cudaMemcpyHostToDevice, s_));
      Q27_CUDA(cudaMemcpyAsync(ids_, vids_, size_t(T) * 4, cudaMemcpyDeviceToDevice, s_));
      if (tree) {  // (the draws' keys before chunk advances pos_dev_)
        Q27_CUDA(cudaMemcpyAsync(vkeys_ + kSpecMax - 1, keys + kSpecMax - 1, 8, cudaMemcpyHostToDevice, s_));
        glimmer::tree_keys(tree_, vkeys_ + kSpecMax - 1, pos_dev_, T, vkeys_, s_);
      } else {
        Q27_CUDA(cudaMemcpyAsync(vkeys_, keys, size_t(T) * 8, cudaMemcpyHostToDevice, s_));
      }
      wide_fwd_ = T > glimmer::kGemvMaxRows;
      fwd_tree_ = tree ? tree_ : nullptr;
      chunk(T);
      fwd_tree_ = nullptr;
      logits(x_, T);
      wide_fwd_ = false;
      if (smp.masked) {
        Q27_CUDA(cudaMemcpyAsync(mask_dev_, mask_host_, size_t(T) * kMaskWords * 4, cudaMemcpyHostToDevice, s_));
        mask_logits(logits_, M::kVocab, mask_dev_, kMaskWords, LaneRows::one(T), 1u, s_);
      }
      const int top_k = smp.top_k >= 1 && smp.top_k <= 64 ? smp.top_k : 64;
      sample(logits_, T, M::kVocab, smp.temperature, top_k, smp.top_p, vkeys_, vtok_, s_, smp.min_p);
      if (tree) {  // commit: the kept path's cells, the position, and the drafter's context (from the path's rows)
        glimmer::tree_accept(tree_, vtok_, T, pos_dev_, kept_, bids_, tree_res_dev_, s_);
        glimmer::tree_compact(kv_planes(), kept_, s_);
        draft_->append_ctx(cap_, kSpecBlock, &kept_->pos0, 0, &kept_->m, skinny_ws_, kSkinnyWsBytes, w16_, kW16Bytes, s_,
                           kept_->path);
        if (chain) draft_block_ops(true);
      } else {
        Q27_CUDA(cudaMemcpyAsync(io_, vids_, size_t(T) * 4, cudaMemcpyDeviceToHost, s_));
        Q27_CUDA(cudaMemcpyAsync(io_ + kSpecMax, vtok_, size_t(T) * 4, cudaMemcpyDeviceToHost, s_));
      }
    };
    const int32_t seq = tree_res_->seq + 1;
    char key[160];
    snprintf(key, sizeof key, "%d %d %d %d %d %a %d %a %a", int(tree), int(chain), T, D, E, double(smp.temperature),
             smp.top_k, double(smp.top_p), double(smp.min_p));
    run(key, ops);
    if (tree) {
      tree_wait(*tree_res_, seq);
      m = tree_res_->m;
      memcpy(out, tree_res_->out, size_t(m) * 4);
      ext_result(seq_, tree_res_->deep, 0, m);
    } else {
      sync();
      const int32_t *tok = io_ + kSpecMax, *drafts = io_ + 1;
      int na = 0;
      while (na < D + E && tok[na] == drafts[na]) na++;
      m = na + 1;
      if (!smp.masked) ext_result(seq_, D, E, m);
      memcpy(out, tok, size_t(m) * 4);
    }
    last_block_ = T;
  }
  const int kept = m;
  m = std::min(m, seq_.left);
  bool eos = false;
  for (int i = 0; i < m; i++) {
    if ((eos = !seq_.ignore_eos && is_eos(out[i])) || out[i] == seq_.until) {
      m = i + 1;
      break;
    }
  }
  if (!plain) {  // commit: the anchor and the m - 1 drafts kept (positions P .. P + m - 1)
    seq_.ids.push_back(seq_.last);
    seq_.ids.insert(seq_.ids.end(), out, out + (m - 1));
    seq_.pos = P + m;
    if (!tree || m != kept) set_pos_dev();  // (a tree step's stream left it after the kept rows)
    release_behind(seq_);  // (only now: the verify's rows past the kept ones must not release the window's pages)
    if (!tree) draft_ctx(m, -m);
    chained_ = chain && m == kept, chained_uid_ = seq_.uid;
  }
  seq_.last = out[m - 1];
  if (seq_.left != INT_MAX) seq_.left -= m;
  if (eos) seq_.left = 0;
  return m;
}

}  // namespace q27
