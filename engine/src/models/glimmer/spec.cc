// Speculative decoding of the Glimmer runner (GlimmerModel::spec_begin / spec_step): the DFlash2 drafter (Qwen3.8-27B's
// draft.cc / draft.cu built with Glimmer's dimensions) drafts 15 tokens after the last one in one pass over its context
// (the target's layers 1 / 13 / 25 / 37 / 49 of every position run), the target verifies the chain in one forward of
// 16 rows, and every row's token is drawn with its position's key (spec.h's sample_key), so the output is the one
// forward_sample gives token by token whatever was drafted. One host sync per step.
#include <algorithm>
#include <climits>
#include <cstring>

#include "model.h"

namespace q27 {

namespace {
bool is_eos(int32_t t) { return t == Glimmer30B::kEos[0] || t == Glimmer30B::kEos[1]; }
constexpr size_t kW16Bytes =
    size_t(std::max(Glimmer30B::kQkvg, 8192)) * std::max(Glimmer30B::kHidden, Glimmer30B::kHeads * Glimmer30B::kHeadDim) * 2;
}  // namespace

void GlimmerModel::draft_ctx(int rows, int pos_add) {
  // (w16_: the dequantization scratch of a prompt chunk's BF16 GEMMs; nothing else uses it meanwhile)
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
  if (!ignore_eos && is_eos(first)) seq_.left = 0;
  last_block_ = 1;
  drafted_pos_ = -1;
  return first;
}

void GlimmerModel::draft_block() {
  // The block (anchor, mask x 15) at the anchor's position; its rows are the embedding's (not normed).
  int32_t* h = io_;
  h[0] = seq_.last;
  for (int i = 1; i < kSpecBlock; i++) h[i] = M::kMask;
  Q27_CUDA(cudaMemcpyAsync(bids_, h, kSpecBlock * 4, cudaMemcpyHostToDevice, s_));
  set_pos_dev();
  embed_fp4(w_.embed, bids_, kSpecBlock, draft_->x_rows(), s_, draft_embed_norm_);
  Q27_CUDA(cudaMemcpyAsync(vids_, bids_, 4, cudaMemcpyDeviceToDevice, s_));
  draft_->propose(bids_, pos_dev_, nullptr, w_.lm_head.w, lm_sfz_, lm_in_scale_, lm_in_scale_ * w_.lm_head.global,
                  SpecSampling{}, rng_, vids_, aq_, asf_, logits_, skinny_ws_, kSkinnyWsBytes, Lookup{}, s_);
}

namespace {
// The drafts of a step at position P (0: one token): a block's, cut at the context's and the output's end.
int step_drafts(int P, int max_tokens, int left) { return std::min({kSpecBlock - 1, max_tokens - P - 1, left - 1}); }
}  // namespace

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

void GlimmerModel::spec_set_masked(int area) {
  Q27_CHECK(area >= -1 && area < park_slots() && (area < 0 || areas_[size_t(area)].used), "spec_set_masked: no such sequence");
  Seq& q = area < 0 ? seq_ : areas_[size_t(area)].seq;
  q.smp.masked = true, q.until = -1;
  if (area < 0) drafted_pos_ = -1;
}

int GlimmerModel::spec_step(int32_t* out) {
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
  if (plain) {  // one token, as forward_sample
    out[0] = forward_sample(&seq_.last, 1, smp);
    m = 1;
    last_block_ = 1;
  } else {
    if (!drafted) draft_block();
    // Verify: anchor and D drafts at P .., each row's token drawn with its position's key (and its mask row).
    const int T = D + 1;
    ensure_pages(P + T);
    Q27_CUDA(cudaMemcpyAsync(ids_, vids_, size_t(T) * 4, cudaMemcpyDeviceToDevice, s_));
    chunk(T);
    logits(x_, T);
    if (smp.masked) {
      Q27_CUDA(cudaMemcpyAsync(mask_dev_, mask_host_, size_t(T) * kMaskWords * 4, cudaMemcpyHostToDevice, s_));
      mask_logits(logits_, M::kVocab, mask_dev_, kMaskWords, LaneRows::one(T), 1u, s_);
    }
    uint64_t* keys = reinterpret_cast<uint64_t*>(io_ + 32);
    for (int r = 0; r < T; r++) keys[r] = sample_key(smp.seed, uint64_t(P + 1 + r));
    Q27_CUDA(cudaMemcpyAsync(vkeys_, keys, size_t(T) * 8, cudaMemcpyHostToDevice, s_));
    const int top_k = smp.top_k >= 1 && smp.top_k <= 64 ? smp.top_k : 64;
    sample(logits_, T, M::kVocab, smp.temperature, top_k, smp.top_p, vkeys_, vtok_, s_, smp.min_p);
    Q27_CUDA(cudaMemcpyAsync(io_, vids_, size_t(T) * 4, cudaMemcpyDeviceToHost, s_));
    Q27_CUDA(cudaMemcpyAsync(io_ + 16, vtok_, size_t(T) * 4, cudaMemcpyDeviceToHost, s_));
    sync();
    const int32_t* drafts = io_ + 1;
    const int32_t* tok = io_ + 16;
    int na = 0;
    while (na < D && tok[na] == drafts[na]) na++;
    m = na + 1;
    memcpy(out, tok, size_t(m) * 4);
    last_block_ = T;
  }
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
    set_pos_dev();
    release_behind(seq_);  // (only now: the verify's rows past the kept ones must not release the window's pages)
    draft_ctx(m, -m);
  }
  seq_.last = out[m - 1];
  if (seq_.left != INT_MAX) seq_.left -= m;
  if (eos) seq_.left = 0;
  return m;
}

}  // namespace q27
