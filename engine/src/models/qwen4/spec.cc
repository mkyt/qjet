// Speculative decoding steps of Qwen4 (Qwen4Model::spec_begin / spec_step): draft, verify and commit in one call per
// step, one host sync per step, the next step launched before the call returns.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>

#include "common.h"
#include "memory.h"
#include "model.h"
#include "spec.h"  // (common: topk_rows)

namespace q27 {

void Qwen4Model::spec_set_drafter(int kind, int D) {
  Q27_CHECK(kind >= kNoDraft && kind <= kDFlash, "spec_set_drafter: kind 0 (none), 1 (MTP) or 2 (DFlash 2)");
  if (kind == kMtp) {
    Q27_CHECK(mtp_, "spec_set_drafter: no MTP block loaded");
    Q27_CHECK(D >= 1 && D < kSpecMax, "spec_set_drafter: MTP D 1..kSpecMax - 1");
  } else if (kind == kDFlash) {
    Q27_CHECK(dflash_, "spec_set_drafter: no DFlash 2 drafter loaded");
    Q27_CHECK(D >= 1 && D <= DF::kDraft, "spec_set_drafter: DFlash 2 D 1..7");
  }
  drop_pending();
  if (kind != spec_kind_) ad_ = Adapt{}, adapt_off_ = 0.f;  // (the depth estimate is the drafter's)
  spec_kind_ = kind, spec_dmax_ = kind == kNoDraft ? 0 : D;
  mtp_keep_ = kind == kMtp;  // (the MTP's cells of the steps in between stay unfilled: a later switch drafts worse)
}

void Qwen4Model::spec_default_drafter() {
  int kind = dflash_ ? kDFlash : mtp_ ? kMtp : kNoDraft, D = dflash_ ? DF::kDraft : mtp_ ? kMtpDepth : 0;
  if (const char* e = getenv("QWEN4_SPEC"); e && *e) {
    const std::string v = e;
    const size_t c = v.find(':');
    const std::string name = v.substr(0, c);
    kind = name == "dflash" ? kDFlash : name == "mtp" ? kMtp : name == "none" ? kNoDraft : -1;
    Q27_CHECK(kind >= 0, "QWEN4_SPEC: dflash:D, mtp:D or none");
    D = kind == kNoDraft ? 0 : c == std::string::npos ? (kind == kDFlash ? DF::kDraft : kMtpDepth) : atoi(v.c_str() + c + 1);
  }
  spec_set_drafter(kind, D);
  mtp_keep_ = true;  // (the low-level verify / commit / mtp_draft calls keep the MTP rows; spec_begin decides)
}

namespace {

bool is_eos(int32_t t) { return t == Qwen4Model::kEos[0] || t == Qwen4Model::kEos[1]; }

}  // namespace

void Qwen4Model::smp_set(const Sampling& smp) {
  Q27_CHECK(smp.top_p > 0.f && smp.top_p <= 1.f && smp.min_p >= 0.f && smp.min_p < 1.f,
            "sampling: top_p in (0, 1], min_p in [0, 1)");
  Q27_CHECK(smp.logprobs <= kMaxTopLogprobs, "sampling: at most 20 top logprobs");
  Q27_CHECK(smp.until < M::kVocab, "sampling: until out of the vocabulary");
  smp_ = smp;
  if (smp_.logprobs < 0) smp_.logprobs = -1;
  spec_temp_ = smp.temperature > 0.f ? smp.temperature : 0.f;
  spec_topk_ = smp.top_k <= 0 || smp.top_k > 64 ? 64 : smp.top_k;
  if (spec_topk_ == 1) spec_temp_ = 0.f;  // (top-1: greedy)
  spec_topp_ = smp.top_p, spec_minp_ = smp.min_p, spec_seed_ = smp.seed;
}

// Launched after k rows of logits (a verify block, or a prompt's last row as row 0). The top-k lists (with penalties:
// the top 64, penalized and sorted again, the first K of them used) in top_l_ / top_i_, the logprobs' raw lists behind
// them (rows kMaxTopLogprobs apart).
void Qwen4Model::sample_launch(int k, const int32_t* drafts, int D, int first_pos, bool screened, bool posted) {
  constexpr int V = M::kVocab;
  float* logits = logits_ + size_t(lrow_) * V;  // (a lane of a batched step: its rows, its mask slot)
  const int32_t* chain = ids_d_ + lrow_;
  uint32_t *mh = mask_host_ + size_t(lmask_) * kMaskWords, *md = mask_dev_ + size_t(lmask_) * kMaskWords;
  if (smp_.biased && (bias_n_ > 0 || bias_eos_before_ > 0))
    qw4::bias_rows(logits, V, k, bias_ids_d_, bias_vals_d_, bias_n_, eos_d_, 2, bias_eos_before_, first_pos, s_);
  if (smp_.masked) {  // (after the bias, as the 27B engine: a banned token stays banned whatever its bias)
    Q27_CUDA(cudaMemcpyAsync(md, mh, size_t(k) * kMaskWords * 4, cudaMemcpyHostToDevice, s_));
    mask_logits(logits, V, md, kMaskWords, LaneRows::one(k), 1u, s_);
  }
  const int K = spec_temp_ > 0.f ? spec_topk_ : 1;
  const int ld = penalized() ? 64 : K;
  if (screened)
    head_topk(lm_head_.w, head_hi_, k, V, M::kHidden, xq_, xds_, ld, logits, head_ws_, top_l_, top_i_, s_);
  else
    topk_rows(logits, k, V, ld, top_l_, top_i_, s_);
  if (penalized()) qw4::penalize_chain(top_l_, top_i_, k, counts_d_, chain, smp_.presence, smp_.frequency, s_);
  int32_t* li = top_i_ + kSpecMax * 64;
  float* ll = top_l_ + kSpecMax * 64;
  if (smp_.logprobs >= 0) logsoftmax_topk(logits, k, V, kMaxTopLogprobs, li, ll, s_);
  qw4::spec_chain_accept(top_l_, top_i_, K, ld, drafts, D, spec_temp_, spec_topp_, spec_minp_, spec_seed_,
                         first_pos, spec_out_d_, s_);
  if (penalized()) qw4::chain_count(counts_d_, spec_out_d_, 1, s_);
  if (smp_.logprobs >= 0) {
    qw4::chain_logprobs(logits, V, li, ll, smp_.logprobs, spec_out_d_, lp_d_, s_);
    Q27_CUDA(cudaMemcpyAsync(lp_h_, lp_d_, sizeof(Logprobs), cudaMemcpyDeviceToHost, s_));
  }
  if (!posted) Q27_CUDA(cudaMemcpyAsync(io_ti(), spec_out_d_, size_t(D + 2) * 4, cudaMemcpyDeviceToHost, s_));
}

void Qwen4Model::sample_read(int m) {
  if (smp_.logprobs < 0) {
    lp_last_.n = 0;
    return;
  }
  lp_last_ = *lp_h_;
  lp_last_.n = std::min(lp_last_.n, m);
}

// The token after ids[0..n) with the sampling set (smp_set): greedy without penalties, bias or logprobs from the host's
// top-1 (as forward_topk); else the device's sampler, one token as a verify of 1 (the decode graph's computation)
// committed, a longer prompt by chunks and the lm_head of its last row.
int32_t Qwen4Model::sample_next(const int32_t* ids, int n) {
  if (!smp_dev()) {
    int32_t first = -1;
    forward_topk(ids, n, 1, [&](int, const int32_t* ti, const float*) { first = ti[0]; }, true);
    lp_last_.n = 0;
    return first;
  }
  if (n == 1) {
    verify_launch(ids, 1, 1, 0, head_screen(1) ? kNoHead : kNoTop);
    sample_launch(1, nullptr, 0, pos_ + 1, head_screen(1));
    Q27_CUDA(cudaStreamSynchronize(s_));
    commit(1);
  } else {
    ple_hint(ids, n);
    int T = 0;
    for (int c0 = 0; c0 < n; c0 += T) {
      T = prefill_cut(std::min(chunk_, n - c0), n - c0 <= chunk_);
      forward(ids + c0, T, c0 + T < n ? Out::kNone : Out::kLast);
      if (c0 + T < n) prefill_done();  // (not after the last chunk: its logits are read below)
    }
    constexpr int D = M::kHidden;
    mm(lm_head_, xq_ + size_t(out_row_) * D, xds_ + size_t(out_row_) * D / 32, 1, logits_);
    sample_launch(1, nullptr, 0, pos_);
    Q27_CUDA(cudaStreamSynchronize(s_));
  }
  Q27_CHECK(io_ti()[0] == 1, "sample: bad sampler result");
  sample_read(1);
  return io_ti()[1];
}

int32_t Qwen4Model::spec_begin(const int32_t* ids, int n, const Sampling& smp, int max_new) {
  Q27_CHECK(n >= 1, "spec_begin: an empty prompt");
  drop_pending();
  spec_k_ = 0, spec_dd_ = -1, last_block_ = 0;
  if (getenv("QWEN4_ADAPT_LOG")) {
    fprintf(stderr, "[adapt] D:");
    for (int d = 0; d < 8; d++) fprintf(stderr, " %d", adapt_hist_[d]);
    fprintf(stderr, " L:");
    for (int d = 0; d < 8; d++) fprintf(stderr, " %d", adapt_lh_[d]);
    fprintf(stderr, " off %.2f tau %.3f rho %.2f S %.2f %.2f %.2f %.2f %.2f %.2f %.2f\n", adapt_off_, adapt_tau_,
            adapt_rho_, ad_.S[0], ad_.S[1], ad_.S[2], ad_.S[3], ad_.S[4], ad_.S[5], ad_.S[6]);
  }
  std::fill(std::begin(adapt_hist_), std::end(adapt_hist_), 0);
  std::fill(std::begin(adapt_lh_), std::end(adapt_lh_), 0);
  ad_ = Adapt{}, adapt_last_sync_ = 0.0;  // (a new request: the prior depth estimate)
  ext_reach_ = false, ext_prev_ = ext_wait_ = ext_fails_ = 0, ext_win_ = kExtFirst;
  mtp_keep_ = spec_kind_ == kMtp;
  smp_set(smp);
  const int32_t first = sample_next(ids, n);
  dv_seen(ids + std::max(0, n - 256), std::min(n, 256));
  dv_seen(&first, 1);
  spec_last_ = first;
  spec_left_ = max_new > 0 ? max_new - 1 : INT_MAX;
  if (!smp_.ignore_eos && is_eos(first)) spec_left_ = 0;
  if (spec_left_ > 0 && first != smp_.until && pos_ < max_tokens_ && !smp_.masked) {
    launch_ahead();
    if (spec_k_)
      adapt_last_sync_ = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
  }
  return first;
}

int32_t Qwen4Model::forward_sample(const int32_t* ids, int n, const Sampling& smp) {
  Q27_CHECK(n >= 1, "forward_sample: no tokens");
  drop_pending();
  spec_k_ = 0, spec_dd_ = -1, spec_last_ = -1;  // (spec_step needs a spec_begin again)
  smp_set(smp);
  return sample_next(ids, n);
}

// The next step launched before returning; the KV pool out of pages: not launched (the next spec_step launches it
// and throws KvFull then, the tokens returned now kept).
void Qwen4Model::launch_ahead() {
  try {
    const int64_t g0 = graph_new_;
    spec_launch();
    adapt_fresh_ = graph_new_ != g0;
  } catch (const KvFull&) {
    spec_k_ = 0, spec_dd_ = -1;
  }
}

void Qwen4Model::spec_draft_launch(bool adapt) {
  int kind = spec_kind_, D = std::min(spec_dmax_, max_tokens_ - pos_ - 1);
  if (kind == kMtp && mtp_rows_ == 0) kind = kNoDraft;  // (after a plain decode step or a switch: nothing to chain on)
  if (kind == kDFlash && pos_ + DF::kBlock > max_tokens_) kind = kNoDraft;
  if (D < 1) kind = kNoDraft;
  spec_probe_ = false;
  if (chained_) {  // (chain_launch drafted: its result is what is waited for)
    chained_ = false;
    look_.n = 0;
    if (adapt && adapt_on_) ext_look();
    if (adapt) front_launch();
    ad_.zero = 0, spec_probe_ = adapt && adapt_on_, spec_dpos_ = pos_;
    chain_wait(chain_h_->seq);
    h_io_[0] = spec_last_;
    memcpy(io_drafts(), chain_h_->drafts, sizeof chain_h_->drafts);
    memcpy(df_conf_h_, chain_h_->conf, sizeof chain_h_->conf);
    spec_src_ = kDFlash, spec_ext_ = 0, spec_dd_ = spec_probe_ ? conf_depth(df_conf_h_, D) : D;
    if (adapt && !spec_probe_ && spec_dd_ >= 1) spec_ext_ = ext_plan(spec_dd_);
    if (spec_ext_) memcpy(h_io_ + 1 + spec_dd_, ext_tok_, size_t(spec_ext_) * 4);
    return;
  }
  if (adapt && adapt_on_ && kind == kDFlash && !smp_.masked) {
    const int a = adapt_depth();
    if (a == 0 && ++ad_.zero % kAdaptProbe != 0) kind = kNoDraft;  // (a probe: drafted, none verified)
    if (a) ad_.zero = 0;
    D = std::min(D, a);
    spec_probe_ = kind == kDFlash;
    spec_dpos_ = pos_;
    if (conf_on_ && kind == kDFlash) D = std::min(spec_dmax_, max_tokens_ - pos_ - 1);  // (chosen below)
  }
  // (the MTP's cells need every token, and its first draft pays almost everywhere: 1 at least)
  if (adapt_on_ && kind == kMtp) D = std::min(D, adapt && !smp_.masked ? std::max(1, adapt_depth()) : kMtpFixed);
  if (kind == kNoDraft) D = 0;
  if (kind == kMtp) D = mtp_draft_launch(spec_last_, D);
  if (kind == kDFlash) dflash_draft_launch(spec_last_);
  const int32_t* drafts = kind == kMtp ? mtp_out_d_ : kind == kDFlash ? df_out_ : nullptr;
  look_.n = spec_ext_ = 0;
  const bool conf = spec_probe_ && conf_on_;
  if (conf) ext_look();
  const int nc = spec_probe_ ? DF::kDraft : D;  // (the estimate compares all the drafts with the output)
  if (nc) Q27_CUDA(cudaMemcpyAsync(io_drafts(), drafts, size_t(nc) * 4, cudaMemcpyDeviceToHost, s_));
  if (conf) {
    Q27_CUDA(cudaMemcpyAsync(df_conf_h_, df_conf_, DF::kDraft * sizeof(float), cudaMemcpyDeviceToHost, s_));
    Q27_CUDA(cudaStreamSynchronize(s_));
    D = conf_depth(df_conf_h_, D);
  }
  spec_src_ = kind, spec_dd_ = D;
  if (!conf && adapt && D >= 1 && !smp_.masked) spec_ext_ = ext_plan(D);  // (a single sequence's step: spec_launch)
  if (spec_ext_) memcpy(h_io_ + 1 + D, ext_tok_, size_t(spec_ext_) * 4);  // (verify_body copies them after the drafts)
}

int64_t Qwen4Model::ext_match(int* m_out) {
  if (ext_max_ <= 0 || smp_.logprobs >= 0 || spec_last_ < 0) return -1;
  constexpr int kKeys[2] = {kExtMinMatch, kExtStartMatch};
  constexpr uint32_t kMask = (1u << kExtTabBits) - 1;
  const int64_t L = int64_t(hist_.size());
  auto S = [&](int64_t i) { return i < L ? hist_[size_t(i)] : spec_last_; };
  auto key = [&](int64_t end, int n) {  // (the n tokens ending at S[end])
    uint64_t h = 0x9E3779B97F4A7C15ull * uint64_t(n);
    for (int j = 0; j < n; j++) h = (h ^ uint64_t(uint32_t(S(end - j)))) * 0x100000001B3ull;
    return uint32_t(h ^ (h >> 29)) & kMask;
  };
  if (ext_tab_[0].empty())
    for (auto& t : ext_tab_) t.assign(size_t(1) << kExtTabBits, 0);
  if (int64_t(ext_indexed_) > L) ext_indexed_ = 0;  // (a shorter history: indexed again)
  if (ext_indexed_ == 0 && ++ext_gen_ == 0)  // (a new generation for each indexing from the start; wrapped: clear once)
    for (auto& t : ext_tab_) std::fill(t.begin(), t.end(), 0), ext_gen_ = 1;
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
  *m_out = bm;
  return bm < kExtMinMatch ? -1 : best;
}

// The end of the earlier occurrence in S (ext_plan) that a lookup extension of the next step continues, -1: none now.
int64_t Qwen4Model::ext_find() {
  if (ext_wait_ > 0 || !ext_reach_) return -1;
  int m = 0;
  const int64_t p = ext_match(&m);
  return m < (ext_prev_ > 0 ? kExtMinMatch : kExtStartMatch) ? -1 : p;
}

// look_: the tokens after the anchor (spec_last_) at its latest earlier occurrence.
void Qwen4Model::ext_look() {
  look_ = Look{};
  const int64_t p = ext_match(&look_.m), L = int64_t(hist_.size());
  if (p < 0) return;
  const int n = int(std::min<int64_t>(kSpecMax - 1, L - p));
  for (int i = 0; i < n; i++) {
    const int64_t at = p + 1 + i;
    const int32_t tok = at < L ? hist_[size_t(at)] : spec_last_;
    if (tok < 0 || tok >= M::kVocab) break;  // (a synthetic image token id)
    look_.tok[look_.n++] = tok;
  }
  look_.next = pos_ + 1;
}

// The lookup extension's rows for a step of D drafts (QWEN4_SPEC_EXTEND): S = hist_, then the anchor (spec_last_).
// The rule (as the 27B engine's P3-41): it starts on a long match (kExtStartMatch) after a step that accepted all its
// rows and goes on while the steps do and the lookup matches (kExtMinMatch); an extended step that took fewer
// continuation tokens than about its rows' cost pauses it for 2, 4, .. 64 steps (ext_result).
int Qwen4Model::ext_plan(int D) {
  if (ext_max_ <= 0 || smp_.logprobs >= 0 || spec_last_ < 0) return 0;
  if (ext_wait_ > 0) {
    ext_wait_--;
    return 0;
  }
  if (!ext_reach_) return 0;
  const int E = std::min({ext_max_, ext_win_, kSpecMax - 1 - D, max_tokens_ - pos_ - 1 - D});
  if (E <= 0) return 0;
  const int64_t best = ext_find(), L = int64_t(hist_.size());
  if (best < 0) return 0;
  auto S = [&](int64_t i) { return i < L ? hist_[size_t(i)] : spec_last_; };
  // S[best + 1 ..] continues S[.. L]: past the drafts' D positions, the rows (at most S's end; stop before any
  // synthetic image token id >= kVocab, matching Glimmer's ext_plan).
  const int64_t c0 = best + 1 + D;
  const int lim = int(std::min<int64_t>(E, L + 1 - c0));
  int n = 0;
  for (; n < lim; n++) {
    const int32_t tok = S(c0 + n);
    if (tok < 0 || tok >= M::kVocab) break;
    ext_tok_[n] = tok;
  }
  return n;
}

// The step's result: D drafts and E continuation rows verified, m tokens accepted (the bonus included).
void Qwen4Model::ext_result(int D, int E, int m) {
  if (E > 0 && m - 1 >= D) {  // (the walk reached the continuation)
    const int took = m - 1 - D;
    if (took >= std::max(2, (m - took) / 4)) {
      ext_fails_ = 0;
    } else {
      ext_fails_ = std::min(ext_fails_ + 1, 6);
      ext_wait_ = 1 << ext_fails_;
    }
  }
  ext_reach_ = m == D + E + 1;
  if (E > 0) ext_win_ = ext_reach_ ? std::min(2 * ext_win_, int(kSpecMax)) : kExtFirst;  // (the next window)
  ext_prev_ = E;
}

// The prior step times (ms, RTX 5090, 400 W, a short context): D = 0 a plain step, else the draft and a verify
// of D + 1 rows. Only their shape matters (the measured steps replace them).
static constexpr float kAdaptPriorT[8] = {2.95f, 3.76f, 4.21f, 4.22f, 4.75f, 4.82f, 5.24f, 5.34f};
static constexpr float kAdaptPriorS[7] = {0.6f, 0.45f, 0.35f, 0.3f, 0.25f, 0.2f, 0.15f};
static constexpr float kAdaptAlpha = 0.1f;  // the moving average of [L > j] (per drafted step)
// The MTP's: a pass per draft, so T(D) has another shape, and S[j] is the share of the drafts j accepted among those
// reached (the drafts before it accepted): the drafts are the step's own, a deeper one is not known.
static constexpr float kMtpPriorT[8] = {3.47f, 4.28f, 4.54f, 5.17f, 5.76f, 6.22f, 6.83f, 7.4f};
static constexpr float kMtpPriorS[7] = {0.8f, 0.75f, 0.75f, 0.75f, 0.75f, 0.75f, 0.75f};
static constexpr float kMtpAlpha = 0.05f;

// Chances near 1 are told apart (most drafts of code and JSON are there): bins of 1 - c by factors of 2.
int Qwen4Model::conf_bin(float c) {
  const float r = std::max(1.f - c, 1e-6f);
  return std::clamp(int(-std::log2(r) * 1.5f), 0, kConfBins - 1);
}

float Qwen4Model::conf_rate(float c) const {
  constexpr float kPrior = 8.f;  // (steps the drafter's own number counts for)
  const int b = conf_bin(c);
  return (conf_ok_[b] + kPrior * c) / (conf_n_[b] + kPrior);
}

void Qwen4Model::conf_seen(float c, bool ok) {
  constexpr float kKeep = 0.995f;
  const int b = conf_bin(c);
  conf_ok_[b] = kKeep * conf_ok_[b] + (ok ? 1.f : 0.f), conf_n_[b] = kKeep * conf_n_[b] + 1.f;
}

// The rows verified: the anchor, D drafts, and after all 7 the tokens of a lookup that agrees with every one of them,
// as many as give the most tokens per expected time. Rows past the 8th cost more: the kernels for up to 8 rows end.
int Qwen4Model::conf_depth(const float* c, int dmax) {
  const float ram = ex_nram_ ? adapt_tau_ * adapt_rho_ : 0.f;
  // (the draft is paid already: no draft verified saves only the rows)
  const float t0 = 2.f * kAdaptPriorT[1] - kAdaptPriorT[2];
  float acc = 1.f, reach = 1.f, best = 1.f / (t0 + adapt_off_ + ram);
  int bd = 0;
  for (int D = 1; D <= std::min(dmax, int(DF::kDraft)); D++) {
    reach *= conf_rate(c[D - 1]);
    acc += reach;
    const float v = acc / (kAdaptPriorT[D] + adapt_off_ + ram * float(D + 1));
    if (v > best) best = v, bd = D;
  }
  constexpr int ND = DF::kDraft;
  spec_ext_ = 0;
  if (dmax < ND || look_.n <= ND || front_ || !std::equal(look_.tok, look_.tok + ND, io_drafts())) return bd;
  constexpr float kFirst = 0.65f, kRow = 0.22f, kPrior = 4.f;  // (ms; the steps the prior counts for)
  constexpr float kPriorOk[kLookBins] = {0.55f, 0.75f, 0.85f, 0.9f, 0.93f, 0.96f, 0.98f};
  const int emax = std::min({ext_max_, look_.n - ND, kSpecMax - 1 - ND, max_tokens_ - pos_ - 1 - ND});
  for (int e = 1; e <= emax; e++) {
    const int b = look_bin(look_.m + ND + e - 1);
    reach *= (look_ok_[b] + kPrior * kPriorOk[b]) / (look_n_[b] + kPrior);
    acc += reach;
    const float v = acc / (kAdaptPriorT[ND] + kFirst + kRow * float(e) + adapt_off_ + ram * float(ND + e + 1));
    if (v > best) best = v, bd = ND, spec_ext_ = e;
  }
  std::copy_n(look_.tok + ND, spec_ext_, ext_tok_);
  return bd;
}

int Qwen4Model::adapt_depth() {
  const bool mtp = spec_kind_ == kMtp;
  const float* prior = mtp ? kMtpPriorT : kAdaptPriorT;
  if (!ad_.init) {
    std::copy_n(mtp ? kMtpPriorS : kAdaptPriorS, 7, ad_.S);
    ad_.init = true;
  }
  const float ram = ex_nram_ ? adapt_tau_ * adapt_rho_ : 0.f;  // (ms per verify row)
  auto T = [&](int D) { return prior[D] + adapt_off_ + ram * float(D + 1); };
  const int dmax = std::min(spec_dmax_, int(DF::kDraft));
  float acc = 1.f, best = 1.f / T(0), reach = 1.f;
  int bd = 0;
  for (int D = 1; D <= dmax; D++) {
    reach = mtp ? reach * ad_.S[D - 1] : ad_.S[D - 1];
    acc += reach;
    if (acc / T(D) > best) best = acc / T(D), bd = D;
  }
  adapt_hist_[bd]++;
  return bd;
}

// The step just read (anchor at pos_, not yet committed; out[0..m) at pos_ + 1 ..): its drafts kept, the kept
// drafts compared with the tokens, the finished ones into S; the step's time (now - the previous step's sync,
// when it was launched ahead and not a probe) into T(D).
void Qwen4Model::adapt_record(const int32_t* out, int m, double now, int D, int Dd) {
  if (spec_probe_) {
    AdaptRec r;
    std::copy(io_drafts(), io_drafts() + DF::kDraft, r.d);
    if (conf_on_) std::copy(df_conf_h_, df_conf_h_ + DF::kDraft, r.c);
    r.next = pos_ + 1, r.k = 0;
    if (ad_.recs.size() >= 8) ad_.recs.erase(ad_.recs.begin());
    ad_.recs.push_back(r);
    if (look_.n) {
      if (ad_.looks.size() >= 8) ad_.looks.erase(ad_.looks.begin());
      ad_.looks.push_back(look_);
    }
  }
  std::erase_if(ad_.looks, [&](Look& r) {
    for (int j = std::max(0, r.next - pos_ - 1); j < m; j++, r.next++, r.k++) {
      if (r.next != pos_ + 1 + j || r.k == r.n) return true;  // (a gap, or its end)
      const int b = look_bin(r.m + r.k);
      const bool ok = out[j] == r.tok[r.k];
      look_ok_[b] = 0.99f * look_ok_[b] + (ok ? 1.f : 0.f), look_n_[b] = 0.99f * look_n_[b] + 1.f;
      if (!ok) return true;
    }
    return r.k == r.n;
  });
  for (size_t i = 0; i < ad_.recs.size();) {
    AdaptRec& r = ad_.recs[i];
    bool done = false;
    for (int j = 0; j < m && !done; j++) {
      const int p = pos_ + 1 + j;
      if (p < r.next) continue;
      if (p > r.next) {  // (a gap: tokens from elsewhere, dropped unused)
        r.k = -1, done = true;
        break;
      }
      if (out[j] == r.d[r.k] && ++r.k < DF::kDraft) {
        r.next++;
      } else {
        done = true;
      }
    }
    if (done) {
      if (r.k >= 0) adapt_lh_[r.k]++;
      if (conf_on_)
        for (int j = 0; j <= std::min(r.k, int(DF::kDraft) - 1); j++) conf_seen(r.c[j], j < r.k);  // (tested ones)
      if (r.k >= 0)
        for (int j = 0; j < DF::kDraft; j++) ad_.S[j] += kAdaptAlpha * ((r.k > j ? 1.f : 0.f) - ad_.S[j]);
      ad_.recs.erase(ad_.recs.begin() + i);
    } else {
      i++;
    }
  }
  if (spec_src_ == kMtp && Dd >= 1 && ad_.init) {
    const int L = std::min(m - 1, Dd), n = std::min(L + 1, Dd);  // (the drafts accepted; reached)
    for (int j = 0; j < 7; j++) {
      const float x = j < L ? 1.f : 0.f;
      ad_.S[j] += j < n ? kMtpAlpha * (x - ad_.S[j]) : 0.25f * kMtpAlpha * (kMtpPriorS[j] - ad_.S[j]);
    }
    if (L < 8) adapt_lh_[L]++;
  }
  const bool probe = spec_probe_ && D == 0;
  if (adapt_last_sync_ > 0.0 && !adapt_fresh_ && !probe && D >= 0 && D <= DF::kDraft) {
    const float prior = (spec_kind_ == kMtp ? kMtpPriorT : kAdaptPriorT)[D];
    const float dt = float((now - adapt_last_sync_) * 1e3), x = dt - prior;
    if (x > -2.f && x < 3.f * prior) {  // (not a pause of the caller's)
      if (ex_nram_)
        adapt_px_ = x, adapt_pd_ = D;  // (adapt_cost, once ex_adapt has counted the step's RAM experts)
      else
        adapt_off_ += 0.05f * (x - adapt_off_);
    }
  }
}

void Qwen4Model::adapt_cost(float x, int D, int n) {
  constexpr float kKeep = 0.95f, kRidge = 200.f;
  const float fn = float(n);
  adapt_rho_ += 0.1f * (fn / float(D + 1) - adapt_rho_);
  adapt_w_ = kKeep * adapt_w_ + 1.f, adapt_sn_ = kKeep * adapt_sn_ + fn, adapt_snn_ = kKeep * adapt_snn_ + fn * fn;
  adapt_sx_ = kKeep * adapt_sx_ + x, adapt_snx_ = kKeep * adapt_snx_ + fn * x;
  const float b = adapt_snx_ + kRidge * kAdaptTau0, a = adapt_snn_ + kRidge;
  const float det = adapt_w_ * a - adapt_sn_ * adapt_sn_;
  if (det <= 1e-3f) return;
  adapt_tau_ = std::clamp((adapt_w_ * b - adapt_sn_ * adapt_sx_) / det, 0.f, 0.3f);
  adapt_off_ = (adapt_sx_ - adapt_tau_ * adapt_sn_) / adapt_w_;
}

void Qwen4Model::spec_verify_launch() {
  const int kind = spec_src_, D = spec_dd_;
  Q27_CHECK(D >= 0, "spec: the step is not drafted");
  spec_dd_ = -1;
  const int32_t* drafts = kind == kMtp ? mtp_out_d_ : kind == kDFlash ? df_out_ : nullptr;
  const int E = spec_ext_, k = D + 1 + E;  // (E: a lookup extension's rows after the drafts)
  chain_ = false;
  if (smp_dev()) {
    // (src = kind: 0 the host's token, 1 / 2 the drafter's)
    verify_launch(&spec_last_, k, 1, kind, head_screen(k) ? kNoHead : kNoTop, E);
    chain_ = chain_ok(k);
    if (chain_) {
      Q27_CUDA(cudaEventRecord(ev_chain_, s_));
      Q27_CUDA(cudaStreamWaitEvent(s2_, ev_chain_));
      graph_run(dgraphs_, k, [&] { df_ctx(k); }, s2_);
      Q27_CUDA(cudaEventRecord(ev_chain_, s2_));
    }
    sample_launch(k, E ? ids_d_ + 1 : drafts, D + E, pos_ + 1, head_screen(k), chain_);
    if (chain_) chain_launch(k);
  } else {
    verify_launch(&spec_last_, k, 1, kind, 0, E);
  }
  spec_k_ = k;
}

void Qwen4Model::spec_draft(int32_t* chain) {
  Q27_CHECK(spec_last_ >= 0 && smp_.masked, "spec_draft: not a masked sequence (spec_begin with masked)");
  Q27_CHECK(!spec_k_, "spec_draft: a step in flight");
  Q27_CHECK(spec_left_ > 0, "spec_draft: max_new tokens already output, or an end-of-sequence id");
  if (pos_ >= max_tokens_) throw KvFull("qwen4: the sequence would exceed max_tokens");
  spec_draft_launch();
  Q27_CUDA(cudaStreamSynchronize(s_));
  const int B = spec_block();
  chain[0] = spec_last_;
  for (int i = 1; i < B; i++) chain[i] = i <= spec_dd_ ? io_drafts()[i - 1] : -1;
}

void Qwen4Model::spec_set_masked(int a) {
  if (a >= 0) {  // (a parked sequence: nothing in flight)
    SeqHost& h = parked(a).h;
    Q27_CHECK(h.spec_last >= 0, "spec_set_masked: spec_begin first");
    h.smp.masked = true, h.smp.until = -1;
    return;
  }
  Q27_CHECK(spec_last_ >= 0, "spec_set_masked: spec_begin first");
  drop_pending();
  spec_dd_ = -1;
  smp_.masked = true, smp_.until = -1;  // (the reasoning has ended)
}

int Qwen4Model::spec_step(int32_t* out, bool ahead) {
  Q27_CHECK(spec_last_ >= 0, "spec_step: spec_begin first");
  if (smp_.masked) {
    Q27_CHECK(!spec_k_ && spec_dd_ >= 0, "spec_step: a masked sequence's step is drafted first (spec_draft)");
    spec_verify_launch();
  } else if (!spec_k_) {
    Q27_CHECK(spec_left_ > 0, "spec_step: max_new tokens already output, or an end-of-sequence id");
    if (pos_ >= max_tokens_) throw KvFull("qwen4: the sequence would exceed max_tokens");
    spec_launch();
  }
  if (chain_)
    chain_wait(chain_h_->step);
  else
    Q27_CUDA(cudaStreamSynchronize(s_));
  const int D = spec_k_ - 1, E = spec_ext_, Dd = D - E;  // (Dd drafts, then E continuation rows)
  spec_k_ = 0;
  int m = 0;
  if (smp_dev()) {  // (the sampler's count and tokens)
    const int32_t* res = chain_ ? chain_h_->out : io_ti();
    m = res[0];
    Q27_CHECK(m >= 1 && m <= D + 1, "spec_step: bad accept result");
    memcpy(out, res + 1, size_t(m) * 4);
  } else {
    int32_t ch[kSpecMax];
    memcpy(ch, io_drafts(), size_t(Dd) * 4);
    memcpy(ch + Dd, ext_tok_, size_t(E) * 4);
    const int32_t* res = io_ti();
    int na = 0;
    while (na < D && res[na] == ch[na]) na++;
    memcpy(out, ch, size_t(na) * 4);
    out[na] = res[na];
    m = na + 1;
  }
  const int raw_m = m;
  if (!smp_.masked) ext_result(Dd, E, m);
  m = std::min(m, spec_left_);
  bool eos = false, until = false;
  for (int i = 0; i < m; i++) {
    if ((eos = !smp_.ignore_eos && is_eos(out[i])) || (until = out[i] == smp_.until)) {
      m = i + 1;
      break;
    }
  }
  // sample_launch counted all raw_m accepted tokens; undo any tokens discarded after spec_left_ / EOS / until.
  if (smp_dev() && penalized() && m < raw_m) count_tokens(counts_d_, spec_out_d_ + 1 + m, raw_m - m, -1, s_);
  const bool adapt = adapt_on_ && spec_kind_ != kNoDraft && !smp_.masked;
  const double now = adapt ? std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count()
                           : 0.0;
  if (adapt) adapt_record(out, m, now, E ? -1 : D, Dd);  // (an extended step's time: not a T(D))
  if (E) memcpy(io_drafts() + Dd, ext_tok_, size_t(E) * 4);  // (after adapt_record: a probe's drafts; for commit)
  spec_ext_ = 0;
  chained_ = chain_ && m == raw_m;
  chain_ = false;
  commit(m, chained_);
  sample_read(m);
  last_block_ = D + 1;
  dv_seen(out, m);
  spec_last_ = out[m - 1];
  if (spec_left_ != INT_MAX) spec_left_ -= m;
  if (eos) spec_left_ = 0;
  const bool deferred = ex_deferred();  // (ex_adapt after the next step's launch, beside it)
  if (deferred)
    ex_count_issue();
  else
    ex_adapt(0);
  const bool pd = adapt && adapt_pd_ >= 0;
  if (!deferred && pd && ex_step_nram_ >= 0) adapt_cost(adapt_px_, adapt_pd_, ex_step_nram_);
  adapt_last_sync_ = 0.0;
  if (ahead && !until && spec_left_ > 0 && pos_ < max_tokens_ && !smp_.masked) {
    launch_ahead();
    if (adapt && spec_k_) adapt_last_sync_ = now;
  }
  chained_ = false;
  if (deferred) {
    ex_adapt(0);
    if (pd && ex_step_nram_ >= 0) adapt_cost(adapt_px_, adapt_pd_, ex_step_nram_);
  }
  adapt_pd_ = -1;
  return m;
}

void Qwen4Model::penalty_init(const int32_t* ids, int n) {
  drop_pending();
  Q27_CUDA(cudaMemsetAsync(counts_d_, 0, size_t(M::kVocab) * 4, s_));
  for (int i = 0; i < n; i++) Q27_CHECK(ids[i] >= 0 && ids[i] < M::kVocab, "penalty_init: token id out of range");
  for (int c0 = 0; c0 < n; c0 += chunk_) {  // (through the pinned h_io_ and ids_d_)
    const int c = std::min(chunk_, n - c0);
    memcpy(h_io_, ids + c0, size_t(c) * 4);
    Q27_CUDA(cudaMemcpyAsync(ids_d_, h_io_, size_t(c) * 4, cudaMemcpyHostToDevice, s_));
    count_tokens(counts_d_, ids_d_, c, 1, s_);
    Q27_CUDA(cudaStreamSynchronize(s_));
  }
  Q27_CUDA(cudaStreamSynchronize(s_));
}

void Qwen4Model::bias_set(const int32_t* ids, const float* vals, int n, int eos_before) {
  Q27_CHECK(n >= 0 && n <= kMaxBias, "bias_set: at most 300 entries");
  for (int i = 0; i < n; i++) Q27_CHECK(ids[i] >= 0 && ids[i] < M::kVocab, "bias_set: token id out of range");
  drop_pending();
  if (n) {
    Q27_CUDA(cudaMemcpyAsync(bias_ids_d_, ids, size_t(n) * 4, cudaMemcpyHostToDevice, s_));
    Q27_CUDA(cudaMemcpyAsync(bias_vals_d_, vals, size_t(n) * 4, cudaMemcpyHostToDevice, s_));
    Q27_CUDA(cudaStreamSynchronize(s_));  // (pageable sources: copied before the call returns)
  }
  bias_n_ = n, bias_eos_before_ = std::max(0, eos_before);
}

void Qwen4Model::cache_stats(int64_t* out) const {
  // lookups, hits, prompt tokens, cached tokens, saved, evicted, checkpoints, free KV pages, pages only checkpoints
  // hold, pool pages, KV pages of a parking area, state slots (the paged KV pool, 64 tokens a page); then
  // (QJET_KV_RAM_GIB) checkpoint pages in host RAM, checkpoints moved there, brought back; then (QWEN4_EXPERTS_LEND)
  // the pages the pool has now, the MiB of experts and of prefill staging buffers lent to it. With lending the pool's
  // pages and the free ones count the pages it can still grow by (QWEN4_KV_RAM_GIB: and the host pages, which the
  // pages it has now include once mapped).
  const int64_t grow = kv_vmm_ ? kv_cap_pages_ - pool_pages_ + kvr_cap_ - kvr_pages_ : 0;
  const CacheStats& st = ckpts_.stats;
  const int64_t v[18] = {st.lookups, st.hits, st.prompt_tokens, st.cached_tokens, st.saved, st.evicted, ckpt_count(), int64_t(free_pages_.size()) + grow, ckpt_pages(),
                         pool_pages_ + kvr_pages_ + grow, 0,
                         ckpt_slots_.size(),
                         int64_t(kvh_chunks_.size()) * kKvhChunk - int64_t(kvh_free_.size()), kvh_moved_, kvh_back_,
                         pool_pages_ + kvr_pages_, int64_t(ex_lent_ >> 20),
                         ex_stage_lent_ ? int64_t((ex_sva_->chunks() * ex_sva_->chunk()) >> 20) : 0};
  memcpy(out, v, sizeof v);
}

std::string Qwen4Model::memory_report() const {
  // The pools as the 27B reports them (weights, kv, state, activations on the device; host pools), so the stats UI
  // breaks the KV pool down the same way. With QWEN4_EXPERTS_LEND the routed experts are those in VRAM with nothing
  // lent and the KV pool the chunks mapped now (the stats UI follows both with cache_stats' pool_mapped_pages and
  // experts_lent_mib); "kvpage" is one KV page's bytes.
  std::vector<std::map<std::string, size_t>> dev(dmem_, dmem_ + kPools);
  if (ex_va_) dev[kPoolWeights]["routed experts"] += ex_va_->mapped_bytes() + ex_lent_;
  size_t kv = 0;
  for (const auto& a : kv_va_) kv += a->mapped_bytes();
  if (kv) dev[kPoolKv]["K / V and indexer keys"] += kv;
  if (ex_sva_) dev[kPoolAct]["expert staging (QWEN4_EXPERTS_STAGE)"] += ex_sva_->chunks() * ex_sva_->chunk();
  static const char* kNames[kPools] = {"weights", "kv", "state", "activations"};
  std::string r;
  auto pool = [&](const char* name, bool host, const std::vector<std::pair<std::string, size_t>>& items) {
    size_t sum = 0;
    for (const auto& it : items) sum += it.second;
    r += std::string("pool\t") + name + "\t" + (host ? "1" : "0") + "\t" + std::to_string(sum) + "\n";
    for (const auto& [what, bytes] : items)
      if (bytes) r += std::string("item\t") + name + "\t" + what + "\t" + std::to_string(bytes) + "\n";
  };
  for (int p = 0; p < kPools; p++) pool(kNames[p], false, {dev[p].begin(), dev[p].end()});
  size_t hextra = ex_hextra_.size() * kExChunk;
  pool("host weights", true,
       {{ple_io_ ? "n-gram rows read from the file (pinned)" : "n-gram table (pinned)", table_bytes_},
        {"experts in host RAM (pinned)", ex_host_bytes_ + hextra}});
  pool("state cache", true, {{"prefix cache checkpoints (STATE_HOST_CACHE)", size_t(ckpt_slots_.max()) * area_bytes_}});
  size_t kvr = 0;
  for (const auto& a : kv_va_) kvr += a->host_bytes();
  if (kvh_budget_ || kvr)
    pool("KV in host RAM", true, {{"checkpoint KV pages (QJET_KV_RAM_GIB)", kvh_budget_},
                                  {"QSA K / V pages (QWEN4_KV_RAM_GIB)", kvr}});
  r += "slots\t" + std::to_string(ckpt_slots_.max()) + "\t" + std::to_string(area_bytes_) + "\n";
  r += "kvpage\t" + std::to_string(kvh_page_bytes_) + "\n";
  return r;
}

void Qwen4Model::device_memory(int64_t* out) const {
  size_t fr = 0, tot = 0;
  Q27_CUDA(cudaMemGetInfo(&fr, &tot));
  const char* m = getenv("WDDM_MARGIN_GIB");
  const double budget = double(free_at_start_) - (m && *m ? atof(m) : 0.6) * 1073741824.0;
  out[0] = int64_t(fr), out[1] = int64_t(tot), out[2] = int64_t(free_at_start_), out[3] = int64_t(std::max(0.0, budget));
}

size_t Qwen4Model::vmm_bytes() const {
  size_t b = (ex_va_ ? ex_va_->mapped_bytes() : 0) + (ex_sva_ ? ex_sva_->mapped_bytes() : 0);
  for (const auto& a : kv_va_) b += a->mapped_bytes();
  return b;
}

}  // namespace q27
