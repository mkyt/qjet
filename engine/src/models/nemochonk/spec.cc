// NemoChonk runner (see model.h): decode steps of 1 to kMaxLanes sequences, with the MTP block's drafts (or the DFlash2
// drafter's: dflash.cc).
//
// A step: the MTP block reads the hidden states of the positions the last step kept (their KV rows; the last one runs in
// full and drafts), up to 2 more passes draft on from its own output; the model runs each sequence's last token and
// drafts in one forward; every row's token is drawn with its position's key and the host keeps the rows whose input was
// the token drawn before them. The forward leaves the delta-rule states alone; commit replays the kept rows onto them
// (attention rows past the kept ones are overwritten by the next step). One host sync a step.
#include <algorithm>
#include <climits>
#include <cstring>

#include "model.h"

namespace q27 {

namespace {
constexpr float kDraftMinP = 0.05f;  // a draft's least probability, of the likeliest's: few logits to compute (sift.h)
// How often the model takes a draft its block gave the probability p (measured: hardly less for p = 0.8 than for 0.3).
float taken(float p) { return p >= 0.95f ? 0.8f : p >= 0.85f ? 0.6f : p >= 0.35f ? 0.33f : 0.22f; }
// A row pays when the step gets to it and keeps its token this often, a draft (its pass and its row) when the step gets
// that far this often: the time of either next to that of a token.
constexpr float kRowPays = 0.25f, kDraftPays = 0.7f;
}  // namespace

NemoChonkModel::View NemoChonkModel::lane_view(const std::vector<LaneRow>& lanes, nc::LaneMap* m, const nc::LaneMap* dev) {
  View v;
  int longest = 0;
  for (const LaneRow& l : lanes) {
    const int z = v.lanes++;
    m->first[z] = v.T, m->lane_slot[z] = l.slot, m->end[z] = l.pos + 1;
    for (int d = 0; d < l.rows; d++) {
      if (d % 2 == 0) m->pair[v.sq.pairs] = v.T, m->pair_n[v.sq.pairs++] = std::min(2, l.rows - d);
      m->slot[v.T] = l.slot, m->pos[v.T] = l.pos + d, m->depth[v.T++] = l.depth + d;
    }
    longest = std::max(longest, l.pos + l.rows);
  }
  m->first[v.lanes] = v.T;
  // (the length rounded up in steps of an eighth to a quarter of it: few graphs)
  int step = 2048;
  while (step * 8 <= longest) step *= 2;
  v.len = std::min(max_tokens_, int(round_up(longest, step)));
  v.sq.lm = dev, v.sq.pt = pt_, v.sq.pages = pages_;
  v.conv = slots_, v.ssm = slots_ + int64_t(gdps_) * nc::kConvState;
  return v;
}

// Runs ops on s_: as they are the first time a shape is seen, then from its captured graph.
void NemoChonkModel::step_graph(int kind, const View& v, const std::function<void()>& ops) {
  if (!graphs_on_) return ops();
  StepGraph& g = graphs_[{kind, v.T, v.lanes, v.sq.pairs, v.len}];
  if (g.seen++ == 0) return ops();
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

void NemoChonkModel::keep_hidden(const View& v) {
  nc::Out o;
  if (drafter_) {  // (its last feature)
    o.a.b = tap_at(ddims::kCtxFeatures - 1);
    return nc::read_norm(h_, v.T, head_read_, head_norm_, o, s_);
  }
  o.x = hid_;
  nc::read_norm(h_, v.T, head_read_, head_norm_, o, s_);
  nc::lane_hidden(hid_, v.sq.lm, v.T, pend_at(0), stride_, true, s_);
}

void NemoChonkModel::commit(const View& v) {
  Q27_CUDA(cudaMemcpyAsync(keep_d_, keep_, kMaxLanes * 4, cudaMemcpyHostToDevice, s_));
  nc::gdp_commit(rep_x_, rep_k_, rep_v_, rep_g_, rep_b_, rep_rows_, gdps_, v.sq.lm, keep_d_, v.lanes, v.conv, v.ssm,
                 stride_, s_);
}

void NemoChonkModel::flush_pending(Seq& s) {
  if (s.pend <= 1) return;
  sync();
  const int n = s.pend - 1;
  const View c = lane_view({{s.slot, s.pos - s.pend, n, 0}}, &io_->ctx, &io_d_->ctx);
  for (int d = 0; d < n; d++) io_->ctx_ids[d] = s.ids[size_t(s.pos - n + d)];
  Q27_CUDA(cudaMemcpyAsync(io_d_, io_, sizeof(Io), cudaMemcpyHostToDevice, s_));
  nc::lane_hidden(hid_, &io_d_->ctx, n, pend_at(0), stride_, false, s_);
  mtp_context(io_d_->ctx_ids, hid_, c);
  Q27_CUDA(cudaMemcpyAsync(pend_at(s.slot), pend_at(s.slot) + int64_t(n) * M::kHidden, size_t(M::kHidden) * 4,
                           cudaMemcpyDeviceToDevice, s_));
  s.pend = 1;
  plan_.ready = false;
  sync();
}

// Rows r0 .. r0 + T - 1 of logits (one sequence's) -> out[r0 ..]; lane: the caller's lane (its mask rows, logprobs).
void NemoChonkModel::sample_rows(const float* logits, int r0, int T, const Seq& q, int lane, uint64_t* keys, int32_t* out, bool sifted) {
  float* l = const_cast<float*>(logits) + int64_t(r0) * M::kVocab;
  const Sampling& smp = q.smp;
  if (raced(smp)) return nc::race_rows(sift_, sifted, logits, r0, T, smp.temperature, keys, out, s_);
  const LaneRows lr = LaneRows::one(T);
  Penalty pen;
  LogprobSink lps;
  if (smp.biased) {  // (one row)
    BiasLanes bl;
    bl.list[0] = bias_ + q.slot, bl.pos[0] = &io_d_->ver.end[0] + (r0 ? plan_lane(r0) : 0);
    bias_logits(l, M::kVocab, bl, lr, s_);
  }
  if (smp.masked) mask_logits(l, M::kVocab, mask_dev_ + size_t(lane) * kSpecBlock * kMaskWords, kMaskWords, lr, 1u, s_);
  if (smp.presence != 0.f || smp.frequency != 0.f)
    pen.counts = pen_ + size_t(q.slot) * M::kVocab, pen.presence = smp.presence, pen.frequency = smp.frequency;
  if (smp.logprobs >= 0)
    lps.n = std::min(smp.logprobs, kMaxTopLogprobs), lps.tv = lpv_, lps.ti = lpi_, lps.out = lp_dev_ + lane;
  const int top_k = smp.top_k >= 1 && smp.top_k <= 64 ? smp.top_k : 64;
  sample(l, T, M::kVocab, smp.temperature, top_k, smp.top_p, keys + r0, out + r0, s_, smp.min_p, pen, lps);
}

int NemoChonkModel::plan_lane(int row) const {
  int z = 0;
  while (z + 1 < plan_.n && io_->ver.first[z + 1] <= row) z++;
  return z;
}

int32_t NemoChonkModel::spec_begin(const int32_t* ids, int n, const Sampling& smp, int max_new, int until,
                                   bool ignore_eos) {
  const int32_t t = forward_sample(ids, n, smp);
  Seq& q = seq_;
  q.smp = smp, q.until = until, q.ignore_eos = ignore_eos, q.last = t, q.uid = ++uid_;
  q.left = max_new > 0 ? max_new - 1 : INT_MAX;
  if (!ignore_eos && t == M::kEos) q.left = 0;
  return t;
}

void NemoChonkModel::spec_set_masked(int area) {
  Q27_CHECK(area >= -1 && area < park_slots() && (area < 0 || areas_[size_t(area)].used), "spec_set_masked: no such sequence");
  Seq& q = lane_seq(area);
  q.smp.masked = true, q.until = -1;
  plan_.ready = false;
}

// The step's lanes and rows, their pages, everything the device reads, uploaded.
void NemoChonkModel::plan_step(const int32_t* lanes, int n, bool masked_drafts, bool more) {
  Q27_CHECK(n >= 1 && n <= max_lanes(), "spec_step_lanes: 1 .. MAX_SEQS lanes");
  Plan p;
  p.n = n;
  int D[kMaxLanes];
  for (int i = 0; i < n; i++) {
    Q27_CHECK(lanes[i] >= -1 && lanes[i] < park_slots() && (lanes[i] < 0 || areas_[size_t(lanes[i])].used), "spec_step_lanes: no such sequence");
    for (int j = 0; j < i; j++) Q27_CHECK(lanes[j] != lanes[i], "spec_step_lanes: a sequence twice");
    const Seq& q = lane_seq(lanes[i]);
    Q27_CHECK(q.last >= 0 && q.left > 0, "spec_step: spec_begin first; not after the last token");
    if (q.pos >= max_tokens_) throw KvFull("nemochonk: the sequence would exceed max_tokens");
    const Sampling& s = q.smp;
    const bool one = !has_draft() || s.biased || s.logprobs >= 0 || s.presence != 0.f || s.frequency != 0.f || (s.masked && !masked_drafts);
    D[i] = one ? 0 : std::max(0, std::min({drafts_, q.left - 1, max_tokens_ - q.pos - 1}));
    if (more && lookup_on_ && D[i] == drafts_) {
      const nc::Lookup::Guess g = lookup_.guess(q.ids, q.last, q.uid, std::min(D[i], M::kDrafts), std::min({nc::Lookup::kMost, q.left - 1, max_tokens_ - q.pos - 1}), guess_);
      if (drafter_ && !g.sure) continue;  // (it drafts further than a guess after its tokens would)
      if (g.sure) D[i] = 0;
      // (few lengths of steps: few graphs)
      for (int T : {5, 6, 8, 12, 16, 24, 32})
        if (T <= 1 + D[i] + g.n) p.more = T - 1 - D[i];
    }
  }
  for (int pass = 0, z = 0; pass < 2; pass++)
    for (int i = 0; i < n; i++)
      if ((D[i] > 0) == (pass == 0)) p.at[z] = i, p.lanes[z] = lanes[i], p.D[z] = D[i], p.drafted += D[i] > 0, p.maxd = std::max(p.maxd, D[i]), z++;
  for (int z = 0; z < n; z++) ensure_pages(lane_seq(p.lanes[z]), lane_seq(p.lanes[z]).pos + 1 + p.D[z] + p.more);
  sync();
  std::copy(guess_, guess_ + p.more, io_->more);
  p.ready = true;
  plan_ = p;
  if (!drafter_ || !p.drafted) fill_step();  // (else propose says how many rows)
}

void NemoChonkModel::fill_step() {
  Plan& p = plan_;
  const int n = p.n;
  std::vector<LaneRow> ver;
  int r = 0;
  for (int z = 0; z < n; z++) {
    const Seq& q = lane_seq(p.lanes[z]);
    ver.push_back({q.slot, q.pos, 1 + p.D[z] + p.more, 0});
    io_->last[z] = q.last;
    for (int d = 0; d <= p.D[z] + p.more; d++) io_->keys[r++] = sample_key(q.smp.seed, q.pos + 1 + d);
    for (int d = 0; mtp_ && d < p.maxd; d++) io_->dkeys[d][z] = sample_key(q.smp.seed, q.pos + 1 + d);
  }
  p.ver = lane_view(ver, &io_->ver, &io_d_->ver);
}

// The MTP block's part of the planned step: the pending rows' KV, then the drafts.
void NemoChonkModel::draft_step(bool whole) {
  Plan& p = plan_;
  if (drafter_) {
    if (p.drafted) propose(), fill_step();
    Q27_CUDA(cudaMemcpyAsync(io_d_, io_, sizeof(Io), cudaMemcpyHostToDevice, s_));
    return;
  }
  const bool confident = !whole;
  float reach = 1.f;
  std::vector<LaneRow> ctx;
  std::vector<View> dr;
  View c;
  if (mtp_) {
    int r = 0;
    for (int z = 0; z < p.n; z++) {
      const Seq& q = lane_seq(p.lanes[z]);
      const int rows = q.pend - (p.D[z] > 0);  // (a drafted lane's last one runs in full below)
      if (rows <= 0) continue;
      ctx.push_back({q.slot, q.pos - q.pend, rows, 0});
      for (int d = 0; d < rows; d++) {
        const int at = q.pos - q.pend + 1 + d;
        io_->ctx_ids[r++] = at < q.pos ? q.ids[size_t(at)] : q.last;
      }
    }
    if (!ctx.empty()) c = lane_view(ctx, &io_->ctx, &io_d_->ctx);
    for (int d = 0; d < p.maxd; d++) {
      std::vector<LaneRow> rows;
      for (int z = 0; z < p.drafted; z++) {
        const Seq& q = lane_seq(p.lanes[z]);  // (a lane out of drafts: a row at its last draft's place, not used)
        rows.push_back({q.slot, q.pos - 1 + std::min(d, p.D[z]), 1, q.pend - 1});
      }
      dr.push_back(lane_view(rows, &io_->dr[d], &io_d_->dr[d]));
    }
  }
  Q27_CUDA(cudaMemcpyAsync(io_d_, io_, sizeof(Io), cudaMemcpyHostToDevice, s_));
  if (!ctx.empty())
    step_graph(kGraphCtx, c, [&] {
      nc::lane_hidden(hid_, &io_d_->ctx, c.T, pend_at(0), stride_, false, s_);
      mtp_context(io_d_->ctx_ids, hid_, c);
    });
  for (int d = 0; d < p.maxd; d++) {
    const View& v = dr[size_t(d)];
    const int32_t* ids = d ? draft_d_ + (d - 1) * kMaxLanes : io_d_->last;
    expect(mtp_->at, 1, v.T);
    step_graph(kGraphDraft + d, v, [&] {
      if (d == 0) nc::lane_hidden(mtp_h_, &io_d_->dr[0], v.T, pend_at(0), stride_, false, s_);
      mtp_forward(ids, mtp_h_, v);
    });
    Seq qs[kMaxLanes];  // (the proposal: the request's distribution without its grammar)
    float margin[kMaxLanes];
    bool sift = true;
    for (int z = 0; z < v.T; z++) {
      qs[z].smp = lane_seq(p.lanes[z]).smp, qs[z].smp.masked = false;
      if (sift_.on()) qs[z].smp.min_p = std::max(qs[z].smp.min_p, kDraftMinP);
      sift = (margin[z] = sift_margin(qs[z].smp)) >= 0.f && sift;  // (kDraftMinP: none is raced)
    }
    mtp_head(v.T, sift ? margin : nullptr);
    for (int z = 0; z < p.drafted; z++) {
      const Seq& q = qs[z];
      sample_rows(logits_, z, 1, q, 0, io_d_->dkeys[d], draft_d_ + d * kMaxLanes, sift);
    }
    if (p.n > 1 || !sift || !confident) continue;
    // One sequence: no more drafts than are likely to be kept
    nc::draft_probs(logits_, 1, draft_d_ + d * kMaxLanes, &qs[0].smp.temperature, prob_d_, s_);
    sync();
    const float get = reach * taken(*prob_);
    const int D = get >= kRowPays ? d + 1 : d;
    reach = get;
    if (D == d + 1 && (reach >= kDraftPays || D == p.maxd)) continue;
    const Seq& q = lane_seq(p.lanes[0]);
    p.D[0] = D, p.more = 0;
    p.ver = lane_view({{q.slot, q.pos, 1 + D, 0}}, &io_->ver, &io_d_->ver);
    Q27_CUDA(cudaMemcpyAsync(&io_d_->ver, &io_->ver, sizeof io_->ver, cudaMemcpyHostToDevice, s_));
    break;
  }
}

void NemoChonkModel::spec_draft_lanes(const int32_t* lanes, int n, int32_t* chain) {
  std::fill(chain, chain + size_t(n) * kSpecBlock, -1);
  plan_step(lanes, n, true, false);
  draft_step(true);
  if (mtp_) Q27_CUDA(cudaMemcpyAsync(draft_, draft_d_, size_t(M::kDrafts) * kMaxLanes * 4, cudaMemcpyDeviceToHost, s_));
  sync();
  const int32_t* drafts = drafter_ ? io_->chain : draft_;
  for (int z = 0; z < n; z++) {
    int32_t* c = chain + size_t(plan_.at[z]) * kSpecBlock;
    c[0] = lane_seq(plan_.lanes[z]).last;
    for (int d = 0; d < plan_.D[z]; d++) c[1 + d] = drafts[d * kMaxLanes + z];
  }
}

int NemoChonkModel::spec_step(int32_t* out) {
  const int32_t lane = -1;
  int32_t n = 0;
  step_lanes(&lane, 1, out, &n, true);
  return n;
}

void NemoChonkModel::step_lanes(const int32_t* lanes, int n, int32_t* out, int32_t* counts, bool more) {
  bool ready = plan_.ready && plan_.n == n;
  for (int z = 0; ready && z < n; z++) ready = lanes[plan_.at[z]] == plan_.lanes[z];
  if (!ready) plan_step(lanes, n, false, more), draft_step(!more);
  plan_.ready = false;
  const Plan& p = plan_;
  for (int z = 0; z < n; z++)
    if (lane_seq(p.lanes[z]).smp.masked) {
      const size_t at = size_t(p.at[z]) * kSpecBlock * kMaskWords;
      Q27_CUDA(cudaMemcpyAsync(mask_dev_ + at, mask_host_ + at, size_t(1 + p.D[z]) * kMaskWords * 4, cudaMemcpyHostToDevice, s_));
    }
  const View& v = p.ver;
  expect_model(v.T);
  step_graph(!p.more ? kGraphStep : p.D[0] ? kGraphMore : kGraphGuess, v, [&] {
    nc::verify_ids(&io_d_->ver, v.lanes, io_d_->last, drafter_ ? io_d_->chain : draft_d_, io_d_->more, p.more ? 1 + p.D[0] : 0, ids_d_, s_);
    forward(v);
    if (has_draft()) keep_hidden(v);
  });
  float margin[nc::kStepRows];
  bool sift = true;
  for (int z = 0; z < n; z++) {
    const float m = sift_margin(lane_seq(p.lanes[z]).smp);
    sift = sift && m != kAll;
    std::fill(margin + io_->ver.first[z], margin + io_->ver.first[z] + 1 + p.D[z] + p.more, m);
  }
  head(0, v.T, logits_, sift ? margin : nullptr, io_d_->keys);
  for (int z = 0; z < n; z++)
    sample_rows(logits_, io_->ver.first[z], 1 + p.D[z] + p.more, lane_seq(p.lanes[z]), p.at[z], io_d_->keys, tok_d_, sift);
  Q27_CUDA(cudaMemcpyAsync(tok_, tok_d_, nc::kStepRows * 4, cudaMemcpyDeviceToHost, s_));
  if (mtp_) Q27_CUDA(cudaMemcpyAsync(draft_, draft_d_, size_t(M::kDrafts) * kMaxLanes * 4, cudaMemcpyDeviceToHost, s_));
  Q27_CUDA(cudaMemcpyAsync(lp_, lp_dev_, kMaxLanes * sizeof(Logprobs), cudaMemcpyDeviceToHost, s_));
  sync();
  const int32_t* drafts = drafter_ ? io_->chain : draft_;
  int32_t slot[kMaxLanes], from[kMaxLanes];
  for (int z = 0; z < n; z++) {
    Seq& q = lane_seq(p.lanes[z]);
    slot[z] = q.slot, from[z] = q.pos;
    const int32_t* t = tok_ + io_->ver.first[z];
    int32_t guess[nc::kStepRows];
    for (int d = 0; d < p.D[z]; d++) guess[d] = drafts[d * kMaxLanes + z];
    std::copy_n(io_->more, p.more, guess + p.D[z]);
    const int m = taken_tokens(t, accepted_tokens(t, guess, p.D[z] + p.more), INT_MAX,
                               [&](int32_t x) { return x == q.until || (!q.ignore_eos && x == M::kEos); });
    std::copy_n(t, m, out + p.at[z] * kSpecBlock);
    counts[p.at[z]] = keep_[z] = m;
    if (more && lookup_on_) lookup_.result(p.D[z], p.more, m);
    lane_block_[p.at[z]] = 1 + p.D[z] + p.more;
    last_lp_[p.at[z]] = q.smp.logprobs >= 0 ? lp_[p.at[z]] : Logprobs{};
    q.ids.push_back(q.last);
    q.ids.insert(q.ids.end(), t, t + m - 1);
    q.pos += m, q.last = t[m - 1];
    if (mtp_) q.pend = m;
    if (q.left != INT_MAX) q.left -= m;
    if (!q.ignore_eos && q.last == M::kEos) q.left = 0;
  }
  commit(v);
  if (drafter_) append_step(n, io_->ver.first, slot, from, keep_);
}

}  // namespace q27
