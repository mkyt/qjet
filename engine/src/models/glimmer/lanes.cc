// Batched steps of the Glimmer runner (GlimmerModel::spec_step_lanes): up to MAX_SEQS decoding sequences, the running
// one and parked ones (their pages, penalty / bias rows and drafter rings stay where they are), run one step together.
// Each lane verifies its own block: the anchor and the drafter's drafts (GLIMMER_LANE_ROWS rows), or the anchor alone
// (1 row) for a lane with penalties, logit bias or logprobs, or without the drafter. A lane with grammar masks is
// drafted when spec_draft_lanes prepares the step (the host then writes a mask row per verify row), else 1 row. The rows are packed (lane z in
// rows lfirst[z] ..); a row's attention reads its lane's position and page tables (GKv's lane fields). Every row is
// computed as in a step of its sequence alone (the W4A16 GEMV in chunks of 16 rows, the MLP's skinny kernels in
// slices of 64, the lm_head in passes of whole lanes, per-row attention), so the tokens are the ones spec_step gives.
// When all lanes draft and none has a grammar mask (the usual case), they share the rows instead: spec_step_shared.
#include <algorithm>
#include <climits>
#include <cstring>
#include <string>

#include "model.h"

namespace q27 {

namespace {
bool is_eos(int32_t t) { return t == Glimmer30B::kEos[0] || t == Glimmer30B::kEos[1]; }
}  // namespace

void GlimmerModel::spec_draft_lanes(const int32_t* lanes, int n, int32_t* chain) {
  Q27_CHECK(lio_host_ && n >= 1 && n <= max_lanes(), "spec_draft_lanes: 1..MAX_SEQS lanes (MAX_SEQS > 1)");
  lanes_prepare(lanes, n, true);
  // The verify tokens: the anchors (the host's) and the drafts (in the device's vids).
  Q27_CUDA(cudaMemcpyAsync(lio_host_->vids, lio_dev_->vids, size_t(lplan_.first[n]) * 4, cudaMemcpyDeviceToHost, s_));
  sync();
  for (int z = 0; z < n; z++) {
    for (int i = 0; i < kLaneSlot; i++) chain[kLaneSlot * z + i] = -1;
    std::copy_n(lio_host_->vids + lplan_.first[z], lplan_.T[z], chain + kLaneSlot * z);
  }
  lplan_.ready = true;
}

void GlimmerModel::lanes_prepare(const int32_t* lanes, int n, bool drafted_masked) {
  LanePlan& L = lplan_;
  L.ready = false, L.n = n;
  std::copy_n(lanes, n, L.lanes);
  int* D = L.D;
  int* T = L.T;
  int* first = L.first;
  Seq* q[kMaxLanes];
  int dl[kMaxLanes];
  for (int z = 0; z < n; z++) {
    const int a = lanes[z];
    Q27_CHECK(a >= -1 && a < park_slots() && (a < 0 || areas_[size_t(a)].used), "spec_step_lanes: no such sequence");
    for (int j = 0; j < z; j++) Q27_CHECK(lanes[j] != a, "spec_step_lanes: a sequence twice");
    q[z] = &lane_seq(a);
    Q27_CHECK(q[z]->last >= 0, "spec_step_lanes: spec_begin first");
    Q27_CHECK(q[z]->left > 0, "spec_step_lanes: max_new tokens already output, or an end-of-sequence id");
    if (q[z]->pos >= opt_.max_tokens) throw KvFull("glimmer: the sequence would exceed max_tokens");
    const int P = q[z]->pos;
    // (the verify rows of a drafted lane: GLIMMER_LANE_ROWS, at least 32 in all or 8 a lane, at most 16 a lane; every row costs
    // the batched step; 0: one row, no drafts)
    const int cap = n == 1 ? kSpecBlock : lane_rows_ == 0 ? 1 : std::clamp(std::max(lane_rows_, std::min(8, 32 / n)), 1, kSpecBlock);
    const bool one = no_drafts(q[z]->smp) || (q[z]->smp.masked && !drafted_masked);
    D[z] = one ? 0 : std::max(0, std::min({cap - 1, opt_.max_tokens - P - 1, q[z]->left - 1}));
    T[z] = D[z] + 1;
  }
  first[0] = 0;
  for (int z = 0; z < n; z++) first[z + 1] = first[z] + T[z];
  const int R = first[n];
  // The pages first (KvFull before any work; pages added to the earlier lanes stay theirs).
  for (int z = 0; z < n; z++) add_pages(*q[z], q[z]->pos + T[z]);

  // The upload: positions, rows, attention groups, the anchors, the drafter's blocks, the keys, the page tables.
  sync();  // (the staging buffer: the previous step's copy is done)
  LaneIo& io = *lio_host_;
  int ng = 0, nd = 0;
  for (int z = 0; z < n; z++) {
    const Seq& s = *q[z];
    io.pos[z] = s.pos, io.pos_end[z] = s.pos + T[z], io.lfirst[z] = first[z];
    for (int r = 0; r < T[z]; r++) {
      const int row = first[z] + r;
      io.rlane[row] = z;
      io.keys[row] = sample_key(s.smp.seed, uint64_t(s.pos + 1 + r));
      io.vids[row] = r == 0 ? s.last : 0;
    }
    for (int g = 0; g < T[z]; g += glimmer::kAttnGroup) io.lgroup[ng++] = first[z] + g;
    std::copy(s.gp.begin(), s.gp.end(), io.tables() + size_t(z) * max_pages_);
    std::copy(s.sp.begin(), s.sp.end(), io.tables() + size_t(opt_.max_seqs + z) * max_pages_);
    if (D[z] > 0) {
      io.bids[kSpecBlock * nd] = s.last;
      for (int i = 1; i < kSpecBlock; i++) io.bids[kSpecBlock * nd + i] = M::kMask;
      io.dpos[nd] = s.pos;
      dl[nd++] = z;
    }
  }
  io.lfirst[n] = R;
  lanes_kv_.ngroups = ng;
  Q27_CUDA(cudaMemcpyAsync(lio_dev_, lio_host_, lio_bytes_, cudaMemcpyHostToDevice, s_));

  // The drafts: the drafted lanes' blocks, draft_lanes_ at a time (the drafter's batch rows).
  for (int c0 = 0; c0 < nd; c0 += draft_lanes_) {
    const int nc = std::min(draft_lanes_, nd - c0);
    DraftLanes dlz;
    dlz.n = nc;
    int rows[kMaxLanes];
    for (int k = 0; k < nc; k++) {
      const int z = dl[c0 + k];
      dlz.ring_k[k] = lane_ring(lanes[z], false), dlz.ring_v[k] = lane_ring(lanes[z], true), rows[k] = kSpecBlock;
    }
    dlz.pos = lio_dev_->dpos + c0;
    dlz.lr.set(nc, rows);
    SelectLanes sl;
    sl.lr = dlz.lr;
    embed(lio_dev_->bids + kSpecBlock * c0, kSpecBlock * nc, draft_->x_rows(), draft_embed_norm_);
    draft_->propose_lanes(dlz, lio_dev_->bids + kSpecBlock * c0, nullptr, w_.lm_head.w, lm_sfz_, lm_in_scale_,
                          lm_in_scale_ * w_.lm_head.global, sl, lrng_ + 2 * c0, ldraft_ + kSpecBlock * c0,
                          ltrees_ + c0, aq_, asf_, logits_, skinny_ws_, kSkinnyWsBytes, s_);
    for (int k = 0; k < nc; k++) {
      const int z = dl[c0 + k];
      Q27_CUDA(cudaMemcpyAsync(lio_dev_->vids + first[z] + 1, ldraft_ + kSpecBlock * (c0 + k) + 1, size_t(D[z]) * 4,
                               cudaMemcpyDeviceToDevice, s_));
    }
  }
}

const bf16* GlimmerModel::lane_ring(int a, bool v) {
  if (a < 0) return static_cast<const bf16*>(v ? draft_->ring_v() : draft_->ring_k());
  return reinterpret_cast<const bf16*>(act_.at<char>(areas_[size_t(a)].ring) + (v ? ring_bytes_ / 2 : 0));
}

void GlimmerModel::spec_step_lanes(const int32_t* lanes, int n, int32_t* out, int32_t* counts) {
  Q27_CHECK(lio_host_ && n >= 1 && n <= max_lanes(), "spec_step_lanes: 1..MAX_SEQS lanes (MAX_SEQS > 1)");
  // (spec_draft_lanes prepared this step: the same lanes; else prepare it here, masked lanes with one row)
  const bool ready = lplan_.ready && lplan_.n == n && std::equal(lanes, lanes + n, lplan_.lanes);
  if (!ready && lanes_share_ok(lanes, n)) {
    lplan_.ready = false;
    spec_step_shared(lanes, n, out, counts);
    return;
  }
  if (!ready) lanes_prepare(lanes, n, false);
  lplan_.ready = false;
  const int* D = lplan_.D;
  const int* T = lplan_.T;
  const int* first = lplan_.first;
  const int R = first[n];
  Seq* q[kMaxLanes];
  bool running = false;
  for (int z = 0; z < n; z++) q[z] = &lane_seq(lanes[z]), running |= lanes[z] < 0;
  LaneIo& io = *lio_host_;

  // The verify forward of all rows, then the logits in passes of whole lanes (64 rows at most) and each lane's draws.
  Q27_CUDA(cudaMemcpyAsync(ids_, lio_dev_->vids, size_t(R) * 4, cudaMemcpyDeviceToDevice, s_));
  lanes_kv_.rlane = lio_dev_->rlane, lanes_kv_.lfirst = lio_dev_->lfirst, lanes_kv_.lgroup = lio_dev_->lgroup;
  lanes_kv_.lane_stride = max_pages_;  // (ngroups: lanes_prepare)
  lanes_fwd_ = true;
  try {
    chunk(R);
    for (int z0 = 0; z0 < n;) {
      int z1 = z0 + 1;
      while (z1 < n && first[z1 + 1] - first[z0] <= kLogitRows) z1++;
      logits(x_ + size_t(first[z0]) * M::kHidden, first[z1] - first[z0]);
      for (int z = z0; z < z1; z++) {
        const Sampling& smp = q[z]->smp;
        const int idx = lanes[z] < 0 ? 0 : 1 + lanes[z];  // (the penalty / bias row)
        float* lg = logits_ + size_t(first[z] - first[z0]) * M::kVocab;
        const LaneRows lr = LaneRows::one(T[z]);
        if (smp.biased) {
          BiasLanes bl;
          bl.list[0] = bias_ + idx, bl.pos[0] = lio_dev_->pos_end + z;
          bias_logits(lg, M::kVocab, bl, lr, s_);
        }
        if (smp.masked) {
          uint32_t* mrow = mask_dev_ + size_t(kSpecBlock) * z * kMaskWords;  // (a row per verify row)
          Q27_CUDA(cudaMemcpyAsync(mrow, mask_host_ + size_t(kSpecBlock) * z * kMaskWords,
                                   size_t(T[z]) * kMaskWords * 4, cudaMemcpyHostToDevice, s_));
          mask_logits(lg, M::kVocab, mrow, kMaskWords, lr, 1u, s_);
        }
        Penalty pen;  // (as the single steps: a plain lane's draw is counted, forward_sample's; a verify's is not)
        if (D[z] == 0)
          pen.counts = pen_ + size_t(idx) * M::kVocab, pen.presence = smp.presence, pen.frequency = smp.frequency;
        LogprobSink lps;
        if (smp.logprobs >= 0)
          lps.n = std::min(smp.logprobs, kMaxTopLogprobs), lps.tv = lpv_, lps.ti = lpi_, lps.out = lp_dev_ + z;
        const int top_k = smp.top_k >= 1 && smp.top_k <= 64 ? smp.top_k : 64;
        sample(lg, T[z], M::kVocab, smp.temperature, top_k, smp.top_p, lio_dev_->keys + first[z], ltok_ + first[z],
               s_, smp.min_p, pen, lps);
      }
      z0 = z1;
    }
  } catch (...) {
    lanes_fwd_ = false;
    throw;
  }
  lanes_fwd_ = false;
  int32_t* htok = io.lgroup;  // (pinned: the staging's groups are not read again this step)
  Q27_CUDA(cudaMemcpyAsync(io.vids, lio_dev_->vids, size_t(R) * 4, cudaMemcpyDeviceToHost, s_));
  Q27_CUDA(cudaMemcpyAsync(htok, ltok_, size_t(R) * 4, cudaMemcpyDeviceToHost, s_));
  bool any_lp = false;
  for (int z = 0; z < n; z++) any_lp |= q[z]->smp.logprobs >= 0;
  if (any_lp) Q27_CUDA(cudaMemcpyAsync(lp_, lp_dev_, size_t(n) * sizeof(Logprobs), cudaMemcpyDeviceToHost, s_));
  sync();

  // Accept, stop, commit.
  int32_t* kept = reinterpret_cast<int32_t*>(io.bids);  // (pinned: the rows kept per lane, for the drafter)
  for (int z = 0; z < n; z++) {
    const int32_t* drafts = io.vids + first[z] + 1;
    const int32_t* tok = htok + first[z];
    int m = 1;
    while (m - 1 < D[z] && tok[m - 1] == drafts[m - 1]) m++;
    lane_take(z, *q[z], tok, m, out, counts);
    kept[z] = counts[z];
    lane_block_[z] = T[z];
    last_lp_[z] = q[z]->smp.logprobs >= 0 ? lp_[z] : Logprobs{};
  }
  for (int z = n; z < kMaxLanes; z++) lane_block_[z] = 0;

  // The drafter's context: each lane's kept rows (draft_lanes_ lanes at a time).
  if (draft_) {
    Q27_CUDA(cudaMemcpyAsync(lkept_, kept, size_t(n) * 4, cudaMemcpyHostToDevice, s_));
    for (int z0 = 0; z0 < n; z0 += draft_lanes_) {
      const int nc = std::min(draft_lanes_, n - z0);
      DraftLanes dlz;
      dlz.n = nc, dlz.pos = lio_dev_->pos + z0;
      for (int k = 0; k < nc; k++)
        dlz.ring_k[k] = lane_ring(lanes[z0 + k], false), dlz.ring_v[k] = lane_ring(lanes[z0 + k], true);
      dlz.lr.set(nc, T + z0);
      draft_->append_ctx_lanes(dlz, cap_ + size_t(first[z0]) * ddims::kCtxFeatures * M::kHidden, lkept_ + z0, lmap_,
                               skinny_ws_, kSkinnyWsBytes, s_);
    }
  }
  if (running) {  // (the running sequence's tables and position for its single steps)
    upload_tables(0);
    set_pos_dev();
  }
  sync();  // (the staging buffer and kept: pinned, read by the copies above)
}

// A lane's m tokens (up to an end-of-sequence id, its until token or its last one): the output and the sequence's state.
void GlimmerModel::lane_take(int z, Seq& s, const int32_t* tok, int m, int32_t* out, int32_t* counts) {
  m = std::min(m, s.left);
  bool eos = false;
  for (int i = 0; i < m; i++) {
    if ((eos = !s.ignore_eos && is_eos(tok[i])) || tok[i] == s.until) {
      m = i + 1;
      break;
    }
  }
  int32_t* o = out + kLaneSlot * z;
  memcpy(o, tok, size_t(m) * 4);
  counts[z] = m;
  s.ids.push_back(s.last);
  s.ids.insert(s.ids.end(), o, o + (m - 1));
  s.pos += m;
  release_behind(s);
  s.last = o[m - 1];
  if (s.left != INT_MAX) s.left -= m;
  if (eos) s.left = 0;
}

// The verify rows of a batched step that shares them. (Measured at 400 W: past 16 and 32 rows the kernels take another
// pass. With 8 requests 64 rows are 7% faster on reasoning and 14% slower on code; past 8, where 4 rows a request take
// that pass anyway, 64 are 10 to 19% faster on reasoning and within 1.5% on code.)
int GlimmerModel::shared_rows(int n) const {
  const int r = share_rows_ > 0 ? share_rows_ * n : n <= 2 ? 16 : n <= 8 ? 32 : 64;
  return std::clamp(r, n, std::min({n * glimmer::kShareNodes, 64, std::max(kSpecBlock, batch_row_budget(opt_.max_seqs))}));
}

bool GlimmerModel::lanes_share_ok(const int32_t* lanes, int n) {
  if (!lane_share_ || !draft_ || n < 2 || lane_rows_ == 0 || !attn_dec_on_ || !glimmer::dec_tc()) return false;
  for (int z = 0; z < n; z++) {
    const int a = lanes[z];
    Q27_CHECK(a >= -1 && a < park_slots() && (a < 0 || areas_[size_t(a)].used), "spec_step_lanes: no such sequence");
    for (int j = 0; j < z; j++) Q27_CHECK(lanes[j] != a, "spec_step_lanes: a sequence twice");
    const Seq& s = lane_seq(a);
    Q27_CHECK(s.last >= 0, "spec_step_lanes: spec_begin first");
    Q27_CHECK(s.left > 0, "spec_step_lanes: max_new tokens already output, or an end-of-sequence id");
    if (no_drafts(s.smp) || s.smp.masked || s.pos + 3 * kSpecBlock > opt_.max_tokens) return false;
  }
  return true;
}

void GlimmerModel::lanes_draft(int n) {
  for (int c0 = 0; c0 < n; c0 += draft_lanes_) {
    const int nc = std::min(draft_lanes_, n - c0);
    DraftLanes dlz;
    dlz.n = nc, dlz.pos = lio_dev_->dpos + c0;
    dlz.ring_k_dev = lio_dev_->ring_k + c0, dlz.ring_v_dev = lio_dev_->ring_v + c0;
    int rows[kMaxLanes];
    for (int k = 0; k < nc; k++) rows[k] = kSpecBlock;
    dlz.lr.set(nc, rows);
    SelectLanes sl;
    sl.lr = dlz.lr;
    for (int k = 0; k < nc; k++) sl.smp[k].tree = glimmer::kShareNodes;
    embed(lio_dev_->bids + kSpecBlock * c0, kSpecBlock * nc, draft_->x_rows(), draft_embed_norm_);
    draft_->propose_lanes(dlz, lio_dev_->bids + kSpecBlock * c0, nullptr, w_.lm_head.w, lm_sfz_, lm_in_scale_,
                          lm_in_scale_ * w_.lm_head.global, sl, lrng_ + 2 * c0, ldraft_ + kSpecBlock * c0, ltrees_ + c0,
                          aq_, asf_, logits_, skinny_ws_, kSkinnyWsBytes, s_);
  }
}

void GlimmerModel::spec_step_shared(const int32_t* lanes, int n, int32_t* out, int32_t* counts) {
  const int R = shared_rows(n);
  Seq* q[kMaxLanes];
  bool chained = chained_n_ == n;
  int running = -1;
  for (int z = 0; z < n; z++) {
    q[z] = &lane_seq(lanes[z]);
    if (lanes[z] < 0) running = z;
    const auto& c = chained_lane_[z];
    chained = chained && c.lane == lanes[z] && c.pos == q[z]->pos && c.uid == q[z]->uid;
  }
  int changed[kMaxLanes], any = max_pages_;  // (KvFull before any work; pages added to the earlier lanes stay theirs)
  for (int z = 0; z < n; z++) changed[z] = add_pages(*q[z], q[z]->pos + kSpecBlock), any = std::min(any, changed[z]);
  LaneIo& io = *lio_host_;
  glimmer::LaneSplit x;
  LaneIo* d = lio_dev_;
  x.pos = d->pos, x.next = d->dpos, x.lfirst = d->lfirst, x.rlane = d->rlane, x.lgroup = d->lgroup, x.ids = d->vids;
  x.keys = d->keys, x.seed = d->seed, x.lr = &d->split;
  // The graph reads the current rings, page tables and sampling data from lio_dev_ on every replay.
  const std::string key = std::to_string(n);
  // The staging buffer: read by the copies of the last upload, which the stream has passed when the last step's
  // results are in (chained), or after a sync.
  auto tables = [&](int z) {
    std::copy(q[z]->gp.begin(), q[z]->gp.end(), io.tables() + size_t(z) * max_pages_);
    std::copy(q[z]->sp.begin(), q[z]->sp.end(), io.tables() + size_t(opt_.max_seqs + z) * max_pages_);
  };
  int L = 1;
  for (int z = 0; z < n; z++) {
    const Sampling& p = q[z]->smp;
    if (p.temperature > 0.f) L = std::max(L, p.top_k >= 1 && p.top_k <= 64 ? p.top_k : 64);
  }
  if (!chained) {
    sync();
    for (int z = 0; z < n; z++) {
      const Seq& s = *q[z];
      const int k = s.smp.top_k >= 1 && s.smp.top_k <= 64 ? s.smp.top_k : 64;
      io.dpos[z] = s.pos, io.seed[z] = s.smp.seed;
      io.smp[z] = LaneSampling{s.smp.temperature, s.smp.top_p, s.smp.min_p, k};
      io.bids[kSpecBlock * z] = s.last;
      for (int i = 1; i < kSpecBlock; i++) io.bids[kSpecBlock * z + i] = M::kMask;
      io.ring_k[z] = lane_ring(lanes[z], false), io.ring_v[z] = lane_ring(lanes[z], true);
      tables(z);
    }
    Q27_CUDA(cudaMemcpyAsync(lio_dev_, lio_host_, lio_bytes_, cudaMemcpyHostToDevice, s_));
    run_graph("draft " + key, [&] { lanes_draft(n); });
  } else if (any < max_pages_) {
    for (int z = 0; z < n; z++)
      if (changed[z] < max_pages_) {
        tables(z);
        const size_t m = size_t(max_pages_ - changed[z]) * 4;
        for (int g = 0; g < 2; g++) {
          const size_t at = size_t(g * opt_.max_seqs + z) * max_pages_ + changed[z];
          Q27_CUDA(cudaMemcpyAsync(lio_dev_->tables() + at, io.tables() + at, m, cudaMemcpyHostToDevice, s_));
        }
      }
  }
  int32_t seq[kMaxLanes];
  for (int z = 0; z < n; z++) seq[z] = lres_[z].seq + 1;
  const int groups = glimmer::lane_pass_groups(n, R);
  run_graph("verify " + std::to_string(R) + " " + std::to_string(L) + " " + key, [&] {
    glimmer::lanes_share(ltrees_, n, R, groups, x, s_);
    Q27_CUDA(cudaMemcpyAsync(ids_, d->vids, size_t(R) * 4, cudaMemcpyDeviceToDevice, s_));
    lanes_kv_ = {};
    lanes_kv_.rlane = d->rlane, lanes_kv_.lfirst = d->lfirst, lanes_kv_.lgroup = d->lgroup;
    lanes_kv_.lane_stride = max_pages_, lanes_kv_.pass_groups = groups;
    lanes_fwd_ = true, fwd_tree_ = ltrees_;
    struct Reset {  // (also when a launch throws)
      GlimmerModel* m;
      ~Reset() { m->lanes_fwd_ = false, m->fwd_tree_ = nullptr, m->lanes_kv_.pass_groups = 0; }
    } reset{this};
    chunk(R);
    logits(x_, R);
    sample_lanes(logits_, R, M::kVocab, L, d->smp, d->rlane, d->keys, ltok_, s_);
    glimmer::lanes_accept(ltrees_, ltok_, n, x, lkeep_, lpath_, lkept_, d->bids, lres_dev_, s_);
    glimmer::tree_compact(kv_planes(), lkeep_, s_, n, max_pages_);
    DraftLanes dlz;  // the drafter's context: the kept rows of every lane (its rows fit the drafter's batch: shared_rows)
    dlz.n = n, dlz.pos = d->pos;
    dlz.ring_k_dev = d->ring_k, dlz.ring_v_dev = d->ring_v;
    int rows[kMaxLanes] = {};
    for (int z = 0; z < n; z++) rows[z] = R / n + (z < R % n);
    dlz.lr.set(n, rows), dlz.lr.dev = &d->split;
    draft_->append_ctx_lanes(dlz, cap_, lkept_, lpath_, skinny_ws_, kSkinnyWsBytes, s_);
    if (chain_on_) lanes_draft(n);
  });
  for (int z = 0; z < n; z++) tree_wait(lres_[z], seq[z]);
  unchain();
  bool whole = true;
  for (int z = 0; z < n; z++) {
    const glimmer::TreeResult& res = lres_[z];
    lane_take(z, *q[z], res.out, res.m, out, counts);
    whole = whole && counts[z] == res.m;
    chained_lane_[z] = {lanes[z], q[z]->pos, q[z]->uid};
    lane_block_[z] = res.rows;
    last_lp_[z] = Logprobs{};
  }
  for (int z = n; z < kMaxLanes; z++) lane_block_[z] = 0;
  if (running >= 0) {  // (the running sequence's tables and position for its single steps)
    if (!chained || changed[running] < max_pages_) upload_tables(chained ? changed[running] : 0);
    glimmer::set_int(pos_dev_, seq_.pos, s_);
  }
  chained_n_ = whole && chain_on_ ? n : 0;
}

}  // namespace q27
