// Batched steps of the Glimmer runner (GlimmerModel::spec_step_lanes): up to MAX_SEQS decoding sequences, the running
// one and parked ones (their pages, penalty / bias rows and drafter rings stay where they are), run one step together.
// Each lane verifies its own block: the anchor and the drafter's drafts (GLIMMER_LANE_ROWS rows), or the anchor alone
// (1 row) for a lane with penalties, logit bias or logprobs, or without the drafter. A lane with grammar masks is
// drafted when spec_draft_lanes prepares the step (the host then writes a mask row per verify row), else 1 row. The rows are packed (lane z in
// rows lfirst[z] ..); a row's attention reads its lane's position and page tables (GKv's lane fields). Every row is
// computed as in a step of its sequence alone (the W4A16 GEMV in chunks of 16 rows, the MLP's skinny kernels in
// slices of 64, the lm_head in passes of whole lanes, per-row attention), so the tokens are the ones spec_step gives.
#include <algorithm>
#include <climits>
#include <cstring>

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
    // (the verify rows of a drafted lane: GLIMMER_LANE_ROWS, at least 16 in all, at most 16 a lane; every row costs
    // the batched step; 0: one row, no drafts)
    const int cap = n == 1 ? kSpecBlock : lane_rows_ == 0 ? 1 : std::clamp(std::max(lane_rows_, kSpecBlock / n), 1, kSpecBlock);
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
    std::copy(s.sp.begin(), s.sp.end(), io.tables() + size_t(kMaxLanes + z) * max_pages_);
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
    embed_fp4(w_.embed, lio_dev_->bids + kSpecBlock * c0, kSpecBlock * nc, draft_->x_rows(), s_, draft_embed_norm_);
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
    Seq& s = *q[z];
    const int P = s.pos;
    const int32_t* drafts = io.vids + first[z] + 1;
    const int32_t* tok = htok + first[z];
    int m = 1;
    while (m - 1 < D[z] && tok[m - 1] == drafts[m - 1]) m++;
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
    s.pos = P + m;
    release_behind(s);
    s.last = o[m - 1];
    if (s.left != INT_MAX) s.left -= m;
    if (eos) s.left = 0;
    kept[z] = m;
    lane_block_[z] = T[z];
    last_lp_[z] = s.smp.logprobs >= 0 ? lp_[z] : Logprobs{};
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

}  // namespace q27
