// NemoChonk runner (see model.h): the DFlash2 drafter (src/drafter) instead of the checkpoint's MTP block.
//
// Its context is five normed rows a token (draft_dims.h: what the mixers of four blocks and the output matrix read). A
// decode step leaves them in taps_, and the rows it keeps become the drafter's K / V, a ring of its window in the
// sequence's slot: parking, batches and the prefix cache carry it like the GDP layers' states. A prompt's pass has far more rows than
// fit, so each feature's share of the drafter's input is added up as its block runs, for the rows within a window of the pass's end or
// of a checkpoint inside it (the others' K / V would be overwritten before anything reads them).
//
// A draft is 15 tokens from one pass; the step verifies as many as are likely to be reached (propose).
#include <algorithm>
#include <cmath>
#include <cstring>

#include "model.h"
#include "safetensors.h"

namespace q27 {

namespace {
using M = NemoChonk95B;
constexpr int kD = M::kHidden;
constexpr int kCtxRows = 512;                 // rows an append_rows call takes
constexpr int kAccRows = 3 * ddims::kWindow;  // of a pass, kept for the context at most
}  // namespace

// Before the output matrix's 2-bit copy, whose special columns go by the norms of its inputs.
void NemoChonkModel::load_drafter() {
  lanes_a_pass_ = opt_.max_seqs > 2 ? 4 : std::max(1, std::min(2, opt_.max_seqs));
  // (the rows of a step that are kept: up to kStepRows, batch_row_budget(2))
  drafter_ = std::make_unique<Draft>(opt_.draft_dir, draft_w_, draft_a_, draft_h_, kCtxRows, lanes_a_pass_ > 2 ? 8 : 2, false);
  Q27_CHECK(!drafter_->dspine(), "NemoChonk Nano: the drafter is a DFlash2 checkpoint");
  if (draft_w_.size()) draft_w_.commit_at(dalloc(draft_w_.size(), "DFlash2 drafter"));
  draft_a_.commit_at(dalloc(draft_a_.size(), "DFlash2 buffers"));
  drafter_->bind();
  drafter_->load(s_);
  drafter_->reset(s_);
  sync();
  for (int f = 0; f + 1 < ddims::kCtxFeatures; f++) layers_[size_t(ddims::kTapBlocks[f])].tap = f;
  taps_ = dalloc_t<bf16>(size_t(ddims::kCtxFeatures) * nc::kStepRows * kD, "DFlash2 buffers");
  cap_ = dalloc_t<bf16>(size_t(ddims::kCtxFeatures) * nc::kStepRows * kD, "DFlash2 buffers");
  const size_t lat = size_t(kMaxLanes) * ddims::kDraft * ddims::kSelK * ddims::kSelK;
  Q27_CUDA(cudaHostAlloc(reinterpret_cast<void**>(&lattice_), lat * 4, cudaHostAllocDefault));
  Q27_CUDA(cudaHostAlloc(reinterpret_cast<void**>(&trees_), size_t(kMaxLanes) * sizeof(SpecTree), cudaHostAllocDefault));
  // (the skinny products' partials behind their counters, which must be zero before every call and are after it: nothing
  // else may use this memory)
  draft_ws_bytes_ = size_t(lanes_a_pass_ > 2 ? 12 : 6) << 20;
  draft_ws_ = dalloc(draft_ws_bytes_, "DFlash2 buffers");
  Q27_CUDA(cudaMemset(draft_ws_, 0, draft_ws_bytes_));
  trees_d_ = dalloc_t<SpecTree>(size_t(kMaxLanes), "DFlash2 buffers");
  draft_ids_ = dalloc_t<int32_t>(size_t(kMaxLanes) * ddims::kBlock, "DFlash2 buffers");
  topk_lists();  // (allocated on its first use: before the experts take the rest of the VRAM)
  drafter_->use_candidates([this](const float* h, int T, float* v, int32_t* i, cudaStream_t s) {
    for (int t = 0; t < T; t += kHeadRows) {
      const int n = std::min(kHeadRows, T - t);
      const size_t mark = used_;
      In x = in(n, kD, needs(lm_head_));
      x.o.x = const_cast<float*>(h) + int64_t(t) * kD;
      nc::mx_quant(x.o.x, kD, n, kD, x.o.a, s);
      ready(x, n);
      if (sift_.on()) {
        nc::sift_topk(sift_, x.o.x, sift_act(x), n, ddims::kSelK, logits_, v + t * ddims::kSelK, i + t * ddims::kSelK, s);
      } else {
        nc::Out o;
        o.x = logits_;
        nc::reduce(mul(lm_head_, x, n), false, o, s);
        topk_rows(logits_, n, M::kVocab, ddims::kSelK, v + t * ddims::kSelK, i + t * ddims::kSelK, s);
      }
      used_ = mark;
    }
  });
}

void NemoChonkModel::alloc_drafter(int pass) { acc_ = dalloc_t<float>(size_t(std::min(pass, kAccRows)) * kD, "DFlash2 buffers"); }
size_t NemoChonkModel::drafter_chunk_bytes(int pass) const { return drafter_ ? size_t(std::min(pass, kAccRows)) * kD * 4 : 0; }

// ---------------------------------------------------------------- the context of a prompt

// The rows [a, b) of a pass of n whose context is kept, ascending: a window before each of `ends` and before n.
std::vector<std::pair<int, int>> NemoChonkModel::context_rows(const std::vector<int>& ends, int n) {
  std::vector<std::pair<int, int>> r;
  auto add = [&](int e) {
    const int a = std::max(0, e - (ddims::kWindow - 1));
    if (!r.empty() && a <= r.back().second) r.back().second = std::max(r.back().second, e);
    else r.push_back({a, e});
  };
  for (int e : ends) add(e);
  add(n);
  return r;
}

// A pass of at most n tokens whose kept rows fit in acc_: it ends at a checkpoint inside it otherwise.
int NemoChonkModel::context_cut(int n) const {
  std::vector<int> ends;
  for (int p : seq_.plan)
    if (p > seq_.pos && p < seq_.pos + n) ends.push_back(p - seq_.pos);
  for (;; n = ends.back(), ends.pop_back()) {
    int rows = 0;
    for (const auto& [a, b] : context_rows(ends, n)) rows += b - a;
    if (rows <= std::min(chunk_, kAccRows) || ends.empty()) return n;
  }
}

// Feature f of the pass's rows [at, at + T), x their BF16 rows: its share of the drafter's input.
void NemoChonkModel::tap_rows(int f, const bf16* x, int at, int T) {
  int to = 0;
  for (const auto& [a, b] : ctx_rows_) {
    const int lo = std::max(a, at), hi = std::min(b, at + T);
    if (lo < hi) {
      const size_t mark = used_;
      void* w = scratch(Draft::context_scratch_bytes());
      drafter_->context_part(f, x + int64_t(lo - at) * kD, hi - lo, acc_ + int64_t(to + lo - a) * kD, f == 0, w, s_);
      used_ = mark;
    }
    to += b - a;
  }
}

// The pass's kept rows into the running sequence's ring, which goes to the checkpoints' slots on the way.
void NemoChonkModel::append_pass(const std::vector<int>& cuts, const std::vector<Mark>& kept) {
  for (int j = 0; j + 1 < int(cuts.size()); j++) {
    const int at = cuts[size_t(j)], m = cuts[size_t(j) + 1] - at;
    phase();
    const In x = in(m, kD, kBf16);
    nc::read_norm(h_ + int64_t(at) * M::kStreams * kD, m, head_read_, head_norm_, x.o, s_);
    tap_rows(ddims::kCtxFeatures - 1, x.o.a.b, at, m);
  }
  phase();
  constexpr size_t kW = size_t(2 * ddims::kKvHeads * ddims::kHeadDim) * kD * 2;
  void* w = scratch(kW);
  bf16* ring = ring_at(seq_.slot);
  drafter_->set_ring(ring, ring + drafter_->ring_layers_bytes() / 2);
  int to = 0;
  size_t k = 0;
  for (const auto& [a, b] : ctx_rows_) {
    for (int r = a; r < b;) {
      int e = std::min(b, r + kCtxRows);
      if (k < kept.size()) e = std::min(e, std::max(r + 1, kept[k].at));
      drafter_->append_rows(acc_ + int64_t(to + r - a) * kD, e - r, &io_d_->pos, r, w, kW, s_);
      for (; k < kept.size() && kept[k].at == e; k++)
        Q27_CUDA(cudaMemcpyAsync(reinterpret_cast<float*>(ckpt_slots_[kept[k].slot]) + (ring_at(0) - reinterpret_cast<bf16*>(slots_)) / 2, ring,
                                 2 * drafter_->ring_layers_bytes(), cudaMemcpyDeviceToHost, s_));
      r = e;
    }
    to += b - a;
  }
  Q27_CHECK(k == kept.size(), "nemochonk: a checkpoint without its context");
}

size_t NemoChonkModel::draft_state(bf16* ring, int32_t* chain, float* lattice) {
  Q27_CHECK(drafter_, "no DFlash2 drafter");
  const size_t bytes = 2 * drafter_->ring_layers_bytes();
  if (!ring) return bytes;
  Q27_CUDA(cudaMemcpyAsync(ring, ring_at(seq_.slot), bytes, cudaMemcpyDeviceToHost, s_));
  sync();
  for (int e = 0; e < ddims::kDraft; e++) chain[e] = trees_[0].tok[e + 1];
  std::copy(lattice_, lattice_ + ddims::kDraft * ddims::kSelK * ddims::kSelK, lattice);
  return bytes;
}

// ---------------------------------------------------------------- decode steps

// The kept rows (keep[z] from first[z] on, from position pos[z]) of the step just run into the lanes' rings.
void NemoChonkModel::append_step(int n, const int32_t* first, const int32_t* slot, const int32_t* pos, const int32_t* keep) {
  DraftCtx& c = io_->dctx;
  int rows[kMaxLanes], r = 0;
  const size_t k = drafter_->ring_layers_bytes() / 2;
  for (int z = 0; z < n; z++) {
    rows[z] = keep[z];
    c.pos[z] = pos[z], c.n[z] = keep[z], c.rk[z] = ring_at(slot[z]), c.rv[z] = ring_at(slot[z]) + k;
    for (int d = 0; d < keep[z]; d++) c.from[r++] = first[z] + d;
  }
  // (LaneRows: a lane's rows are at most its slot's, so a longer lane goes as several of its own ring)
  int parts = 0, prow[q27::kMaxLanes];
  for (int z = 0; z < n; z++)
    for (int d = 0; d < rows[z]; d += kLaneSlot, parts++) {
      const int m = std::min(kLaneSlot, rows[z] - d);
      prow[parts] = m;
      c.ppos[parts] = pos[z] + d, c.pn[parts] = m, c.prk[parts] = c.rk[z], c.prv[parts] = c.rv[z];
    }
  c.lr = LaneRows{};
  c.lr.set(parts, prow);
  Q27_CUDA(cudaMemcpyAsync(&io_d_->dctx, &c, sizeof c, cudaMemcpyHostToDevice, s_));
  DraftLanes dl;
  dl.n = parts, dl.pos = io_d_->dctx.ppos, dl.lr = c.lr;
  dl.lr.dev = &io_d_->dctx.lr, dl.ring_k_dev = io_d_->dctx.prk, dl.ring_v_dev = io_d_->dctx.prv;
  View v;
  v.T = r, v.lanes = parts;
  step_graph(kGraphContext, v, [&] {
    nc::join_taps(taps_, io_d_->dctx.from, r, cap_, s_);
    drafter_->append_ctx_lanes(dl, cap_, io_d_->dctx.pn, nullptr, draft_ws_, draft_ws_bytes_, s_);
  });
}

// The drafts of the planned step's first p.drafted lanes, and how many of each the step verifies: those the walk reaches
// with a probability of sure_ or more by the drafter's own distributions, the likeliest first when the lanes have more
// than the step's rows.
void NemoChonkModel::propose() {
  Plan& p = plan_;
  DraftAsk& a = io_->ask;
  const size_t k = drafter_->ring_layers_bytes() / 2;
  for (int z = 0; z < p.drafted; z++) {
    const Seq& q = lane_seq(p.lanes[z]);
    a.pos[z] = q.pos, a.rng[z][0] = q.smp.seed, a.rng[z][1] = uint64_t(q.pos);
    a.rk[z] = ring_at(q.slot), a.rv[z] = ring_at(q.slot) + k;
    std::fill(a.ids + z * ddims::kBlock, a.ids + (z + 1) * ddims::kBlock, ddims::kMaskId);
    a.ids[z * ddims::kBlock] = q.last;
  }
  Q27_CUDA(cudaMemcpyAsync(&io_d_->ask, &a, sizeof a, cudaMemcpyHostToDevice, s_));
  constexpr int kLat = ddims::kDraft * ddims::kSelK * ddims::kSelK;
  for (int z0 = 0; z0 < p.drafted; z0 += lanes_a_pass_) {
    const int n = std::min(lanes_a_pass_, p.drafted - z0);
    DraftLanes dl;
    dl.n = n, dl.pos = io_d_->ask.pos + z0;
    int rows[q27::kMaxLanes];
    std::fill(rows, rows + n, ddims::kBlock);
    dl.lr.set(n, rows);
    dl.ring_k_dev = io_d_->ask.rk + z0, dl.ring_v_dev = io_d_->ask.rv + z0;
    const int32_t* ids = io_d_->ask.ids + z0 * ddims::kBlock;
    View v;
    v.T = z0, v.lanes = n;
    step_graph(kGraphPropose, v, [&] {
      phase();
      drafter_->lanes_forward(dl, ids, embed_, nullptr, nullptr, 1.f, 1.f, nullptr, nullptr, nullptr, draft_ws_, draft_ws_bytes_, s_);
    });
    SelectLanes sl;
    sl.lr = dl.lr;
    for (int z = 0; z < n; z++) {
      const Sampling& s = lane_seq(p.lanes[z0 + z]).smp;
      sl.smp[z].temperature = s.top_k == 1 ? 0.f : s.temperature, sl.smp[z].min_p = s.min_p;
    }
    drafter_->lanes_select(ids, sl, io_d_->ask.rng[z0], draft_ids_ + z0 * ddims::kBlock, trees_d_ + z0, s_);
    Q27_CUDA(cudaMemcpyAsync(lattice_ + z0 * kLat, drafter_->lane_lattice(), size_t(n) * kLat * 4, cudaMemcpyDeviceToHost, s_));
  }
  Q27_CUDA(cudaMemcpyAsync(trees_, trees_d_, size_t(p.drafted) * sizeof(SpecTree), cudaMemcpyDeviceToHost, s_));
  sync();
  float reach[kMaxLanes][ddims::kDraft];
  for (int z = 0; z < p.drafted; z++) {
    const float t = lane_seq(p.lanes[z]).smp.temperature;
    float r = 1.f;
    for (int e = 0, prev = 0; e < ddims::kDraft; e++) {
      const float* l = lattice_ + z * kLat + (e * ddims::kSelK + prev) * ddims::kSelK;
      prev = trees_[z].cidx[e + 1];
      io_->chain[e * kMaxLanes + z] = trees_[z].tok[e + 1];
      float sum = 0.f;
      for (int c = 0; c < ddims::kSelK; c++) sum += std::exp((l[c] - l[prev]) / (t > 0.f ? t : 1.f));
      reach[z][e] = r /= sum;
    }
  }
  int D[kMaxLanes] = {}, left = nc::kStepRows - p.n;
  for (; left > 0; left--) {
    int best = -1;
    for (int z = 0; z < p.drafted; z++)
      if (D[z] < p.D[z] && reach[z][D[z]] >= sure_ && (best < 0 || reach[z][D[z]] > reach[best][D[best]])) best = z;
    if (best < 0) break;
    D[best]++;
  }
  p.maxd = 0;
  for (int z = 0; z < p.drafted; z++) p.D[z] = D[z], p.maxd = std::max(p.maxd, D[z]);
}

}  // namespace q27
