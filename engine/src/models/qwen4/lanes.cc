// Batched speculative steps of Qwen4 (Qwen4Model::spec_step_lanes): several decoding sequences ("lanes", the running
// one and parked ones) step together. A parked lane is bound by pointing the members that name the running
// sequence's state (the committed copy of the recurrent states, the penalty counts, the bias, the MTP rows, the DFlash
// 2 ring, the M-RoPE table, its position, page table and pinned I/O) at its parking area and at the slot buffers of
// its lane, its host state swapped in (seq_exchange): the single-sequence code (the drafts, the sampler, the commit)
// then runs on it as it is. The verify runs every lane's rows in one forward (run() with lanes_on_): what does not
// depend on the sequence or on the row count over all the rows; the GDN delta rule and the attention (positions, pages,
// selections) in one launch with a table of the lanes (qw4::GdnLanes, qw4::Rows); the rest per lane (each_lane). Each
// lane's tokens are the ones its spec_step would give: the per-row products (skinny_gg, the MoE as decode steps) do not
// depend on the row count, the per-lane parts run each lane's rows with a single step's arithmetic.
#include <algorithm>
#include <chrono>
#include <climits>
#include <cstring>

#include "common.h"
#include "model.h"
#include "spec.h"  // (common: topk_rows)

namespace q27 {

template <class Mt>
void gdn_recurrent_to(const float* q, const float* k, const float* v, const float* g, const float* beta, int T,
                      int64_t in_stride, const float* st_in, float* st_out, int64_t stride, int layers, float* o,
                      cudaStream_t s, int few = 0);

namespace {
using M = Qwen4_35B_A3B;
constexpr int kHD = M::kHc * M::kHidden;
constexpr int kAllGreedy = -2;  // (a top-k mode of a batched step)

bool is_eos(int32_t t) { return t == Qwen4Model::kEos[0] || t == Qwen4Model::kEos[1]; }

double now_ms() {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
}  // namespace

void Qwen4Model::lane_bind(int z) {
  const Lane& l = lanes_[z];
  if (l.area < 0) return;  // (the running sequence: the members are its own)
  Area& A = areas_[l.area];
  std::vector<void**> m = {
      reinterpret_cast<void**>(&conv_all_[par_]), reinterpret_cast<void**>(&ssm_all_[par_]),
      reinterpret_cast<void**>(&ple_hist_[par_]), reinterpret_cast<void**>(&ple_prev_[par_]),
      reinterpret_cast<void**>(&counts_d_),       reinterpret_cast<void**>(&bias_ids_d_),
      reinterpret_cast<void**>(&bias_vals_d_)};
  if (mtp_) m.insert(m.end(), {reinterpret_cast<void**>(&mtp_hin_), reinterpret_cast<void**>(&mtp_tok_d_)});
  if (dflash_) m.insert(m.end(), {reinterpret_cast<void**>(&df_ring_k_), reinterpret_cast<void**>(&df_ring_v_)});
  if (vision_) m.insert(m.end(), {reinterpret_cast<void**>(&mrope_tab_), reinterpret_cast<void**>(&mrope_lim_)});
  const size_t nr = m.size();  // (seq_regions' order)
  Q27_CHECK(nr == region_off_.size(), "qwen4: the lane's regions do not match the parking area's");
  m.insert(m.end(), {reinterpret_cast<void**>(&pos_d_), reinterpret_cast<void**>(&pt_d_),
                     reinterpret_cast<void**>(&pt_host_), reinterpret_cast<void**>(&h_io_),
                     reinterpret_cast<void**>(&spec_out_d_), reinterpret_cast<void**>(&lp_d_),
                     reinterpret_cast<void**>(&lp_h_)});
  static thread_local std::vector<void*> saved;
  if (bound_ == z) {  // back to the running sequence's
    for (size_t i = 0; i < m.size(); i++) *m[i] = saved[i];
    seq_exchange(A.h);
    bound_ = -1, gtag_ = 0;
    return;
  }
  Q27_CHECK(bound_ < 0, "qwen4: a lane is bound already");
  saved.resize(m.size());
  for (size_t i = 0; i < m.size(); i++) saved[i] = *m[i];
  for (size_t i = 0; i < nr; i++) *m[i] = A.dev + region_off_[i];
  pos_d_ = lane_pos_d_ + z;
  pt_d_ = lane_pt_d_[z], pt_host_ = lane_pt_h_[z];
  h_io_ = lane_io_[z];
  spec_out_d_ = lane_out_d_ + size_t(z) * (1 + kSpecMax);
  lp_d_ = lane_lp_d_ + z, lp_h_ = lane_lp_h_ + z;
  seq_exchange(A.h);
  bound_ = z;
  // (the graphs hold the area's and the slot's pointers, and the running sequence's other copy as the scratch)
  gtag_ = int64_t(1 + (l.area * kMaxLanes + z) * 2 + par_) << 40;
}

const Logprobs& Qwen4Model::logprobs(int lane) const {
  if (lane < 0 || lane >= int(lane_last_.size())) return lp_last_;
  const int a = lane_last_[lane].area;
  if (a < 0 || a >= int(areas_.size()) || areas_[a].kind != kParked) return lp_last_;
  return areas_[a].h.lp_last;
}

// One MTP pass per draft depth across all lanes. Only the first pass has
// variable input lengths (the rows accepted last step). Pad on the right so
// graphs depend on the maximum length, not every combination of accept counts.
bool Qwen4Model::mtp_draft_lanes(int depth, bool expose) {
  const int n = int(lanes_.size());
  static const bool enabled = [] {
    const char* e = getenv("QWEN4_BATCH_MTP");
    return !(e && atoi(e) == 0);
  }();
  if (!enabled || n < 2 || depth < 1 || depth >= kLaneSlot) return false;
  // When shrinking, the previous step can have more retained rows than
  // the new depth. Reserve room for both the padding and the draft chain.
  const int capacity = depth;
  if (auto_mtp_) depth = mtp_width_[n].choose(capacity);
  int offset = 0;
  int4 metadata[kMaxLanes];
  int width = 1;
  bool ready = true, select_all = true;
  each_lane([&](int z, int, int) {
    // Prompt catch-up, a drafter switch or a short final step uses the
    // ordinary path. The pages reserved for verification cover padding.
    if (mtp_rows_ < 1 || mtp_rows_ > capacity + 1 || mtp_cell_ + mtp_rows_ != pos_ ||
        max_tokens_ - pos_ <= capacity || !mtp_keep_) ready = false;
    width = std::max(width, mtp_rows_);
    select_all &= (pos_ + capacity) / M::kGroup <= M::kSelGroups;
    expose |= !smp_dev();
    static_assert(kLaneSlot <= 16);
    metadata[z] = make_int4(mtp_rows_, mtp_cell_, spec_last_, (z << 16) | (offset << 4) | depth);
    offset += depth + 1;
  });
  if (!ready) return false;
  mtp_observe_ = auto_mtp_ && capacity > 1;
  dv_full_lanes();
  std::vector<int> key = {-3, n, depth, width, select_all, expose, dv_full_};
  for (int z = 0; z < n; ++z) {
    mtp_meta_h_[z] = metadata[z];
    if (!mdesc_d_) key.push_back(lanes_[z].area);
  }
  if (mdesc_d_) {
    MtpDraftDesc& md = *mdesc_h_;
    md = {};
    md.rows_w.n = n;
    md.rows_1.n = n;
    each_lane([&](int z, int, int) {
      md.mtp.h[z] = mtp_hin_, md.mtp.ids[z] = mtp_tok_d_;
      md.rows_w.r0[z] = z * width, md.rows_w.k[z] = width, md.rows_w.pt[z] = pt_d_, md.rows_w.pos[z] = mtp_pos_d_ + z;
      md.rows_1.r0[z] = z, md.rows_1.k[z] = 1, md.rows_1.pt[z] = pt_d_, md.rows_1.pos[z] = mtp_pos_d_ + z;
      if (vision_) md.rows_w.mr[z] = md.rows_1.mr[z] = mrope();
    });
  }
  if (ssm_commit_pending_) flush_ssm_commit();  // MTP also uses the side stream
  lanes_on_ = true, lanes_select_all_ = select_all, moe_vec_max_ = batch_rows_;
  try {
    lanes_graph(key, [&] {
      qw4::MtpLanes src{};
      qw4::Rows rows{};
      rows.n = n;
      if (mdesc_d_) {
        Q27_CUDA(cudaMemcpyAsync(mdesc_d_, mdesc_h_, sizeof(MtpDraftDesc), cudaMemcpyHostToDevice, s_));
        src.dev = &mdesc_d_->mtp;
      } else {
        each_lane([&](int z, int, int) {
          const int i = z;
          src.h[i] = mtp_hin_, src.ids[i] = mtp_tok_d_;
          rows.pt[i] = pt_d_, rows.pos[i] = mtp_pos_d_ + i;
          if (vision_) rows.mr[i] = mrope();
        });
      }
      Q27_CUDA(cudaMemcpyAsync(mtp_meta_d_, mtp_meta_h_, size_t(n) * sizeof(int4), cudaMemcpyHostToDevice, s_));
      qw4::mtp_pack(src, mtp_meta_d_, n, width, mtp_pos_d_, mtp_hprev_, mtp_chain_d_, s_);
      for (int j = 0; j < depth; j++) {
        const int k = j ? 1 : width;
        if (mdesc_d_) {
          rows.dev = j ? &mdesc_d_->rows_1 : &mdesc_d_->rows_w;
          rows.total_rows = n * k;
          rows.max_k = k;
        } else {
          for (int z = 0; z < n; z++) rows.r0[z] = z * k, rows.k[z] = k;
        }
        mtp_run(mtp_hprev_, j ? top_i_ : mtp_chain_d_, n * k, 0, &rows);
        qw4::mtp_emit(mtp_meta_d_, rows.n, depth, j, top_i_, mtp_out_d_, ids_d_, s_);
      }
      if (expose)
        Q27_CUDA(cudaMemcpyAsync(lane_drafts_h_, mtp_out_d_, size_t(n) * depth * 4, cudaMemcpyDeviceToHost, s_));
    });
  } catch (...) {
    lanes_on_ = false, moe_vec_max_ = kMoeVecMax;
    throw;
  }
  lanes_on_ = false, moe_vec_max_ = kMoeVecMax;
  each_lane([&](int z, int, int) {
    Lane& l = lanes_[z];
    const int layout = metadata[z].w & 0xffff;
    l.src = kMtp, l.D = layout & 15, l.k = l.D + 1, l.r0 = layout >> 4;
    h_io_[0] = spec_last_;
    mtp_rows_ = 0;
  });
  lane_staged_nd_ = expose ? depth : 0;
  return true;
}

// Each lane's verify tokens go to ids_d_ from its first row.
void Qwen4Model::lanes_draft(const int32_t* lanes, int n, bool expose) {
  Q27_CHECK(n >= 1 && n <= max_lanes(), "spec_step_lanes: 1..MAX_SEQS lanes");
  int running = 0;
  for (int z = 0; z < n; z++) {
    if (lanes[z] < 0) {
      running++;
      Q27_CHECK(spec_last_ >= 0, "spec_step_lanes: the running sequence has no spec_begin");
      continue;
    }
    Q27_CHECK(parked(lanes[z]).h.spec_last >= 0, "spec_step_lanes: a parked sequence has no spec_begin");
    for (int y = 0; y < z; y++) Q27_CHECK(lanes[y] != lanes[z], "spec_step_lanes: a sequence twice");
  }
  Q27_CHECK(running <= 1, "spec_step_lanes: the running sequence twice");
  if (pending_ || spec_dd_ >= 0) seq_quiesce();  // (the running sequence's step launched ahead dropped)
  spec_k_ = 0, spec_dd_ = -1;
  lane_staged_nd_ = 0;
  mtp_observe_ = lane_graph_new_ = false;
  if (auto_mtp_) mtp_start_ms_ = now_ms(), mtp_draft_ms_ = 0;
  lanes_.assign(n, Lane{});
  for (int z = 0; z < n; z++) lanes_[z].area = lanes[z];
  // The rows of the step: kLaneSlot per lane at most, and what the buffers hold (batch_rows_, the prefill chunk, the
  // kept GDN inputs, the DFlash 2 taps).
  int rows = std::min(vrows_, chunk_);
  if (auto_mtp_ && spec_kind_ != kMtp) rows = std::min(rows, kMaxBatchRows);
  if (dflash_) rows = std::min(rows, df_rows_);
  int dcap = std::min(rows / n, kLaneSlot) - 1;
  if (auto_mtp_ && spec_kind_ == kMtp && n > 1) dcap = std::min(dcap, qw4::MtpWidth::kMaxDepth);
  Q27_CHECK(dcap >= 0, "spec_step_lanes: too many lanes for the step's rows");
  // The parked lanes' positions and page tables into their slots; pages for the step (before anything is launched:
  // a KvFull leaves every sequence as it was). The positions in one copy (the running lane's slot is not read); of a
  // page table only the entries that differ from the slot's (its pinned copy: the slot usually held the same
  // sequence the step before, with the same pages).
  for (int z = 0; z < n; z++) {
    if (lanes_[z].area < 0) continue;
    const SeqHost& h = areas_[lanes_[z].area].h;
    lane_pos_h_[z] = h.pos;
    const int np = int(h.pt.size());
    int i0 = 0, i1 = np;
    while (i0 < np && lane_pt_h_[z][i0] == h.pt[i0]) i0++;
    while (i1 > i0 && lane_pt_h_[z][i1 - 1] == h.pt[i1 - 1]) i1--;
    if (i0 < i1) {
      memcpy(lane_pt_h_[z] + i0, h.pt.data() + i0, size_t(i1 - i0) * sizeof(int));
      Q27_CUDA(cudaMemcpyAsync(lane_pt_d_[z] + i0, lane_pt_h_[z] + i0, size_t(i1 - i0) * sizeof(int),
                               cudaMemcpyHostToDevice, s_));
    }
  }
  Q27_CUDA(cudaMemcpyAsync(lane_pos_d_, lane_pos_h_, size_t(n) * sizeof(int), cudaMemcpyHostToDevice, s_));
  each_lane([&](int, int, int) {
    Q27_CHECK(spec_left_ > 0, "spec_step_lanes: max_new tokens already output, or an end-of-sequence id");
    if (pos_ >= max_tokens_) throw KvFull("qwen4: the sequence would exceed max_tokens");
    ensure_pages(pos_ + kSpecMax);  // (the draft's and the verify's cells)
  });
  const int mtp_d = adapt_on_ && !auto_mtp_ ? std::min(spec_dmax_, kMtpFixed) : spec_dmax_;
  if (mtp_ && spec_kind_ == kMtp && mtp_draft_lanes(std::min(mtp_d, dcap), expose)) return;
  // DFlash 2 for every lane (none near max_tokens): the blocks in one pass (df_draft_lanes_body); else each lane's
  // drafter on its own.
  bool batch = dflash_ && spec_kind_ == kDFlash && dcap >= 1;
  each_lane([&](int, int, int) { batch = batch && pos_ + DF::kBlock <= max_tokens_ && max_tokens_ - pos_ - 1 >= 1; });
  // Batch-aware draft cap: from four lanes on, verifying 7 drafts per lane spends the MoE and the lm_head on rarely
  // accepted tail positions. Up to 3 lanes the drafter's depth (spec_dmax_), 4 lanes 4, 5 or more 3: the fastest
  // depths of a sweep (RTX 5090, 2..8 lanes of chat, code, prose and structured output, greedy and sampled; 2 lanes
  // at depth 4 were 11% slower than at 7, 8 lanes at 7 18% slower than at 3). QWEN4_ADAPTIVE_D=0: no cap.
  static const bool adaptive_d = [] {
    const char* e = getenv("QWEN4_ADAPTIVE_D");
    return !(e && atoi(e) == 0);
  }();
  const int lane_dmax = (adaptive_d && batch && n > 1)
                            ? std::min(spec_dmax_, n <= 3 ? spec_dmax_ : n == 4 ? 4 : n <= 8 ? 3 : n <= 16 ? 2 : 1)
                            : spec_kind_ == kMtp ? mtp_d : spec_dmax_;
  // With the depths chosen after the draft (lanes_share), as many drafts a lane as the drafter's time pays for.
  const bool share = batch && adaptive_d && adapt_on_ && conf_on_ && n > 1;
  const int nshare = std::min({spec_dmax_, int(DF::kDraft), kMaxBatchRows / n, 7});
  lane_conf_nd_ = 0;
  if (!batch) {
    flush_conv_commit();
    flush_ssm_commit();
  }
  int r0 = 0, max_d = 0;
  for (int z = 0; z < n; z++) {
    lane_bind(z);
    try {
      Lane& l = lanes_[z];
      h_io_[0] = spec_last_;  // (the anchor; the drafters set it too)
      lane_anc_h_[z] = spec_last_;
      if (batch) {
        l.src = kDFlash, l.D = share ? std::min({nshare, kLaneSlot - 1, max_tokens_ - pos_ - 1})
                                      : std::min({lane_dmax, dcap, max_tokens_ - pos_ - 1});
        max_d = std::max(max_d, l.D);
      } else {
        const int dmax = spec_dmax_;
        spec_dmax_ = std::min(spec_dmax_, dcap);
        try {
          spec_draft_launch();  // (the drafts copied to io_drafts(): the commit's tokens)
        } catch (...) {
          spec_dmax_ = dmax;
          throw;
        }
        spec_dmax_ = dmax;
        l.src = spec_src_, l.D = spec_dd_;
        spec_dd_ = -1;
      }
      l.k = l.D + 1, l.r0 = r0;
      r0 += l.k;
      if (!batch && (l.D || max_d > 0)) {
        Q27_CUDA(cudaMemcpyAsync(ids_d_ + l.r0, h_io_, 4, cudaMemcpyHostToDevice, s_));
        if (l.D)
          Q27_CUDA(cudaMemcpyAsync(ids_d_ + l.r0 + 1, l.src == kMtp ? mtp_out_d_ : df_out_, size_t(l.D) * 4,
                                   cudaMemcpyDeviceToDevice, s_));
      }
      if (!batch) max_d = std::max(max_d, l.D);
    } catch (...) {
      lane_bind(z);
      lanes_.clear();
      throw;
    }
    lane_bind(z);
  }
  if (!batch) {
    if (max_d == 0) {
      // Every lane is D=0 (k=1): upload all n anchors in one contiguous H2D copy.
      Q27_CUDA(cudaMemcpyAsync(ids_d_, lane_anc_h_, size_t(n) * 4, cudaMemcpyHostToDevice, s_));
    } else if (lanes_[0].D == 0) {
      // Earlier lanes had D=0 before a later lane had D>0; copy any skipped anchors.
      for (int z = 0; z < n; z++) {
        if (lanes_[z].D == 0)
          Q27_CUDA(cudaMemcpyAsync(ids_d_ + lanes_[z].r0, lane_anc_h_ + z, 4, cudaMemcpyHostToDevice, s_));
      }
    }
    return;
  }
  const int nd = std::clamp(max_d, 1, DF::kDraft);
  // With dfdesc_d_, DFlash 2 draft graphs are area- and per-lane-D-invariant: one graph per (n, nd).
  dv_full_lanes();
  std::vector<int> key = {-2, n, nd, dv_full_, share};
  if (dfdesc_d_) {
    DfDraftDesc& dd = *dfdesc_h_;
    dd = {};
    const size_t ring_bytes = size_t(DF::kRing) * DF::kKvHeads * DF::kHeadDim * df_ring_elem_bytes();
    for (int l = 0; l < DF::kLayers; l++) dd.lanes[l].n = n;
    each_lane([&](int z, int, int) {
      for (int l = 0; l < DF::kLayers; l++) {
        dd.lanes[l].pos[z] = pos_d_;
        dd.lanes[l].rk[z] = static_cast<char*>(df_ring_k_) + l * ring_bytes;
        dd.lanes[l].rv[z] = static_cast<char*>(df_ring_v_) + l * ring_bytes;
      }
      dd.rows.r[z] = lanes_[z].r0;
      dd.rows.D[z] = lanes_[z].D;
    });
  } else {
    for (const Lane& l : lanes_) key.insert(key.end(), {l.area, l.D});
  }
  lanes_graph(key, [&] {
    if (dfdesc_d_) Q27_CUDA(cudaMemcpyAsync(dfdesc_d_, dfdesc_h_, sizeof(DfDraftDesc), cudaMemcpyHostToDevice, s_));
    const int B = df_draft_lanes_body(nd);
    qw4::DfLaneRows L{};
    if (share) {
      Q27_CUDA(cudaMemcpyAsync(lane_conf_h_, df_conf_, size_t(n) * nd * sizeof(float), cudaMemcpyDeviceToHost, s_));
      Q27_CUDA(cudaMemcpyAsync(lane_drafts_h_, df_out_, size_t(n) * nd * 4, cudaMemcpyDeviceToHost, s_));
      return;
    }
    if (dfdesc_d_) {
      L.dev = &dfdesc_d_->rows;
    } else {
      for (int z = 0; z < n; z++) L.r[z] = lanes_[z].r0, L.D[z] = lanes_[z].D;
    }
    qw4::df_lanes_rows(df_lids_, B, df_out_, nd, L, n, ids_d_, s_);
    Q27_CUDA(cudaMemcpyAsync(lane_drafts_h_, df_out_, size_t(n) * nd * 4, cudaMemcpyDeviceToHost, s_));
  });
  lane_staged_nd_ = nd;
  if (share) lanes_share(nd, rows);
}

// The verify rows of a batched step, shared among its lanes by the drafts' confidence: a lane's draft j is the
// output with the product of its drafts' rates up to j (conf_rate: learned from the drafts verified), so the rows
// taken are the likeliest ones over all lanes, as many as give the most tokens per expected time. The depth of a lane
// is then its own (0 to nd), and does not change its tokens. The host waits for the drafts. The row count is
// rounded up (to a likely draft more), for few verify graphs.
void Qwen4Model::lanes_share(int nd, int rows) {
  Q27_CUDA(cudaStreamSynchronize(s_));
  const int n = int(lanes_.size());
  // (ms of a step: a least-squares fit over 16..48 rows of 2..16 lanes, RTX 5090; a RAM expert's time by the rows)
  constexpr float kT0 = 4.25f, kRow = 0.21f;
  const float row = kRow + (ex_nram_ ? adapt_tau_ * adapt_rho_ : 0.f);
  struct Row { float p; int z; };
  Row cand[kMaxLanes * DF::kDraft];
  int nc = 0;
  for (int z = 0; z < n; z++) {
    float reach = 1.f;
    for (int j = 0; j < lanes_[z].D; j++) {
      reach *= conf_rate(lane_conf_h_[z * nd + j]);
      cand[nc++] = {reach, z};
    }
    lanes_[z].D = 0;
  }
  // (a lane's reach falls with j and equal ones are interchangeable: the first rows of the order are prefixes)
  std::stable_sort(cand, cand + nc, [](const Row& a, const Row& b) { return a.p > b.p; });
  nc = std::min(nc, rows - n);
  float acc = float(n), best = acc / (kT0 + row * float(n));
  int take = 0;
  for (int i = 0; i < nc; i++) {
    acc += cand[i].p;
    const float v = acc / (kT0 + row * float(n + i + 1));
    if (v > best) best = v, take = i + 1;
  }
  const int unit = n <= 4 ? 2 : 4;
  take = std::min(nc, (n + take + unit - 1) / unit * unit - n);
  for (int i = 0; i < take; i++) lanes_[cand[i].z].D++;
  int r0 = 0;
  for (int z = 0; z < n; z++) {
    Lane& l = lanes_[z];
    l.r0 = r0, l.k = l.D + 1;
    lane_ids_h_[r0] = lane_anc_h_[z];
    std::copy_n(lane_drafts_h_ + z * nd, l.D, lane_ids_h_ + r0 + 1);
    r0 += l.k;
  }
  Q27_CUDA(cudaMemcpyAsync(ids_d_, lane_ids_h_, size_t(r0) * 4, cudaMemcpyHostToDevice, s_));
  lane_conf_nd_ = nd;
}

// The staged drafts (after a sync) to each lane's io_drafts(): the commit's tokens.
void Qwen4Model::lanes_unstage() {
  const int nd = lane_staged_nd_;
  if (!nd) return;
  lane_staged_nd_ = 0;
  each_lane([&](int z, int, int) {
    memcpy(io_drafts(), lane_drafts_h_ + size_t(z) * nd, size_t(lanes_[z].D) * 4);
  });
}

// Runs body once eagerly, then captured into a CUDA graph of lgraphs_ (key: the layout) and replayed.
void Qwen4Model::lanes_graph(const std::vector<int>& key, const std::function<void()>& body) {
  if (graphs_off()) return body();
  ++lane_calls_;
  auto it = lgraphs_.find(key);
  if (it == lgraphs_.end()) {
    lane_graph_new_ = true;
    ++lane_misses_;
    if (lgraphs_.size() >= 128) {
      // Only scan on a full-cache miss. Keep common layouts across request turnover.
      auto victim = std::min_element(lgraphs_.begin(), lgraphs_.end(),
                                    [](const auto& a, const auto& b) { return a.second.used < b.second.used; });
      if (victim->second.exec) Q27_CUDA(cudaGraphExecDestroy(victim->second.exec));
      lgraphs_.erase(victim);
      ++lane_evictions_;
    }
    lgraphs_[key].used = lane_calls_;
    return body();
  }
  it->second.used = lane_calls_;
  auto& exec = it->second.exec;
  if (!exec) {
    lane_graph_new_ = true;
    ++lane_captures_;
    flush_conv_commit();
    flush_ssm_commit();
    cudaGraph_t g = nullptr;
    Q27_CUDA(cudaStreamBeginCapture(s_, cudaStreamCaptureModeThreadLocal));
    body();
    Q27_CUDA(cudaStreamEndCapture(s_, &g));
    Q27_CUDA(cudaGraphInstantiate(&exec, g, 0));
    Q27_CUDA(cudaGraphDestroy(g));
  }
  Q27_CUDA(cudaGraphLaunch(exec, s_));
}

// One forward over every lane's rows (ids_d_ in place), each lane's rows kept for its MTP, the lm_head of all the
// rows and their top-k (topk_mode < 0: greedy top-1 into lane_top_h_; topk_mode > 0: batched topk_rows into
// top_l_/top_i_; topk_mode == 0: deferred to per-lane sample_launch).
void Qwen4Model::lanes_verify_body(int R, int topk_mode) {
  run(R);
  const bool df_par = dflash_ && R <= 64 && gg_splits(lm_head_.out, lm_head_.in) == 1;
  if (mtp_ || df_par) {
    fork();
    if (mtp_) {
      if (vdesc_d_) {
        qw4::MtpHinLanes mh{};
        mh.n = int(lanes_.size());
        mh.dev = &vdesc_d_->mtp_hin;
        qw4::mtp_copy_hin_lanes(h_, mh, lane_max_k_, s2_);
      } else {
        each_lane([&](int, int r0, int k) {
          Q27_CUDA(cudaMemcpyAsync(mtp_hin_, h_ + size_t(r0) * kHD, size_t(k) * kHD * 4, cudaMemcpyDeviceToDevice, s2_));
        });
      }
    }
    if (df_par) df_ctx_proj(R, s2_);
  }
  // (the logits themselves: for the lanes sampled apart)
  const bool screened = (topk_mode > 0 || topk_mode == kAllGreedy) && head_hi_.hi && !lm_head_.lora;
  if (screened)
    head_topk(lm_head_.w, head_hi_, R, M::kVocab, M::kHidden, xq_, xds_, std::max(topk_mode, 1), logits_, head_ws_, top_l_,
              top_i_, s_);
  else
    mm(lm_head_, R, logits_);
  if (dflash_ && !df_par) df_ctx_proj(R);
  if (topk_mode < 0) {
    if (!screened) qw4::argmax_rows(logits_, R, M::kVocab, top_i_, lin_ws_[0], s_);
    Q27_CUDA(cudaMemcpyAsync(lane_top_h_, top_i_, size_t(R) * 4, cudaMemcpyDeviceToHost, s_));
  } else if (topk_mode > 0 && !screened) {
    // The common sampler has scratch for kMaxBatchRows candidate lists.
    for (int i = 0; i < R; i += kMaxBatchRows)
      topk_rows(logits_ + size_t(i) * M::kVocab, std::min(kMaxBatchRows, R - i), M::kVocab, topk_mode,
                top_l_ + i * topk_mode, top_i_ + i * topk_mode, s_);
  }
  if (mtp_ || df_par) join();
}

// A bound lane's commit of its first n verified tokens: its recurrent states replayed in place (the verify left them
// as they were), the DFlash 2 context of the n rows, the MTP rows' tokens; the position from io_cpos().
void Qwen4Model::lane_commit_body(int n) {
  const int GL = M::kGdnLayers, V = vrows_;
  const size_t r = size_t(lrow_);
  const int c = par_;
  Q27_CUDA(cudaMemcpyAsync(pos_d_, io_cpos(), sizeof(int), cudaMemcpyHostToDevice, s_));
  qw4::gdn_conv_commit(vraw_ + r * M::kConvDim, V, n, conv_all_[c], conv_all_[c], GL, s_);
  gdn_recurrent_to<M>(nullptr, vk_[vpar_] + r * M::kKHeads * M::kKDim, vv_[vpar_] + r * M::kVHeads * M::kVDim,
                      vg_[vpar_] + r * M::kVHeads, vb_[vpar_] + r * M::kVHeads, n, V, ssm_all_[c], ssm_all_[c],
                      int64_t(kSsmSt), GL, nullptr, s_);
  qw4::ple_commit(ids_d_ + r, n, ple_prev_[c], ple_prev_[c], pkey_ + r * kHD, ple_hist_[c], ple_hist_[c], s_);
  if (dflash_) df_ctx_store(lrow_, n);
  if (mtp_ && mtp_keep_ && n > 1)
    Q27_CUDA(cudaMemcpyAsync(mtp_tok_d_, ids_d_ + r + 1, size_t(n - 1) * 4, cudaMemcpyDeviceToDevice, s_));
}

void Qwen4Model::spec_draft_lanes(const int32_t* lanes, int n, int32_t* chain) {
  lanes_draft(lanes, n, true);
  Q27_CUDA(cudaStreamSynchronize(s_));
  lanes_unstage();
  for (int z = 0; z < n; z++) {
    lane_bind(z);
    const Lane& l = lanes_[z];
    int32_t* c = chain + kLaneSlot * z;
    for (int i = 0; i < kLaneSlot; i++) c[i] = i == 0 ? spec_last_ : i <= l.D ? io_drafts()[i - 1] : -1;
    lane_bind(z);
  }
  lanes_drafted_ = true;
  if (mtp_observe_) mtp_draft_ms_ = now_ms() - mtp_start_ms_;
}

void Qwen4Model::spec_step_lanes(const int32_t* lanes, int n, int32_t* out, int32_t* counts) {
  bool drafted = lanes_drafted_ && int(lanes_.size()) == n;
  for (int z = 0; drafted && z < n; z++) drafted = lanes_[z].area == lanes[z];
  lanes_drafted_ = false;
  if (!drafted) lanes_draft(lanes, n);
  else if (mtp_observe_) mtp_start_ms_ = now_ms();  // exclude host grammar work
  const int R = lanes_.back().r0 + lanes_.back().k;
  // Determine top-k mode across lanes: greedy (kAllGreedy, -1: some of them), uniform simple sampled (>0), or
  // mixed/complex (0).
  bool any_greedy = false, all_greedy = true, all_simple = true;
  int batch_k = -1;
  for (int z = 0; z < n; z++) {
    lane_bind(z);
    if (!smp_dev()) {
      any_greedy = true;
      all_simple = false;
    } else if (all_greedy = false; smp_.biased || smp_.masked || penalized() || smp_.logprobs >= 0) {
      all_simple = false;
    } else {
      const int K = spec_temp_ > 0.f ? spec_topk_ : 1;
      if (batch_k < 0) batch_k = K;
      else if (batch_k != K) all_simple = false;
    }
    lane_bind(z);
  }
  const int topk_mode = all_greedy ? kAllGreedy : any_greedy ? -1 : (all_simple && batch_k > 0 ? batch_k : 0);
  lanes_select_all_ = std::all_of(lanes_.begin(), lanes_.end(), [&](const Lane& l) {
    const int pos = l.area < 0 ? pos_ : areas_[l.area].h.pos;
    return (pos + l.k) / M::kGroup <= M::kSelGroups;
  });
  lanes_in_place_ = std::all_of(lanes_.begin(), lanes_.end(), [](const Lane& l) { return l.D == 0 && l.k == 1; });
  // Populate area-invariant per-step device descriptor (vdesc_d_) and GDN prev descriptor (gdn_prev_d_).
  lane_max_k_ = 0;
  for (const Lane& l : lanes_) lane_max_k_ = std::max(lane_max_k_, l.k);
  if (lane_conf_nd_) lane_max_k_ = lane_max_k_ <= 4 ? 4 : 8;  // (a grid size: few values, few graphs)
  if (vdesc_d_) {
    VerifyDesc& vd = *vdesc_h_;
    vd = {};
    vd.ple_rows.n = vd.ple_out.n = vd.gdn.n = vd.qsa.n = vd.add_pos.n = vd.mtp_hin.n = n;
    vd.qsa.total_rows = R;
    vd.qsa.max_k = lane_max_k_;
    const int c = par_, co = lanes_in_place_ ? c : 1 - c;
    each_lane([&](int z, int r0, int k) {
      vd.ple_rows.r0[z] = r0, vd.ple_rows.k[z] = k, vd.ple_rows.prev[z] = ple_prev_[c];
      vd.ple_out.r0[z] = r0, vd.ple_out.k[z] = k, vd.ple_out.hist[z] = ple_hist_[c];
      vd.gdn.r0[z] = r0, vd.gdn.k[z] = k, vd.gdn.conv[z] = conv_all_[c], vd.gdn.conv_out[z] = conv_all_[co],
      vd.gdn.ssm[z] = ssm_all_[c];
      vd.qsa.r0[z] = r0, vd.qsa.k[z] = k, vd.qsa.pos[z] = pos_d_, vd.qsa.pt[z] = pt_d_;
      if (vision_) vd.qsa.mr[z] = mrope();
      vd.add_pos.k[z] = k, vd.add_pos.pos[z] = pos_d_;
      vd.mtp_hin.r0[z] = r0, vd.mtp_hin.k[z] = k, vd.mtp_hin.dst[z] = mtp_hin_;
    });
    Q27_CUDA(cudaMemcpyAsync(vdesc_d_, vdesc_h_, sizeof(VerifyDesc), cudaMemcpyHostToDevice, s_));
  }
  {
    qw4::GdnPrev prev{};
    prev.cur_par = vpar_;
    prev.prev_par = fused_vpar_;
    if (fused_ssm_.n) {
      qw4::CommitSsmLanes leftover{};
      float* cur_ssm[kMaxLanes];
      each_lane([&](int z, int, int) { cur_ssm[z] = ssm_all_[par_]; });
      for (int i = 0; i < fused_ssm_.n; i++) {
        int match = -1;
        for (int z = 0; z < n; z++) {
          if (cur_ssm[z] == fused_ssm_.ssm[i]) {
            match = z;
            break;
          }
        }
        if (match >= 0) {
          prev.r0[match] = fused_ssm_.r0[i];
          prev.m[match] = fused_ssm_.m[i];
        } else {
          const int j = leftover.n++;
          leftover.r0[j] = fused_ssm_.r0[i];
          leftover.m[j] = fused_ssm_.m[i];
          leftover.ssm[j] = fused_ssm_.ssm[i];
        }
      }
      if (leftover.n) {
        qw4::gdn_recurrent_commit_lanes(nullptr, vk_[fused_vpar_], vv_[fused_vpar_], vg_[fused_vpar_],
                                        vb_[fused_vpar_], vrows_, int64_t(kSsmSt), M::kGdnLayers, leftover, s_);
      }
      fused_ssm_.n = 0;
    }
    if (nlanes_ > 1) {
      *gdn_prev_h_ = prev;
      Q27_CUDA(cudaMemcpyAsync(gdn_prev_d_, gdn_prev_h_, sizeof(qw4::GdnPrev), cudaMemcpyHostToDevice, s_));
    }
  }
  // With vdesc_d_ (nlanes_ > 1), verify graphs are par-, area-, and per-lane-depth-invariant: one graph per (n, R, max_k).
  std::vector<int> key = {vdesc_d_ ? 0 : par_, n, R, lane_max_k_, topk_mode, lanes_select_all_, lanes_in_place_};
  if (!vdesc_d_)
    for (const Lane& l : lanes_) key.insert(key.end(), {l.area, l.k});
  static const int lane_moe_max = [] {
    if (const char* e = getenv("QWEN4_MOE_VEC_MAX"); e && *e) return atoi(e);
    return INT_MAX;
  }();
  lanes_on_ = true, moe_vec_max_ = std::min(batch_rows_, lane_moe_max);
  try {
    flush_conv_commit();
    flush_ssm_commit();
    lanes_graph(key, [&] { lanes_verify_body(R, topk_mode); });
  } catch (...) {
    lanes_on_ = false, moe_vec_max_ = kMoeVecMax;
    lanes_.clear();
    throw;
  }
  lanes_on_ = false, moe_vec_max_ = kMoeVecMax;
  // The sampled lanes' accept (batched when topk_mode > 0, else eager per lane).
  if (topk_mode > 0) {
    qw4::AcceptLanes al{};
    al.n = n;
    for (int z = 0; z < n; z++) {
      lane_bind(z);
      const Lane& l = lanes_[z];
      al.r0[z] = l.r0;
      al.D[z] = l.D;
      al.temp[z] = spec_temp_;
      al.topp[z] = spec_topp_;
      al.minp[z] = spec_minp_;
      al.seed[z] = spec_seed_;
      al.pos[z] = pos_ + 1;
      lane_bind(z);
    }
    constexpr int kOutStride = 1 + kSpecMax;
    qw4::spec_chain_accept_lanes(top_l_, top_i_, topk_mode, topk_mode, ids_d_, al, lane_out_d_, kOutStride, s_);
    Q27_CUDA(cudaMemcpyAsync(lane_out_h_, lane_out_d_, size_t(n) * kOutStride * 4, cudaMemcpyDeviceToHost, s_));
  } else {
    for (int z = 0; z < n; z++) {
      lane_bind(z);
      const Lane& l = lanes_[z];
      if (smp_dev()) {
        lrow_ = l.r0, lmask_ = kLaneSlot * z;
        sample_launch(l.k, ids_d_ + l.r0 + 1, l.D, pos_ + 1);
        lrow_ = 0, lmask_ = 0;
      }
      lane_bind(z);
    }
  }
  Q27_CUDA(cudaStreamSynchronize(s_));
  lanes_unstage();
  qw4::CommitSsmLanes cssm{};
  qw4::CommitConvLanes cconv{};
  qw4::CommitPleLanes cple{};
  qw4::CommitDfLanes cdf{};
  cconv.n = cple.n = cdf.n = n;
  if (dflash_) {
    for (int l = 0; l < DF::kLayers; l++) cdf.k_norm[l] = df_l_[l].k_norm;
  }
  static const bool read_ahead = [] {  // (QWEN4_PLE_ANCHORS=0: off)
    const char* e = getenv("QWEN4_PLE_ANCHORS");
    return !(e && atoi(e) == 0);
  }();
  int32_t anchors[kMaxLanes], previous[2 * kMaxLanes];
  int nanchors = 0;
  int max_m = 0;
  for (int z = 0; z < n; z++) {
    lane_bind(z);
    const Lane& l = lanes_[z];
    int32_t* o = out + kLaneSlot * z;
    int m = 0;
    if (smp_dev()) {
      const int32_t* ti = topk_mode > 0 ? (lane_out_h_ + size_t(z) * (1 + kSpecMax)) : io_ti();
      m = ti[0];
      Q27_CHECK(m >= 1 && m <= l.D + 1, "spec_step_lanes: bad accept result");
      memcpy(o, ti + 1, size_t(m) * 4);
    } else {
      const int32_t *res = lane_top_h_ + l.r0, *dr = io_drafts();
      int na = 0;
      while (na < l.D && res[na] == dr[na]) na++;
      memcpy(o, dr, size_t(na) * 4);
      o[na] = res[na];
      m = na + 1;
    }
    const int raw_m = m;
    if (lane_conf_nd_ && !smp_.masked)
      for (int j = 0; j < std::min(m, l.D); j++) conf_seen(lane_conf_h_[z * lane_conf_nd_ + j], j < m - 1);
    m = std::min(m, spec_left_);
    bool eos = false;
    for (int i = 0; i < m; i++) {
      if ((eos = !smp_.ignore_eos && is_eos(o[i])) || o[i] == smp_.until) {
        m = i + 1;
        break;
      }
    }
    // sample_launch counted all raw_m accepted tokens (topk_mode == 0 whenever penalized); undo discarded tokens.
    if (smp_dev() && penalized() && m < raw_m) count_tokens(counts_d_, spec_out_d_ + 1 + m, raw_m - m, -1, s_);
    // the commit of the block's first m tokens (the anchor, then the drafts)
    hist_.push_back(spec_last_);
    // Every output before the last is a verified draft, already in the sampler result.
    hist_.insert(hist_.end(), o, o + m - 1);
    const int pos0 = pos_;
    const int pos_new = pos_ + m;
    cconv.r0[z] = cple.r0[z] = cdf.r0[z] = l.r0;
    cconv.m[z] = cple.m[z] = cdf.m[z] = m;
    // A single-row lane always commits its anchor. Verification already
    // updated its recurrent state, even in a batch with speculative lanes.
    if (l.k > 1) {
      const int i = cssm.n++;
      cssm.r0[i] = l.r0;
      cssm.m[i] = m;
      cssm.ssm[i] = ssm_all_[par_];
    }
    cconv.conv[z] = conv_all_[par_];
    cple.pos_new[z] = pos_new;
    cple.pos_d[z] = pos_d_;
    cple.prev[z] = ple_prev_[par_];
    cple.hist[z] = ple_hist_[par_];
    cdf.pos0[z] = pos0;
    if (dflash_) {
      cdf.rk[z] = df_ring_k_;
      cdf.rv[z] = df_ring_v_;
    }
    max_m = std::max(max_m, m);
    if (mtp_ && mtp_keep_ && m > 1) cple.mtp_tokens[z] = mtp_tok_d_;
    if (mtp_ && mtp_keep_) mtp_cell_ = pos_, mtp_rows_ = m;
    pos_ = pos_new;
    sample_read(m);
    last_block_ = l.k;
    dv_seen(o, m);
    spec_last_ = o[m - 1];
    if (spec_left_ != INT_MAX) spec_left_ -= m;
    if (eos) spec_left_ = 0;
    if (read_ahead && ple_io_ && spec_left_ > 0 && pos_ < max_tokens_ && spec_last_ != smp_.until) {
      const size_t h = hist_.size();
      previous[2 * nanchors] = h >= 2 ? hist_[h - 2] : -1;
      previous[2 * nanchors + 1] = hist_.back();
      anchors[nanchors++] = spec_last_;
    }
    counts[z] = m;
    lane_bind(z);
  }
  // Batched commit across all n lanes: run lightweight commits on s_ (updating df_ring, pos_d_, ple, conv)
  // and overlap the heavy SSM state replay on s2_ with the next step's DFlash 2 draft on s_ (joined before verify).
  if (dflash_) qw4::df_ctx_store_lanes(df_kv_, max_m, cdf, s_, df_ring_type_);
  qw4::ple_commit_lanes(ids_d_, pkey_, cple, s_);
  if (!lanes_in_place_) {
    // s_ was just synchronized after accept, so vraw_ is ready on device; run conv commit on ss_ beside host return
    // and the next step's draft (joined before verify / state access via flush_conv_commit).
    qw4::gdn_conv_commit_lanes(vraw_, vrows_, M::kGdnLayers, cconv, ss_);
    Q27_CUDA(cudaEventRecord(ev_sready_, ss_));
    conv_commit_pending_ = true;
    static const bool fuse_gdn = [] {
      const char* e = getenv("QWEN4_FUSE_GDN_COMMIT");
      return !(e && atoi(e) == 0);
    }();
    if (fuse_gdn && nlanes_ > 1 && cssm.n > 0) {
      fused_ssm_ = cssm;
      fused_vpar_ = vpar_;
      vpar_ ^= 1;
    } else {
      fork();
      qw4::gdn_recurrent_commit_lanes(nullptr, vk_[vpar_], vv_[vpar_], vg_[vpar_], vb_[vpar_], vrows_,
                                      int64_t(kSsmSt), M::kGdnLayers, cssm, s2_);
      ssm_commit_pending_ = true;
    }
  }
  // Overlap file reads with replay. The next GPU request still verifies every cache tag.
  if (nanchors) ple_io_->hint(anchors, nanchors, previous, true);
  lanes_in_place_ = false;
  if (mtp_observe_) {
    const float ms = lane_graph_new_ ? 0.f : float(mtp_draft_ms_ + now_ms() - mtp_start_ms_);
    mtp_width_[n].record(lanes_.front().D, counts, n, ms);
  }
  lane_last_ = lanes_;
  lanes_.clear();
  ex_adapt();
}

}  // namespace q27
