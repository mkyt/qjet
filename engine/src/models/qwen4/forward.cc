// The layers of Qwen4 and one forward over T rows. The layer code follows reference/qwen4/model.py line by line.
#include "model.h"

#include <algorithm>
#include <cstdlib>

#include "dims.h"
#include "kernels.h"
#include "memory.h"
#include "ops.h"

namespace q27 {

// The side stream s2_ starts after the work queued on s_ so far (fork) / s_ waits for s2_'s work (join).
void Qwen4Model::fork() {
  Q27_CUDA(cudaEventRecord(ev_fork_, s_));
  Q27_CUDA(cudaStreamWaitEvent(s2_, ev_fork_, 0));
}

void Qwen4Model::join() {
  Q27_CUDA(cudaEventRecord(ev_join_, s2_));
  Q27_CUDA(cudaStreamWaitEvent(s_, ev_join_, 0));
}

void Qwen4Model::quant(const float* x, int64_t ld, int T, int K) { quant_q8_1(x, ld, T, K, xq_, xds_, s_); }

void Qwen4Model::mm(const LinearGg& l, const int8_t* a, const float2* ds, int T, float* d, cudaStream_t st) {
  if (T == 0) return;
  cudaStream_t stream = st ? st : s_;
  if (T <= kMaxBatchRows || lanes_on_) {
    // Keep decode arithmetic for wide verifies and the MTP stream projection.
    // Each chunk reuses the same split-K scratch in stream order.
    for (int i = 0; i < T; i += kMaxBatchRows) {
      const size_t off = size_t(i) * l.in;
      skinny_gg(l.type, std::min(kMaxBatchRows, T - i), l.out, l.in, a + off, ds + off / 32, l.w, nullptr, 0.f,
                d + size_t(i) * l.out, skinny_ws_, skinny_ws_bytes_, stream);
    }
  } else
    gemm_gg_split(l.type, T, l.out, l.in, a, ds, l.w, nullptr, 0.f, d, static_cast<float*>(skinny_ws_),
                  skinny_ws_bytes_, stream);
  if (l.lora) {
    LoraAct x{LoraAct::kQ8_1, a};
    x.ds = ds;
    Q27_CHECK(stream == s_, "lora: a product off the main stream");  // (one scratch)
    lora_apply(l.lora, x, T, d, l.out, lora_ws_, s_, lanes_on_);
  }
}

// Many tokens (bulk.cu): the dense Q8_0 matrices as int8 rows with a scale per 128 values, converted right before each
// product into a scratch buffer (no second copy of 1.8 GB of weights).
void Qwen4Model::bulk_init() {
  if (const char* e = getenv("QWEN4_BULK_MIN"); e && *e) bulk_min_ = atoi(e);
  // (By default from where it is faster: it pays from the first tokens with the experts on FP4 tensor cores.)
  if (bulk_min_ < 0) bulk_min_ = layers_[M::kLayers - 1].gate_e.type == GgType::kNVFP4 ? 65 : 192;
  if (bulk_min_ > 0) bulk_min_ = std::max(bulk_min_, 65);
  if (bulk_min_ <= 0 || chunk_ < bulk_min_) return void(bulk_min_ = 0);
  std::vector<const LinearGg*> all;
  for (int i = M::kPleLayer; i < M::kLayers; i++) {
    const Layer& L = layers_[i];
    all.insert(all.end(), {&L.hc_attn_down, &L.hc_attn_up, &L.hc_ffn_down, &L.hc_ffn_up, &L.sh_gu, &L.sh_down});
    if (M::is_attn(i)) all.insert(all.end(), {&L.qkv, &L.o});
    else all.insert(all.end(), {&L.qkvzba, &L.ssm_out});
  }
  size_t bytes = 0, scales = 0;
  for (const LinearGg* l : all) {
    if (l->type != GgType::kQ8_0 || l->vtiled) return void(bulk_min_ = 0);
    const size_t n = size_t(l->out + 127) / 128 * 128 * l->in;
    bytes = std::max(bytes, n), scales = std::max(scales, n / 128);
  }
  bulk_w_ = dalloc_t<int8_t>(bytes);
  bulk_ws_ = dalloc_t<float>(scales);
}

void Qwen4Model::bulk_mm(const LinearGg& l, const int8_t* q, const float* qs, int T, float* d) {
  gg_q8_to_i8b(l.w, l.out, l.in, bulk_w_, bulk_ws_, s_);
  gemm_i8b(T, l.out, l.in, q, qs, bulk_w_, bulk_ws_, d, s_);
  if (l.lora) {
    LoraAct x{LoraAct::kI8b, q};
    x.row_scale = qs;
    lora_apply(l.lora, x, T, d, l.out, lora_ws_, s_, false);
  }
}

// The same with the output in BF16 (in d's memory) unless an adapter adds to it: returns d as what it holds.
qw4::FMat Qwen4Model::bulk_mm16(const LinearGg& l, const int8_t* q, const float* qs, int T, float* d) {
  if (l.lora) {
    bulk_mm(l, q, qs, T, d);
    return d;
  }
  gg_q8_to_i8b(l.w, l.out, l.in, bulk_w_, bulk_ws_, s_);
  gemm_i8b(T, l.out, l.in, q, qs, bulk_w_, bulk_ws_, reinterpret_cast<bf16*>(d), s_);
  return {d, true};
}

// hc_pre from the normed rows in xq_: x in BF16 (xbf_) and its rows in xq_.
void Qwen4Model::bulk_pre(const Layer& L, bool attn, int T) {
  const LinearGg& up = attn ? L.hc_attn_up : L.hc_ffn_up;
  int8_t* q = xq_;
  float* qs = reinterpret_cast<float*>(xds_);
  bulk_mm(attn ? L.hc_attn_down : L.hc_ffn_down, q, qs, T, lo_);
  gg_q8_to_i8b(up.w, up.out, up.in, bulk_w_, bulk_ws_, s_, true);
  qw4::bulk_act(lo_, M::kHcDownPad, T, q, qs, s_);
  qw4::bulk_up_mix(q, qs, bulk_w_, bulk_ws_, bulk_h_, rinv_, attn ? L.hc_attn_norm : L.hc_ffn_norm, T, xbf_, s_);
  qw4::bulk_quant_x(xbf_, T, q, qs, s_);
}

// The gated residual's read: x_ = mean_s(xn * sigmoid(up(silu(down(xn) / 4)))), lo_ the down | inject logits.
void Qwen4Model::hc_pre(const Layer& L, bool attn, int T, bool normed) {
  const float* norm = attn ? L.hc_attn_norm : L.hc_ffn_norm;
  const LinearGg& down = attn ? L.hc_attn_down : L.hc_ffn_down;
  const LinearGg& up = attn ? L.hc_attn_up : L.hc_ffn_up;
  if (!normed) qw4::rms_quant(h_, kD, T * M::kHc, norm, M::kHc, M::kEps, rinv_, xq_, xds_, s_);
  // One token: down's K-split partials summed in hc_up_fused (with act_quant and mix_quant).
  if (T == 1 && up.type == GgType::kQ8_0 && up.in == M::kHcRank && up.out == kHD && !up.vtiled &&
      !down.vtiled) {
    const int sp = skinny_gg_parts(down.type, 1, down.out, down.in, xq_, xds_, down.w, nullptr, 0.f, lo_, skinny_ws_,
                                   skinny_ws_bytes_, s_, false);
    if (sp > 1) {
      qw4::hc_up_fused(static_cast<const float*>(skinny_ws_), sp, down.out, lo_, up.w, h_, nullptr, rinv_, norm, x_, xq_,
                       xds_, s_);
      return;
    }
    up_mix(up, norm, T);
    return;
  }
  mm(down, T, lo_);
  up_mix(up, norm, T);  // (xq_: x_, the sub-layer's input)
}

bool Qwen4Model::guess_on(int i, int T) const {
  static const int min_t = [] {
    const char* e = getenv("QWEN4_MOE_GUESS");
    return e && *e ? atoi(e) : 3;
  }();
  const Layer& L = layers_[i];
  return min_t > 0 && T >= min_t && T <= kGuessRows && !lanes_on_ && !ex_nram_ && L.gate_e.type == GgType::kNVFP4 &&
         hc_quick(L.hc_ffn_down, L.hc_ffn_up, T);
}

// The router on the FFN's read made beside the attention's (hc_quick_read), and its experts.
void Qwen4Model::guess_experts(int i, int T) {
  const Layer& L = layers_[i];
  Guess& g = guess_;
  Q27_CUDA(cudaEventRecord(ev_guess_, s_));
  Q27_CUDA(cudaStreamWaitEvent(s3_, ev_guess_, 0));
  qw4::moe_router(g.x, L.router, T, g.ids, g.w, g.logits + M::kExperts, kRouter, g.lin_ws, s3_,
                  ex_perm_d_.empty() ? nullptr : ex_perm_d_[size_t(i)], nullptr);
  qw4::ExpertPlaces x{{L.gate_e.w, L.up_e.w, L.down_e.w}, {}, int64_t(gg_tiled_bytes(L.gate_e.type, M::kExpertInter, kD))};
  if (L.etab)
    for (int m = 0; m < 3; m++) x.tab[m] = L.etab + m * M::kExperts;
  qw4::l2_experts(g.ids, T * M::kExpertsUsed, x, g.now, i, T >= 8 ? 3 : 4,
                  reinterpret_cast<unsigned*>(g.lo), s3_);
  g.open = true;
}

// The first product of layer i's attention or GDN (22 us of a layer's 85, nearly all of it DRAM) into L2 while the
// residual streams are read for it: kernels that leave DRAM idle. (Not the GDN's output product beside its recurrence,
// where the experts are read, nor the streams' own weights beside the experts: both slower.)
void Qwen4Model::weights_ahead(int i, int T) {
  static const int min_t = [] {
    const char* e = getenv("QWEN4_L2_AHEAD");
    return e && *e ? atoi(e) : 2;
  }();
  const LinearGg& l = i % M::kAttnEvery == M::kAttnEvery - 1 ? layers_[i].qkv : layers_[i].qkvzba;
  if (min_t <= 0 || T < min_t || T > kAheadRows || l.vtiled) return;
  Q27_CUDA(cudaEventRecord(ev_ahead_, s_));
  Q27_CUDA(cudaStreamWaitEvent(s4_, ev_ahead_, 0));
  qw4::l2_load(l.w, gg_tiled_bytes(l.type, l.out, l.in), reinterpret_cast<unsigned*>(guess_.lo), s4_);
  ahead_open_ = true;
}

// (a graph's capture needs every stream joined)
void Qwen4Model::guess_join() {
  if (ahead_open_) {
    Q27_CUDA(cudaEventRecord(ev_ahead_, s4_));
    Q27_CUDA(cudaStreamWaitEvent(s_, ev_ahead_, 0));
    ahead_open_ = false;
  }
  if (!guess_.open) return;
  Q27_CUDA(cudaEventRecord(ev_guess_, s3_));
  Q27_CUDA(cudaStreamWaitEvent(s_, ev_guess_, 0));
  guess_.open = false;
}

bool Qwen4Model::hc_quick(const LinearGg& down, const LinearGg& up, int T) const {
  static const bool on = [] {
    const char* e = getenv("QWEN4_HC_QUICK");
    return !(e && *e) || atoi(e) != 0;
  }();
  return on && T < 256 && down.type == GgType::kQ8_0 && up.type == GgType::kQ8_0 && !down.vtiled && !up.vtiled &&
         !down.lora && !up.lora && down.in == kHD && up.in == M::kHcRank && up.out == kHD &&
         qw4::hc_read_ws_bytes(T) <= skinny_ws_bytes_;
}

void Qwen4Model::hc_quick_read(const LinearGg& down, const LinearGg& up, const float* norm, int T, qw4::HcRead r,
                               int guess) {
  r.h = h_, r.lo = lo_, r.lo_ld = M::kHcDownPad, r.w = norm, r.eps = M::kEps;
  r.down = down.w, r.up = up.w, r.N = down.out, r.lo_out = lo_;
  r.x = x_, r.q = xq_, r.ds = xds_;
  if (guess < 0 || !guess_on(guess, T)) return qw4::hc_read(r, T, skinny_ws_, s_);
  const Layer& L = layers_[guess];
  qw4::HcRead g = r;
  g.down = L.hc_ffn_down.w, g.up = L.hc_ffn_up.w, g.w = L.hc_ffn_norm, g.lo_out = guess_.lo;
  g.x = guess_.x, g.q = guess_.q, g.ds = guess_.ds;
  qw4::hc_read(r, T, skinny_ws_, s_, &g, guess_.ws);
  guess_experts(guess, T);
}

bool Qwen4Model::moe_quick_out(const float* y, const int32_t* slot, const float* ew, int T, int layer) {
  if (layer < 0 || layer == stop_ || layer + 1 == M::kPleLayer) return false;
  const bool last = layer + 1 == M::kLayers;
  const LinearGg& down = last ? out_down_ : layers_[layer + 1].hc_attn_down;
  const LinearGg& up = last ? out_up_ : layers_[layer + 1].hc_attn_up;
  if (!hc_quick(down, up, T)) return false;
  if (!last) weights_ahead(layer + 1, T);
  qw4::HcRead r;
  r.mode = qw4::HcRead::kMoe, r.y = y, r.slot = slot, r.ew = ew;
  r.sh = sh_, r.sg = rlog_ + M::kExperts, r.sgld = rlog_ld_, r.y_sum = y_;
  hc_quick_read(down, up, last ? out_norm_ : layers_[layer + 1].hc_attn_norm, T, r, last ? -1 : layer + 1);
  return pre_done_ = true;
}

bool Qwen4Model::hc_fusable(const Layer& L, bool attn, int T) const {
  const LinearGg& down = attn ? L.hc_attn_down : L.hc_ffn_down;
  const LinearGg& up = attn ? L.hc_attn_up : L.hc_ffn_up;
  return T == 1 && down.type == GgType::kQ8_0 && up.type == GgType::kQ8_0 && !down.vtiled &&
         !up.vtiled && down.in == kHD && down.out == M::kHcDownPad && up.in == M::kHcRank && up.out == kHD &&
         size_t(kHD / 256) * M::kHcDownPad * sizeof(float) <= skinny_ws_bytes_;
}

void Qwen4Model::hc_pre_fused(const Layer& L, bool attn, const float* y, const float* sh, const float* sg) {
  const float* norm = attn ? L.hc_attn_norm : L.hc_ffn_norm;
  const LinearGg& down = attn ? L.hc_attn_down : L.hc_ffn_down;
  const LinearGg& up = attn ? L.hc_attn_up : L.hc_ffn_up;
  float* part = static_cast<float*>(skinny_ws_);
  qw4::hc_down_fused(h_, h2_, y, lo_, M::kHcDownPad, norm, M::kEps, rinv_, down.w, down.out, down.in, part, s_, sh, sg);
  qw4::hc_up_fused(part, kHD / 256, down.out, lo_, up.w, h2_, h_, rinv_, norm, x_, xq_, xds_, s_);
}

// x_ = hc_mix(h_, up(silu(lo_ / kHc))) and x_ as q8_1 in xq_ / xds_. More than 64 tokens with a Q8_0 up: one kernel
// (the gate stays on chip; its inputs in xq_'s rows past chunk_ * kD, which the outputs do not reach); else gemm_gg and
// mix_quant. The same values either way.
void Qwen4Model::up_mix(const LinearGg& up, const float* norm, int T) {
  if (T > 64 && !lanes_on_ && up.type == GgType::kQ8_0 && up.in == M::kHcRank && up.out == kHD && !up.vtiled) {
    int8_t* aq = xq_ + size_t(chunk_) * kD;
    float2* ads = xds_ + size_t(chunk_) * kD / 32;
    qw4::act_quant(lo_, M::kHcDownPad, T, aq, ads, s_);
    qw4::hc_up_mix(aq, ads, up.w, h_, rinv_, norm, T, x_, xq_, xds_, s_);
    return;
  }
  qw4::act_quant(lo_, M::kHcDownPad, T, xq_, xds_, s_);
  mm(up, T, gate8_);
  qw4::mix_quant(h_, rinv_, norm, gate8_, T, x_, xq_, xds_, s_);
}

// The PLE rows (from the n-gram table in host memory, over PCIe) on the side stream from the start of the forward.
// QWEN4_PLE_IO=ssd: on a stream of their own (sp_), since a host node reads them from the file and s2_'s other work
// (layer 0's shared expert) must not wait behind it.
void Qwen4Model::ple_fetch(const Layer& L, int T) {
  const cudaStream_t sp = sp_;
  Q27_CUDA(cudaEventRecord(ev_pfork_, s_));
  Q27_CUDA(cudaStreamWaitEvent(sp, ev_pfork_, 0));
  if (lanes_on_) {  // (each lane from its own last two ids; the updated ones are not kept: commit replays them)
    qw4::PleRowsLanes pl{};
    int max_k = 0;
    if (vdesc_d_) {
      pl.n = int(lanes_.size());
      pl.dev = &vdesc_d_->ple_rows;
      max_k = lane_max_k_;
    } else {
      each_lane([&](int z, int r0, int k) {
        pl.n = z + 1;
        pl.r0[z] = r0;
        pl.k[z] = k;
        pl.prev[z] = ple_prev_[par_];
        max_k = std::max(max_k, k);
      });
    }
    qw4::ple_rows_lanes(ids_d_, pl, ple_ids_, prow_, max_k, sp);
  } else
    qw4::ple_rows(ids_d_, T, ple_prev_[par_], ple_prev_[spec_ ? 1 - par_ : par_], ple_ids_, prow_, sp);
  const int n = T * M::kPleHeads;
  if (ple_io_) {  // (the rows from the file: ple_exchange waits for PleIo's thread; graphs keep it)
    qw4::ple_exchange(prow_, n, ple_io_->rows_dev(), ple_io_->ctl_dev(), ple_io_->ctl_dev() + 32, ple_seq_d_, sp);
    qw4::gg_rows(table_type_, table_, table_row_bytes_, iota_d_, n, M::kPleHeadDim, pemb_, sp);
  } else {
    qw4::gg_rows(table_type_, table_, table_row_bytes_, prow_, n, M::kPleHeadDim, pemb_, sp);
  }
  if (!ple_early(T)) return;
  // the rows' projections need nothing of the model's state: beside layer 0
  qw4::linear_bf16w(pemb_, kD, L.ple_key, T, kHD, kD, pkey_, ple_ws_, lin_ws_bytes_[0], sp, true);
  qw4::linear_bf16w(pemb_, kD, L.ple_value, T, kD, kD, pvalv_, ple_ws_, lin_ws_bytes_[0], sp, true);
  qw4::rms_rows(pkey_, kD, T * M::kHc, kD, L.ple_nk, M::kHc, M::kEps, pkn_, sp);
}

// QWEN4_PLE_IO=ssd: the prompt about to run, for reading its rows ahead (the two tokens before it from hist_).
void Qwen4Model::ple_hint(const int32_t* ids, int n) {
  if (!ple_io_ || n <= 1) return;
  const size_t h = hist_.size();
  const int32_t prev[2] = {h >= 2 ? hist_[h - 2] : -1, h >= 1 ? hist_[h - 1] : -1};
  ple_io_->hint(ids, n, prev);
}

void Qwen4Model::ple(const Layer& L, int T) {
  if (part_ != 2) {  // (else the front's graph has ended)
    Q27_CUDA(cudaEventRecord(ev_pjoin_, sp_));  // (ple_fetch)
    Q27_CUDA(cudaStreamWaitEvent(s_, ev_pjoin_, 0));
  }
  const bool early = ple_early(T);
  float* pkey = rowwise() ? pkey_ : pkeys_;
  // (a batched verify: gemv, every row as a single step's)
  if (early) {
  } else if (T > kTcRows && !rowwise()) {  // (prefill: x as BF16 on tensor cores)
    qw4::to_bf16(pemb_, kD, T, kD, xbf_, s_);
    gemm_bf16(T, kHD, kD, xbf_, L.ple_key, 1.f, nullptr, 0.f, pkey, s_);
    gemm_bf16(T, kD, kD, xbf_, L.ple_value, 1.f, nullptr, 0.f, pval_, s_);
  } else {
    qw4::linear_bf16w(pemb_, kD, L.ple_key, T, kHD, kD, pkey, lin_ws_[0], lin_ws_bytes_[0], s_, rowwise());
    qw4::linear_bf16w(pemb_, kD, L.ple_value, T, kD, kD, pval_, lin_ws_[0], lin_ws_bytes_[0], s_, rowwise());
  }
  float* keyn = early ? pkn_ : xn_;
  float* query = pquery_;
  if (!early) qw4::rms_rows(pkey, kD, T * M::kHc, kD, L.ple_nk, M::kHc, M::kEps, keyn, s_);
  qw4::rms_rows(h_, kD, T * M::kHc, kD, L.ple_nq, M::kHc, M::kEps, query, s_);
  qw4::ple_score(keyn, query, T, pscore_, s_);
  float* gated = gate8_;
  qw4::ple_gate(early ? pvalv_ : pval_, pscore_, T, gated, s_);
  float* normed = pkey;  // (a verify's commit reads it)
  qw4::rms_rows(gated, kD, T * M::kHc, kD, L.ple_nc, M::kHc, M::kEps, normed, s_);
  if (lanes_on_) {
    qw4::PleLanes pl{};
    int max_k = 0;
    if (vdesc_d_) {
      pl.n = int(lanes_.size());
      pl.dev = &vdesc_d_->ple_out;
      max_k = lane_max_k_;
    } else {
      each_lane([&](int z, int r0, int k) {
        pl.n = z + 1;
        pl.r0[z] = r0;
        pl.k[z] = k;
        pl.hist[z] = ple_hist_[par_];
        max_k = std::max(max_k, k);
      });
    }
    qw4::ple_out_lanes(h_, gated, normed, pl, L.ple_conv, max_k, s_);
  } else
    qw4::ple_out(h_, gated, normed, ple_hist_[par_], ple_hist_[spec_ ? 1 - par_ : par_], L.ple_conv, T, s_);
  if (snap_) qw4::ple_commit(ids_d_, snap_, ple_prev_[par_], ple_prev_[1 - par_], normed, ple_hist_[par_], ple_hist_[1 - par_], s_);
}

void Qwen4Model::gdn(int i, int T) {
  const Layer& L = layers_[i];
  State& S = st_[i];
  int8_t* bq = xq_;
  float* bqs = reinterpret_cast<float*>(xds_);
  const int gi = S.gi, c = par_;
  qw4::FMat z = qkvz_;
  if (bulk_)
    z = bulk_mm16(L.qkvzba, bq, bqs, T, qkvz_);
  else
    mm(L.qkvzba, T, qkvz_);
  // the inputs kept per layer for the commit's replay (rows r0 ..), the states into the other copy
  auto keep = [&](int r0, int k) {
    const size_t V = size_t(vrows_), r = size_t(r0);
    float *q = vq_ + (gi * V + r) * M::kKHeads * M::kKDim, *kk = vk_[0] + (gi * V + r) * M::kKHeads * M::kKDim,
          *v = vv_[0] + (gi * V + r) * M::kVHeads * M::kVDim, *g = vg_[0] + (gi * V + r) * M::kVHeads,
          *b = vb_[0] + (gi * V + r) * M::kVHeads;
    qw4::gdn_prep(qkvz_ + r * kGdnIn, kGdnIn, conv_st(gi, c), conv_st(gi, 1 - c), vraw_ + (gi * V + r) * M::kConvDim,
                  L.conv_w, qkvz_ + r * kGdnIn + kQkvz, kGdnIn, L.ssm_a, L.dt, k, q, kk, v, g, b, s_);
    qw4::gdn_recurrent_to(q, kk, v, g, b, k, 0, ssm_st(gi, c), lanes_on_ ? nullptr : ssm_st(gi, 1 - c), 0, 1,
                          go_ + r * M::kVHeads * M::kVDim, ssm_type_, s_);
  };
  if (lanes_on_) {  // Single-row lanes update SSM in place. Conv is in place only for an all-anchor batch.
    qw4::GdnLanes gl{};
    if (vdesc_d_) {
      gl.n = int(lanes_.size());
      gl.dev = &vdesc_d_->gdn;
      gl.layer = gi;
    } else {
      each_lane([&](int z, int r0, int k) {
        gl.n = z + 1, gl.r0[z] = r0, gl.k[z] = k;
        gl.conv[z] = conv_st(gi, c), gl.conv_out[z] = conv_st(gi, lanes_in_place_ ? c : 1 - c), gl.ssm[z] = ssm_st(gi, c);
      });
    }
    const size_t V = size_t(vrows_);
    float* q = vq_ + gi * V * M::kKHeads * M::kKDim;
    const size_t ko = gi * V * M::kKHeads * M::kKDim, vo = gi * V * M::kVHeads * M::kVDim, go = gi * V * M::kVHeads;
    // (one kernel while its blocks all run at once: 128 a lane, three an SM. Not in place: its blocks share the conv's
    // history of q and k)
    if (nlanes_ > 1 && !lanes_in_place_ && lanes_.size() <= 4 && lane_max_k_ <= qw4::gdn_lanes_step_rows()) {
      qw4::gdn_lanes_step({qkvz_, kGdnIn, gl, gdn_prev_d_, vraw_ + gi * V * M::kConvDim, L.conv_w, L.ssm_a, L.dt,
                           {vk_[0] + ko, vk_[1] + ko}, {vv_[0] + vo, vv_[1] + vo}, {vg_[0] + go, vg_[1] + go}, {vb_[0] + go, vb_[1] + go}, go_}, s_, ssm_type_);
    } else if (nlanes_ > 1) {
      qw4::gdn_prep_lanes_par(qkvz_, kGdnIn, gl, lanes_in_place_ ? nullptr : vraw_ + gi * V * M::kConvDim, L.conv_w,
                              qkvz_ + kQkvz, kGdnIn, L.ssm_a, L.dt, q, vk_[0] + ko, vk_[1] + ko, vv_[0] + vo,
                              vv_[1] + vo, vg_[0] + go, vg_[1] + go, vb_[0] + go, vb_[1] + go, gdn_prev_d_, s_);
      qw4::gdn_recurrent_lanes_fused(q, vk_[0] + ko, vk_[1] + ko, vv_[0] + vo, vv_[1] + vo, vg_[0] + go, vg_[1] + go,
                                     vb_[0] + go, vb_[1] + go, gdn_prev_d_, gl, go_, s_, lanes_in_place_, ssm_type_);
    } else {
      qw4::gdn_prep_lanes(qkvz_, kGdnIn, gl, lanes_in_place_ ? nullptr : vraw_ + gi * V * M::kConvDim, L.conv_w,
                          qkvz_ + kQkvz, kGdnIn, L.ssm_a, L.dt, q, vk_[0] + ko, vv_[0] + vo, vg_[0] + go, vb_[0] + go,
                          s_);
      qw4::gdn_recurrent_lanes(q, vk_[0] + ko, vv_[0] + vo, vg_[0] + go, vb_[0] + go, gl, go_, s_, lanes_in_place_,
                               ssm_type_);
    }
  } else if (spec_) {
    static const bool step = [] {
      const char* e = getenv("QWEN4_GDN_STEP");
      return !(e && *e) || atoi(e) != 0;
    }();
    const size_t V = size_t(vrows_), g0 = gi * V * M::kVHeads;
    qw4::GdnStep p{qkvz_, kGdnIn, T, conv_st(gi, c), ssm_st(gi, c), conv_st(gi, 1 - c), ssm_st(gi, 1 - c),
                   vraw_ + gi * V * M::kConvDim, vk_[0] + gi * V * M::kKHeads * M::kKDim, vv_[0] + g0 * M::kVDim,
                   vg_[0] + g0, vb_[0] + g0, L.conv_w, L.ssm_a, L.dt, L.ssm_norm, M::kEps, xq_, xds_};
    if (step && qw4::gdn_step(p, s_, ssm_type_)) {
      mm(L.ssm_out, T, y_);
      return;
    }
    keep(0, T);
  } else if (T <= 4) {
    qw4::gdn_prep(qkvz_, kGdnIn, conv_st(gi, c), conv_st(gi, c), nullptr, L.conv_w, qkvz_ + kQkvz, kGdnIn, L.ssm_a,
                  L.dt, T, gq_, gk_, gv_, gg_, gbeta_, s_);
    qw4::gdn_recurrent(gq_, gk_, gv_, gg_, gbeta_, T, ssm_st(gi, c), go_, ssm_type_, s_);
  } else if (bulk_) {  // (q, k, v and the output in BF16, in the same buffers)
    bf16 *q = reinterpret_cast<bf16*>(gq_), *k = reinterpret_cast<bf16*>(gk_), *v = reinterpret_cast<bf16*>(gv_);
    bf16* o = reinterpret_cast<bf16*>(go_);
    qw4::gdn_conv_split(z, kGdnIn, conv_st(gi, c), L.conv_w, z.at(kQkvz), kGdnIn, L.ssm_a, L.dt, T, q, k, v, gg_, gbeta_,
                        s_);
    if (snap_) qw4::gdn_conv_state(z, kGdnIn, conv_st(gi, 1 - c), snap_, s_);
    qw4::gdn_chunked16(q, k, v, gg_, gbeta_, T, pos_, ssm_st(gi, c), o, chunk_ws_, ssm_type_, s_,
                       snap_ ? ssm_st(gi, 1 - c) : nullptr, snap_);
    qw4::bulk_gdn_out_norm(o, z.at(M::kConvDim), kGdnIn, L.ssm_norm, T, M::kEps, bq, bqs, s_);
    bulk_y_ = bulk_mm16(L.ssm_out, bq, bqs, T, y_);
    return;
  } else {
    qw4::gdn_conv_split(z, kGdnIn, conv_st(gi, c), L.conv_w, z.at(kQkvz), kGdnIn, L.ssm_a, L.dt, T, gq_, gk_, gv_, gg_,
                        gbeta_, s_);
    if (snap_) qw4::gdn_conv_state(z, kGdnIn, conv_st(gi, 1 - c), snap_, s_);
    qw4::gdn_chunked(gq_, gk_, gv_, gg_, gbeta_, T, pos_, ssm_st(gi, c), go_, chunk_ws_, ssm_type_, s_,
                     snap_ ? ssm_st(gi, 1 - c) : nullptr, snap_);
  }
  qw4::gdn_out_norm(go_, qkvz_ + M::kConvDim, kGdnIn, L.ssm_norm, T, M::kEps, xq_, xds_, s_);
  mm(L.ssm_out, T, y_);
}

void Qwen4Model::qsa(const Layer& L, State& S, const int* pos, int T, const qw4::Rows* batch) {
  constexpr int HD = M::kHeadDim, IQ = M::kIdxHeads * M::kIdxDim;
  // The rows: this sequence's, or a batched verify's lanes, each at its position, on its pages, with its M-RoPE
  // (images).
  qw4::Rows R;
  if (batch)
    R = *batch;
  else if (lanes_on_ && vdesc_d_) {
    R.n = int(lanes_.size());
    R.total_rows = T;
    R.max_k = lane_max_k_;
    R.dev = &vdesc_d_->qsa;
  } else if (lanes_on_)
    each_lane([&](int z, int r0, int k) {
      R.n = z + 1, R.r0[z] = r0, R.k[z] = k, R.pos[z] = pos_d_, R.pt[z] = pt_d_;
      R.mr[z] = vision_ ? mrope() : qw4::Mrope{};
    });
  else
    R = qw4::Rows::one(T, pos, pt_d_, vision_ ? mrope() : qw4::Mrope{});
  R.steps = spec_;  // (a verify of more than 16 rows: still split attention, as decode steps)
  // The indexer and the selection on the side stream, beside the q / k / v GEMM.
  const bool select_all = lanes_on_ && lanes_select_all_;
  fork();
  auto idx_mm = [&](const bf16* w, int N, float* y) {
    if (bulk_)
      gemm_bf16(T, N, kD, xbf_, w, 1.f, nullptr, 0.f, y, s2_);
    else
      qw4::linear_bf16w(x_, kD, w, T, N, kD, y, lin_ws_[1], lin_ws_bytes_[1], s2_, rowwise());
  };
  idx_mm(L.idx_k, M::kIdxDim, idxk_);
  if (!select_all) idx_mm(L.idx_q, IQ, idxq_);
  // Keep the index keys for later steps, including steps past the selection budget.
  qw4::idx_store(idxk_, R, S.idx_raw, L.idx_k_norm, M::kEps, S.idx_pooled, idx_type_, s2_);
  if (!select_all) {
    qw4::norm_rope(idxq_, IQ, M::kIdxDim, M::kIdxHeads, M::kIdxDim, L.idx_q_norm, R, M::kEps, idxqn_, s2_);
    if (bulk_)
      qw4::bulk_select(idxqn_, S.idx_pooled, idx_type_, R, pos_ + T, max_tokens_, sel_, nsel_, sel_ws_, s2_);
    else
      qw4::qsa_select(idxqn_, S.idx_pooled, idx_type_, R, max_tokens_, sel_, nsel_, sel_ws_, s2_);
  }
  qw4::FMat qg = qg_;
  if (bulk_)
    qg = bulk_mm16(L.qkv, xq_, reinterpret_cast<float*>(xds_), T, qg_);
  else
    mm(L.qkv, T, qg_);  // q | gate, k, v
  qw4::norm_rope(qg, kQkv, 2 * HD, M::kHeads, HD, L.q_norm, R, M::kEps, qn_, s_);
  qw4::norm_rope(qg.at(kQg), kQkv, HD, M::kKvHeads, HD, L.k_norm, R, M::kEps, kn_, s_);
  qw4::kv_store(kn_, qg.at(kQg + kKv), kQkv, R, S.kc, S.vc, kv_type_, s_);
  join();
  // (no staging while lanes_on_, kvs_prepare: select_all never meets the host pages' staging)
  if (stage_on_) kvs_copy(S, T), R.pt[0] = pt_stage_d_;  // (the selection read the pooled keys: in VRAM)
  if (bulk_) {
    qw4::bulk_attention(qn_, qg, kQkv, S.kc, S.vc, kv_type_, sel_, nsel_, R, attn_q_, attn_qs_, attn_ws_, s_);
    bulk_y_ = bulk_mm16(L.o, attn_q_, attn_qs_, T, y_);
    return;
  }
  qw4::qsa_attention(qn_, qg_, kQkv, S.kc, S.vc, kv_type_, select_all ? nullptr : sel_, select_all ? nullptr : nsel_,
                     R, xq_, xds_, attn_ws_, s_);
  mm(L.o, T, y_);
}

// What later tokens need of an attention layer: the index keys, K and V of a bulk pass's rows, without its output.
void Qwen4Model::bulk_keys(const Layer& L, State& S, const int* pos, int T) {
  const qw4::Rows R = qw4::Rows::one(T, pos, pt_d_, vision_ ? mrope() : qw4::Mrope{});
  gemm_bf16(T, M::kIdxDim, kD, xbf_, L.idx_k, 1.f, nullptr, 0.f, idxk_, s_);
  qw4::idx_store(idxk_, R, S.idx_raw, L.idx_k_norm, M::kEps, S.idx_pooled, idx_type_, s_);
  LinearGg kv = L.qkv;
  int at = kQg;  // (k's first column in the product's output)
  if (!kv.lora) kv.w += gg_tiled_bytes(kv.type, kQg, kD), kv.out = 2 * kKv, at = 0;
  const qw4::FMat o = bulk_mm16(kv, xq_, reinterpret_cast<float*>(xds_), T, qg_);
  qw4::norm_rope(o.at(at), kv.out, M::kHeadDim, M::kKvHeads, M::kHeadDim, L.k_norm, R, M::kEps, kn_, s_);
  qw4::kv_store(kn_, o.at(at + kKv), kv.out, R, S.kc, S.vc, kv_type_, s_);
}

void Qwen4Model::moe(const Layer& L, int T, int layer) {
  constexpr int E = M::kExpertsUsed, I = M::kExpertInter;
  const bool vec = T <= moe_vec_max_ && L.gate_e.type == L.up_e.type;
  const bool sh_lora = L.sh_gu.lora || L.sh_down.lora;  // (then gate | up, silu and down apart, on s_)
  if (vec && !sh_lora) {  // the shared expert on the side stream, as one expert of gg_moe_* (id 0 for every token)
    fork();
    const uint8_t* up = L.sh_gu.w + gg_tiled_bytes(L.sh_gu.type, M::kSharedInter, kD);
    if (T >= 8) {
      gg_expert_gate_up(L.sh_gu.type, T, M::kSharedInter, kD, xq_, xds_, L.sh_gu.w, up, shq_, shds_, s2_);
      gg_expert_down(L.sh_down.type, T, kD, M::kSharedInter, shq_, shds_, L.sh_down.w, sh_, s2_);
    } else {
      gg_moe_gate_up(L.sh_gu.type, T, 1, M::kSharedInter, kD, xq_, xds_, zeros_, L.sh_gu.w, up, shq_, shds_, s2_);
      gg_moe_down(L.sh_down.type, T, kD, M::kSharedInter, shq_, shds_, zeros_, L.sh_down.w, sh_, s2_);
    }
  }
  // router | shared gate
  // (the adaptive placement's counts in the routing kernel; graphs_drop when ex_nram_ turns 0 or not)
  const bool count = ex_cnt_ && ex_nram_ && layer >= 0 && L.etab && T <= moe_vec_max_;
  const int32_t* perm = !ex_perm_d_.empty() && layer >= 0 && layer < M::kLayers ? ex_perm_d_[size_t(layer)] : nullptr;
  uint32_t* counts = count ? ex_cnt_ + size_t(layer) * M::kExperts : nullptr;
  int* now = layer >= 0 ? guess_.now : nullptr;
  if (T <= 64 || lanes_on_) {
    rlog_ld_ = kRouter;
    for (int r0 = 0; r0 < T; r0 += 64) {
      const int n = std::min(64, T - r0);
      qw4::moe_router(x_ + size_t(r0) * kD, L.router, n, eids_ + size_t(r0) * E, ew_ + size_t(r0) * E,
                      rlog_ + size_t(r0) * rlog_ld_ + M::kExperts, rlog_ld_, lin_ws_[0], s_, perm, counts,
                      r0 == 0 ? now : nullptr, layer);
    }
  } else {  // (prefill: x as BF16 on tensor cores)
    if (!bulk_) qw4::to_bf16(x_, kD, T, kD, xbf_, s_);  // (else bulk_pre)
    gemm_bf16(T, kRouterPad, kD, xbf_, L.router, 1.f, nullptr, 0.f, rlog_, s_);
    rlog_ld_ = kRouterPad;
    qw4::moe_route(rlog_, rlog_ld_, T, eids_, ew_, s_, perm, counts, now, layer);
  }
  if (rstat_ && layer >= 0) {
    const int pre = T > moe_vec_max_ ? 1 : 0;
    qw4::moe_count(eids_, T * E, rstat_ + (size_t(pre) * M::kLayers + layer) * M::kExperts,
                   runi_ + (size_t(layer) * (batch_rows_ + 1) + (pre ? 0 : std::min(T, batch_rows_))) * 2, s_);
  }
  if (bulk_) {
    bulk_mm(L.sh_gu, xq_, reinterpret_cast<float*>(xds_), T, shg_);
    int8_t* q = ehq_;
    float* qs = reinterpret_cast<float*>(ehds_);
    qw4::bulk_glu(shg_, T, q, qs, s_);
    bulk_sh_ = bulk_mm16(L.sh_down, q, qs, T, sh_);
  } else if (!vec || sh_lora) {
    mm(L.sh_gu, T, shg_);
    silu_mul_quant_q8_1(shg_, shg_ + M::kSharedInter, 2 * M::kSharedInter, T, M::kSharedInter, ehq_, ehds_, s_);
    mm(L.sh_down, ehq_, ehds_, T, sh_);
  }
  const int A = T * E;
  // (the experts' placement, or null; ex_home_: only while some of the layer's matrices are lent)
  const uint8_t* const* tg = ex_home_ && layer >= 0 && layer < M::kLayers && !ex_ltab_[layer] ? nullptr : L.etab;
  const uint8_t* const* tu = tg ? tg + M::kExperts : nullptr;
  const uint8_t* const* td = tg ? tg + 2 * M::kExperts : nullptr;
  static const bool tile16 = [] {
    const char* e = getenv("QWEN4_MOE_TILE");
    return !(e && *e) || atoi(e) != 0;
  }();
  if (vec && tile16 && L.gate_e.type == GgType::kNVFP4 && L.down_e.type == GgType::kNVFP4) {
    // kNVFP4 experts: FP16 tensor cores, each expert read once for its tokens (gguf_tile.cu)
    if (T == 1 && next_norm_) {
      gg_moe_tile_gate_up(A, E, M::kExperts, I, kD, x_, eids_, nullptr, nullptr, L.gate_e.w, L.up_e.w, ehq_, s_, tg, tu);
      gg_moe_tile_down_sum(kD, I, ehq_, eids_, L.down_e.w, ew_, ym_, s_, td);
      moe_one_out(layer, sh_lora);
      return;
    }
    const bool own = T <= gg_moe_tile_rows16();  // (the kernels group the assignments themselves)
    if (!own)
      qw4::moe_group(eids_, A, E, M::kExperts, gg_moe_tile_rows16(), gg_moe_tiles16(A, M::kExperts), eslot_, emap_,
                     etiles_, s_);
    const int4* tiles = own ? nullptr : etiles_;
    gg_moe_tile_gate_up(A, E, M::kExperts, I, kD, x_, eids_, tiles, emap_, L.gate_e.w, L.up_e.w, ehq_, s_, tg, tu);
    gg_moe_tile_down(A, M::kExperts, kD, I, ehq_, eids_, tiles, L.down_e.w, ey_, s_, td);
    if (!sh_lora) join();
    moe_out(own ? nullptr : eslot_, T, layer);
    return;
  }
  if (vec) {  // few tokens: the experts read on the device
    static const int grp_min = [] {
      if (const char* e = getenv("QWEN4_MOE_GRP_MIN"); e && *e) return atoi(e);
      return 16;
    }();
    if (T >= grp_min) {
      const int tiles = gg_moe_vec_tiles(A, M::kExperts);
      qw4::moe_group(eids_, A, E, M::kExperts, gg_moe_vec_tile_rows(), tiles, eslot_, emap_, etiles_, s_);
      gg_moe_grouped_vec_gate_up(L.gate_e.type, A, M::kExperts, I, kD, xq_, xds_, emap_, etiles_, L.gate_e.w, L.up_e.w,
                                 ehq_, ehds_, s_, tg, tu);
      gg_moe_grouped_vec_down(L.down_e.type, A, M::kExperts, kD, I, ehq_, ehds_, etiles_, L.down_e.w, ey_, s_, td);
      if (!sh_lora) join();
      moe_out(eslot_, T, layer);
      return;
    }
    // (early: down's first weights copied while gate / up runs; eids routed before gate / up's predecessor)
    const bool early = A <= 64;
    gg_moe_gate_up(L.gate_e.type, A, E, I, kD, xq_, xds_, eids_, L.gate_e.w, L.up_e.w, ehq_, ehds_, s_, tg, tu, early);
    // One token: the experts' weighted sum in down (clusters), then the update fused into the next layer's
    // attention hc down when it can be (hc_down_fused with the shared expert), else combine_moe_rms_quant of the sum.
    if (T == 1 && next_norm_) {
      gg_moe_down_sum(L.down_e.type, A, kD, I, ehq_, ehds_, eids_, L.down_e.w, ew_, ym_, s_, td, early);
      moe_one_out(layer, sh_lora);
      return;
    }
    gg_moe_down(L.down_e.type, A, kD, I, ehq_, ehds_, eids_, L.down_e.w, ey_, s_, td, early);
    if (!sh_lora) join();
    moe_out(nullptr, T, layer);
    return;
  }
  // Routed experts, many tokens: the assignments grouped by expert on the device, one grouped GEMM per projection.
  // (Experts in RAM: staged into VRAM ahead, ex_stage_issue.)
  const int sk = ex_stage_on_ && !ex_stage_lent_ && T >= ex_stage_min_ && layer >= 0 && L.etab ? ex_k_[layer] : -1;
  if (sk >= 0) {
    if (ex_staged_ < sk) ex_stage_issue(sk);  // (the chunk's first such layer: not ahead)
    Q27_CUDA(cudaStreamWaitEvent(s_, ev_copied_[sk % 2], 0));
    tg = ex_ptab_[layer], tu = tg + M::kExperts, td = tg + 2 * M::kExperts;
  }
  // kNVFP4 experts in passes of many tokens: NVFP4 activations too, on FP4 tensor cores.
  static const int fp4_env = [] {
    const char* e = getenv("QWEN4_MOE_FP4_MIN");
    return e && *e ? atoi(e) : -1;
  }();
  const int fp4_min = fp4_env >= 0 ? fp4_env : bulk_ ? 65 : 1024;
  if (fp4_min > 0 && T >= fp4_min && L.gate_e.type == GgType::kNVFP4 && L.up_e.type == GgType::kNVFP4 &&
      L.down_e.type == GgType::kNVFP4) {
    // (the rows' codes, block scales and scales in the q8_1 buffers; the down's block scales after the input's)
    const int n = moe_fp4_terms_;
    qw4::moe_group(eids_, A, E, M::kExperts, gg_moe_fp4_tile_rows(n), gg_moe_fp4_tiles(n, A, M::kExperts), eslot_, emap_,
                   etiles_, s_);
    uint8_t *aq = reinterpret_cast<uint8_t*>(exq_), *as = aq + size_t(T) * n * kD / 2;
    uint8_t *hq = reinterpret_cast<uint8_t*>(ehq_), *hs = as + size_t(T) * n * kD / 16;
    float *ag = reinterpret_cast<float*>(exds_), *hg = reinterpret_cast<float*>(ehds_);
    if (bulk_) {  // (the tokens' sums in ey_'s memory)
      float2* part = reinterpret_cast<float2*>(hg);  // [A][4], then a row's scale, a token's step
      float* f = hg + 8 * A;
      esum_ = hg + 9 * A;
      quant_moe_fp4(n, xbf_, kD, T, kD, aq, as, ag, s_);
      gg_moe_fp4_glu(n, A, M::kExperts, I, kD, aq, as, ag, emap_, etiles_, L.gate_e.w, L.up_e.w, hq, hs, part, s_, tg, tu);
      gg_moe_fp4_sum(n, T, E, M::kExperts, kD, hq, hs, part, eids_, eslot_, ew_, emap_, etiles_, L.down_e.w,
                     down_norms(layer, td), f, esum_, reinterpret_cast<int32_t*>(ey_), s_, td);
    } else {
      quant_moe_fp4(n, x_, kD, T, kD, aq, as, ag, s_);
      gg_moe_grouped_fp4(n, A, M::kExperts, I, kD, aq, as, ag, emap_, etiles_, L.gate_e.w, eg_, s_, tg);
      gg_moe_grouped_fp4(n, A, M::kExperts, I, kD, aq, as, ag, emap_, etiles_, L.up_e.w, eu_, s_, tu);
      silu_mul_quant_moe_fp4(n, eg_, eu_, I, A, I, hq, hs, hg, s_);
      gg_moe_grouped_fp4(n, A, M::kExperts, kD, I, hq, hs, hg, nullptr, etiles_, L.down_e.w, ey_, s_, td);
    }
  } else {
    if (bulk_) {
      qw4::bulk_f32(xbf_, int64_t(T) * kD, x_, s_);
      quant_q8_1(x_, kD, T, kD, xq_, xds_, s_);
    }
    const int tiles = gg_moe_tiles(A, M::kExperts);
    qw4::moe_group(eids_, A, E, M::kExperts, gg_moe_tile_rows(), tiles, eslot_, emap_, etiles_, s_);
    qw4::gather_q8_1(xq_, xds_, emap_, A, kD, exq_, exds_, s_);
    gg_moe_grouped(L.gate_e.type, A, M::kExperts, I, kD, exq_, exds_, etiles_, L.gate_e.w, eg_, s_, tg);
    gg_moe_grouped(L.up_e.type, A, M::kExperts, I, kD, exq_, exds_, etiles_, L.up_e.w, eu_, s_, tu);
    silu_mul_quant_q8_1(eg_, eu_, I, A, I, ehq_, ehds_, s_);
    gg_moe_grouped(L.down_e.type, A, M::kExperts, kD, I, ehq_, ehds_, etiles_, L.down_e.w, ey_, s_, td);
  }
  if (sk >= 0) {
    Q27_CUDA(cudaEventRecord(ev_used_[sk % 2], s_));
    if (sk + 1 < int(ex_order_.size()) && !(cut_ && ex_order_[sk + 1] + 1 == M::kLayers)) ex_stage_issue(sk + 1);  // (the next layer's copy beside this one's rest)
    else ex_staged_ = -1;                                         // (the next chunk starts over)
  }
  moe_out(eslot_, T, layer);
}

// The largest row norm of each expert's down matrix (gg_moe_fp4_sum), made when a layer first needs them.
const float* Qwen4Model::down_norms(int layer, const uint8_t* const* td) {
  if (!ex_dnorm_) ex_dnorm_ = dalloc_t<float>(size_t(M::kLayers) * M::kExperts);
  float* norm = ex_dnorm_ + size_t(layer) * M::kExperts;
  if (!ex_dnorm_ok_[layer]) {
    gg_moe_fp4_norms(M::kExperts, kD, M::kExpertInter, layers_[layer].down_e.w, norm, s_, td);
    ex_dnorm_ok_[layer] = true;
  }
  return norm;
}

// One token's update from the experts' weighted sum ym_ and the shared expert.
void Qwen4Model::moe_one_out(int layer, bool sh_lora) {
  if (!sh_lora) join();
  if (moe_quick_out(ym_, nullptr, nullptr, 1, layer)) return;
  const int nx = layer + 1;
  if (layer >= 0 && layer != stop_ && nx < M::kLayers && nx != M::kPleLayer &&
      next_norm_ == layers_[nx].hc_attn_norm && hc_fusable(layers_[nx], true, 1)) {
    hc_pre_fused(layers_[nx], true, ym_, sh_, rlog_ + M::kExperts);
    pre_done_ = true;
    return;
  }
  qw4::combine_moe_rms_quant(h_, ym_, nullptr, nullptr, sh_, rlog_ + M::kExperts, rlog_ld_, lo_, M::kHcDownPad, 1,
                             next_norm_, M::kEps, rinv_, xq_, xds_, s_);
}

void Qwen4Model::moe_out(const int32_t* slot, int T, int layer) {
  if (bulk_ && esum_) {
    qw4::bulk_combine_moe_sum(bulk_h_, reinterpret_cast<const int32_t*>(ey_), esum_, bulk_sh_, rlog_ + M::kExperts,
                              rlog_ld_, lo_, M::kHcDownPad, T, next_norm_, M::kEps, rinv_, xq_,
                              reinterpret_cast<float*>(xds_), s_);
    esum_ = nullptr;
    return;
  }
  if (bulk_) {
    qw4::bulk_combine_moe(bulk_h_, ey_, slot, ew_, bulk_sh_, rlog_ + M::kExperts, rlog_ld_, lo_, M::kHcDownPad, T,
                          next_norm_, M::kEps, rinv_, xq_, reinterpret_cast<float*>(xds_), s_);
    return;
  }
  if (moe_quick_out(ey_, slot, ew_, T, layer)) return;
  if (next_norm_)
    qw4::combine_moe_rms_quant(h_, ey_, slot, ew_, sh_, rlog_ + M::kExperts, rlog_ld_, lo_, M::kHcDownPad, T,
                               next_norm_, M::kEps, rinv_, xq_, xds_, s_);
  else
    qw4::hc_combine_moe(h_, ey_, slot, ew_, sh_, rlog_ + M::kExperts, rlog_ld_, lo_, M::kHcDownPad, T, s_);
}

void Qwen4Model::forward(const int32_t* ids, int T, Out out) {
  Q27_CHECK(T >= 1 && T <= chunk_, "forward: 1..prefill_chunk tokens");
  drop_pending();
  if (pos_ + T > max_tokens_) throw KvFull("qwen4: the sequence would exceed max_tokens");
  ensure_pages(pos_ + T);
  kvs_prepare(T);
  if (mtp_) mtp_flush(ids[0] >= M::kVocab && !mm_spans_.empty() ? kImagePad : ids[0]);
  out_ = out, out_row_ = T - 1;
  snap_ = snap_row(T);
  mm_chunk_ = upload_ids(ids, T);  // (ids_d_; image rows: the image pad, their table rows in mm_ids_d_)
  run(T);
  mm_chunk_ = false, stage_on_ = false;
  if (mtp_ && stop_ < 0) {  // the chunk's rows wait for the MTP (their last token: the next call's first)
    Q27_CUDA(cudaMemcpyAsync(mtp_hin_, h_, size_t(T) * kHD * 4, cudaMemcpyDeviceToDevice, s_));
    if (T > 1) Q27_CUDA(cudaMemcpyAsync(mtp_tok_d_, ids_d_ + 1, size_t(T - 1) * 4, cudaMemcpyDeviceToDevice, s_));
    mtp_cell_ = pos_, mtp_rows_ = T;
  }
  if (snap_) {
    snap_save(ids, T);
    snap_ = 0;
  } else if (dflash_ && stop_ < 0) {
    const int n = std::min(T, int(DF::kWindow));
    df_ctx(n, std::min(T, df_rows_) - n);
  }
  if (stop_ < 0) hist_.insert(hist_.end(), ids, ids + T);
  pos_ += T;
}

void Qwen4Model::run(int T) {
  if (part_ != 2) {
    qw4::gg_rows(embed_type_, embed_, embed_row_bytes_, ids_d_, T, kD, x_, s_);
    if (mm_chunk_) qw4::mm_rows(mm_, mm_ids_d_, T, M::kVocab, kD, x_, s_);
    qw4::hc_repeat(x_, T, h_, s_);
    ple_fetch(layers_[M::kPleLayer], T);
  }
  auto next_attn = [](int i) {
    while (i < M::kLayers && !M::is_attn(i)) i++;
    return i;
  };
  if (stage_on_ && next_attn(0) < M::kLayers) kvs_prefetch(st_[next_attn(0)]);
  // The residual updates are fused with the next read's RMSNorm (combine_*rms_quant) except before the PLE layer.
  bool normed = false;
  const bool bulk = bulk_min_ > 0 && T >= bulk_min_ && !lanes_on_ && !spec_ && stop_ < 0;
  int r0 = 0;  // the first row of the output (bulk: only the last rows, unless every row's is wanted)
  // A bulk pass's last layer: every row's keys and values, the rest only for the row whose logits follow (the MTP
  // needs every row).
  static_assert(M::is_attn(M::kLayers - 1));
  cut_ = bulk && out_ != Out::kAll && !mtp_;
  const int rows = T;
  static_assert(M::kPleLayer == 1);  // (the front: the layers before the n-gram rows' addition)
  for (int i = part_ == 2 ? M::kPleLayer : 0; i < M::kLayers; i++) {
    const Layer& L = layers_[i];
    if (i == M::kPleLayer && part_ == 1) {
      Q27_CUDA(cudaEventRecord(ev_pjoin_, sp_));  // (ple_fetch)
      Q27_CUDA(cudaStreamWaitEvent(s_, ev_pjoin_, 0));
      return guess_join();
    }
    if (i == M::kPleLayer) ple(L, T);
    if (bulk && i >= M::kPleLayer) {  // (the first layers, up to the n-gram rows' addition, in fp32)
      int8_t* q = xq_;
      float* qs = reinterpret_cast<float*>(xds_);
      bulk_ = true;
      if (i == M::kPleLayer) {
        bulk_h_ = reinterpret_cast<bf16*>(gate8_);  // (free from here to the output mixer)
        qw4::bulk_read(h_, bulk_h_, T, L.hc_attn_norm, M::kEps, rinv_, q, qs, s_);
      }
      bulk_pre(L, true, T);
      if (dflash_ && df_tap_[i] >= 0) {
        const int n = std::min(T, df_rows_);
        qw4::bulk_f32(xbf_ + size_t(T - n) * kD, int64_t(n) * kD, x_ + size_t(T - n) * kD, s_);
        df_tap(i, T);
      }
      if (!cut_ || i + 1 < M::kLayers) {
        if (M::is_attn(i)) {
          qsa(L, st_[i], pos_d_, T);
          if (stage_on_ && next_attn(i + 1) < M::kLayers) kvs_prefetch(st_[next_attn(i + 1)]);
        } else {
          gdn(i, T);
        }
        qw4::bulk_combine(bulk_h_, bulk_y_, lo_, M::kHcDownPad, T, L.hc_ffn_norm, M::kEps, rinv_, q, qs, s_);
        bulk_pre(L, false, T);
        next_norm_ = i + 1 < M::kLayers ? layers_[i + 1].hc_attn_norm : out_norm_;
        moe(L, T, i);
        bulk_ = false;
        if (i + 1 == M::kLayers) {
          // (the rows of h whose MTP cells or logits follow; the mixer in gate8_, bulk_h_'s memory, after it)
          r0 = out_ == Out::kAll ? 0 : std::max(0, T - 32);
          const int h0 = mtp_ ? 0 : r0;
          qw4::bulk_f32(bulk_h_ + size_t(h0) * kHD, int64_t(T - h0) * kHD, h_ + size_t(h0) * kHD, s_);
          qw4::rms_quant(h_ + size_t(r0) * kHD, kD, (T - r0) * M::kHc, out_norm_, M::kHc, M::kEps, rinv_, xq_, xds_, s_);
        }
        continue;
      }
      bulk_keys(L, st_[i], pos_d_, T);
      bulk_ = false;
      if (out_ == Out::kNone && !stage_on_) break;
      // The last row from here on as a step of one token (its own key and value written once more).
      qw4::bulk_f32(bulk_h_ + size_t(T - 1) * kHD, kHD, h_, s_);
      Q27_CUDA(cudaMemcpyAsync(pos_last_d_, pos_d_, sizeof(int), cudaMemcpyDeviceToDevice, s_));
      qw4::add_pos(pos_last_d_, T - 1, s_);
      T = 1, out_row_ = 0, normed = false;
    }
    if (!pre_done_) {
      if (!normed && hc_quick(L.hc_attn_down, L.hc_attn_up, T)) hc_quick_read(L.hc_attn_down, L.hc_attn_up, L.hc_attn_norm, T, {}, i);
      else hc_pre(L, true, T, normed);
    }
    pre_done_ = false;
    if (dflash_ && stop_ < 0 && df_tap_[i] >= 0 && T == rows) df_tap(i, T);
    if (M::is_attn(i)) {
      qsa(L, st_[i], T == rows ? pos_d_ : pos_last_d_, T);
      if (stage_on_ && next_attn(i + 1) < M::kLayers) kvs_prefetch(st_[next_attn(i + 1)]);
    } else {
      gdn(i, T);
    }
    if (hc_quick(L.hc_ffn_down, L.hc_ffn_up, T)) {
      qw4::HcRead r;
      r.mode = qw4::HcRead::kDense, r.y = y_;
      hc_quick_read(L.hc_ffn_down, L.hc_ffn_up, L.hc_ffn_norm, T, r);
    } else if (hc_fusable(L, false, T)) {  // (the dense residual update fused into hc down; the MoE's stays apart)
      hc_pre_fused(L, false, y_);
    } else {
      qw4::combine_rms_quant(h_, y_, lo_, M::kHcDownPad, T, L.hc_ffn_norm, M::kEps, rinv_, xq_, xds_, s_);
      hc_pre(L, false, T, true);
    }
    next_norm_ = i + 1 == M::kPleLayer ? nullptr : i + 1 < M::kLayers ? layers_[i + 1].hc_attn_norm : out_norm_;
    moe(L, T, i);  // (combined into h_, and rms_quant with next_norm_)
    normed = next_norm_ != nullptr;
    if (i == stop_) {
      if (i < M::kPleLayer) {
        Q27_CUDA(cudaEventRecord(ev_pjoin_, sp_));
        Q27_CUDA(cudaStreamWaitEvent(s_, ev_pjoin_, 0));
      }
      guess_join();
      qw4::add_pos(pos_d_, T, s_);
      return;
    }
  }
  // Output mixer (no inject): x_ = the lm_head's input. (rms_quant with out_norm_: in the last combine)
  const int R = T - r0;
  if (!pre_done_ && !(cut_ && T == rows)) {
    mm(out_down_, R, lo_);  // (rows kHcRank apart: out_down_ has 256 outputs)
    qw4::act_quant(lo_, M::kHcRank, R, xq_, xds_, s_);
    mm(out_up_, R, gate8_);
    qw4::mix_quant(h_ + size_t(r0) * kHD, rinv_, out_norm_, gate8_, R, x_ + size_t(r0) * kD, xq_ + size_t(r0) * kD,
                   xds_ + size_t(r0) * kD / 32, s_);
  }
  pre_done_ = false;
  guess_join();
  if (lanes_on_) {
    qw4::AddPosLanes ap{};
    if (vdesc_d_) {
      ap.n = int(lanes_.size());
      ap.dev = &vdesc_d_->add_pos;
    } else {
      each_lane([&](int z, int, int k) {
        ap.n = z + 1;
        ap.k[z] = k;
        ap.pos[z] = pos_d_;
      });
    }
    qw4::add_pos_lanes(ap, s_);
  } else
    qw4::add_pos(pos_d_, rows, s_);
}

}  // namespace q27
