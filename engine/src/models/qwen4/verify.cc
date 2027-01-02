// A speculative verify of Qwen4 and the commit of the tokens it accepted (the steps around them: spec.cc, lanes.cc).
#include "model.h"

#include <algorithm>
#include <cstring>

#include "dims.h"
#include "kernels.h"
#include "memory.h"
#include "spec.h"

namespace q27 {

void Qwen4Model::drop_pending() {
  flush_conv_commit();
  flush_ssm_commit();
  lanes_drafted_ = false;  // (any other call drops the lanes spec_draft_lanes drafted)
  chained_ = false;  // (a draft launched ahead of its step: only the K / V ring past the sequence was written)
  front_ = false;    // (and its verify's front: only the spare copy of layer 0's states)
  if (!pending_) return;
  if (spec_k_ && smp_dev() && penalized())  // (its counted tokens: the step runs again as it would have)
    count_out(counts_d_, reinterpret_cast<const SpecOut*>(spec_out_d_), -1, s_);
  // (an MTP-drafted step: its kept rows back, so the step drafts again as it would have; the draft rewrites the same
  // MTP cells. Without them the next step would run undrafted: the same tokens greedy, other ones sampled.)
  if (spec_k_ && spec_src_ == kMtp) mtp_rows_ = mtp_draft_rows_;
  pending_ = 0, spec_k_ = 0;  // (a spec step launched ahead goes with it)
  Q27_CUDA(cudaMemcpyAsync(pos_d_, &pos_, sizeof(int), cudaMemcpyHostToDevice, s_));
  Q27_CUDA(cudaStreamSynchronize(s_));  // (pos_ is pageable: copied before the call returns)
}

// The k tokens from h_io_ through the forward with spec_ (the states into copy 1 - par_), the lm_head over the k
// rows and their top-k into top_i_ / top_l_.
void Qwen4Model::verify_body(int k, int topk, int src, int sk) {
  if (part_ == 2) {  // (the front's ids)
  } else if (src == 0) {
    Q27_CUDA(cudaMemcpyAsync(ids_d_, h_io_, size_t(k) * 4, cudaMemcpyHostToDevice, s_));
  } else {
    Q27_CUDA(cudaMemcpyAsync(ids_d_, h_io_, 4, cudaMemcpyHostToDevice, s_));
    const int nd = k - 1 - verify_ext_;  // (the drafts, then a lookup extension's rows from the host)
    if (nd > 0)
      Q27_CUDA(cudaMemcpyAsync(ids_d_ + 1, src == 1 ? mtp_out_d_ : df_out_, size_t(nd) * 4,
                               cudaMemcpyDeviceToDevice, s_));
    if (verify_ext_)
      Q27_CUDA(cudaMemcpyAsync(ids_d_ + 1 + nd, h_io_ + 1 + nd, size_t(verify_ext_) * 4, cudaMemcpyHostToDevice, s_));
  }
  spec_ = true;
  const int mv = moe_vec_max_;
  moe_vec_max_ = std::max(mv, k);  // (more than kMoeVecMax rows: still gg_moe_*)
  run(k);  // (leaves x_ in xq_ as q8_1)
  moe_vec_max_ = mv;
  spec_ = false;
  if (mtp_) Q27_CUDA(cudaMemcpyAsync(mtp_hv_, h_, size_t(k) * kHD * 4, cudaMemcpyDeviceToDevice, s_));
  if (sk == kNoHead) return;
  mm(lm_head_, k, logits_);
  if (sk == kNoTop) return;  // (the sampler's kernels follow: sample_launch)
  if (sk > 0)
    topk_rows(logits_, k, M::kVocab, sk, top_l_, top_i_, s_);
  else if (topk == 1)  // (each row as a greedy decode step's top-1: logsoftmax_topk's one CTA per row took ~116 us)
    qw4::top1_logsoftmax_rows(logits_, k, M::kVocab, top_i_, top_l_, 1, attn_ws_, s_);
  else
    logsoftmax_topk(logits_, k, M::kVocab, topk, top_i_, top_l_, s_);
}

// ids: the k tokens (src 0), or null with the first token in h_io_[0] and the drafts on the device (src 1 / 2).
void Qwen4Model::verify_launch(const int32_t* ids, int k, int topk, int src, int sk, int ext) {
  Q27_CHECK(k >= 1 && k <= kSpecMax && k <= chunk_, "verify: 1..kSpecMax tokens (and at most prefill_chunk)");
  Q27_CHECK(topk >= 1 && topk <= 64, "verify: topk 1..64");
  const bool front = front_ && src == kDFlash && ext == 0 && k <= DF::kBlock;
  drop_pending();
  if (pos_ + k > max_tokens_) throw KvFull("qwen4: the sequence would exceed max_tokens");
  ensure_pages(pos_ + k);
  if (src == 0) {
    for (int t = 0; t < k; t++) Q27_CHECK(ids[t] >= 0 && ids[t] < M::kVocab, "verify: token id out of range");
    if (mtp_) mtp_flush(ids[0]);
    memcpy(h_io_, ids, size_t(k) * 4);
  } else if (mtp_) {
    mtp_flush(h_io_[0]);  // (none kept when the MTP drafted this block or spec steps use DFlash 2)
  }
  Q27_CHECK(ext >= 0 && ext < k && (ext == 0 || src != 0), "verify: ext rows after the drafts (src 1 / 2)");
  verify_ext_ = ext;
  part_ = front ? 2 : 0;
  graph_run(vgraphs_,
            (((((int64_t(ext) * (kSpecMax + 1) + sk) * (kSpecMax + 1) + k) * 65 + topk) * 3 + src) * 2 + par_) * 2 + front,
            [&] { verify_body(k, topk, src, sk); });
  part_ = 0, verify_ext_ = 0;
  front_long_ = front && k < DF::kBlock;
  pend_src_ = src;
  if (!sk) {
    Q27_CUDA(cudaMemcpyAsync(io_ti(), top_i_, size_t(k) * topk * 4, cudaMemcpyDeviceToHost, s_));
    Q27_CUDA(cudaMemcpyAsync(io_tl(), top_l_, size_t(k) * topk * 4, cudaMemcpyDeviceToHost, s_));
  }
  pending_ = k;  // (pos_d_ is pos_ + k now)
}

void Qwen4Model::verify(const int32_t* ids, int k, int topk, int32_t* out_ids, float* out_logp) {
  verify_launch(ids, k, topk, 0);
  Q27_CUDA(cudaStreamSynchronize(s_));
  memcpy(out_ids, io_ti(), size_t(k) * topk * 4);
  memcpy(out_logp, io_tl(), size_t(k) * topk * 4);
}

// Copy 1 - par_ <- copy par_ after the first n verified tokens (their kept GDN inputs, conv inputs, PLE ids and
// normed rows); the position from io_cpos().
void Qwen4Model::commit_body(int n, bool pos) {
  const int c = par_;
  const int GL = M::kGdnLayers, V = vrows_;
  if (pos)
    Q27_CUDA(cudaMemcpyAsync(pos_d_, io_cpos(), sizeof(int), cudaMemcpyHostToDevice, s_));
  qw4::gdn_conv_commit(vraw_, V, n, conv_all_[c], conv_all_[1 - c], GL, s_);
  qw4::gdn_recurrent_to(nullptr, vk_[0], vv_[0], vg_[0], vb_[0], n, V, ssm_all_[c], ssm_all_[1 - c],
                        int64_t(kSsmSt), GL, nullptr, ssm_type_, s_, pos ? 0 : device_sms());  // (beside a draft: few blocks)
  qw4::ple_commit(ids_d_, n, ple_prev_[c], ple_prev_[1 - c], pkey_, ple_hist_[c], ple_hist_[1 - c], s_);
}

// A verify whose front had more rows: all its k tokens kept, so only layer 0's states and the last ids are committed.
void Qwen4Model::front_commit_body(int n) {
  const int c = par_;
  qw4::gdn_conv_commit(vraw_, vrows_, n, conv_all_[c], conv_all_[1 - c], M::kPleLayer, s_);
  qw4::gdn_recurrent_to(nullptr, vk_[0], vv_[0], vg_[0], vb_[0], n, vrows_, ssm_all_[c], ssm_all_[1 - c],
                        int64_t(kSsmSt), M::kPleLayer, nullptr, ssm_type_, s_, device_sms());
  qw4::ple_commit(ids_d_, n, ple_prev_[c], ple_prev_[1 - c], pkey_, ple_hist_[c], ple_hist_[1 - c], s_);
}

void Qwen4Model::front_launch() {
  // (chained: smp_dev, DFlash 2 only, room for the block; experts in host RAM count their rows by the step)
  // An extended step has more rows than the front: none where one is likely (conf_depth).
  if (!front_on_ || ex_nram_ || (look_.n > DF::kDraft && (ext_prev_ > 0 || (ext_reach_ && look_.m >= kExtStartMatch)))) return;
  graph_run(vgraphs_, -1 - par_, [&] {
    Q27_CUDA(cudaMemcpyAsync(ids_d_, df_ids_, 4, cudaMemcpyDeviceToDevice, s_));
    Q27_CUDA(cudaMemcpyAsync(ids_d_ + 1, df_out_, DF::kDraft * 4, cudaMemcpyDeviceToDevice, s_));
    const int mv = moe_vec_max_;
    spec_ = true, part_ = 1, moe_vec_max_ = std::max(mv, int(DF::kBlock));
    run(DF::kBlock);
    spec_ = false, part_ = 0, moe_vec_max_ = mv;
  });
  front_ = true;
}

void Qwen4Model::commit(int n, bool ahead) {
  Q27_CHECK(pending_ > 0 && n >= 0 && n <= pending_, "commit: n 0..k of the last verify");
  const int k = pending_;
  if (n == 0) {
    drop_pending();
    return;
  }
  pending_ = 0;
  // (the block's tokens: h_io_[0], then h_io_ (src 0) or the drafts copied to io_drafts() (a spec step's))
  hist_.push_back(h_io_[0]);
  const int32_t* rest = pend_src_ == 0 ? h_io_ + 1 : io_drafts();
  hist_.insert(hist_.end(), rest, rest + n - 1);
  if (ahead) {  // (chain_launch: the position and the drafter's rows are in, the next draft runs)
    if (n < k) {
      graph_run(cgraphs_, (int64_t(1) << 20) + n * 2 + par_, [&] { commit_body(n, false); }, s2_);
    } else if (front_long_) {
      graph_run(cgraphs_, (int64_t(1) << 21) + n * 2 + par_, [&] { front_commit_body(n); }, s2_);
    }
    if (n < k || front_long_) {
      Q27_CUDA(cudaEventRecord(ev_chain_, s2_));
      Q27_CUDA(cudaStreamWaitEvent(s_, ev_chain_));
    }
    par_ ^= 1;
    pos_ += n;
    return;
  }
  if (n < k) {
    *io_cpos() = pos_ + n;
    graph_run(cgraphs_, n * 2 + par_, [&] { commit_body(n); });
  } else if (front_long_) {
    graph_run(cgraphs_, (int64_t(1) << 21) + n * 2 + par_, [&] { front_commit_body(n); });
  }
  // (n == k: copy 1 - par_ already holds the states after the k tokens, pos_d_ is pos_ + k)
  if (dflash_) graph_run(dgraphs_, n, [&] { df_ctx(n); });
  if (mtp_ && mtp_keep_) {  // the n rows wait for mtp_draft (tokens: the verified ones after them, then the next)
    Q27_CUDA(cudaMemcpyAsync(mtp_hin_, mtp_hv_, size_t(n) * kHD * 4, cudaMemcpyDeviceToDevice, s_));
    if (n > 1) Q27_CUDA(cudaMemcpyAsync(mtp_tok_d_, ids_d_ + 1, size_t(n - 1) * 4, cudaMemcpyDeviceToDevice, s_));
    mtp_cell_ = pos_, mtp_rows_ = n;
  }
  par_ ^= 1;
  pos_ += n;
}

}  // namespace q27
