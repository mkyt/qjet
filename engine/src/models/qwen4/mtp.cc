// The MTP block of Qwen4 as a drafter (the GGUF mtp-*.gguf or the release's).
#include "model.h"

#include <algorithm>
#include <cstring>
#include <filesystem>

#include "dims.h"
#include "fs.h"
#include "gguf_file.h"
#include "memory.h"
#include "release.h"
#include "safetensors.h"

namespace q27 {

// The MTP GGUF (unsloth's mtp-*.gguf: the nextn block blk.<kLayers>; its token_embd / output are not used, the main
// model's are).
void Qwen4Model::load_mtp(const std::string& path) {
  namespace fs = std::filesystem;
  std::string file = path;
  const bool release = qw4::is_release(path);
  if (!release && fs::is_directory(fs_path(path))) {
    std::vector<std::string> found;
    for (const auto& e : fs::directory_iterator(fs_path(path))) {
      const std::string n = e.path().filename().string();
      if (is_gguf(n) && n.find("mtp") != std::string::npos)
        found.push_back(e.path().string());
    }
    Q27_CHECK(found.size() == 1, path + ": expected one GGUF file named *mtp*.gguf");
    file = found[0];
  }
  const std::unique_ptr<SafeTensors> fp = release ? qw4::open_release(path, true) : std::make_unique<SafeTensors>(file);
  const SafeTensors& f = *fp;
  const std::string b = "blk." + std::to_string(M::kLayers) + ".";
  Q27_CHECK(release || f.has(b + "nextn.eh_proj.weight"), file + ": no MTP block " + b + "nextn.*");
  load_layer(f, M::kLayers, mtp_l_);
  mtp_enorm_ = load_f32(f, b + "nextn.enorm.weight", kD);
  mtp_hnorm_ = load_f32(f, b + "nextn.hnorm.weight", kHD);
  mtp_head_norm_ = load_f32(f, b + "nextn.hc_head_norm.weight", kHD);
  load_linear(f, b + "nextn.hc_head_down.weight", mtp_head_down_);
  load_linear(f, b + "nextn.hc_head_up.weight", mtp_head_up_);
  Q27_CHECK(mtp_head_down_.out == M::kHcRank && mtp_head_up_.out == kHD, "MTP head: unexpected shapes");
  if (release) {
    load_linear(f, b + "nextn.eh_embedding.weight", mtp_we_);
    load_linear(f, b + "nextn.eh_hidden.weight", mtp_wh_);
  } else {  // eh_proj [2048][4096] -> its column halves (the GGUF blocks of 32 do not straddle them)
    const std::string n = b + "nextn.eh_proj.weight";
    const TensorInfo& info = f.info(n);
    Q27_CHECK(info.ggml >= 0 && gg_supported(info.ggml) && info.shape.size() == 2 && info.shape[0] == kD &&
                  info.shape[1] == 2 * kD,
              n + ": expected a GGUF block type [2048][4096]");
    const int64_t rb = info.row_bytes, hb = rb / 2;
    Q27_CHECK(hb * 2 == rb, n + ": rows not splittable");
    std::vector<uint8_t> all(size_t(info.nbytes)), e(size_t(kD * hb)), h(size_t(kD * hb));
    f.read(n, all.data());
    for (int r = 0; r < kD; r++) {
      memcpy(e.data() + r * hb, all.data() + r * rb, size_t(hb));
      memcpy(h.data() + r * hb, all.data() + r * rb + hb, size_t(hb));
    }
    tile_host(e.data(), kD, kD, hb, GgType(info.ggml), mtp_we_);
    tile_host(h.data(), kD, kD, hb, GgType(info.ggml), mtp_wh_);
  }
  f.drop_cache_all();
  mtp_ = true;
  log("qwen4: MTP block loaded from %s", file.c_str());
}

void Qwen4Model::mtp_run(const float* hin, const int32_t* ids, int T, int row, const qw4::Rows* batch) {
  // input: h[t][s] = We enorm(embed(ids[t])) + Wh hnorm(hin[t])_s (hnorm: one RMS over the 4 streams)
  qw4::gg_rows(embed_type_, embed_, embed_row_bytes_, ids, T, kD, x_, s_);
  qw4::rms_rows(x_, kD, T, kD, mtp_enorm_, 1, M::kEps, pemb_, s_);
  quant(pemb_, kD, T, kD);
  mm(mtp_we_, T, y_);
  qw4::rms_rows(hin, kHD, T, kHD, mtp_hnorm_, 1, M::kEps, xn_, s_);
  quant(xn_, kD, T * M::kHc, kD);
  mm(mtp_wh_, T * M::kHc, h_);
  qw4::hc_add(h_, y_, T, s_);
  hc_pre(mtp_l_, true, T, false);
  qsa(mtp_l_, mtp_st_, mtp_pos_d_, T, batch);
  qw4::combine_rms_quant(h_, y_, lo_, M::kHcDownPad, T, mtp_l_.hc_ffn_norm, M::kEps, rinv_, xq_, xds_, s_);
  hc_pre(mtp_l_, false, T, true);
  next_norm_ = row >= 0 ? mtp_head_norm_ : nullptr;
  moe(mtp_l_, T);
  if (row < 0) return;
  if (!batch)
    Q27_CUDA(cudaMemcpyAsync(mtp_hprev_, h_ + size_t(row) * kHD, kHD * 4, cudaMemcpyDeviceToDevice, s_));
  // the head mixer (rms_quant with the head norm: in moe's combine), the lm_head of the row, its top-1
  mm(mtp_head_down_, T, lo_);
  qw4::act_quant(lo_, M::kHcRank, T, xq_, xds_, s_);
  mm(mtp_head_up_, T, gate8_);
  qw4::mix_quant(h_, rinv_, mtp_head_norm_, gate8_, T, x_, xq_, xds_, s_);
  const LinearGg head = dv_head();
  if (batch) {
    // The MoE scratch is free. Compact only the final real row of each
    // lane for the vocabulary projection and advance its private position.
    const int n = batch->n;
    qw4::mtp_pick(mtp_meta_d_, n, batch->kmax(), mtp_pos_d_, h_, xq_, xds_, mtp_hprev_, exq_, exds_, s_);
    mm(head, exq_, exds_, n, logits_);
    qw4::argmax_rows(logits_, n, head.out, top_i_, lin_ws_[0], s_);
    if (dv_lead()) qw4::window_ids(top_i_, n, kDvLead, s_);
    return;
  }
  mm(head, xq_ + size_t(row) * kD, xds_ + size_t(row) * kD / 32, 1, logits_);
  qw4::top1_logsoftmax(logits_, head.out, top_i_, top_l_, attn_ws_, s_);
  if (dv_lead()) qw4::window_ids(top_i_, 1, kDvLead, s_);
}

void Qwen4Model::mtp_flush(int32_t next) {
  if (!mtp_rows_) return;
  const int T = mtp_rows_;
  mtp_rows_ = 0;
  Q27_CUDA(cudaMemcpyAsync(mtp_tok_d_ + T - 1, &next, 4, cudaMemcpyHostToDevice, s_));
  Q27_CUDA(cudaMemcpyAsync(mtp_pos_d_, &mtp_cell_, 4, cudaMemcpyHostToDevice, s_));
  mtp_run(mtp_hin_, mtp_tok_d_, T, -1);
  Q27_CUDA(cudaStreamSynchronize(s_));  // (pageable sources)
}

// The kept rows (tokens from mtp_tok_d_, the last one and the first cell from h_io_), then D - 1 chain steps.
void Qwen4Model::mtp_draft_body(int T, int D) {
  Q27_CUDA(cudaMemcpyAsync(mtp_tok_d_ + T - 1, h_io_, 4, cudaMemcpyHostToDevice, s_));
  Q27_CUDA(cudaMemcpyAsync(mtp_pos_d_, io_pos(), 4, cudaMemcpyHostToDevice, s_));
  mtp_run(mtp_hin_, mtp_tok_d_, T, T - 1);
  for (int j = 0; j < D; j++) {
    Q27_CUDA(cudaMemcpyAsync(mtp_out_d_ + j, top_i_, 4, cudaMemcpyDeviceToDevice, s_));
    if (j + 1 == D) break;
    Q27_CUDA(cudaMemcpyAsync(mtp_chain_d_, top_i_, 4, cudaMemcpyDeviceToDevice, s_));
    qw4::add_pos(mtp_pos_d_, j == 0 ? T : 1, s_);
    mtp_run(mtp_hprev_, mtp_chain_d_, 1, 0);
  }
}

void Qwen4Model::mtp_trim() {
  if (!mtp_ || mtp_rows_ <= kSpecMax) return;
  const int T = mtp_rows_;
  int32_t last_tok = 0;  // (the token of row T - 2 is the one after it: kept already)
  Q27_CUDA(cudaMemcpyAsync(&last_tok, mtp_tok_d_ + T - 2, 4, cudaMemcpyDeviceToHost, s_));
  Q27_CUDA(cudaStreamSynchronize(s_));
  mtp_rows_ = T - 1;
  mtp_flush(last_tok);
  Q27_CUDA(cudaMemcpyAsync(mtp_hin_, mtp_hin_ + size_t(T - 1) * kHD, kHD * 4, cudaMemcpyDeviceToDevice, s_));
  mtp_cell_ += T - 1, mtp_rows_ = 1;
}

int Qwen4Model::mtp_draft_launch(int32_t next, int D) {
  Q27_CHECK(mtp_, "mtp_draft: no MTP block loaded");
  Q27_CHECK(D >= 1 && D <= kSpecMax, "mtp_draft: D 1..kSpecMax");
  Q27_CHECK(next >= 0 && next < M::kVocab, "mtp_draft: token id out of range");
  Q27_CHECK(mtp_rows_ > 0, "mtp_draft: no rows kept (a prompt or a committed verify block first)");
  drop_pending();
  mtp_trim();  // (a prompt chunk: all but its last row now, the last one in the graph)
  const int T = mtp_draft_rows_ = mtp_rows_;
  D = std::min(D, max_tokens_ - (mtp_cell_ + T));
  Q27_CHECK(D >= 1, "mtp_draft: no room for drafts within max_tokens");
  ensure_pages(mtp_cell_ + T + D);
  h_io_[0] = next;
  *io_pos() = mtp_cell_;
  dv_full_ = dv_wants_full();
  graph_run(mgraphs_, (T * 64 + D) * 2 + dv_full_, [&] { mtp_draft_body(T, D); });
  mtp_rows_ = 0;
  return D;
}

void Qwen4Model::mtp_draft(int32_t next, int D, int32_t* drafts) {
  D = mtp_draft_launch(next, D);
  Q27_CUDA(cudaMemcpyAsync(io_ti(), mtp_out_d_, size_t(D) * 4, cudaMemcpyDeviceToHost, s_));
  Q27_CUDA(cudaStreamSynchronize(s_));
  memcpy(drafts, io_ti(), size_t(D) * 4);
}

}  // namespace q27
