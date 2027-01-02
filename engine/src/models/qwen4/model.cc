// The Qwen4-35B-A3B runner (model.h): construction, the calls that run a prompt or a token, CUDA graphs.
#include "model.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <filesystem>

#include "dims.h"
#include "fs.h"
#include "gguf_file.h"
#include "memory.h"
#include "release.h"

namespace q27 {

namespace {

// The model GGUF in a path (a file, or the first file of a split model in a directory).
std::string model_file(const std::string& path) {
  namespace fs = std::filesystem;
  const fs::path p = fs_path(path);
  if (!fs::is_directory(p) || qw4::is_release(path)) return path;
  std::vector<std::string> found;
  for (const auto& e : fs::directory_iterator(p)) {
    const std::string n = e.path().filename().string();
    if (is_gguf(n) && n.find("-00001-of-") != std::string::npos)
      found.push_back(e.path().string());
  }
  Q27_CHECK(found.size() == 1, path + ": expected one GGUF file named *-00001-of-*.gguf");
  return found[0];
}

std::string table_file(const std::string& model) {
  std::string t = env_path("QWEN4_PLE_TABLE");
  if (!t.empty()) return t;
  Q27_CHECK(!qw4::is_release(model), model + ": the safetensors release needs QWEN4_PLE_TABLE, a GGUF file with the "
                                             "n-gram table");
  const size_t at = model.rfind("-00001-of-00002");
  if (at == std::string::npos) return model;  // (one file with the table in it: load_table checks)
  t = model;
  t.replace(at, 15, "-00002-of-00002");
  return t;
}

}  // namespace

Qwen4Model::Qwen4Model(const std::string& gguf, int max_tokens, int prefill_chunk, const std::string& drafts,
                       KvType kv)
    : max_tokens_(max_tokens), chunk_(prefill_chunk) {
  kv_type_ = kv;
  if (const char* e = getenv("QWEN4_IDX_DTYPE"); e && *e) {
    const std::string v = e;
    Q27_CHECK(v == "fp32" || v == "bf16" || v == "fp8", "QWEN4_IDX_DTYPE: fp32, bf16 or fp8");
    idx_type_ = v == "fp32" ? qw4::IdxType::F32 : v == "bf16" ? qw4::IdxType::BF16 : qw4::IdxType::FP8;
  }
  if (const char* e = getenv("QWEN4_SSM_DTYPE"); e && *e) {
    const std::string v = e;
    Q27_CHECK(v == "fp32" || v == "fp16" || v == "bf16", "QWEN4_SSM_DTYPE: fp32, fp16 or bf16");
    ssm_type_ = v == "fp16" ? qw4::SsmType::kF16 : v == "bf16" ? qw4::SsmType::kBf16 : qw4::SsmType::kF32;
    if (ssm_type_ != qw4::SsmType::kF32) log("qwen4: GDN SSM state dtype %s", v.c_str());
  }
  Q27_CHECK(max_tokens_ >= 16 && chunk_ >= 1 && chunk_ <= 8192, "max_tokens >= 16, prefill_chunk 1..8192");
  max_tokens_ = (max_tokens_ + 63) / 64 * 64;
  {
    size_t fr = 0, tot = 0;
    Q27_CUDA(cudaMemGetInfo(&fr, &tot));
    free_at_start_ = fr;
  }
  Q27_CUDA(cudaStreamCreateWithFlags(&s_, cudaStreamNonBlocking));
  Q27_CUDA(cudaStreamCreateWithFlags(&s2_, cudaStreamNonBlocking));
  Q27_CUDA(cudaEventCreateWithFlags(&ev_fork_, cudaEventDisableTiming));
  Q27_CUDA(cudaEventCreateWithFlags(&ev_join_, cudaEventDisableTiming));
  Q27_CUDA(cudaStreamCreateWithFlags(&sp_, cudaStreamNonBlocking));
  Q27_CUDA(cudaStreamCreateWithFlags(&ss_, cudaStreamNonBlocking));
  Q27_CUDA(cudaStreamCreateWithFlags(&s3_, cudaStreamNonBlocking));
  Q27_CUDA(cudaStreamCreateWithFlags(&s4_, cudaStreamNonBlocking));
  Q27_CUDA(cudaEventCreateWithFlags(&ev_ahead_, cudaEventDisableTiming));
  Q27_CUDA(cudaEventCreateWithFlags(&ev_guess_, cudaEventDisableTiming));
  Q27_CUDA(cudaEventCreateWithFlags(&ev_sfree_, cudaEventDisableTiming));
  Q27_CUDA(cudaEventCreateWithFlags(&ev_sready_, cudaEventDisableTiming));
  Q27_CUDA(cudaEventCreateWithFlags(&ev_pfork_, cudaEventDisableTiming));
  Q27_CUDA(cudaEventCreateWithFlags(&ev_pjoin_, cudaEventDisableTiming));
  if (const char* e = getenv("MAX_SEQS"); e && *e) nlanes_ = std::clamp(atoi(e), 1, kMaxLanes);
  const std::string mf = model_file(gguf);
  model_file_ = mf;
  load(mf, table_file(mf));
  if (const std::string l = lora_env(); !l.empty()) load_lora(l);
  std::vector<std::string> draft_paths;
  // a directory with a config.json: DFlash 2 (with a shard index: the release's MTP block); else the MTP GGUF
  for (size_t at = 0; at < drafts.size();) {
    size_t end = drafts.find(',', at);
    if (end == std::string::npos) end = drafts.size();
    const std::string d = drafts.substr(at, end - at);
    at = end + 1;
    if (!d.empty()) draft_paths.push_back(d);
  }
  if (!draft_paths.empty()) {
    dtag(kPoolWeights, "draft model");
    draft_vocab_env();
  }
  for (const std::string& d : draft_paths) {
    dtag(kPoolWeights, "draft model");
    if (std::filesystem::exists(fs_path(d) / "config.json") && !qw4::is_release(d))
      load_dflash(d);
    else
      load_mtp(d);
  }
  dtag(kPoolWeights, "vision tower");
  load_vision(mf);
  alloc_buffers();
  reset();
  spec_default_drafter();
  Q27_CUDA(cudaDeviceSynchronize());  // (the loaders' cudaMemcpy from pageable memory: their DMA before any use on s_)
}

Qwen4Model::~Qwen4Model() {
  if (s_) cudaStreamSynchronize(s_);
  if (sx_) cudaStreamSynchronize(sx_);
  try {
    route_stats_dump();
  } catch (...) {
  }
  for (void* p : allocs_) cudaFree(p);
  for (auto& g : graphs_)
    if (g.second) cudaGraphExecDestroy(g.second);
  for (auto* m : {&vgraphs_, &cgraphs_, &mgraphs_, &dgraphs_})
    for (auto& g : *m)
      if (g.second) cudaGraphExecDestroy(g.second);
  if (lane_calls_ && getenv("QWEN4_GRAPH_STATS"))
    log("lane graphs: calls=%llu misses=%llu captures=%llu replays=%llu evictions=%llu",
        (unsigned long long)lane_calls_, (unsigned long long)lane_misses_, (unsigned long long)lane_captures_,
        (unsigned long long)(lane_calls_ - lane_misses_ - lane_captures_), (unsigned long long)lane_evictions_);
  for (auto& g : lgraphs_)
    if (g.second.exec) cudaGraphExecDestroy(g.second.exec);
  if (table_host_) cudaFreeHost(table_host_);
  if (ex_host_) {
    if (ex_seen_)
      log("qwen4: experts in RAM: %lld swaps, %.2f%% of %lld decode / verify assignments read from RAM",
          (long long)ex_swaps_, 100.0 * double(ex_seen_ram_) / double(ex_seen_), (long long)ex_seen_);
    cudaFreeHost(ex_host_);
  }
  if (ex_tab_h_) cudaFreeHost(ex_tab_h_);
  if (sc_) cudaStreamDestroy(sc_);
  if (sx_) cudaStreamDestroy(sx_);
  for (ExPend& p : ex_pend_)
    for (cudaEvent_t e : {p.ev, p.free_ev})
      if (e) cudaEventDestroy(e);
  if (ex_cnt_ev_) cudaEventDestroy(ex_cnt_ev_);
  for (auto* t : {ex_tabup_h_, ex_ptabup_h_})
    if (t) cudaFreeHost(t);
  for (cudaEvent_t e : {ev_copied_[0], ev_copied_[1], ev_used_[0], ev_used_[1]})
    if (e) cudaEventDestroy(e);
  if (kvh_moved_) log("qwen4: %lld checkpoints moved to host RAM, %lld brought back", (long long)kvh_moved_, (long long)kvh_back_);
  if (kv_grows_ || ex_lends_)
    log("qwen4: the KV pool grew %lld times and shrank %lld; %lld expert chunks lent, %lld taken back", (long long)kv_grows_,
        (long long)kv_shrinks_, (long long)ex_lends_, (long long)ex_reclaims_);
  if (kvs_staged_ || kvs_direct_)
    log("qwen4: prefill layers with more host KV pages than the staging range: %lld pages staged, %lld read directly",
        (long long)kvs_staged_, (long long)kvs_direct_);
  for (uint8_t* c : ex_hextra_) cudaFreeHost(c);
  for (char* m : kvh_chunks_) cudaFreeHost(m);
  if (ex_cnt_h_) cudaFreeHost(ex_cnt_h_);
  if (ex_scratch_) cudaFree(ex_scratch_);
  ple_io_.reset();  // (after the sync above: no kernel waits for it any more)
  for (char* p : ckpt_slots_.memory()) cudaFreeHost(p);
  if (h_io_) cudaFreeHost(h_io_);
  if (lp_h_) cudaFreeHost(lp_h_);
  if (mask_host_) cudaFreeHost(mask_host_);
  for (void* p : host_allocs_) cudaFreeHost(p);
  if (ev_fork_) cudaEventDestroy(ev_fork_);
  if (ev_join_) cudaEventDestroy(ev_join_);
  if (ev_pfork_) cudaEventDestroy(ev_pfork_);
  if (ev_pjoin_) cudaEventDestroy(ev_pjoin_);
  if (s2_) cudaStreamDestroy(s2_);
  if (sp_) cudaStreamDestroy(sp_);
  if (ss_) cudaStreamDestroy(ss_);
  for (cudaStream_t s : {s3_, s4_})
    if (s) cudaStreamDestroy(s);
  for (cudaEvent_t e : {ev_guess_, ev_ahead_, ev_chain_})
    if (e) cudaEventDestroy(e);
  for (cudaEvent_t e : {ev_sfree_, ev_sready_})
    if (e) cudaEventDestroy(e);
  if (s_) cudaStreamDestroy(s_);
}

void* Qwen4Model::dalloc(size_t bytes) {
  void* p = nullptr;
  Q27_CUDA(cudaMalloc(&p, std::max<size_t>(bytes, 256)));
  allocs_.push_back(p);
  dev_bytes_ += std::max<size_t>(bytes, 256);
  dmem_[dpool_][ditem_] += std::max<size_t>(bytes, 256);
  return p;
}

void Qwen4Model::graphs_drop() {
  Q27_CUDA(cudaDeviceSynchronize());
  auto drop = [](auto& m) {
    for (auto& g : m)
      if (g.second) cudaGraphExecDestroy(g.second);
    m.clear();
  };
  drop(graphs_), drop(vgraphs_), drop(cgraphs_), drop(mgraphs_), drop(dgraphs_);
  for (auto& g : lgraphs_)
    if (g.second.exec) cudaGraphExecDestroy(g.second.exec);
  lgraphs_.clear();
}

void Qwen4Model::reset() {
  flush_conv_commit();
  flush_ssm_commit();  // (a batched step's SSM commit on s2_ writes the states cleared and copied below)
  Q27_CUDA(cudaStreamSynchronize(s_));  // (the work using the pages and pt_host_ done)
  route_stats_dump();
  release_pages();
  kv_shrink();
  plan_.clear();  // (the checkpoints a prefill planned are its own)
  pos_ = 0, pending_ = 0, mtp_rows_ = 0, spec_k_ = 0;
  mtp_keep_ = true;
  hist_.clear();
  ext_reset();
  mm_clear();
  const int c = par_;
  Q27_CUDA(cudaMemsetAsync(conv_all_[c], 0, M::kGdnLayers * kConvSt * 4, s_));
  Q27_CUDA(cudaMemsetAsync(ssm_all_[c], 0, M::kGdnLayers * ssm_layer_bytes(), s_));
  Q27_CUDA(cudaMemsetAsync(ple_hist_[c], 0, size_t(kHD) * M::kPleHist * 4, s_));
  const int32_t eos[2] = {M::kPleEos, M::kPleEos};
  Q27_CUDA(cudaMemcpyAsync(ple_prev_[c], eos, 8, cudaMemcpyHostToDevice, s_));
  Q27_CUDA(cudaMemsetAsync(pos_d_, 0, sizeof(int), s_));
  Q27_CUDA(cudaStreamSynchronize(s_));
}

void Qwen4Model::configure() {
  const char* a = getenv("QWEN4_SPEC_ADAPT");
  adapt_on_ = !(a && *a && atoi(a) == 0);  // (host-side: the graphs stay)
  const char* e = getenv("QWEN4_SPEC_EXTEND");
  ext_max_ = e && *e ? std::max(0, atoi(e)) : 24;
}

// One token through a CUDA graph per k (captured after the first eager step with that k): the token from the pinned
// h_io_, the forward, the lm_head and the top-k; the launches do not depend on the position (pos_d_).
void Qwen4Model::decode_body(int k) {
  Q27_CUDA(cudaMemcpyAsync(ids_d_, h_io_, 4, cudaMemcpyHostToDevice, s_));
  run(1);  // (leaves x_ in xq_ as q8_1)
  mm(lm_head_, 1, logits_);
  if (dflash_) df_ctx(1);
  if (k == 1)
    qw4::top1_logsoftmax(logits_, M::kVocab, top_i_, top_l_, attn_ws_, s_);
  else
    logsoftmax_topk(logits_, 1, M::kVocab, k, top_i_, top_l_, s_);
}

bool Qwen4Model::graphs_off() const {
  static const bool off = [] {
    const char* e = getenv("QWEN4_NO_GRAPH");
    return e && *e && *e != '0';
  }();
  return off;
}

bool Qwen4Model::decode_graph(int32_t id, int k, int32_t* ti, float* tl) {
  if (graphs_off()) return false;
  const int key = k * 2 + par_;  // (the graph holds the state copy's pointers)
  auto it = graphs_.find(key);
  if (it == graphs_.end()) {
    graphs_[key] = nullptr;  // eager this time (lazy initialisations outside the capture), captured next time
    return false;
  }
  if (!it->second) {
    cudaGraph_t g = nullptr;
    Q27_CUDA(cudaStreamBeginCapture(s_, cudaStreamCaptureModeThreadLocal));
    decode_body(k);
    Q27_CUDA(cudaStreamEndCapture(s_, &g));
    Q27_CUDA(cudaGraphInstantiate(&it->second, g, 0));
    Q27_CUDA(cudaGraphDestroy(g));
  }
  h_io_[0] = id;
  Q27_CUDA(cudaGraphLaunch(it->second, s_));
  int32_t* oi = io_ti();
  float* ol = io_tl();
  Q27_CUDA(cudaMemcpyAsync(oi, top_i_, size_t(k) * 4, cudaMemcpyDeviceToHost, s_));
  Q27_CUDA(cudaMemcpyAsync(ol, top_l_, size_t(k) * 4, cudaMemcpyDeviceToHost, s_));
  Q27_CUDA(cudaStreamSynchronize(s_));
  memcpy(ti, oi, size_t(k) * 4);
  memcpy(tl, ol, size_t(k) * 4);
  return true;
}

void Qwen4Model::forward_topk(const int32_t* ids, int n, int k,
                              const std::function<void(int, const int32_t*, const float*)>& sink, bool last_only) {
  Q27_CHECK(k >= 1 && k <= 64, "forward_topk: k 1..64");
  drop_pending();
  if (n == 1) {
    Q27_CHECK(ids[0] >= 0 && ids[0] < M::kVocab, "forward: token id out of range");
    if (pos_ + 1 > max_tokens_) throw KvFull("qwen4: the sequence would exceed max_tokens");
    ensure_pages(pos_ + 1);
    if (mtp_) mtp_flush(ids[0]);  // (this step's cell stays unfilled)
    ex_adapt();
    int32_t ti[64];
    float tl[64];
    if (decode_graph(ids[0], k, ti, tl)) {
      hist_.push_back(ids[0]);
      sink(pos_++, ti, tl);
      return;
    }
  }
  std::vector<int32_t> ti(size_t(kLogitRows) * k);
  std::vector<float> tl(size_t(kLogitRows) * k);
  ple_hint(ids, n);
  for (int c0 = 0, T; c0 < n; c0 += T) {
    const int p0 = pos_;
    T = prefill_cut(std::min(chunk_, n - c0), n - c0 <= chunk_);
    // (leaves x_ in xq_ as q8_1)
    forward(ids + c0, T, !last_only ? Out::kAll : c0 + T < n ? Out::kNone : Out::kLast);
    if (last_only && c0 + T < n) {
      prefill_done();
      continue;
    }
    for (int r0 = last_only ? T - 1 : 0; r0 < T; r0 += kLogitRows) {
      const int R = std::min(kLogitRows, T - r0), at = last_only ? out_row_ : r0;
      mm(lm_head_, xq_ + size_t(at) * kD, xds_ + size_t(at) * kD / 32, R, logits_);
      logsoftmax_topk(logits_, R, M::kVocab, k, top_i_, top_l_, s_);
      Q27_CUDA(cudaMemcpyAsync(ti.data(), top_i_, size_t(R) * k * 4, cudaMemcpyDeviceToHost, s_));
      Q27_CUDA(cudaMemcpyAsync(tl.data(), top_l_, size_t(R) * k * 4, cudaMemcpyDeviceToHost, s_));
      Q27_CUDA(cudaStreamSynchronize(s_));
      for (int r = 0; r < R; r++) sink(p0 + r0 + r, ti.data() + size_t(r) * k, tl.data() + size_t(r) * k);
    }
    if (c0 + T < n) prefill_done();
  }
}

int Qwen4Model::prefill(const int32_t* ids, int n, int budget) {
  drop_pending();
  int done = 0;
  ple_hint(ids, n);
  const int most = std::min(chunk_, std::max(budget, int(kSharedChunk)));
  while (n - done > most && done < budget) {  // (ending at the checkpoints the prefill plans)
    const int T = prefill_cut(most, false);
    forward(ids + done, T, Out::kNone);
    prefill_done();
    done += T;
  }
  Q27_CUDA(cudaStreamSynchronize(s_));
  return done;
}

void Qwen4Model::graph_run(std::map<int64_t, cudaGraphExec_t>& m, int64_t key, const std::function<void()>& body,
                           cudaStream_t st) {
  if (graphs_off()) return body();
  key += gtag_;  // (a bound lane's pointers)
  auto it = m.find(key);
  if (it == m.end()) {
    m[key] = nullptr;  // eager the first time (lazy initialisations outside the capture), captured the next
    graph_new_++;
    return body();
  }
  if (!it->second) {
    graph_new_++;
    cudaGraph_t g = nullptr;
    Q27_CUDA(cudaStreamBeginCapture(s_, cudaStreamCaptureModeThreadLocal));
    body();
    Q27_CUDA(cudaStreamEndCapture(s_, &g));
    Q27_CUDA(cudaGraphInstantiate(&it->second, g, 0));
    Q27_CUDA(cudaGraphDestroy(g));
  }
  Q27_CUDA(cudaGraphLaunch(it->second, st ? st : s_));
}

void Qwen4Model::forward_hidden(const int32_t* ids, int n, int layer, float* out) {
  Q27_CHECK(n >= 1 && n <= chunk_ && layer >= 0 && layer <= M::kLayers, "forward_hidden: n or layer out of range");
  stop_ = layer < M::kLayers ? layer : -1;
  try {
    forward(ids, n, Out::kAll);
  } catch (...) {
    stop_ = -1;
    throw;
  }
  stop_ = -1;
  const bool mixed = layer == M::kLayers;
  Q27_CUDA(cudaMemcpyAsync(out, mixed ? x_ : h_, size_t(n) * (mixed ? kD : kHD) * 4, cudaMemcpyDeviceToHost, s_));
  Q27_CUDA(cudaStreamSynchronize(s_));
}

}  // namespace q27
