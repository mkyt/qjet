// Qwen4-35B-A3B runner, first version: one sequence, the GGUF weights on the device (GEMMs of common/gguf*.cu
// with q8_1 activations, as llama.cpp), the n-gram table in mapped pinned host memory, f16 KV, no CUDA Graph.
// The computation is reference/qwen4/model.py's.
#pragma once

#include <algorithm>
#include <array>
#include <cuda_fp16.h>

#include <atomic>
#include <functional>
#include <thread>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include "linear.h"
#include "lora.h"
#include "mtp_width.h"
#include "ple_io.h"
#include "ops.h"
#include "disk_cache.h"
#include "prefix_cache.h"
#include "qwen4.h"
#include "vision.h"

namespace q27 {

class SafeTensors;
class VmmArea;

class Qwen4Model {
 public:
  using M = Qwen4_35B_A3B;
  // gguf: the model GGUF (the first file of unsloth's two) or a directory holding it; the n-gram table is in the second
  // file next to it, or in the model's when it is one file (QWEN4_PLE_TABLE names another one). prefill_chunk: tokens
  // per forward call at most.
  // drafts: the drafters, comma-separated (empty: none): the GGUF of the MTP block (or a directory holding one), the
  // directory of a DFlash 2 drafter (config.json + model.safetensors).
  // kv: the QSA KV cache (KvType::BF16 stands for f16 here).
  Qwen4Model(const std::string& gguf, int max_tokens, int prefill_chunk, const std::string& drafts = "",
             KvType kv = KvType::BF16);
  ~Qwen4Model();
  Qwen4Model(const Qwen4Model&) = delete;
  Qwen4Model& operator=(const Qwen4Model&) = delete;

  void reset();
  int pos() const { return pos_; }
  int max_tokens() const { return max_tokens_; }
  int prefill_chunk() const { return chunk_; }
  int image_tokens() const { return image_tokens_; }
  // Runs n tokens; for every position (last_only: the last) the top-k next-token log-probs, handed to
  // sink(position, ids, logp).
  void forward_topk(const int32_t* ids, int n, int k,
                    const std::function<void(int, const int32_t*, const float*)>& sink, bool last_only = false);
  // Tests: runs n <= prefill_chunk tokens through layers 0..layer and copies the residual streams h [n][4][2048] to
  // out (layer = kLayers: the lm_head's input, [n][2048]).
  void forward_hidden(const int32_t* ids, int n, int layer, float* out);
  // Prompt chunks without logits while more than one chunk of ids is left, at least `budget` tokens; returns the
  // tokens run (the rest goes to forward_topk). A budget below prefill_chunk: chunks of that length, kSharedChunk at
  // the least.
  static constexpr int kSharedChunk = 2048;
  int prefill(const int32_t* ids, int n, int budget);

  // Speculative verify: runs the k (1..kSpecMax) tokens ids at pos() without committing them, the top-`topk`
  // next-token log-probs of every one of them to out_ids / out_logp [k][topk]. commit(n) then keeps the first n
  // (0..k) of them; any other call drops the block (as commit(0)). The recurrent states (GDN, conv, PLE) live in two
  // copies: the verify reads the committed copy and writes the other; commit(k) only switches the copies, commit(n <
  // k) replays the n tokens into the other copy first. The KV, the indexer's keys and the pooled groups past the
  // committed position are rewritten by the next forward (a pooled group is recomputed whenever it becomes
  // complete). One CUDA graph per (k, topk, copy) and per (n, copy).
  // (32: a DFlash 2 step's 1 + 7 rows and a lookup extension's continuation, QWEN4_SPEC_EXTEND. A verify of more
  // than 16 rows still computes every row as a decode step would: gemv linears, gg_moe_* experts, split attention)
  static constexpr int kSpecMax = 32;
  void verify(const int32_t* ids, int k, int topk, int32_t* out_ids, float* out_logp);
  void commit(int n, bool ahead = false);
  int pending() const { return pending_; }

  // MTP drafting (the nextn block: one sparse attention + MoE layer over [embedding of the next token | the main
  // model's hidden streams before the output mixer], its own mixer, the main lm_head). Its KV cell i holds (hidden
  // state of position i, token i + 1) at RoPE position i, like Basalt / llama.cpp. The prompt's cells are filled one
  // chunk behind the main forward (a chunk's last row waits for the next token); a verify keeps its rows' hidden
  // states and commit(n) makes the first n of them the rows still to fill. mtp_draft(next, D): fills those rows (their
  // tokens: the verified ones after them, then `next`, the token after the last committed one), then chains D - 1 steps
  // on the MTP's own output streams; drafts[D] greedy (the D tokens after `next`). Plain decode steps (forward_topk of
  // one token) leave their cells unfilled.
  bool has_mtp() const { return mtp_; }
  void mtp_draft(int32_t next, int D, int32_t* drafts);

  // DFlash 2 drafting (dflash.cc; RadixArk's Qwen4-35B-A3B-Dflash2): a 5-layer block drafter whose context is the
  // hidden states of target layers 19 / 23 / 27 / 31 / 35, each taken as the next layer's attention input (x_ after
  // its hc_pre, as Basalt reads them): fc -> hidden_norm -> each layer's k / v into its ring of the last 2048
  // positions. Every forward writes its rows' context (a prompt chunk its last 2048 rows), a verify keeps its rows'
  // hidden states and commit(n) writes the first n. dflash_draft(anchor): the block [anchor, mask x 7] at pos() ..
  // pos() + 7 through the drafter (causal sliding-window attention over the ring and the block), the main lm_head's
  // top-16 candidates of rows 1..7 (the draft vocabulary's rows when QWEN4_MTP_VOCAB is set) and the selector's
  // greedy walk -> drafts[7].
  bool has_dflash() const { return dflash_; }
  void dflash_draft(int32_t anchor, int32_t* drafts);
  // (debug) the last DFlash 2 draft's candidates [7][16] and selector lattice [7][16][16], to host
  void debug_draft_tables(int32_t* cand, float* lattice);

  // Speculative decoding in one call per step (spec.cc). spec_begin runs the prompt at pos() (as forward_topk) and
  // returns the first token; each spec_step drafts the D tokens after the last returned one with the drafter of
  // spec_set_drafter, verifies them, keeps the accepted ones and returns them with the target's next token (out[1..D +
  // 1], returns the count). Greedy: the output is the same as plain decode's; sampling (Sampling below) is
  // lossless (rejection sampling of point-mass proposals). A step syncs with the host once (the verify's result); with
  // `ahead` the next step (commit, draft, verify) is launched before spec_step returns, so the caller's time between
  // steps overlaps the device's. max_new > 0: the steps output at most max_new tokens in all (the first token
  // included). A step ends at an end-of-sequence id (kEos; unless ignore_eos), its last token, after which the steps
  // are over, and at the `until` token, after which nothing is launched ahead. Any other call drops a step launched
  // ahead.
  enum Drafter { kNoDraft = 0, kMtp = 1, kDFlash = 2 };
  static constexpr int32_t kEos[2] = {248046, 248044};  // generation_config.json: <|im_end|>, <|endoftext|>
  // The sampling of spec_begin / spec_step and forward_sample: temperature <= 0 greedy; top_k (1..64; others 64),
  // top_p, min_p; presence / frequency: OpenAI's penalties by the output counts (penalty_init, then the tokens the
  // calls output), on the sorted top-64 logits of each row; logprobs >= 0: the tokens' logprobs with that many top
  // entries (logprobs()); biased: the logit bias of bias_set; until >= 0: see above; masked: the grammar masks
  // (mask_rows; see spec_draft).
  struct Sampling {
    float temperature = 0.f;
    int top_k = 20;
    float top_p = 1.f, min_p = 0.f, presence = 0.f, frequency = 0.f;
    uint64_t seed = 0;
    int logprobs = -1, until = -1;
    bool biased = false, ignore_eos = false, masked = false;
  };
  void spec_set_drafter(int kind, int D);
  int32_t spec_begin(const int32_t* ids, int n, const Sampling& smp, int max_new);
  int spec_step(int32_t* out, bool ahead = true);
  int spec_block() const { return spec_dmax_ + 1; }   // rows of a step's verify block with the drafter set
  int last_step_block() const { return last_block_; }  // rows of the block of the step spec_step returned last
  // Re-reads the switches read at run time (QWEN4_SPEC_ADAPT; q27_configure).
  void configure();
  // Runs ids and samples the token after the last one (smp as spec_begin's; until and ignore_eos unused), without
  // speculative steps; one token runs as a decode step (a CUDA graph).
  int32_t forward_sample(const int32_t* ids, int n, const Sampling& smp);
  // The penalty counts: the sequence's output so far (ids), before its first sampled token.
  void penalty_init(const int32_t* ids, int n);
  // The logit bias: n <= kMaxBias (token, value) pairs; eos_before: kEos get -inf for the tokens at positions below it
  // (min_tokens; 0: none). Used by the calls with smp.biased.
  void bias_set(const int32_t* ids, const float* vals, int n, int eos_before);
  // Grammar masks (structured output): kMaskRows bitmasks of kMaskWords words in pinned host memory that the host
  // writes (bit t % 32 of word t / 32: token t allowed); row kLaneSlot z + i masks verify row i of lane z (z = 0 alone).
  // forward_sample and spec_begin with smp.masked read row 0. A masked sequence steps in two calls: spec_draft drafts
  // the step and returns its verify tokens (spec_block of them: the last token, then the drafts), the host writes the
  // mask of each row (the grammar after the row's tokens), and spec_step verifies and accepts with them (nothing is
  // launched ahead). spec_set_masked: the running sequence is masked from its next step on (the grammar starts after
  // the reasoning; until no longer ends a step; a step launched ahead is dropped).
  static constexpr int kMaskWords = M::kVocab / 32;
  static constexpr int kMaxLanes = qw4::kMaxLanes;
  static constexpr int kMaskRows = kLaneSlot * kMaxLanes;
  uint32_t* mask_rows() const { return mask_host_; }
  void spec_draft(int32_t* chain);
  void spec_set_masked(int area = -1);  // (area >= 0: the sequence parked there)
  // Logprobs of the tokens the last spec_begin / spec_step / forward_sample returned (lane -1), or of lane z of the
  // last spec_step_lanes (n 0: none were asked for).
  const Logprobs& logprobs(int lane = -1) const;
  // Batched steps (lanes.cc): the decoding sequences lanes[n] (-1: the running one, else a parked one's area; n <=
  // park_slots() + 1) step together, each as its spec_step would (the same tokens; nothing launched ahead): each lane
  // drafts on its own, one verify runs every lane's block (the products, the MoE and the lm_head over all the rows at
  // once, the recurrent layers, the attention and the products whose result depends on the row count per lane, on
  // the lane's own state, page table and position), each lane accepts and commits its tokens (the accepted rows
  // replayed into its one state copy). out[16 z ..]: lane z's tokens, counts[z] their number. Masked lanes:
  // spec_draft_lanes drafts the step first (chain[16 z ..]: lane z's verify tokens, then -1; the host writes mask rows
  // kLaneSlot z ..), then spec_step_lanes of the same lanes verifies.
  int max_lanes() const { return park_slots() + 1; }
  void spec_step_lanes(const int32_t* lanes, int n, int32_t* out, int32_t* counts);
  void spec_draft_lanes(const int32_t* lanes, int n, int32_t* chain);
  int last_lane_block(int z) const { return z >= 0 && z < int(lane_last_.size()) ? lane_last_[z].k : 0; }
  // Prefix cache (seqs.cc): continues the sequence held when it is a prefix of ids (shorter than ids, every token
  // committed), else restores the checkpoint (see checkpoint below) of the longest such prefix: returns its length;
  // else resets and returns 0. The prefill of ids[cached..n) that follows (prefill, forward_topk, sample_next,
  // spec_begin) ends its chunks at the positions at[0..nat) in (cached, n) and at the last few multiples of
  // CHECKPOINT_INTERVAL (rounded down to 64) and saves a checkpoint at each.
  int prefix_begin(const int32_t* ids, int n, const int32_t* at = nullptr, int nat = 0);
  // Images and videos (vision.cc): the vision tower of the mmproj GGUF (QJET_MMPROJ, else mmproj*.gguf next to the
  // model GGUF or in its parent directory), VISION off / bf16 / host / fp8 (as Qwen3.8-27B's), IMAGE_MAX_PIXELS,
  // IMAGE_TOKENS. The prompt holds each image as a run of gh * gw ids >= kVocab (any values: the frontend derives them
  // from the image) at positions start .. start + gh * gw - 1, gh x gw the merged grid; mm_set (after reset /
  // prefix_begin, before the forward calls) gives the request's images, spans [n][3] = (start, gh, gw) ascending. Their
  // rows take the embeddings from the image table (mm_encode), their n-gram (PLE) and MTP ids the image pad token
  // (as llama.cpp), their rotary positions M-RoPE's (t, h, w); the positions after the last image are shifted by the
  // images' delta (max(gh, gw) - gh * gw each). mm_place / mm_encode / mm_embeds / mm_put as Qwen3.8-27B's Model.
  static constexpr int32_t kImagePad = M::kImagePad;
  bool has_vision() const { return vision_; }
  void mm_set(const int32_t* spans, int n);
  void mm_place(int i, int n, int row);
  void mm_encode(int i, const VisionPixels* pixels, int n = 1);
  void mm_embeds(int i, bf16* out);
  void mm_put(int i, const bf16* in);
  // Several sequences (seqs.cc; MAX_SEQS - 1 parking areas): the running sequence can move to a parking area and
  // resume later, bit for bit (a step launched ahead, or a masked step drafted, is dropped first). It keeps its KV
  // pages (the pool is shared: KvFull when it is out of pages); its recurrent and sampling state is copied. seq_park
  // moves it to a free area (returned; the engine then has no sequence, as after reset); seq_unpark(a) drops the
  // running sequence and resumes the one in area a; seq_swap(a) exchanges them; seq_drop(a) gives a parked
  // sequence's pages back.
  // Checkpoints (the prefix cache): a sequence's tokens, its KV pages (shared: the pool's pages are reference counted)
  // and its state outside the KV (seq_regions) in a slot of pinned host memory (STATE_HOST_CACHE GiB of slots,
  // allocated as needed or by cache_grow; 0: no checkpoints). checkpoint() saves the running sequence (when every token
  // is committed), seq_suspend(a) the sequence parked in a (and drops it); prefix_begin restores one, sharing its
  // pages but the last ones the restored sequence writes (copied). Evicted least recently used first, when the pool is
  // out of pages or no slot is free.
  int park_slots() const { return int(areas_.size()); }
  int seq_park();
  void seq_unpark(int a);
  void seq_swap(int a);
  void seq_drop(int a);
  void seq_suspend(int a);
  void checkpoint();
  int cache_grow(int n) { return ckpt_slots_.grow(n); }  // allocates up to n more slots; returns how many (0: all are)
  // The prefix cache on disk (q27_cache_disk, q27_cache_disk_save): both return the checkpoints in the file.
  int cache_disk(const std::string& path, double gib);
  int cache_disk_save(double seconds);
  // For the server's stats (the C API's q27_cache_stats / q27_memory_report / q27_device_memory).
  void cache_stats(int64_t* out) const;
  std::string memory_report() const;
  void device_memory(int64_t* out) const;

 private:
  struct Layer {
    const float *hc_attn_norm = nullptr, *hc_ffn_norm = nullptr;
    LinearGg hc_attn_down, hc_attn_up, hc_ffn_down, hc_ffn_up;
    // GDN
    LinearGg qkvzba, ssm_out;  // qkvzba: attn_qkv_gate | ssm_beta_alpha
    const float *conv_w = nullptr, *ssm_a = nullptr, *dt = nullptr, *ssm_norm = nullptr;
    // QSA
    LinearGg qkv, o;  // qkv: attn_q | attn_k | attn_v
    const float *q_norm = nullptr, *k_norm = nullptr, *idx_q_norm = nullptr, *idx_k_norm = nullptr;
    const bf16 *idx_q = nullptr, *idx_k = nullptr;
    // MoE
    const bf16* router = nullptr;  // [264][2048]: ffn_gate_inp | ffn_gate_inp_shexp (F32 in the GGUF), rows past 257 zero
    LinearGg gate_e, up_e, down_e;  // all experts: [256 * out][in]
    // QWEN4_EXPERTS_RAM_GIB: the experts' placement, a device table [3][kExperts] (gate, up, down) of each expert's
    // tiled matrix, in VRAM (gate_e.w ... holding only those) or mapped pinned host memory. Null: every expert in
    // VRAM at gate_e.w + e * its bytes.
    const uint8_t* const* etab = nullptr;
    LinearGg sh_gu, sh_down;  // sh_gu: gate | up
    // PLE (layer kPleLayer)
    const bf16 *ple_key = nullptr, *ple_value = nullptr;
    const float *ple_nk = nullptr, *ple_nq = nullptr, *ple_nc = nullptr, *ple_conv = nullptr;
  };
  struct State {  // per layer
    int gi = -1;              // GDN: index among the GDN layers (the conv / ssm states: conv(gi, copy), ssm(gi, copy))
    uint8_t *kc = nullptr, *vc = nullptr;  // QSA [L][2] rows of kv_row_bytes (KV_DTYPE: f16, FP8, NVFP4)
    void *idx_raw = nullptr, *idx_pooled = nullptr;  // QSA [L][128], [L / 4][128] as idx_type_
  };

  void load(const std::string& model_path, const std::string& table_path);
  void load_layer(const SafeTensors& f, int i, Layer& L);
  // QWEN4_EXPERTS_RAM_GIB: the experts to place in host RAM (the least used first, by the calibration's routing
  // frequencies), and their pinned memory.
  void plan_experts(const SafeTensors& f);
  bool load_experts(const SafeTensors& f, int i, Layer& L);  // false: none of layer i's in RAM (loaded as before)
  std::vector<uint8_t> ex_ram_;  // [kLayers][kExperts]: 1 in host RAM
  uint8_t* ex_host_ = nullptr;   // the experts in RAM (pinned, mapped)
  size_t ex_host_bytes_ = 0, ex_host_used_ = 0;
  uint8_t* ex_scratch_ = nullptr;  // (load time: one matrix of all experts, tiled)
  size_t ex_scratch_bytes_ = 0;
  // Adaptive placement (QWEN4_EXPERTS_ADAPT, on by default with experts in RAM): decode / verify routing counts on
  // the device (ex_cnt_), every ex_every_ steps read and decayed into ex_score_; then, per layer, the most used
  // expert in RAM swaps places with the least used one in VRAM (at most ex_max_swaps_ a round) on s_ between steps:
  // the same kernels read the table, so the outputs do not change. [0]: one sequence's speculative steps, which a
  // larger budget helps (its few experts a layer follow the text); [1]: plain decode and batched lanes (the lanes'
  // union is wide: more swaps churn).
  int ex_every_[2] = {1, 2}, ex_max_swaps_[2] = {32, 16};  // (QWEN4_EXPERTS_ADAPT=every:swaps[:every:swaps])
  static constexpr float kAdaptDecay = 0.85f;
  bool ex_adapt_ = false;
  int ex_nram_ = 0;  // experts in RAM now (none: ex_adapt does nothing, the steps keep running ahead)
  int ex_step_nram_ = -1;  // RAM experts (layer, expert) the counts ex_adapt read last had (-1: none read)
  int ex_tick_ = 0;
  uint32_t *ex_cnt_ = nullptr, *ex_cnt_h_ = nullptr;  // [kLayers][kExperts] (ex_cnt_h_ pinned)
  std::vector<float> ex_score_;
  const uint8_t** ex_tab_h_ = nullptr;  // pinned mirror of the layers' tables [kLayers][3][kExperts]
  int64_t ex_eb_[64][3] = {};           // one expert's bytes per layer and matrix
  uint8_t* ex_stage_ = nullptr;         // VRAM: one expert's matrix while two swap
  int64_t ex_swaps_ = 0, ex_seen_ = 0, ex_seen_ram_ = 0;  // swaps, decode / verify assignments (from RAM)
  void ex_adapt(int mode = 1);          // between steps (mode: the index of ex_every_)
  // Swaps beside the steps (QWEN4_EXPERTS_SWAP_ASYNC, on by default without lending): a layer's swap copies the hot
  // expert from host memory into the layer's spare VRAM slot on sx_ while the steps run; once copied, the table
  // points at the slot (on s_, between steps) and the cold expert is copied into the hot one's host memory on sx_;
  // once copied, the table points there and the cold expert's VRAM becomes the layer's spare (free_ev: after the
  // steps that may still read it). One swap a layer at a time; the steps never wait for a copy.
  struct ExPend {
    int phase = 0, hot = -1, cold = -1;  // 0: none, 1: hot -> spare in flight, 2: cold -> host in flight
    uint8_t* sp[3] = {};                 // the spare slot's matrices (VRAM)
    const uint8_t *rh[3] = {}, *vc[3] = {};
    cudaEvent_t ev = nullptr, free_ev = nullptr;
    bool free_rec = false;
  };
  bool ex_async_ = false;
  cudaStream_t sx_ = nullptr;
  std::vector<ExPend> ex_pend_;  // [kLayers]
  // A single sequence's speculative steps with the swaps beside them (and counts read every step): the step's counts
  // are copied as it ends (ex_count_issue, before the next step is launched) and ex_adapt runs after the launch,
  // beside the step on the GPU (its table updates then follow that step on s_).
  // (pinned, a row per layer: a layer's next upload comes after an event that follows its last one, so no sync)
  const uint8_t** ex_tabup_h_ = nullptr;
  const uint8_t** ex_ptabup_h_ = nullptr;
  bool ex_cnt_pending_ = false;
  cudaEvent_t ex_cnt_ev_ = nullptr;
  bool ex_deferred() const { return ex_async_ && ex_every_[0] == 1; }
  void ex_count_issue();
  void ex_async_progress();      // the swaps whose copy is done: their next phase
  void ex_async_finish();        // every swap in flight completed (synchronizes)
  void ex_table_upload(int i);   // layer i's table (and its staging table) from ex_tab_h_ on s_ (pageable)
  // Prefill staging (QWEN4_EXPERTS_STAGE, on by default for long enough forwards): a layer's experts in RAM are one contiguous block of host
  // memory (ex_hbase_, ex_hlen_; swaps keep the block). A prefill chunk copies the next such layer's block into one of
  // two VRAM buffers on a copy stream while the current layer runs, and the grouped GEMMs read the layer's prefill
  // table (ex_ptab_: its RAM experts pointing into the buffer, at their offsets in the block).
  bool ex_stage_on_ = false;
  int ex_stage_min_ = -1;  // tokens from which a forward stages (QWEN4_EXPERTS_STAGE=N; 0: never; default: 8 per MiB
                           // of the average layer's block, where the copy starts to hide behind the GEMMs)
  std::vector<uint8_t*> ex_hbase_;      // [kLayers] (null: no expert in RAM)
  std::vector<size_t> ex_hlen_;
  std::vector<int> ex_order_;           // the layers with experts in RAM, in order; ex_k_[layer]: its index (-1)
  std::vector<int> ex_k_;
  uint8_t* ex_sbuf_[2] = {};
  std::vector<const uint8_t**> ex_ptab_;  // [kLayers] device tables [3][kExperts] for prefill
  cudaStream_t sc_ = nullptr;
  cudaEvent_t ev_copied_[2] = {}, ev_used_[2] = {};
  int ex_staged_ = -1;                  // the index in ex_order_ whose copy was issued last in this chunk
  void ex_ptab_upload(int layer);       // (on s_) the prefill table from ex_tab_h_
  void ex_stage_issue(int k);           // copy ex_order_[k]'s block into buffer k % 2 (after its last use)
  // QWEN4_EXPERTS_LEND=GiB: the KV pool grows past what fits by taking VRAM from the experts. The VRAM experts live
  // in ex_va_'s chunks of kExChunk (the least used packed together at load, an expert's three matrices back to
  // back); lending a chunk moves its experts to pinned host memory (ex_host_place) and releases its memory, and the
  // KV arrays (kv_va_, address ranges reserved up to kv_cap_pages_) map more. kv_shrink (at reset) unmaps the free
  // pages at the top again and fills released chunks with the most used experts in RAM. Between steps only; the
  // kernels read the tables and the KV at the same addresses, so the graphs stay valid.
  // Without QWEN4_EXPERTS_RAM_GIB (ex_home_) the experts keep the file's layout instead (each layer's three tensors
  // back to back in ex_va_, mapped in pages of kExPage) and a layer reads them directly, with no table, while none of
  // its matrices is lent. A matrix (layer, e, m) has a home slot (the same id) in its tensor; while the layer reads
  // its table, a slot may hold another matrix of the same tensor (ex_occ_). Lending unmaps the pages whose
  // occupants are used least (they move to pinned host memory); ex_adapt then swaps hot matrices in host memory with
  // cold ones in slots, matrix by matrix; reclaiming maps pages back and fills their slots with the owner or the
  // hottest matrix of the tensor in host memory. A layer with nothing in host memory puts every matrix back home
  // and stops reading its table (ex_home_tables); a layer that starts or stops reading it drops the graphs.
  static constexpr size_t kExPage = size_t(2) << 20;
  bool ex_home_ = false;
  std::vector<size_t> ex_mbase_;  // [kLayers * 3] tensor (layer, matrix)'s offset in ex_va_
  std::vector<int> ex_occ_;       // [slot = (layer * kExperts + e) * 3 + m] the matrix in it (-1: none)
  std::vector<int> ex_where_;     // [matrix] its slot (-1: host memory)
  std::vector<int> ex_lnram_;     // [kLayers] its matrices in host memory
  std::vector<char> ex_ltab_;     // [kLayers] the layer reads its table (moe)
  std::vector<std::vector<int>> ex_page_mats_;  // [page] the slots on it
  // ex_home_: each layer's experts renumbered by the calibration's use (0: the most used), so the least used are at
  // the tensors' ends and lending takes whole pages of them. The routing writes the new numbers (moe_route's perm);
  // ex_orig_ maps back (the calibration, QWEN4_ROUTE_STATS).
  std::vector<int32_t*> ex_perm_d_;  // [kLayers] device [kExperts]: original -> new
  std::vector<int> ex_perm_, ex_orig_;  // [kLayers * kExperts]
  bool ex_home_lend();
  bool ex_home_reclaim();
  void ex_home_adapt(int mode);  // (the counts read)
  bool ex_home_tables();         // ex_ltab_ from ex_lnram_ (layers back home first); whether one changed
  uint8_t* ex_home(int slot) const;  // a slot's place in ex_va_
  static constexpr size_t kExChunk = size_t(64) << 20;
  static constexpr int kKvUnit = 64;   // pages the pool grows and shrinks by
  bool lend_on_ = false;
  size_t lend_max_ = 0, ex_lent_ = 0;  // bytes of expert chunks that may be lent, are lent
  std::unique_ptr<VmmArea> ex_va_;
  std::vector<std::vector<int>> ex_chunk_items_;  // [chunk] its experts (layer * kExperts + e)
  std::vector<size_t> ex_vslot_;                  // [kLayers * kExperts] load: a VRAM expert's offset in ex_va_
  std::vector<std::vector<uint8_t*>> ex_hfree_;   // [kLayers * 3] free host places of one matrix
  std::vector<uint8_t*> ex_hextra_;               // pinned host chunks of kExChunk for lent experts
  size_t ex_hextra_used_ = 0;
  std::vector<std::unique_ptr<VmmArea>> kv_va_;   // the KV arrays
  std::vector<size_t> kv_bpp_;                    // their bytes per page
  int kv_cap_pages_ = 0, kv_base_pages_ = 0;
  size_t vram_keep_ = 0;  // VRAM left free when the pool grows or experts come back (WDDM_MARGIN_GIB)
  int64_t kv_grows_ = 0, kv_shrinks_ = 0, ex_lends_ = 0, ex_reclaims_ = 0;
  float ex_key(int id) const;  // how much expert id is used: the adaptive score, then the calibration
  // A page freed or added (false: none): a checkpoint to RAM, the pool grown into free VRAM, a checkpoint dropped,
  // the pool grown with VRAM from the staging buffers, then from the experts (lent for the sequences only, not to
  // keep the prefix cache), then pages in host RAM (QWEN4_KV_RAM_GIB).
  bool kv_more();
  // QWEN4_KV_RAM_GIB=GiB (PO-6): the QSA KV pool goes on past the VRAM into pages whose K, V and raw indexer keys are
  // host memory mapped into the same arrays (VmmArea host chunks, kvr_unit_ pages at a time), pages [kvr_lo_,
  // kvr_lo_ + kvr_cap_); their pooled keys (read for every group on every token) stay in VRAM, mapped for the
  // whole range at load. The kernels and the page tables do not change: the attention reads a selected group of a
  // host page over PCIe. The pool takes host pages last (kv_more) and lowest first; kv_shrink unmaps free units.
  bool kv_vmm_ = false;  // the KV arrays are VmmAreas (QWEN4_EXPERTS_LEND or QWEN4_KV_RAM_GIB)
  int kvr_lo_ = 0, kvr_cap_ = 0, kvr_pages_ = 0, kvr_unit_ = 0;
  std::vector<char> kv_host_;  // [kv_va_] the array may have host chunks (not the pooled keys)
  bool kv_ram_more();
  // Prefill with host pages (forwards of more than kSpecMax rows of one sequence): many rows read the same groups,
  // so each layer copies the sequence's host pages into a VRAM staging range of the K and V arrays (pages
  // [kvs_lo_, kvs_lo_ + kvr_cap_), one device allocation mapped into every layer's arrays) after its kv_store, and
  // the attention reads them through pt_stage_d_ (the page table with host pages renumbered into the range).
  // QWEN4_KV_STAGE_MIB bounds the range (kvs_cap_ pages): a sequence with more host pages than it holds stages, per
  // layer, the pages its rows select most (qsa_page_hits, read back: one synchronization a layer) and reads the
  // others over PCIe directly (a page table may mix staged and host pages).
  int kvs_lo_ = 0, kvs_cap_ = 0;
  int* pt_stage_d_ = nullptr;
  int* pt_stage_h_ = nullptr;
  int* kvs_hits_d_ = nullptr;
  int* kvs_hits_h_ = nullptr;
  bool stage_on_ = false, kvs_all_ = false;  // (kvs_all_: every host page of the sequence fits the range)
  std::vector<std::array<int, 3>> kvs_runs_;  // (host page, staging page, pages) runs to copy
  // With every host page in the range: the pages written before the forward (kvs_runs_) are copied on ss_ while the
  // layers before an attention layer run (kvs_prefetch, after the previous attention read the range); only the
  // pages of the forward's own positions (kvs_new_) after the layer's kv_store.
  std::vector<std::array<int, 3>> kvs_new_;
  cudaStream_t ss_ = nullptr;
  cudaEvent_t ev_sfree_ = nullptr, ev_sready_ = nullptr;
  const State* kvs_pref_ = nullptr;  // the state whose old pages are being copied
  void kvs_prefetch(const State& S);
  std::vector<int> kvs_host_;                 // the sequence's page-table entries on host pages
  int64_t kvs_staged_ = 0, kvs_direct_ = 0;   // host pages staged / left to direct reads (bounded layers)
  void kvs_prepare(int T);
  void kvs_copy(State& S, int T);
  size_t kv_upto(size_t a) const;  // kv_va_[a]'s bytes below the host pages (resize's bound)
  int kv_pages_total() const { return kvr_cap_ ? kvr_lo_ + kvr_cap_ + kvs_cap_ : kv_cap_pages_; }
  bool kv_grow(bool lend);
  void kv_compact();  // pages only checkpoints hold, above the starting pool, moved down into free ones
  void kv_shrink();
  bool ex_lend_chunk();
  bool ex_reclaim_chunk();
  // The prefill staging buffers (QWEN4_EXPERTS_STAGE) in a VMM area of their own: the pool takes them before any
  // expert (prefill then reads the experts in RAM over PCIe) and gives them back after the last expert came back.
  std::unique_ptr<VmmArea> ex_sva_;
  bool ex_stage_lent_ = false;
  bool ex_stage_lend();
  void ex_stage_reclaim();
  uint8_t* ex_host_place(int layer, int m);  // pinned host memory for matrix m of one of layer's experts
  void ex_tab_upload(int layer);             // ex_tab_h_'s row -> the layer's tables (synchronized)
  size_t vmm_bytes() const;                  // device memory mapped for lending now
  void graphs_drop();  // every captured graph (the next steps capture again; after a device synchronize)
  void load_mtp(const std::string& path);
  void load_dflash(const std::string& dir);
  void draft_vocab_env();
  void load_vision(const std::string& model_gguf);  // (vision.cc; VISION off: nothing)
  void mm_clear();  // no images (reset, prefix_begin)
  // forward's chunk ids at pos_ -> ids_d_ (image rows: kImagePad) and, when the chunk has image rows, mm_ids_d_ (their
  // table rows + kVocab) and the M-RoPE positions of the chunk; returns whether it has image rows.
  bool upload_ids(const int32_t* ids, int T);
  void tile_host(const uint8_t* src, int64_t rows, int64_t cols, int64_t rb, GgType type, LinearGg& l);
  void* dalloc(size_t bytes);
  template <class T>
  T* dalloc_t(size_t n) {
    return static_cast<T*>(dalloc(n * sizeof(T)));
  }
  // (lead: the last `lead` rows once more, right before the first one)
  void load_linear(const SafeTensors& f, const std::string& name, LinearGg& l, int pad_rows = 0, int lead = 0);
  void load_linear_cat(const SafeTensors& f, const std::vector<std::string>& names, LinearGg& l, int pad_rows = 0,
                       int lead = 0);
  void tile_rows(const SafeTensors& f, const std::string& name, int64_t rows, int64_t cols, int64_t rb, GgType type,
                 int64_t alloc_rows, uint8_t* dst);
  const bf16* load_router(const SafeTensors& f, const std::vector<std::string>& names);
  const float* load_f32(const SafeTensors& f, const std::string& name, int64_t expect);
  const bf16* load_bf16(const SafeTensors& f, const std::string& name, int64_t expect);
  void load_table(const SafeTensors& f, const std::string& path);
  void alloc_buffers();
  void alloc_context();  // (alloc_buffers' last part: the buffers of max_tokens_, fitted to the free memory)

  // q8_1 activation x [T][K] (rows ld apart) into the shared buffer, then d [T][l.out] = x . W^T.
  void quant(const float* x, int64_t ld, int T, int K);
  void mm(const LinearGg& l, const int8_t* a, const float2* ds, int T, float* d, cudaStream_t st = nullptr);
  void mm(const LinearGg& l, int T, float* d) { mm(l, xq_, xds_, T, d); }

  // One chunk; leaves the mixed hidden states in x_ (and as q8_1 in xq_) of every row, of the last one (at row out_row_)
  // or of none.
  enum class Out { kNone, kLast, kAll };
  void forward(const int32_t* ids, int T, Out out = Out::kLast);
  void run(int T);                          // forward's device work (ids_d_ in place; advances pos_d_ only)
  void decode_body(int k);
  bool decode_graph(int32_t id, int k, int32_t* ti, float* tl);
  // src: where the verify block's tokens come from: 0 the host (h_io_), 1 / 2 the token in h_io_[0] and then the MTP's
  // / DFlash 2's drafts (device).
  // sk > 0: the rows' sorted top-sk logits into top_l_ / top_i_ (the sampler's lists) instead of the top-k log-probs;
  // sk = kNoTop: the logits only (sample_launch follows).
  static constexpr int kNoTop = 65;
  static constexpr int kNoHead = 64;  // the head's inputs only (sample_launch's head_topk follows)
  void verify_body(int k, int topk, int src, int sk = 0);  // (verify_ext_: see QWEN4_SPEC_EXTEND)
  // Lanes (lanes.cc)
  struct Lane {
    int area = -1;     // -1: the running sequence
    int r0 = 0, k = 0;  // its verify rows r0 .. r0 + k - 1
    int src = 0, D = 0;  // its drafter and drafts
  };
  std::vector<Lane> lanes_, lane_last_;  // the step's lanes (lanes_ only while it runs), the last step's
  bool lanes_on_ = false;     // run() is a batched verify (lanes_)
  bool lanes_select_all_ = false;  // all verify rows fit the sparse attention selection budget
  bool lanes_in_place_ = false;    // all lanes have D=0 (k=1): update GDN/conv in place, skip commit replay
  bool lanes_drafted_ = false;     // spec_draft_lanes drafted lanes_ (spec_step_lanes verifies them)
  struct DfDraftDesc {
    qw4::DfLanes lanes[Qwen4DFlash2::kLayers];
    qw4::DfLaneRows rows;
  };
  DfDraftDesc *dfdesc_h_ = nullptr, *dfdesc_d_ = nullptr;
  // A batched step's SSM commit runs on s2_ beside the next step's draft: s_ waits for it (join) before anything
  // that reads or writes the lanes' states (the next verify, a park / unpark / swap / drop / reset, a graph capture).
  bool ssm_commit_pending_ = false;
  bool conv_commit_pending_ = false;
  void flush_conv_commit() {
    if (!conv_commit_pending_) return;
    Q27_CUDA(cudaStreamWaitEvent(s_, ev_sready_, 0));
    conv_commit_pending_ = false;
  }
  // Fused next-step SSM commit (QWEN4_FUSE_GDN_COMMIT): keeps pending lane SSM commits
  // from vbuf fused_vpar_ and folds them into the next batched verify's gdn_recurrent_lanes_fused.
  qw4::CommitSsmLanes fused_ssm_{};
  int vpar_ = 0, fused_vpar_ = 0;
  qw4::GdnPrev* gdn_prev_h_ = nullptr;
  qw4::GdnPrev* gdn_prev_d_ = nullptr;
  // Per-step device descriptors for area- and parity-invariant CUDA graphs (batched verify and MTP draft).
  struct VerifyDesc {
    qw4::PleRowsLanes ple_rows;
    qw4::PleLanes ple_out;
    qw4::GdnLanes gdn;
    qw4::Rows qsa;
    qw4::AddPosLanes add_pos;
    qw4::MtpHinLanes mtp_hin;
  };
  struct MtpDraftDesc {
    qw4::MtpLanes mtp;
    qw4::Rows rows_w;
    qw4::Rows rows_1;
  };
  VerifyDesc *vdesc_h_ = nullptr, *vdesc_d_ = nullptr;
  MtpDraftDesc *mdesc_h_ = nullptr, *mdesc_d_ = nullptr;
  int lane_max_k_ = 0;
  void flush_ssm_commit() {
    if (fused_ssm_.n) {
      qw4::gdn_recurrent_commit_lanes(nullptr, vk_[fused_vpar_], vv_[fused_vpar_], vg_[fused_vpar_],
                                      vb_[fused_vpar_], vrows_, int64_t(kSsmSt), M::kGdnLayers, fused_ssm_, s_,
                                      ssm_type_);
      fused_ssm_.n = 0;
    }
    if (!ssm_commit_pending_) return;
    join();
    ssm_commit_pending_ = false;
  }
  int bound_ = -1;            // the lane whose sequence the members hold (-1: the running sequence's own)
  int64_t gtag_ = 0;          // graph keys of a bound lane (its area and slot: their pointers)
  int lrow_ = 0;              // sample_launch / df_ctx: the lane's first row
  int lmask_ = 0;             // sample_launch: the lane's first mask row (kLaneSlot z)
  int batch_rows_ = kMaxBatchRows;  // Qwen4 verification budget, independent of the shared 64-row kernels
  bool auto_mtp_ = false, mtp_observe_ = false, lane_graph_new_ = false;
  double mtp_start_ms_ = 0, mtp_draft_ms_ = 0;
  qw4::MtpWidth mtp_width_[kMaxLanes + 1];
  int vrows_ = kSpecMax;      // rows of the kept GDN inputs per layer (the lanes' rows packed)
  int nlanes_ = 1;            // MAX_SEQS
  KvType kv_type_ = KvType::BF16;
  qw4::IdxType idx_type_ = qw4::IdxType::F32;  // the indexer's keys (QWEN4_IDX_DTYPE)
  std::vector<size_t> region_off_;  // offsets of seq_regions in an area
  int* lane_pos_d_ = nullptr;   // [kMaxLanes]: a parked lane's position (slot z)
  int* lane_pos_h_ = nullptr;   // (pinned)
  // DFlash 2 anchors (pinned, then the device's) and batched drafts from either drafter (pinned,
  // nd a lane: lanes_unstage copies them to each lane's io_drafts() after the step's sync; 0: none staged).
  int32_t *lane_anc_h_ = nullptr, *lane_anc_d_ = nullptr, *lane_drafts_h_ = nullptr;
  int lane_staged_nd_ = 0;
  // Batched DFlash 2 steps share their verify rows among the lanes by the drafts' confidence (lanes_share): the
  // drafts' shares (pinned, nd a lane, as lane_drafts_h_; conf_nd_: of the step under way, 0: fixed depths).
  float* lane_conf_h_ = nullptr;
  int32_t* lane_ids_h_ = nullptr;  // pinned [batch_rows_]: the shared step's tokens
  int lane_conf_nd_ = 0;
  void lanes_share(int nd, int rows);
  void lanes_unstage();
  std::vector<int*> lane_pt_d_, lane_pt_h_, lane_io_;  // per slot: page table (device, pinned), h_io_ (pinned)
  int32_t* lane_out_d_ = nullptr;   // [kMaxLanes][1 + kSpecMax]: the sampler's results
  int32_t* lane_out_h_ = nullptr;   // pinned [kMaxLanes][1 + kSpecMax]: batched sampled accept results
  Logprobs *lane_lp_d_ = nullptr, *lane_lp_h_ = nullptr;
  int32_t* lane_top_h_ = nullptr;  // pinned [batch_rows_]: every row's greedy token
  struct LaneGraph {
    cudaGraphExec_t exec = nullptr;
    uint64_t used = 0;
  };
  uint64_t lane_calls_ = 0, lane_misses_ = 0, lane_captures_ = 0, lane_evictions_ = 0;
  std::map<std::vector<int>, LaneGraph> lgraphs_;  // batched verify graphs by the lanes' layout
  void lane_bind(int z);    // the members <-> lane z's sequence (a parked one; again: back)
  template <class F>
  void each_lane(F&& f) {  // f(z, r0, k) with lane z bound
    for (int z = 0; z < int(lanes_.size()); z++) {
      lane_bind(z);
      try {
        f(z, lanes_[z].r0, lanes_[z].k);
      } catch (...) {
        lane_bind(z);
        throw;
      }
      lane_bind(z);
    }
  }
  void lanes_draft(const int32_t* lanes, int n, bool expose = false);
  void lanes_verify_body(int R, int topk_mode);
  void lanes_graph(const std::vector<int>& key, const std::function<void()>& body);
  void lane_commit_body(int n);
  // up to the copy into io_ti / io_tl; ext: the last ext rows' tokens from h_io_ (src 1 / 2: after the drafts)
  void verify_launch(const int32_t* ids, int k, int topk, int src, int sk = 0, int ext = 0);
  int mtp_draft_launch(int32_t next, int D);  // returns the D drafted (fewer near max_tokens); the drafts in mtp_out_d_
  void dflash_draft_launch(int32_t anchor);   // drafts in df_out_
  void spec_default_drafter();  // DFlash 2 D 7 / MTP D 3 / none, or QWEN4_SPEC
  void spec_launch() {  // a step's draft and verify for spec_last_
    spec_draft_launch(true);
    spec_verify_launch();
  }
  void launch_ahead();        // spec_launch, not launched when the KV pool is out of pages
  // The draft: its drafter and D in spec_src_ / spec_dd_, the drafts copied to io_drafts(); adapt: a single
  // sequence's step (spec_launch), its depth from adapt_depth (QWEN4_SPEC_ADAPT).
  void spec_draft_launch(bool adapt = false);
  void spec_verify_launch();  // the verify (and the sampler) of the drafted step
  // QWEN4_SPEC_CHAIN: the next step's DFlash 2 draft launched behind this step's sampler, before the host has read its
  // result: the anchor and the position come from the sampler's output on the device, the drafter's rows of all the
  // verified tokens go into its ring beside the sampler (those past the accepted ones are overwritten before they are
  // read), and the recurrent states are committed beside the draft.
  bool chain_ok(int k);
  void chain_launch(int k);
  bool chain_on_ = [] {
    const char* e = getenv("QWEN4_SPEC_CHAIN");
    return !(e && *e && atoi(e) == 0);
  }();
  bool chain_ = false;    // the step in flight has the next one's draft behind it
  bool chained_ = false;  // the next step's draft is launched (its result in chain_h_)
  // The front of the next verify (QWEN4_SPEC_FRONT): the embedding, the n-gram rows and layer 0 of the anchor and all the
  // drafts, launched behind a chained draft, before the host has its result: the GPU works while the host chooses the
  // depth and launches the rest for the first k rows (a row's values depend on no other row's). Copy 1 - par_ of layer
  // 0's states and of the last ids is then after all the rows, so a step that keeps its k < kBlock rows commits them.
  bool front_ = false;       // launched
  bool front_long_ = false;  // the pending verify's front had more rows than the verify
  int part_ = 0;             // run(): 0 all layers, 1 the front, 2 the rest
  bool front_on_ = [] {
    const char* e = getenv("QWEN4_SPEC_FRONT");
    return !(e && *e && atoi(e) == 0);
  }();
  void front_launch();
  void front_commit_body(int n);
  struct ChainOut {
    int32_t drafts[Qwen4DFlash2::kDraft];
    float conf[Qwen4DFlash2::kDraft];
    int32_t seq;  // the drafts posted (df_post)
    int32_t step, out[1 + kSpecMax];  // the steps whose result was posted (df_chain), the last: count, tokens
  }* chain_h_ = nullptr;  // (pinned, mapped)
  int32_t* chain_d_ = nullptr;
  int32_t chain_n_ = 0;  // the drafts launched
  cudaEvent_t ev_chain_ = nullptr;
  void chain_wait(int32_t& count);
  void smp_set(const Sampling& smp);  // the spec_* sampling settings
  bool smp_dev() const {  // the step's tokens come from the device's sampler (else the host compares top-1)
    return spec_temp_ > 0.f || penalized() || smp_.biased || smp_.logprobs >= 0 || smp_.masked;
  }
  bool penalized() const { return smp_.presence != 0.f || smp_.frequency != 0.f; }
  // The sampler after k rows of logits in logits_ (bias, top-k lists, penalties, the accept of the D drafts at
  // `drafts`, counts, logprobs), results copied to io_ti() (count, tokens) and lp_h_; first_pos: the position of row
  // 0's token.
  void sample_launch(int k, const int32_t* drafts, int D, int first_pos, bool screened = false,
                     bool posted = false);  // (posted: chain_launch, behind it, sends the result to the host)
  void sample_read(int m);  // the logprobs of the first m tokens of the step read, into lp_last_
  int32_t sample_next(const int32_t* ids, int n);  // runs ids, the next token by the sampling set
  // MTP: T rows (hidden streams hin [T][8192], tokens ids [T], cells from *mtp_pos_d_); row >= 0: then the head mixer,
  // the lm_head and the greedy draft of that row into top_i_[0], its output streams into mtp_hprev_.
  void mtp_run(const float* hin, const int32_t* ids, int T, int row, const qw4::Rows* batch = nullptr);
  bool mtp_draft_lanes(int depth, bool expose);
  void mtp_flush(int32_t next);  // fills the kept rows (eager), `next` the token after the last one
  void mtp_draft_body(int T, int D);
  void commit_body(int n, bool pos = true);
  // Runs body once eagerly, then (the next call with the key) captured into a CUDA graph of m and replayed.
  // (st: the stream a captured body is launched on; the first, eager run is on s_)
  void graph_run(std::map<int64_t, cudaGraphExec_t>& m, int64_t key, const std::function<void()>& body,
                 cudaStream_t st = nullptr);
  void drop_pending();  // an uncommitted verify block is dropped (pos_d_ back to pos_)
  bool graphs_off() const;
  float* conv_st(int gi, int c) { return conv_all_[c] + size_t(gi) * kConvSt; }
  size_t ssm_layer_bytes() const { return kSsmSt * (ssm_type_ == qw4::SsmType::kF32 ? 4 : 2); }
  void* ssm_st(int gi, int c) { return ssm_all_[c] + size_t(gi) * ssm_layer_bytes(); }
  // -> x_ (sub-layer input, also in xq_), lo_ (inject logits); normed: xn_ / xq_ hold the RMSNorm already.
  void hc_pre(const Layer& L, bool attn, int T, bool normed);
  // One token: a residual update fused into hc down, then hc_up_fused. y: the dense output (y_), or the experts'
  // weighted sum (ym_) with sh / sg the shared expert and its gate logit.
  bool hc_fusable(const Layer& L, bool attn, int T) const;
  void hc_pre_fused(const Layer& L, bool attn, const float* y, const float* sh = nullptr, const float* sg = nullptr);
  // Few tokens (T < 256): the update of the sub-layer before and the read in 2..3 kernels (hc.cu).
  bool hc_quick(const LinearGg& down, const LinearGg& up, int T) const;
  // guess: also the read of this layer's FFN, for guess_experts
  void hc_quick_read(const LinearGg& down, const LinearGg& up, const float* norm, int T, qw4::HcRead r = {},
                     int guess = -1);
  // A guess of layer i's experts, made while its attention or GDN runs (stream s3_, QWEN4_MOE_GUESS): the FFN's read of
  // the residual without that sub-layer's update, and the router on it. The guessed experts' weights go to L2 while DRAM
  // has little else to do. Nothing computed depends on the guess.
  static constexpr int kGuessRows = 8;
  bool guess_on(int i, int T) const;
  void guess_experts(int i, int T);
  void guess_join();
  struct Guess {
    float *x = nullptr, *lo = nullptr, *logits = nullptr, *w = nullptr, *lin_ws = nullptr;
    int8_t* q = nullptr;
    float2* ds = nullptr;
    int32_t* ids = nullptr;
    int* now = nullptr;  // the layer routed last
    void* ws = nullptr;
    bool open = false;
  } guess_;
  cudaStream_t s3_ = nullptr;
  cudaEvent_t ev_guess_ = nullptr;
  // The next layer's first weights read into L2 beside the end of this one (stream s4_, QWEN4_L2_AHEAD).
  static constexpr int kAheadRows = 64;
  cudaStream_t s4_ = nullptr;
  cudaEvent_t ev_ahead_ = nullptr;
  bool ahead_open_ = false;
  void weights_ahead(int i, int T);
  float* h2_ = nullptr;  // [kHD]: hc_down_fused's updated h
  float* ym_ = nullptr;  // one token's expert sum (gg_moe_down_sum)
  bool pre_done_ = false;  // the next layer's attention hc_pre already ran (fused into the MoE's update)
  void up_mix(const LinearGg& up, const float* norm, int T);
  void ple_fetch(const Layer& L, int T);
  bool ple_early(int T) const { return rowwise() && T <= vrows_; }  // (the key and value beside the layer before)
  void ple(const Layer& L, int T);
  void gdn(int i, int T);
  void qsa(const Layer& L, State& S, const int* pos, int T, const qw4::Rows* batch = nullptr);
  void bulk_keys(const Layer& L, State& S, const int* pos, int T);  // (qsa's stores alone)
  void moe(const Layer& L, int T, int layer = -1);  // (layer: the routing statistics' row; -1 the MTP's)
  void moe_out(const int32_t* slot, int T, int layer);  // the MoE's residual update (+ rms_quant with next_norm_)
  void moe_one_out(int layer, bool sh_lora);  // (one token: from ym_)
  // the update by the MoE's rows fused with the next read (attention or the output mixer): pre_done_ if so
  bool moe_quick_out(const float* y, const int32_t* slot, const float* ew, int T, int layer);
  const float* next_norm_ = nullptr;

  int max_tokens_ = 0, chunk_ = 0, pos_ = 0;
  int stop_ = -1;  // forward_hidden: the last layer to run
  // The recurrent states in two copies (speculative verify), par_ the committed one: GDN conv [gdn layer][8192][3]
  // and delta-rule [gdn layer][32][128][128], PLE history [8192][9] and the last two ids.
  static constexpr size_t kConvSt = size_t(M::kConvDim) * (M::kConvK - 1);
  static constexpr size_t kSsmSt = size_t(M::kVHeads) * M::kKDim * M::kVDim;
  qw4::SsmType ssm_type_ = qw4::SsmType::kF32;
  float* conv_all_[2] = {};
  uint8_t* ssm_all_[2] = {};
  float* ple_hist_[2] = {};
  int32_t* ple_prev_[2] = {};
  int par_ = 0;
  bool spec_ = false;  // run() is a verify: the recurrent states go to copy 1 - par_, the GDN inputs to v*_
  int pending_ = 0;    // k of the uncommitted verify block (0: none)
  // spec_begin / spec_step
  int spec_kind_ = kNoDraft, spec_dmax_ = 0;  // the drafter and its D (spec_set_drafter)
  int spec_k_ = 0;               // the launched step's verify rows (0: none in flight), its drafter
  int spec_src_ = 0, spec_dd_ = -1;  // the drafted step's drafter and D (-1: not drafted)
  int32_t spec_last_ = -1;       // the last token returned (the next step's first verify token)
  // The MTP's drafts per step: at most kMtpDepth without a depth in QWEN4_SPEC, each step's by adapt_depth as DFlash
  // 2's below; masked and batched steps take a fixed depth, kMtpFixed at most (QWEN4_SPEC_ADAPT=0: the whole depth).
  static constexpr int kMtpDepth = 5, kMtpFixed = 3;
  // QWEN4_SPEC_ADAPT (a single sequence's steps; DFlash 2's here): the verify depth of each step from the sequence's
  // drafts so far. Each drafted step's 7 drafts are kept until the output shows how many of them led it (L, the
  // drafts' counterfactual accept length: the sampling is keyed by position, so the output does not depend on the
  // depth); S[j] is a moving average of [L > j]. A step takes the D (0..spec_dmax_) of the most tokens per expected
  // time, (1 + S[0] + .. + S[D - 1]) / T(D); D = 0 drafts nothing but every kAdaptProbe-th such step (a probe).
  struct AdaptRec {
    int32_t d[kSpecMax];
    float c[kSpecMax] = {};
    int next = 0, k = 0;  // the position of the token compared next with d[k]
  };
  // The tokens after an earlier occurrence (m tokens long) of those that end at a step's anchor (ext_look)
  struct Look {
    int32_t tok[kSpecMax];
    int n = 0, m = 0;     // (n 0: none)
    int next = 0, k = 0;  // as AdaptRec's
  };
  struct Adapt {
    float S[kSpecMax] = {};
    int zero = 0;  // D = 0 steps in a row
    float out = 0.f;  // a moving average of the tokens outside the draft vocabulary's window
    bool init = false;
    std::vector<AdaptRec> recs;
    std::vector<Look> looks;
  };
  Adapt ad_;
  bool adapt_on_ = [] {
    const char* e = getenv("QWEN4_SPEC_ADAPT");
    return !(e && *e && atoi(e) == 0);
  }();
  static constexpr int kAdaptProbe = 4;
  bool spec_probe_ = false;  // the drafted step's drafts are all kept (io_drafts) for the depth estimate
  int spec_dpos_ = 0;        // the drafted step's anchor position
  // T(D) of a step (ms): the prior table plus the moving average of (measured - prior) over the steps of any D (the
  // host's time between the steps, a longer context; the table's shape is kept)
  float adapt_off_ = 0.f;
  // With experts in host memory: the steps' cost of reading them. Per step, (measured - prior) = off + tau * n
  // (n: the RAM experts the step read, counted on the GPU; least squares with forgetting, tau's prior kAdaptTau0),
  // and T(D) adds tau * rho * (D + 1) (rho: RAM experts read per verify row, a moving average; about constant over D).
  static constexpr float kAdaptTau0 = 0.031f;  // (ms per expert read from RAM, RTX 5090 PCIe 5, the steps blocked)
  float adapt_tau_ = kAdaptTau0, adapt_rho_ = 0.f;
  float adapt_w_ = 0.f, adapt_sn_ = 0.f, adapt_snn_ = 0.f, adapt_sx_ = 0.f, adapt_snx_ = 0.f;
  float adapt_px_ = 0.f;  // (the step's measured - prior, waiting for its n)
  int adapt_pd_ = -1;
  void adapt_cost(float x, int D, int n);
  int adapt_hist_[8] = {}, adapt_lh_[8] = {};  // (QWEN4_ADAPT_LOG: the depths chosen, the L seen)
  double adapt_last_sync_ = 0.0;  // (seconds; 0: the step before was not launched ahead)
  int64_t graph_new_ = 0;          // graph_run's eager first runs and captures (a step with one is not timed)
  bool adapt_fresh_ = false;        // the step launched ahead ran or captured a graph the first time
  // The depth chosen after the draft (DFlash 2, QWEN4_SPEC_CONF, default 1): the drafter's own chances of its drafts,
  // corrected by how often drafts of about that chance were right (bins, decayed, kept across requests), and T(D). The
  // host waits for the draft; the tokens do not depend on the depth.
  static constexpr int kConfBins = 12;
  bool conf_on_ = [] {
    const char* e = getenv("QWEN4_SPEC_CONF");
    return !(e && *e && atoi(e) == 0);
  }();
  float conf_ok_[kConfBins] = {}, conf_n_[kConfBins] = {};
  static int conf_bin(float c);
  float conf_rate(float c) const;
  void conf_seen(float c, bool ok);
  int conf_depth(const float* c, int dmax);  // (and spec_ext_ with its tokens)
  int adapt_depth();                         // the next step's D (the policy above)
  // a step's result (Dd drafts, m tokens) into ad_, its time into T(D) (D -1: not timed)
  void adapt_record(const int32_t* out, int m, double now, int D, int Dd);
  // QWEN4_SPEC_EXTEND (the 27B engine's P3-41): a single sequence's drafted step that copies its context gets up
  // to ext_max_ more verify rows after its drafts (kSpecMax rows in all): the prompt-lookup continuation of the latest
  // earlier occurrence (3..kExtMatchMax tokens) of the tokens ending at the anchor, past the drafts' positions. It is
  // still a chain, so the accept stays position-keyed on the target's draws (lossless). Host-side: an n-gram index
  // over hist_ (direct-mapped: the latest end of a 3- and an 8-token key; a candidate is checked against hist_), and
  // the rule of the 27B engine (ext_plan / ext_result); where the depth is chosen after the draft (conf_on_), the rows
  // are chosen with it (conf_depth). Not for masked steps, logprobs or batched lanes.
  static constexpr int kExtStartMatch = 8, kExtMinMatch = 3, kExtMatchMax = 16, kExtTabBits = 21;
  int ext_max_ = [] {
    const char* e = getenv("QWEN4_SPEC_EXTEND");
    return e && *e ? std::max(0, atoi(e)) : 24;
  }();
  int spec_ext_ = 0;                  // the launched step's continuation rows (after its spec_dd_ drafts)
  int verify_ext_ = 0;                // (verify_body: rows of h_io_[1 + k - 1 - ext ..] copied after the drafts)
  int32_t ext_tok_[kSpecMax] = {};    // their tokens
  bool ext_reach_ = false;            // the last step accepted all its rows
  int ext_prev_ = 0, ext_wait_ = 0, ext_fails_ = 0;  // the last step's rows; the back-off
  // the next extended step's rows at most: kExtFirst, doubled after a step that accepted all of them, else kExtFirst
  // again (wider rows cost more on the MoE: partial hits on 24 rows lost about 1.5% on JSON, where 8 rows gained)
  static constexpr int kExtFirst = 8;
  int ext_win_ = kExtFirst;
  // [2^kExtTabBits]: the 3- and 8-token keys' latest end in hist_, as ext_gen_ << 32 | end (an earlier generation's
  // entry, from another sequence or a longer history, counts as none: a step's rows depend on hist_ alone)
  std::vector<uint64_t> ext_tab_[2];
  size_t ext_indexed_ = 0;            // hist_[0..ext_indexed_) indexed
  uint32_t ext_gen_ = 0;              // the indexing's generation (0: none yet)
  int64_t ext_match(int* m);          // the end in S of the latest earlier occurrence, its length (up to 16)
  int64_t ext_find();
  // conf_depth's: the lookup of the step's anchor, and how often such a token was the output's when those before it
  // were, by the length matched so far (decayed, kept across requests), for every lookup of a drafted step
  Look look_;
  static constexpr int kLookBins = 7;
  float look_ok_[kLookBins] = {}, look_n_[kLookBins] = {};
  static int look_bin(int m) { return m < 5 ? 0 : m < 8 ? 1 : m < 12 ? 2 : m < 16 ? 3 : m < 24 ? 4 : m < 32 ? 5 : 6; }
  void ext_look();
  int ext_plan(int D);                // the next step's rows (ext_tok_) for D drafts
  void ext_result(int D, int E, int m);
  void ext_reset() {
    ext_reach_ = false, ext_prev_ = ext_wait_ = ext_fails_ = 0, ext_indexed_ = 0, ext_win_ = kExtFirst;
  }
  int spec_left_ = 0;            // tokens the steps may still output (max_new; INT32_MAX: no limit)
  float spec_temp_ = 0.f, spec_topp_ = 1.f, spec_minp_ = 0.f;  // the sampling of the spec steps
  int spec_topk_ = 64;
  uint64_t spec_seed_ = 0;  // the draws: keyed by (seed, the token's sequence index)
  Sampling smp_;                    // the rest of the settings (penalties, logprobs, bias, until, ignore_eos)
  int last_block_ = 0;
  int32_t* spec_out_d_ = nullptr;  // [1 + kSpecMax]: the sampled step's count and tokens
  uint32_t* counts_d_ = nullptr;   // [kVocab]: the penalty counts
  int32_t* bias_ids_d_ = nullptr;  // [kMaxBias]: the logit bias
  float* bias_vals_d_ = nullptr;
  int32_t* eos_d_ = nullptr;       // [2]: kEos
  uint32_t* mask_host_ = nullptr;  // pinned [kMaskRows][kMaskWords] (mask_rows)
  uint32_t* mask_dev_ = nullptr;   // the device copy of a step's rows
  int bias_n_ = 0, bias_eos_before_ = 0;
  Logprobs* lp_d_ = nullptr;       // a step's logprobs (device), copied to lp_h_ (pinned), read into lp_last_
  Logprobs* lp_h_ = nullptr;
  Logprobs lp_last_{};
  // Committed tokens by position (prefix_begin); pend_src_: the verify block's source (verify_body's src).
  std::vector<int32_t> hist_;
  int pend_src_ = 0;
  bool mtp_keep_ = true;         // forward / commit keep their rows for the MTP (off while spec steps use DFlash 2)
  // The verify block's GDN inputs per GDN layer (replayed by commit): raw conv inputs [gl][vrows_][8192],
  // q / k [gl][vrows_][16][128], v [gl][vrows_][32][128], g / beta [gl][vrows_][32] (a batched step: lane z's rows
  // from its r0).
  float *vraw_ = nullptr, *vq_ = nullptr, *vk_[2] = {}, *vv_[2] = {}, *vg_[2] = {}, *vb_[2] = {};
  std::map<int64_t, cudaGraphExec_t> vgraphs_, cgraphs_;  // verify graphs by (k, topk, copy), commit graphs by (n, copy)
  // MTP
  bool mtp_ = false;
  Layer mtp_l_;
  State mtp_st_;
  LinearGg mtp_we_, mtp_wh_;  // eh_proj's two column halves [2048][2048]: the embedding's, the hidden streams'
  LinearGg mtp_head_down_, mtp_head_up_;
  // The draft vocabulary: the ids the drafters choose from, a window of the lm_head (and of DFlash 2's codebooks) or
  // all of it. The ids of common English and code words come first in the tokenizer, those of other languages after
  // them, and the special tokens last: those kDvLead rows are in memory once more before row 0, so that the window is
  // one contiguous matrix, the leading kDvLead + dv_win_ rows, read in place. A sequence drafts from the window while
  // it hardly outputs an id outside (Adapt::out), else from the whole vocabulary (QWEN4_MTP_VOCAB).
  static constexpr int kDvLead = 512, kDvWindow = 98304;
  static constexpr int kDvRough = 256;  // DFlash 2's candidates: the ids a row whose logits are computed in full
  static constexpr float kDvAlpha = 0.01f, kDvOut = 0.0125f, kDvCap = 0.04f;
  int dv_win_ = kDvWindow;  // the window's ids without the lead (0: always the whole vocabulary)
  bool dv_fixed_ = false;   // (the window whatever the output)
  bool dv_full_ = true;     // the draft being launched takes the whole vocabulary
  bool dv_wants_full() const { return !dv_win_ || (!dv_fixed_ && ad_.out > kDvOut); }
  void dv_full_lanes();     // (one draft for every lane: the whole vocabulary if a lane wants it)
  int dv_lead() const { return dv_full_ ? 0 : kDvLead; }
  LinearGg dv_head() const;               // the rows of the lm_head to draft from
  void dv_seen(const int32_t* t, int n);  // tokens of the sequence, into Adapt::out
  std::string model_file_;
  const float *mtp_enorm_ = nullptr, *mtp_hnorm_ = nullptr, *mtp_head_norm_ = nullptr;
  float* mtp_hin_ = nullptr;     // [max(chunk_, kSpecMax)][8192]: the kept rows' main hidden streams
  float* mtp_hv_ = nullptr;      // [kSpecMax][8192]: a verify block's rows, into mtp_hin_ at its commit (a dropped
                                 // block leaves the kept rows as they were, for its redraft)
  float* mtp_hprev_ = nullptr;   // packed inputs, then the last output streams per lane for the next chain step
  int4 *mtp_meta_h_ = nullptr, *mtp_meta_d_ = nullptr;  // pinned/device per-lane kept rows, cell, anchor, packed lane/offset/depth
  int32_t* mtp_tok_d_ = nullptr;   // [max(chunk_, kSpecMax)]: the kept rows' tokens (the last one set by flush / draft)
  int32_t* mtp_chain_d_ = nullptr; // packed input tokens
  int32_t* mtp_out_d_ = nullptr;   // drafts in lane order
  int* mtp_pos_d_ = nullptr;
  int mtp_cell_ = 0, mtp_rows_ = 0;  // the kept rows: first cell, count
  int mtp_draft_rows_ = 0;  // the rows the last MTP draft took (drop_pending keeps them again for the step's redo)
  std::map<int64_t, cudaGraphExec_t> mgraphs_;  // draft graphs by (rows, D, dv_full_)
  // DFlash 2
  using DF = Qwen4DFlash2;
  struct DfLayer {
    const float *in_norm = nullptr, *post_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr;
    const float *attn_base = nullptr, *mlp_base = nullptr;  // [2][2][2048]
    const bf16 *attn_kproj = nullptr, *mlp_kproj = nullptr;  // [512][2048] (BF16 as stored)
    LinearGg qkv, o, gate_up, down;  // Q8_0 (rounded at load): [2560][2048], [2048][2048], [12288][2048], [2048][6144]
  };
  bool dflash_ = false;
  qw4::DfRingType df_ring_type_ = qw4::DfRingType::kF16;
  size_t df_ring_elem_bytes() const {
    return df_ring_type_ == qw4::DfRingType::kF32 ? 4 : 2;
  }
  DfLayer df_l_[DF::kLayers];
  LinearGg df_fc_, df_ctx_kv_;          // Q8_0: [2048][10240], [5 x 512][2048] (the layers' k | v)
  const bf16* df_hproj_ = nullptr;      // [256][2048]
  const bf16 *df_pred_ = nullptr, *df_succ_ = nullptr;  // the codebooks' row 0, kDvLead rows before it as the lm_head's
  const float *df_hnorm_ = nullptr, *df_norm_ = nullptr;
  int df_tap_[M::kLayers + 1] = {};  // layer i's attention input is context feature df_tap_[i] (-1: none)
  int df_rows_ = 0;                  // rows of the context buffers: max(kSpecMax, min(chunk_, kWindow))
  void *df_ring_k_ = nullptr, *df_ring_v_ = nullptr;  // [layer][kRing][2][128] (FP16; QWEN4_DF_RING=fp32: FP32)
  float *df_taps_ = nullptr;  // [df_rows_][10240]: the context features of the rows still to write
  float *df_ctx_ = nullptr, *df_kv_ = nullptr;  // [df_rows_][2048], [df_rows_][2560]
  int8_t* df_xq_ = nullptr;   // q8_1 activations of the drafter's products ([df_rows_][10240] at most)
  float2* df_xds_ = nullptr;
  void df_mm(const LinearGg& l, const float* x, int64_t ld, int T, float* y, cudaStream_t st = nullptr);  // q8_1 of x, then y = x . W^T
  int32_t* df_ids_ = nullptr;  // [8]: the anchor, mask x 7
  int32_t* df_lids_ = nullptr;  // a batched step's blocks (df_draft_lanes_body: nd + 1 rows each when trimmed)
  float *df_x_ = nullptr, *df_hn_ = nullptr, *df_hc_ = nullptr, *df_coef_ = nullptr, *df_qkv_ = nullptr, *df_q_ = nullptr,
        *df_ao_ = nullptr, *df_y_ = nullptr, *df_gu_ = nullptr, *df_act_ = nullptr;  // block rows
  float *df_hp_ = nullptr, *df_cv_ = nullptr, *df_lat_ = nullptr;
  int32_t *df_ci_ = nullptr, *df_out_ = nullptr;
  float *df_conf_ = nullptr, *df_conf_h_ = nullptr;  // the drafts' shares of their candidates (device, pinned)
  float* df_ws_ = nullptr;  // the attention's key splits, the top-16's chunks
  std::map<int64_t, cudaGraphExec_t> dgraphs_;  // the context writes of commit(n) by n (key n), the draft (key 0;
                                                // its variants: dflash.cc)
  void df_alloc();
  void df_tap(int i, int T);  // in run(): layer i's attention input as a context feature (the last df_rows_ rows)
  void df_ctx(int n, int r0 = 0, int back = 0);
  void df_ctx_proj(int n, cudaStream_t st = nullptr);
  void df_ctx_store(int r0, int n, int back = 0);  // the context of n kept rows (positions *pos_d_ - back - n ..)
  void df_draft_body(bool chained = false);
  int df_draft_lanes_body(int nd);    // (lanes.cc's batched step: every lane's block)
  // Vision
  struct MmSpan {
    int start, gh, gw, row;  // positions start .. start + gh * gw - 1, rows of mm_ from row (-1: none yet)
    int len() const { return gh * gw; }
  };
  bool vision_ = false;
  VisionWeights vis_w_;
  int image_max_pixels_ = 4194304, image_tokens_ = 16384;
  void* vis_ws_ = nullptr;
  size_t vis_ws_bytes_ = 0;
  bf16* mm_host_ = nullptr;  // pinned [image_tokens_][kHidden] image embeddings
  bf16* mm_ = nullptr;       // its device (UVA) pointer
  std::vector<MmSpan> mm_spans_;
  int32_t* mm_ids_d_ = nullptr;  // [chunk_]: a chunk's embedding rows (>= kVocab: image table rows)
  bool mm_chunk_ = false;        // the chunk run() runs has image rows
  int* mrope_tab_ = nullptr;     // [max_tokens_][3]: M-RoPE positions (written up to the last image's end)
  int* mrope_lim_ = nullptr;     // [2]: the last image's end, the delta after it
  int mrope_cap_ = 0;            // mrope_tab_'s positions
  qw4::Mrope mrope() const { return {mrope_tab_, mrope_lim_}; }
  std::vector<void*> host_allocs_;  // (pinned: VISION=host weights, the image table)
  cudaStream_t s_ = nullptr, s2_ = nullptr;  // s2_: independent work beside s_ (fork / join)
  cudaStream_t sp_ = nullptr;                // QWEN4_PLE_IO=ssd: the PLE rows' fetch (ple_fetch)
  cudaEvent_t ev_pfork_ = nullptr, ev_pjoin_ = nullptr;
  cudaEvent_t ev_fork_ = nullptr, ev_join_ = nullptr;
  void fork();
  void join();
  std::vector<void*> allocs_;
  size_t dev_bytes_ = 0, table_bytes_ = 0, free_at_start_ = 0;  // (memory_report, device_memory)
  // (memory_report) dalloc's bytes by pool (kPoolWeights..) and item; dtag() names what the next dalloc's are for
  enum { kPoolWeights, kPoolKv, kPoolState, kPoolAct, kPools };
  int dpool_ = kPoolWeights;
  const char* ditem_ = "main model";
  std::map<std::string, size_t> dmem_[kPools];
  void dtag(int pool, const char* item) { dpool_ = pool, ditem_ = item; }
  std::vector<Layer> layers_;
  std::vector<State> st_;
  const uint8_t* embed_ = nullptr;  // token_embd, rows of ggml type embed_type_ on the device
  int64_t embed_row_bytes_ = 0;
  int embed_type_ = 0;
  const float* out_norm_ = nullptr;
  // QWEN4_HEAD_SCREEN: the sampler's top k of up to 8 rows through the head's high bits (kernels.h, head_topk).
  HeadBits head_hi_;  // (from row 0; kDvLead rows before it, as lm_head_)
  void* head_ws_ = nullptr;
  bool head_screen(int k) const {
    return head_hi_.hi && k <= 8 && !lm_head_.lora && !lanes_on_ && !smp_.biased && !smp_.masked && smp_.logprobs < 0;
  }
  LinearGg out_down_, out_up_, lm_head_;
  std::unique_ptr<LoraSet> lora_;  // (QJET_LORA; null: no adapters)
  Pool lora_pool_{"lora"};
  void* lora_ws_ = nullptr;
  void load_lora(const std::string& spec);
  void* table_host_ = nullptr;      // the n-gram table, mapped pinned host memory
  const uint8_t* table_ = nullptr;  // its device pointer (QWEN4_PLE_IO=ssd: the rows of one forward, stage_host_)
  int64_t table_row_bytes_ = 0;
  int table_type_ = 0;  // (the n-gram table's ggml type: qw4::gg_row_bytes)
  // QWEN4_PLE_IO=ssd: the table stays in its file (ple_io.h); the rows' decode reads the staging rows in order.
  std::unique_ptr<PleIo> ple_io_;
  std::string table_path_;  // (set by load_table)
  int64_t table_offset_ = 0;
  int32_t* iota_d_ = nullptr;
  unsigned* ple_seq_d_ = nullptr;
  void ple_hint(const int32_t* ids, int n);
  qw4::PleIds ple_ids_{};
  int* pos_d_ = nullptr;            // pos_ on the device (the kernels read the position from here)
  int* pos_last_d_ = nullptr;       // the position of a bulk pass's last row (its last layer, run)
  // Parking areas (seqs.cc)
  struct Region {
    void* p;
    size_t bytes;
  };
  struct SeqHost {  // a sequence's host state (seq_exchange)
    int pos = 0;
    std::vector<int32_t> hist;
    std::vector<int> pt;
    std::vector<MmSpan> spans;
    std::vector<int32_t> plan;  // (the checkpoints its prefill still has to save)
    int mtp_cell = 0, mtp_rows = 0;
    bool mtp_keep = true;
    Sampling smp;
    int32_t spec_last = -1;
    int spec_left = 0, spec_topk = 64, bias_n = 0, bias_eos_before = 0, last_block = 0;
    float spec_temp = 0.f, spec_topp = 1.f, spec_minp = 0.f;
    uint64_t spec_seed = 0;
    Logprobs lp_last{};
    Adapt ad;
  };
  enum AreaKind { kFree, kParked };
  struct Area {
    AreaKind kind = kFree;
    char* dev = nullptr;  // area_bytes_: seq_regions' bytes one after the other
    SeqHost h;
  };
  std::vector<Area> areas_;
  size_t area_bytes_ = 0;
  struct Ckpt {
    SeqHost h;             // h.hist: its tokens; h.pt: its pages (ceil(pos / kPageTokens), a reference each)
    int slot = -1;         // ckpt_slots_[slot]: its seq_regions as an area holds them
    uint64_t last_use = 0;
    std::vector<int> hp;   // QJET_KV_RAM_GIB: its pages moved to host RAM (kvh_page), h.pt then empty
    int pos() const { return h.pos; }
    const std::vector<int32_t>& tokens() const { return h.hist; }
    const std::vector<int>& kv_pages() const { return h.pt; }
  };
  CheckpointList<Ckpt> ckpts_;
  StateSlots ckpt_slots_;        // pinned [area_bytes_] each
  std::unique_ptr<DiskCache> disk_;  // (null: no prefix cache on disk)
  std::vector<int32_t> plan_;    // checkpoint positions of the running prefill (ascending)
  int ckpt_interval_ = 8192;     // CHECKPOINT_INTERVAL
  std::vector<uint16_t> page_refs_;  // per pool page: the sequences, parked sequences and checkpoints holding it
  std::vector<Region> seq_regions() const;
  void alloc_areas();  // (alloc_context: before the KV is fitted to the free memory)
  void seq_exchange(SeqHost& h);
  void seq_quiesce();
  void seq_upload();
  Area& parked(int a);
  void area_copy(Area& A, bool to_area);  // the running sequence's device state -> A (or back)
  void area_free(Area& A, bool pages);     // (pages: its pages back to the pool)
  // The least recently used checkpoint; false: none. pages (a page is needed): with QJET_KV_RAM_GIB, a checkpoint on
  // the device moves its pages to host RAM first, else one on the device is dropped (one in RAM frees no page).
  // drop false: only a move to host RAM (false when none is possible).
  // pages: a checkpoint whose pages the running and parked sequences all hold too is skipped (it would free none).
  bool evict_one(bool pages = true, bool drop = true);
  // QJET_KV_RAM_GIB: KV pages in pinned host memory, in chunks of kKvhChunk pages allocated as needed up to the budget.
  static constexpr int kKvhChunk = 32;
  std::vector<char*> kvh_chunks_;
  std::vector<int> kvh_free_;
  size_t kvh_budget_ = 0, kvh_page_bytes_ = 0;
  int64_t kvh_moved_ = 0, kvh_back_ = 0;  // checkpoints moved to RAM, brought back
  char* kvh_page(int i) const { return kvh_chunks_[i / kKvhChunk] + size_t(i % kKvhChunk) * kvh_page_bytes_; }
  bool kvh_take(int n, std::vector<int>& out);  // n host pages (false: over the budget)
  void page_xfer(int p, char* host, bool to_host);  // a KV page's every layer <-> host, on s_
  Ckpt& ckpt_upload(Ckpt& c);  // its pages back from RAM (KvFull: they stay there); c's place in ckpts_ after it
  int take_area();   // a free area, -1: none
  void save_ckpt(const char* area, const SeqHost& h);  // the state in `area` (null: the running sequence's)
  void restore_ckpt(Ckpt& c);
  int ckpt_pages() const;  // pages only checkpoints hold
  struct DiskMeta;
  void load_ckpt(const DiskEntry& e);  // into a checkpoint, unless there is no room for it
  int ckpt_count() const { return ckpts_.size(); }
  int prefill_cut(int T, bool last) const;  // a chunk's length from pos_ (T at most), given the planned checkpoints
  // A planned checkpoint inside a chunk (seqs.cc).
  static constexpr int kSnapTail = 128;  // rows after it at most, when the chunk is longer than df_rows_
  bool snap_on_ = true;                  // QWEN4_SNAP=0: a chunk ends at every checkpoint
  int snap_ = 0;                         // the running chunk's row of the checkpoint inside it
  bool snap_ok(int r, int T) const;
  int snap_row(int T) const;
  void snap_save(const int32_t* ids, int T);
  void prefill_done();                     // after a prefill chunk: the planned checkpoint at pos_, if any
  void mtp_trim();  // the MTP's kept rows of a prompt chunk but its last one run now (at most kSpecMax kept)
  // The paged KV: the attention layers' (and the MTP's) K / V, indexer keys and pooled groups live in a pool of
  // pool_pages_ pages of qw4::kPageTokens cells; the running sequence's page table pt_ (a page per kPageTokens
  // positions, the same page in every layer), mirrored in pt_host_ (pinned) and pt_d_ (device, fixed: the graphs
  // hold it). ensure_pages(end): the table covers positions < min(end + 2 kSpecMax, max_tokens_) (KvFull when the
  // pool is out of pages); release_pages: the running sequence's pages back to the pool.
  void ensure_pages(int end);
  void release_pages();
  int page_alloc();  // a free page (checkpoints evicted if needed; KvFull: none), one reference
  void page_ref(int p) { page_refs_[p]++; }
  void page_unref(int p);
  void page_copy(int dst, int src);  // every layer's cells of page src -> page dst
  int pool_pages_ = 0;
  std::set<int> free_pages_;  // (the lowest taken first: the pages at the top stay free for kv_shrink)
  std::vector<int> pt_;
  int* pt_host_ = nullptr;
  int* pt_d_ = nullptr;
  int32_t* zeros_ = nullptr;        // [kMoeVecMax] expert ids 0: the shared expert through gg_moe_*
  // pinned: the tokens of a step [max(chunk_, kSpecMax)], then top-k ids [kSpecMax * 64], logp [kSpecMax * 64], the
  // MTP's first cell [1], the position commit sets [1] (its own: the commit graph reads it after commit() returned)
  int32_t* h_io_ = nullptr;
  int io_ids_ = 0;                  // h_io_ offset of the top-k ids
  int32_t* io_ti() { return h_io_ + io_ids_; }
  float* io_tl() { return reinterpret_cast<float*>(h_io_ + io_ids_ + kSpecMax * 64); }
  int32_t* io_pos() { return h_io_ + io_ids_ + 2 * kSpecMax * 64; }
  int32_t* io_cpos() { return h_io_ + io_ids_ + 2 * kSpecMax * 64 + 1; }
  int32_t* io_drafts() { return h_io_ + io_ids_ + 2 * kSpecMax * 64 + 2; }  // [kSpecMax]: a spec step's drafts
  std::map<int, cudaGraphExec_t> graphs_;  // decode graphs by (k, copy) (null: not captured yet)

  // Activation buffers (chunk_ rows; those of the GDN, QSA, MoE and PLE sub-layers share one allocation)
  int32_t* ids_d_ = nullptr;
  float *x_ = nullptr, *h_ = nullptr, *xn_ = nullptr, *rinv_ = nullptr, *lo_ = nullptr, *act_ = nullptr, *gate8_ = nullptr,
        *y_ = nullptr;
  int8_t* xq_ = nullptr;
  float2* xds_ = nullptr;
  void* skinny_ws_ = nullptr;
  size_t skinny_ws_bytes_ = 0;
  // GDN
  float *qkvz_ = nullptr, *gq_ = nullptr, *gk_ = nullptr, *gv_ = nullptr,
        *gg_ = nullptr, *gbeta_ = nullptr, *go_ = nullptr;
  uint8_t* chunk_ws_ = nullptr;
  // QSA
  float *qg_ = nullptr, *qn_ = nullptr, *kn_ = nullptr, *idxk_ = nullptr,
        *idxq_ = nullptr, *idxqn_ = nullptr, *sel_ws_ = nullptr, *attn_ws_ = nullptr;
  int32_t *sel_ = nullptr, *nsel_ = nullptr;
  int8_t* attn_q_ = nullptr;  // (bulk: the output projection's input rows and their scales)
  float* attn_qs_ = nullptr;
  float* lin_ws_[2] = {};  // the fp32 GEMMs' K splits (linear_*w): main stream, side stream
  size_t lin_ws_bytes_[2] = {};
  // MoE
  static constexpr int kMoeVecMax = 16;
  // tokens up to which the routed experts run as gg_moe_* (every token as a decode step would): a verify block's rows,
  // a batched verify's batch_rows_
  int moe_vec_max_ = kMoeVecMax;
  // Passes of at least bulk_min_ tokens (QWEN4_BULK_MIN; 0: never, -1: bulk_init picks): the BF16 residual and
  // block-scaled int8 products of bulk.cu.
  int bulk_min_ = -1;
  bool bulk_ = false;  // (inside such a layer)
  Out out_ = Out::kLast;                  // the rows a pass's output is for
  bool cut_ = false;                      // a bulk pass whose last layer runs for that row only (run)
  int out_row_ = 0;                       // where a pass for its last row left it in x_ / xq_ / xds_
  qw4::FMat bulk_y_, bulk_sh_;            // the sub-layer's output, the shared expert's
  bf16* bulk_h_ = nullptr;
  int8_t* bulk_w_ = nullptr;  // the matrix of the product at hand as int8 rows (gg_q8_to_i8b), its scales
  float* bulk_ws_ = nullptr;
  void bulk_init();
  void bulk_mm(const LinearGg& l, const int8_t* q, const float* qs, int T, float* d);
  qw4::FMat bulk_mm16(const LinearGg& l, const int8_t* q, const float* qs, int T, float* d);
  void bulk_pre(const Layer& L, bool attn, int T);
  float* esum_ = nullptr;  // set: the MoE's output is the tokens' sums in ey_, in these steps (gg_moe_fp4_sum)
  float* ex_dnorm_ = nullptr;    // [kLayers][kExperts]
  bool ex_dnorm_ok_[M::kLayers] = {};
  const float* down_norms(int layer, const uint8_t* const* td);
  int moe_fp4_terms_ = 2;  // QWEN4_MOE_FP4_TERMS: the terms of the activations of NVFP4 experts on FP4 tensor cores
  bool rowwise() const { return lanes_on_ || spec_; }  // (a verify: every row as a decode step's arithmetic)
  float *rlog_ = nullptr, *ew_ = nullptr, *shg_ = nullptr, *sh_ = nullptr,
        *eg_ = nullptr, *eu_ = nullptr, *ey_ = nullptr;
  int32_t *eids_ = nullptr, *emap_ = nullptr, *eslot_ = nullptr;
  int8_t *exq_ = nullptr, *ehq_ = nullptr, *shq_ = nullptr;  // shq_: the shared expert's hidden (side stream)
  float2 *exds_ = nullptr, *ehds_ = nullptr, *shds_ = nullptr;
  int4* etiles_ = nullptr;  // gg_moe_grouped's tile table
  // Routing statistics (QWEN4_ROUTE_STATS=file): counts [2 (decode / verify, prefill)][kLayers][kExperts] and per
  // layer and rows (1..batch_rows_) {distinct experts summed, calls}; a JSON line appended at reset() and close.
  uint32_t* rstat_ = nullptr;
  unsigned long long* runi_ = nullptr;
  std::string rstat_path_;
  void route_stats_dump();
  // PLE
  int32_t* prow_ = nullptr;
  float *pkn_ = nullptr, *pvalv_ = nullptr, *ple_ws_ = nullptr;  // [vrows_]: ple_early's normed keys and values
  float *pemb_ = nullptr, *pval_ = nullptr, *pscore_ = nullptr, *pquery_ = nullptr;
  float *pkeys_ = nullptr, *pkey_ = nullptr;  // the normed gated values: a pass's; a verify's [vrows_], kept for its commit
  // Prefill GEMMs of fp32 activations on tensor cores (the PLE projections, the router): x as BF16
  bf16* xbf_ = nullptr;
  int rlog_ld_ = 0;  // floats from a row of rlog_ to the next
  // Output
  // forward_topk processes positions in chunks even when the batched logits buffer is larger.
  static constexpr int kLogitRows = kMaxBatchRows;
  float* logits_ = nullptr;
  int32_t* top_i_ = nullptr;
  float* top_l_ = nullptr;
};

}  // namespace q27
