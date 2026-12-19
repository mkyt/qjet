// Muse Glimmer 1.5 30B runner: the NVFP4 checkpoint on the device (W4A16 attention / embedding / lm_head through BF16
// GEMMs on weights dequantized per use, the W4A4 MLP on the shared NVFP4 kernels), the KV in two paged pools (the
// global layers' BF16 / FP8 / NVFP4 over the whole context; the sliding layers' BF16 over the last 2,048 positions of
// each sequence, released behind it), several sequences (one running, the others parked: their pages stay where they
// are), the prefix cache (checkpoints: the global pages by reference, the sliding window copied to pinned host
// memory), sampling. The computation is reference/glimmer/model.py's.
#pragma once

#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "../qwen38_27b/draft.h"  // (the DFlash2 drafter, built with Glimmer's dimensions)
#include "glimmer.h"
#include "memory.h"
#include "ops.h"
#include "prefix_cache.h"
#include "safetensors.h"
#include "spec.h"
#include "weights.h"

namespace q27 {

class GlimmerModel {
 public:
  using M = Glimmer30B;
  struct Options {
    std::string model_dir;
    int max_tokens = 32768;     // a sequence's capacity
    int prefill_chunk = 2048;   // tokens per forward chunk at most
    KvType kv = KvType::BF16;   // the global layers' KV (the sliding ones are BF16)
    int max_seqs = 1;           // sequences held at once (MAX_SEQS): the running one and max_seqs - 1 parked
    // The prefix cache: STATE_HOST_CACHE GiB of pinned slots for the checkpoints' sliding windows (allocated as
    // needed; 0: no prefix cache), the interval of the checkpoints inside long prompts (CHECKPOINT_INTERVAL).
    double state_cache_gib = 0;
    int checkpoint_interval = 8192;
    int kv_pool_tokens = 0;     // the global pool (KV_POOL_TOKENS; 0: what the VRAM budget leaves)
    bool fit_max_tokens = false;  // lower max_tokens to what the global pool holds instead of failing (MAX_TOKENS_FIT)
    std::string draft_dir;      // the DFlash2 drafter's checkpoint (empty: no speculative decoding)
  };
  explicit GlimmerModel(const Options& opt);
  ~GlimmerModel();
  GlimmerModel(const GlimmerModel&) = delete;
  GlimmerModel& operator=(const GlimmerModel&) = delete;

  // Drops the running sequence (its pages go back to the pools).
  void reset();
  int pos() const { return seq_.pos; }
  int max_tokens() const { return opt_.max_tokens; }
  // Runs n tokens; for every position (last_only: the last) the top-k next-token log-probs (k <= 64), handed to
  // sink(position, ids, logp).
  void forward_topk(const int32_t* ids, int n, int k,
                    const std::function<void(int, const int32_t*, const float*)>& sink, bool last_only = false);
  // Prompt chunks without logits while more than one chunk of ids is left, at least `budget` tokens; returns the
  // tokens run (the rest goes to forward_topk / forward_sample with the same chunk cuts as one call over all of it).
  int prefill(const int32_t* ids, int n, int budget);
  // Tests: runs n <= prefill_chunk tokens through layers 0..layer of a fresh sequence (dropped after) and copies the
  // residual stream x [n][hidden] to out (layer -1: the normed embedding).
  void forward_hidden(const int32_t* ids, int n, int layer, float* out);

  // Sampling (spec.h's sample_key: the draw of the token at sequence index i is keyed by (seed, i)). temperature <= 0:
  // greedy; top_k 1..64 (others 64); top_p, min_p; presence / frequency: OpenAI's penalties by the output counts
  // (penalty_init, then the sampled tokens); logprobs >= 0: the token's logprobs with that many top entries
  // (logprobs()); masked: the logits are masked by row 0 of mask_rows() first; biased: the logit bias of bias_set.
  struct Sampling {
    float temperature = 0.f;
    int top_k = 64;
    float top_p = 1.f, min_p = 0.f, presence = 0.f, frequency = 0.f;
    uint64_t seed = 0;
    int logprobs = -1;
    bool masked = false, biased = false;
  };
  // Runs ids and samples the token after the last one.
  int32_t forward_sample(const int32_t* ids, int n, const Sampling& smp);
  const Logprobs& logprobs(int lane = -1) const { return last_lp_[lane < 0 ? 0 : lane]; }
  void penalty_init(const int32_t* ids, int n);
  void bias_set(const int32_t* ids, const float* vals, int n, int eos_before);
  static constexpr int kMaskWords = (M::kVocab + 31) / 32;
  static constexpr int kMaskRows = kMaxLanes * kSpecBlock;
  uint32_t* mask_rows() const { return mask_host_; }

  // Several sequences: the running sequence moves to a parking area (seq_park returns it; the engine then has no
  // sequence, as after reset) and back (seq_unpark(a) drops the running sequence and resumes area a's; seq_swap(a)
  // exchanges them). A parked sequence keeps its pages; seq_drop(a) gives them back, seq_suspend(a) first saves it as
  // a checkpoint (with the prefix cache).
  int park_slots() const { return int(areas_.size()); }
  int seq_park();
  void seq_unpark(int a);
  void seq_swap(int a);
  void seq_drop(int a);
  void seq_suspend(int a);

  // Prefix cache (Options::state_cache_gib > 0; otherwise prefix_begin is reset() and returns 0): prefix_begin resets
  // the sequence and restores the deepest checkpoint whose tokens are a prefix of ids[0..n-1) (one token at least is
  // left to run) and returns its length. The prefill of ids[cached..n) that follows saves a checkpoint at each of
  // at[0..nat) in (cached, n) and at the last few multiples of checkpoint_interval. checkpoint() saves the running
  // sequence. A checkpoint holds its global pages (shared by reference; the last, partial one is copied before a
  // restored sequence writes it) and its sliding window in a pinned slot.
  int prefix_begin(const int32_t* ids, int n, const int32_t* at, int nat);
  void checkpoint();
  int cache_grow(int n);  // allocates up to n more slots; returns how many (0: all are)
  // out[12]: lookups, hits, prompt tokens, cached tokens, checkpoints saved, evicted, live checkpoints, free global
  // pages, global pages only checkpoints hold, global pool pages, sliding pool pages, slots allocated.
  void cache_stats(int64_t* out) const;
  std::string memory_report() const;
  void configure();  // re-reads the experiment switches (GLIMMER_GEMV)

  // Speculative decoding with the DFlash2 drafter (a chain of up to 15 drafts verified in one forward of 16 rows).
  // spec_begin runs ids and returns the first token (as forward_sample); each spec_step returns the next tokens (the
  // accepted drafts and the target's own token after them, 1..16; the tokens are the ones forward_sample would draw:
  // every row is drawn by its position's key). until: a token that ends a step as its last one; max_new: the tokens
  // to output at most (0: no limit). Steps with grammar masks, penalties, logit bias or logprobs decode one token.
  bool has_draft() const { return bool(draft_); }
  int32_t spec_begin(const int32_t* ids, int n, const Sampling& smp, int max_new, int until, bool ignore_eos);
  int spec_step(int32_t* out);
  void spec_draft(int32_t* chain);  // a masked step's verify tokens: the last token (no drafts)
  void spec_set_masked(int area);   // grammar masks from the sequence's next step on (-1: the running one)
  int spec_block() const { return draft_ ? kSpecBlock : 1; }
  int last_step_block() const { return last_block_; }
  void device_memory(int64_t* out) const;  // free now, total, free at the start, budget

 private:
  // A sequence's host state. Its pages: logical page i (positions 64 i ..) -> the physical page of the global / the
  // sliding pool (0: none; the sliding pages behind the window are released).
  struct Seq {
    int pos = 0;
    std::vector<int32_t> ids;
    std::vector<int32_t> gp, sp;
    std::vector<int32_t> plan;  // checkpoint positions of the running prefill (ascending)
    // Speculative decoding (spec_begin): the last token (not yet run), the tokens left, the step's end token.
    int32_t last = -1;
    int left = 0, until = -1;
    bool ignore_eos = false;
    Sampling smp;
  };
  struct Area {
    bool used = false;
    Seq seq;
    size_t ring = 0;  // act_ offset of the parked sequence's drafter context ring (K then V)
  };
  struct Ckpt {
    std::vector<int32_t> ids;  // the tokens [0, pos)
    std::vector<int32_t> gp;   // the global pages of [0, pos) (one reference each)
    int slot = -1;             // the pinned slot holding the sliding window's pages
    int sp0 = 0, nsp = 0;      // the window's logical pages sp0 .. sp0 + nsp - 1
    uint64_t last_use = 0;
    int pos() const { return int(ids.size()); }
  };

  void chunk(int T, int last_layer = M::kLayers - 1);  // ids_ [T] at seq_.pos through the layers into x_
  void attn(int i, int T);
  void mlp(int i, int T);
  void w4a16(const glimmer::Fp4Rows& m, const bf16* x, int T, float* out);
  void logits(const float* x_rows, int rows);  // final norm + lm_head + softcap into logits_
  glimmer::GKv kv_of(int layer) const;
  // Pages for positions [0, end) of the running sequence (the sliding pool from the window of seq_.pos on). Throws
  // KvFull when a pool is out of pages after evicting the checkpoints (nothing changed but evictions).
  void ensure_pages(int end);
  void release_behind(Seq& s);  // the sliding pages no query at s.pos or later reads
  void drop_pages(Seq& s);
  void upload_tables(int from_page = 0);  // the running sequence's page tables from logical page from_page on
  int alloc_page(bool global);  // -1: none even after evicting every checkpoint
  void copy_global_page(int dst, int src);
  // The sliding window of s at s.pos (logical pages sp0 .. sp0 + n - 1) <-> the pinned slot (to_slot) through stage_.
  void window_copy(const std::vector<int32_t>& sp, int sp0, int n, char* slot, bool to_slot);
  int chunk_cut(int T) const;  // a chunk's length from seq_.pos: up to the next planned checkpoint
  void run(const int32_t* ids, int T);  // one forward chunk at seq_.pos (checkpoint when the plan says so)
  void save_checkpoint(const Seq& s, int area = -1);  // (area: s is parked there, with its drafter ring)
  bool evict_checkpoint();
  int take_slot();  // a free slot (allocating one if allowed), -1: none
  void park_rows(int a);  // exchanges the running sequence's penalty counts / bias with area a's
  Seq new_seq() const;
  void set_pos_dev();     // pos_dev_ = seq_.pos
  void sync() const;
  int ckpt_pages() const;  // global pages only checkpoints hold
  void draft_ctx(int rows, int pos_add);  // the drafter's context of rows of cap_ (positions pos_dev_ + pos_add ..)
  void ring_copy(int a, int dir);                  // drafter ring -> area a's (dir 0), back (1), exchanged (2)
  void ring_slot(char* slot, bool to_slot, int area = -1);  // drafter ring (or area's) <-> a checkpoint's slot

  Options opt_;
  std::unique_ptr<SafeTensors> ckpt_;
  glimmer::Weights w_;
  Budget vram_;
  Pool dev_weights_{"weights"}, kv_{"kv"}, act_{"activations"};
  cudaStream_t s_ = nullptr;
  bool gemv_on_ = true;  // W4A16 decode GEMVs (GLIMMER_GEMV=0: dequantize + BF16 GEMM, as prefill)
  int max_pages_ = 0;  // logical pages of a sequence

  // KV pools: page p of layer i holds K rows [64][kKvHeads] at kv_k_[i] + p * page bytes (V likewise); page 0 is the
  // scratch page of unmapped table entries.
  PagePool gpool_, spool_;
  size_t gpage_bytes_ = 0, spage_bytes_ = 0;  // one layer's K (or V) rows of a page
  std::vector<char*> kv_k_, kv_v_;  // per layer
  char** splanes_ = nullptr;        // device [kSwaLayers * 2]: the sliding layers' K, V planes
  int32_t *gpt_ = nullptr, *spt_ = nullptr;  // device page tables of the running sequence [max_pages_]
  int32_t* pos_dev_ = nullptr;
  int32_t* pages_dev_ = nullptr;    // [kWindowPages] (window_copy)
  char* stage_ = nullptr;           // device: one window (window_copy)
  Seq seq_;
  std::vector<Area> areas_;

  // Prefix cache.
  bool cache_on_ = false;
  std::vector<Ckpt> ckpts_;
  static constexpr int kWindowPages = (M::kWindow + kPageTokens - 2) / kPageTokens + 1;  // 33
  size_t slot_bytes_ = 0;
  std::vector<char*> slot_mem_;
  std::vector<bool> slot_used_;
  int max_slots_ = 0;
  uint64_t use_clock_ = 0;
  CacheStats cstats_;

  // Sampling.
  uint32_t* pen_ = nullptr;     // penalty counts [1 + areas][vocab] (row 0: the running sequence)
  BiasList* bias_ = nullptr;    // [1 + areas]
  uint32_t* mask_host_ = nullptr;  // pinned [kMaskRows][kMaskWords]
  uint32_t* mask_dev_ = nullptr;
  Logprobs *lp_ = nullptr, *lp_dev_ = nullptr;  // mapped pinned (the sampler's result)
  float* lpv_ = nullptr;
  int32_t* lpi_ = nullptr;
  Logprobs last_lp_[kMaxLanes] = {};
  uint64_t* skey_ = nullptr;    // the draw key
  int32_t* sampled_ = nullptr;

  // Activations (prefill_chunk rows).
  static constexpr int kLogitRows = 64;     // rows per lm_head pass (forward_topk)
  static constexpr int kHeadSlice = 8192;   // lm_head rows dequantized at a time
  static constexpr size_t kSkinnyWsBytes = 32 << 20;
  int32_t* ids_ = nullptr;
  float *x_ = nullptr, *y_ = nullptr, *p_ = nullptr, *q_ = nullptr, *gu_ = nullptr, *logits_ = nullptr;
  float* head_tmp_ = nullptr;      // [kLogitRows][kHeadSlice]
  bf16 *xb_ = nullptr, *ob_ = nullptr, *w16_ = nullptr, *gub_ = nullptr;
  uint8_t *aq_ = nullptr, *asf_ = nullptr, *mq_ = nullptr, *msf_ = nullptr;
  void* skinny_ws_ = nullptr;
  int32_t* topk_ids_ = nullptr;
  float* topk_logp_ = nullptr;

  // The drafter.
  std::unique_ptr<Draft> draft_;
  Pool host_{"host", true};      // (DSpine's codebook: unused)
  bf16* cap_ = nullptr;          // context features of a chunk [prefill_chunk][5 x hidden]
  uint8_t* lm_sfz_ = nullptr;    // the lm_head's block scales swizzled (the drafter's candidates, skinny_fp4)
  float lm_in_scale_ = 0.0625f;  // the candidates' activation scale (GLIMMER_DRAFT_HEAD_SCALE)
  int32_t* vids_ = nullptr;      // device [kSpecBlock]: the verify block (anchor, drafts)
  int32_t* bids_ = nullptr;      // device [kSpecBlock]: the drafter's block (anchor, mask x 15)
  uint64_t* vkeys_ = nullptr;    // device [kSpecBlock]: the draw keys of the verify rows
  int32_t* vtok_ = nullptr;      // device [kSpecBlock]: the target's tokens of the verify rows
  uint64_t* rng_ = nullptr;      // device [2] (the selector's; greedy walks)
  SpecTree* tree_ = nullptr;
  int32_t* src_ = nullptr;
  int32_t* io_ = nullptr;        // pinned [64]
  size_t ring_bytes_ = 0;        // the drafter's ring (K and V of every layer)
  int last_block_ = 1;
  bool draft_embed_norm_ = false;  // (A/B: GLIMMER_DRAFT_EMBED_NORM=1 feeds the normed embedding)
};

}  // namespace q27
