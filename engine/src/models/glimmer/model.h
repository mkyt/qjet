// Muse Glimmer 1.5 30B runner: the NVFP4 checkpoint on the device (the W4A16 attention projections: NVFP4 GEMVs in
// decode, W4A4 GEMMs with per-row activation scales in prefill; the embedding, the lm_head through BF16 GEMMs on
// weights dequantized per use; the W4A4 MLP on the shared NVFP4 kernels), the KV in two paged pools (the
// global layers' BF16 / FP8 / NVFP4 over the whole context; the sliding layers' BF16 over the last 2,048 positions of
// each sequence, released behind it), several sequences (one running, the others parked: their pages stay where they
// are), the prefix cache (checkpoints: the global pages by reference, the sliding window copied to pinned host
// memory), sampling. The computation is reference/glimmer/model.py's.
#pragma once

#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "draft.h"  // (the DFlash2 drafter, src/drafter)
#include "glimmer.h"
#include "memory.h"
#include "ops.h"
#include "kv_pages.h"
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
    std::string lora;           // LoRA adapters (LoraSet's spec, QJET_LORA)
    std::string draft_dir;      // the DFlash2 drafter's checkpoint (empty: no speculative decoding)
    // The memory plan only (q27_plan): every pool sized for a device with plan_free of plan_total bytes free, nothing
    // allocated or loaded, no CUDA call.
    bool plan_only = false;
    size_t plan_free = 0, plan_total = 0;
  };
  explicit GlimmerModel(const Options& opt);
  ~GlimmerModel();
  GlimmerModel(const GlimmerModel&) = delete;
  GlimmerModel& operator=(const GlimmerModel&) = delete;

  // Drops the running sequence (its pages go back to the pools).
  void reset();
  int pos() const { return seq_.pos; }
  int max_tokens() const { return opt_.max_tokens; }
  int prefill_chunk() const { return opt_.prefill_chunk; }
  int image_tokens() const { return image_tokens_; }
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
  // Images (vision.cc; VISION=host / gpu, off by default): the vision tower (vision.h) and a table of IMAGE_TOKENS
  // embedding rows in pinned host memory. The prompt holds each image as a run of gh * gw ids >= kVocab (any values:
  // the frontend derives them from the image) at positions start .. start + gh * gw - 1, gh x gw the merged grid;
  // mm_set (after reset / prefix_begin, before the forward calls) gives the running sequence's images, spans [n][3] =
  // (start, gh, gw) ascending; their rows take the embeddings of the table (mm_place: their rows; mm_encode: the tower
  // on images i .. i + n - 1 of one grid; mm_embeds / mm_put: tests), as Qwen4Model's.
  bool has_vision() const { return vision_; }
  void mm_set(const int32_t* spans, int n);
  void mm_place(int i, int n, int row);
  void mm_encode(int i, const glimmer::VisionFrame* frames, int n = 1, int pool = 1);  // (pool 2: a video's pairs)
  void mm_embeds(int i, bf16* out);
  void mm_put(int i, const bf16* in);

  // Runs ids and samples the token after the last one.
  int32_t forward_sample(const int32_t* ids, int n, const Sampling& smp);
  const Logprobs& logprobs(int lane = -1) const { return last_lp_[lane < 0 ? 0 : lane]; }
  void penalty_init(const int32_t* ids, int n);
  void bias_set(const int32_t* ids, const float* vals, int n, int eos_before);
  static constexpr int kMaskWords = (M::kVocab + 31) / 32;
  static constexpr int kSpecMax = 2 * kSpecBlock;  // a single sequence's verify rows at most (GLIMMER_SPEC_EXTEND)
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
  int cache_grow(int n) { return ckpt_slots_.grow(n); }  // allocates up to n more slots; returns how many (0: all are)
  // The prefix cache on disk (q27_cache_disk, q27_cache_disk_save): both return the checkpoints in the file.
  int cache_disk(const std::string& path, double gib);
  int cache_disk_save(double seconds);
  // out[12]: lookups, hits, prompt tokens, cached tokens, checkpoints saved, evicted, live checkpoints, free global
  // pages, global pages only checkpoints hold, global pool pages, sliding pool pages, slots allocated.
  void cache_stats(int64_t* out) const;
  std::string memory_report() const;
  void configure();  // re-reads the experiment switches (GLIMMER_GEMV)

  // Speculative decoding with the DFlash2 drafter (a chain of up to 15 drafts verified in one forward of 16 rows).
  // spec_begin runs ids and returns the first token (as forward_sample); each spec_step returns the next tokens (the
  // accepted drafts and the target's own token after them, 1..16; the tokens are the ones forward_sample would draw:
  // every row is drawn by its position's key). until: a token that ends a step as its last one; max_new: the tokens
  // to output at most (0: no limit). Steps with penalties, logit bias or logprobs decode one token; a step with
  // grammar masks is drafted by spec_draft first (the host then writes a mask row per verify row), else one token.
  bool has_draft() const { return bool(draft_); }
  // (debug) the last drafted block's candidates [15][16] and selector lattice [15][16][16], to host
  void debug_draft_tables(int32_t* cand, float* lattice);
  void debug_draft_hidden(bf16* rows);  // (tools/draft_basis.py) its normed output rows [16][hidden], to host
  int32_t spec_begin(const int32_t* ids, int n, const Sampling& smp, int max_new, int until, bool ignore_eos);
  int spec_step(int32_t* out, bool ahead = true);
  void spec_draft(int32_t* chain);  // a masked step's first part: drafts it, its verify tokens (spec_step verifies)
  void spec_set_masked(int area);   // grammar masks from the sequence's next step on (-1: the running one)
  int spec_block() const { return draft_ ? kSpecBlock : 1; }
  int last_step_block() const { return last_block_; }
  // Batched steps: the decoding sequences lanes[0..n) (-1: the running one, else a parking area; each after its
  // spec_begin) run one step together, each verifying its own block (16 rows with the drafter; 1 for a sequence with
  // penalties, logit bias or logprobs, or without the drafter), with the same tokens as spec_step of each alone.
  // out [n][16]: lane z's tokens, counts[z] of them. A masked lane's mask rows are mask_rows() rows 16 z .. (one per
  // verify row): spec_draft_lanes drafts the step first and gives the verify tokens (a masked lane without it: 1 row).
  int max_lanes() const { return opt_.max_seqs; }
  void spec_step_lanes(const int32_t* lanes, int n, int32_t* out, int32_t* counts);
  void spec_draft_lanes(const int32_t* lanes, int n, int32_t* chain);
  int last_lane_block(int z) const { return z >= 0 && z < kMaxLanes ? lane_block_[z] : 0; }
  void device_memory(int64_t* out) const;  // free now, total, free at the start, budget

 private:
  // A sequence's host state. Its pages: logical page i (positions 64 i ..) -> the physical page of the global / the
  // sliding pool (0: none; the sliding pages behind the window are released).
  struct MmSpan {
    int start, gh, gw, row;  // positions start .. start + gh * gw - 1, rows of the image table from row (-1: none yet)
    int len() const { return gh * gw; }
  };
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
    // The lookup extension (ext_plan): the last step accepted all its rows, its rows, the back-off, the next window.
    bool ext_reach = false;
    int ext_prev = 0, ext_wait = 0, ext_fails = 0, ext_win = 8;
    uint64_t uid = 0;  // (the n-gram index's owner: a new sequence, or one swapped in, is indexed again)
    std::vector<MmSpan> spans;  // its images (mm_set)
  };
  struct Area {
    bool used = false;
    Seq seq;
    size_t ring = 0;  // act_ offset of the parked sequence's drafter context ring (K then V)
  };
  struct Ckpt : Checkpoint {  // (pages: the global layers'; the slot holds the sliding window's and the drafter's ring)
    int sp0 = 0, nsp = 0;     // the window's logical pages sp0 .. sp0 + nsp - 1
  };

  void chunk(int T, int last_layer = M::kLayers - 1);  // ids_ [T] at seq_.pos through the layers into x_
  bool attn(int i, int T, bool normed);
  bool mlp(int i, int T, bool quantized, const bf16* next_norm);
  bool post_ff(int i, int T, const bf16* next_norm);
  std::unique_ptr<LoraSet> lora_;  // (null: no adapters)
  void* lora_ws_ = nullptr;
  void lora(const LoraMat& m, const LoraAct& x, int T, float* out, int64_t ld);  // out += the adapters' part
  void mlp_lora(const LinearFp4& l, const uint8_t* q, const uint8_t* sf, int T, float* out);
  void w4a16(const glimmer::Fp4Rows& m, const bf16* x, int T, float* out);
  void w4a16_base(const glimmer::Fp4Rows& m, const bf16* x, int T, float* out);  // (without the adapters')
  // GGUF weights (w_.gguf): m . q8_1 rows (a [T][K], ds [T][K / 32]) -> out [T][m.rows]; the layers' two halves.
  void gg_mul(const glimmer::GgRows& m, const int8_t* a, const float2* ds, int T, float* out);
  bool attn_gg(int i, int T, bool normed);
  bool mlp_gg(int i, int T, const bf16* next_norm);
  void embed(const int32_t* ids, int T, float* x, bool normed = true);
  void attend(int i, int T);  // the attention of q | k | v | gate in p_ -> ob_
  int8_t* gg_a() const { return reinterpret_cast<int8_t*>(aq_); }        // the input of the next projection
  float2* gg_ds() const { return reinterpret_cast<float2*>(asf_); }
  static constexpr int kGgMlpRows = 512;  // (rows of a GGUF's MLP at a time: its gate | up are fp32)
  // A batched step's forward: lanes_kv_ set (the rows' lanes, groups, positions and tables), the decode kernels for
  // every row count (each row computed as in a step alone).
  glimmer::GKv lanes_kv_;
  bool lanes_fwd_ = false;
  bool wide_fwd_ = false;  // a single sequence's verify of more than kGemvMaxRows rows (the decode kernels too)
  // Vision (vision.cc)
  bool vision_ = false;
  int image_max_pixels_ = 4096 * 4 * 196, image_tokens_ = 16384;
  size_t vis_ws_bytes_ = 0;
  void* vis_ws_ = nullptr;
  bf16* mm_host_ = nullptr;      // pinned [image_tokens_][kHidden]: the image table
  bf16* mm_ = nullptr;           // (its device pointer)
  int32_t* mm_rows_ = nullptr;   // device [chunk]: a chunk's table rows (-1: a token's)
  bool mm_chunk_ = false;        // chunk() runs rows of images
  Pool vhost_{"vision (pinned)", true};  // VISION=host: the layers' quantized matrices
  void upload_ids(const int32_t* ids, int T);  // a prompt chunk's ids at seq_.pos into ids_ (and mm_rows_)
  void logits(const float* x_rows, int rows);  // final norm + lm_head + softcap into logits_
  glimmer::GKv kv_of(int layer) const;
  // Pages for positions [0, end) of the running sequence (the sliding pool from the window of seq_.pos on). Throws
  // KvFull when a pool is out of pages after evicting the checkpoints (nothing changed but evictions).
  void ensure_pages(int end);
  void release_behind(Seq& s);  // the sliding pages no query at s.pos or later reads
  void drop_pages(Seq& s);
  void upload_tables(int from_page = 0);  // the running sequence's page tables from logical page from_page on
  int alloc_page(bool global);  // -1: none even after evicting every checkpoint
  bool make_room();             // (CheckpointList::make_room, global pages)
  PagePlanes global_planes() const;
  // The sliding window of s at s.pos (logical pages sp0 .. sp0 + n - 1) <-> the pinned slot (to_slot) through stage_.
  void window_copy(const std::vector<int32_t>& sp, int sp0, int n, char* slot, bool to_slot);
  int chunk_cut(int T) const;  // a chunk's length from seq_.pos: up to the next planned checkpoint
  void run(const int32_t* ids, int T);  // one forward chunk at seq_.pos (checkpoint when the plan says so)
  void save_checkpoint(const Seq& s, int area = -1);  // (area: s is parked there, with its drafter ring)
  void park_rows(int a);  // exchanges the running sequence's penalty counts / bias with area a's
  Seq new_seq() const;
  void set_pos_dev();     // pos_dev_ = seq_.pos
  void sync() const;
  // the drafter's context of rows r0 .. rows - 1 of cap_ (positions pos_dev_ + pos_add + r0 ..)
  void draft_ctx(int rows, int pos_add, int r0 = 0);
  void ring_copy(int a, int dir);                  // drafter ring -> area a's (dir 0), back (1), exchanged (2)
  void ring_slot(char* slot, bool to_slot, int area = -1);  // drafter ring (or area's) <-> a checkpoint's slot
  // Pages of s for positions [0, end) (the sliding pool from the window of s.pos on); returns the first logical page
  // changed (max_pages_: none). Throws KvFull as ensure_pages.
  int add_pages(Seq& s, int end);
  Seq& lane_seq(int a) { return a < 0 ? seq_ : areas_[size_t(a)].seq; }
  bool no_drafts(const Sampling& smp) const {  // a step of one token whatever happens (masked: spec_draft drafts)
    return !draft_ || smp.biased || smp.logprobs >= 0 || smp.presence != 0.f || smp.frequency != 0.f;
  }
  // the drafter's block after seq_.last at seq_.pos: verify ids in vids_ (anchor, 15 drafts), or (tree) the best-first
  // tree of tree_rows_ nodes in tree_ and its tokens in vids_
  void draft_block(bool tree = false);
  void draft_block_host();             // its host part (the block's ids in io_)
  void draft_block_ops(bool tree);     // its stream part (capturable)
  struct StepGraph {
    uint64_t used = 0;
    cudaGraphExec_t exec = nullptr;
  };
  std::map<std::string, StepGraph> graphs_;  // a single sequence's / batched spec steps by shape (GLIMMER_SPEC_GRAPH)
  uint64_t graph_calls_ = 0;
  bool graphs_on_ = true;
  void step_graph(const std::string& key, const std::function<void()>& ops);
  void run_graph(const std::string& key, const std::function<void()>& ops) {  // (GLIMMER_SPEC_GRAPH)
    if (graphs_on_) return step_graph(key, ops);
    ops();
  }
  void clear_graphs();
  glimmer::KvPlanes kv_planes() const;  // the running sequence's caches (a tree verify's commit)
  // A batched step's first part: the rows of each lane (masked lanes drafted only with drafted_masked), their pages,
  // the upload and the drafts (lplan_).
  void lanes_prepare(const int32_t* lanes, int n, bool drafted_masked);
  const bf16* lane_ring(int a, bool v);  // the drafter's ring (K or V) of lane sequence a (-1: the running one)
  struct LanePlan {
    bool ready = false;  // (spec_draft_lanes prepared the step spec_step_lanes runs)
    int n = 0;
    int32_t lanes[kMaxLanes];
    int D[kMaxLanes], T[kMaxLanes], first[kMaxLanes + 1];
  } lplan_;
  // GLIMMER_SPEC_EXTEND (the 27B engine's P3-41, Qwen4's PM-37): a single sequence's unmasked drafted step whose
  // last step accepted all its rows gets up to ext_max_ more verify rows after its drafts (kSpecMax rows in all): the
  // prompt-lookup continuation of the latest earlier occurrence (3..kExtMatchMax tokens; 8 to start) of the tokens
  // ending at the anchor, past the drafts' positions. Still a chain: every row is drawn with its position's key, so the
  // tokens do not change. The index: the latest end of a 3- and an 8-token key in a direct-mapped table over the
  // running sequence's ids (a candidate is checked against them). An extended step that took fewer continuation tokens
  // than about its rows' cost pauses it for 2, 4, .. 64 steps; the window starts at 8 and doubles while all are taken.
  static constexpr int kExtStartMatch = 8, kExtMinMatch = 3, kExtMatchMax = 16, kExtTabBits = 21, kExtFirst = 8;
  int ext_max_ = 16;
  int tree_rows_ = 16;  // a single sequence's best-first verify tree (GLIMMER_SPEC_TREE, 0: chains; PU-22)
  const SpecTree* fwd_tree_ = nullptr;  // the forward is a tree verify (kv_of)
  // GLIMMER_SPEC_CHAIN: a tree step drafts the next one's tree behind its commit, before the host has its tokens.
  bool chain_on_ = true;
  bool chained_ = false;  // the running sequence's next tree is drafted (unchain(): anything else that runs on the stream)
  void unchain() { chained_ = false, chained_n_ = 0; }
  uint64_t chained_uid_ = 0;
  glimmer::TreeKept* kept_ = nullptr;
  glimmer::TreeResult *tree_res_ = nullptr, *tree_res_dev_ = nullptr;  // pinned and mapped
  void tree_wait(glimmer::TreeResult& res, int32_t seq);
  int32_t ext_tok_[kSpecMax] = {};
  // (an entry: the indexing's generation << 32 | the end; entries of an earlier generation, another sequence's or
  // before a shorter history, count as empty, so a step's rows depend on the running sequence's ids alone)
  std::vector<uint64_t> ext_tab_[2];
  size_t ext_indexed_ = 0;
  uint32_t ext_gen_ = 0;
  uint64_t ext_owner_ = 0, next_uid_ = 0;
  int ext_plan(Seq& q, int D, int left);  // the step's continuation rows (ext_tok_) after D drafts
  static void ext_result(Seq& q, int D, int E, int m);
  int drafted_pos_ = -1;  // spec_draft drafted the running sequence's step at this position (-1: none)
  void mlp_rows(int i, int r0, int T);  // the MLP of rows r0 .. r0 + T - 1 (T <= 64: the skinny kernels)

  Options opt_;
  std::unique_ptr<SafeTensors> ckpt_;
  glimmer::Weights w_;
  Budget vram_;
  Pool dev_weights_{"weights"}, kv_{"kv"}, act_{"activations"};
  cudaStream_t s_ = nullptr;
  bool gemv_on_ = true;  // W4A16 decode GEMVs (GLIMMER_GEMV=0: dequantize + BF16 GEMM, as prefill)
  bool gemv_tc_ = true;  // (the W4A16 GEMVs on tensor cores; GLIMMER_GEMV=1: CUDA cores)
  bool attn_dec_on_ = true;  // split-K decode attention (GLIMMER_ATTN_DEC=0: the prefill kernel)
  bool prefill_f8_ = true;  // FP8 KV prefill attention on FP8 MMAs (GLIMMER_ATTN_FP8)
  bool prefill_fa_ = true;  // prefill attention on tensor cores (GLIMMER_PREFILL_FA=0: the CUDA-core kernel)
  float* attn_ws_ = nullptr;  // its partials
  int max_pages_ = 0;  // logical pages of a sequence

  // KV pools: page p of layer i holds K rows [64][kKvHeads] at kv_k_[i] + p * page bytes (V likewise); page 0 is the
  // scratch page of unmapped table entries.
  PagePool gpool_, spool_;
  KvType gk_type_ = KvType::BF16, gv_type_ = KvType::BF16;  // the global layers' K and V (opt_.kv)
  size_t gkpage_bytes_ = 0, gvpage_bytes_ = 0;  // one global layer's K, V rows of a page
  size_t spage_bytes_ = 0;                      // one sliding layer's K (or V) rows of a page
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
  CheckpointList<Ckpt> ckpts_;
  static constexpr int kWindowPages = (M::kWindow + kPageTokens - 2) / kPageTokens + 1;  // 33
  size_t slot_bytes_ = 0;
  StateSlots ckpt_slots_;  // pinned [slot_bytes_] each
  std::unique_ptr<DiskCache> disk_;  // (null: no prefix cache on disk)

  // Sampling.
  uint32_t* pen_ = nullptr;     // penalty counts [1 + areas][vocab] (row 0: the running sequence)
  BiasList* bias_ = nullptr;    // [1 + areas]
  uint32_t* mask_host_ = nullptr;  // pinned [kMaskRows][kMaskWords]
  uint32_t* mask_dev_ = nullptr;
  Logprobs *lp_ = nullptr, *lp_dev_ = nullptr;  // [kMaxLanes] (the sampler's result per lane)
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
  bf16 *xb_ = nullptr, *ob_ = nullptr, *w16_ = nullptr;
  float* pf_ws_ = nullptr;  // the prefill attention's partials
  uint8_t *aq_ = nullptr, *asf_ = nullptr, *mq_ = nullptr, *msf_ = nullptr;
  void* skinny_ws_ = nullptr;
  int32_t* topk_ids_ = nullptr;
  float* topk_logp_ = nullptr;

  // The drafter.
  std::unique_ptr<Draft> draft_;
  Pool host_{"host", true};      // (DSpine's codebook: unused)
  Pool ehost_{"embedding (pinned)", true};  // a GGUF's embedding
  bf16* cap_ = nullptr;          // context features of a chunk [prefill_chunk][5 x hidden]
  uint8_t* lm_sfz_ = nullptr;    // the lm_head's block scales swizzled (the drafter's candidates, skinny_fp4)
  float lm_in_scale_ = 0.0625f;  // the candidates' activation scale (GLIMMER_DRAFT_HEAD_SCALE)
  int32_t* vids_ = nullptr;      // device [kSpecMax]: the verify block (anchor, drafts, a lookup extension's rows)
  int32_t* bids_ = nullptr;      // device [kSpecBlock]: the drafter's block (anchor, mask x 15)
  uint64_t* vkeys_ = nullptr;    // device [kSpecMax]: the draw keys of the verify rows
  int32_t* vtok_ = nullptr;      // device [kSpecMax]: the target's tokens of the verify rows
  uint64_t* rng_ = nullptr;      // device [2] (the selector's; greedy walks)
  SpecTree* tree_ = nullptr;
  int32_t* src_ = nullptr;
  int32_t* io_ = nullptr;  // pinned [kIoInts]: verify ids [0, 32), tokens [32, 64), draw keys [64, 128), extension [128, 160)
  static constexpr int kIoInts = 5 * kSpecMax;
  size_t ring_bytes_ = 0;        // the drafter's ring (K and V of every layer)
  int last_block_ = 1;
  int lane_block_[kMaxLanes] = {};
  // Batched steps: what a step uploads (pinned host staging, one copy to the device), the page tables after it
  // (lane z's global table at tables + z * max_pages_, the sliding ones from MAX_SEQS * max_pages_ on).
  struct LaneIo {
    int32_t pos[kMaxLanes];                    // the lanes' positions (their anchors')
    int32_t pos_end[kMaxLanes];                // after the step's rows (the logit bias's position)
    int32_t dpos[kMaxLanes];                   // the drafted lanes' positions (in their order)
    int32_t lfirst[kMaxLanes + 1];             // lane z's rows lfirst[z] .. lfirst[z + 1] - 1
    int32_t rlane[glimmer::kGemvLaneRows];     // a row's lane
    int32_t lgroup[glimmer::kGemvLaneRows];    // the attention groups' first rows
    int32_t vids[glimmer::kGemvLaneRows];      // the verify rows' ids (the anchors; the drafts copied in after)
    int32_t bids[glimmer::kGemvLaneRows];      // the drafter's blocks (anchor, mask x 15 per drafted lane)
    uint64_t keys[glimmer::kGemvLaneRows];     // the draw keys of the verify rows
    uint64_t seed[kMaxLanes];                  // steps with shared rows: the lanes' seeds and sampling settings
    LaneSampling smp[kMaxLanes];
    LaneRows split;                            // (the split of the rows, written on the device: lanes_share)
    const bf16* ring_k[kMaxLanes];             // drafter K/V ring bases per lane (for lane-ID-invariant CUDA graphs)
    const bf16* ring_v[kMaxLanes];
    int32_t* tables() { return reinterpret_cast<int32_t*>(this + 1); }
  };
  size_t lio_bytes_ = 0;
  LaneIo* lio_host_ = nullptr;
  LaneIo* lio_dev_ = nullptr;
  int32_t* ldraft_ = nullptr;    // device [kMaxLanes * 16]: the drafter's output (its blocks' rows)
  int32_t* ltok_ = nullptr;      // device [kMaxLanes * 16]: the target's tokens of the verify rows
  int32_t* lmap_ = nullptr;      // device [kMaxLanes * kLaneSlot]: the drafter's context row map (identity)
  int32_t* lkept_ = nullptr;     // device [kMaxLanes]: rows kept per lane
  uint64_t* lrng_ = nullptr;     // device [kMaxLanes][2]
  SpecTree* ltrees_ = nullptr;   // device [kMaxLanes]
  int draft_lanes_ = 1;          // lanes of 16 rows a drafter call takes (its batch row budget)
  int lane_rows_ = 4;            // a drafted lane's verify rows in a step without shared rows, 32 in all or 8 a lane at least (GLIMMER_LANE_ROWS)
  // Steps with shared rows (GLIMMER_LANE_SHARE; lanes.cc): when every lane drafts and none has a grammar mask, all of
  // them draft a best-first tree and the most probable nodes of all the trees are verified, shared_rows(n) rows in all.
  // The device splits the rows, commits each lane's kept path and drafts the next step behind it (chained_n_ lanes).
  bool lane_share_ = true;
  int share_rows_ = 0;  // (GLIMMER_LANE_SHARE=N > 1: N rows a lane)
  int shared_rows(int n) const;
  bool lanes_share_ok(const int32_t* lanes, int n);
  void lanes_draft(int n);  // every lane's tree (ltrees_) from the blocks and positions in lio_dev_
  void spec_step_shared(const int32_t* lanes, int n, int32_t* out, int32_t* counts);
  void lane_take(int z, Seq& s, const int32_t* tok, int m, int32_t* out, int32_t* counts);  // a lane's m tokens
  int chained_n_ = 0;
  struct {
    int32_t lane, pos;
    uint64_t uid;
  } chained_lane_[kMaxLanes] = {};
  glimmer::TreeKept* lkeep_ = nullptr;  // device [kMaxLanes]
  int32_t* lpath_ = nullptr;            // device [kMaxLanes][kLaneSlot]: the kept paths as the drafter's row map
  glimmer::TreeResult *lres_ = nullptr, *lres_dev_ = nullptr;  // pinned and mapped [kMaxLanes]
  bool draft_embed_norm_ = false;  // (A/B: GLIMMER_DRAFT_EMBED_NORM=1 feeds the normed embedding)
  // The attention projections of prefill chunks (more than kGemvMaxRows rows) as W4A4: the activations NVFP4 with a
  // global scale per row (GLIMMER_PREFILL_W4A4; 0: W4A16 through BF16 GEMMs); the o projection's activations
  // in two terms (the second the quantization of what the first left: GLIMMER_PREFILL_X2, 0 none, 1 o, 2 both).
  bool w4a4_ = true;
  int x2_ = 1;
  float* rs_ = nullptr;  // [R128] the row scales
  // The drafter's context of a prompt chunk only where its window needs it (GLIMMER_PREFILL_CTX_SKIP):
  // prompt_end_ the end of the running forward call's tokens, ctx_on_ this chunk's.
  bool ctx_skip_ = true, ctx_on_ = true;
  int prompt_end_ = 0;
  bool fuse_norm_ = true;  // (A/B: GLIMMER_FUSE_NORM=0 runs the post norms and the next norms as separate kernels)
};

}  // namespace q27
