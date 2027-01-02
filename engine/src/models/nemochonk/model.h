// NemoChonk Nano 95B A7B runner: the weights on the device, the routed experts split between VRAM and pinned host
// memory (each expert in one of them; the products read either in place, so where an expert lies changes no output),
// several sequences (one running, the others parked), the prefix cache, sampling, speculative decoding with the
// checkpoint's MTP block or a DFlash2 drafter, batched steps. A sequence's state is the GDP layers' recurrent state and convolution inputs
// (31.6 MB, whatever its length) in a slot of its own and the attention layers' KV pages (FP8: about 5.8 KB a token). The computation is reference/nemochonk/model.py's.
#pragma once

#include <algorithm>
#include <array>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "nemochonk.h"
#include "draft.h"
#include "expert_tier.h"
#include "lookup.h"
#include "memory.h"
#include "ops.h"
#include "sift.h"
#include "kv_pages.h"
#include "spec.h"
#include "step.h"
#include "vision.h"
#include "weights.h"

namespace q27 {

class NemoChonkModel {
 public:
  using M = NemoChonk95B;
  struct Options {
    std::string path;           // the release's directory or a GGUF file
    std::string draft_dir;      // a DFlash2 drafter's checkpoint: it drafts, and the MTP block is not loaded
    int max_tokens = 32768;     // a sequence's capacity
    KvType kv = KvType::FP8;    // KV_DTYPE: FP8, NVFP4 or FP8_NVFP4 (ops.h kv_layout)
    int prefill_chunk = 1024;   // tokens a pass over a prompt runs at most (run_chunk)
    int max_seqs = 1;           // sequences held at once (MAX_SEQS): the running one and max_seqs - 1 parked
    double state_cache_gib = 0;      // STATE_HOST_CACHE: pinned slots of the checkpoints' states (0: no prefix cache)
    int checkpoint_interval = 8192;  // CHECKPOINT_INTERVAL
    int kv_pool_tokens = 0;     // KV_POOL_TOKENS (0: max_tokens, and room for the others with several sequences)
  };
  struct Sampling {
    float temperature = 0.f;
    int top_k = 64;
    float top_p = 1.f, min_p = 0.f, presence = 0.f, frequency = 0.f;
    uint64_t seed = 0;
    int logprobs = -1;
    bool masked = false, biased = false;
  };
  explicit NemoChonkModel(const Options& opt);
  ~NemoChonkModel();
  NemoChonkModel(const NemoChonkModel&) = delete;
  NemoChonkModel& operator=(const NemoChonkModel&) = delete;

  void reset();
  int pos() const { return seq_.pos; }
  int max_tokens() const { return max_tokens_; }
  int prefill_chunk() const { return chunk_; }  // (lowered when host memory is short)
  int image_tokens() const { return image_tokens_; }
  // Runs ids; f(position, ids, log-probs) with the k most likely next tokens, for every position or the last one.
  using TopkFn = std::function<void(int, const int32_t*, const float*)>;
  void forward_topk(const int32_t* ids, int n, int k, const TopkFn& f, bool last_only = false);
  // Prompt chunks without logits while more than one chunk of ids is left, at least `budget` tokens; returns the tokens
  // run (the rest goes to forward_sample, with the same chunk cuts as one call over all of it).
  int prefill(const int32_t* ids, int n, int budget);
  // Runs ids and samples the token after the last one, the draw keyed by (seed, its sequence index).
  int32_t forward_sample(const int32_t* ids, int n, const Sampling& smp);
  const Logprobs& logprobs(int lane = -1) const { return last_lp_[lane < 0 ? 0 : lane]; }
  void penalty_init(const int32_t* ids, int n);
  void bias_set(const int32_t* ids, const float* vals, int n, int eos_before);
  static constexpr int kMaxLanes = nc::kMaxLanes;
  static constexpr int kMaskWords = (M::kVocab + 31) / 32;
  static constexpr int kMaskRows = kMaxLanes * kSpecBlock;
  struct ExpertStats {
    uint64_t in_vram = 0, in_ram = 0, moved = 0;  // decode steps' experts found in either place; exchanges
  };
  ExpertStats expert_stats();
  std::vector<uint64_t> expert_uses();  // by the steps so far, [layer with experts][kExperts] (empty: not counted)
  uint32_t* mask_rows() const { return mask_host_; }

  // Parking areas and the prefix cache, as the other models' (seqs.cc).
  int park_slots() const { return int(areas_.size()); }
  int seq_park();
  void seq_unpark(int a);
  void seq_swap(int a);
  void seq_drop(int a);
  void seq_suspend(int a);
  int prefix_begin(const int32_t* ids, int n, const int32_t* at, int nat);
  void checkpoint() { save_checkpoint(seq_); }

  // Speculative decoding (spec.cc): the MTP block drafts up to 3 tokens after the last one, one pass each, or the DFlash2
  // drafter up to 15 in one (dflash.cc); the model runs them in one forward and every row's token is drawn with its position's key: the tokens are forward_sample's, whatever
  // was drafted. Batched steps: up to max_lanes() sequences at once (-1: the running one, else a parking area), the
  // tokens of each those of its steps alone. As the other models' (GlimmerModel::spec_*): out rows of kSpecBlock.
  bool has_draft() const { return drafts_ > 0; }
  int spec_block() const { return has_draft() ? 1 + drafts_ : 1; }
  int max_lanes() const { return std::min(opt_.max_seqs, kMaxLanes); }
  int32_t spec_begin(const int32_t* ids, int n, const Sampling& smp, int max_new, int until, bool ignore_eos);
  void spec_step_lanes(const int32_t* lanes, int n, int32_t* out, int32_t* counts) { step_lanes(lanes, n, out, counts, false); }
  // The running sequence's step: up to kStepRows tokens (guesses from the sequence itself after or instead of the MTP
  // block's, NEMOCHONK_LOOKUP).
  int spec_step(int32_t* out);
  void spec_draft_lanes(const int32_t* lanes, int n, int32_t* chain);  // a masked step's first part: its verify tokens
  void spec_set_masked(int area);
  int last_lane_block(int z) const { return z >= 0 && z < kMaxLanes ? lane_block_[z] : 0; }
  int cache_grow(int n) { return ckpt_slots_.grow(n); }
  // The prefix cache on disk (q27_cache_disk, q27_cache_disk_save): both return the checkpoints in the file.
  int cache_disk(const std::string& path, double gib);
  int cache_disk_save(double seconds);
  void cache_stats(int64_t* out) const;
  std::string memory_report() const;
  void device_memory(int64_t* out) const;
  // Images (vision.cc; VISION=disk / host, off by default): the tower (vision.h) and a table of IMAGE_TOKENS embedding rows
  // in pinned host memory. An image is a run of gh * gw positions, gw one more than its blocks across: each line's last
  // position is its [IMG_BREAK], the image's last one [IMG_END] (their embeddings stand in the table too), so that the run
  // may hold any ids (the frontend's >= kVocab, made from the image). mm_set (after reset / prefix_begin) gives the running
  // sequence's images, spans [n][3] = (start, gh, gw) ascending; mm_place their table rows; mm_encode runs the tower on the
  // image [h][w][3] as it is (resized here, norm = mean[3], std[3]).
  bool has_vision() const { return tower_ != nullptr; }
  void mm_set(const int32_t* spans, int n);
  void mm_place(int i, int n, int row);
  void mm_encode(int i, const uint8_t* rgb, int h, int w, const float* norm);
  void mm_embeds(int i, bf16* out);
  void mm_put(int i, const bf16* in);
  // Tests: the running sequence's context ring (BF16: K of the drafter's layers, then V) and, of the last drafts' first
  // lane, the tokens and their candidates' scores [15][16][16].
  size_t draft_state(bf16* ring, int32_t* chain, float* lattice);
  void configure();  // re-reads the experiment switches (NEMOCHONK_GRAPH)

 private:
  struct MmSpan {
    int start, gh, gw, row;  // positions start .. start + gh * gw - 1; table rows from row (-1: none yet)
    int len() const { return gh * gw; }
  };
  struct Seq {
    std::vector<MmSpan> spans;
    int pos = 0;
    std::vector<int32_t> ids;
    std::vector<int32_t> pages;  // logical page -> pool page (0: none)
    std::vector<int32_t> plan;   // checkpoint positions of the running prefill (ascending)
    int slot = 0;                // where its state, page table and penalty counts are
    int pend = 0;                // the last positions whose hidden rows (in the slot) the MTP block has not seen
    // Speculative decoding: the last token (not yet run), the tokens left, the step's end token
    int32_t last = -1;
    int left = 0, until = -1;
    uint64_t uid = 0;            // of its spec_begin (lookup_)
    bool ignore_eos = false;
    Sampling smp;
  };
  struct Area {
    bool used = false;
    Seq seq;
  };
  // A matrix (or several of one input, their outputs side by side from column `at` on).
  struct Piece {
    nc::Linear l;
    int at = 0, n = 0;  // output columns [at, at + n)
  };
  using Mat = std::vector<Piece>;
  struct Port {
    float read[M::kStreams], write[M::kStreams], mix[M::kStreams * M::kStreams];
  };
  struct Layer {
    bool gdp = true, moe = false, mlp = false;
    int tap = -1;   // the DFlash2 drafter's feature its mixer's input is
    int state = 0;  // index among the layers of its mixer
    Port mixer, ff;
    float moe_read[M::kStreams];
    const float *norm = nullptr, *ff_norm = nullptr;
    // GDP: q | k | v | gate; alpha | beta. MQA: q | k | v
    Mat in, ab, out;
    const float *conv_w = nullptr, *a = nullptr, *dt = nullptr, *o_norm = nullptr;
    Mat idx_k, idx_q, idx_w;
    const float *ikn_w = nullptr, *ikn_b = nullptr, *iqn_w = nullptr, *iqn_b = nullptr;
    // Feed-forward: the dense MLP or the shared expert
    Mat up, down;
    // MoE
    Mat gate, lat_down, lat_up;
    const float *bias = nullptr, *pre_norm = nullptr, *routed_norm = nullptr;
    nc::Linear ex[2];                             // one expert's up / down (w unused)
    const uint8_t** tab[2] = {nullptr, nullptr};  // [kExperts] device addresses
    int at = 0;                                       // index in moe_
  };
  // Rows in the formats their products read.
  struct In {
    nc::Out o;
    int8_t* q8 = nullptr;
    float2* ds = nullptr;
    int K = 0;
  };
  static nc::SiftAct sift_act(const In& x) { return {x.o.a, x.q8, x.ds}; }

  void* dalloc(size_t bytes, const char* what);
  template <class T>
  T* dalloc_t(size_t n, const char* what) { return static_cast<T*>(dalloc(n * sizeof(T), what)); }
  const float* load_f32(const std::string& name, int64_t n);
  void load_mat(const std::vector<std::string>& names, Mat& m);
  void load_port(const std::string& pre, Port& p);
  void load_layer(int i);
  void place_experts();
  void alloc_buffers();
  size_t scratch_need(int chunk) const;
  size_t chunk_bytes(int chunk) const;
  struct Split {                   // the routed experts between VRAM and host memory
    std::vector<size_t> eb;        // an expert's bytes, by layer
    std::vector<int> nv;           // the experts in VRAM, by layer
    std::vector<int> cls;          // the class of its experts' format, by layer
    std::vector<std::pair<int, size_t>> spares;  // by class: free slots in both memories, their bytes
    size_t all = 0, widest = 0, vram = 0, ram = 0, spare = 0;
    bool tier = false;             // the CPU computes those in host memory
    size_t host() const { return ram + spare; }
  };
  Split split_experts(size_t fr) const;
  static nc::ExpertKind expert_kind(const Layer& L);

  // Scratch of one phase of a layer (reset at its start).
  void* scratch(size_t bytes);
  void phase() { used_ = 0; }
  enum : unsigned { kF32 = 1, kMx8 = 2, kBf16 = 4, kQ8 = 8, kMi8 = 16 };
  static unsigned needs(const nc::Linear& l);
  static unsigned needs(const Mat& m);
  In in(int T, int K, unsigned need);
  In in_step(int T, int K, unsigned need);  // .. whose q8_1 rows the kernel writes itself (step_gg.cu)
  void ready(const In& x, int T);  // after the kernel that fills x.o: the q8_1 rows
  nc::Part mul(const nc::Linear& l, const In& x, int T, int row0 = 0);
  nc::Part mul(const Mat& m, const In& x, int T);   // (several pieces: joined into one matrix)
  const float* dense(const nc::Part& p);            // the partials summed ([rows][N])

  // The rows of a forward: a chunk of one sequence (state in place) or a decode step's lanes (sq.lm: the states stay,
  // commit replays). len: at least the longest sequence's length after them (launch sizes; the kernels bound themselves
  // by the positions on the device).
  struct View {
    int T = 0, len = 0, lanes = 0;
    int pos = 0;                 // (a chunk's position)
    int at = 0;                  // the first row's index in h_ and routed_
    nc::Seq sq;
    float *conv = nullptr, *ssm = nullptr;  // the first layer's (lanes: slot 0's)
  };
  void forward(const View& v);  // ids_d_[0..T) -> h_ [T][streams][hidden]
  // forward of a decode step in the joined launches of step.h, when they take every matrix (step_joined_; step_gg_: GGUF
  // weights).
  void forward_step(const View& v);
  bool joins(bool gg) const;            // the matrices' formats and pieces are those of the joined launches
  nc::Product product(const nc::Linear& l, const In& x, int T, const nc::Out& out, bool relu2 = false, int ld = 0);
  void finish_product(nc::Product& p);  // its scratch and counters
  static constexpr int kCounters = 1 << 17;
  int32_t* counters_ = nullptr;
  int counters_at_ = 0;
  static constexpr int kFlows = 12;  // (the last one's: routed_begin)
  int32_t* flow_ctl_ = nullptr;  // [kFlows][Flow::kCtl]
  bool step_joined_ = false, step_gg_ = false;
  // The routed experts' branch: from the normed residual before the block's mixer; the end (after the mixer, so that the
  // CPU's experts take the time of it) -> routed_.
  struct Routed {
    nc::Part y;
    int32_t *slot = nullptr, *ids = nullptr;
    float* w = nullptr;
    bool cpu = false;
  };
  Routed routed_begin(const Layer& L, const In& x, int T);
  // .. as tasks of a launch: the experts of rows x and what they are given, then their products (GGUF weights' sums are
  // these tasks' only: the CPU's are the same).
  struct Chosen {
    int32_t *ids = nullptr, *nwork = nullptr;
    nc::ExpertWork* work = nullptr;
    float *w = nullptr, *y = nullptr;  // the weights, the results
    In lat, mid;
    nc::ExpertLink link;
    int route = -1, lowered = -1, published = -1, routed = -1;  // tasks
  };
  In flow_in(bool gg, int T, int K, unsigned need) { return gg ? in_step(T, K, need) : in(T, K, need); }
  Chosen choose(nc::Flow& f, const Layer& L, const In& x, int T, int after, bool gg);
  void experts(nc::Flow& f, const Layer& L, Chosen& c, int T, bool down, bool gg);
  void routed_end(const Layer& L, const Routed& r, int T);
  // A prompt's pass: every layer's experts run once for all of its rows, those in host memory copied into VRAM a batch at a
  // time; the rest of a layer runs in chunks of kChunk rows (cuts: their first rows and the end), whose results do not
  // depend on the pass around them.
  static constexpr int kChunk = 1024, kMaxPass = 16384, kMaxMarks = 16, kMaxCuts = kMaxPass / kChunk + 2 + kMaxMarks;
  static constexpr int kExpertRows = 8192, kStaged = 32;  // of a batch, at most
  bool passes_ = false;            // prompts in passes (MXFP4 experts, or GGUF types alone)
  bool in_pass_ = false;           // (products of GGUF weights: a row's bits do not depend on where a pass is cut)
  // A checkpoint inside a pass: one of its chunks ends there, and each layer's state after that chunk goes to the slot.
  struct Mark {
    int at, slot;  // tokens of the pass before it
  };
  std::vector<Mark> marks(const int32_t* ids, int n);
  void forward_pass(const View& v, const std::vector<int>& cuts, const std::vector<Mark>& marks);
  void routed_pass(const Layer& L, int T);
  void mix(const Layer& L, const View& v, const Routed* ro);  // a block's mixer and feed-forward
  View part(const View& v, const std::vector<int>& cuts, int j) const;
  std::vector<int> chunk_cuts(int pos, int n, const std::vector<Mark>& marks) const;
  size_t pass_need(int T) const;
  nc::ExpertLink expert_link(const Layer& L) const;
  // Before a pass of T rows through the routed layers [first, first + count) (index in moe_) is launched.
  void expect(int first, int count, int T);
  void expect_model(int T) { expect(0, int(moe_.size()) - (mtp_ != nullptr), T); }
  nc::Part gdp(const Layer& L, const View& v);
  nc::Part mqa(const Layer& L, const In& x, const View& v, bool kv_only = false);
  nc::Part mlp(const Layer& L, const In& x, int T);
  // The MTP block. ctx: its KV rows for tokens ids and hidden rows hid; full: also mtp_h_ for them.
  void mtp_context(const int32_t* ids, const float* hid, const View& v);
  void mtp_forward(const int32_t* ids, const float* hid, const View& v);
  float* slot_at(int slot) const { return slots_ + slot * stride_; }
  float* pend_at(int slot) const { return slot_at(slot) + int64_t(gdps_) * (nc::kConvState + nc::kSsmState); }
  // margin (or null: all logits): of each row, for sift_head (sift.h), keys: the raced rows'.
  void head(int row0, int T, float* logits, const float* margin = nullptr, const uint64_t* keys = nullptr);
  void mtp_head(int T, const float* margin);  // mtp_h_ -> logits_
  static bool raced(const Sampling& p);       // drawn from the whole distribution (sift.h)
  float sift_margin(const Sampling& p) const; // what the sampler can pick, a raced row's -temperature; kAll: any
  static constexpr float kAll = -std::numeric_limits<float>::infinity();
  void run_chunk(const int32_t* ids, int n);

  // spec.cc
  struct LaneRow {
    int slot, pos, rows, depth;
  };
  // Fills m; returns the view of its rows.
  View lane_view(const std::vector<LaneRow>& lanes, nc::LaneMap* host, const nc::LaneMap* dev);
  enum { kGraphStep, kGraphGuess, kGraphMore, kGraphContext, kGraphPropose, kGraphCtx, kGraphDraft };  // (steps with guesses alone, after drafts)
  void keep_hidden(const View& v);   // the rows' normed hidden states into their slots
  void step_graph(int kind, const View& v, const std::function<void()>& ops);
  void fill_step();                  // the planned step's rows and keys into io_
  void commit(const View& v);        // the first io_->keep[z] rows of each lane into its slot
  void flush_pending(Seq& s);        // the pending hidden rows but the last into the MTP block's cache
  void step_lanes(const int32_t* lanes, int n, int32_t* out, int32_t* counts, bool more);
  void plan_step(const int32_t* lanes, int n, bool masked_drafts, bool more);
  void draft_step(bool whole);         // whole: all the planned drafts, however unlikely
  int plan_lane(int row) const;      // the planned step's lane of a row
  void sample_rows(const float* logits, int r0, int T, const Seq& q, int lane, uint64_t* keys, int32_t* out,
                   bool sifted);  // sifted: logits are the last sift_head's
  // dflash.cc
  void load_drafter();
  void alloc_drafter(int pass);
  size_t drafter_chunk_bytes(int pass) const;
  static std::vector<std::pair<int, int>> context_rows(const std::vector<int>& ends, int n);
  int context_cut(int n) const;
  void tap_rows(int f, const bf16* x, int at, int T);
  void append_pass(const std::vector<int>& cuts, const std::vector<Mark>& kept);
  void append_step(int n, const int32_t* first, const int32_t* slot, const int32_t* pos, const int32_t* keep);
  void propose();
  static unsigned tapped(const Layer& L) { return L.tap >= 0 ? unsigned(kBf16) : 0u; }
  void tap_before(const Layer& L, In& x, const View& v);
  void tap_after(const Layer& L, const In& x, const View& v);
  bf16* tap_at(int f) const { return taps_ + int64_t(f) * nc::kStepRows * M::kHidden; }
  bf16* ring_at(int slot) const { return reinterpret_cast<bf16*>(pend_at(slot)); }  // K of its layers, then V
  Seq& lane_seq(int a) { return a < 0 ? seq_ : areas_[size_t(a)].seq; }
  struct Plan {
    bool ready = false;
    int n = 0, drafted = 0, maxd = 0;       // the drafted lanes come first
    int32_t lanes[kMaxLanes], at[kMaxLanes];  // the caller's lanes; the step's lane z is the caller's at[z]
    int D[kMaxLanes];
    int more = 0;                           // rows of guesses after the drafts (one lane)
    View ver;
  } plan_;
  int lane_block_[kMaxLanes] = {};
  nc::Lookup lookup_;
  int32_t guess_[nc::kStepRows] = {};
  bool lookup_on_ = true;          // NEMOCHONK_LOOKUP
  uint64_t uid_ = 0;
  int chunk_cut(int n) const;  // the next chunk's tokens of n left: to a multiple of 64, a planned checkpoint
  void clear_graphs();

  // seqs.cc
  void ensure_pages(Seq& s, int end);  // throws KvFull (nothing launched) when the pool has no page left
  void drop_pages(Seq& s);
  void upload_table(const Seq& s, int from_page = 0);
  bool make_room();  // (CheckpointList::make_room)
  int alloc_page();
  PagePlanes kv_planes() const;
  void save_checkpoint(Seq& s);
  bool has_checkpoint(const Seq& s, const int32_t* more, int pos);  // of s's tokens and `more` up to pos (used now)
  void add_checkpoint(const Seq& s, const int32_t* more, int pos, int slot);
  void sync() const { Q27_CUDA(cudaStreamSynchronize(s_)); }

  std::unique_ptr<nc::Weights> w_;
  std::unique_ptr<nc::TowerFile> tower_;
  std::unique_ptr<nc::TowerSource> tower_host_;  // (VISION=host)
  int image_tokens_ = 16384;
  bf16 *mm_host_ = nullptr, *mm_ = nullptr;  // the image table (host, device pointer)
  void init_vision();
  const MmSpan& mm_span(int i) const;
  bool map_ids(const int32_t* ids, int pos, int n, int32_t* out) const;
  Options opt_;
  int max_tokens_, chunk_;
  Seq seq_;
  std::vector<Area> areas_;
  PagePool pool_;
  size_t free_at_start_ = 0;
  // Decode steps as CUDA graphs, by (part, rows, lanes, row pairs, len): captured the second time a shape is seen.
  struct StepGraph {
    int seen = 0;
    cudaGraphExec_t exec = nullptr;
  };
  std::map<std::array<int, 5>, StepGraph> graphs_;
  bool graphs_on_ = true;
  // Prefix cache
  CheckpointList<Checkpoint> ckpts_;
  StateSlots ckpt_slots_;  // pinned [state_bytes()] each
  std::unique_ptr<DiskCache> disk_;  // (null: no prefix cache on disk)
  // Sampling
  uint32_t* pen_ = nullptr;     // penalty counts [slots][vocab]
  BiasList* bias_ = nullptr;    // [slots]
  uint32_t *mask_host_ = nullptr, *mask_dev_ = nullptr;
  Logprobs *lp_ = nullptr, *lp_dev_ = nullptr;  // [kMaxLanes]
  Logprobs last_lp_[kMaxLanes] = {};
  float* lpv_ = nullptr;
  int32_t* lpi_ = nullptr;
  std::vector<std::pair<std::string, size_t>> items_;  // (memory_report)
  size_t expert_vram_ = 0, expert_ram_ = 0;
  cudaStream_t s_ = nullptr;
  std::vector<void*> owned_;
  std::vector<Layer> layers_;      // (the MTP block after the model's, when there is one)
  const Layer* mtp_ = nullptr;
  int drafts_ = 0;                 // tokens a draft has at most (MTP: NEMOCHONK_DRAFTS)
  // The DFlash2 drafter (or null)
  Pool draft_w_{"drafter weights"}, draft_a_{"drafter buffers"}, draft_h_{"drafter host", true};
  std::unique_ptr<Draft> drafter_;
  int lanes_a_pass_ = 1;           // sequences it drafts for at once
  float sure_ = 0.35f;             // NEMOCHONK_DRAFT_SURE
  bf16 *taps_ = nullptr, *cap_ = nullptr;  // a step's features [5][kStepRows][hidden]; the kept rows' [kStepRows][5][hidden]
  float* acc_ = nullptr;           // a pass's: the sums of their shares, for the rows of ctx_rows_
  std::vector<std::pair<int, int>> ctx_rows_;
  float* lattice_ = nullptr;       // (pinned) [lanes][15][16][16] the candidates' scores after each of the one before
  SpecTree *trees_ = nullptr, *trees_d_ = nullptr;
  int32_t* draft_ids_ = nullptr;
  void* draft_ws_ = nullptr;
  size_t draft_ws_bytes_ = 0;
  Mat eh_;
  const float *enorm_ = nullptr, *hnorm_ = nullptr, *mtp_norm_ = nullptr;
  const float* head_norm_ = nullptr;
  float head_read_[M::kStreams];
  Mat lm_head_;
  nc::Sift sift_;                  // (NEMOCHONK_SIFT)
  bf16 *embed_h_ = nullptr;        // pinned host memory [vocab][hidden]
  const bf16* embed_ = nullptr;    // its device address
  uint8_t* ex_host_ = nullptr;     // the experts in pinned host memory
  // Their placement (experts.cc), by [index in moe_]
  std::vector<int> moe_;           // the layers with routed experts
  float* prio_ = nullptr;          // [.][kExperts] how much each was used lately
  nc::Exchange* exchange_ = nullptr;  // [.] (null: all in one place)
  bool adapt_ = true;              // NEMOCHONK_ADAPT
  std::unique_ptr<nc::ExpertTier> tier_;  // (experts in host memory: the CPU computes a step's)
  size_t ex_host_bytes_ = 0;
  size_t dev_bytes_ = 0;

  int gdps_ = 0, mqas_ = 0;
  // Sequence state
  float* slots_ = nullptr;         // [max_seqs][stride_]: ops.h's slots
  int64_t stride_ = 0;
  uint8_t* kv_ = nullptr;          // [mqa layer][pool page][kvl_.bytes]; page 0: unmapped table entries
  nc::KvLayout kvl_ = nc::kv_layout(KvType::FP8);
  uint8_t* kv_of(int layer) const { return kv_ + int64_t(layer) * pool_.pages() * kvl_.bytes; }  // (an MQA layer's)
  int pages_ = 0;                  // logical pages of a sequence
  int *pt_ = nullptr;              // [slots][pages_]
  size_t state_bytes() const { return size_t(stride_) * 4; }
  // What the host hands to the device a call (pinned, and its copy), and the tokens back.
  struct DraftCtx {                         // a step's kept rows for the DFlash2 drafter: by lanes, in parts of 16 rows
    LaneRows lr;
    int32_t pos[kMaxLanes], n[kMaxLanes], from[nc::kStepRows];
    const bf16 *rk[kMaxLanes], *rv[kMaxLanes];
    int32_t ppos[q27::kMaxLanes], pn[q27::kMaxLanes];
    const bf16 *prk[q27::kMaxLanes], *prv[q27::kMaxLanes];
  };
  struct DraftAsk {                         // what it drafts after
    int32_t pos[kMaxLanes], ids[kMaxLanes * ddims::kBlock];
    const bf16 *rk[kMaxLanes], *rv[kMaxLanes];
    uint64_t rng[kMaxLanes][2];
  };
  struct Io {
    DraftCtx dctx;
    DraftAsk ask;
    int32_t chain[ddims::kDraft * kMaxLanes];  // its drafts, as draft_d_
    nc::LaneMap ver, ctx, dr[M::kDrafts];
    int32_t pos, mpos, end;                 // a chunk's position, the MTP block's, the length after it
    int32_t pad;
    int32_t cut[kMaxCuts], mcut[kMaxCuts];  // pos, mpos of a pass's chunks
    int32_t last[kMaxLanes], ctx_ids[nc::kStepRows], more[nc::kStepRows];
    uint64_t keys[nc::kStepRows], dkeys[M::kDrafts][kMaxLanes];
  };
  Io *io_ = nullptr, *io_d_ = nullptr;
  int32_t *keep_ = nullptr, *keep_d_ = nullptr;  // [kMaxLanes]
  int32_t *tok_d_ = nullptr, *draft_d_ = nullptr;  // [kStepRows] the rows' tokens; [kDrafts][kMaxLanes]
  int32_t *tok_ = nullptr, *draft_ = nullptr;      // (pinned)
  float *prob_ = nullptr, *prob_d_ = nullptr;      // (mapped) the last draft's probability
  // A step's inputs of the delta rule, for commit: [layer][rep_rows_][..]
  int rep_rows_ = 0;
  float *rep_x_ = nullptr, *rep_k_ = nullptr, *rep_v_ = nullptr, *rep_g_ = nullptr, *rep_b_ = nullptr;
  float *hid_ = nullptr;           // [1 + chunk][hidden]: the MTP block's hidden inputs
  float *mtp_x_ = nullptr, *mtp_r_ = nullptr, *mtp_h_ = nullptr;  // [kMaxLanes][hidden]
  // Buffers
  int32_t *ids_d_ = nullptr, *ids_h_ = nullptr;
  static constexpr int kFewestRows = 64;  // of a full tile: kMxGroupRows or gg_moe_tile_rows()
  struct PassHost {                // a layer's experts in a pass (pinned): tab and tiles as the kernels left them
    const uint8_t *tab[2 * M::kExperts], *staged[2 * M::kExperts];
    int4 tiles[M::kExperts + kMaxPass * M::kExpertsUsed / kFewestRows];
  };
  PassHost* pass_ = nullptr;
  float *h_ = nullptr, *routed_ = nullptr, *logits_ = nullptr;
  uint8_t* scratch_ = nullptr;
  size_t scratch_bytes_ = 0, used_ = 0, peak_ = 0;
  int32_t *top_i_ = nullptr;
  float* top_l_ = nullptr;
  static constexpr int kHeadRows = 32;
};

}  // namespace q27
