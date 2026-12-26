// NemoChonk Nano 95B A7B runner: the weights on the device, the routed experts split between VRAM and pinned host
// memory (each expert in one of them; the products read either in place, so where an expert lies changes no output),
// several sequences (one running, the others parked), the prefix cache, sampling. A sequence's state is the GDP layers'
// recurrent state and convolution inputs (31.6 MB, whatever its length) and the attention layers' KV pages (about
// 5.2 KB a token). The computation is reference/nemochonk/model.py's.
#pragma once

#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "nemochonk.h"
#include "memory.h"
#include "ops.h"
#include "prefix_cache.h"
#include "spec.h"
#include "weights.h"

namespace q27 {

class NemoChonkModel {
 public:
  using M = NemoChonk95B;
  struct Options {
    std::string path;           // the release's directory or a GGUF file
    int max_tokens = 32768;     // a sequence's capacity
    int prefill_chunk = 1024;   // tokens per forward chunk at most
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
  // Runs ids; f(position, ids, log-probs) with the k most likely next tokens, for every position or the last one.
  using TopkFn = std::function<void(int, const int32_t*, const float*)>;
  void forward_topk(const int32_t* ids, int n, int k, const TopkFn& f, bool last_only = false);
  // Prompt chunks without logits while more than one chunk of ids is left, at least `budget` tokens; returns the tokens
  // run (the rest goes to forward_sample, with the same chunk cuts as one call over all of it).
  int prefill(const int32_t* ids, int n, int budget);
  // Runs ids and samples the token after the last one, the draw keyed by (seed, its sequence index).
  int32_t forward_sample(const int32_t* ids, int n, const Sampling& smp);
  const Logprobs& logprobs() const { return last_lp_; }
  void penalty_init(const int32_t* ids, int n);
  void bias_set(const int32_t* ids, const float* vals, int n, int eos_before);
  static constexpr int kMaskWords = (M::kVocab + 31) / 32;
  static constexpr int kMaskRows = 1;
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
  int cache_grow(int n);
  void cache_stats(int64_t* out) const;
  std::string memory_report() const;
  void device_memory(int64_t* out) const;
  void configure();  // re-reads the experiment switches (NEMOCHONK_GRAPH)

 private:
  struct Seq {
    int pos = 0;
    std::vector<int32_t> ids;
    std::vector<int32_t> pages;  // logical page -> pool page (0: none)
    std::vector<int32_t> plan;   // checkpoint positions of the running prefill (ascending)
  };
  struct Area {
    bool used = false;
    Seq seq;
    float* state = nullptr;      // the parked sequence's GDP states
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
    const uint8_t* const* tab[2] = {nullptr, nullptr};  // [kExperts] device addresses
  };
  // Rows in the formats their products read.
  struct In {
    nc::Out o;
    int8_t* q8 = nullptr;
    float2* ds = nullptr;
    int K = 0;
  };

  void* dalloc(size_t bytes, const char* what);
  template <class T>
  T* dalloc_t(size_t n, const char* what) { return static_cast<T*>(dalloc(n * sizeof(T), what)); }
  const float* load_f32(const std::string& name, int64_t n);
  void load_mat(const std::vector<std::string>& names, Mat& m);
  void load_port(const std::string& pre, Port& p);
  void load_layer(int i);
  void place_experts();
  void alloc_buffers();

  // Scratch of one phase of a layer (reset at its start).
  void* scratch(size_t bytes);
  void phase() { used_ = 0; }
  enum : unsigned { kF32 = 1, kMx8 = 2, kBf16 = 4, kQ8 = 8 };
  static unsigned needs(const nc::Linear& l);
  static unsigned needs(const Mat& m);
  In in(int T, int K, unsigned need);
  void ready(const In& x, int T);  // after the kernel that fills x.o: the q8_1 rows
  nc::Part mul(const nc::Linear& l, const In& x, int T, int row0 = 0);
  nc::Part mul(const Mat& m, const In& x, int T);   // (several pieces: joined into one matrix)
  const float* dense(const nc::Part& p);            // the partials summed ([rows][N])

  // ids_d_[0..T) at the position -> h_ [T][streams][hidden]. len: at least the sequence's length after them (launch
  // sizes; the kernels bound themselves by the position on the device).
  void forward(int T, int len);
  void routed(const Layer& L, int T);
  nc::Part gdp(const Layer& L, int T);
  nc::Part mqa(const Layer& L, int T, int len);
  void head(int row0, int T, float* logits);
  void run_chunk(const int32_t* ids, int n);
  int chunk_cut(int n) const;  // the next chunk's tokens of n left: to a multiple of 64, a planned checkpoint
  void clear_graphs();

  // seqs.cc
  void ensure_pages(int end);  // throws KvFull (nothing launched) when the pool has no page left
  void drop_pages(Seq& s);
  void upload_table(int from_page = 0);
  void set_pos();
  int alloc_page();
  void park_rows(int a);
  void save_checkpoint(const Seq& s, const float* state = nullptr);  // (state: a parked sequence's)
  bool evict_checkpoint();
  int take_slot();
  int ckpt_pages() const;
  void sync() const { Q27_CUDA(cudaStreamSynchronize(s_)); }

  std::unique_ptr<nc::Weights> w_;
  Options opt_;
  int max_tokens_, chunk_;
  Seq seq_;
  std::vector<Area> areas_;
  PagePool pool_;
  size_t free_at_start_ = 0;
  // Decode steps as CUDA graphs, by (rows, len): captured the second time a shape is seen.
  struct StepGraph {
    int seen = 0;
    cudaGraphExec_t exec = nullptr;
  };
  std::map<std::pair<int, int>, StepGraph> graphs_;
  bool graphs_on_ = true;
  static constexpr int kGraphRows = 4;
  // Prefix cache
  std::vector<Checkpoint> ckpts_;
  std::vector<float*> slot_mem_;
  std::vector<bool> slot_used_;
  int max_slots_ = 0;
  uint64_t use_clock_ = 0;
  CacheStats cstats_;
  // Sampling
  uint32_t* pen_ = nullptr;     // penalty counts [1 + areas][vocab] (row 0: the running sequence)
  BiasList* bias_ = nullptr;    // [1 + areas]
  uint32_t *mask_host_ = nullptr, *mask_dev_ = nullptr;
  Logprobs *lp_ = nullptr, *lp_dev_ = nullptr;
  Logprobs last_lp_ = {};
  float* lpv_ = nullptr;
  int32_t* lpi_ = nullptr;
  uint64_t* skey_ = nullptr;
  int32_t* sampled_ = nullptr;
  std::vector<std::pair<std::string, size_t>> items_;  // (memory_report)
  size_t expert_vram_ = 0, expert_ram_ = 0;
  cudaStream_t s_ = nullptr;
  std::vector<void*> owned_;
  std::vector<Layer> layers_;
  const float* head_norm_ = nullptr;
  float head_read_[M::kStreams];
  Mat lm_head_;
  bf16 *embed_h_ = nullptr;        // pinned host memory [vocab][hidden]
  const bf16* embed_ = nullptr;    // its device address
  uint8_t* ex_host_ = nullptr;     // the experts in pinned host memory
  size_t dev_bytes_ = 0;

  int gdps_ = 0, mqas_ = 0;
  // Sequence state
  float *conv_ = nullptr, *ssm_ = nullptr;  // (one allocation: conv, then ssm; kStateFloats)
  uint8_t* kv_ = nullptr;          // [mqa layer][pool page][kPageBytes]; page 0: unmapped table entries
  int pages_ = 0;                  // logical pages of a sequence
  int *pt_ = nullptr, *pos_d_ = nullptr;
  static constexpr int64_t kConvState = int64_t(M::kConvDim) * (M::kConvK - 1);
  static constexpr int64_t kSsmState = int64_t(M::kVHeads) * M::kKDim * M::kVDim;
  size_t state_bytes() const { return size_t(gdps_) * size_t(kConvState + kSsmState) * 4; }
  // Buffers
  int32_t *ids_d_ = nullptr, *ids_h_ = nullptr;
  float *h_ = nullptr, *routed_ = nullptr, *logits_ = nullptr;
  uint8_t* scratch_ = nullptr;
  size_t scratch_bytes_ = 0, used_ = 0, peak_ = 0;
  int32_t *top_i_ = nullptr;
  float* top_l_ = nullptr;
  static constexpr int kHeadRows = 32;
};

}  // namespace q27
