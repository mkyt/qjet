// A decode step's work (that of ops.h and mx.h) as tasks of one resident launch (step.cu). Launched one after the other,
// the small kernels between the products leave the memory idle: each takes about 1 us of latencies whatever it computes,
// and nothing runs next to it. Here every free block takes an item of the first task that can run; one that finds none
// loads the weights of a product to come into its registers, or prefetches them into the L2 cache. The short tasks have
// blocks of their own, and so have the copies of experts that move between the memories (ExpertMoves).
#pragma once

#include <initializer_list>

#include "mx.h"
#include "ops.h"

namespace q27::nc {

// A product, its splits added up (relu2: then the activation function) into out's formats [rows][N]. gg: GGUF block
// weights gt (step_gg_type) and q8_1 rows, without part and counters; out.x's rows are ld apart (0: N).
struct Product {
  bool gg = false;
  GgType gt = GgType::kQ8_0;
  const int8_t* gq = nullptr;
  const float2* gs = nullptr;
  int ld = 0;
  Mx f = Mx::W8;
  int rows = 0, N = 0, K = 0;
  MxAct a;
  const uint8_t* w = nullptr;
  float* part = nullptr;        // [product_splits][rows][N] (scratch)
  int32_t* counters = nullptr;  // [product_counters], 0 (and 0 again afterwards)
  bool relu2 = false;
  Out out;
};

// An expert that is not the CPU's and up to 8 of the step's assignments of it (10 t + j; -1: none). One that more tokens
// chose has several entries: its weights are read once an entry.
struct ExpertWork {
  const uint8_t *up, *down;
  int16_t a[8];
};
struct Route {
  const float* logits = nullptr;  // [T][kExperts]
  const float* bias = nullptr;
  const uint8_t* const* tab = nullptr;  // the layer's [2][kExperts] addresses, for the L2 cache
  int T = 0;
  int32_t* ids = nullptr;
  float* w = nullptr;
  ExpertWork* work = nullptr;  // [T x kExpertsUsed] at most, and their number
  int32_t* nwork = nullptr;
  int32_t* counter = nullptr;  // 0 (and 0 again afterwards)
  const uint8_t* skip = nullptr;  // (the CPU's experts)
  size_t skip_bytes = 0;
};
// The routed experts' first matrices and activation function (down: the second ones, by columns) for all tokens that chose them.
struct Experts {
  const ExpertWork* work = nullptr;
  const int32_t* nwork = nullptr;
  bool down = false;
  int T = 0;
  const int32_t* ids = nullptr;          // few rows, in place of work: Route's ids, tab and skip
  const uint8_t* const* tab = nullptr;
  const uint8_t* skip = nullptr;
  size_t skip_bytes = 0;
  MxAct in;   // [T][kLatent], down: [T x kExpertsUsed][kExpertInter]
  bool gg = false;                       // GGUF block weights gt, q8_1 rows (the second matrices not by columns)
  GgType gt = GgType::kQ8_0;
  const int8_t* gq = nullptr;
  const float2* gs = nullptr;
  Out out;    // [T x kExpertsUsed][kExpertInter], down: fp32 [T x kExpertsUsed][kLatent]
};
struct Publish {
  const int32_t* ids = nullptr;
  Out lat;    // int8 blocks or q8_1
  int T = 0;
  ExpertLink link;
};
struct Combine {
  const float* y = nullptr;  // [T][kExpertsUsed][kLatent]
  const float *w = nullptr, *nw = nullptr;
  int T = 0;
  Out out;
  ExpertLink link;
  const int32_t* ids = nullptr;
};
struct GdpPrep {  // gdp_prep of lanes: x [T][kGdpIn], alpha [T][ld_a], beta [T][ld_b]
  const float *x = nullptr, *alpha = nullptr, *beta = nullptr;
  int ld_a = 0, ld_b = 0;
  const float *conv = nullptr, *conv_w = nullptr, *a = nullptr, *dt = nullptr;
  int T = 0;
  float *q = nullptr, *k = nullptr, *v = nullptr, *g = nullptr, *b = nullptr;
  const LaneMap* lm = nullptr;
  int64_t stride = 0;
};
struct GdpSteps {
  const float *q = nullptr, *k = nullptr, *v = nullptr, *g = nullptr, *b = nullptr;
  const LaneMap* lm = nullptr;
  int lanes = 0;
  const float* ssm = nullptr;
  int64_t stride = 0;
  float* o = nullptr;
};
struct KvStore {
  const float* x = nullptr;  // [T][ld]
  int ld = 0, k_at = 0, v_at = 0;
  Part ik;
  const float *nw = nullptr, *nb = nullptr;
  int T = 0;
  Seq sq;
  uint8_t* pool = nullptr;
};
struct GdpOut {
  const float *o = nullptr, *z = nullptr;  // [T][kUpdates][kGv], [T][ldz]
  int ldz = 0;
  const float* w = nullptr;
  int T = 0;
  Out out;
};
// The three tasks in one, for few rows: a hand-over takes longer than their work. An item a (lane, head).
struct Gdp {
  GdpPrep p;  // (q: not written)
  GdpSteps t;  // (o: not written)
  GdpOut u;
};

int product_splits(const Product& p);
int product_counters(const Product& p);
bool step_gg_type(GgType t);  // the block types a launch's products take

// The tasks of one launch. A task runs after the tasks `after` (their numbers, from add). Of the tasks that can run, a
// free block takes an item of the first one added: what others wait for should come before what can fill their waits.
class Flow {
 public:
  struct Args;
  static constexpr int kTasks = 144, kDeps = 6, kFewRows = 8;
  static constexpr int kCtl = 32 + 3 * kTasks;  // int32 of a launch's control block, 0 when it starts
  using Deps = std::initializer_list<int>;       // (-1: none)
  Flow();
  ~Flow();
  int add(const Product& p, Deps after);
  int add(const PortWork& w, Deps after);
  int add(const Route& r, Deps after);
  int add(const Experts& e, Deps after);
  int add(const Publish& u, Deps after);
  int add(const Combine& c, Deps after);
  int add(const GdpPrep& g, Deps after);
  int add(const GdpSteps& g, Deps after);
  int add(const GdpOut& g, Deps after);
  int add(const Gdp& g, Deps after);         // (at most kFewRows rows)
  int add(const KvStore& k, Deps after);
  void moves(const MovesLink& m);  // (the launches to come copy experts too)
  bool empty() const;
  void launch(int32_t* ctl, cudaStream_t s);  // (empties the flow)

 private:
  template <class W>
  int put(int kind, const W& w, int items, Deps after);
  Args* a_;
  int group_ = 1;
  bool gg_ = false;  // the launch's products are of GGUF weights or BF16
};

}  // namespace q27::nc
