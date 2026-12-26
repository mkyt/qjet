// A decode step's launches (step.cu): the work of ops.h and mx.h that can run at the same time, in one launch. A block
// of the kernels takes about 1 us of latencies whatever it computes, so a step of small launches one after the other
// is slow; and while the short ones run, prefetches stream the next products' weights into the L2 cache. The results
// have the bits of the separate launches (the same device code).
#pragma once

#include "mx.h"
#include "ops.h"

namespace q27::nc {

// A product, its splits added up (relu2: then the activation function) into out's formats [rows][N].
struct Product {
  Mx f = Mx::W8;
  int rows = 0, N = 0, K = 0;
  MxAct a;
  const uint8_t* w = nullptr;
  // An expert a row instead (mx_experts_each)
  const uint8_t* const* tab = nullptr;
  const int32_t* eids = nullptr;
  int div = 1;
  const uint8_t* skip = nullptr;
  size_t skip_bytes = 0;
  float* part = nullptr;        // [product_splits][rows][N] (scratch)
  int32_t* counters = nullptr;  // [product_counters], 0 (and 0 again afterwards)
  bool relu2 = false;
  Out out;
};
constexpr int kProducts = 6;

struct Route {
  const float* logits = nullptr;  // [T][kExperts]
  const float* bias = nullptr;
  int T = 0;
  int32_t* ids = nullptr;
  float* w = nullptr;
};
struct Publish {
  const int32_t* ids = nullptr;
  MxAct lat;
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
// The residual streams between two parts of the network: write_back of a branch's output (y0, y1), then read_norm for
// up to two branches, and layer_norm of the first one's row.
struct PortWork {
  float* h = nullptr;
  int T = 0;
  const float *mix = nullptr, *write = nullptr;  // (null: nothing to write)
  Part y0, y1;
  int reads = 0;
  const float* read[2] = {nullptr, nullptr};  // [kStreams] (host)
  const float* norm[2] = {nullptr, nullptr};
  Out out[2];
  const float *ln_w = nullptr, *ln_b = nullptr;
  Out ln;
};
// Weights to stream into the L2 cache.
struct Prefetch {
  const uint8_t* p[4] = {};
  int64_t bytes[4] = {};
  int n = 0;
  void add(const uint8_t* q, int64_t b) { if (n < 4 && b > 0) p[n] = q, bytes[n++] = b; }
};
int product_splits(const Product& p);
int product_counters(const Product& p);

// The stages of a step, each one launch. Unused work: no product, T 0.
void step_port(const PortWork& w, const Prefetch& pf, cudaStream_t s);
void step_route(const Route& r, const Prefetch& pf, cudaStream_t s);
void step_products(const Product* p, int n, const Publish& u, const Prefetch& pf, cudaStream_t s);
void step_products(const Product* p, int n, const GdpPrep& g, const KvStore& k, const Prefetch& pf, cudaStream_t s);
void step_products(const Product* p, int n, const GdpSteps& g, const Prefetch& pf, cudaStream_t s);
void step_products(const Product* p, int n, const Combine& c, const Prefetch& pf, cudaStream_t s);

}  // namespace q27::nc
