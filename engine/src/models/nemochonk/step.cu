// See step.h.
#include "step.h"

#include "gdn_body.cuh"
#include "launch.cuh"
#include "mx_gemm.cuh"
#include "ops_dev.cuh"

namespace q27::nc {
namespace {

// Work of a launch: `blocks` CTAs of kStepThreads threads (which some leave idle), run(b) one of them.
template <int G>
struct Products {
  GemmArgs a[kProducts];
  int8_t f[kProducts];
  int nx[kProducts], ny[kProducts], first[kProducts + 1];
  int n = 0, blocks = 0;
  __device__ __forceinline__ void run(int b) const {
    int i = 0;
    while (i + 1 < n && b >= first[i + 1]) i++;
    b -= first[i];
    const int x = b % nx[i], y = b / nx[i] % ny[i], z = b / nx[i] / ny[i];
    if (f[i] == int8_t(Mx::W8)) mx_gemm_body<Mx::W8, G>(a[i], x, y, z);
    else if (f[i] == int8_t(Mx::W4)) mx_gemm_body<Mx::W4, 1>(a[i], x, y, z);  // (the experts: a row each)
    else mx_gemm_body<Mx::B16, G>(a[i], x, y, z);
  }
};
int group_of(int rows) { return rows <= 8 ? 1 : rows <= 16 ? 2 : 4; }
template <int G>
Products<G> products(const Product* p, int n) {
  Q27_CHECK(n <= kProducts, "step: too many products");
  Products<G> o = {};
  o.n = n, o.first[0] = 0;
  for (int i = 0; i < n; i++) {
    const Product& q = p[i];
    Q27_CHECK(q.N % 16 == 0 && q.K % 128 == 0 && q.rows > 0 && (q.eids || q.f != Mx::W4), "step: a product");
    GemmArgs& g = o.a[i];
    g.rows = q.rows, g.N = q.N, g.K = q.K, g.segs = 1, g.div = q.div, g.w = q.w, g.tab = q.tab, g.eids = q.eids;
    set_act(g, q.f, q.a);
    g.skip = q.skip, g.skip_bytes = q.skip_bytes, g.part = q.part;
    g.counters = q.counters, g.relu2 = q.relu2, g.splits = product_splits(q), g.x = q.out.x, g.o = q.out.a;
    o.f[i] = int8_t(q.f);
    o.nx[i] = row_blocks(q.N), o.ny[i] = q.eids ? q.rows : (q.rows + 8 * G - 1) / (8 * G);
    o.first[i + 1] = o.first[i] + o.nx[i] * o.ny[i] * product_splits(q);
  }
  o.blocks = o.first[n];
  return o;
}

__device__ __forceinline__ Part whole(const float* p, int rows, int N) {
  Part o;
  o.p = p, o.rows = rows, o.N = N;
  return o;
}
struct RouteOp {
  Route r;
  int blocks;
  explicit RouteOp(const Route& x) : r(x), blocks((x.T + 7) / 8) {}
  __device__ __forceinline__ void run(int b) const { route_body(whole(r.logits, r.T, M::kExperts), r.bias, r.T, r.ids, r.w, b * 8 + threadIdx.x / 32); }
};
struct PublishOp {
  Publish u;
  int blocks;
  explicit PublishOp(const Publish& x) : u(x), blocks(x.T > 0) {}
  __device__ __forceinline__ void run(int) const { publish_body(u.ids, u.lat, u.T, u.link); }
};
struct CombineOp {
  Combine c;
  int blocks;
  explicit CombineOp(const Combine& x) : c(x), blocks(x.T) {}
  __device__ __forceinline__ void run(int b) const {
    if (threadIdx.x < M::kExpertsUsed * (M::kLatent / 32)) combine_body(whole(c.y, c.T * M::kExpertsUsed, M::kLatent), nullptr, c.w, c.nw, c.out, c.link, c.ids, b);
  }
};
struct PrepOp {
  GdpPrep g;
  int blocks;
  explicit PrepOp(const GdpPrep& x) : g(x), blocks(x.T * M::kKHeads) {}
  __device__ __forceinline__ void run(int b) const {
    if (threadIdx.x >= kPrepThreads) return;
    gdp_prep_body([&](int64_t t, int c) { return g.x[t * M::kGdpIn + c]; }, [&](int t, int h) { return g.alpha[t * g.ld_a + h]; },
                  [&](int t, int i) { return g.beta[t * g.ld_b + i]; }, g.conv, g.conv_w, g.a, g.dt, g.q, g.k, g.v, g.g, g.b,
                  g.lm, g.stride, b / M::kKHeads, b % M::kKHeads);
  }
};
struct StepsOp {
  GdpSteps g;
  int blocks;
  static constexpr int kC = M::kVDim / kCols;
  explicit StepsOp(const GdpSteps& x) : g(x), blocks(x.lanes * M::kVHeads * kC) {}
  __device__ __forceinline__ void run(int b) const {
    const int z = b / (M::kVHeads * kC), y = b / M::kVHeads % kC, h = b % M::kVHeads;
    const int64_t r = int64_t(g.lm->first[z]) * M::kUpdates;
    const int T = (g.lm->first[z + 1] - g.lm->first[z]) * M::kUpdates;
    gdn_recurrent_body<M>(h, y * kCols, g.q + r * M::kQ, g.k + r * M::kQ, g.v + r * M::kGv, g.g + r * M::kVHeads,
                          g.b + r * M::kVHeads, T, g.ssm + g.lm->lane_slot[z] * g.stride, nullptr, g.o + r * M::kGv);
  }
};
struct KvStoreOp {
  KvStore k;
  int blocks;
  explicit KvStoreOp(const KvStore& x) : k(x), blocks(x.T) {}
  __device__ __forceinline__ void run(int b) const {
    if (threadIdx.x < 160)
      kv_store_body([&](int64_t t, int c) { return k.x[t * k.ld + c]; }, k.k_at, k.v_at, k.ik, k.nw, k.nb, k.sq, k.pool, b);
  }
};

constexpr int kLines = 8;  // cache lines a thread prefetches
__device__ __forceinline__ void prefetch(const uint8_t* p, const uint8_t* end) {
#pragma unroll
  for (int i = 0; i < kLines; i++) {
    const uint8_t* q = p + int64_t(i * kStepThreads + threadIdx.x) * 128;
    if (q < end) asm volatile("prefetch.global.L2 [%0];" ::"l"(q));
  }
}
constexpr int64_t kPrefetchBytes = int64_t(kLines) * kStepThreads * 128;
struct PrefetchOp {
  Prefetch f;
  int blocks = 0;
  explicit PrefetchOp(const Prefetch& x) : f(x) {
    for (int i = 0; i < x.n; i++) blocks += int((x.bytes[i] + kPrefetchBytes - 1) / kPrefetchBytes);
  }
  __device__ __forceinline__ void run(int b) const {
    int i = 0;
    for (int m; i + 1 < f.n && b >= (m = int((f.bytes[i] + kPrefetchBytes - 1) / kPrefetchBytes)); i++) b -= m;
    prefetch(f.p[i] + b * kPrefetchBytes, f.p[i] + f.bytes[i]);
  }
};
__device__ float warps3_sum(float v, float* red) {  // (a block of three warps' threads; the others are gone)
  v = warp_sum(v);
  if (threadIdx.x % 32 == 0) red[threadIdx.x / 32] = v;
  __syncthreads();
  v = red[0] + red[2] + red[1];  // (the order of block_sum)
  __syncthreads();
  return v;
}
struct PortOp {
  float* h;
  int blocks;
  bool write;
  float mix[kS][kS], wr[kS], rd[2][kS];
  Part y0, y1;
  int reads;
  const float* norm[2];
  Out out[2];
  const float *ln_w, *ln_b;
  Out ln;
  explicit PortOp(const PortWork& x) : h(x.h), blocks(x.T), write(x.mix != nullptr), y0(x.y0), y1(x.y1), reads(x.reads),
                                       norm{x.norm[0], x.norm[1]}, out{x.out[0], x.out[1]}, ln_w(x.ln_w), ln_b(x.ln_b), ln(x.ln) {
    static_assert(kD / 32 == 96);
    for (int r = 0; r < kS; r++) {
      wr[r] = write ? x.write[r] : 0.f;
      for (int k = 0; k < kS; k++) mix[r][k] = write ? x.mix[r * kS + k] : 0.f;
      for (int i = 0; i < 2; i++) rd[i][r] = i < reads ? x.read[i][r] : 0.f;
    }
  }
  static __device__ __forceinline__ void add(const Part& p, int64_t t, int b, float* y) {
    const float4* q = reinterpret_cast<const float4*>(p.p + t * p.N + b * 32);
    const int64_t stride = int64_t(p.rows) * p.N / 4;
    for (int k = 0; k < p.splits; k += 4) {
      float4 x[4][8];
#pragma unroll
      for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 8; j++) x[i][j] = k + i < p.splits ? q[(k + i) * stride + j] : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 8; j++) y[4 * j] += x[i][j].x, y[4 * j + 1] += x[i][j].y, y[4 * j + 2] += x[i][j].z, y[4 * j + 3] += x[i][j].w;
    }
  }
  __device__ __forceinline__ void run(int t) const {
    const int b = threadIdx.x;
    if (b >= kD / 32) return;
    __shared__ float red[3];
    float x[kS][32];
#pragma unroll
    for (int s = 0; s < kS; s++)
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const float4 f = reinterpret_cast<const float4*>(h + (int64_t(t) * kS + s) * kD + b * 32)[j];
        x[s][4 * j] = f.x, x[s][4 * j + 1] = f.y, x[s][4 * j + 2] = f.z, x[s][4 * j + 3] = f.w;
      }
    if (write) {
      float y[32], z[32];
#pragma unroll
      for (int j = 0; j < 32; j++) y[j] = 0.f, z[j] = 0.f;
      add(y0, t, b, y);
      if (y1.p) {
        add(y1, t, b, z);
#pragma unroll
        for (int j = 0; j < 32; j++) y[j] += z[j];
      }
#pragma unroll
      for (int j = 0; j < 32; j++) {
        float o[kS];
#pragma unroll
        for (int r = 0; r < kS; r++) {
          o[r] = wr[r] * y[j];
#pragma unroll
          for (int s = 0; s < kS; s++) o[r] += mix[r][s] * x[s][j];
        }
#pragma unroll
        for (int r = 0; r < kS; r++) x[r][j] = o[r];
      }
#pragma unroll
      for (int s = 0; s < kS; s++)
#pragma unroll
        for (int j = 0; j < 8; j++)
          reinterpret_cast<float4*>(h + (int64_t(t) * kS + s) * kD + b * 32)[j] =
              make_float4(x[s][4 * j], x[s][4 * j + 1], x[s][4 * j + 2], x[s][4 * j + 3]);
    }
    for (int i = 0; i < reads; i++) {
      float v[32], sq = 0.f;
#pragma unroll
      for (int j = 0; j < 32; j++) {
        v[j] = 0.f;
#pragma unroll
        for (int s = 0; s < kS; s++) v[j] += (i ? rd[1][s] : rd[0][s]) * x[s][j];
        sq += v[j] * v[j];
      }
      const float r = rsqrtf(warps3_sum(sq, red) / kD + M::kEps);
      const float* w = i ? norm[1] : norm[0];
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const float4 g = reinterpret_cast<const float4*>(w + b * 32)[j];
        v[4 * j] *= r * g.x, v[4 * j + 1] *= r * g.y, v[4 * j + 2] *= r * g.z, v[4 * j + 3] *= r * g.w;
      }
      if (i) {
        emit32(out[1], t, kD, b, v);
        continue;
      }
      emit32(out[0], t, kD, b, v);
      if (!ln_w) continue;
      float sum = 0.f;
#pragma unroll
      for (int j = 0; j < 32; j++) sum += v[j];
      const float mean = warps3_sum(sum, red) / kD;
      sq = 0.f;
#pragma unroll
      for (int j = 0; j < 32; j++) v[j] -= mean, sq += v[j] * v[j];
      const float q = rsqrtf(warps3_sum(sq, red) / kD + M::kIdxEps);
#pragma unroll
      for (int j = 0; j < 32; j++) v[j] = v[j] * q * ln_w[b * 32 + j] + ln_b[b * 32 + j];
      emit32(ln, t, kD, b, v);
    }
  }
};

template <class A, class... R>
struct Works {
  A a;
  Works<R...> r;
  Works(const A& x, const R&... y) : a(x), r(y...) {}
  int blocks() const { return a.blocks + r.blocks(); }
  __device__ __forceinline__ void run(int b) const {
    if (b < a.blocks) a.run(b);
    else r.run(b - a.blocks);
  }
};
template <class A>
struct Works<A> {
  A a;
  explicit Works(const A& x) : a(x) {}
  int blocks() const { return a.blocks; }
  __device__ __forceinline__ void run(int b) const { a.run(b); }
};

template <class W>
__global__ void __launch_bounds__(kStepThreads) step_kernel(const __grid_constant__ W w) {
  pdl_trigger();
  pdl_wait();
  w.run(blockIdx.x);
}
template <class... O>
void go(cudaStream_t s, const O&... o) {
  const Works<O...> w(o...);
  if (w.blocks() == 0) return;
  launch_pdl(step_kernel<Works<O...>>, dim3(unsigned(w.blocks())), dim3(kStepThreads), 0, s, w);
  Q27_CUDA(cudaGetLastError());
}
// f(products of the group size the widest one needs)
template <class F>
void with_products(const Product* p, int n, const F& f) {
  int G = 1;
  for (int i = 0; i < n; i++)
    if (!p[i].eids) G = std::max(G, group_of(p[i].rows));
  if (G == 1) f(products<1>(p, n));
  else if (G == 2) f(products<2>(p, n));
  else f(products<4>(p, n));
}

}  // namespace

int product_splits(const Product& p) { return (p.K + kMxSeg - 1) / kMxSeg; }
int product_counters(const Product& p) { return p.rows * row_blocks(p.N); }

void step_port(const PortWork& w, const Prefetch& pf, cudaStream_t s) { go(s, PortOp(w), PrefetchOp(pf)); }
void step_route(const Route& r, const Prefetch& pf, cudaStream_t s) { go(s, RouteOp(r), PrefetchOp(pf)); }
void step_products(const Product* p, int n, const Publish& u, const Prefetch& pf, cudaStream_t s) {
  with_products(p, n, [&](const auto& x) { go(s, PublishOp(u), x, PrefetchOp(pf)); });
}
void step_products(const Product* p, int n, const GdpPrep& g, const KvStore& k, const Prefetch& pf, cudaStream_t s) {
  with_products(p, n, [&](const auto& x) { go(s, PrepOp(g), KvStoreOp(k), x, PrefetchOp(pf)); });
}
void step_products(const Product* p, int n, const GdpSteps& g, const Prefetch& pf, cudaStream_t s) {
  with_products(p, n, [&](const auto& x) { go(s, StepsOp(g), x, PrefetchOp(pf)); });
}
void step_products(const Product* p, int n, const Combine& c, const Prefetch& pf, cudaStream_t s) {
  with_products(p, n, [&](const auto& x) { go(s, CombineOp(c), x, PrefetchOp(pf)); });
}

}  // namespace q27::nc
