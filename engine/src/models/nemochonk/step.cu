// See step.h.
#include "step.h"

#include <cstring>

#include "gdn_body.cuh"
#include "launch.cuh"
#include "mx_gemm.cuh"
#include "ops_dev.cuh"

namespace q27::nc {
namespace {

// Each task: its work items, blocks of kStepThreads threads (some leave part of them idle); run(b) one of them.
struct ProductOp {
  GemmArgs a;
  Mx f;
  int nx, ny;
  template <int G, class W>
  __device__ __forceinline__ void run(int b, const W& ready) const {
    const int x = b % nx, y = b / nx % ny, z = b / nx / ny;
    if (f == Mx::W8) mx_gemm_staged<Mx::W8, G>(a, x, y, z, ready);
    else if (f == Mx::W4) mx_gemm_staged<Mx::W4, 1>(a, x, y, z, ready);  // (the experts: a row each)
    else mx_gemm_staged<Mx::B16, G>(a, x, y, z, ready);
  }
  // The experts' products do not know their weights before they run.
  __device__ __forceinline__ bool known() const { return f != Mx::W4; }
  // Item b's weights, into the L2 cache
  __device__ __forceinline__ void prefetch(int b) const {
    const int x = b % nx, z = b / nx / ny, tile = x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
    const int S = mx_seg(f) / 32, n = min(a.K / 32 - z * S, S);
    if (tile * 16 >= a.N) return;
    const uint8_t* w = a.w + tile * mx_tile_bytes(f, a.K);
    const int bytes = n * mx_step_bytes(f);
    const uint8_t* q = w + z * S * mx_step_bytes(f);
    for (int o = lane * 128; o < bytes; o += 32 * 128) asm volatile("prefetch.global.L2 [%0];" ::"l"(q + o));
    if (f == Mx::W8 && lane < 2) asm volatile("prefetch.global.L2 [%0];" ::"l"(w + a.K / 32 * mx_step_bytes(f) + z * S / 4 * 64 + lane * 128));
  }
};
int group_of(int rows) { return rows <= 8 ? 1 : rows <= 16 ? 2 : 4; }

__device__ __forceinline__ Part whole(const float* p, int rows, int N) {
  Part o;
  o.p = p, o.rows = rows, o.N = N;
  return o;
}
struct RouteOp {
  Route r;
  explicit RouteOp(const Route& x) : r(x) {}
  static int blocks(const Route& x) { return (x.T + 7) / 8; }
  template <class W>
  __device__ __forceinline__ void run(int b, const W& ready) const {
    // (where the experts are: the products' and the CPU's tasks look the chosen ones up)
    const int64_t at = int64_t(threadIdx.x) * 128;
    if (at < 2 * M::kExperts * 8) asm volatile("prefetch.global.L2 [%0];" ::"l"(reinterpret_cast<const uint8_t*>(r.tab) + at));
    route_body(whole(r.logits, r.T, M::kExperts), r.bias, r.T, r.ids, r.w, b * 8 + threadIdx.x / 32, ready);
  }
};
struct PublishOp {
  Publish u;
  explicit PublishOp(const Publish& x) : u(x) {}
  static int blocks(const Publish& x) { return x.T > 0; }
  template <class W>
  __device__ __forceinline__ void run(int, const W& ready) const {
    ready();
    publish_body(u.ids, u.lat, u.T, u.link);
  }
};
struct CombineOp {
  Combine c;
  explicit CombineOp(const Combine& x) : c(x) {}
  static int blocks(const Combine& x) { return x.T; }
  template <class W>
  __device__ __forceinline__ void run(int b, const W& ready) const {
    combine_body(whole(c.y, c.T * M::kExpertsUsed, M::kLatent), nullptr, c.w, c.nw, c.out, c.link, c.ids, b, ready);
  }
};
struct PrepOp {
  GdpPrep g;
  explicit PrepOp(const GdpPrep& x) : g(x) {}
  static int blocks(const GdpPrep& x) { return x.T * M::kKHeads; }
  template <class W>
  __device__ __forceinline__ void run(int b, const W& ready) const {
    if (threadIdx.x >= kPrepThreads) {
      ready();
      return;
    }
    gdp_prep_body([&](int64_t t, int c) { return g.x[t * M::kGdpIn + c]; }, [&](int t, int h) { return g.alpha[t * g.ld_a + h]; },
                  [&](int t, int i) { return g.beta[t * g.ld_b + i]; }, g.conv, g.conv_w, g.a, g.dt, g.q, g.k, g.v, g.g, g.b,
                  g.lm, g.stride, b / M::kKHeads, b % M::kKHeads, ready);
  }
};
struct StepsOp {
  GdpSteps g;
  static constexpr int kC = M::kVDim / kCols;
  explicit StepsOp(const GdpSteps& x) : g(x) {}
  static int blocks(const GdpSteps& x) { return x.lanes * M::kVHeads * kC; }
  template <class W>
  __device__ __forceinline__ void run(int b, const W& ready) const {
    const int z = b / (M::kVHeads * kC), y = b / M::kVHeads % kC, h = b % M::kVHeads;
    const int64_t r = int64_t(g.lm->first[z]) * M::kUpdates;
    const int T = (g.lm->first[z + 1] - g.lm->first[z]) * M::kUpdates;
    gdn_recurrent_body<M>(h, y * kCols, g.q + r * M::kQ, g.k + r * M::kQ, g.v + r * M::kGv, g.g + r * M::kVHeads,
                          g.b + r * M::kVHeads, T, g.ssm + g.lm->lane_slot[z] * g.stride, nullptr, g.o + r * M::kGv, ready);
  }
};
struct KvStoreOp {
  KvStore k;
  explicit KvStoreOp(const KvStore& x) : k(x) {}
  static int blocks(const KvStore& x) { return x.T; }
  template <class W>
  __device__ __forceinline__ void run(int b, const W& ready) const {
    ready();
    if (threadIdx.x < 160)
      kv_store_body([&](int64_t t, int c) { return k.x[t * k.ld + c]; }, k.k_at, k.v_at, k.ik, k.nw, k.nb, k.sq, k.pool, b);
  }
};

struct GdpOutOp {
  GdpOut g;
  explicit GdpOutOp(const GdpOut& x) : g(x) {}
  static int blocks(const GdpOut& x) { return (x.T * (M::kGv / 4) + kStepThreads - 1) / kStepThreads; }
  template <class W>
  __device__ __forceinline__ void run(int b, const W& ready) const { gdp_out_body(g.o, g.z, g.ldz, g.w, g.T, g.out, int64_t(b) * kStepThreads + threadIdx.x, ready); }
};
enum Kind : uint8_t { kProduct, kPort, kRoute, kPublish, kCombine, kPrep, kSteps, kGdpOut, kKvStore };
}  // namespace

struct Flow::Args {
  static constexpr int kPool = 28 * 1024;
  int32_t* ctl;
  MovesLink moves;
  int n;
  int items[kTasks];
  uint16_t at[kTasks];    // its work's place in the pool
  uint8_t kind[kTasks];
  bool own[kTasks];       // its items belong to the first kOwners blocks
  int8_t dep[kTasks][kDeps];
  int used;
  alignas(8) uint8_t pool[kPool];
};

namespace {
// ctl: [1] blocks that have started, [3] blocks that wait with an item's weights, [8 ..] blocks on each of the owners'
// multiprocessors; [kHead + 8 i ..] of task i: the items done, taken, prefetched.
constexpr int kHead = 32;
static_assert(Flow::kCtl >= kHead + 8 * Flow::kTasks);
__device__ __forceinline__ int peek(int32_t* p) { return __nv_atomic_load_n(p, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE); }
__device__ __forceinline__ int count(int32_t* p, int n = 1) { return __nv_atomic_fetch_add(p, n, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE); }

constexpr int kResident = 2;  // blocks a multiprocessor holds (by their registers: 64 a thread are an item's weights)
// The short tasks have multiprocessors of their own, whose instruction caches keep their code: next to the products they
// would read it anew for each task, which takes longer than the work. For the same reason the tasks of a block or two (on
// which all others wait) are on yet others, by their kinds: item b is owner (first_owner(kind) + b) % kOwners's. The
// blocks on the other multiprocessors share the items of all other tasks: each takes one of the first task that can run.
constexpr int kWideSms = 24, kSingleSms = 5, kOwnerSms = kWideSms + kSingleSms;
constexpr int kWide = kWideSms * kResident, kOwners = kOwnerSms * kResident;
__device__ __forceinline__ int first_owner(int kind) {
  return kind == kPort ? kWide : kind == kRoute || kind == kPublish ? kWide + 1 : kind == kCombine || kind == kKvStore ? kWide + 2 : kind == kGdpOut ? kWide + 3 : 0;
}
// Blocks (on multiprocessors of their own) that copy the experts that move, and take items when there are none.
constexpr int kMoverSms = 2, kMovers = kMoverSms * kResident;
constexpr unsigned kPollNs = 64;
constexpr int kStaged = 96;          // blocks that may wait with weights in their registers (never all: others run what they wait for)
constexpr unsigned kAheadNs = 1000;  // a block's pause after the prefetch of an item's weights

// This block's number among the owners, or kOwners and more (kOwners + kMovers and more: no mover). (All blocks are resident at once, kResident on each
// multiprocessor.)
__device__ __forceinline__ int owner(int32_t* ctl) {
  __shared__ int number;
  if (threadIdx.x == 0) {
    __nv_atomic_fetch_add(ctl + 1, 1, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
    int sm, n;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
    asm volatile("mov.u32 %0, %%nsmid;" : "=r"(n));
    if (n * kResident != int(gridDim.x)) number = blockIdx.x;  // (the numbers may have gaps)
    else if (sm >= kOwnerSms) number = kOwners + (sm < kOwnerSms + kMoverSms ? 0 : kMovers);
    else {
      const int k = __nv_atomic_fetch_add(ctl + 8 + sm % 24, sm < 24 ? 1 : 256, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
      number = sm < kWideSms ? sm + kWideSms * (k & 255) : kWide + sm - kWideSms + kSingleSms * (k >> 8);
    }
  }
  __syncthreads();
  const int i = number;
  __syncthreads();
  return i;
}

// A chunk of the experts that move, if there is one.
__device__ __forceinline__ bool move_chunk(const MovesLink& m) {
  __shared__ int s_chunk;
  __shared__ uint32_t s_goal;
  if (threadIdx.x == 0) {
    const uint32_t goal = *const_cast<volatile uint32_t*>(&m.list->goal);
    uint32_t t = __nv_atomic_load_n(m.count, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
    s_chunk = -1, s_goal = goal;
    if (t != goal) {
      __threadfence_system();  // (the list was written before its goal)
      while (t != goal && !__nv_atomic_compare_exchange_n(m.count, &t, t + 1, false, __NV_ATOMIC_RELAXED, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE)) {}
      if (t != goal) s_chunk = int(t - (goal - m.list->chunks));
    }
  }
  __syncthreads();
  const int c = s_chunk;
  const uint32_t goal = s_goal;
  __syncthreads();
  if (c < 0) return false;
  const int64_t bytes = m.list->bytes;
  const int each = int((bytes + ExpertMoves::kChunk - 1) / ExpertMoves::kChunk), k = c / each;
  const int64_t at = int64_t(c % each) * ExpertMoves::kChunk + int64_t(threadIdx.x) * 16;
  const uint8_t *hot = m.list->hot[k] + at, *cold = m.list->cold[k] + at;
  uint8_t *vram = m.list->vram[k] + at, *host = m.list->host[k] + at;
  constexpr int R = int(ExpertMoves::kChunk / (kStepThreads * 16)), kStride = kStepThreads * 16;
  const int64_t left = bytes - at;  // (a multiple of 16)
  uint4 a[R], b[R];
#pragma unroll
  for (int r = 0; r < R; r++) {
    a[r] = b[r] = make_uint4(0, 0, 0, 0);
    if (r * kStride < left) a[r] = __ldcg(reinterpret_cast<const uint4*>(hot + r * kStride)), b[r] = __ldcg(reinterpret_cast<const uint4*>(cold + r * kStride));
  }
#pragma unroll
  for (int r = 0; r < R; r++)
    if (r * kStride < left) *reinterpret_cast<uint4*>(vram + r * kStride) = a[r], *reinterpret_cast<uint4*>(host + r * kStride) = b[r];
  __threadfence_system();
  __syncthreads();
  if (threadIdx.x == 0 && __nv_atomic_fetch_add(m.count + 1, 1u, __NV_ATOMIC_ACQ_REL, __NV_THREAD_SCOPE_DEVICE) + 1u == goal) {
    __threadfence_system();
    *const_cast<volatile uint32_t*>(&m.list->done) = goal;
  }
  return true;
}

// What a block does next: item b of task i, which can run now or (staged) will once its weights are loaded; prefetch the
// weights of that item; look again; leave.
struct Next {
  enum : int { kRun, kStage, kPrefetch, kIdle, kLeave };
  int what, i, b;
};
// From task `from` on, all before which are taken (updated). wait: until there is something. In the first warp; the block's others wait.
template <class A>
__device__ __forceinline__ Next next_item(const A& w, int& from, bool wait) {
  __shared__ Next next;
  __shared__ int s_from;
  if (threadIdx.x < 32) {
    const int lane = threadIdx.x;
    Next x = {Next::kIdle, 0, 0};
    for (;;) {
      const int j = from + lane;
      const bool mine = j < w.n && !w.own[j];
      const bool open = mine && peek(w.ctl + kHead + 8 * j + 1) < w.items[j];
      bool can = open;
#pragma unroll
      for (int d = 0; d < Flow::kDeps; d++) {
        const int k = open ? w.dep[j][d] : -1;
        if (k >= 0) can &= peek(w.ctl + kHead + 8 * k) >= w.items[k];
      }
      const uint32_t left = __ballot_sync(0xffffffffu, open), now = __ballot_sync(0xffffffffu, can);
      if (!left) {
        from += 32;
        if (from < w.n) continue;
        x.what = Next::kLeave;
        break;
      }
      from += __ffs(left) - 1;
      if (now) {
        const int l = __ffs(now) - 1;
        if (lane == l) x.i = j, x.b = count(w.ctl + kHead + 8 * j + 1), x.what = x.b < w.items[j] ? Next::kRun : Next::kIdle;
        x.i = __shfl_sync(0xffffffffu, x.i, l), x.b = __shfl_sync(0xffffffffu, x.b, l), x.what = __shfl_sync(0xffffffffu, x.what, l);
        if (x.what == Next::kIdle) continue;
        break;
      }
      // Nothing can run: the first product that will
      const uint32_t later = __ballot_sync(0xffffffffu, open && w.kind[j] == kProduct && reinterpret_cast<const ProductOp*>(w.pool + w.at[j])->known());
      const uint32_t cold = __ballot_sync(0xffffffffu, (later >> lane & 1u) && peek(w.ctl + kHead + 8 * j + 2) < w.items[j]);
      if (later) {
        const int l = __ffs(later) - 1;
        if (lane == l) {
          if (peek(w.ctl + 3) < kStaged) {
            if (count(w.ctl + 3) < kStaged) x.i = j, x.b = count(w.ctl + kHead + 8 * j + 1), x.what = x.b < w.items[j] ? Next::kStage : Next::kIdle;
            if (x.what != Next::kStage) count(w.ctl + 3, -1);
          }
        }
        x.i = __shfl_sync(0xffffffffu, x.i, l), x.b = __shfl_sync(0xffffffffu, x.b, l), x.what = __shfl_sync(0xffffffffu, x.what, l);
        if (x.what == Next::kStage) break;
      }
      if (cold) {
        const int l = __ffs(cold) - 1;
        if (lane == l) x.i = j, x.b = count(w.ctl + kHead + 8 * j + 2), x.what = x.b < w.items[j] ? Next::kPrefetch : Next::kIdle;
        x.i = __shfl_sync(0xffffffffu, x.i, l), x.b = __shfl_sync(0xffffffffu, x.b, l), x.what = __shfl_sync(0xffffffffu, x.what, l);
        if (x.what == Next::kPrefetch) break;
      }
      if (!wait) break;
      __nanosleep(kPollNs);
    }
    if (lane == 0) next = x, s_from = from;
  }
  __syncthreads();
  const Next x = next;
  from = s_from;
  __syncthreads();
  return x;
}

template <int G, class A>
__global__ void __launch_bounds__(kStepThreads, kResident) flow_kernel(const __grid_constant__ A w) {
  pdl_trigger();
  const int me = owner(w.ctl);
  bool waited = false;
  // (All blocks are resident at once, launch(): an item may wait for those of any other block. An owner goes through its
  // items in the tasks' order.)
  for (int i = me < kOwners ? -1 : 0, b = 0, from = 0;;) {
    int what = Next::kStage;
    if (me < kOwners) {
      do {
        if (++i == w.n) break;
        b = (me + kOwners - first_owner(w.kind[i])) % kOwners;
      } while (!w.own[i] || b >= w.items[i]);
      if (i == w.n) break;
    } else {
      const bool mover = me < kOwners + kMovers && w.moves.list;
      const int last = w.n - 1;
      if (mover && move_chunk(w.moves)) {  // (more of them until the launch's tasks are done)
        __shared__ bool s_more;
        if (threadIdx.x == 0) s_more = peek(w.ctl + kHead + 8 * last) < w.items[last];
        __syncthreads();
        const bool more = s_more;
        __syncthreads();
        if (more) continue;
      }
      const Next x = next_item(w, from, !mover);
      if (x.what == Next::kIdle) continue;
      if (x.what == Next::kLeave) break;
      if (x.what == Next::kPrefetch) {
        reinterpret_cast<const ProductOp*>(w.pool + w.at[x.i])->prefetch(x.b);
        __nanosleep(kAheadNs);
        continue;
      }
      i = x.i, b = x.b, what = x.what;
    }
    const int kind = w.kind[i];
    const uint8_t* p = w.pool + w.at[i];
    // Until the tasks this one depends on are done
    auto settle = [&] {
      if (!waited) pdl_wait(), waited = true;
    };
    auto ready = [&] {
      settle();
      if (threadIdx.x == 0) {
        if (what == Next::kStage) {
          const long long t0 = clock64();
          for (int d = 0; d < Flow::kDeps; d++) {
            const int j = w.dep[i][d];
            // (relaxed loads: an acquiring one empties the L1 cache, that of the block next to it too)
            while (j >= 0 && peek(w.ctl + kHead + 8 * j) < w.items[j]) {
              if (clock64() - t0 > 40000000000ll) break;  // (about 16 s: never)
              __nanosleep(kPollNs);
            }
          }
          if (me >= kOwners) count(w.ctl + 3, -1);
        }
        __nv_atomic_thread_fence(__NV_ATOMIC_ACQUIRE, __NV_THREAD_SCOPE_DEVICE);
      }
      __syncthreads();
    };
    if (kind == kPrep || kind == kSteps) settle();  // (they read the sequences' states first: the launch before may write them)
    switch (kind) {
      case kProduct: reinterpret_cast<const ProductOp*>(p)->template run<G>(b, ready); break;
      case kPort: reinterpret_cast<const PortOp*>(p)->run(b, ready); break;
      case kRoute: reinterpret_cast<const RouteOp*>(p)->run(b, ready); break;
      case kPublish: reinterpret_cast<const PublishOp*>(p)->run(b, ready); break;
      case kCombine: reinterpret_cast<const CombineOp*>(p)->run(b, ready); break;
      case kPrep: reinterpret_cast<const PrepOp*>(p)->run(b, ready); break;
      case kSteps: reinterpret_cast<const StepsOp*>(p)->run(b, ready); break;
      case kGdpOut: reinterpret_cast<const GdpOutOp*>(p)->run(b, ready); break;
      default: reinterpret_cast<const KvStoreOp*>(p)->run(b, ready);
    }
    __syncthreads();
    if (threadIdx.x == 0) __nv_atomic_fetch_add(w.ctl + kHead + 8 * i, 1, __NV_ATOMIC_RELEASE, __NV_THREAD_SCOPE_DEVICE);
  }
  // No block leaves before all have started: the next one would take its place, and another multiprocessor have fewer.
  if (threadIdx.x == 0)
    while (__nv_atomic_load_n(w.ctl + 1, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE) < int(gridDim.x)) __nanosleep(kPollNs);
  __syncthreads();
}

}  // namespace

int product_splits(const Product& p) { return (p.K + mx_seg(p.f) - 1) / mx_seg(p.f); }
int product_counters(const Product& p) { return p.rows * row_blocks(p.N); }

Flow::Flow() : a_(new Args) { a_->n = a_->used = 0; }
Flow::~Flow() { delete a_; }
void Flow::moves(const MovesLink& m) { a_->moves = m; }
bool Flow::empty() const { return a_->n == 0; }

template <class W>
int Flow::put(int kind, const W& w, int items, Deps after) {
  static_assert(std::is_trivially_copyable_v<W> && alignof(W) <= 8);
  Args& a = *a_;
  Q27_CHECK(a.n < kTasks && a.used + sizeof(W) <= size_t(Args::kPool) && items > 0 && after.size() <= size_t(kDeps), "flow: too many tasks");
  memcpy(a.pool + a.used, &w, sizeof w);
  a.at[a.n] = uint16_t(a.used), a.used += int(round_up(sizeof w, 8));
  a.kind[a.n] = uint8_t(kind), a.items[a.n] = items, a.own[a.n] = kind != kProduct && items <= kWide;
  int d = 0;
  for (int j : after)
    if (j >= 0) a.dep[a.n][d++] = int8_t(j);
  while (d < kDeps) a.dep[a.n][d++] = -1;
  return a.n++;
}

int Flow::add(const Product& q, Deps after) {
  Q27_CHECK(q.N % 16 == 0 && q.K % 128 == 0 && q.rows > 0 && (q.eids || q.f != Mx::W4), "flow: a product");
  ProductOp o = {};
  GemmArgs& g = o.a;
  const int G = q.eids ? 1 : group_of(q.rows);
  Q27_CHECK(q.eids || empty() || G == group_ || group_ == 1, "flow: the products' rows differ");
  group_ = std::max(group_, G);
  g.rows = q.rows, g.N = q.N, g.K = q.K, g.segs = 1, g.div = q.div, g.w = q.w, g.tab = q.tab, g.eids = q.eids;
  set_act(g, q.f, q.a);
  g.skip = q.skip, g.skip_bytes = q.skip_bytes, g.part = q.part;
  g.counters = q.counters, g.relu2 = q.relu2, g.splits = product_splits(q), g.x = q.out.x, g.o = q.out.a;
  o.f = q.f, o.nx = row_blocks(q.N), o.ny = q.eids ? q.rows : (q.rows + 8 * G - 1) / (8 * G);
  return put(kProduct, o, o.nx * o.ny * product_splits(q), after);
}
int Flow::add(const PortWork& w, Deps after) { return put(kPort, PortOp(w), PortOp::blocks(w), after); }
int Flow::add(const Route& w, Deps after) { return put(kRoute, RouteOp(w), RouteOp::blocks(w), after); }
int Flow::add(const Publish& w, Deps after) { return put(kPublish, PublishOp(w), PublishOp::blocks(w), after); }
int Flow::add(const Combine& w, Deps after) { return put(kCombine, CombineOp(w), CombineOp::blocks(w), after); }
int Flow::add(const GdpPrep& w, Deps after) { return put(kPrep, PrepOp(w), PrepOp::blocks(w), after); }
int Flow::add(const GdpSteps& w, Deps after) { return put(kSteps, StepsOp(w), StepsOp::blocks(w), after); }
int Flow::add(const GdpOut& w, Deps after) { return put(kGdpOut, GdpOutOp(w), GdpOutOp::blocks(w), after); }
int Flow::add(const KvStore& w, Deps after) { return put(kKvStore, KvStoreOp(w), KvStoreOp::blocks(w), after); }

void Flow::launch(int32_t* ctl, cudaStream_t s) {
  if (empty()) return;
  static const int kSms = [] {
    int d = 0, n = 0;
    Q27_CUDA(cudaGetDevice(&d));
    Q27_CUDA(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, d));
    return n;
  }();
  a_->ctl = ctl;
  auto go = [&](auto k) {
    static const int resident = [&] {
      int n = 0;
      Q27_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, k, kStepThreads, 0));
      Q27_CHECK(n >= 1 && n * kSms > 2 * kOwners, "flow: the GPU is too small");
      return n;
    }();
    launch_pdl(k, dim3(unsigned(std::min(resident, kResident) * kSms)), dim3(kStepThreads), 0, s, *a_);
  };
  if (group_ == 1) go(flow_kernel<1, Args>);
  else if (group_ == 2) go(flow_kernel<2, Args>);
  else go(flow_kernel<4, Args>);
  Q27_CUDA(cudaGetLastError());
  a_->n = a_->used = 0, group_ = 1;
}

}  // namespace q27::nc
