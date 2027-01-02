// C ABI of libnemochonk.so: the engine entry points with the names and arguments of libq27.so's (engine/python/q27lib.py
// drives either); the model-independent ones are common/capi.cc.
#include "capi.h"

#include <chrono>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <string>

#include "common.h"
#include "lora.h"
#include "model.h"
#include "cpu_gguf.h"
#include "step.h"

using namespace q27;
using namespace q27::capi;

namespace q27 {
template <class Mt>
size_t gdn_chunk_ws_bytes(int T);
template <class Mt>
void gdn_chunked(const float* q, const float* k, float* v, const float* g, const float* beta, int T, int pos0,
                 float* state, float* o, void* ws, cudaStream_t s, float* snap, int snap_row);
template <class Mt>
void gdn_recurrent(const float* q, const float* k, const float* v, const float* g, const float* beta, int T,
                   float* state, float* o, cudaStream_t s);
}  // namespace q27

namespace {
NemoChonkModel* G(void* m) { return static_cast<NemoChonkModel*>(m); }
double env_double(const char* name, double dflt) {
  const char* e = getenv(name);
  return e && *e ? atof(e) : dflt;
}
}  // namespace

extern "C" {

// model_dir: the release's directory or a GGUF file. kv_type: KvType (kernels.h); BF16,
// which there is none of, is FP8 (the callers' default). draft_dir: a DFlash2 drafter's checkpoint; null, empty or
// the word "mtp" (what the server passes for SPEC=mtp): the release's own MTP block drafts.
// From the environment: MAX_SEQS (1), STATE_HOST_CACHE (GiB, 0: no prefix cache), CHECKPOINT_INTERVAL (8192),
// KV_POOL_TOKENS (0: a full sequence, 32K more with several sequences or the prefix cache).
void* q27_create(const char* model_dir, int max_tokens, int prefill_chunk, int kv_type, const char* draft_dir) {
  NemoChonkModel* m = nullptr;
  guard([&] {
    Q27_CHECK(lora_env().empty(), "NemoChonk Nano: LoRA adapters are not supported");
    NemoChonkModel::Options o;
    o.path = model_dir;
    if (draft_dir && *draft_dir && std::string(draft_dir) != "mtp") o.draft_dir = draft_dir;
    if (max_tokens > 0) o.max_tokens = max_tokens;
    Q27_CHECK(kv_type >= 0 && kv_type <= int(KvType::FP8_NVFP4), "unknown KV type");
    if (KvType(kv_type) != KvType::BF16) o.kv = KvType(kv_type);
    if (prefill_chunk > 0) o.prefill_chunk = prefill_chunk;
    o.max_seqs = std::clamp(int(env_double("MAX_SEQS", 1)), 1, nc::kMaxLanes);
    o.state_cache_gib = std::max(0.0, env_double("STATE_HOST_CACHE", 0));
    const int ci = int(env_double("CHECKPOINT_INTERVAL", 8192));
    o.checkpoint_interval = ci <= 0 ? 0 : std::max(64, ci / 64 * 64);
    o.kv_pool_tokens = std::max(0, int(env_double("KV_POOL_TOKENS", 0)));
    m = new NemoChonkModel(o);
  });
  return m;
}
void q27_destroy(void* m) { delete G(m); }
int q27_reset(void* m) {
  return guard([&] { G(m)->reset(); });
}
int q27_pos(void* m) { return G(m)->pos(); }
int q27_max_tokens(void* m) { return G(m)->max_tokens(); }
int q27_configure(void* m) {
  return guard([&] { G(m)->configure(); });
}

int q27_prefill(void* m, const int32_t* ids, int n, int budget, int spec, int* done) {
  (void)spec;
  return guard([&] { *done = G(m)->prefill(ids, n, budget); });
}
int q27_forward_sample(void* m, const int32_t* ids, int n, float temperature, int top_k, float top_p, uint64_t seed,
                       float min_p, float presence, float frequency, int logprobs, int32_t* out, int masked,
                       int biased) {
  return guard([&] {
    NemoChonkModel::Sampling smp;
    smp.temperature = temperature, smp.top_k = top_k, smp.top_p = top_p, smp.min_p = min_p;
    smp.presence = presence, smp.frequency = frequency, smp.seed = seed, smp.logprobs = logprobs;
    smp.masked = masked != 0, smp.biased = biased != 0;
    *out = G(m)->forward_sample(ids, n, smp);
  });
}
void* q27_mask_rows(void* m, int* words, int* rows) {
  *words = NemoChonkModel::kMaskWords, *rows = NemoChonkModel::kMaskRows;
  return G(m)->mask_rows();
}
int q27_logprobs(void* m, int lane, int* top, float* lp, int32_t* top_id, float* top_lp) {
  const Logprobs& l = G(m)->logprobs(lane);
  *top = l.n ? l.top : 0;
  memcpy(lp, l.lp, sizeof l.lp);
  memcpy(top_id, l.top_id, sizeof l.top_id);
  memcpy(top_lp, l.top_lp, sizeof l.top_lp);
  return l.n;
}
int q27_penalty_init(void* m, const int32_t* ids, int n) {
  return guard([&] { G(m)->penalty_init(ids, n); });
}
int q27_bias_set(void* m, const int32_t* ids, const float* vals, int n, int eos_before) {
  return guard([&] { G(m)->bias_set(ids, vals, n, eos_before); });
}

// Speculative decoding and batched steps (NemoChonkModel::spec_*). uniform is unused (the draws are keyed by the seed
// and the token's position).
int q27_has_draft(void* m) { return G(m)->has_draft() ? 1 : 0; }
int q27_spec_block(void* m) { return G(m)->spec_block(); }
int q27_last_step_block(void* m) { return G(m)->last_lane_block(0); }
int q27_max_lanes(void* m) { return G(m)->max_lanes(); }
int q27_last_lane_block(void* m, int z) { return G(m)->last_lane_block(z); }
int q27_last_lane_draft(void* m, int z) { return G(m)->last_lane_block(z); }
int q27_spec_begin(void* m, const int32_t* ids, int n, float temperature, int top_k, float top_p, uint64_t seed,
                   float uniform, int max_new, float min_p, float presence, float frequency, int logprobs,
                   int32_t* out, int masked, int until, int biased, int ignore_eos) {
  return guard([&] {
    (void)uniform;
    NemoChonkModel::Sampling smp;
    smp.temperature = temperature, smp.top_k = top_k, smp.top_p = top_p, smp.min_p = min_p;
    smp.presence = presence, smp.frequency = frequency, smp.seed = seed, smp.logprobs = logprobs;
    smp.masked = masked != 0, smp.biased = biased != 0;
    *out = G(m)->spec_begin(ids, n, smp, max_new, until, ignore_eos != 0);
  });
}
int q27_spec_step_lanes(void* m, const int32_t* lanes, int n, int32_t* out, int32_t* counts) {
  return guard([&] { G(m)->spec_step_lanes(lanes, n, out, counts); });
}
int q27_spec_draft_lanes(void* m, const int32_t* lanes, int n, int32_t* chain) {
  return guard([&] { G(m)->spec_draft_lanes(lanes, n, chain); });
}
int q27_spec_draft(void* m, int32_t* chain) {
  const int32_t lane = -1;
  return guard([&] { G(m)->spec_draft_lanes(&lane, 1, chain); });
}
int q27_spec_set_masked(void* m, int area) {
  return guard([&] { G(m)->spec_set_masked(area); });
}
int q27_spec_step(void* m, int32_t* out) {
  int n = 0;
  if (int rc = guard([&] { n = G(m)->spec_step(out); }); rc != 0) return rc;
  return n;
}
int q27_spec_step2(void* m, int32_t* out, int ahead) {
  (void)ahead;  // (no step is launched ahead)
  return q27_spec_step(m, out);
}
// The DFlash2 drafter's ring, last tokens and scores (tests); ring null: the ring's bytes.
int64_t nct_draft_state(void* m, bf16* ring, int32_t* chain, float* lattice) {
  int64_t n = 0;
  guard([&] { n = int64_t(G(m)->draft_state(ring, chain, lattice)); });
  return n;
}
int q27_has_vision(void* m) { return G(m)->has_vision() ? 1 : 0; }
int q27_mm_set(void* m, const int32_t* spans, int n) {
  return guard([&] { G(m)->mm_set(spans, n); });
}
int q27_mm_place(void* m, int i, int n, int row) {
  return guard([&] { G(m)->mm_place(i, n, row); });
}
// The image [h][w][3] uint8 as it is (the engine resizes it to the span's grid).
int q27_mm_encode_image(void* m, int i, const uint8_t* rgb, int h, int w, const float* norm) {
  return guard([&] { G(m)->mm_encode(i, rgb, h, w, norm); });
}
int q27_mm_embeds(void* m, int i, bf16* out) {
  return guard([&] { G(m)->mm_embeds(i, out); });
}
int q27_mm_put(void* m, int i, const bf16* in) {
  return guard([&] { G(m)->mm_put(i, in); });
}
// The preprocessing alone (tests): [(H / 14) (W / 14)][592] BF16.
int nct_image_patches(const uint8_t* rgb, int h, int w, int H, int W, const float* norm, bf16* out) {
  return guard([&] { nc::image_patches(rgb, h, w, H, W, norm, norm + 3, out); });
}
// The tower alone (tests; no model): the image [h][w][3] resized to H x W -> [H / 28][W / 28 + 1][3072] BF16, the last
// column zero.
int nct_vision(const char* path, const uint8_t* rgb, int h, int w, int H, int W, const float* norm, bf16* out) {
  return guard([&] {
    namespace pv = nc::pv;
    const int gh = H / pv::kPatch, gw = W / pv::kPatch;
    const size_t n = size_t(gh / 2) * size_t(gw / 2 + 1) * pv::kOut * 2;
    std::vector<bf16> patches(size_t(gh) * size_t(gw) * pv::kPatchPad);
    nc::image_patches(rgb, h, w, H, W, norm, norm + 3, patches.data());
    nc::TowerFile f(path);
    cudaStream_t s = nullptr;
    void *ws = nullptr, *d = nullptr;
    const size_t bytes = nc::vision_ws_bytes(gh * gw);
    Q27_CUDA(cudaStreamCreate(&s));
    Q27_CUDA(cudaMalloc(&ws, bytes));
    Q27_CUDA(cudaMalloc(&d, n));
    Q27_CUDA(cudaMemset(d, 0, n));
    const auto t0 = std::chrono::steady_clock::now();
    {
      auto t = nc::disk_tower(f);
      nc::vision_encode(*t, patches.data(), gh, gw, static_cast<bf16*>(d), ws, bytes, s);
      Q27_CUDA(cudaStreamSynchronize(s));
    }
    log("nemochonk: tower on %d patches: %.0f ms", gh * gw, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() * 1e3);
    Q27_CUDA(cudaMemcpy(out, d, n, cudaMemcpyDeviceToHost));
    cudaFree(ws), cudaFree(d), cudaStreamDestroy(s);
  });
}
int q27_mm_dim(void*) { return NemoChonkModel::M::kHidden; }

int q27_park_slots(void* m) { return G(m)->park_slots(); }
int q27_seq_park(void* m, int* area) {
  return guard([&] { *area = G(m)->seq_park(); });
}
int q27_seq_unpark(void* m, int area) {
  return guard([&] { G(m)->seq_unpark(area); });
}
int q27_seq_swap(void* m, int area) {
  return guard([&] { G(m)->seq_swap(area); });
}
int q27_seq_drop(void* m, int area) {
  return guard([&] { G(m)->seq_drop(area); });
}
int q27_seq_suspend(void* m, int area) {
  return guard([&] { G(m)->seq_suspend(area); });
}
int q27_prefix_begin(void* m, const int32_t* ids, int n, const int32_t* at, int nat, int spec, int* cached) {
  (void)spec;
  return guard([&] { *cached = G(m)->prefix_begin(ids, n, at, nat); });
}
int q27_checkpoint(void* m) {
  return guard([&] { G(m)->checkpoint(); });
}
int q27_cache_disk(void* m, const char* path, float gib, int* entries) {
  return guard([&] { *entries = G(m)->cache_disk(path, gib); });
}
int q27_cache_disk_save(void* m, float seconds, int* entries) {
  return guard([&] { *entries = G(m)->cache_disk_save(seconds); });
}
int q27_cache_grow(void* m, int n, int* added) {
  return guard([&] { *added = G(m)->cache_grow(n); });
}
int q27_cache_stats(void* m, int64_t* out) {
  return guard([&] { G(m)->cache_stats(out); });
}
int q27_info(void* m, char* buf, int cap) {
  const NemoChonkModel& x = *G(m);
  EngineInfo i;
  i.vocab = NemoChonkModel::M::kVocab, i.prefill_chunk = x.prefill_chunk();
  // (a pass of 16,384 tokens holds the others up for two seconds)
  i.prefill_shared = 4096;
  i.image_tokens = x.has_vision() ? x.image_tokens() : 0;
  i.image_input = "image";
  i.lane_cost = 0.34;  // 649 / 824 tok/s in all with 4 / 8 lanes
  return text_out(info_text(i), buf, cap);
}

int q27_memory_report(void* m, char* buf, int cap) {
  std::string r;
  if (const int rc = guard([&] { r = G(m)->memory_report(); }); rc != 0) return rc;
  return text_out(r, buf, cap);
}
int q27_device_memory(void* m, int64_t* out) {
  return guard([&] { G(m)->device_memory(out); });
}
int q27_kv_lend(void*, int64_t, int* id) {
  *id = -1;
  return 0;
}
int q27_kv_unlend(void*, int) { return 0; }
int64_t q27_kv_lent(void*) { return 0; }

int q27_forward_topk(void* m, const int32_t* ids, int n, int k, int32_t* out_ids, float* out_logp) {
  return guard([&] {
    auto* model = static_cast<NemoChonkModel*>(m);
    const int p0 = model->pos();
    model->forward_topk(ids, n, k, [&](int pos, const int32_t* ti, const float* tl) {
      memcpy(out_ids + size_t(pos - p0) * size_t(k), ti, size_t(k) * 4);
      memcpy(out_logp + size_t(pos - p0) * size_t(k), tl, size_t(k) * 4);
    });
  });
}
int q27_forward_last_topk(void* m, const int32_t* ids, int n, int k, int32_t* out_ids, float* out_logp) {
  return guard([&] {
    static_cast<NemoChonkModel*>(m)->forward_topk(
        ids, n, k,
        [&](int, const int32_t* ti, const float* tl) {
          memcpy(out_ids, ti, size_t(k) * 4);
          memcpy(out_logp, tl, size_t(k) * 4);
        },
        true);
  });
}

// ---- kernel wrappers for the tests (engine/tests/test_nemochonk.py)
int64_t nct_mx_bytes(int f, int64_t N, int64_t K) { return nc::mx_bytes(nc::Mx(f), N, K); }
int nct_mx_tile(int f, int from, const uint8_t* src, const uint8_t* scales, int64_t rows, int K, uint8_t* dst) {
  return kernel([&] { nc::mx_tile(nc::Mx(f), nc::MxSrc(from), src, scales, rows, K, dst, ts()); });
}
// An MXFP4 matrix from tiles into the layout by columns.
int nct_mx_columns(int N, int K, const uint8_t* src, uint8_t* dst) {
  return kernel([&] { nc::mx_columns(1, N, K, src, dst, 0, ts()); });
}
// One expert (up in tiles, down by columns) for T <= 32 rows of int8 blocks as a step's joined launch computes it
// (assignment 10 t + t % 10 of row t; mid_q, mid_e, y: [10 T][..]), and its second matrix as the other launches do:
// y2 [2][T][768], one CTA an activation row and all rows in one tile.
int nct_expert(const uint8_t* up, const uint8_t* down, int T, int8_t* q, uint8_t* e, int8_t* mid_q, uint8_t* mid_e, float* y, float* y2,
               const int8_t* rows_q, const uint8_t* rows_e) {
  return kernel([&] {
    std::vector<uint8_t> h(4096 + 512 * 16, 0);  // (then the experts' addresses: this one's everywhere)
    for (int i = 0; i < 1024; i++) memcpy(h.data() + 4096 + i * 8, i < 512 ? &up : &down, 8);
    auto* work = reinterpret_cast<nc::ExpertWork*>(h.data());
    const int32_t n = (T + 7) / 8;
    for (int i = 0; i < n; i++) work[i].up = up, work[i].down = down, std::fill(work[i].a, work[i].a + 8, int16_t(-1));
    for (int t = 0; t < T; t++) work[t / 8].a[t % 8] = int16_t(10 * t + t % 10);
    memcpy(h.data() + 1024, &n, 4);
    const uint8_t* tab = down;
    memcpy(h.data() + 1032, &tab, 8);
    const int32_t tile[4] = {0, 0, T, 0};
    memcpy(h.data() + 1040, tile, 16);  // (then the rows' experts: 0)
    const size_t ctl = size_t(nc::Flow::kCtl) * 4, part = size_t(T) * 768 * 8 * 4;
    uint8_t* m = nullptr;
    Q27_CUDA(cudaMalloc(&m, h.size() + ctl + part));
    Q27_CUDA(cudaMemcpy(m, h.data(), h.size(), cudaMemcpyHostToDevice));
    Q27_CUDA(cudaMemset(m + h.size(), 0, ctl));
    nc::Experts a, b;
    a.work = b.work = reinterpret_cast<nc::ExpertWork*>(m), a.nwork = b.nwork = reinterpret_cast<int32_t*>(m + 1024), a.T = b.T = T;
    a.in.i = q, a.in.ie = e, a.out.a.i = mid_q, a.out.a.ie = mid_e;
    a.ids = b.ids = reinterpret_cast<int32_t*>(m + 1056), a.tab = b.tab = reinterpret_cast<const uint8_t* const*>(m + 4096);  // (experts 0)
    b.down = true, b.in = a.out.a, b.out.x = y;
    nc::Flow f;
    f.add(b, {f.add(a, {})});
    f.launch(reinterpret_cast<int32_t*>(m + h.size()), ts());
    nc::MxAct r;
    r.i = const_cast<int8_t*>(rows_q), r.ie = const_cast<uint8_t*>(rows_e);
    const auto* tabs = reinterpret_cast<const uint8_t* const*>(m + 1032);
    nc::Part p;
    p.p = reinterpret_cast<float*>(m + h.size() + ctl), p.rows = T, p.N = 768;
    p.splits = nc::mx_experts_each(nc::Mx::W4, T, 768, 4096, r, 1, reinterpret_cast<int32_t*>(m + 1056), tabs, const_cast<float*>(p.p), ts(), true);
    nc::Out o;
    o.x = y2;
    nc::reduce(p, false, o, ts());
    nc::mx_experts_grouped(nc::Mx::W4, 1, 768, 4096, r, nullptr, reinterpret_cast<int4*>(m + 1040), tabs, y2 + size_t(T) * 768, ts(), true);
    Q27_CUDA(cudaStreamSynchronize(ts()));
    Q27_CUDA(cudaFree(m));
  });
}
// GGUF block weights in a step's joined launch. `n` products d[i] = w[i] (N x K) . rows, one after the other (chain) or
// side by side; d [n][rows][N] fp32, g / gs (or null) the first one's q8_1 rows of relu2. us: the median of `reps` launches.
int nct_gg_products(int type, int N, int K, int rows, const int8_t* q, const float2* ds, const uint8_t* w, int n, int chain, float* d, int8_t* g,
                    float2* gs, int reps, double* us) {
  return kernel([&] {
    int32_t* ctl = nullptr;
    Q27_CUDA(cudaMalloc(&ctl, size_t(nc::Flow::kCtl) * 4));
    std::vector<double> took;
    for (int r = 0; r < reps; r++) {
      nc::Flow f;
      int last = -1;
      for (int i = 0; i < n; i++) {
        nc::Product p;
        p.gg = true, p.gt = GgType(type), p.rows = rows, p.N = N, p.K = K, p.gq = q, p.gs = ds, p.w = w + i * gg_tiled_bytes(p.gt, N, K);
        p.out.x = d + int64_t(i) * rows * N;
        const int t = f.add(p, {chain ? last : -1});
        if (i == 0 && g) p.out = {}, p.out.g = g, p.out.gs = gs, p.relu2 = true, f.add(p, {});
        last = t;
      }
      Q27_CUDA(cudaMemset(ctl, 0, size_t(nc::Flow::kCtl) * 4));
      Q27_CUDA(cudaStreamSynchronize(ts()));
      const auto t0 = std::chrono::steady_clock::now();
      f.launch(ctl, ts());
      Q27_CUDA(cudaStreamSynchronize(ts()));
      took.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
    }
    std::nth_element(took.begin(), took.begin() + reps / 2, took.end());
    *us = took[size_t(reps / 2)];
    Q27_CUDA(cudaFree(ctl));
  });
}
// One GGUF expert (its matrices at up and down, device) for T rows as nct_expert: y [10 T][768] of the joined launch, the
// second matrix's results y2 [T][768] for rows mq, mds [T][4096] by the launch of its own.
int nct_gg_expert(int ut, int dt, const uint8_t* up, const uint8_t* down, int T, const int8_t* q, const float2* ds, int8_t* mid_q, float2* mid_ds,
                  float* y, const int8_t* mq, const float2* mds, float* y2) {
  return kernel([&] {
    std::vector<uint8_t> h(4096 + 1024 * 8, 0);
    for (int i = 0; i < 1024; i++) memcpy(h.data() + 4096 + i * 8, i < 512 ? &up : &down, 8);
    auto* work = reinterpret_cast<nc::ExpertWork*>(h.data());
    const int32_t n = (T + 7) / 8;
    for (int i = 0; i < n; i++) work[i].up = up, work[i].down = down, std::fill(work[i].a, work[i].a + 8, int16_t(-1));
    for (int t = 0; t < T; t++) work[t / 8].a[t % 8] = int16_t(10 * t + t % 10);
    memcpy(h.data() + 1024, &n, 4);
    const int nt = gg_moe_vec_tiles(T, 512), tr = gg_moe_vec_tile_rows();
    std::vector<int4> tiles(size_t(nt), int4{-1, 0, 0, 0});
    for (int i = 0; i * tr < T; i++) tiles[size_t(i)] = int4{0, i * tr, T, 0};
    const size_t at = h.size();
    h.resize(at + tiles.size() * 16);
    memcpy(h.data() + at, tiles.data(), tiles.size() * 16);
    uint8_t* m = nullptr;
    Q27_CUDA(cudaMalloc(&m, h.size() + size_t(nc::Flow::kCtl) * 4));
    Q27_CUDA(cudaMemcpy(m, h.data(), h.size(), cudaMemcpyHostToDevice));
    Q27_CUDA(cudaMemset(m + h.size(), 0, size_t(nc::Flow::kCtl) * 4));
    nc::Experts a, b;
    a.work = b.work = reinterpret_cast<nc::ExpertWork*>(m), a.nwork = b.nwork = reinterpret_cast<int32_t*>(m + 1024), a.T = b.T = T;
    a.ids = b.ids = reinterpret_cast<int32_t*>(m + 1056), a.tab = b.tab = reinterpret_cast<const uint8_t* const*>(m + 4096);  // (experts 0)
    a.gg = b.gg = b.down = true, a.gt = GgType(ut), b.gt = GgType(dt);
    a.gq = q, a.gs = ds, a.out.g = mid_q, a.out.gs = mid_ds, b.gq = mid_q, b.gs = mid_ds, b.out.x = y;
    nc::Flow f;
    f.add(b, {f.add(a, {})});
    f.launch(reinterpret_cast<int32_t*>(m + h.size()), ts());
    gg_moe_grouped_vec_down(GgType(dt), T, 512, 768, 4096, mq, mds, reinterpret_cast<const int4*>(m + at), nullptr, y2, ts(),
                            reinterpret_cast<const uint8_t* const*>(m + 4096) + 512);
    Q27_CUDA(cudaStreamSynchronize(ts()));
    Q27_CUDA(cudaFree(m));
  });
}
// .. and on the CPU (host pointers; d: the rows' factors).
int nct_cpu_gg_expert(int ut, int dt, const uint8_t* up, const uint8_t* down, int rows, const int8_t* q, const float* d, float* y, int threads, int cols) {
  return kernel([&] {
    nc::CpuJob j;
    j.kind.gg = true, j.kind.up = GgType(ut), j.kind.down = GgType(dt);
    Q27_CHECK(nc::CpuExperts::supported(j.kind), "the CPU does not take these formats");
    nc::CpuExperts pool(threads);
    std::vector<const int8_t*> qs;
    std::vector<const float*> ds;
    std::vector<float*> ys;
    for (int r = 0; r < rows; r++) qs.push_back(q + r * 768), ds.push_back(d + r * 24), ys.push_back(y + r * 768);
    j.up = up, j.down = down, j.n = rows, j.q = qs.data(), j.d = ds.data(), j.out = ys.data();
    std::unique_ptr<nc::ColumnCopies> copies;
    if (cols && nc::ColumnCopies::bytes_of(j.kind.down)) {  // (none of values of more than 4 bits)
      copies = std::make_unique<nc::ColumnCopies>(1, 1, nc::ColumnCopies::bytes_of(j.kind.down), std::vector<nc::ColumnCopies::Source>{{0, j.kind.down, down}}, 1);
      j.cols = copies->at(0);
    }
    pool.active(true);
    pool.run(&j, 1);
  });
}
int nct_mx_quant(const float* x, int rows, int K, uint8_t* q, uint8_t* e, bf16* b) {
  return kernel([&] { nc::mx_quant(x, K, rows, K, {q, e, b}, ts()); });
}
// The int8 blocks of the MXFP4 products.
int nct_mi8_quant(const float* x, int rows, int K, int8_t* q, uint8_t* e) {
  return kernel([&] {
    nc::MxAct a;
    a.i = q, a.ie = e;
    nc::mx_quant(x, K, rows, K, a, ts());
  });
}
// One expert on the CPU (host pointers; up in the device's layout, down by columns) for rows of int8 blocks -> y [rows][768].
int nct_cpu_expert(const uint8_t* up, const uint8_t* down, int rows, const int8_t* q, const uint8_t* e, float* y, int threads, int repeat) {
  return kernel([&] {
    nc::CpuExperts pool(threads);
    std::vector<const int8_t*> qs;
    std::vector<const uint8_t*> es;
    std::vector<float*> ys;
    for (int r = 0; r < rows; r++) qs.push_back(q + r * 768), es.push_back(e + r * 24), ys.push_back(y + r * 768);
    nc::CpuJob j;
    j.up = up, j.down = down, j.n = rows, j.q = qs.data(), j.e = es.data(), j.out = ys.data();
    pool.active(true);
    for (int i = 0; i < repeat; i++) pool.run(&j, 1);
  });
}
// The activation function between an expert's matrices, then its int8 blocks.
int nct_relu2_i8(const float* x, int rows, int N, int8_t* q, uint8_t* e) {
  return kernel([&] {
    nc::Part p;
    p.p = x, p.rows = rows, p.N = N;
    nc::Out o;
    o.a.i = q, o.a.ie = e;
    nc::reduce(p, true, o, ts());
  });
}
// d [rows][N], the partials (part: 8 per split at most) summed.
int nct_mx_gemm(int f, int rows, int N, int K, uint8_t* q, uint8_t* e, bf16* b, const uint8_t* w, float* part, float* d) {
  return kernel([&] {
    nc::Part p;
    p.p = part, p.rows = rows, p.N = N;
    nc::MxAct a;
    a.q = q, a.e = e, a.b = b, a.i = reinterpret_cast<int8_t*>(q), a.ie = e;  // (MXFP4: q and e are nct_mi8_quant's)
    p.splits = nc::mx_gemm(nc::Mx(f), rows, N, K, a, w, part, ts());
    nc::Out o;
    o.x = d;
    nc::reduce(p, false, o, ts());
  });
}
// w: the output matrix as MXFP8 tiles; x [T][K] fp32, q / e in MXFP8 -> logits [T][V] (sift.h). keys, out (or null): the
// draws of the rows, all raced at temperature -margin[0], from these logits and (full) from the product's.
int64_t nct_sift_bytes(int ws) { return int64_t(ws ? nc::sift_ws_bytes() : nc::sift_bytes()); }
int nct_sift(const uint8_t* w, uint8_t* mem, uint8_t* ws, const float* norm, const float* x, uint8_t* q, uint8_t* e, int T,
             const float* margin, float* logits, const uint64_t* keys, const float* full, int32_t* out) {
  return kernel([&] {
    static nc::Sift f;
    if (norm) f = nc::sift_build(w, nullptr, mem, ws, &norm, 1, ts());
    nc::SiftAct a;
    a.a.q = q, a.a.e = e;
    nc::sift_head(f, x, a, T, margin, keys, logits, ts());
    if (keys) nc::race_rows(f, true, logits, 0, T, -margin[0], keys, out, ts()), nc::race_rows(f, false, full, 0, T, -margin[0], keys, out + T, ts());
  });
}
// .. of an output matrix of GGUF blocks (tiled), with q8_1 rows q8, ds.
int nct_sift_gg(int type, const uint8_t* w, uint8_t* mem, uint8_t* ws, const float* norm, const float* x, const int8_t* q8, const float2* ds,
                int T, const float* margin, float* logits) {
  return kernel([&] {
    const GgType t = GgType(type);
    nc::SiftAct a;
    a.q8 = q8, a.ds = ds;
    nc::sift_head(nc::sift_build(w, &t, mem, ws, &norm, 1, ts()), x, a, T, margin, nullptr, logits, ts());
  });
}
// The k best of every row through the 2-bit copy, built first.
int nct_sift_topk(const uint8_t* w, uint8_t* mem, uint8_t* ws, const float* norm, const float* x, uint8_t* q, uint8_t* e, int T, int k,
                  float* logits, float* v, int32_t* i) {
  return kernel([&] {
    const nc::Sift f = nc::sift_build(w, nullptr, mem, ws, &norm, 1, ts());
    nc::SiftAct a;
    a.a.q = q, a.a.e = e;
    nc::sift_topk(f, x, a, T, k, logits, v, i, ts());
  });
}
int nct_read_norm(const float* h, int T, const float* read, const float* w, float* x) {
  return kernel([&] {
    nc::Out o;
    o.x = x;
    nc::read_norm(h, T, read, w, o, ts());
  });
}
// The attention layer's kernels on a fresh cache of T cells at pos0 (pages 0, 1, ... of pool, nct_kv_page_bytes(kv) each): qkv [T][4608], ik [T][128],
// iq [T][512], iw [T][16].
int nct_kv_page_bytes(int kv) { return nc::kv_layout(KvType(kv)).bytes; }
int nct_mqa(const float* qkv, const float* ik, const float* iq, const float* iw, const float* nw, const float* nb, int T,
            const int* pos0, const int* pt, int len, uint8_t* pool, int32_t* sel, int32_t* nsel, void* ws, float* out, int kv) {
  return kernel([&] {
    nc::Seq sq{pos0, pt};
    sq.kv = nc::kv_layout(KvType(kv));
    auto part = [&](const float* p, int N) {
      nc::Part r;
      r.p = p, r.rows = T, r.N = N;
      return r;
    };
    nc::kv_store(qkv, 4608, 4096, 4352, part(ik, 128), nw, nb, T, sq, pool, ts());
    nc::select_cells(part(iq, 512), part(iw, 16), T, len, sq, pool, sel, nsel, ws, ts());
    nc::Out o;
    o.x = out;
    nc::attention(qkv, 4608, T, sel, nsel, sq, pool, o, ws, ts());
  });
}
// A GDP layer's mixer between its projections: qkvz [T][18432], ab [T][96] -> out [T][1536], the states updated in place.
// steps: 3 T rows of scratch for q, k [3072], v, o [1536], g, beta [24]; ws: the chunked rule's, null: step by step.
int nct_gdp(const float* qkvz, const float* ab, const float* conv_w, const float* a, const float* dt, const float* norm,
            int T, int pos0, float* conv, float* ssm, float* q, float* k, float* v, float* g, float* b, float* o, void* ws,
            float* out) {
  using M = NemoChonk95B;
  return kernel([&] {
    nc::Part p;
    p.p = ab, p.rows = T, p.N = M::kGdpAb;
    nc::gdp_prep(qkvz, M::kGdpIn, p, conv, conv_w, a, dt, T, q, k, v, g, b, ts());
    nc::gdp_conv_state(qkvz, M::kGdpIn, T, conv, conv, ts());
    if (ws) gdn_chunked<M>(q, k, v, g, b, T * M::kUpdates, pos0 * M::kUpdates, ssm, o, ws, ts());
    else gdn_recurrent<M>(q, k, v, g, b, T * M::kUpdates, ssm, o, ts());
    nc::Out r;
    r.x = out;
    nc::gdp_out(o, qkvz + M::kConvDim, M::kGdpIn, norm, T, r, ts());
  });
}
// {decode steps' experts found in VRAM, in host memory, exchanges} since the load
int nct_expert_stats(void* m, uint64_t* out) {
  return guard([&] {
    const auto t = G(m)->expert_stats();
    out[0] = t.in_vram, out[1] = t.in_ram, out[2] = t.moved;
  });
}
// What lookup.h guesses to follow ids [n] (skip 0): out [most]; returns the tokens, *sure: whether they stand alone.
int nct_lookup(const int32_t* ids, int n, int most, int32_t* out, int32_t* sure) {
  nc::Lookup k;
  const auto g = k.guess(std::vector<int32_t>(ids, ids + n - 1), ids[n - 1], 1, 0, most, out);
  *sure = g.sure;
  return g.n;
}
// Uses of the experts by the decode steps so far: out [n] = [layers with experts][512] (n: its size, else 0 are written).
int64_t nct_expert_uses(void* m, uint64_t* out, int64_t n) {
  int64_t have = 0;
  guard([&] {
    const std::vector<uint64_t> u = G(m)->expert_uses();
    have = int64_t(u.size());
    if (n == have) std::copy(u.begin(), u.end(), out);
  });
  return have;
}
int64_t nct_gdn_ws_bytes(int T) { return int64_t(gdn_chunk_ws_bytes<NemoChonk95B>(T * NemoChonk95B::kUpdates)); }
int64_t nct_mqa_ws_bytes(int T, int len) {
  return int64_t(std::max(nc::select_ws_bytes(T, len), nc::attention_ws_bytes(T)));
}

}  // extern "C"
