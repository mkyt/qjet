// C ABI of libglimmer.so, the Muse Glimmer library. The engine entry points carry the same names and arguments as
// libq27.so's (engine/python/q27lib.py drives either): the forward ones golden.py uses and the ones the server's engine
// process (frontend/worker.py) uses without speculative decoding: one-token sampling, grammar masks, logit bias,
// parking areas (MAX_SEQS), the prefix cache. The model-independent entry points (the last error, the shared kernels'
// wrappers) are common/capi.cc.
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <string>

#include "capi.h"
#include "fs.h"
#include "common.h"
#include "lora.h"
#include "model.h"

using namespace q27;
using namespace q27::capi;

namespace {

GlimmerModel* G(void* m) { return static_cast<GlimmerModel*>(m); }

double env_double(const char* name, double dflt) {
  const char* e = getenv(name);
  return e && *e ? atof(e) : dflt;
}

GlimmerModel::Options options(const char* model_dir, int max_tokens, int prefill_chunk, int kv_type,
                             const char* draft_dir) {
  Q27_CHECK(kv_type >= 0 && kv_type <= 4, "glimmer: KV type code 0..4");
  GlimmerModel::Options o;
  o.model_dir = model_dir;
  if (draft_dir) o.draft_dir = draft_dir;
  o.lora = lora_env();
  o.max_tokens = max_tokens > 0 ? max_tokens : 32768;
  o.prefill_chunk = prefill_chunk > 0 ? prefill_chunk : 2048;
  o.kv = KvType(kv_type);
  o.max_seqs = std::clamp(int(env_double("MAX_SEQS", 1)), 1, kMaxLanes);
  o.state_cache_gib = std::max(0.0, env_double("STATE_HOST_CACHE", 0));
  const int ci = int(env_double("CHECKPOINT_INTERVAL", 8192));
  o.checkpoint_interval = ci <= 0 ? 0 : std::max(64, ci / 64 * 64);
  o.kv_pool_tokens = std::max(0, int(env_double("KV_POOL_TOKENS", 0)));
  const char* fit = getenv("MAX_TOKENS_FIT");
  o.fit_max_tokens = fit && *fit == '1';
  return o;
}

}  // namespace

extern "C" {

// model_dir: the checkpoint directory, a GGUF or the server's directory of one (gguf_file.h gguf_of); kv_type: the global
// layers' KvType code (0 BF16, 1 FP8, 2 NVFP4, 3 FP8 K and NVFP4 V, 4 INT8); draft_dir: the DFlash2 drafter's checkpoint (null /
// empty: no speculative decoding). From the environment: MAX_SEQS (1), STATE_HOST_CACHE (GiB, 0: no prefix cache), CHECKPOINT_INTERVAL (8192), KV_POOL_TOKENS (0: what the
// VRAM budget leaves), MAX_TOKENS_FIT.
void* q27_create(const char* model_dir, int max_tokens, int prefill_chunk, int kv_type, const char* draft_dir) {
  GlimmerModel* m = nullptr;
  guard([&] { m = new GlimmerModel(options(model_dir, max_tokens, prefill_chunk, kv_type, draft_dir)); });
  return m;
}

// The memory plan of q27_create(...) (with the same environment) on a device with `free` of `total` bytes free after
// the CUDA context, without CUDA: nothing is allocated or loaded. q27_memory_report, q27_max_tokens, q27_cache_stats
// and q27_device_memory answer; q27_destroy it.
void* q27_plan(const char* model_dir, int max_tokens, int prefill_chunk, int kv_type, const char* draft_dir,
               int64_t free, int64_t total) {
  GlimmerModel* m = nullptr;
  guard([&] {
    GlimmerModel::Options o = options(model_dir, max_tokens, prefill_chunk, kv_type, draft_dir);
    o.plan_only = true, o.plan_free = size_t(free), o.plan_total = size_t(total);
    m = new GlimmerModel(o);
  });
  return m;
}

void q27_destroy(void* m) { delete G(m); }

int q27_reset(void* m) {
  return guard([&] { G(m)->reset(); });
}

int q27_pos(void* m) { return G(m)->pos(); }

int q27_debug_draft_tables(void* m, int32_t* cand, float* lattice) {
  return guard([&] { G(m)->debug_draft_tables(cand, lattice); });
}

int q27_debug_draft_hidden(void* m, void* rows) {
  return guard([&] { G(m)->debug_draft_hidden(static_cast<bf16*>(rows)); });
}

int q27_max_tokens(void* m) { return G(m)->max_tokens(); }

// Top-k next-token log-probs for every one of the n positions: out_ids / out_logp [n][k].
int q27_forward_topk(void* m, const int32_t* ids, int n, int k, int32_t* out_ids, float* out_logp) {
  return guard([&] {
    const int p0 = G(m)->pos();
    G(m)->forward_topk(ids, n, k, [&](int pos, const int32_t* ti, const float* tl) {
      memcpy(out_ids + size_t(pos - p0) * k, ti, size_t(k) * 4);
      memcpy(out_logp + size_t(pos - p0) * k, tl, size_t(k) * 4);
    });
  });
}

// The same for the last of the n positions only: out_ids / out_logp [k].
int q27_forward_last_topk(void* m, const int32_t* ids, int n, int k, int32_t* out_ids, float* out_logp) {
  return guard([&] {
    G(m)->forward_topk(
        ids, n, k,
        [&](int, const int32_t* ti, const float* tl) {
          memcpy(out_ids, ti, size_t(k) * 4);
          memcpy(out_logp, tl, size_t(k) * 4);
        },
        true);
  });
}

// Prompt chunks before q27_forward_topk / q27_forward_sample (*done: tokens run, see GlimmerModel::prefill).
int q27_prefill(void* m, const int32_t* ids, int n, int budget, int spec, int* done) {
  (void)spec;
  return guard([&] { *done = G(m)->prefill(ids, n, budget); });
}

// One token (GlimmerModel::forward_sample), libq27.so's signature: the draw keyed by the seed and the token's position.
int q27_forward_sample(void* m, const int32_t* ids, int n, float temperature, int top_k, float top_p, uint64_t seed,
                       float min_p, float presence, float frequency, int logprobs, int32_t* out, int masked,
                       int biased) {
  return guard([&] {
    GlimmerModel::Sampling smp;
    smp.temperature = temperature, smp.top_k = top_k, smp.top_p = top_p, smp.min_p = min_p;
    smp.presence = presence, smp.frequency = frequency, smp.seed = seed, smp.logprobs = logprobs;
    smp.masked = masked != 0, smp.biased = biased != 0;
    *out = G(m)->forward_sample(ids, n, smp);
  });
}

// Grammar masks (GlimmerModel::mask_rows): the pinned rows the host writes (row 0: q27_forward_sample's); words per
// row, rows.
void* q27_mask_rows(void* m, int* words, int* rows) {
  *words = GlimmerModel::kMaskWords, *rows = GlimmerModel::kMaskRows;
  return G(m)->mask_rows();
}

// Logprobs of the token the last q27_forward_sample returned: their count (0: none were asked for), lp[16] the
// tokens' own, top_id / top_lp [16][20] the top entries.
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

// Speculative decoding (GlimmerModel::spec_*): one sequence's steps (no batched steps yet). uniform is unused (the
// draws are keyed by the seed and the token's position).
int q27_spec_block(void* m) { return G(m)->spec_block(); }
int q27_last_step_block(void* m) { return G(m)->last_step_block(); }
// Batched steps (GlimmerModel::spec_step_lanes): MAX_SEQS lanes (1: none).
int q27_max_lanes(void* m) { return G(m)->max_lanes(); }
int q27_spec_step_lanes(void* m, const int32_t* lanes, int n, int32_t* out, int32_t* counts) {
  return guard([&] { G(m)->spec_step_lanes(lanes, n, out, counts); });
}
int q27_spec_draft_lanes(void* m, const int32_t* lanes, int n, int32_t* chain) {
  return guard([&] { G(m)->spec_draft_lanes(lanes, n, chain); });
}
int q27_last_lane_block(void* m, int z) { return G(m)->last_lane_block(z); }
int q27_last_lane_draft(void* m, int z) { return G(m)->last_lane_block(z); }

int q27_spec_begin(void* m, const int32_t* ids, int n, float temperature, int top_k, float top_p, uint64_t seed,
                   float uniform, int max_new, float min_p, float presence, float frequency, int logprobs,
                   int32_t* out, int masked, int until, int biased, int ignore_eos) {
  return guard([&] {
    (void)uniform;
    GlimmerModel::Sampling smp;
    smp.temperature = temperature, smp.top_k = top_k, smp.top_p = top_p, smp.min_p = min_p;
    smp.presence = presence, smp.frequency = frequency, smp.seed = seed, smp.logprobs = logprobs;
    smp.masked = masked != 0, smp.biased = biased != 0;
    *out = G(m)->spec_begin(ids, n, smp, max_new, until, ignore_eos != 0);
  });
}

int q27_spec_draft(void* m, int32_t* chain) {
  return guard([&] { G(m)->spec_draft(chain); });
}

// Grammar masks from the running (or a parked) sequence's next step on: its steps then decode one token each.
int q27_spec_set_masked(void* m, int area) {
  return guard([&] { G(m)->spec_set_masked(area); });
}

int q27_spec_step2(void* m, int32_t* out, int ahead) {
  int n = -1;
  if (int rc = guard([&] { n = G(m)->spec_step(out, ahead != 0); }); rc != 0) return rc;
  return n;
}
int q27_spec_step(void* m, int32_t* out) { return q27_spec_step2(m, out, 1); }

// Parking areas (MAX_SEQS - 1, GlimmerModel::seq_*) and the prefix cache (STATE_HOST_CACHE).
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
  const GlimmerModel& x = *G(m);
  EngineInfo i;
  i.vocab = GlimmerModel::M::kVocab, i.prefill_chunk = x.prefill_chunk();
  i.prefill_shared = x.prefill_chunk();
  i.image_tokens = x.has_vision() ? x.image_tokens() : 0;
  i.lane_cost = 0.14;  // 696 / 1,023 tok/s in all with 4 / 8 lanes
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

// Tests: the residual stream after layer `layer` (-1: the normed embedding) of n tokens from position 0, out [n][6656].
int q27_forward_hidden(void* m, const int32_t* ids, int n, int layer, float* out) {
  return guard([&] { G(m)->forward_hidden(ids, n, layer, out); });
}

// Re-reads the experiment switches (GLIMMER_GEMV).
int q27_configure(void* m) {
  return guard([&] { G(m)->configure(); });
}

int q27_has_draft(void* m) { return G(m)->has_draft() ? 1 : 0; }

// Images (GlimmerModel::mm_*), libq27.so's signatures: spans [n][3] = (start, gh, gw) of the request (after q27_reset /
// q27_prefix_begin), the vision tower on image i from the resized image [28 * gh][28 * gw][3] uint8 with norm = mean[3],
// std[3], a video's frame pairs, the embeddings [gh * gw][6656] BF16 (tests). (The processor's pixel_values:
// q27_mm_encode is not taken.)
int q27_has_vision(void* m) { return G(m)->has_vision() ? 1 : 0; }
int q27_mm_set(void* m, const int32_t* spans, int n) {
  return guard([&] { G(m)->mm_set(spans, n); });
}
int q27_mm_place(void* m, int i, int n, int row) {
  return guard([&] { G(m)->mm_place(i, n, row); });
}
int q27_mm_encode(void*, int, const float*) {
  return guard([&] { Q27_CHECK(false, "glimmer: q27_mm_encode is not supported (q27_mm_encode_rgb)"); });
}
int q27_mm_encode_rgb(void* m, int i, const uint8_t* rgb, const float* norm) {
  return guard([&] {
    glimmer::VisionFrame f;
    f.rgb = rgb;
    for (int c = 0; c < 3; c++) f.mean[c] = norm[c], f.std[c] = norm[3 + c];
    G(m)->mm_encode(i, &f);
  });
}
int q27_mm_encode_frames(void* m, int i, int n, const uint8_t* const* frames, const float* norm) {
  return guard([&] {
    std::vector<glimmer::VisionFrame> f(size_t(std::max(n, 0)));
    for (int k = 0; k < n; k++) {
      f[size_t(k)].rgb = frames[2 * k], f[size_t(k)].rgb2 = frames[2 * k + 1];
      for (int c = 0; c < 3; c++) f[size_t(k)].mean[c] = norm[c], f[size_t(k)].std[c] = norm[3 + c];
    }
    G(m)->mm_encode(i, f.data(), n, glimmer::gv::kVideoPool);  // (pairs of a video's frames)
  });
}
int q27_mm_embeds(void* m, int i, bf16* out) {
  return guard([&] { G(m)->mm_embeds(i, out); });
}
int q27_mm_put(void* m, int i, const bf16* in) {
  return guard([&] { G(m)->mm_put(i, in); });
}
int q27_mm_dim(void*) { return GlimmerModel::M::kHidden; }

// The W4A16 product of decode and verify rows (gemv_fp4_tc), out [T][rows]. us: the mean time of `iters` products in a
// graph instead, over nbuf copies of the weights (w and sf hold them one after another; enough of them defeat L2).
int q27t_gemv_fp4_tc(int rows, int K, int T, const uint8_t* w, const uint8_t* sf, float global, const bf16* x, float* out,
                     int nbuf, int iters, float* us) {
  return kernel([&] {
    auto run = [&](int i) {
      glimmer::Fp4Rows m;
      m.w = w + int64_t(i % nbuf) * rows * K / 2, m.sf = sf + int64_t(i % nbuf) * rows * K / 16;
      m.global = global, m.rows = rows, m.K = K;
      glimmer::gemv_fp4_tc(m, x, T, out, rows, ts());
    };
    if (!us) return run(0);
    *us = graph_us(iters, run);
  });
}
// The attention of T rows at pos0 (one sequence) from their projection p [T][kQkvg]: qk_prep into a cache of KvType kv
// (planes k and v, the page table pages) and q [T][kHeads][kHeadDim], then, with out, the attention of the prefill (dec 0) or of decode and verify
// steps (1) as a global layer's (window 0) or a sliding one's. us: the mean time of `iters` attentions in a graph.
int q27t_glimmer_attention(int kv, int dec, const float* p, int T, int pos0, int window, void* k, void* v,
                           const int32_t* pages, float* q, float* ws, size_t ws_bytes, bf16* out, int iters, float* us) {
  return kernel([&] {
    using GM = GlimmerModel::M;
    DevInt pos(pos0);
    glimmer::GKv c;
    c.k = k, c.v = v, c.pages = pages;
    c.ktype = kv == int(KvType::FP8_NVFP4) ? KvType::FP8 : KvType(kv);
    c.vtype = kv == int(KvType::FP8_NVFP4) ? KvType::NVFP4 : KvType(kv);
    glimmer::qk_prep(p, GM::kQkvg, T, pos.p, window > 0, c, q, ts());
    Q27_CUDA(cudaStreamSynchronize(ts()));
    if (!out) return;
    Q27_CHECK(ws_bytes >= (dec ? glimmer::attention_dec_ws_bytes() : glimmer::prefill_attention_ws_bytes(T)), "ws too small");
    const float* gate = p + (GM::kHeads + 2 * GM::kKvHeads) * GM::kHeadDim;
    auto run = [&](int) {
      if (dec)
        glimmer::attention_dec(q, gate, GM::kQkvg, T, pos.p, window, c, nullptr, out, ws, ts());
      else
        glimmer::prefill_attention(q, gate, GM::kQkvg, T, pos0, window, c, out, ws, ts());
    };
    run(0);
    Q27_CUDA(cudaStreamSynchronize(ts()));
    if (us) *us = graph_us(iters, run);
  });
}
// The MMAs of the sliding layers' prefill attention (GLIMMER_PREFILL_SWA), a KvType: INT8, FP8 or BF16.
int q27t_glimmer_prefill_swa(int type) {
  return kernel([&] { glimmer::set_prefill_swa(KvType(type)); });
}
int64_t q27t_glimmer_prefill_ws_bytes(int T) { return int64_t(glimmer::prefill_attention_ws_bytes(T)); }
// A drafter's candidates from approximate scores (draft_head_rescore): vals / ids [T][kSelK].
int q27t_draft_rescore(const float* score, int T, int N, const float* h, const uint8_t* w, const uint8_t* sf, float alpha,
                       float* vals, int32_t* ids) {
  return kernel([&] { draft_head_rescore(score, T, N, h, w, sf, alpha, vals, ids, ts()); });
}

}  // extern "C"
