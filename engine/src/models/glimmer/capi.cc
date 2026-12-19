// C ABI of libglimmer.so, the Muse Glimmer library. The engine entry points carry the same names and arguments as
// libq27.so's (engine/python/q27lib.py drives either); this first version has the forward ones that golden.py uses.
// The model-independent entry points (the last error, the shared kernels' wrappers) are common/capi.cc.
#include <algorithm>
#include <cstring>
#include <string>

#include "capi.h"
#include "common.h"
#include "model.h"

using namespace q27;
using namespace q27::capi;

extern "C" {

// model_dir: the checkpoint directory; kv_type: the global layers' KvType code (0 BF16, 1 FP8, 2 NVFP4); draft_dir:
// not yet supported (must be null / empty).
void* q27_create(const char* model_dir, int max_tokens, int prefill_chunk, int kv_type, const char* draft_dir) {
  GlimmerModel* m = nullptr;
  guard([&] {
    Q27_CHECK(kv_type >= 0 && kv_type <= 2, "glimmer: KV type code 0..2");
    Q27_CHECK(!draft_dir || !*draft_dir, "glimmer: no drafter support yet");
    m = new GlimmerModel(model_dir, max_tokens > 0 ? max_tokens : 32768, prefill_chunk > 0 ? prefill_chunk : 2048,
                         KvType(kv_type));
  });
  return m;
}

void q27_destroy(void* m) { delete static_cast<GlimmerModel*>(m); }

int q27_reset(void* m) {
  return guard([&] { static_cast<GlimmerModel*>(m)->reset(); });
}

int q27_pos(void* m) { return static_cast<GlimmerModel*>(m)->pos(); }

int q27_max_tokens(void* m) { return static_cast<GlimmerModel*>(m)->max_tokens(); }

// Top-k next-token log-probs for every one of the n positions: out_ids / out_logp [n][k].
int q27_forward_topk(void* m, const int32_t* ids, int n, int k, int32_t* out_ids, float* out_logp) {
  return guard([&] {
    auto* model = static_cast<GlimmerModel*>(m);
    const int p0 = model->pos();
    model->forward_topk(ids, n, k, [&](int pos, const int32_t* ti, const float* tl) {
      memcpy(out_ids + size_t(pos - p0) * k, ti, size_t(k) * 4);
      memcpy(out_logp + size_t(pos - p0) * k, tl, size_t(k) * 4);
    });
  });
}

// The same for the last of the n positions only: out_ids / out_logp [k].
int q27_forward_last_topk(void* m, const int32_t* ids, int n, int k, int32_t* out_ids, float* out_logp) {
  return guard([&] {
    static_cast<GlimmerModel*>(m)->forward_topk(
        ids, n, k,
        [&](int, const int32_t* ti, const float* tl) {
          memcpy(out_ids, ti, size_t(k) * 4);
          memcpy(out_logp, tl, size_t(k) * 4);
        },
        true);
  });
}

// Prompt chunks before q27_forward_topk (*done: tokens run, see GlimmerModel::prefill).
int q27_prefill(void* m, const int32_t* ids, int n, int budget, int spec, int* done) {
  (void)spec;
  return guard([&] { *done = static_cast<GlimmerModel*>(m)->prefill(ids, n, budget); });
}

int q27_memory_report(void* m, char* buf, int cap) {
  std::string r;
  if (guard([&] { r = static_cast<GlimmerModel*>(m)->memory_report(); }) != 0) return -1;
  if (cap > 0) {
    const size_t n = std::min(r.size(), size_t(cap - 1));
    memcpy(buf, r.data(), n);
    buf[n] = 0;
  }
  return int(r.size());
}

// Tests: the residual stream after layer `layer` (-1: the normed embedding) of n tokens from position 0, out [n][6656].
int q27_forward_hidden(void* m, const int32_t* ids, int n, int layer, float* out) {
  return guard([&] { static_cast<GlimmerModel*>(m)->forward_hidden(ids, n, layer, out); });
}

int q27_has_draft(void*) { return 0; }
int q27_has_vision(void*) { return 0; }

}  // extern "C"
