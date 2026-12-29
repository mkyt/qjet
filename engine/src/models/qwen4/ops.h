// Qwen4's own kernels (ops.cu): hyper-connections, the n-gram embedding (PLE), the GDN layer's pre / post
// processing around the shared delta-rule kernels, sparse attention (QSA) with its indexer, MoE routing. Plain
// first versions: fp32, one sequence, written to match reference/qwen4/model.py.
#pragma once

#include <cuda_fp16.h>

#include <cstdint>

#include "common.h"
#include "kernels.h"  // (common/kernels.h: bf16, the shared kernels)

namespace q27::qw4 {

// An fp32 or a BF16 matrix (the values between the kernels of the bulk path are BF16 where nothing adds to them).
struct FMat {
  const void* p = nullptr;
  bool b16 = false;
  FMat() = default;
  FMat(const float* x) : p(x) {}
  FMat(const bf16* x) : p(x), b16(true) {}
  FMat(const float* x, bool is_b16) : p(x), b16(is_b16) {}  // (an fp32 buffer that holds BF16 values)
  FMat at(int64_t i) const {
    FMat m = *this;
    m.p = static_cast<const char*>(p) + i * (b16 ? 2 : 4);
    return m;
  }
};

// f(const float*) or f(const bf16*), by m's type.
template <class F>
void by_type(const FMat& m, F&& f) {
  if (m.b16)
    f(static_cast<const bf16*>(m.p));
  else
    f(static_cast<const float*>(m.p));
}

// Maximum concurrent lanes in a Qwen4 batched step (decoupled from q27::kMaxLanes = 8).
constexpr int kMaxLanes = 32;

// out[r][d] = x[r][d] / rms(x[r]) * w[(r % wrows) * D + d], D a multiple of 32, rows ld floats apart (out: D apart).
void rms_rows(const float* x, int64_t ld, int rows, int D, const float* w, int wrows, float eps, float* out,
              cudaStream_t s);
// Bytes of a row of K values in ggml type `type` if gg_rows reads it, else -1: IQ4_NL, Q5_0, Q5_1, Q8_0, F16, BF16,
// and with K a multiple of 256 every block type of gg_supported.
int64_t gg_row_bytes(int type, int K);
// out[i][k] = rows ids[i] of a table in ggml type `type` (src: row_bytes apart, may be mapped host memory), K values
// each, decoded as ggml does.
void gg_rows(int type, const uint8_t* src, int64_t row_bytes, const int32_t* ids, int n, int K, float* out,
             cudaStream_t s);
// Images: rows t with ids[t] >= V get out[t][:K] = mm[ids[t] - V][:K] (BF16, a UVA pointer to pinned host memory).
void mm_rows(const bf16* mm, const int32_t* ids, int n, int V, int K, float* out, cudaStream_t s);
// y[t][n] = x[t][k] . w[n][k] in fp32 for BF16 weights, x rows ldx apart (a multiple of 4), K a multiple of 16.
// ws: the K splits' partials (ws_bytes bound the splits; 0: no split). The result depends on (T, N, K, ws_bytes),
// except up to 16 tokens or with gemv (K a multiple of 1024): every row then as one token's (a batched step's rows).
void linear_bf16w(const float* x, int64_t ldx, const bf16* w, int T, int N, int K, float* y, float* ws,
                  size_t ws_bytes, cudaStream_t s, bool gemv = false);

// out [T][K] = BF16 of x (rows ldx apart; K and ldx multiples of 4).
void to_bf16(const float* x, int64_t ldx, int T, int K, bf16* out, cudaStream_t s);

// Greedy: the top-1 id of logits [V] and its log-prob (logsoftmax_topk's for k = 1). ws: 2048 floats.
void top1_logsoftmax(const float* logits, int V, int32_t* id, float* logp, float* ws, cudaStream_t s);
// The same for each of rows rows of logits [rows][V] (row r: id[r * stride], logp[r * stride]; each row's arithmetic is
// top1_logsoftmax's). ws: top1_logsoftmax_ws_bytes(rows).
void top1_logsoftmax_rows(const float* logits, int rows, int V, int32_t* id, float* logp, int stride, float* ws,
                          cudaStream_t s);
size_t top1_logsoftmax_ws_bytes(int rows);
// ids[i] for i < n, rows of a vocabulary window (the last `lead` ids, then the ids from 0), as token ids.
void window_ids(int32_t* ids, int n, int lead, cudaStream_t s);
// *pos += T (the device copy of the position).
void add_pos(int* pos, int T, cudaStream_t s);

// Fused with the q8_1 quantization of their outputs (q [rows][K], ds [rows][K / 32], quant_q8_1's values):
// rms_rows for D = kHidden (rinv [rows]: the rows' 1 / rms instead of the values), hc_act (q8_1 only,
// [T][kHcRank]), hc_mix (mixed as well; xn recomputed as h * rinv * w).
void rms_quant(const float* x, int64_t ld, int rows, const float* w, int wrows, float eps, float* rinv, int8_t* q,
               float2* ds, cudaStream_t s);
// hc_up (Q8_0, kHcRank inputs, tiled) then mix_quant, for more than 64 tokens; the same outputs as gemm_gg + mix_quant.
void hc_up_mix(const int8_t* a, const float2* ads, const uint8_t* wt, const float* h, const float* rinv,
               const float* w, int T, float* mixed, int8_t* q, float2* ds, cudaStream_t s);
void act_quant(const float* lo, int ld, int T, int8_t* q, float2* ds, cudaStream_t s);
// One token: lo = the sum of hc down's K-split partials (part [splits][ld], gg_reduce's order), then act_quant, hc_up
// (Q8_0, kHcRank inputs, tiled) and mix_quant in one kernel; the same outputs as gg_reduce + act_quant + skinny_gg +
// mix_quant.
// h_dst (or null): h copied there (hc_down_fused's updated h back into the residual).
void hc_up_fused(const float* part, int splits, int ld, float* lo, const uint8_t* wt, const float* h, float* h_dst,
                 const float* rinv, const float* w, float* mixed, int8_t* q, float2* ds, cudaStream_t s);
// One token: combine_rms_quant (y, the dense output) fused into hc down (Q8_0 [N][kHD], tiled): the updated h into
// h_out, rinv, and down's K-split partials part [kHD / 256][N] (the same values as combine_rms_quant + skinny_gg's).
// sh (or null): y is the experts' weighted sum (gg_moe_down_sum) and sh the shared expert, gated by sigmoid(*sg):
// combine_moe_rms_quant's update.
void hc_down_fused(const float* h, float* h_out, const float* y, const float* lo, int ld, const float* w, float eps,
                   float* rinv, const uint8_t* wt, int N, int K, float* part, cudaStream_t s, const float* sh = nullptr,
                   const float* sg = nullptr);
// hc_combine (y dense) / hc_combine_moe, then rms_quant of the updated h with the next read's weight w [kHc][kHidden].
// combine_moe_rms_quant with ew null: ey is already the experts' weighted sum (a row per token, gg_moe_down_sum).
void combine_rms_quant(float* h, const float* y, const float* lo, int ld, int T, const float* w, float eps, float* rinv,
                       int8_t* q, float2* ds, cudaStream_t s);
void combine_moe_rms_quant(float* h, const float* ey, const int32_t* slot, const float* ew, const float* sh,
                           const float* sg, int sgld, const float* lo, int ld, int T, const float* w, float eps,
                           float* rinv, int8_t* q, float2* ds, cudaStream_t s);
void mix_quant(const float* h, const float* rinv, const float* w, const float* gate, int T, float* mixed, int8_t* q,
               float2* ds, cudaStream_t s);

// ---- hyper-connections (h: [T][kHc][kHidden])
// The update of the sub-layer before and the next one's read of the residual, for few tokens (hc.cu).
struct HcRead {
  enum Mode { kNone, kDense, kMoe };  // no update; y [T][kHidden]; the experts' rows and the shared expert
  Mode mode = kNone;
  float* h = nullptr;         // [T][4][kHidden], updated
  const float* y = nullptr;   // kMoe: the experts' rows (slot null: 8 a token), or with ew null their weighted sums
  const int32_t* slot = nullptr;
  const float *ew = nullptr, *sh = nullptr, *sg = nullptr;
  int sgld = 0;
  float* y_sum = nullptr;     // kMoe: scratch [T][kHidden] for the summed update (or null)
  const float* lo = nullptr;  // the read before: its gate logits at [t][256 + s], rows lo_ld apart
  int lo_ld = 0;
  const float* w = nullptr;   // the norm's weight [4][kHidden]
  float eps = 0.f;
  const uint8_t *down = nullptr, *up = nullptr;  // Q8_0, tiled: [N][4 kHidden] and [4 kHidden][256]
  int N = 0;
  float* lo_out = nullptr;    // [T][N] (may be lo)
  float* x = nullptr;         // [T][kHidden], and as q8_1
  int8_t* q = nullptr;
  float2* ds = nullptr;
};
// The matrices (gate, up, down: from w, or the experts' table) of the experts in each token's first `top` ids (ids
// [n], 8 a token) read into the L2 cache. scratch: a word it never writes in practice.
struct ExpertPlaces {
  const uint8_t* w[3];
  const uint8_t* const* tab[3];
  int64_t bytes;  // of one matrix
};
// now: the layer the step has routed last (moe_route): from `layer` on the rest is not worth reading.
void l2_load(const void* w, int64_t bytes, unsigned* scratch, cudaStream_t s);  // reads a weight into the L2 cache
void l2_experts(const int32_t* ids, int n, const ExpertPlaces& x, const int* now, int layer, int top,
                unsigned* scratch, cudaStream_t s);
size_t hc_read_ws_bytes(int T);
// also: a second read of the same updated residual (its w, down, up, outputs and scratch; T <= 64), which only r stores.
void hc_read(const HcRead& r, int T, void* ws, cudaStream_t s, const HcRead* also = nullptr, void* also_ws = nullptr);
void hc_repeat(const float* x, int T, float* h, cudaStream_t s);
// a[t][i] = silu(lo[t][i] / kHc) for i < kHcRank (lo rows ld apart): the up projection's input.
void hc_act(const float* lo, int ld, int T, float* a, cudaStream_t s);
// mixed[t][n] = mean_s xn[t][s][n] * sigmoid(gate[t][s][n]).
void hc_mix(const float* xn, const float* gate, int T, float* mixed, cudaStream_t s);
// h[t][s][n] += y[t][n] (MTP: the embedding's part of eh_proj into every stream).
void hc_add(float* h, const float* y, int T, cudaStream_t s);
// h[t][s][n] += 2 sigmoid(lo[t][kHcRank + s] / kHc) * y[t][n].
void hc_combine(float* h, const float* y, const float* lo, int ld, int T, cudaStream_t s);

// ---- n-gram embedding
struct PleIds {
  int64_t mult[3];
  int32_t vocab[16];
  int32_t offset[16];
};
// rows[t][16] of the PLE table for ids[T] after the two predecessors prev[2] (device, oldest first; EOS when none),
// then prev_out <- the last two tokens (prev_out == prev: in place).
void ple_rows(const int32_t* ids, int T, const int32_t* prev, int32_t* prev_out, const PleIds& p, int32_t* rows,
              cudaStream_t s);
// score[t][s] = sign(g) sqrt(max(|g|, 1e-6)), g = <key[t][s], query[t][s]> / sqrt(kHidden) (both normalized).
void ple_score(const float* key, const float* query, int T, float* score, cudaStream_t s);
// gated[t][s][n] = value[t][n] * sigmoid(score[t][s]).
void ple_gate(const float* value, const float* score, int T, float* gated, cudaStream_t s);
// h += gated + silu(conv(normed)), conv: depthwise over time, kernel 4, dilation 3, with the 9 past normed positions
// hist [C][9] (oldest first, C = kHc * kHidden); hist_out (may be hist) <- the history after the T tokens. w [C][4].
void ple_out(float* h, const float* gated, const float* normed, const float* hist, float* hist_out, const float* w,
             int T, cudaStream_t s);
// Speculative verify: the PLE state after the first n (0..T) of the verified tokens ids / normed rows: prev_out,
// hist_out from prev, hist (ple_rows' and ple_out's updates for n tokens).
void ple_commit(const int32_t* ids, int n, const int32_t* prev, int32_t* prev_out, const float* normed,
                const float* hist, float* hist_out, cudaStream_t s);
// QWEN4_PLE_IO=ssd: hands the n row ids to the host through mapped pinned memory (host_rows, then n in req[1] and
// the next sequence number of *seq in req[0]) and returns once the host has put the same number in done[0] (its
// rows are then in the staging rows). No host node: on WSL2 one costs about 0.9 ms a step.
void ple_exchange(const int32_t* rows, int n, int32_t* host_rows, unsigned* req, const unsigned* done,
                  unsigned* seq, cudaStream_t s);

// ---- GDN (key heads 16, value heads 32; the GGUF's value heads in tiled order: head j * 16 + g reads key head g)
// conv[t][c] = silu(sum_i w[c][i] x[t + i - 3]) over [state (3) | qkv[t][c]] (qkv rows ld apart), then from it
// q, k [T][16][128] l2-normalized (q also / sqrt(128)), v [T][32][128] and g, beta [T][32] in grouped order (grouped
// head g * 2 + j = tiled head j * 16 + g) for the shared delta-rule kernels; state <- the last 3 inputs.
// ba rows ldb apart: beta logits (32) | alpha (32), tiled. g = softplus(alpha + dt) * a (a = -exp(A_log)).
// ba has qkv's type; q, k, v: O = float or bf16.
template <typename O>
void gdn_conv_split(FMat qkv, int ld, float* state, const float* w, FMat ba, int ldb, const float* a, const float* dt,
                    int T, O* q, O* k, O* v, float* g, float* beta, cudaStream_t s);
// gdn_conv_split in one kernel per head (few tokens: the conv runs over the tokens one after another), the conv
// state read from state and written to state_out (may be state); raw: null, or [T][kConvDim] the conv inputs.
void gdn_prep(const float* qkv, int ld, const float* state, float* state_out, float* raw, const float* w,
              const float* ba, int ldb, const float* a, const float* dt, int T, float* q, float* k, float* v, float* g,
              float* beta, cudaStream_t s);
enum class SsmType { kF32 = 0, kF16 = 1, kBf16 = 2 };

// gdn_prep, the delta rule from st_in into st_out and gdn_out_norm in one kernel; false: more tokens than it takes.
struct GdnStep {
  const float* x;  // [T][ld]: q | k | v | z | beta | alpha
  int ld, T;
  const float* conv_in;
  const void* st_in;
  float* conv_out;
  void* st_out;  // (not the inputs' memory)
  float *raw, *k, *v, *g, *beta;  // for the commit's replay
  const float *w, *a, *dt, *norm;
  float eps;
  int8_t* q;
  float2* ds;
};
bool gdn_step(const GdnStep& p, cudaStream_t s, SsmType stype = SsmType::kF32);
// A batched verify's lanes, each on rows r0 .. r0 + k of the step and on its own states: gdn_prep and the delta rule
// (gdn_recurrent_lanes, qwen4/gdn.cu; the output o only, the states not written) of every lane in one launch, with
// the arithmetic of one launch per lane.
struct GdnLanes {
  int n;
  int r0[kMaxLanes], k[kMaxLanes];
  const float* conv[kMaxLanes];  // conv state in (or base conv_all_ when dev != nullptr)
  float* conv_out[kMaxLanes];    // conv state out (or base conv_all_ when dev != nullptr)
  void* ssm[kMaxLanes];          // delta-rule state in (or base ssm_all_ when dev != nullptr)
  const GdnLanes* dev = nullptr;
  int layer = 0;                 // GDN layer index when dev != nullptr
};
struct GdnPrev;
void gdn_prep_lanes(const float* qkv, int ld, const GdnLanes& L, float* raw, const float* w, const float* ba, int ldb,
                    const float* a, const float* dt, float* q, float* k, float* v, float* g, float* beta,
                    cudaStream_t s);
void gdn_prep_lanes_par(const float* qkv, int ld, const GdnLanes& L, float* raw, const float* w, const float* ba,
                        int ldb, const float* a, const float* dt, float* q, float* k0, float* k1, float* v0, float* v1,
                        float* g0, float* g1, float* b0, float* b1, const GdnPrev* prev, cudaStream_t s);
void gdn_recurrent(const float* q, const float* k, const float* v, const float* g, const float* beta, int T,
                   void* state, float* o, SsmType stype, cudaStream_t s);
void gdn_recurrent_to(const float* q, const float* k, const float* v, const float* g, const float* beta, int T,
                      int64_t in_stride, const void* st_in, void* st_out, int64_t stride, int layers, float* o,
                      SsmType stype, cudaStream_t s, int few = 0);
void gdn_chunked(const float* q, const float* k, float* v, const float* g, const float* beta, int T, int pos0,
                 void* state, float* o, void* ws, SsmType stype, cudaStream_t s, void* snap = nullptr,
                 int snap_row = 0);
void gdn_chunked16(const bf16* q, const bf16* k, const bf16* v, const float* g, const float* beta, int T, int pos0,
                   void* state, bf16* o, void* ws, SsmType stype, cudaStream_t s, void* snap = nullptr,
                   int snap_row = 0);
void gdn_recurrent_lanes(const float* q, const float* k, const float* v, const float* g, const float* beta,
                         const GdnLanes& L, float* o, cudaStream_t s, bool inplace = false,
                         SsmType stype = SsmType::kF32);
// The conv state after the first T >= 3 rows of qkv (a checkpoint inside a prefill's chunk).
void gdn_conv_state(FMat qkv, int ld, float* state, int T, cudaStream_t s);
// Speculative verify: the conv states of `layers` layers after n of their raw inputs raw [layer][rs][kConvDim]
// (gdn_prep's raw): out = the last 3 of [in | raw[0 .. n)], in / out [layer][kConvDim][3].
void gdn_conv_commit(const float* raw, int rs, int n, const float* in, float* out, int layers, cudaStream_t s);
// out[t][h * 128 + d] (tiled head h) = o_h / rms(o_h) * w[d] * sigmoid(z[t][h * 128 + d]), o in grouped order;
// written as q8_1 (q [T][4096], ds [T][128]).
void gdn_out_norm(const float* o, const float* z, int ldz, const float* w, int T, float eps, int8_t* q, float2* ds,
                  cudaStream_t s);

// ---- sparse attention (pos: the first token's position, on the device: the launches do not depend on it)
// The KV, the indexer's keys and pooled groups are paged: pt (device) is the sequence's page table, entry i the pool
// page of positions kPageTokens i .. kPageTokens i + kPageTokens - 1 (cells of the per-layer arrays; null: cell =
// position).
constexpr int kPageTokens = 64;
// M-RoPE (images): the rotary position of sequence position p is (t, h, w) = tab[p] for p < lim[0], else p + lim[1]
// on all three axes (text: tab null, lim null: p). Frequency i of the 32 takes h when i % 3 == 1 (i < 33), w when
// i % 3 == 2 (i < 30), else t (mrope_section [11, 11, 10], interleaved). Device pointers (read per launch).
struct Mrope {
  const int* tab = nullptr;  // [L][3]
  const int* lim = nullptr;  // [2]: positions below lim[0] read tab; lim[1]: the delta of the later ones
};
// The rows of an attention call: one sequence's T rows at positions pos0 .. (Rows::one), or a batched verify's lanes,
// lane z's rows r0[z] .. r0[z] + k[z] (consecutive, from 0) at positions *pos[z] .., on page table pt[z] (null:
// cell = position) with M-RoPE mr[z]. Below, "row t at position pos0 + t" means row t's own lane and position.
struct Rows {
  int n = 0;
  int r0[kMaxLanes] = {}, k[kMaxLanes] = {};
  const int* pos[kMaxLanes] = {};
  const int* pt[kMaxLanes] = {};
  Mrope mr[kMaxLanes] = {};
  bool steps = false;  // every row as a decode step's (a verify): the few-token kernels whatever kmax()
  const Rows* dev = nullptr;  // optional device copy holding r0/k/pos/pt/mr (area-invariant CUDA graphs)
  int total_rows = 0, max_k = 0;
  static Rows one(int T, const int* pos, const int* pt = nullptr, Mrope mr = {});
  int rows() const { return dev ? total_rows : (n ? r0[n - 1] + k[n - 1] : 0); }
  int kmax() const {
    if (dev) return max_k;
    int m = 0;
    for (int i = 0; i < n; i++) m = k[i] > m ? k[i] : m;
    return m;
  }
};
// out[t][h][:] = RMSNorm(x[t][h][:D]) * w, then RoPE (NeoX halves of the first 64 dims) at position pos0 + t.
// x rows ldx apart, heads hstride apart.
void norm_rope(FMat x, int64_t ldx, int hstride, int H, int D, const float* w, const Rows& R, float eps,
               float* out, cudaStream_t s);
// K, V (k [T][2][256] normalized, v rows ldv apart) -> f16 caches [L][2][256] at pos0.
// The QSA KV cache: a K plane and a V plane, row cell * kKvHeads + head of kv_row_bytes<M>(kv, k) bytes (f16 for
// KvType::BF16, E4M3, NVFP4; FP8_NVFP4: K E4M3, V NVFP4).
void kv_store(const float* k, FMat v, int ldv, const Rows& R, uint8_t* kc, uint8_t* vc, KvType kv,
              cudaStream_t s);
// The indexer's keys in the cache (QWEN4_IDX_DTYPE): raw and pooled F32, both BF16, or raw E4M3 and pooled BF16.
enum class IdxType : int { F32 = 0, BF16 = 1, FP8 = 2 };
constexpr size_t idx_raw_bytes(IdxType t) { return t == IdxType::F32 ? 4 : t == IdxType::BF16 ? 2 : 1; }
constexpr size_t idx_pooled_bytes(IdxType t) { return t == IdxType::F32 ? 4 : 2; }
// The indexer's raw keys k [T][128] -> raw [L][128] at pos0; then the groups that became complete, g in
// [pos0 / 4, (pos0 + T) / 4): pooled[g] = RoPE_{4g}(RMSNorm(mean of raw[4g .. 4g+3]) * w). (The raw keys are read
// only here: a group's pooled key is made once its four cells are written.)
void idx_store(const float* k, const Rows& R, void* raw, const float* w, float eps, void* pooled, IdxType it,
               cudaStream_t s);
// Selection of the groups token t (position pos0 + t) attends: all its complete groups when they are at most 512,
// else the 512 best by sum_h relu(q[t][h] . pooled[g]). sel [T][512] ascending, nsel [T]. L: max_tokens.
// ws: qsa_select_ws_bytes(T, L).
void qsa_select(const float* q, const void* pooled, IdxType it, const Rows& R, int L, int32_t* sel, int32_t* nsel,
                float* ws, cudaStream_t s);
size_t qsa_select_ws_bytes(int T, int L);
// out[t][h][:] = softmax over the selected cells (+ the incomplete group) of q k / 16, times V, times
// sigmoid(gate): q [T][16][256], gate qg[t][h * 512 + 256 + d] (rows ldg apart). The result as q8_1 (qo [T][4096],
// ds [T][128]). Null sel and nsel select every causal cell in the split kernel.
void qsa_attention(const float* q, const float* qg, int ldg, const uint8_t* kc, const uint8_t* vc, KvType kv,
                   const int32_t* sel, const int32_t* nsel, const Rows& R, int8_t* qo, float2* ds, float* ws,
                   cudaStream_t s);
// ws of qsa_attention for up to T tokens of one sequence or lane_rows of lanes (the splits' partials)
size_t qsa_attention_ws_bytes(int T, int lane_rows = 0);
// counts[page] += how many of the T rows' selected groups (sel, nsel of qsa_select) are on that page of the sequence
// (kPageTokens / kGroup groups a page; counts zeroed by the caller).
void qsa_page_hits(const int32_t* sel, const int32_t* nsel, int T, int* counts, cudaStream_t s);

// ---- MoE
// Router: probs = softmax(logits [T][256], rows ld apart); ids / w [T][8]: the top 8 (descending), w normalized to
// sum 1.
// perm (or null): ids[] = perm[expert] (the experts renumbered; the softmax and the top-k in the original order).
// counts (or null): counts[ids[]] += 1 (the adaptive placement's routing counts, without a kernel of their own).
void moe_route(const float* logits, int ld, int T, int32_t* ids, float* w, cudaStream_t s,
               const int32_t* perm = nullptr, uint32_t* counts = nullptr,
               int* now = nullptr, int layer = 0);
// The router's product of x [T][kHidden] (T <= 64) with w [257][kHidden] and moe_route; gate: the last row's logits,
// gate_ld apart. Every token the same arithmetic whatever T. ws: moe_router_ws_bytes(T).
void moe_router(const float* x, const bf16* w, int T, int32_t* ids, float* ew, float* gate, int gate_ld, float* ws,
                cudaStream_t s, const int32_t* perm, uint32_t* counts, int* now = nullptr, int layer = 0);
size_t moe_router_ws_bytes(int T);
// Routing statistics (QWEN4_ROUTE_STATS): counts [kExperts] += the A assignments eids [A]; uni[0] += the distinct
// experts among them, uni[1] += 1.
void moe_count(const int32_t* eids, int A, uint32_t* counts, unsigned long long* uni, cudaStream_t s);
// The assignments (eids [A], token a / topk) grouped by expert on the device: slot [A] their grouped rows, map [A] the
// token of each grouped row, tiles [max_tiles] the table of gg_moe_grouped (tile_rows rows each).
void moe_group(const int32_t* eids, int A, int topk, int E, int tile_rows, int max_tiles, int32_t* slot, int32_t* map,
               int4* tiles, cudaStream_t s);
// Rows src[map[i]] of a q8_1 activation (codes [K] int8, scales [K / 32] float2) -> dst[i].
void gather_q8_1(const int8_t* q, const float2* ds, const int32_t* map, int n, int K, int8_t* dq, float2* dds,
                 cudaStream_t s);
// hc_combine of the MoE output: h[t][s][n] += 2 sigmoid(lo[t][kHcRank + s] / kHc) * y[t][n] with
// y[t][n] = sum_j w[t][j] * ey[slot[t * 8 + j]][n] + sh[t][n] * sigmoid(sg[t * sgld]) (slot null: ey[t * 8 + j]).
void hc_combine_moe(float* h, const float* ey, const int32_t* slot, const float* w, const float* sh, const float* sg,
                    int sgld, const float* lo, int ld, int T, cudaStream_t s);

// Bulk: the same steps for passes of many tokens (bulk.cu), the residual h [T][kHc][kHidden] in BF16 and the dense
// products' inputs as int8 rows q with a scale per 128 values, qs (gemm_i8b). bulk_read: h from fp32, and
// rms_quant's values as a row of kHc * kHidden; bulk_combine(_moe): combine(_moe)_rms_quant (ey: the experts' outputs);
// bulk_act: act_quant; bulk_up_mix: hc_up_mix without the quantization of x, x in BF16; bulk_quant_x: x's rows;
// bulk_gdn_out_norm: gdn_out_norm; bulk_f32: n BF16 values in fp32; bulk_attn_out: qsa_attention's output from its
// partials ws (one split).
void bulk_read(const float* h32, bf16* h, int T, const float* w, float eps, float* rinv, int8_t* q, float* qs,
               cudaStream_t s);
void bulk_combine(bf16* h, FMat y, const float* lo, int ld, int T, const float* w, float eps, float* rinv, int8_t* q,
                  float* qs, cudaStream_t s);
void bulk_combine_moe(bf16* h, const float* ey, const int32_t* slot, const float* ew, FMat sh, const float* sg, int sgld,
                      const float* lo, int ld, int T, const float* w, float eps, float* rinv, int8_t* q, float* qs,
                      cudaStream_t s);
// The same from the tokens' sums over their experts (gg_moe_fp4_sum).
void bulk_combine_moe_sum(bf16* h, const int32_t* sums, const float* step, FMat sh, const float* sg, int sgld,
                          const float* lo, int ld, int T, const float* w, float eps, float* rinv, int8_t* q, float* qs,
                          cudaStream_t s);
void bulk_act(const float* lo, int ld, int T, int8_t* q, float* qs, cudaStream_t s);
void bulk_up_mix(const int8_t* a, const float* as, const int8_t* wt, const float* ws, const bf16* h, const float* rinv,
                 const float* w, int T, bf16* x, cudaStream_t s);
void bulk_glu(const float* gu, int T, int8_t* q, float* qs, cudaStream_t s);
void bulk_quant_x(const bf16* x, int T, int8_t* q, float* qs, cudaStream_t s);
void bulk_gdn_out_norm(const bf16* o, FMat z, int ldz, const float* w, int T, float eps, int8_t* q, float* qs,
                       cudaStream_t s);
void bulk_f32(const bf16* x, int64_t n, float* out, cudaStream_t s);
void bulk_attn_out(const float* ws, FMat qg, int ldg, int T, int8_t* q, float* qs, cudaStream_t s);
// qsa_select for one sequence's many tokens (the last one the sequence's token end - 1): BF16 products, scores compared
// in fp16.
void bulk_select(const float* q, const void* pooled, IdxType it, const Rows& R, int end, int L, int32_t* sel,
                 int32_t* nsel, float* ws, cudaStream_t s);
// qsa_attention for one sequence's many tokens, the output as int8 rows; with FP8 K / V, q and the softmax weights are
// E4M3 as well.
void bulk_attention(const float* q, FMat qg, int ldg, const uint8_t* kc, const uint8_t* vc, KvType kv,
                    const int32_t* sel, const int32_t* nsel, const Rows& R, int8_t* o, float* os, float* ws,
                    cudaStream_t s);

// MTP: pack the kept rows into equal-width blocks. meta[z] = {rows, first cell, anchor, unused}.
struct MtpLanes {
  const float* h[kMaxLanes];
  const int32_t* ids[kMaxLanes];
  const MtpLanes* dev = nullptr;
};
struct MtpHinLanes {
  int n = 0;
  int r0[kMaxLanes], k[kMaxLanes];
  float* dst[kMaxLanes];
  const MtpHinLanes* dev = nullptr;
};
void mtp_copy_hin_lanes(const float* h, const MtpHinLanes& L, int max_k, cudaStream_t s);
void mtp_pack(const MtpLanes& lanes, const int4* meta, int n, int width, int* pos, float* h, int32_t* ids,
              cudaStream_t s);
void mtp_pick(const int4* meta, int n, int width, int* pos, const float* h, const int8_t* q, const float2* ds,
              float* next, int8_t* out, float2* scales, cudaStream_t s);
void mtp_emit(const int4* meta, int n, int depth, int j, const int32_t* top, int32_t* drafts, int32_t* ids,
              cudaStream_t s);

// ---- DFlash 2 drafter (Qwen4DFlash2; rows [T][2048], T a multiple of the block of 8 for the convolutions)
// rms_rows with one weight row (another order of the sums: the drafter's only; float4 rows when D is 1024 N <= 8192).
void df_rms_drafts(const float* x, int B, int n, int nd, const float* w, float eps, float* out, cudaStream_t s);
void df_rms_rows(const float* x, int64_t ld, int rows, int D, const float* w, float eps, float* out, cudaStream_t s);
// The 2-tap dynamic convolution: v[n] = c0 h[n] + c1 h[n - 1] (no second term on a block's first row), c_tap[d] =
// base[side][tap][d] + coef[n][side][tap][d / 16]; out = v (acc: out += v). Blocks of blk rows (a batched step's
// trimmed blocks; else DF::kBlock).
// A DFlash 2 draft and its confidences to mapped host memory, then its last word counted up: the host polls that (under
// WSL2 a stream synchronization returned ~35 us later).
void df_post(const int32_t* drafts, const float* conf, int32_t* host, cudaStream_t s);
// The next step's anchor and position from a step's sampler output (spec_chain_accept: count, tokens) at pos.
void df_chain(const int32_t* out, int pos, int32_t* anchor, int* pos_d, int32_t* host, cudaStream_t s);
void df_conv(const float* h, const float* coef, int side, const float* base, int T, float* out, bool acc,
             cudaStream_t s, int blk = 0);
// The same in fewer kernels, for one block (T <= 8 rows of 2048, packed). coef [T][kCoef] = h w^T, and q8_1 of df_conv's side 0:
void df_proj_conv_quant(const float* h, const bf16* w, const float* base, int T, float* coef, int8_t* q, float2* ds,
                        cudaStream_t s);
// y [T][kSelRank] = h w^T, and q8_1 of h:
void df_proj_quant(const float* h, const bf16* w, int T, float* y, int8_t* q, float2* ds, cudaStream_t s);
// df_conv's side 1 of y added to x, then df_rms_rows of x's rows from `skip` on -> out (packed):
void df_conv_norm(const float* y, const float* coef, const float* base, int T, float* x, const float* w, float eps, int skip,
                  float* out, cudaStream_t s);
// Rows x [T] (ld apart): heads 0..nq-1 RMSNorm + RoPE into q [T][nq][128]; the 2 key heads at koff RMSNorm + RoPE and
// the values at voff into the ring cells of positions *pos_d + pos_add + t.
enum class DfRingType : int { kF32 = 0, kF16 = 1 };
struct DfLanes {
  int n;
  const int* pos[kMaxLanes];
  void* rk[kMaxLanes];
  void* rv[kMaxLanes];
  const DfLanes* dev = nullptr;
};
void df_qk(const float* x, int64_t ld, int nq, int koff, int voff, const float* q_norm, const float* k_norm,
           const int* pos_d, int pos_add, int T, float* q, void* ring_k, void* ring_v, cudaStream_t s,
           DfRingType rt = DfRingType::kF32);
void df_qk_lanes(const float* x, int64_t ld, int nq, int koff, int voff, const float* q_norm, const float* k_norm,
                 const DfLanes& L, int B, float* q, cudaStream_t s, DfRingType rt = DfRingType::kF32);
// Causal sliding-window attention of the B (<= 8) rows of each of n blocks, at positions *pos[z] + t, over their rings:
// out [n][B][16][128], or (oq) as q8_1. ws: n * df_attn_ws_floats(), the partial sums of the keys.
void df_attn_lanes(const float* q, const DfLanes& L, int B, float* out, float* ws, cudaStream_t s,
                   DfRingType rt = DfRingType::kF32, int8_t* oq = nullptr, float2* ods = nullptr);
void df_attn(const float* q, void* ring_k, void* ring_v, const int* pos_d, int T, float* out, float* ws, cudaStream_t s,
             DfRingType rt = DfRingType::kF32, int8_t* oq = nullptr, float2* ods = nullptr);
size_t df_attn_ws_floats();
// The 16 largest values of each row of logits [rows][V] (descending, ties: the lower index) -> vals / ids [rows][16].
// ws: df_top16_ws_floats(rows).
void df_top16(const float* logits, int rows, int V, float* vals, int32_t* ids, float* ws, cudaStream_t s);
size_t df_top16_ws_floats(int rows);
// out [T][6144] = silu(gu[t][:6144]) * gu[t][6144:].
void df_silu_mul(const float* gu, int T, float* out, cudaStream_t s);
// The candidate selector, greedy: the lattice [7][16][16] of the 7 positions' top-16 candidates (cand_v their
// logits (log-probs or logits: a row's constant does not change its walk), cand_i their ids, hp [7][256] the hidden
// projection), then the walk -> out [7].
void df_select(const float* cand_v, const int32_t* cand_i, const float* hp, const bf16* pred_cb, const bf16* succ_cb,
               const int32_t* anchor, float* lattice, int32_t* out, cudaStream_t s, int nd = 7,
               int lead = 0, float* conf = nullptr);
// A batched step's blocks of B rows: lids[z B] = anc[z], the other rows mask (mask: the mask token's id).
void df_lanes_ids(const int32_t* anc, int n, int B, int32_t mask, int32_t* lids, cudaStream_t s);
// The verify's tokens of a batched step: ids[r[z]] = lids[z B] (the anchor), ids[r[z] + 1 + i] = drafts[z nd + i] for
// i < D[z].
struct DfLaneRows {
  int r[kMaxLanes], D[kMaxLanes];
  const DfLaneRows* dev = nullptr;
};
void df_lanes_rows(const int32_t* lids, int B, const int32_t* drafts, int nd, const DfLaneRows& L, int n, int32_t* ids,
                   cudaStream_t s);
void df_select_lanes(const float* cand_v, const int32_t* cand_i, const float* hp, const bf16* pred_cb,
                     const bf16* succ_cb, const int32_t* ids, int B, int n, int nd, float* lattice, int32_t* out,
                     float* conf, cudaStream_t s, int lead = 0);
struct PleRowsLanes {
  int n = 0;
  int r0[kMaxLanes], k[kMaxLanes];
  const int32_t* prev[kMaxLanes];
  const PleRowsLanes* dev = nullptr;
};
void ple_rows_lanes(const int32_t* ids, const PleRowsLanes& L, const PleIds& p, int32_t* rows, int max_k,
                    cudaStream_t s);
struct AddPosLanes {
  int n = 0;
  int k[kMaxLanes];
  int* pos[kMaxLanes];
  const AddPosLanes* dev = nullptr;
};
void add_pos_lanes(const AddPosLanes& L, cudaStream_t s);
struct PleLanes {
  int n;
  int r0[kMaxLanes], k[kMaxLanes];
  const float* hist[kMaxLanes];
  const PleLanes* dev = nullptr;
};
void ple_out_lanes(float* h, const float* gated, const float* normed, const PleLanes& L, const float* w, int max_k,
                   cudaStream_t s);

struct AcceptLanes {
  int n;
  int r0[kMaxLanes], D[kMaxLanes];
  float temp[kMaxLanes], topp[kMaxLanes], minp[kMaxLanes];
  uint64_t seed[kMaxLanes];
  int64_t pos[kMaxLanes];  // (the sequence index of the lane's first sampled token)
};
// Batched spec_chain_accept across n lanes -> out [n][stride] (stride = 1 + kSpecMax).
void spec_chain_accept_lanes(const float* tv, const int32_t* ti, int K, int ld, const int32_t* ids,
                             const AcceptLanes& L, int32_t* out, int out_stride, cudaStream_t s);

// Batched commit across n lanes (spec_step_lanes): each lane z commits its first m[z] rows from r0[z].
struct CommitSsmLanes {
  int n;
  int r0[kMaxLanes], m[kMaxLanes];
  void* ssm[kMaxLanes];
};
struct CommitConvLanes {
  int n;
  int r0[kMaxLanes], m[kMaxLanes];
  float* conv[kMaxLanes];
};
struct CommitPleLanes {
  int n;
  int r0[kMaxLanes], m[kMaxLanes], pos_new[kMaxLanes];
  int* pos_d[kMaxLanes];
  int32_t* prev[kMaxLanes];
  int32_t* mtp_tokens[kMaxLanes];
  float* hist[kMaxLanes];
};
struct CommitDfLanes {
  int n;
  int r0[kMaxLanes], m[kMaxLanes], pos0[kMaxLanes];
  void* rk[kMaxLanes];
  void* rv[kMaxLanes];
  const float* k_norm[8];  // (>= Qwen4DFlash2::kLayers)
};
struct GdnPrev {
  int32_t cur_par;
  int32_t prev_par;
  int32_t r0[kMaxLanes];
  int32_t m[kMaxLanes];  // 0: no pending SSM commit for this lane
};
// gdn_prep_lanes_par and gdn_recurrent_lanes_fused in one kernel (every lane's k at most gdn_lanes_step_rows();
// L.conv_out not L.conv).
struct GdnLanesStep {
  const float* x;  // [R][ld]: q | k | v | z | beta | alpha
  int ld;
  GdnLanes L;
  const GdnPrev* prev;
  float* raw;
  const float *w, *a, *dt;
  float *k[2], *v[2], *g[2], *beta[2];       // by parity
  float* o;
};
void gdn_lanes_step(const GdnLanesStep& p, cudaStream_t s, SsmType stype = SsmType::kF32);
int gdn_lanes_step_rows();
void gdn_recurrent_lanes_fused(const float* q, const float* k0, const float* k1, const float* v0, const float* v1,
                               const float* g0, const float* g1, const float* b0, const float* b1, const GdnPrev* prev,
                               const GdnLanes& L, float* o, cudaStream_t s, bool inplace = false,
                               SsmType stype = SsmType::kF32);
void gdn_recurrent_commit_lanes(const float* q, const float* k, const float* v, const float* g, const float* beta,
                                int64_t in_stride, int64_t stride, int layers, const CommitSsmLanes& L, cudaStream_t s,
                                SsmType stype = SsmType::kF32);
void gdn_conv_commit_lanes(const float* raw, int rs, int layers, const CommitConvLanes& L, cudaStream_t s);
void ple_commit_lanes(const int32_t* ids, const float* normed, const CommitPleLanes& L, cudaStream_t s);
void df_ctx_store_lanes(const float* df_kv, int max_m, const CommitDfLanes& L, cudaStream_t s,
                        DfRingType rt = DfRingType::kF32);

// Fast split-V argmax over logits [rows, V] -> out_i [rows] (ties: smaller index, matching logsoftmax_topk k=1).
// ws needs at least rows * 16 * 8 bytes.
void argmax_rows(const float* logits, int rows, int V, int32_t* out_i, void* ws, cudaStream_t s);

// ---- speculative sampling
// Accept step of a chain block of D + 1 verify rows (the anchor's, then the D drafts'), point-mass proposals: row r's
// target distribution is the sampler's over the first K entries of its sorted top logits tv / ti (rows ld apart, ld >=
// K; temperature > 0, min_p, top-p); row r's token is the draw of the token at sequence index pos0 + r keyed by (seed,
// pos0 + r) (common/spec.h's race_pick: the same token whatever the drafts, the step's depth or batch), and draft r is
// accepted when it is that token, else the step ends with it. temperature <= 0: greedy (row r's first entry).
// out[0] = tokens n, out[1..n] the tokens.
void spec_chain_accept(const float* tv, const int32_t* ti, int K, int ld, const int32_t* drafts, int D,
                       float temperature, float top_p, float min_p, uint64_t seed, int64_t pos0, int32_t* out,
                       cudaStream_t s);
// Logit bias (OpenAI logit_bias) of k rows of logits [k][V]: + vals[i] at ids[i] (i < n), and min_tokens: the
// end-of-sequence ids eos[0..neos) get -inf in row r when its token's position first_pos + r is below eos_before.
void bias_rows(float* logits, int V, int k, const int32_t* ids, const float* vals, int n, const int32_t* eos, int neos,
               int eos_before, int first_pos, cudaStream_t s);
// Presence / frequency penalties of a chain block's k rows of sorted top-64 lists tv / ti (ld = 64 apart): an entry's
// value -= presence * (c > 0) + frequency * c, c = counts[id] + its count among chain[1..r] (the drafts row r follows);
// each row is sorted again (descending, ties by the earlier entry).
void penalize_chain(float* tv, int32_t* ti, int k, const uint32_t* counts, const int32_t* chain, float presence,
                    float frequency, cudaStream_t s);
// counts[out[1 + i]] += delta for i < out[0] (a step's tokens, spec_chain_accept's out).
void chain_count(uint32_t* counts, const int32_t* out, int delta, cudaStream_t s);
// Logprobs of a step's tokens (out as spec_chain_accept's): token j came from row j of logits [k][V], whose raw
// log-softmax top entries are li / ll (rows 20 apart, `top` of them asked for, at least 1 computed): dst->lp[j] its own
// log-prob, dst->top_* the first `top` entries.
void chain_logprobs(const float* logits, int V, const int32_t* li, const float* ll, int top, const int32_t* out,
                    Logprobs* dst, cudaStream_t s);

}  // namespace q27::qw4
