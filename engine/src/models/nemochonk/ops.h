// NemoChonk's own kernels (ops.cu) around the matrix products (mx.h, common/gguf*.cu): the 3-stream residual, the GDP
// layer's pre / post processing around the shared delta-rule kernels, sparse attention with its KV cache and indexer, MoE
// routing. fp32 arithmetic, written to match reference/nemochonk/model.py.
#pragma once

#include <cstdint>

#include "common.h"
#include "kernels.h"
#include "mx.h"
#include "nemochonk.h"

namespace q27::nc {

using M = NemoChonk95B;

// A matrix product's output rows [rows][N] as the products leave them: `splits` partials (rows * N floats apart), added
// in order.
struct Part {
  const float* p = nullptr;
  int splits = 1;
  int rows = 0;
  int N = 0;
};

// Where a kernel leaves rows for the next product: fp32 (x), MXFP8 or BF16 (a), whichever pointers are set. g, gs: q8_1
// rows (common/q8_1.cuh), written by the joined launches of GGUF weights alone (step_gg.cu); others leave x for quant_q8_1.
struct Out {
  float* x = nullptr;
  MxAct a;
  int8_t* g = nullptr;
  float2* gs = nullptr;
};

// ---- residual streams h [T][kStreams][kHidden]
// h[t][s] = table[ids[t]] for each stream s (BF16 rows, may be mapped host memory). mm (or null): ids[t] >= kVocab read
// row ids[t] - kVocab of it instead (images).
void embed(const bf16* table, const bf16* mm, const int32_t* ids, int T, float* h, cudaStream_t s);
// RMSNorm(sum_s read[s] h[t][s]) * w.
void read_norm(const float* h, int T, const float* read, const float* w, const Out& out, cudaStream_t s);
// h[t][r] = sum_s mix[r][s] h[t][s] + write[r] * (y0[t] + y1[t]) (y1.p null: y0 alone).
void write_back(float* h, int T, const float* mix, const float* write, const Part& y0, const Part& y1, cudaStream_t s);

// out = the sum of the partials; clamp: the squared ReLU of them.
void reduce(const Part& in, bool relu2, const Out& out, cudaStream_t s);
// dst[t][at .. at + n) = the first n columns of in (dst rows ld apart).
void copy_cols(const Part& in, int n, float* dst, int ld, int at, cudaStream_t s);

// out = RMSNorm(a + b + c) * w (b.p, c.p may be null), rows of kHidden; sum (or null): a + b + c.
void add_norm(const Part& a, const Part& b, const Part& c, const float* w, float* sum, const Out& out, cudaStream_t s);

// ---- decode steps: up to kMaxLanes sequences ("lanes") of up to 1 + kDrafts rows each, rows of a lane next to each
// other (a DFlash2 draft's up to 16). A lane's state lives in a slot; the kernels find it through the step's map, on the device, so a captured step
// does not depend on which sequences it runs. Row r's results are those of the lane decoded alone, a token at a time.
// (A single lane's step may be longer: tokens guessed from the sequence itself, lookup.h.)
constexpr int kMaxLanes = 8;
constexpr int kLaneRows = 1 + M::kDrafts;
constexpr int kStepRows = kMaxLanes * kLaneRows;
struct LaneMap {
  int32_t pos[kStepRows], slot[kStepRows];
  int32_t depth[kStepRows];        // the row's index in its lane
  int32_t first[kMaxLanes + 1];    // lane z's rows: first[z] .. first[z + 1] - 1
  int32_t lane_slot[kMaxLanes];
  int32_t pair[kStepRows], pair_n[kStepRows];  // the rows in pairs of one lane: the first row, 1 or 2 rows
  int32_t end[kMaxLanes];          // the sequence's length after the lane's first row
};
// A slot: each GDP layer's convolution inputs [kConvDim][3], then each one's state, then the drafter's part: the hidden
// rows the MTP block has not seen yet [kStepRows][kHidden], or the DFlash2 drafter's context ring.
constexpr int64_t kConvState = int64_t(M::kConvDim) * (M::kConvK - 1);
constexpr int64_t kSsmState = int64_t(M::kVHeads) * M::kKDim * M::kVDim;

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

// ---- GDP. Steps: the 3 T rows of the delta-rule kernels, token t's update u in row 3 t + u.
// qkvz [T][kGdpIn] (ld apart): the causal convolution over [state | q k v] and SiLU, then q, k l2-normalized (q in the
// token's last row / sqrt(kKDim), zeros in the others), v, beta = sigmoid(ab), g = softplus(alpha + dt) * a in the first
// row (0 in the others). gdp_conv_state: conv_out <- the last 3 inputs (may be conv).
// lm: rows of lanes, conv the layer's in slot 0, slots `stride` values apart.
void gdp_prep(const float* qkvz, int ld, const Part& ab, const float* conv, const float* conv_w, const float* a,
              const float* dt, int T, float* q, float* k, float* v, float* g, float* beta, cudaStream_t s,
              const LaneMap* lm = nullptr, int64_t stride = 0);
// The delta rule of a decode step (lane z's steps 3 first[z] ..) from the slots' states (ssm: slot 0's), which stay as
// they are; gdp_commit then replays the first keep[z] rows of each lane over all layers: k, v, g, beta and qkvz hold the
// layers' rows `rows` tokens apart, conv and ssm are slot 0's first layer.
void gdp_steps(const float* q, const float* k, const float* v, const float* g, const float* beta, const LaneMap* lm,
               int lanes, const float* ssm, int64_t stride, float* o, cudaStream_t s);
void gdp_commit(const float* qkv, const float* k, const float* v, const float* g, const float* beta, int rows, int layers,
                const LaneMap* lm, const int32_t* keep, int lanes, float* conv, float* ssm, int64_t stride,
                cudaStream_t s);
void gdp_conv_state(const float* qkvz, int ld, int T, const float* conv, float* conv_out, cudaStream_t s);
// The read of each token's last step, gated by silu(z), RMSNorm a head, * w [kGv].
void gdp_out(const float* o, const float* z, int ldz, const float* w, int T, const Out& out, cudaStream_t s);

// ---- sparse attention. The cache is paged: pt (device), entry i the pool page of positions kPageTokens i ..; a page's
// cells of one layer are KvLayout::bytes. A row of K or V has a power-of-two scale (E8M0) per 128 values, as the
// release's FP8; its values are E4M3 (FP8), or NVFP4: E2M1 with an E4M3 scale per 16 values besides (kFp4Scales a row).
// The indexer's keys are FP8 with either. In a page: the K codes [64][256 or 128 bytes], V codes, indexer codes
// [64][128], K's and V's NVFP4 scales [64][16], then the E8M0 scales K [64][2], V [64][2], indexer [64].
constexpr int kFp4Scales = M::kHeadDim / 16;
constexpr bool kv_fp4(KvType t, bool k) { return t == KvType::NVFP4 || (t == KvType::FP8_NVFP4 && !k); }
struct KvLayout {
  KvType type = KvType::FP8;
  int v = 0, idx = 0, k4 = 0, v4 = 0, ke = 0, ve = 0, idx_e = 0, bytes = 0;  // (offsets in a page; its size)
};
constexpr KvLayout kv_layout(KvType t) {
  constexpr int P = kPageTokens;
  const bool k = kv_fp4(t, true), v = kv_fp4(t, false);
  KvLayout l;
  l.type = t;
  l.v = P * M::kHeadDim / (k ? 2 : 1);
  l.idx = l.v + P * M::kHeadDim / (v ? 2 : 1);
  l.k4 = l.idx + P * M::kIdxDim;
  l.v4 = l.k4 + (k ? P * kFp4Scales : 0);
  l.ke = l.v4 + (v ? P * kFp4Scales : 0);
  l.ve = l.ke + 2 * P;
  l.idx_e = l.ve + 2 * P;
  l.bytes = l.idx_e + P;
  return l;
}
// Row t is position pos0 + t of the sequence (pos0 on the device: launches do not depend on it).
// lm: row t is the map's instead (pt: slot 0's table, slots `pages` entries apart; pairs: the map's row pairs).
struct Seq {
  const int* pos0 = nullptr;
  const int* pt = nullptr;
  const LaneMap* lm = nullptr;
  int pages = 0;
  int pairs = 0;
  KvLayout kv = kv_layout(KvType::FP8);
#ifdef __CUDACC__
  __device__ int pos(int t) const { return lm ? lm->pos[t] : *pos0 + t; }
  __device__ const int* table(int t) const { return lm ? pt + int64_t(lm->slot[t]) * pages : pt; }
#endif
};
void kv_store(const float* qkv, int ld, int k_at, int v_at, const Part& ik, const float* ikn_w, const float* ikn_b,
              int T, const Seq& q, uint8_t* pool, cudaStream_t s);
// LayerNorm(x) * w + b of rows of kHidden (the indexer query's input).
void layer_norm(const float* x, int T, const float* w, const float* b, const Out& out, cudaStream_t s);
// The indexer's scores: iq [T][4 x 128], iw [T][kIwCols] (the first 4 values: the heads' weights, scaled here), and the
// kIdxTopK best cells of each token -> sel [T][kIdxTopK] ascending positions, nsel [T] (all of them up to that many
// cells). len: positions to score at most (the host's pos0 + T). ws: select_ws_bytes(T, len).
void select_cells(const Part& iq, const Part& iw, int T, int len, const Seq& q, const uint8_t* pool, int32_t* sel,
                  int32_t* nsel, void* ws, cudaStream_t s);
size_t select_ws_bytes(int T, int len);
constexpr int kSelRows = 64;  // tokens a round of select_cells / attention: their workspaces are for at most this many
// 16 query heads q [T][16 x 256] (ld apart) over the selected cells.
void attention(const float* q, int ld, int T, const int32_t* sel, const int32_t* nsel, const Seq& sq,
               const uint8_t* pool, const Out& out, void* ws, cudaStream_t s);
size_t attention_ws_bytes(int T);

// ---- MoE
// scores = sigmoid(logits); ids [T][10]: the best scores + bias (descending, ties: the lower index); w: their scores
// normalized to a sum of kRoutedScale. counts (or null): counts[ids[]] += 1.
void route(const Part& logits, const float* bias, int T, int32_t* ids, float* w, cudaStream_t s);
// Brings the experts a step needs from pinned host memory into VRAM, each in exchange for the one there with the lowest
// priority (its uses, halved every kUseHalfLife tokens): the two trade places, so an expert is in one of them only, and
// the products that follow find it through the table. tab [2][kExperts]: the up and down matrices' addresses (up_bytes
// apart), host .. + host_bytes the part in host memory, bytes an expert's size. A prompt's chunk (T > kExchangeT) uses
// most experts once: only those used clearly more than the ones in VRAM move, the others are read where they are.
constexpr int kExchangeT = 32, kExchanges = 64, kExchangesPrompt = 8;
constexpr float kUseHalfLife = 64.f;
struct Exchange {
  int n = 0, pad = 0;
  uint64_t uses[2] = {0, 0}, moved = 0;  // (totals: experts the steps needed in VRAM / in host memory; exchanges)
  const uint8_t *hot[kExchanges], *cold[kExchanges];
};
void exchange_experts(const int32_t* ids, int T, const uint8_t** tab, int64_t up_bytes, int64_t bytes, const uint8_t* host,
                      size_t host_bytes, float* prio, Exchange* x, cudaStream_t s);
// Experts in host memory computed by the CPU during a step (expert_tier.h). publish: a layer's choices and activations
// (int8 blocks of kLatent) into its mail, then its tick; combine takes the results of such experts from the reply, once
// its tick is the layer's. At most kStepRows rows.
struct ExpertMail {
  alignas(64) uint32_t tick;
  alignas(64) int32_t ids[kStepRows * M::kExpertsUsed];
  int8_t q[kStepRows][M::kLatent];
  uint8_t e[kStepRows][M::kLatent / 32];
  float d[kStepRows][M::kLatent / 32];  // (GGUF experts: q8_1 rows, their factors)
};
struct ExpertReply {
  alignas(64) uint32_t tick[64];  // [layer]
  alignas(64) float y[kStepRows * M::kExpertsUsed][M::kLatent];
};
// Experts to move between steps, in mapped host memory: expert k's bytes go from hot[k] (host memory) to vram[k] and
// those of another from cold[k] (VRAM) to host[k]. A step's joined launches (step.h) copy them beside their products, in
// chunks: on WSL2 a copy engine's work and the kernels' do not overlap, and a step would wait for the copies.
struct ExpertMoves {
  static constexpr int kMost = 48;
  static constexpr int64_t kChunk = 32768;
  static constexpr int chunks_of(int64_t bytes) { return int((bytes + kChunk - 1) / kChunk); }  // a move's
  // Chunks up to which all are to be copied, counted from the start; those of this list; an expert's bytes.
  alignas(64) uint32_t goal;
  uint32_t chunks;
  int64_t bytes;              // (the widest one's)
  alignas(64) uint32_t done;  // (the GPU's: = goal once all are copied)
  alignas(64) const uint8_t* hot[kMost];
  const uint8_t* cold[kMost];
  uint8_t *vram[kMost], *host[kMost];
  int64_t size[kMost];        // expert k's bytes
};
struct MovesLink {
  ExpertMoves* list = nullptr;  // (device address)
  uint32_t* count = nullptr;    // (device memory) [2]: chunks taken, copied
};
struct ExpertLink {
  ExpertMail* mail = nullptr;    // (device addresses of mapped host memory)
  ExpertReply* reply = nullptr;
  uint32_t* fail = nullptr;      // set when the reply does not come
  uint32_t* tick = nullptr;      // (device memory)
  int layer = 0;
  const uint8_t* const* tab = nullptr;  // the layer's experts, those within host .. + host_bytes are the CPU's
  const uint8_t* host = nullptr;
  size_t host_bytes = 0;
};
void publish(const int32_t* ids, const Out& lat, int T, const ExpertLink& k, cudaStream_t s);  // (lat: int8 blocks or q8_1)
// Entries of the experts' table tab [layer][2][kExperts].
struct PlacePatch {
  static constexpr int kMax = 2 * ExpertMoves::kMost;
  int n = 0;
  int at[kMax];
  const uint8_t *up[kMax], *down[kMax];
  void add(int i, const uint8_t* p, int64_t up_bytes) { at[n] = i, up[n] = p, down[n++] = p + up_bytes; }
};
void patch_places(const PlacePatch& p, const uint8_t** tab, cudaStream_t s);
// The assignments grouped by expert: slot [A] their grouped rows, map [A] the token of each, tiles [max_tiles]. link: the
// CPU's experts get no tiles.
void group(const int32_t* eids, int A, int tile_rows, int max_tiles, int32_t* slot, int32_t* map, int4* tiles,
           cudaStream_t s, const ExpertLink& link = {});
int group_tiles(int A, int tile_rows);  // tiles at most
// RMSNorm(sum_j w[t][j] * y[slot[10 t + j]]) * nw over kLatent (slot null: 10 t + j). link: with experts of the CPU's
// (ids: the assignments' experts).
void combine(const Part& y, const int32_t* slot, const float* w, const float* nw, int T, const Out& out, cudaStream_t s,
             const ExpertLink& link = {}, const int32_t* ids = nullptr);

// Rows map[r] of a q8_1 activation -> row r (GGUF experts: their grouped product reads the rows in order).
void gather_q8(const int8_t* q, const float2* ds, const int32_t* map, int n, int K, int8_t* dq, float2* dds,
               cudaStream_t s);

// ---- the MTP block's input and a step's bookkeeping
// Rows [T][2 x kHidden]: RMSNorm(embedding of ids[t], as embed's) * we | RMSNorm(hid[t]) * wh.
void mtp_input(const bf16* table, const bf16* mm, const int32_t* ids, const float* hid, const float* we, const float* wh, int T,
               const Out& out, cudaStream_t s);
// The hidden rows of a step into their lanes' slots (to_slot; row t: the slot's row depth[t]) or back. at0: slot 0's.
void lane_hidden(float* rows, const LaneMap* lm, int T, float* at0, int64_t stride, bool to_slot, cudaStream_t s);
// ids[row] = the lane's last token (row depth 0), else its draft: drafts[(depth - 1) * kMaxLanes + z]. After them, with one
// lane, the guesses more[0 ..] from row `drafted` on (0: none).
void verify_ids(const LaneMap* lm, int lanes, const int32_t* last, const int32_t* drafts, const int32_t* more, int drafted,
                int32_t* ids, cudaStream_t s);
// The DFlash2 drafter's features of a step's kept rows: cap[r] [5 x kHidden] = the rows from[r] of taps [5][kStepRows][kHidden].
constexpr int kDraftTaps = 5;
void join_taps(const bf16* taps, const int32_t* from, int rows, bf16* cap, cudaStream_t s);

}  // namespace q27::nc
