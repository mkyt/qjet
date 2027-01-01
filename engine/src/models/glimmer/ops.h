// Muse Glimmer's own kernels (ops.cu): the NVFP4 embedding, the sandwich norms, q / k preparation with the paged KV
// write, sliding-window / global attention with the output gate, W4A16 weights dequantized for the BF16 GEMMs, the
// logit softcap. The MLP runs on the shared NVFP4 kernels (norm.cuh, gemm_mma.cu, skinny.cu).
#pragma once

#include <cstdint>

#include "glimmer.h"
#include "kernels.h"
#include "linear.h"
#include "spec.h"

namespace q27 {
namespace glimmer {

using M = Glimmer30B;

// An NVFP4 matrix [rows][K] with row-major e4m3 scales [rows][K / 16] (the checkpoint's layout; the W4A16 layers).
struct Fp4Rows {
  const uint8_t* w = nullptr;
  const uint8_t* sf = nullptr;
  float global = 0.f;  // weight_scale_2
  int rows = 0, K = 0;
  LoraMat lora;
};

// out[r][k] = e2m1 * e4m3 of rows r0 .. r0 + n - 1 (exact in BF16; the global scale is the GEMM's alpha).
void dequant_fp4_rows(const Fp4Rows& m, int r0, int n, bf16* out, cudaStream_t s);

// The same product without the BF16 copy (decode): out[t][r] (rows ldo floats apart) = global * x[t] . row r, x [T][K]
// BF16, T <= kGemvMaxRows (a decode step), up to kGemvLaneRows for a batched step: the rows in chunks of 16, each
// row's arithmetic the same whatever T (a weight row read from DRAM once).
constexpr int kGemvMaxRows = 16;
constexpr int kGemvLaneRows = kMaxLanes * 16;
void gemv_fp4_bf16(const Fp4Rows& m, const bf16* x, int T, float* out, int ldo, cudaStream_t s);
// The same on tensor cores (K a multiple of 128): an output's arithmetic does not depend on T or the row's place.
void gemv_fp4_tc(const Fp4Rows& m, const bf16* x, int T, float* out, int ldo, cudaStream_t s);

// x[t] = rms(bf16(dequant(embed[ids[t]]))) (weightless, eps), rounded to BF16, as fp32 [T][hidden]; normed false:
// the BF16 rows without the norm (the drafter's block input).
void embed_fp4(const Fp4Rows& table, const int32_t* ids, int T, float* x, cudaStream_t s, bool normed = true);
// out[t][0..D) = bf16(x[t]) (x [T][D] fp32, out rows ld apart): the drafter's context features.
void rows_bf16(const float* x, int T, int D, bf16* out, int64_t ld, cudaStream_t s);

// out[t] = bf16(x[t] / rms(x[t]) * (offset ? 1 + w : w)) ([T][hidden]; the input of the W4A16 projections).
void norm_bf16(const float* x, const bf16* w, int T, float eps, bool offset, bf16* out, cudaStream_t s);

// x[t] += bf16(y[t] / rms(y[t]) * (1 + w)) (the post-attention / post-feedforward norms, eps kPostEps).
void post_norm_add(float* x, const float* y, const bf16* w, int T, cudaStream_t s);

// post_norm_add(x, y, wp), then norm_bf16(x, wn, eps, offset, out) / norm_quant_fp4(x, wn, input_scale, q, sf) of
// the new x, in one launch (bit for bit the same).
void post_add_norm_bf16(float* x, const float* y, const bf16* wp, const bf16* wn, int T, float eps, bool offset, bf16* out,
                        cudaStream_t s);
void post_add_norm_quant(float* x, const float* y, const bf16* wp, const bf16* wn, int T, float input_scale, uint8_t* q,
                         uint8_t* sf, cudaStream_t s);

// For GGUF weights (q [T][D] int8, ds [T][D / 32]: q8_1, kernels.h QuantOut::kQ8_1): norm_bf16 and post_add_norm_bf16
// with the normed values quantized instead of rounded to BF16, and BF16 rows quantized (D a multiple of 32).
void norm_q8(const float* x, const bf16* w, int T, float eps, bool offset, int8_t* q, float2* ds, cudaStream_t s);
void post_add_norm_q8(float* x, const float* y, const bf16* wp, const bf16* wn, int T, float eps, int8_t* q, float2* ds,
                      cudaStream_t s);
void quant_q8_bf16(const bf16* x, int T, int D, int8_t* q, float2* ds, cudaStream_t s);
// embed_fp4 of a GGUF embedding: table (mapped host memory) holds rows of blocks row_bytes apart (a multiple of 4).
// raw [T][row_bytes] and dec [T][hidden]: device scratch.
void embed_gg(GgType type, const uint8_t* table, int64_t row_bytes, const int32_t* ids, int T, uint8_t* raw, bf16* dec,
              float* x, cudaStream_t s, bool normed = true);

// A layer's KV cache: pages of kPageTokens tokens x kKvHeads rows (bf16 / e4m3 values of kHeadDim, or NVFP4 rows
// of kHeadDim / 2 code bytes + kHeadDim / 16 scales), K and V in separate planes, each of its own format (BF16, FP8,
// INT8 or NVFP4; KV_DTYPE fp8k_nvfp4v: K FP8, V NVFP4); the page table maps a position's
// page (pos / kPageTokens) to its physical page. INT8: value = code * scale, codes -127 .. 127 and an FP32 scale per row
// (the row's largest magnitude / 127). A page holds the codes of its rows, then their scales, so the codes stay aligned
// for 16-byte reads.
constexpr int kI8Scale = 4;  // bytes of an INT8 row's scale
constexpr int kv_row_bytes(KvType t) {
  return t == KvType::BF16   ? 2 * M::kHeadDim
         : t == KvType::FP8  ? M::kHeadDim
         : t == KvType::INT8 ? M::kHeadDim + kI8Scale
                             : M::kHeadDim / 2 + M::kHeadDim / 16;
}
// Batched steps (lanes): rows of several sequences packed, lane z in rows lfirst[z] .. lfirst[z + 1] - 1 (device
// [n + 1]), row t's lane rlane[t]; row t is at position pos_dev[z] + t - lfirst[z] and reads lane z's page table
// pages + z * lane_stride. Attention runs groups of up to 4 rows of one lane: group g starts at row lgroup[g] (device
// [ngroups]). rlane null: one sequence (rows at *pos_dev + t, the table pages).
struct GKv {
  void* k = nullptr;
  void* v = nullptr;
  KvType ktype = KvType::BF16, vtype = KvType::BF16;
  const int32_t* pages = nullptr;
  const int32_t *rlane = nullptr, *lfirst = nullptr, *lgroup = nullptr;
  int lane_stride = 0, ngroups = 0;
  int pass_groups = 0;  // > 0: the rows are split among the lanes on the device (lanes_share), lgroup's layout there
  // A single sequence's tree verify (PU-22): row t is node t of the draft tree, at position *pos_dev + depth[t] (its
  // RoPE and its window), its k and v in the cell of *pos_dev + t; its keys past *pos_dev are its path's cells, so the
  // row is the one a chain (or decode) of its path computes, bit for bit. Attention runs a row a group.
  // Batched: a tree per lane (tree[z]), its nodes in rows lfirst[z] ...
  const SpecTree* tree = nullptr;
};
constexpr int kAttnGroup = 4;  // query rows of an attention CTA

// From the fused projection p [T][kQkvg] (q | k | v | gate, rows ldp floats apart) of the tokens at pos0 = *pos_dev
// + t: q and k per head RMSNorm (weightless, kEps), q * kQkScale, RoPE (neox, kRopeTheta) when rope; q to q_out
// [T][kHeads][kHeadDim] (rounded to BF16), k and v into the cache.
void qk_prep(const float* p, int ldp, int T, const int32_t* pos_dev, bool rope, GKv kv, float* q_out, cudaStream_t s);

// Causal attention of the T queries (positions *pos_dev + t) over the cache, keys at positions > q - window when
// window > 0; softmax(q . k / sqrt(kHeadDim)) . v times sigmoid(gate) (gate rows ldg floats apart), BF16 out [T][kHeads
// * kHeadDim].
void attention(const float* q, const float* gate, int ldg, int T, const int32_t* pos_dev, int window, GKv kv, bf16* out,
               cudaStream_t s);

// The same for prefill chunks on tensor cores (flash attention; pos0: the host's position of row 0). ws: at least
// prefill_attention_ws_bytes(T) (the key splits' partials, the sliding layers' keys and values in INT8). fp8_mma: FP8 KV on FP8
// MMAs (Q in E4M3 per row, P in E4M3) instead of the keys converted to BF16; an NVFP4 V beside FP8 K is rounded to E4M3
// for them.
void prefill_attention(const float* q, const float* gate, int ldg, int T, int pos0, int window, GKv kv, bf16* out,
                       float* ws, cudaStream_t s, bool fp8_mma = true);
size_t prefill_attention_ws_bytes(int T);

// The same for decode steps (T <= kGemvMaxRows) and batched steps, split over the keys: a row's result depends only on
// its position (the same alone, in a verify block, batched). lgroup_host: a batched step's groups (host copy of
// kv.lgroup). ws: attention_dec_ws_bytes().
size_t attention_dec_ws_bytes();
bool dec_tc();
void set_dec_tc(bool on);  // (GLIMMER_DEC_TC=0: the decode attention on CUDA cores)
// prefill_attention of a BF16 KV (the sliding layers; GLIMMER_PREFILL_SWA). INT8 (the default): the keys and values the
// chunk sees go to INT8 rows in ws, once, and the attention is an INT8 KV's, on integer MMAs. FP8: each CTA rounds them to
// E4M3 in shared memory for the FP8 KV's. BF16: BF16 MMAs, exact. (A global layer's BF16 KV: INT8 counts as FP8.)
void set_prefill_swa(KvType t);
void attention_dec(const float* q, const float* gate, int ldg, int T, const int32_t* pos_dev, int window, GKv kv,
                   const int32_t* lgroup_host, bf16* out, float* ws, cudaStream_t s);

// A tree verify's result, found on the device: the kept path's nodes path[0 .. m) (path[0] = 0, increasing; 0 past them),
// which tree_compact and the drafter's context read, and the step's tokens for the host (mapped memory: seq counts the
// results, written last).
struct TreeKept {
  int32_t m, pos0;  // positions pos0 .. pos0 + m - 1 (the anchor's first)
  int32_t path[kSpecDepth];
};
struct TreeResult {
  int32_t seq, m, deep, rows;  // deep: the tree's deepest node; rows: its nodes verified
  int32_t out[kSpecDepth];
};
// tok [T]: the token drawn after each node. *pos (the position after the T verify rows) goes to the one after the kept
// rows, the last token to block[0] (the next draft's anchor).
void tree_accept(const SpecTree* tree, const int32_t* tok, int T, int32_t* pos, TreeKept* kept, int32_t* block,
                 TreeResult* host, cudaStream_t s);
constexpr int kMaxKvLayers = M::kLayers;
struct KvPlanes {  // every layer's cache of one sequence
  void* k[kMaxKvLayers];
  void* v[kMaxKvLayers];
  const int32_t* pages[kMaxKvLayers];
  uint8_t ktype[kMaxKvLayers], vtype[kMaxKvLayers];
};
// Cells pos0 + path[k] -> pos0 + k of every layer's K and V. In k order per word, so a row is read before it is
// overwritten.
// lanes: kept[z] of each lane, the page tables lane_stride apart.
void tree_compact(const KvPlanes& kv, const TreeKept* kept, cudaStream_t s, int lanes = 1, int lane_stride = 0);

// A batched step's R rows, shared among its n lanes on the device: each lane's best-first tree (trees[z], its nodes in
// the order they were added, their path's log probability in q[node][0]) keeps the nodes that are among the R - n
// most probable of all the lanes' (besides the anchors), so the rows go where drafts are likely to be accepted.
constexpr int kShareNodes = kLaneSlot;  // nodes of a lane's tree
struct LaneSplit {                      // (device)
  int32_t *pos, *next;                  // [n] the step's positions (the anchors'), copied from next: the ones after the kept rows
  int32_t* lfirst;                      // [kMaxLanes + 1] and GKv's
  int32_t *rlane, *lgroup;              // [R]; [passes][pass_groups]: a group's first row, -1: none
  int32_t* ids;                         // [R]
  uint64_t* keys;                       // [R] the draws' keys
  const uint64_t* seed;                 // [n]
  LaneRows* lr;                         // the split for the drafter's kernels (LaneRows::dev)
};
int lane_pass_groups(int n, int R);
void lanes_share(const SpecTree* trees, int n, int R, int pass_groups, const LaneSplit& x, cudaStream_t s);
// tree_accept of every lane: the kept rows map [n][kLaneSlot] (within the lane) and n_kept [n] for the drafter's context,
// each lane's next anchor in blocks [n][kSpecBlock], host [n].
void lanes_accept(const SpecTree* trees, const int32_t* tok, int n, const LaneSplit& x, TreeKept* kept, int32_t* map,
                  int32_t* n_kept, int32_t* blocks, TreeResult* host, cudaStream_t s);
// *p = v on the stream (the value travels in the launch).
void set_int(int32_t* p, int v, cudaStream_t s);
// keys[r] = sample_key(seed, pos + 1 + depth[r]) of the tree's T rows (a tree verify's draws).
// (seed, pos: device; pos read before the verify's forward advances it)
void tree_keys(const SpecTree* tree, const uint64_t* seed, const int32_t* pos, int T, uint64_t* keys, cudaStream_t s);

// The MLP's input: the pre-feedforward norm (1 + w, kEps), rounded to BF16, NVFP4 with the static input scale
// (q [T][hidden / 2], sf swizzled).
void norm_quant_fp4(const float* x, const bf16* w, int T, float input_scale, uint8_t* q, uint8_t* sf, cudaStream_t s);
// silu(gate) * up from the interleaved gate | up GEMM output gu [T][2 kInter] (alpha 1: ag / au applied here, each
// rounded to BF16 first as a BF16 GEMM output), rounded to BF16, NVFP4 for the down GEMM.
template <class G>
void silu_quant_fp4(const G* gu, int T, float ag, float au, float input_scale, uint8_t* q, uint8_t* sf, cudaStream_t s);

// stage [plane][n][page_bytes] <-> page pages[j] (device [n]) of each of the nplanes planes (device array).
void copy_pages(char* const* planes, int nplanes, const int32_t* pages, int n, size_t page_bytes, char* stage,
                bool to_stage, cudaStream_t s);

// logits = tanh(logits * scale / kSoftcap) * kSoftcap, in place ([n] values).
void softcap(float* logits, int64_t n, float scale, cudaStream_t s);

}  // namespace glimmer
}  // namespace q27
