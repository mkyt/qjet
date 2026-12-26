// NemoChonk's own kernels (ops.cu) around the matrix products (mx.h, common/gguf.cu): the 3-stream residual, the GDP
// layer's pre / post processing around the shared delta-rule kernels, sparse attention with its FP8 KV and indexer, MoE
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

// Where a kernel leaves rows for the next product: fp32 (x), MXFP8 or BF16 (a), whichever pointers are set.
struct Out {
  float* x = nullptr;
  MxAct a;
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

// ---- GDP. Steps: the 3 T rows of the delta-rule kernels, token t's update u in row 3 t + u.
// qkvz [T][kGdpIn] (ld apart): the causal convolution over [state | q k v] and SiLU, then q, k l2-normalized (q in the
// token's last row / sqrt(kKDim), zeros in the others), v, beta = sigmoid(ab), g = softplus(alpha + dt) * a in the first
// row (0 in the others). gdp_conv_state: conv_out <- the last 3 inputs (may be conv).
void gdp_prep(const float* qkvz, int ld, const Part& ab, const float* conv, const float* conv_w, const float* a,
              const float* dt, int T, float* q, float* k, float* v, float* g, float* beta, cudaStream_t s);
void gdp_conv_state(const float* qkvz, int ld, int T, const float* conv, float* conv_out, cudaStream_t s);
// The read of each token's last step, gated by silu(z), RMSNorm a head, * w [kGv].
void gdp_out(const float* o, const float* z, int ldz, const float* w, int T, const Out& out, cudaStream_t s);

// ---- sparse attention. The cache is paged: pt (device), entry i the pool page of positions kPageTokens i ..; a page's
// cells of one layer are kPageBytes: the K codes [64][256], V codes [64][256], indexer codes [64][128], then the scales
// (E8M0) K [64][2], V [64][2], indexer [64].
constexpr int kPageBytes = kPageTokens * (2 * M::kHeadDim + M::kIdxDim + 5);
// Row t is position pos0 + t of the sequence (pos0 on the device: launches do not depend on it).
struct Seq {
  const int* pos0 = nullptr;
  const int* pt = nullptr;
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
void route(const Part& logits, const float* bias, int T, int32_t* ids, float* w, uint32_t* counts, cudaStream_t s);
// The assignments grouped by expert: slot [A] their grouped rows, map [A] the token of each, tiles [max_tiles].
void group(const int32_t* eids, int A, int tile_rows, int max_tiles, int32_t* slot, int32_t* map, int4* tiles,
           cudaStream_t s);
int group_tiles(int A, int tile_rows);  // tiles at most
// RMSNorm(sum_j w[t][j] * y[slot[10 t + j]]) * nw over kLatent (slot null: 10 t + j).
void combine(const Part& y, const int32_t* slot, const float* w, const float* nw, int T, const Out& out, cudaStream_t s);

// Rows map[r] of a q8_1 activation -> row r (GGUF experts: their grouped product reads the rows in order).
void gather_q8(const int8_t* q, const float2* ds, const int32_t* map, int n, int K, int8_t* dq, float2* dds,
               cudaStream_t s);

void add_pos(int* pos, int T, cudaStream_t s);

}  // namespace q27::nc
