// Speculative decoding: what the draft hands to the accept step, the device-side random numbers and
// the accept / advance kernels (spec.cu).
#pragma once

#include <cstdint>

#include <cuda_runtime.h>

#include "kernels.h"  // (kMaxLanes)

namespace q27 {

constexpr int kSpecBlock = 16;  // the longest draft block: the anchor and up to 15 drafted tokens (the deepest path;
                                // DFlash2 drafts 8, DSpine up to 16, Draft::block()). Batched steps: LaneRows
constexpr int kSpecSelK = 16;  // selector candidates per position
constexpr int kTreeMax = 32;   // verify rows: nodes of the draft tree (node 0 is the anchor)
constexpr int kTreePaths = 4;  // root-to-leaf paths (draft walks)
constexpr int kTreeSnaps = 3;  // GDN states a tree verify keeps for later branches (SpecTree::op)
constexpr int kSpecDepth = kTreeMax;  // the longest accepted path of a step (anchor included): a draft's deepest path
                                      // and the lookup extension after it (Q27_SPEC_EXTEND); a step outputs <= this
constexpr int kBestFirstMax = 16;  // rows of a best-first tree (Q27_SPEC_TREE): its schedule needs <= kTreeSnaps
static_assert(kSpecBlock == kLogprobTokens, "Logprobs holds one step's tokens");

// The draft tree of a step (written by the selector, read by the verify, accept and commit kernels).
// K walks through the selector's lattice merged into a trie, or a best-first tree (SpecSampling::tree): node i has
// token tok[i] at depth depth[i] (the anchor: 0), and path[i][0..depth[i]] are the nodes from the root to it; a parent
// has a lower index than its children. The verify computes every node as if its path were decoded alone. A chain is
// the tree of one walk.
// The GDN recurrence of a tree verify runs the nodes in the order ord[0..n) (depth first, the largest subtree of a
// node last) with op[q]: kOpPeek / kOpPop: before node ord[q], the state is the last saved one (kept / dropped);
// kOpPush: after it, its state is saved. At most kTreeSnaps states are saved at once (tree_schedule).
struct SpecTree {
  int32_t n;                              // nodes (rows used of the kTreeMax verify rows)
  int32_t npaths;                         // walks (root-to-leaf paths; duplicates merged)
  int32_t tok[kTreeMax];
  int8_t depth[kTreeMax];
  int8_t path[kTreeMax][kSpecDepth];      // nodes from the root: path[i][depth[i]] == i
  int8_t owner[kTreeMax];                 // the path that writes the node's GDN result (-1: none)
  int8_t leaf[kTreePaths];                // last node of each path
  int8_t cidx[kTreeMax];                  // index of tok[i] among the candidates at its depth (root: 0)
  int8_t ndraws[kTreeMax];                // draws made from the node (one per walk through it; best-first: children)
  int8_t draws[kTreeMax][kSpecSelK];      // their child nodes, in draw order (duplicates repeat)
  int8_t ord[kTreeMax];                   // GDN schedule (see above)
  int8_t op[kTreeMax];
  uint32_t anc[kTreeMax];                 // bit j: node j is on node i's path (itself included); tensor-core attention
  float q[kTreeMax][kSpecSelK];           // the distribution the node's draws came from
  // Lookup extension (SpecSampling::extend): the node the looked-up continuation hangs from (the draft's deepest node,
  // leaf[0]; -1: no extension pass ran), the continuation's nodes added below it (0..), and the lookup's match length
  // (0: none, else 3..kLookupMax tokens).
  int8_t ext_at;
  int8_t ext_n;
  int8_t ext_len;
  int8_t walk;  // 1: one sampled walk, each node's child drawn from q (a chain); 0: chosen nodes, or several walks
};
constexpr int8_t kOpPeek = 1, kOpPop = 2, kOpPush = 4;

// Sampling of the request (the same distribution as the non-speculative sampler).
struct SpecSampling {
  float temperature = 0.f;  // <= 0: greedy
  int top_k = 20;
  float top_p = 1.f;
  int paths = 1;            // draft walks merged into the tree (1: a chain)
  // Best-first tree (Q27_SPEC_TREE): the verify rows (anchor and nodes) of a tree grown from the draft's lattice by
  // path probability (0: off; then paths decides). Single sequences only (batched lanes and masked steps: chains).
  int tree = 0;
  // Lookup extension (P3-41, Q27_SPEC_EXTEND): extend > 0 enables it for the sequence, ext is this step's rows of the
  // prompt-lookup continuation appended below the draft's deepest node (0: only the lookup runs, for the rule). Like
  // the adaptive width, ext_next is decided after the last step and ext_due after the one before it (a step takes
  // ext_due): the continuation is appended while the steps reach the draft's deepest node and the lookup matches
  // there. Single unmasked sequences without logprobs. The verify runs as a tree while ext or ext_prev (the step
  // before's) is set: the latter's commit may hold more than a chain's kSpecBlock rows.
  int extend = 0, ext = 0, ext_next = 0, ext_due = 0, ext_prev = 0;
  // (the rule's state, host only: steps to wait after an extended step that took too few tokens, and those in a row)
  int ext_wait = 0, ext_fails = 0;
  // stop[0..1]: end-of-sequence ids: an accepted one ends the step as its last token (not fed). stop[2]: a token that
  // also ends the step as its last one (the next step's anchor; -1: none): the end of the reasoning while the host
  // waits for it (a forced tool call or a grammar follows it, see Model::spec_begin).
  int32_t stop[3] = {-1, -1, -1};
  float min_p = 0.f;
  Penalty pen;              // presence / frequency; pen.counts is set where the step is built
  int logprobs = -1;        // top logprobs per output token (0..20; < 0: no logprobs), see Logprobs
  // Grammar masks (structured output): the verify rows' logits are masked by the host's bitmasks (Model::mask_rows)
  // before the top-k, so a step is drafted first and verified after the host has written them (Model::spec_draft).
  bool masked = false;
  // Logit bias (BiasList): biased is set by the request; bias points to its sequence's list where the step is built.
  bool biased = false;
  const BiasList* bias = nullptr;
  bool ignore_eos = false;  // stop[0..1] stay -1 (vLLM's ignore_eos: an end-of-sequence id is an ordinary token)
  // Rows of a single sequence's block (0: the draft's, Draft::block()). The adaptive verify width (Model,
  // Q27_SPEC_ADAPT) sets it from accept_ema, the moving average of the tokens per step, between steps; block_next is
  // the width decided after the last step, block_due the one decided after the step before it. Step k + 1 always
  // takes the width decided after step k - 1 (block_due), whether or not it was launched ahead of step k's result or
  // a parked sequence dropped it, so the widths (and the steps) do not depend on the scheduling. Only past steps
  // decide it, so the proposals stay a fixed distribution.
  int block = 0, block_next = 0, block_due = 0;
  float accept_ema = 0.f;
  bool pinned = false;  // the width stays (Model::spec_set_block)
  // Batched steps (Model::batch_prepare): the lane's rows (4 / 8 / 12 / 16, DSpine) and the moving average of its tokens
  // per batched step at those rows. Past batched steps decide them, as the single width above.
  int lane_rows = 8;
  float lane_ema = 4.25f;
  // The lane's tokens per step at 4 / 8 / 12 / 16 rows (lane_tok[c / 4 - 1]) once it ran them (bit c / 4 - 1 of
  // lane_seen): measured widths are estimated from these, the others extrapolated from lane_ema.
  float lane_tok[4] = {};
  uint8_t lane_seen = 0;
  bool penalized() const { return pen.presence != 0.f || pen.frequency != 0.f; }
  bool same(const SpecSampling& o) const {  // (the settings a captured step depends on)
    return temperature == o.temperature && top_k == o.top_k && top_p == o.top_p && paths == o.paths && tree == o.tree &&
           extend == o.extend && ext == o.ext && ext_prev == o.ext_prev &&
           min_p == o.min_p && pen.presence == o.pen.presence && pen.frequency == o.pen.frequency &&
           logprobs == o.logprobs && masked == o.masked && stop[2] == o.stop[2] && biased == o.biased &&
           ignore_eos == o.ignore_eos && block == o.block;
  }
};

// The selector's choice, consumed by the accept kernel.
struct DraftChoice {
  int32_t* cand = nullptr;  // [7][16] candidate ids per position
  float* q = nullptr;       // [7][16] proposal distribution over the candidates (one-hot when greedy)
  int32_t* path = nullptr;  // [7] chosen candidate index per position
  int32_t* src = nullptr;   // 1: the chain came from the lookup (point-mass proposals), 0: the draft
  SpecTree* tree = nullptr;
};

// Lookup drafting (docs/decisions.md "Speculative decoding"): the continuation of the latest earlier occurrence of the context's
// last tokens. spec_lookup finds the longest match (ties: the latest) of the tokens ending at the
// anchor; the selector then takes the looked-up chain instead of the draft's when the match has at
// least min_len tokens, or at least 3 and the draft's greedy path proposes the same first `agree`
// tokens. The rule depends only on the context (not on the sampled draft), so the proposal stays a
// fixed distribution and the verify lossless.
struct Lookup {
  const int32_t* hist = nullptr;  // committed tokens by position
  const int32_t* pos = nullptr;   // committed length
  uint32_t* best = nullptr;       // (match length << 20) | end position; reset by the selector
  int min_len = 8;
  int agree = 2;
  int on = 0;
};
constexpr int kLookupMax = 16;  // longest match measured
constexpr int kExtStartMatch = 8;  // lookup extension: the match that turns it on (SpecSampling::extend)

// Result of one step in mapped pinned memory: the tokens the host has not seen yet (accepted drafts,
// then the bonus token).
struct SpecOut {
  int32_t n;
  int32_t tok[kSpecDepth];
  int32_t src;  // DraftChoice::src of the step
  int32_t ext;  // lookup extension (SpecTree::ext_at >= 0): bit 0 the lookup matched, bit 1 the walk reached ext_at,
                // bit 2 the match is long (kExtStartMatch tokens), bits 3..: continuation tokens accepted
};

// Position-keyed sampling (docs/decisions.md "Sampling"): the token at sequence index pos of a request with seed s is
// argmax_i p_i / E_i over the sampler's kept entries, E_i ~ Exp(1) drawn from (s, pos, token id) alone: an exponential
// race (Gumbel-max), a draw from p that depends on the seed and the position only. The same seed then gives the same
// tokens whatever produces them: a plain step, a speculative verify of any depth or draft tree, alone or batched.
// A speculative step accepts a drafted token when it is the target's own draw at its position (lossless for any
// proposal); the drafts are drawn with the same E over the drafter's candidates, so they agree with the target's draw
// as often as the two distributions allow.
// rng[0] = seed, rng[1] = the sequence index of the step's anchor (advanced by the tokens committed).
// A seed with bit 63 set (kUnkeyed: a request without a seed) need not give the same tokens with another drafter or
// batch: the Qwen3.8-27B engine's speculative steps then test the draws of a sampled draft walk by rejection sampling
// (spec_accept), which accepts more of them. Everything else is drawn by the race. The other engines key every request.
constexpr uint64_t kUnkeyed = 1ull << 63;
__host__ __device__ __forceinline__ bool seed_keyed(uint64_t seed) { return !(seed & kUnkeyed); }
__host__ __device__ __forceinline__ uint64_t mix64(uint64_t z) {
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}
// The key of the draw at sequence index pos (salt: an independent stream, e.g. a draft tree's extra walks).
__host__ __device__ __forceinline__ uint64_t sample_key(uint64_t seed, int64_t pos, uint32_t salt = 0) {
  return mix64(seed + (uint64_t(pos) * 8 + salt + 1) * 0x9E3779B97F4A7C15ull);
}
// Rejection sampling's salts (the draft walks take 0 .. kTreePaths - 1): its residual draw and its accept test, a
// uniform in [0, 1) for the token at sequence index pos.
constexpr uint32_t kSaltAccept = 6, kSaltResidual = 7;
static_assert(kTreePaths <= int(kSaltAccept));
__host__ __device__ __forceinline__ float accept_uniform(uint64_t seed, int64_t pos) {
  return float(sample_key(seed, pos, kSaltAccept) >> 40) * (1.f / 16777216.f);
}
#ifdef __CUDACC__
// E ~ Exp(1) of token tok under key (24 random bits; the smallest of the 2^24 values, which would round to 0 and win
// whatever the token's probability, by 24 more: never 0 or infinite).
__device__ __forceinline__ float race_exp(uint64_t key, int32_t tok) {
  const uint64_t z = mix64(key ^ ((uint64_t(uint32_t(tok)) + 1) * 0xD1B54A32D192ED03ull));
  if (z >> 40 == 0xffffff) return (float(~uint32_t(z >> 16) & 0xffffffu) + 0.5f) * 0x1p-48f;
  return -logf((float(z >> 40) + 0.5f) * (1.f / 16777216.f));
}
// The draw from p [n] (unnormalized, entries <= 0 never drawn) over the tokens id [n]; -1 when p has no mass.
__device__ __forceinline__ int32_t race_pick(const float* p, int n, const int32_t* id, uint64_t key) {
  int32_t best = -1;
  float bv = 0.f;
  for (int i = 0; i < n; i++) {
    if (!(p[i] > 0.f)) continue;
    const float v = p[i] / race_exp(key, id[i]);
    if (best < 0 || v > bv) bv = v, best = id[i];
  }
  return best;
}
#endif

// Sorted top-k (k <= 64) of each row (T <= 8): values / ids [T][k], descending, ties by lower index.
// idmap (optional): the ids written are idmap[column] (a restricted vocabulary).
void topk_rows(const float* logits, int T, int V, int k, float* vals, int32_t* ids, cudaStream_t s,
               const int32_t* idmap = nullptr);
// Its second half for a kernel that finds the lists itself: topk_lists() takes [T][nlists][k] (value, id) pairs, each
// list sorted (the free places {-inf, INT_MAX} at its end), nlists <= kTopkMaxLists.
constexpr int kTopkMaxLists = 256;
void* topk_lists();
void topk_merge(int T, int nlists, int k, float* vals, int32_t* ids, cudaStream_t s, uint32_t* clear = nullptr,
                int nclear = 0);  // (clear [T][nclear]: zeroed too)
// Accept step over the verified draft tree (choice.tree; rows = nodes) with the target's sorted top-k
// lists per row (k = 1 when greedy): follows the target's own token (greedy: the argmax, sampling: the position-keyed
// draw, or rejection sampling without a seed, see kUnkeyed) down the tree while a node drafted it. The accepted
// tokens and the bonus token go to out, the accepted path's rows (root first) to cpath and their
// count to *ncommit, the bonus becomes the next anchor (ids[0], block_ids[0]), and the committed
// tokens are appended to hist at *pos (lookup drafting). par (optional): the result goes to out[*par].
// budget (optional): at most max(1, *budget) tokens are output (an accepted end-of-sequence id, see
// SpecSampling::stop, also ends the step).
// ld: entries per row of the top-k lists (>= k; 64 with penalties, see penalize_rows). smp.pen.counts
// (optional): the committed tokens are counted.
void spec_accept(int32_t* ids, int32_t* block_ids, const float* tv, const int32_t* ti, int k, int ld,
                 DraftChoice choice, SpecSampling smp, const uint64_t* rng, int32_t* ncommit, int32_t* cpath,
                 SpecOut* out, int32_t* hist, const int32_t* pos, cudaStream_t s, const int32_t* par = nullptr,
                 const int32_t* budget = nullptr);
// The penalties of verify rows, before the accept step: lane z's rows lr.first(z) .. (row r: node r of
// trees[z]) of the sorted top-64 lists (ld entries per row) get pen[z] (counts plus the tokens on the
// node's path from the root, the node's own included) and are sorted again. Lanes without counts are left.
struct PenaltyLanes {
  Penalty pen[kMaxLanes] = {};
};
// raw_v / raw_i (optional, logprobs): the first kMaxTopLogprobs entries of every row of the trees (all lanes) as they
// were before, [rows of the lanes][kMaxTopLogprobs].
void penalize_rows(float* tv, int32_t* ti, int ld, const LaneRows& lr, const PenaltyLanes& pl, const SpecTree* trees,
                   cudaStream_t s, float* raw_v = nullptr, int32_t* raw_i = nullptr);
// Logprobs of a step's output tokens (after spec_accept, before spec_advance), lane z (lr.n lanes; z = 0 alone) with
// ln.n[z] top entries (< 0: none): token i < ncommit[z] came from row lr.first(z) + cpath[kLaneSlot z + i] of the
// logits ([rows of the lanes][V]) and of the raw sorted lists tv / ti (ld entries per row, >= the top entries); it is
// the next node's token on the path, the last one ids[lr.first(z)] (the bonus). The result goes to out[2 z + par[z]].
struct LogprobLanes {
  int n[kMaxLanes] = {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
};
void spec_logprobs(const LaneRows& lr, const float* logits, int V, const float* tv, const int32_t* ti, int ld,
                   const LogprobLanes& ln, const SpecTree* trees, const int32_t* cpath, const int32_t* ncommit,
                   const int32_t* ids, Logprobs* out, const int32_t* par, cudaStream_t s);
// counts[so->tok[i]] += delta for i < so->n (a dropped step's tokens: delta -1).
void count_out(uint32_t* counts, const SpecOut* so, int delta, cudaStream_t s);

// ---- chain blocks with a position-keyed sampler (no draft tree, no rejection sampling)
// Accept step of a chain block of D + 1 verify rows (the anchor's, then the D drafts'): row r's target distribution is
// the sampler's over the first K entries of its sorted top logits tv / ti (rows ld apart, ld >= K; temperature > 0,
// min_p, top-p); row r's token is the draw of the token at sequence index pos0 + r keyed by (seed, pos0 + r) (race_pick:
// the same token whatever the drafts, the step's depth or batch), and draft r is accepted when it is that token, else
// the step ends with it. temperature <= 0: greedy (row r's first entry).
// out[0] = tokens n, out[1..n] the tokens: the head of a SpecOut (count_out takes it).
void spec_chain_accept(const float* tv, const int32_t* ti, int K, int ld, const int32_t* drafts, int D,
                       float temperature, float top_p, float min_p, uint64_t seed, int64_t pos0, int32_t* out,
                       cudaStream_t s);
constexpr int kChainLanes = 32;
struct ChainLanes {
  int n;
  int r0[kChainLanes], D[kChainLanes];  // (the lane's first row, its drafts: ids[r0 + 1 ..])
  float temp[kChainLanes], topp[kChainLanes], minp[kChainLanes];
  uint64_t seed[kChainLanes];
  int64_t pos[kChainLanes];  // (the sequence index of the lane's first sampled token)
};
// spec_chain_accept of L.n lanes -> out [n][out_stride].
void spec_chain_accept_lanes(const float* tv, const int32_t* ti, int K, int ld, const int32_t* ids, const ChainLanes& L,
                             int32_t* out, int out_stride, cudaStream_t s);
// The penalties of a chain block's k rows of sorted top-64 lists tv / ti (64 apart), before the accept step: row r
// counts pen.counts and the drafts it follows, chain[1..r] (chain[0]: the anchor, counted already); sorted again.
void penalize_chain(float* tv, int32_t* ti, int k, const Penalty& pen, const int32_t* chain, cudaStream_t s);

// The host's half of a step whose tokens it compares itself: tok[r] is the target's token after row r. Returns the
// step's tokens tok[0..m): the accepted drafts (of D) and the target's token after them.
inline int accepted_tokens(const int32_t* tok, const int32_t* drafts, int D) {
  int m = 0;
  while (m < D && tok[m] == drafts[m]) m++;
  return m + 1;
}
// How many of a step's m tokens the request takes: at most `left`, up to and with the first one that ends it (is_end).
template <class End>
inline int taken_tokens(const int32_t* tok, int m, int left, End&& is_end) {
  m = m < left ? m : left;
  for (int i = 0; i < m; i++)
    if (is_end(tok[i])) return i + 1;
  return m;
}
// Batched steps (P6-10): the sampling of each lane and the length of its top-k lists (1 when greedy).
struct AcceptLanes {
  SpecSampling smp[kMaxLanes] = {};
  int k[kMaxLanes] = {};
  LaneRows lr;
  LaneRows clr;  // the draft's rows (the candidates'): lr, or more in a cut step (P3-39, lane_cut)
};
// spec_accept for al.lr.n lanes (block z: lane z). Lane z's verify rows are al.lr.first(z) .. (ids and the top-k lists
// tv / ti, ld entries per row), its candidates on the rows after the first of cand ([rows][16]), its tree trees[z],
// its scalars src / ncommit / pos / par / budget [z], rng [z][2], its commit path cpath + kLaneSlot z, and its
// results out[2 z + par[z]]; the bonus token becomes anchor[z]. No token history (lookup drafting is off in batched
// steps).
void spec_accept_lanes(int32_t* ids, int32_t* anchor, const float* tv, const int32_t* ti, int ld,
                       const AcceptLanes& al, const int32_t* cand, SpecTree* trees, const int32_t* src,
                       const uint64_t* rng, int32_t* ncommit, int32_t* cpath, SpecOut* out, const int32_t* pos,
                       const int32_t* par, const int32_t* budget, cudaStream_t s);
// spec_advance of the lanes (no GDN state buffer: batched verifies replay in place); prow0[z] = lr.first(z) (where
// the next verify finds the rows of the commit it replays, GdnSpec::prow0).
void spec_advance_lanes(const LaneRows& lr, int32_t* pos, const int32_t* ncommit, int32_t* par, uint64_t* rng,
                        int32_t* budget, int32_t* prow0, cudaStream_t s);
// The start of a batched step: lane z's block ids (anchor[z], then mask_id) on its rows of block_ids, and anchor[z]
// on its first row of ids (the verify ids; the draft writes the rest).
void lane_blocks(const LaneRows& lr, const int32_t* anchor, int mask_id, int32_t* block_ids, int32_t* ids,
                 cudaStream_t s);
// A cut step (P3-39): lane z verifies the first vlr.rows(z) <= dlr.rows(z) rows of its draft block. Moves the
// drafted ids from the draft rows to the verify rows and ends each cut chain (trees [n]) at its last verified node.
void lane_cut(const LaneRows& dlr, const LaneRows& vlr, int32_t* ids, SpecTree* trees, cudaStream_t s);
// The lookup match for the next draft block (see Lookup); `anchor` is the uncommitted last token.
void spec_lookup(const Lookup& lk, const int32_t* anchor, cudaStream_t s);
// End of a step: *pos += *ncommit, *par ^= 1, *sbuf ^= 1 (the GDN state buffer), rng[1] += *ncommit, and
// *budget -= *ncommit (if given).
void spec_advance(int32_t* pos, const int32_t* ncommit, int32_t* par, int32_t* sbuf, uint64_t* rng, cudaStream_t s,
                  int32_t* budget = nullptr);

}  // namespace q27
