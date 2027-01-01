// The output matrix for a sampler that needs only the best logits: a 2-bit copy of it bounds all kVocab logits, and the
// product of mx.h runs for the rows whose bound reaches what the sampler can pick. Those logits have the product's bits,
// the others are -inf.
//
// The copy: columns divided by their RMS (the activations multiplied by it), the kSpecial columns with the largest
// activations as int8, the others as the codes {-3 -1 1 3} times a scale a row. The error of a logit is close to normal
// with sigma = the row's RMS error x the norm of the activations; a row is kept when its approximate logit + kSigmas
// sigma reaches the largest (approximate logit - kSigmas sigma) - margin.
//
// A draw from the whole distribution (no top_k, top_p or min_p) can take any row, but spec.h's race decides it: the token
// of the largest logit / temperature - ln E, and E is known before the logits are. So of a raced row those are kept whose
// bound can still win, a few too, and the draw is among them.
#pragma once

#include <cstdint>

#include "kernels.h"
#include "mx.h"
#include "nemochonk.h"

namespace q27::nc {

struct Sift {
  static constexpr int V = NemoChonk95B::kVocab, K = NemoChonk95B::kHidden;
  static constexpr int kSpecial = 64, kRows = 32;  // kRows: activation rows a call at most
  static constexpr float kSigmas = 8.f;
  const uint8_t* w = nullptr;  // the matrix (MXFP8 tiles, or common/gguf.cu's of type gt)
  bool gg = false;
  GgType gt = GgType::kQ8_0;
  uint32_t* codes = nullptr;   // [V / 16][K / 128][32 lanes][4 steps]
  uint32_t* special = nullptr; // [V / 16][2 steps][32 lanes][4]
  float2* scale = nullptr;     // [V]: half a code's step, the int8 columns' step
  float* err = nullptr;        // [V]
  float* col = nullptr;        // [K]: the columns' RMS (0: special)
  float* spcol = nullptr;      // [kSpecial]
  int32_t* spidx = nullptr;    // [kSpecial]
  uint8_t* ws = nullptr;
  bool on() const { return codes != nullptr; }
};
size_t sift_bytes();     // of the copy
size_t sift_ws_bytes();
// The activations of a call in the matrix's own format: MXFP8, or q8_1 (of a GGUF matrix).
struct SiftAct {
  MxAct a;
  const int8_t* q8 = nullptr;
  const float2* ds = nullptr;
};
bool sift_takes(GgType t);  // GGUF types of 4 bits and more: of smaller ones the copy would save nothing
// Makes the copy at mem (ws: sift_ws_bytes()) from the MXFP8 tiles w, or those of GGUF type *gt. norms: the weights of the norms whose outputs are
// the activations ([K], host), for the choice of the special columns.
Sift sift_build(const uint8_t* w, const GgType* gt, uint8_t* mem, uint8_t* ws, const float* const* norms, int n, cudaStream_t s);
// p[r] = the probability of token ids[r] by row r of logits [T][V] at temperature t[r] (<= 0: at 1), of drafts: p in mapped
// memory, there when the stream is done.
void draft_probs(const float* logits, int T, const int32_t* ids, const float* t, float* p, cudaStream_t s);
// logits [T][V]: those within margin[t] of row t's largest (and some others), the rest -inf. x: the activations in fp32,
// a: in the matrix's format. margin[t] < 0: a raced row, at temperature -margin[t] with key keys[t] (device).
void sift_head(const Sift& f, const float* x, const SiftAct& a, int T, const float* margin, const uint64_t* keys, float* logits,
               cudaStream_t s);
// The k <= 16 best of every row, best first -> v, i [T][k]: the rows' kSiftTopPool best by the copy, ranked by their
// logits (the product's bits). logits: as sift_head leaves them.
constexpr int kSiftTopPool = 32;
void sift_topk(const Sift& f, const float* x, const SiftAct& a, int T, int k, float* logits, float* v, int32_t* i,
               cudaStream_t s);
// The draws of T raced rows from row r0 of logits on -> out[r0 ..], keys[r0 ..]. sifted: logits are the last sift_head's.
void race_rows(const Sift& f, bool sifted, const float* logits, int r0, int T, float temperature, const uint64_t* keys, int32_t* out,
               cudaStream_t s);

}  // namespace q27::nc
