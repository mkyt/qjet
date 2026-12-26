// NemoChonk Nano 95B A7B (Mistral 5 Nano; GGUF architecture nemochonk): the model type, its dimensions as the template
// argument of the shared kernels. See reference/nemochonk/model.py for the computation.
#pragma once

#include <cstdint>

#include "common.h"

namespace q27 {

// The loader checks the checkpoint's metadata against these values. A layer is the GGUF's block: a mixer (GDP or MQA)
// and the feed-forward after it (a dense MLP, the MoE or nothing).
struct NemoChonk95B {
  static constexpr int kHidden = 3072;
  static constexpr int kVocab = 262144;
  static constexpr int kEos = 2;            // </s>
  static constexpr int kImgBreak = 12, kImgEnd = 13;  // closing an image's lines, the image
  static constexpr int kLayers = 40;
  static constexpr int kDrafts = 3;           // tokens the MTP block drafts a step at most
  static constexpr int kStreams = 3;        // the residual is kStreams x kHidden
  static constexpr float kEps = 1e-5f;
  // Gated DeltaProduct: a delta rule with kUpdates steps a token (the decay before the first, the read after the last).
  // The names are the shared delta-rule kernels'; their token is one step.
  static constexpr int kUpdates = 3;
  static constexpr int kKHeads = 24;
  static constexpr int kVHeads = 24;
  static constexpr int kKDim = 128;
  static constexpr int kVDim = 64;
  static constexpr int kConvK = 4;
  static constexpr int kQ = kKHeads * kKDim;              // 3072
  static constexpr int kGv = kVHeads * kVDim;             // 1536
  static constexpr int kConvDim = kQ + kUpdates * (kQ + kGv);  // 16896 = q | k (update, head) | v (update, head)
  static constexpr int kGdpIn = kConvDim + kGv;           // 18432: q | k | v | the output gate
  static constexpr int kGdpAb = (1 + kUpdates) * kKHeads; // 96: alpha | beta (update, head)
  // Sparse attention: 16 query heads over one key / value head, no positions
  static constexpr int kHeads = 16;
  static constexpr int kKvHeads = 1;
  static constexpr int kHeadDim = 256;
  static constexpr int kIdxHeads = 4;
  static constexpr int kIdxDim = 128;
  static constexpr int kIdxTopK = 2048;
  static constexpr float kIdxEps = 1e-6f;
  // Feed-forward
  static constexpr int kMlpInter = 12288;
  static constexpr int kSharedInter = 4096;
  static constexpr int kExperts = 512;
  static constexpr int kExpertsUsed = 10;
  static constexpr int kExpertInter = 4096;
  static constexpr int kLatent = 768;
  static constexpr float kRoutedScale = 3.16f;
  static constexpr float kClamp = 16.f;     // squared ReLU of kClamp * tanh(x / kClamp)
};

}  // namespace q27
