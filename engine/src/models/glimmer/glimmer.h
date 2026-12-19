// Muse Glimmer 1.5 30B (model_type muse_glimmer): the model type, its dimensions as the template argument of the
// shared kernels. See reference/glimmer/model.py for the computation.
#pragma once

#include <cstdint>

#include "common.h"

namespace q27 {

// Muse Glimmer 1.5 30B (text). The loader checks config.json against these values.
struct Glimmer30B {
  static constexpr int kHidden = 6656;
  static constexpr int kVocab = 202048;
  static constexpr int kLayers = 52;
  static constexpr int kInter = 19968;     // MLP intermediate
  static constexpr int kHeads = 32;        // attention query heads
  static constexpr int kKvHeads = 2;
  static constexpr int kHeadDim = 128;
  static constexpr int kGqa = kHeads / kKvHeads;  // 16
  static constexpr int kQkvg = (2 * kHeads + 2 * kKvHeads) * kHeadDim;  // 8704: q | k | v | gate
  static constexpr int kWindow = 2048;     // a sliding layer's query at position p sees keys p - 2047 .. p
  static constexpr float kRopeTheta = 5e5f;  // (the sliding layers; neox over the whole head)
  static constexpr float kEps = 1e-5f;     // input / pre-feedforward / q / k / embedding / final norms
  static constexpr float kPostEps = 1e-8f; // post-attention / post-feedforward norms
  static constexpr float kQkScale = 3.87f; // q *= qk_scale_factor after its norm (the softmax scale is 1 / sqrt(128))
  static constexpr float kSoftcap = 20.f;  // logits = tanh(z / 20) * 20
  static constexpr int kGlobalEvery = 4;   // layer i is global (NoPE, full context) when i % 4 == 3
  static constexpr bool is_global(int layer) { return layer % kGlobalEvery == kGlobalEvery - 1; }
  static constexpr int kGlobalLayers = kLayers / kGlobalEvery;    // 13
  static constexpr int kSwaLayers = kLayers - kGlobalLayers;      // 39
  static constexpr int32_t kBos = 200000;
  static constexpr int32_t kEos[2] = {200001, 200008};  // generation_config.json: <|end_of_text|>, <|eot|>
  static constexpr int32_t kPad = 200018;
  static constexpr int32_t kImage = 200092;  // image_token_id
  static constexpr int32_t kVideo = 200091;  // video_token_id
  static constexpr int32_t kMask = 201818;   // the DFlash 2 drafter's mask token
};

// The DFlash 2 drafter of Muse Glimmer 1.5 30B (meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant; the loader checks
// its config.json against these).
struct GlimmerDFlash2 {
  static constexpr int kHidden = 6656;     // = the target's
  static constexpr int kLayers = 5;
  static constexpr int kHeads = 32;
  static constexpr int kKvHeads = 8;
  static constexpr int kHeadDim = 128;
  static constexpr int kInter = 19968;
  static constexpr int kBlock = 16;        // the anchor and 15 drafts
  static constexpr int kWindow = 2048;
  static constexpr int kTargets = 5;
  static constexpr int kTargetLayers[kTargets] = {1, 13, 25, 37, 49};  // their outputs (the residual after them)
  static constexpr float kRopeTheta = 5e5f;
  static constexpr float kEps = 1e-5f;
};

}  // namespace q27
