// The dimensions src/drafter is built with for Muse Glimmer 1.5 30B.
#pragma once

#include "glimmer.h"
#include "spec.h"

namespace q27::dims {
constexpr int kVocab = Glimmer30B::kVocab;
}  // namespace q27::dims

namespace q27::ddims {
// Muse Glimmer 1.5 30B's DFlash2 (meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant, glimmer.h GlimmerDFlash2):
// NVFP4 linear layers in the checkpoint, blocks of 16 (anchor + 15), the target's layers 1 / 13 / 25 / 37 / 49.
using GD = GlimmerDFlash2;
constexpr int kHidden = GD::kHidden;
constexpr int kHeads = GD::kHeads;
constexpr int kKvHeads = GD::kKvHeads;
constexpr int kHeadDim = GD::kHeadDim;
constexpr int kInter = GD::kInter;
constexpr int kLayers = GD::kLayers;
constexpr int kBlock = GD::kBlock;
constexpr int kDraft = kBlock - 1;
constexpr int kWindow = GD::kWindow;
constexpr int kRingPad = 16;
constexpr int kGroups = kHidden / 16;
constexpr int kTaps = 2;
constexpr int kCoef = 2 * kTaps * kGroups;
constexpr int kSelK = 16;
constexpr int kSelRank = 256;
constexpr int kMaskId = Glimmer30B::kMask;
constexpr int kCtxFeatures = GD::kTargets;
constexpr int kCtxLayers[kCtxFeatures] = {1, 13, 25, 37, 49};
constexpr int kQkv = (kHeads + 2 * kKvHeads) * kHeadDim;
constexpr int kMaxK = kCtxFeatures * kHidden;
constexpr float kRopeTheta = GD::kRopeTheta;
constexpr float kEps = GD::kEps;
constexpr const char* kBasisEnv = "GLIMMER_DRAFT_BASIS";  // the directions the candidates are ranked in (draft_head.cu)
constexpr const char* kVocabEnv = "GLIMMER_DRAFT_VOCAB";  // the file of token ids it drafts from (default: all)
// The best-first tree's scores softened, softmax(0.6 score): the selector's stated chances run high, so the nodes go to
// alternatives near the root more and to long paths less; +2% tokens a step offline (PU-22).
constexpr float kBestFirstScale = 0.6f;
constexpr bool kSchedule = false;  // (the target keeps no recurrent states: no schedule of a tree's branches)
constexpr int kBfRows = kTreeMax;  // (no GDN states to keep: any tree of the verify rows)
constexpr bool kCausal = false;     // a block row sees the whole block
constexpr float kWalkMinP = 0.f;     // a sampled walk leaves out candidates below this share of the likeliest's
}  // namespace q27::ddims
