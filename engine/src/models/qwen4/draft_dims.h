// The dimensions src/drafter is built with for Qwen4-35B-A3B.
#pragma once

#include "qwen4.h"
#include "spec.h"

namespace q27::dims {
constexpr int kVocab = Qwen4_35B_A3B::kVocab;
}  // namespace q27::dims

namespace q27::ddims {
// Qwen4's DFlash2 (RadixArk/Qwen4-35B-A3B-Dflash2): blocks of 8 (anchor + 7), block-causal. Its context is the inputs of
// the attention of the layers after kTargetLayers (dflash.cc projects it and takes the candidates and the walk itself:
// Draft::backbone is what it runs of src/drafter).
using DF = Qwen4DFlash2;
constexpr int kHidden = DF::kHidden;
constexpr int kHeads = DF::kHeads;
constexpr int kKvHeads = DF::kKvHeads;
constexpr int kHeadDim = DF::kHeadDim;
constexpr int kInter = DF::kInter;
constexpr int kLayers = DF::kLayers;
constexpr int kBlock = DF::kBlock;
constexpr int kDraft = DF::kDraft;
constexpr int kWindow = DF::kWindow;
constexpr int kRingPad = DF::kRing - DF::kWindow;
constexpr int kGroups = kHidden / DF::kConvGroup;
constexpr int kTaps = 2;
constexpr int kCoef = DF::kCoef;
constexpr int kSelK = DF::kSelK;
constexpr int kSelRank = DF::kSelRank;
constexpr int kMaskId = DF::kMaskId;
constexpr int kCtxFeatures = DF::kTargets;
constexpr int kCtxLayers[kCtxFeatures] = {DF::kTargetLayers[0], DF::kTargetLayers[1], DF::kTargetLayers[2],
                                          DF::kTargetLayers[3], DF::kTargetLayers[4]};
constexpr int kQkv = DF::kQkv;
constexpr int kMaxK = kCtxFeatures * kHidden;
constexpr float kRopeTheta = DF::kRopeTheta;
constexpr float kEps = DF::kEps;
constexpr const char* kBasisEnv = "";  // (the candidates come from the target's head)
constexpr const char* kVocabEnv = "";
constexpr float kBestFirstScale = 1.f;
constexpr bool kSchedule = false;
constexpr int kBfRows = kTreeMax;
constexpr bool kCausal = true;
constexpr float kWalkMinP = 0.f;
}  // namespace q27::ddims
