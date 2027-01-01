// The dimensions src/drafter is built with for NemoChonk Nano 95B A7B.
#pragma once

#include "nemochonk.h"
#include "spec.h"

namespace q27::dims {
constexpr int kVocab = NemoChonk95B::kVocab;
}  // namespace q27::dims

namespace q27::ddims {
// NemoChonk Nano's DFlash2 (tlwu/NemoChonk-Nano-95B-A7B-DFlash2): BF16 in the checkpoint, blocks of 16 (anchor + 15),
// block-causal. Its context is not the outputs of layers but what the mixers of blocks 3, 12, 22 and 32 and the output
// matrix read: the normed rows (tap_mode readout; the config counts a block's mixer and feed-forward as two layers, the
// dense ones apart: 5, 21, 39, 57, 72).
constexpr int kHidden = NemoChonk95B::kHidden;
constexpr int kHeads = 16;
constexpr int kKvHeads = 2;
constexpr int kHeadDim = 128;
constexpr int kInter = 6144;
constexpr int kLayers = 5;
constexpr int kBlock = 16;
constexpr int kDraft = kBlock - 1;
constexpr int kWindow = 2048;
constexpr int kRingPad = 16;
constexpr int kGroups = kHidden / 16;
constexpr int kTaps = 2;
constexpr int kCoef = 2 * kTaps * kGroups;
constexpr int kSelK = 16;  // (the checkpoint's 32: no more is accepted than with 16)
constexpr int kSelRank = 256;
constexpr int kMaskId = 999;
constexpr int kCtxFeatures = 5;
constexpr int kCtxLayers[kCtxFeatures] = {5, 21, 39, 57, 72};
constexpr int kTapBlocks[kCtxFeatures - 1] = {3, 12, 22, 32};
constexpr int kQkv = (kHeads + 2 * kKvHeads) * kHeadDim;
constexpr int kMaxK = kCtxFeatures * kHidden;
constexpr float kRopeTheta = 1e4f;
constexpr float kEps = 1e-6f;
constexpr const char* kBasisEnv = "";  // (the candidates come from sift.h)
constexpr const char* kVocabEnv = "";
constexpr float kBestFirstScale = 1.f;
constexpr bool kSchedule = false;
constexpr int kBfRows = kTreeMax;
constexpr bool kCausal = true;
constexpr float kWalkMinP = 0.05f;
}  // namespace q27::ddims
