// The dimensions src/drafter is built with for Qwen3.8-27B: its DFlash2 (incoai/Qwen3.8-27B-DFlash2) and, where they
// differ, those of DSpine (draft.h).
#pragma once

#include "qwen38_27b.h"
#include "spec.h"

namespace q27::ddims {
constexpr int kHidden = 5120;
constexpr int kHeads = 32;
constexpr int kKvHeads = 8;
constexpr int kHeadDim = 128;
constexpr int kInter = 17408;
constexpr int kLayers = 5;
constexpr int kBlock = 8;          // anchor + 7 drafted tokens
constexpr int kDraft = kBlock - 1;
constexpr int kWindow = 2048;      // sliding window (window_left = 2047) and the context ring
// The context ring has kRingPad slots past the window: a step launched ahead and dropped (spec_flush) has
// written up to a block of rows past the position, which must not land on the slots of positions still in
// the window (position p is slot p % (window + kRingPad)).
constexpr int kRingPad = 16;
constexpr int kGroups = 320;       // conv groups of 16 channels
constexpr int kTaps = 2;
constexpr int kCoef = 2 * kTaps * kGroups;  // kernel_projection outputs: [side][tap][group]
constexpr int kSelK = 16;          // candidates per position
constexpr int kSelRank = 256;
constexpr int kMaskId = 248070;
constexpr int kCtxFeatures = 5;
constexpr int kCtxLayers[kCtxFeatures] = {5, 19, 33, 47, 61};  // target layers whose output is the context
constexpr int kQkv = (kHeads + 2 * kKvHeads) * kHeadDim;      // 6144
constexpr int kMaxK = kCtxFeatures * kHidden;                 // widest GEMM input (fc)
constexpr float kRopeTheta = 1e7f;
constexpr float kEps = 1e-6f;
constexpr const char* kVocabEnv = "Q27_DRAFT_VOCAB";  // the file of token ids it drafts from
constexpr float kBestFirstScale = 1.f;  // the best-first tree's scores: softmax(scale * score)
constexpr bool kSchedule = true;  // a tree's GDN schedule
constexpr int kBfRows = kBestFirstMax;  // its rows at most
constexpr bool kCausal = false;     // a block row sees the whole block
constexpr float kWalkMinP = 0.f;     // a sampled walk leaves out candidates below this share of the likeliest's
}  // namespace q27::ddims
