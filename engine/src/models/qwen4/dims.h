// Row widths of Qwen4's matrices and buffers, from qwen4.h's dimensions.
#pragma once

#include "qwen4.h"

namespace q27 {

using M = Qwen4_35B_A3B;
constexpr int kD = M::kHidden;
constexpr int kHD = M::kHc * M::kHidden;
constexpr int kQkvz = M::kConvDim + M::kVHeads * M::kVDim;  // 12288: qkv | z
constexpr int kGdnIn = kQkvz + 2 * M::kVHeads;                 // 12352: qkv | z | beta | alpha (one GEMM)
constexpr int kQg = 2 * M::kHeads * M::kHeadDim;               // 8192: q | gate per head
constexpr int kKv = M::kKvHeads * M::kHeadDim;                 // 512
constexpr int kQkv = kQg + 2 * kKv;                            // 9216: q | gate, k, v (one GEMM)
constexpr int kRouter = M::kExperts + 1;                       // 257: the router | the shared expert's gate
constexpr int kRouterPad = 264;                                 // (rows a multiple of 8 for gemm_bf16)
constexpr int kTcRows = 16;  // prefill rows above which the PLE projections and the router run on tensor cores

}  // namespace q27
