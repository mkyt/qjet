// The arithmetic of the routed experts, the same on the GPU (mx.cu, ops.cu) and the CPU (cpu_experts.cc): MXFP4 weights
// are integers (twice the E2M1 value) under a power-of-two scale, activations int8 blocks of 32 under a power-of-two
// scale. A block's product is an integer; the blocks' products are added in fp32 in order, and the activation function
// is made of correctly rounded operations. So a result has the same bits wherever an expert is computed.
#pragma once

namespace q27::nc {

// tanh by the rational approximation of Eigen's ptanh (fp32: within a few units in the last place), for 0 <= x, at most
// kTanhMax: x P(x^2) / Q(x^2), the highest coefficients first.
constexpr float kTanhMax = 7.90531110763549805f;
#define NC_TANH_P -2.76076847742355e-16f, 2.00018790482477e-13f, -8.60467152213735e-11f, 5.12229709037114e-08f, 1.48572235717979e-05f, 6.37261928875436e-04f, 4.89352455891786e-03f
#define NC_TANH_Q 1.19825839466702e-06f, 1.18534705686654e-04f, 2.26843463243900e-03f, 4.89352518554385e-03f

}  // namespace q27::nc
