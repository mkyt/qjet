#pragma once

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdint>

#include "parallel.h"

namespace q27::qw4 {

constexpr int kLoadThreads = 8;  // of parallel()

inline float bf16_float(uint16_t v) {
  const uint32_t b = uint32_t(v) << 16;
  float f;
  std::memcpy(&f, &b, 4);
  return f;
}

// n (a multiple of 32) values as ggml's Q8_0 blocks (quantize_row_q8_0_ref).
inline void q8_0_row(const float* x, int64_t n, uint8_t* out) {
  for (int64_t b = 0; b < n / 32; b++, x += 32, out += 34) {
    float am = 0.f;
    for (int j = 0; j < 32; j++) am = std::max(am, std::fabs(x[j]));
    const float d = am / 127.f, id = d != 0.f ? 1.f / d : 0.f;
    const __half h = __float2half(d);
    std::memcpy(out, &h, 2);
    for (int j = 0; j < 32; j++) out[2 + j] = uint8_t(int8_t(std::round(x[j] * id)));
  }
}

}  // namespace q27::qw4
