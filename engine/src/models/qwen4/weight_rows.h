#pragma once

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

namespace q27::qw4 {

constexpr int kThreads = 8;

// fn(i) for i = 0 .. n - 1 on up to kThreads threads (the first exception is rethrown).
template <class F>
void parallel(int64_t n, F fn) {
  const int nt = int(std::min<int64_t>(n, kThreads));
  if (nt <= 1) {
    for (int64_t i = 0; i < n; i++) fn(i);
    return;
  }
  std::vector<std::thread> th;
  std::exception_ptr err;
  std::mutex mu;
  for (int t = 0; t < nt; t++)
    th.emplace_back([&, t] {
      try {
        for (int64_t i = t; i < n; i += nt) fn(i);
      } catch (...) {
        std::lock_guard<std::mutex> g(mu);
        err = std::current_exception();
      }
    });
  for (auto& x : th) x.join();
  if (err) std::rethrow_exception(err);
}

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
