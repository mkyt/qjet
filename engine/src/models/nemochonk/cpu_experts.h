// Routed experts on the CPU: those in host memory, while the GPU computes the ones in VRAM (experts.cc). MXFP4 matrices,
// the first in the device's layout and the second by columns (mx.h), int8 block activations; or GGUF block types, both
// matrices in the device's layout (common/gguf.cu), q8_1 activations (cpu_gguf.cc). The GPU's results bit for bit
// (expert_math.h). AVX2 and FMA, AVX-VNNI where the CPU has it.
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "kernels.h"

namespace q27::nc {

// An expert's matrices: MXFP4, or a GGUF block type each.
struct ExpertKind {
  bool gg = false;
  GgType up = GgType::kQ8_0, down = GgType::kQ8_0;
  bool operator==(const ExpertKind& o) const { return gg == o.gg && (!gg || (up == o.up && down == o.down)); }
};

// One expert and the activation rows it is applied to.
struct CpuJob {
  ExpertKind kind;
  const uint8_t* up = nullptr;    // its matrices (4096 x 768 in tiles, then 768 x 4096 by columns)
  const uint8_t* down = nullptr;
  const uint8_t* cols = nullptr;      // (GGUF, or null) the second one by columns (column_copies.h)
  int n = 0;
  const int8_t* const* q = nullptr;   // [n] activation codes [768] ..
  const uint8_t* const* e = nullptr;  // .. and scales [24]: exponents, or
  const float* const* d = nullptr;    // (GGUF) factors
  float* const* out = nullptr;        // [n] results [768]
};

class CpuExperts {
 public:
  static bool supported();  // (AVX2 and FMA)
  static bool supported(const ExpertKind& k);
  explicit CpuExperts(int threads);
  ~CpuExperts();
  int threads() const { return int(pool_.size()) + 1; }
  // All the jobs on the caller and the pool.
  void run(const CpuJob* jobs, int n);
  // The threads spin between runs while active, and sleep otherwise.
  void active(bool on);

 private:
  struct Work;
  void loop();
  void help(Work& w);
  std::vector<std::thread> pool_;
  std::atomic<uint64_t> epoch_{0};
  std::atomic<int> busy_{0};
  std::atomic<bool> stop_{false}, active_{false};
  Work* work_ = nullptr;
  std::mutex mu_;
  std::condition_variable cv_;
};

}  // namespace q27::nc
