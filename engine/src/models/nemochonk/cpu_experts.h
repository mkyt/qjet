// Routed experts on the CPU: those in host memory, while the GPU computes the ones in VRAM (experts.cc). MXFP4 matrices
// in the device's layout (mx.h), int8 block activations, the GPU's results bit for bit (expert_math.h). AVX2 and FMA,
// AVX-VNNI where the CPU has it.
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace q27::nc {

// One expert and the activation rows it is applied to.
struct CpuJob {
  const uint8_t* up = nullptr;    // its matrices (4096 x 768, then 768 x 4096)
  const uint8_t* down = nullptr;
  int n = 0;
  const int8_t* const* q = nullptr;   // [n] activation codes [768] ..
  const uint8_t* const* e = nullptr;  // .. and scales [24]
  float* const* out = nullptr;        // [n] results [768]
};

class CpuExperts {
 public:
  static bool supported();  // (AVX2 and FMA)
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

// Rows [16 t0, 16 t1) of a . w^T for one activation row, w [N][K] MXFP4 -> out[0 ..) (tests).
void cpu_mx_rows(const uint8_t* w, int K, int t0, int t1, const int8_t* q, const uint8_t* e, float* out);

}  // namespace q27::nc
