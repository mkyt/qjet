// The second matrices of the experts in host memory once more, by columns (cpu_gguf.h), for the CPU: a step then reads and
// multiplies only the columns its activations need. Of GGUF types only (MXFP4 ones are stored like that, mx.h). They take
// 1.7 to 1.8 MB an expert of ordinary memory, as many as there is room for. An expert without one gives the same results,
// more slowly. When experts change places (expert_tier.h) a thread makes the copies of those that came.
#pragma once

#include <atomic>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "cpu_experts.h"

namespace q27::nc {

class ColumnCopies {
 public:
  struct Source {
    int expert = 0;
    GgType type = GgType::kQ8_0;
    const uint8_t* down = nullptr;
  };
  static size_t bytes_of(GgType t);  // a copy's
  // For `experts` experts, `slots` copies of at most `slot` bytes, those of `first` made here on `threads` threads.
  ColumnCopies(size_t experts, size_t slots, size_t slot, const std::vector<Source>& first, int threads);
  ~ColumnCopies();
  ColumnCopies(const ColumnCopies&) = delete;
  ColumnCopies& operator=(const ColumnCopies&) = delete;
  // The expert's copy, or null. It stays until drop().
  const uint8_t* at(size_t expert) const { return at_[expert].load(std::memory_order_acquire); }
  void add(const Source& s);  // an expert that came to host memory (no copy when no slot is free)
  void drop(int expert);      // .. that left it

 private:
  static void make(const Source& s, uint8_t* to);
  void loop();
  std::unique_ptr<std::atomic<const uint8_t*>[]> at_;
  uint8_t* mem_ = nullptr;
  std::mutex mu_;  // what follows
  std::condition_variable cv_;
  std::vector<uint8_t*> free_;
  std::deque<Source> queue_;
  int making_ = -1;  // the expert whose copy is being made (-1: none, or it left meanwhile)
  bool stop_ = false;
  std::thread thread_;
};

}  // namespace q27::nc
