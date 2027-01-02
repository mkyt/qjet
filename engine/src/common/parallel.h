// A loop over threads, for host work at load time (reading, unpacking, preprocessing).
#pragma once

#include <atomic>
#include <cstdint>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

namespace q27 {

// fn(i) for i = 0 .. n - 1 on up to `threads` threads, this one included; each takes the next i. The first exception
// ends the loop and is rethrown.
template <class F>
void parallel(int64_t n, int threads, F fn) {
  std::atomic<int64_t> next{0};
  std::atomic<bool> bad{false};
  std::exception_ptr err;
  std::mutex mu;
  auto work = [&] {
    try {
      for (int64_t i; !bad && (i = next++) < n;) fn(i);
    } catch (...) {
      std::lock_guard<std::mutex> g(mu);
      if (!bad.exchange(true)) err = std::current_exception();
    }
  };
  std::vector<std::thread> pool;
  for (int t = 1; t < threads && t < n; t++) pool.emplace_back(work);
  work();
  for (auto& t : pool) t.join();
  if (err) std::rethrow_exception(err);
}

}  // namespace q27
