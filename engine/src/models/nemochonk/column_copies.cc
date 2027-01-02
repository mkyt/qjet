#include "column_copies.h"

#include <algorithm>
#include <new>
#ifdef __linux__
#include <sys/mman.h>
#endif

#include "cpu_gguf.h"
#include "nemochonk.h"

namespace q27::nc {

namespace {
using M = NemoChonk95B;
constexpr int kPieces = M::kLatent / kGgColRows;
constexpr std::align_val_t kAlign{size_t(2) << 20};
}  // namespace

size_t ColumnCopies::bytes_of(GgType t) { return size_t(gg_columns_bytes(t, M::kExpertInter)) * kPieces; }

void ColumnCopies::make(const Source& s, uint8_t* to) {
  for (int p = 0; p < kPieces; p++) gg_to_columns(s.type, s.down, M::kExpertInter, p, to + p * gg_columns_bytes(s.type, M::kExpertInter));
}

ColumnCopies::ColumnCopies(size_t experts, size_t slots, size_t slot, const std::vector<Source>& first, int threads)
    : at_(new std::atomic<const uint8_t*>[experts]) {
  for (size_t i = 0; i < experts; i++) at_[i].store(nullptr, std::memory_order_relaxed);
  slot = (slot + 4095) / 4096 * 4096;
  mem_ = static_cast<uint8_t*>(::operator new(slots * slot, kAlign));
#ifdef __linux__
  madvise(mem_, slots * slot, MADV_HUGEPAGE);
#endif
  const size_t n = std::min(slots, first.size());
  for (size_t i = slots; i-- > n;) free_.push_back(mem_ + i * slot);
  std::atomic<size_t> next{0};
  auto work = [&] {
    for (size_t i; (i = next.fetch_add(1)) < n;) {
      make(first[i], mem_ + i * slot);
      at_[size_t(first[i].expert)].store(mem_ + i * slot, std::memory_order_release);
    }
  };
  std::vector<std::thread> pool;
  for (int t = 1; t < threads; t++) pool.emplace_back(work);
  work();
  for (auto& t : pool) t.join();
  thread_ = std::thread([this] { loop(); });
}

ColumnCopies::~ColumnCopies() {
  {
    std::lock_guard<std::mutex> g(mu_);
    stop_ = true;
  }
  cv_.notify_all();
  thread_.join();
  ::operator delete(mem_, kAlign);
}

void ColumnCopies::add(const Source& s) {
  if (!bytes_of(s.type)) return;
  {
    std::lock_guard<std::mutex> g(mu_);
    queue_.push_back(s);
  }
  cv_.notify_one();
}

void ColumnCopies::drop(int expert) {
  std::lock_guard<std::mutex> g(mu_);
  if (const uint8_t* p = at_[size_t(expert)].exchange(nullptr)) free_.push_back(const_cast<uint8_t*>(p));
  queue_.erase(std::remove_if(queue_.begin(), queue_.end(), [&](const Source& s) { return s.expert == expert; }), queue_.end());
  if (making_ == expert) making_ = -1;  // (its source may be written over while it is read: the copy is thrown away)
}

void ColumnCopies::loop() {
  std::unique_lock<std::mutex> g(mu_);
  for (;;) {
    cv_.wait(g, [&] { return stop_ || !queue_.empty(); });
    if (stop_) return;
    const Source s = queue_.front();
    queue_.pop_front();
    if (free_.empty()) continue;
    uint8_t* to = free_.back();
    free_.pop_back();
    making_ = s.expert;
    g.unlock();
    make(s, to);
    g.lock();
    if (making_ == s.expert) at_[size_t(s.expert)].store(to, std::memory_order_release);
    else free_.push_back(to);
    making_ = -1;
  }
}

}  // namespace q27::nc
