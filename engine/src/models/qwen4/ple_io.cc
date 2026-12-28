#include "ple_io.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#include "check.h"
#include "common.h"
#include "qwen4.h"

namespace q27 {

using M = Qwen4_35B_A3B;

namespace {

void* host_mapped(size_t bytes, void** dev) {
  void* p = nullptr;
  Q27_CUDA(cudaHostAlloc(&p, bytes, cudaHostAllocMapped | cudaHostAllocPortable));
  Q27_CUDA(cudaHostGetDevicePointer(dev, p, 0));
  return p;
}

constexpr int kPfRows = 4096;  // rows read ahead at a time
constexpr int kMapRows = 1024;  // the most rows of a request copied from the mapped table

int env_int(const char* name, int dflt) {
  const char* e = getenv(name);
  return e && *e ? atoi(e) : dflt;
}

}  // namespace

PleIo::PleIo(const std::string& path, int64_t offset, int64_t n_rows, int row_bytes, int max_rows,
             const qw4::PleIds& ids)
    : pid_(ids), row_bytes_(row_bytes) {
  reader_ = std::make_unique<RowReader>(path, offset, n_rows, row_bytes, 32);
  void* d = nullptr;
  stage_ = static_cast<uint8_t*>(host_mapped(size_t(max_rows) * row_bytes, &d));
  stage_d_ = static_cast<uint8_t*>(d);
  rows_ = static_cast<int32_t*>(host_mapped(size_t(max_rows) * 4, &d));
  rows_d_ = static_cast<int32_t*>(d);
  ctl_ = static_cast<unsigned*>(host_mapped(256, &d));
  ctl_d_ = static_cast<unsigned*>(d);
  memset(ctl_, 0, 256);
  host_bytes_ = size_t(max_rows) * (size_t(row_bytes) + 4) + 256;
  // QWEN4_PLE_CACHE_ROWS: the row cache's slots (rounded down to a power of 2; 0: none)
  const int64_t want = env_int("QWEN4_PLE_CACHE_ROWS", 1 << 20);
  if (want > 0) {
    while ((int64_t(2) << cache_bits_) <= want && cache_bits_ < 26) cache_bits_++;
    const size_t slots = size_t(1) << cache_bits_;
    tags_.assign(slots, -1);
    cache_.resize(slots * size_t(row_bytes));
    host_bytes_ += slots * (size_t(row_bytes) + 4);
  }
  heads_ = M::kPleHeads;
  lookahead_ = int64_t(max_rows) * 2;  // (two chunks of a prompt ahead of the requests)
  if (!tags_.empty()) {
    ring_.resize(size_t(lookahead_ + kPfRows) * size_t(row_bytes));
    ring_ids_.assign(size_t(lookahead_ + kPfRows), -1);
    host_bytes_ += ring_ids_.size() * (size_t(row_bytes) + 4);
  }
  // QWEN4_PLE_WARM_FREE_GIB: the table goes to the file cache in the background while this much RAM stays free (-1: never)
  if (const int keep = env_int("QWEN4_PLE_WARM_FREE_GIB", 4); keep >= 0) reader_->warm(int64_t(keep) << 30);
  thread_ = std::thread([this] { serve(); });
}

PleIo::~PleIo() {
  quit_ = true;
  if (thread_.joinable()) thread_.join();
  if (qjet_env("QJET_ROW_READ_STATS"))
    fprintf(stderr, "[qwen4] n-gram row cache: %llu hits, %llu misses, %llu rows read ahead\n",
            (unsigned long long)hits_, (unsigned long long)misses_, (unsigned long long)prefetched_);
  cudaFreeHost(stage_);
  cudaFreeHost(rows_);
  cudaFreeHost(ctl_);
}

std::string PleIo::describe() const {
  char buf[200];
  const std::string how = reader_->aio()              ? std::string("kernel AIO")
                          : *reader_->async_api()     ? std::string(reader_->async_api()) + " and " +
                                                         std::to_string(reader_->threads()) + " threads"
                                                      : std::to_string(reader_->threads()) + " threads";
  snprintf(buf, sizeof buf, "%s, %s, a row cache of %zu rows", reader_->direct() ? "direct I/O" : "buffered",
           how.c_str(), tags_.size());
  return buf;
}

void PleIo::hint(const int32_t* ids, int n, const int32_t* prev, bool independent) {
  if (tags_.empty()) return;
  // Synthetic image ids (>= kVocab) map to kImagePad, as in upload_ids() (and no overflow in the products below).
  auto sanitize = [](int32_t id) { return id < 0 || id >= M::kVocab ? M::kImagePad : id; };
  auto before = [&](int32_t id) { return id < 0 ? M::kPleEos : sanitize(id); };
  std::vector<int32_t> v;
  if (independent) {
    v.reserve(size_t(n) * 3);
    for (int t = 0; t < n; t++) v.insert(v.end(), {before(prev[2 * t]), before(prev[2 * t + 1]), sanitize(ids[t])});
  } else {
    v.reserve(size_t(n) + 2);
    v.push_back(before(prev[0])), v.push_back(before(prev[1]));
    for (int t = 0; t < n; t++) v.push_back(sanitize(ids[t]));
  }
  std::lock_guard<std::mutex> g(hint_mu_);
  // The rest of the prompt already hinted (prefill in slices): its rows in the ring stay.
  size_t keep = 0;
  if (!independent && !hint_ind_ && consumed_ % heads_ == 0 && consumed_ <= pf_at_) {
    const size_t at = size_t(consumed_ / heads_), ahead = (pf_at_ + heads_ - 1) / heads_ - at;
    const size_t m = ahead + 2;  // (the tokens whose rows are in the ring, after their two previous ones)
    if (ahead > 0 && m <= v.size() && at + m <= hint_ids_.size() && std::equal(v.begin(), v.begin() + m, hint_ids_.begin() + at))
      keep = pf_at_ - size_t(consumed_);
  }
  ring_base_ += keep ? size_t(consumed_) : 0;
  hint_ids_ = std::move(v);
  hint_n_ = n, hint_ind_ = independent;
  pf_at_ = keep;
  consumed_ = 0;
}

// ple_rows_kernel's rows of hinted token t (the same arithmetic).
void PleIo::token_rows(int t, int32_t* rows) const {
  const int32_t* p = hint_ids_.data() + (hint_ind_ ? size_t(t) * 3 : size_t(t));
  const int64_t eos = M::kPleEos, c0 = p[2];
  int64_t c1 = p[1], c2 = p[0];
  bool cut = c1 == eos;
  cut = cut || c2 == eos;
  c2 = cut ? eos : c2;
  const int64_t v2 = (c0 * pid_.mult[0]) ^ (c1 * pid_.mult[1]);
  const int64_t v3 = v2 ^ (c2 * pid_.mult[2]);
  for (int h = 0; h < M::kPleHeads; h++) {
    const int64_t v = h < M::kPleHeadsPerNgram ? v2 : v3;
    rows[h] = int32_t(v % pid_.vocab[h] + pid_.offset[h]);
  }
}

inline uint32_t slot_of(int32_t id, int bits) {
  return bits ? (uint32_t(id) * 2654435761u) >> (32 - bits) : 0;
}

bool PleIo::lookup(int32_t id, uint8_t* dst) const {
  if (tags_.empty()) return false;
  const uint32_t s = slot_of(id, cache_bits_);
  if (tags_[s] != id) return false;
  memcpy(dst, cache_.data() + size_t(s) * row_bytes_, size_t(row_bytes_));
  return true;
}

// The cache lines of the lookups to come (a chunk's rows are at random places of the tags and the rows: without it
// each waits for memory twice, 24 ms for the 65,536 rows of a 4,096-token chunk).
void PleIo::fetch_ahead(const int32_t* ids, int i, int n) const {
#if defined(__x86_64__) || defined(_M_X64)
  if (tags_.empty()) return;
  constexpr int kTag = 48, kRow = 24;
  if (i + kTag < n) _mm_prefetch(reinterpret_cast<const char*>(&tags_[slot_of(ids[i + kTag], cache_bits_)]), _MM_HINT_T0);
  if (i + kRow < n) {
    const uint8_t* r = cache_.data() + size_t(slot_of(ids[i + kRow], cache_bits_)) * row_bytes_;
    _mm_prefetch(reinterpret_cast<const char*>(r), _MM_HINT_T0);
    _mm_prefetch(reinterpret_cast<const char*>(r + row_bytes_ - 1), _MM_HINT_T0);
  }
#else
  (void)ids, (void)i, (void)n;
#endif
}

void PleIo::insert(int32_t id, const uint8_t* row) {
  if (tags_.empty()) return;
  const uint32_t s = slot_of(id, cache_bits_);
  tags_[s] = id;
  memcpy(cache_.data() + size_t(s) * row_bytes_, row, size_t(row_bytes_));
}

// A failed read of the table file (after the reader's retries) ends the process: no exception may leave this
// thread, and the server's engine process is restarted with the error logged.
void PleIo::read_or_die(const int32_t* ids, int n, uint8_t* out) {
  std::string err;
  if (!reader_->read(ids, n, out, err)) {
    fprintf(stderr, "[qwen4] fatal: %s\n", err.c_str());
    fflush(stderr);
    std::abort();
  }
}

void PleIo::answer(int n) {
  miss_ids_.clear();
  miss_at_.clear();
  size_t at, ahead;  // the request's rows in the ring: from at, ahead of them
  {
    std::lock_guard<std::mutex> g(hint_mu_);
    at = ring_base_ + size_t(consumed_);
    ahead = pf_at_ > consumed_ ? pf_at_ - size_t(consumed_) : 0;
  }
  // A step's rows, the table being in the file cache: copied from there (without the row cache, whose lookups cost as much).
  const bool mapped = ahead == 0 && n <= kMapRows && reader_->read_mapped(rows_, n, stage_);
  if (mapped) misses_ += uint64_t(n);
  for (int i = 0; i < n && !mapped; i++) {
    const int32_t id = rows_[i];
    uint8_t* dst = stage_ + size_t(i) * row_bytes_;
    if (size_t(i) < ahead) {
      const size_t r = (at + size_t(i)) % ring_ids_.size();
      if (ring_ids_[r] == id) {
        memcpy(dst, ring_.data() + r * row_bytes_, size_t(row_bytes_));
        hits_++;
        continue;
      }
    }
    fetch_ahead(rows_, i, n);
    if (id >= 0 && lookup(id, dst)) {
      hits_++;
    } else {
      miss_ids_.push_back(id);
      miss_at_.push_back(i);
    }
  }
  misses_ += miss_ids_.size();
  if (!miss_ids_.empty()) {
    const int m = int(miss_ids_.size());
    miss_rows_.resize(size_t(m) * row_bytes_);
    read_or_die(miss_ids_.data(), m, miss_rows_.data());
    for (int j = 0; j < m; j++) {
      const uint8_t* r = miss_rows_.data() + size_t(j) * row_bytes_;
      memcpy(stage_ + size_t(miss_at_[j]) * row_bytes_, r, size_t(row_bytes_));
      if (miss_ids_[j] >= 0) insert(miss_ids_[j], r);
    }
  }
  std::lock_guard<std::mutex> g(hint_mu_);
  consumed_ += uint64_t(n);
}

// The next hinted rows into the ring, until kPfRows of them had to be read (about 12 ms on WSL2: a request waits at
// most that long; fewer would not keep the SSD's queue deep).
void PleIo::prefetch() {
  std::unique_lock<std::mutex> g(hint_mu_);
  const size_t end = std::min(hint_rows(), size_t(consumed_ + uint64_t(lookahead_)));
  std::vector<std::pair<int32_t, size_t>> want;  // (row id, ring slot)
  int32_t rows[M::kPleHeads];
  if (pf_at_ < consumed_) pf_at_ = size_t(consumed_ + heads_ - 1) / heads_ * heads_;  // (requested before it was read)
  // (whole tokens: requests, and so consumed_ and pf_at_, are multiples of heads_)
  while (pf_at_ < end && want.size() + heads_ <= size_t(kPfRows)) {
    token_rows(int(pf_at_ / heads_), rows);
    for (int h = 0; h < heads_; h++, pf_at_++) {
      const size_t r = (ring_base_ + pf_at_) % ring_ids_.size();
      ring_ids_[r] = rows[h];
      if (!lookup(rows[h], ring_.data() + r * row_bytes_)) want.emplace_back(rows[h], r);
    }
  }
  g.unlock();  // (only this thread writes the ring; a hint meanwhile only renumbers its rows)
  if (want.empty()) return;
  std::sort(want.begin(), want.end());
  std::vector<int32_t> ids;
  for (const auto& w : want)
    if (ids.empty() || ids.back() != w.first) ids.push_back(w.first);
  miss_rows_.resize(ids.size() * size_t(row_bytes_));
  read_or_die(ids.data(), int(ids.size()), miss_rows_.data());
  size_t j = 0;
  for (const auto& w : want) {
    while (ids[j] != w.first) j++;
    memcpy(ring_.data() + w.second * row_bytes_, miss_rows_.data() + j * row_bytes_, size_t(row_bytes_));
  }
  for (j = 0; j < ids.size(); j++) insert(ids[j], miss_rows_.data() + j * row_bytes_);
  prefetched_ += ids.size();
}

// Spins while requests keep coming (a decode step asks every few ms; waking a sleeping thread would add to each) and
// sleeps after 50 ms without one or any rows to read ahead.
void PleIo::serve() {
  volatile unsigned* ctl = ctl_;
  unsigned last = 0;
  auto hot = std::chrono::steady_clock::now();
  while (!quit_.load(std::memory_order_relaxed)) {
    const unsigned q = ctl[0];
    if (q != last) {
      std::atomic_thread_fence(std::memory_order_acquire);
      answer(int(ctl[1]));
      std::atomic_thread_fence(std::memory_order_release);
      ctl[32] = q;
      last = q;
      hot = std::chrono::steady_clock::now();
      continue;
    }
    bool ahead = false;
    if (!tags_.empty()) {
      std::lock_guard<std::mutex> g(hint_mu_);
      ahead = std::max<uint64_t>(pf_at_, consumed_) < std::min<uint64_t>(hint_rows(), consumed_ + uint64_t(lookahead_));
    }
    if (ahead) {
      prefetch();
      hot = std::chrono::steady_clock::now();
    } else if (std::chrono::steady_clock::now() - hot < std::chrono::milliseconds(50)) {
#if defined(__x86_64__) || defined(_M_X64)
      _mm_pause();
#endif
    } else {
      std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
  }
}

}  // namespace q27
