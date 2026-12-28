#include "disk_cache.h"

#include <cuda_runtime.h>

#include <cstring>
#include <filesystem>
#include <utility>

#include "common.h"
#include "fs.h"
#include "memory.h"
#ifdef __linux__
#include <fcntl.h>
#include <unistd.h>
#endif

namespace q27 {

namespace {

namespace fs = std::filesystem;
constexpr char kMagic[8] = {'Q', 'J', 'E', 'T', 'P', 'C', '0', '1'};
constexpr int64_t kData = 4096;                  // the data's offset
constexpr size_t kStage = size_t(32) << 20;      // bytes of pages copied at a time
constexpr int64_t kFlush = int64_t(256) << 20;   // written before it is sent to the disk
constexpr int64_t kMaxIndex = int64_t(1) << 30;

struct DiskHead {
  char magic[8];
  uint64_t page_bytes, slot_bytes;
  int64_t index, index_bytes;
  uint64_t sum;  // of the index
};

uint64_t fnv(const std::string& s) {
  uint64_t h = 1469598103934665603ull;
  for (unsigned char c : s) h = (h ^ c) * 1099511628211ull;
  return h;
}

// 128 bits of a page's bytes (a multiple of 8), to tell equal pages.
std::pair<uint64_t, uint64_t> page_hash(const char* p, size_t n) {
  constexpr uint64_t k = 0x9e3779b97f4a7c15ull, m = 0xff51afd7ed558ccdull;
  uint64_t h[4] = {k, k ^ 1, k ^ 2, k ^ 3};
  size_t i = 0;
  for (; i + 32 <= n; i += 32)
    for (int j = 0; j < 4; j++) {
      uint64_t v;
      memcpy(&v, p + i + 8 * j, 8);
      h[j] = (h[j] ^ v) * m;
      h[j] ^= h[j] >> 32;
    }
  for (; i < n; i++) h[0] = (h[0] ^ uint8_t(p[i])) * m;
  auto mix = [](uint64_t x) { return x = (x ^ (x >> 33)) * 0xc4ceb9fe1a85ec53ull, x ^ (x >> 33); };
  return {mix(h[0]) + 3 * mix(h[1]) + 5 * mix(h[2]) + 7 * mix(h[3]), mix(h[0] ^ h[2] * k) ^ mix(h[1] + h[3] * m)};
}

template <class T>
void add(std::string& s, const T* p, size_t n) {
  const uint32_t k = uint32_t(n);
  s.append(reinterpret_cast<const char*>(&k), 4);
  s.append(reinterpret_cast<const char*>(p), n * sizeof(T));
}

template <class T>
bool take(const std::string& s, size_t& at, std::vector<T>& v) {
  uint32_t k = 0;
  if (s.size() - at < 4) return false;
  memcpy(&k, s.data() + at, 4), at += 4;
  if ((s.size() - at) / sizeof(T) < k) return false;
  v.resize(k);
  if (k) memcpy(v.data(), s.data() + at, k * sizeof(T));
  at += k * sizeof(T);
  return true;
}

double gib(int64_t b) { return double(b) / double(int64_t(1) << 30); }

}  // namespace

DiskCache::DiskCache(const std::string& path, double limit_gib, Io io)
    : path_(path), limit_(int64_t(limit_gib * double(int64_t(1) << 30))), io_(std::move(io)) {
  std::error_code ec;
  fs::remove(fs_path(path_ + ".tmp"), ec);  // (a save that was cut off)
  if (open()) log("prefix cache on disk: %d checkpoints in %s (%.2f GiB)", size(), path_.c_str(), gib(int64_t(fs::file_size(fs_path(path_), ec))));
}

DiskCache::~DiskCache() {
  if (stage_) cudaFreeHost(stage_);
}

bool DiskCache::open() {
  entries_.clear();
  broken_ = false;
  in_ = std::ifstream(fs_path(path_), std::ios::binary);
  if (!in_) return false;
  auto bad = [&](const char* why) {
    log("prefix cache on disk: %s is not used (%s)", path_.c_str(), why);
    entries_.clear();
    in_.close();
    return false;
  };
  std::error_code ec;
  const int64_t size = int64_t(fs::file_size(fs_path(path_), ec));
  DiskHead h{};
  if (ec || !in_.read(reinterpret_cast<char*>(&h), sizeof h) || memcmp(h.magic, kMagic, 8)) return bad("another format");
  if (h.page_bytes != io_.page_bytes || h.slot_bytes != io_.slot_bytes) return bad("another layout");
  if (h.index < kData || h.index_bytes < 0 || h.index_bytes > kMaxIndex || h.index + h.index_bytes != size)
    return bad("incomplete");
  std::string s(size_t(h.index_bytes), '\0');
  if (!in_.seekg(h.index) || !in_.read(s.data(), std::streamsize(s.size())) || fnv(s) != h.sum) return bad("a damaged index");
  for (size_t at = 0; at < s.size();) {
    DiskEntry e;
    std::vector<int64_t> slot;
    if (!take(s, at, e.ids) || !take(s, at, e.meta) || !take(s, at, slot) || !take(s, at, e.pages) || slot.size() != 1)
      return bad("a damaged index");
    e.slot = slot[0];
    auto inside = [&](int64_t o, size_t n) { return o >= kData && o + int64_t(n) <= h.index; };
    if (!inside(e.slot, io_.slot_bytes) ||
        !std::all_of(e.pages.begin(), e.pages.end(), [&](int64_t o) { return inside(o, io_.page_bytes); }))
      return bad("a damaged index");
    entries_.push_back(std::move(e));
  }
  return true;
}

bool DiskCache::stage() {
  if (stage_) return true;
  stage_pages_ = std::max<size_t>(1, kStage / io_.page_bytes);
  stage_ = static_cast<char*>(
      host_alloc_optional(stage_pages_ * io_.page_bytes, cudaHostAllocDefault, "the disk cache's staging buffer"));
  return stage_ != nullptr;
}

bool DiskCache::read(const DiskEntry& e, char* slot, const std::vector<int32_t>& pages) {
  if (!stage()) return false;
  const auto t0 = std::chrono::steady_clock::now();
  io_.sync();  // (a copy into the slot from its last use)
  in_.clear();
  bool ok = bool(in_.seekg(e.slot)) && bool(in_.read(slot, std::streamsize(io_.slot_bytes)));
  for (size_t i = 0; ok && i < pages.size();) {
    const size_t n = std::min(stage_pages_, pages.size() - i);
    for (size_t j = 0; ok && j < n;) {  // (the pages in a row in the file: one read)
      size_t k = 1;
      while (j + k < n && e.pages[i + j + k] == e.pages[i + j] + int64_t(k * io_.page_bytes)) k++;
      ok = bool(in_.seekg(e.pages[i + j])) && bool(in_.read(stage_ + j * io_.page_bytes, std::streamsize(k * io_.page_bytes)));
      j += k;
    }
    for (size_t j = 0; ok && j < n; j++) io_.page(pages[i + j], stage_ + j * io_.page_bytes, false);
    io_.sync();
    i += n;
  }
#ifdef __linux__
  if (const int fd = ::open(path_.c_str(), O_RDONLY | O_CLOEXEC); fd >= 0) {
    posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    ::close(fd);
  }
#endif
  const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  if (ok) log("prefix cache on disk: read %zu tokens in %.2f s", e.ids.size(), dt);
  else log("prefix cache on disk: cannot read %s", path_.c_str()), broken_ = true;
  return ok;
}

bool DiskCache::begin(double seconds) {
  if (!stage()) return false;
  if (broken_) entries_.clear();
  std::error_code ec;
  fs::create_directories(fs_path(path_).parent_path(), ec);
  next_.clear(), page_at_.clear(), moved_.clear(), by_hash_.clear(), full_ = false;
  out_ = std::ofstream(fs_path(path_ + ".tmp"), std::ios::binary | std::ios::trunc);
  // (the prompts are in it: for the owner only)
  fs::permissions(fs_path(path_ + ".tmp"), fs::perms::owner_read | fs::perms::owner_write, ec);
  const std::string zero(size_t(kData), '\0');
  out_.write(zero.data(), std::streamsize(zero.size()));
  off_ = kData, flushed_ = 0;
  deadline_ = std::chrono::steady_clock::now() +
              std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double>(seconds));
  return true;
}

bool DiskCache::room(size_t pages) const {
  return off_ + int64_t(io_.slot_bytes + pages * io_.page_bytes) <= limit_;
}

int64_t DiskCache::write(const char* p, size_t n) {
  out_.write(p, std::streamsize(n));
  const int64_t at = off_;
  off_ += int64_t(n);
  if (off_ - flushed_ >= kFlush) flush(false);
  return at;
}

int64_t DiskCache::write_page(const char* p) {
  const auto [it, fresh] = by_hash_.try_emplace(page_hash(p, io_.page_bytes), 0);
  if (fresh) it->second = write(p, io_.page_bytes);
  return it->second;
}

void DiskCache::flush(bool all) {
  out_.flush();
#ifdef __linux__
  // Written at the disk's pace: gigabytes of dirty pages would push the rest of the host's memory out.
  if (const int fd = ::open((path_ + ".tmp").c_str(), O_RDONLY | O_CLOEXEC); fd >= 0) {
    if (all) fsync(fd);
    else sync_file_range(fd, 0, 0, SYNC_FILE_RANGE_WAIT_BEFORE | SYNC_FILE_RANGE_WRITE | SYNC_FILE_RANGE_WAIT_AFTER);
    posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    ::close(fd);
  }
#else
  (void)all;
#endif
  flushed_ = off_;
}

void DiskCache::put(const std::vector<int32_t>& ids, std::vector<char> meta, const char* slot,
                    const std::vector<int32_t>& pages) {
  std::vector<int32_t> fresh;
  for (int32_t p : pages)
    if (!page_at_.count(p)) fresh.push_back(p);
  if (!out_ || full_ || (late() && !fresh.empty()) || !room(fresh.size())) return;  // (a smaller one may still do)
  DiskEntry e;
  e.ids = ids, e.meta = std::move(meta);
  e.slot = write(slot, io_.slot_bytes);
  for (size_t i = 0; i < fresh.size(); i += stage_pages_) {
    if (late()) return;  // (the pages so far may do for a shorter one)
    const size_t n = std::min(stage_pages_, fresh.size() - i);
    for (size_t j = 0; j < n; j++) io_.page(fresh[i + j], stage_ + j * io_.page_bytes, true);
    io_.sync();
    for (size_t j = 0; j < n; j++) page_at_[fresh[i + j]] = write_page(stage_ + j * io_.page_bytes);
  }
  for (int32_t p : pages) e.pages.push_back(page_at_[p]);
  next_.push_back(std::move(e));
}

void DiskCache::put_old(const DiskEntry& old) {
  size_t fresh = 0;
  for (int64_t o : old.pages) fresh += !moved_.count(o);
  if (!out_ || full_ || (late() && fresh) || !room(fresh)) return;
  std::vector<char> buf;
  bool ok = true;
  auto copy = [&](int64_t from, size_t n, bool page) {
    buf.resize(n);
    in_.clear();
    ok = ok && in_.seekg(from) && in_.read(buf.data(), std::streamsize(n));
    return page ? write_page(buf.data()) : write(buf.data(), n);
  };
  DiskEntry e;
  e.ids = old.ids, e.meta = old.meta;
  e.slot = copy(old.slot, io_.slot_bytes, false);
  for (int64_t o : old.pages) {
    auto it = moved_.find(o);
    if (it == moved_.end() && late()) return;
    if (it == moved_.end()) it = moved_.emplace(o, copy(o, io_.page_bytes, true)).first;
    e.pages.push_back(it->second);
  }
  if (!ok) full_ = true;  // (the old file cannot be read: moved_ holds pages that were not)
  else next_.push_back(std::move(e));
}

bool DiskCache::finish() {
  for (const DiskEntry& e : entries_)
    if (std::none_of(next_.begin(), next_.end(), [&](const DiskEntry& x) { return x.ids == e.ids; })) put_old(e);
  std::string s;
  for (const DiskEntry& e : next_) {
    add(s, e.ids.data(), e.ids.size());
    add(s, e.meta.data(), e.meta.size());
    add(s, &e.slot, 1);
    add(s, e.pages.data(), e.pages.size());
  }
  DiskHead h{};
  memcpy(h.magic, kMagic, 8);
  h.page_bytes = io_.page_bytes, h.slot_bytes = io_.slot_bytes;
  h.index = off_, h.index_bytes = int64_t(s.size()), h.sum = fnv(s);
  out_.write(s.data(), std::streamsize(s.size()));
  out_.seekp(0);
  out_.write(reinterpret_cast<const char*>(&h), sizeof h);
  flush(true);
  const bool ok = bool(out_) && !next_.empty();
  out_.close();
  std::error_code ec;
  const fs::path tmp = fs_path(path_ + ".tmp"), to = fs_path(path_);
  if (!ok || out_.fail()) {
    log("prefix cache on disk: %s not written%s", path_.c_str(), next_.empty() ? " (no checkpoint fits)" : "");
    fs::remove(tmp, ec);
    return false;
  }
  in_.close();  // (Windows does not replace an open file)
  fs::rename(tmp, to, ec);
  if (ec) {
    log("prefix cache on disk: cannot replace %s: %s", path_.c_str(), ec.message().c_str());
    fs::remove(tmp, ec);
    open();
    return false;
  }
  return open();
}

}  // namespace q27
