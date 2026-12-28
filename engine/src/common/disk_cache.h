// The prefix cache on disk (q27_cache_disk): one file with the checkpoints an engine held when it stopped, for the next
// engine with the same weights and settings. The index (token prefixes) is read when the file is opened; a checkpoint's
// state and KV pages are read when a prompt starts with it, and it is an ordinary checkpoint from then on.
//
// File: DiskHead, then the data (a state slot, a KV page: each once, wherever it was written), then the index. It is
// written beside the old one and renamed, so a stop in the middle leaves the old file.
#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <functional>
#include <map>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "prefix_cache.h"

namespace q27 {

struct DiskEntry {
  std::vector<int32_t> ids;    // the tokens [0, pos)
  std::vector<char> meta;      // the model's (its checkpoint's fields besides ids, pages and slot)
  int64_t slot = 0;            // offsets in the file: the state,
  std::vector<int64_t> pages;  // the KV pages
};

class DiskCache {
 public:
  struct Io {
    size_t page_bytes = 0, slot_bytes = 0;
    std::function<void(int p, char* host, bool to_host)> page;  // starts the copy of KV page p from / to pinned memory
    std::function<void()> sync;                                 // the copies started so far, and the slots', are done
  };
  // Opens the file when there is a usable one. gib: the most the next save writes.
  DiskCache(const std::string& path, double gib, Io io);
  ~DiskCache();
  DiskCache(const DiskCache&) = delete;
  DiskCache& operator=(const DiskCache&) = delete;

  int size() const { return int(entries_.size()); }

  // Fewer tokens more than a checkpoint in memory has (or than none) are not worth a read.
  static constexpr int kMinGain = 1024;

  // The longest entry the prompt ids [n] starts with and goes on after, if longer than `more_than` tokens; else null.
  template <class F>
  const DiskEntry* longest(const int32_t* ids, int n, int more_than, F ok) const {
    const DiskEntry* best = nullptr;
    if (broken_) return nullptr;
    for (const DiskEntry& e : entries_) {
      const int pos = int(e.ids.size());
      if (pos < n && pos > (best ? int(best->ids.size()) : more_than) && ok(e) && std::equal(e.ids.begin(), e.ids.end(), ids))
        best = &e;
    }
    return best;
  }

  // Reads e's state into `slot` and its KV pages into `pages` (as many as e has). False: the file cannot be read.
  bool read(const DiskEntry& e, char* slot, const std::vector<int32_t>& pages);

  // e as a checkpoint of `list`, for a model whose pages are a PagePool; set(c, meta) fills the model's fields in.
  // False: no slot or pages for it, or the file cannot be read.
  template <class C, class F>
  bool load(const DiskEntry& e, CheckpointList<C>& list, PagePool& pool, StateSlots& slots, F set) {
    return load(e, list, pool, slots, set, [&] { return list.take_slot(pool, slots); }, [&] { return list.evict(pool, slots); });
  }
  // The same for a model that evicts its checkpoints itself: take_slot() a slot or -1, evict() false when none is left.
  template <class C, class F, class S, class E>
  bool load(const DiskEntry& e, CheckpointList<C>& list, PagePool& pool, StateSlots& slots, F set, S take_slot, E evict) {
    if (pool.free_pages() + list.own_pages(pool.pages(), [&](int32_t p) { return pool.refs(p); }) < int(e.pages.size()))
      return false;  // (evicting every checkpoint would not do)
    C c;
    c.slot = take_slot();
    if (c.slot < 0) return false;
    while (c.pages.size() < e.pages.size()) {
      const int p = pool.alloc();
      if (p >= 0) c.pages.push_back(p);
      else if (!evict()) break;
    }
    if (c.pages.size() < e.pages.size() || !read(e, slots[c.slot], c.pages)) {
      for (int32_t p : c.pages) pool.unref(p);
      slots.give_back(c.slot);
      return false;
    }
    c.ids = e.ids;
    set(c, e.meta);
    list.add(std::move(c));
    list.stats.saved--;  // (not a new one)
    return true;
  }

  // Writes the checkpoints, the most recently used first, then the file's entries that are not among them, up to the
  // size limit and for about `seconds`. pages(c): what Io::page takes for c's pages. Returns the checkpoints in the file.
  template <class C, class M, class G>
  int save(const CheckpointList<C>& list, const StateSlots& slots, double seconds, M meta, G pages) {
    if (list.stats.saved == saved_) return size();  // (nothing the file does not have)
    std::vector<const C*> order;
    for (const C& c : list) order.push_back(&c);
    std::sort(order.begin(), order.end(), [](const C* a, const C* b) { return a->last_use > b->last_use; });
    io_.sync();
    if (!begin(seconds)) return size();
    for (const C* c : order) put(c->tokens(), meta(*c), slots[c->slot], pages(*c));
    if (!finish()) return size();
    saved_ = list.stats.saved;
    return size();
  }

 private:
  bool open();
  bool begin(double seconds);
  void put(const std::vector<int32_t>& ids, std::vector<char> meta, const char* slot, const std::vector<int32_t>& pages);
  void put_old(const DiskEntry& e);
  bool finish();
  bool room(size_t pages) const;
  bool stage();                     // the staging buffer, allocated the first time
  int64_t write(const char* p, size_t n);  // appended; its offset
  int64_t write_page(const char* p);       // the same, or where the file already has a page of these bytes
  void flush(bool all);             // (Linux) written data to the disk and out of the page cache

  const std::string path_;
  const int64_t limit_;
  const Io io_;
  std::vector<DiskEntry> entries_;
  std::ifstream in_;
  int64_t saved_ = 0;  // list.stats.saved at the last save
  char* stage_ = nullptr;
  size_t stage_pages_ = 0;
  // A save in progress
  std::ofstream out_;
  std::vector<DiskEntry> next_;
  std::map<int32_t, int64_t> page_at_;      // an engine's page -> its offset in the new file
  std::map<int64_t, int64_t> moved_;        // an offset in the old file -> in the new one
  std::map<std::pair<uint64_t, uint64_t>, int64_t> by_hash_;  // (a checkpoint read from the file and an old entry share)
  int64_t off_ = 0, flushed_ = 0;
  std::chrono::steady_clock::time_point deadline_;
  bool full_ = false, broken_ = false;      // the old file cannot be read: during a save, before one
  bool late() const { return std::chrono::steady_clock::now() > deadline_; }
};

// A trivially copyable struct as DiskEntry::meta and back (false: another size).
template <class T>
std::vector<char> meta_of(const T& x) {
  static_assert(std::is_trivially_copyable_v<T>);
  const char* p = reinterpret_cast<const char*>(&x);
  return std::vector<char>(p, p + sizeof(T));
}
template <class T>
bool meta_to(const std::vector<char>& m, T* x) {
  static_assert(std::is_trivially_copyable_v<T>);
  if (m.size() != sizeof(T)) return false;
  std::copy(m.begin(), m.end(), reinterpret_cast<char*>(x));
  return true;
}

}  // namespace q27
