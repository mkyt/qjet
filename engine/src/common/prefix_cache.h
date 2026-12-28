// Prefix cache bookkeeping (host side, docs/architecture.md §9): the KV page pool, the checkpoints and their slots, and
// where a prefill saves some. What a checkpoint's slot holds, and how it is copied, is the model's.
//
// A GDN layer can only resume from a saved state, so the cache unit is a checkpoint: the token prefix
// [0, pos), the KV pages covering it and a copy of the recurrent state (GDN + conv + the draft's
// context ring) in a pinned host slot. KV pages past the deepest checkpoint of a prefix are useless
// (the layers have to run over those tokens again anyway), so pages are kept only through the
// checkpoints that reference them. Checkpoints of one conversation share their full pages by
// reference count; the last, partial page is copied before the resumed sequence writes into it.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <iterator>
#include <set>
#include <utility>
#include <vector>

namespace q27 {

class PagePool {
 public:
  // Pages 1 .. pages - 1 are handed out; page 0 is the scratch page of unmapped page table entries. The
  // lowest free page goes first, so the parking areas at the top of the pool stay free while there is room
  // (P7-13); high (Q27_PAGES_HIGH, tests): the highest, so parking moves pages.
  void init(int pages, bool high = false) {
    ref_.assign(pages, 0);
    ref_[0] = 1;
    free_.clear();
    for (int p = 1; p < pages; p++) free_.insert(free_.end(), p);
    high_ = high;
  }
  int pages() const { return int(ref_.size()); }
  int free_pages() const { return int(free_.size()); }
  int refs(int p) const { return ref_[p]; }
  // -1 when the pool is empty.
  int alloc() { return alloc_outside(0, 0); }
  // A free page outside [lo, hi); -1 when there is none.
  int alloc_outside(int lo, int hi) {
    int p = -1;
    if (!high_) {
      auto it = free_.begin();
      if (it != free_.end() && *it >= lo && *it < hi) it = free_.lower_bound(hi);
      if (it != free_.end()) p = *it;
    } else {
      auto it = free_.lower_bound(hi);
      if (it != free_.end()) p = *free_.rbegin();
      else if ((it = free_.lower_bound(lo)) != free_.begin()) p = *std::prev(it);
    }
    if (p < 0) return -1;
    free_.erase(p);
    ref_[p] = 1;
    return p;
  }
  // Free pages outside [lo, hi).
  int free_outside(int lo, int hi) const {
    return int(free_.size()) - int(std::distance(free_.lower_bound(lo), free_.lower_bound(hi)));
  }
  // Takes the free page p (a parking area's); false when it is in use.
  bool take(int p) {
    if (!free_.erase(p)) return false;
    ref_[p] = 1;
    return true;
  }
  // The references of page p move to page q (from alloc_outside); p is free then.
  void move(int p, int q) {
    ref_[q] = ref_[p];
    ref_[p] = 0;
    free_.insert(p);
  }
  void ref(int p) { ref_[p]++; }
  void unref(int p) {
    if (--ref_[p] == 0) free_.insert(p);
  }

 private:
  std::vector<int32_t> ref_;
  std::set<int32_t> free_;
  bool high_ = false;
};

struct Checkpoint {
  std::vector<int32_t> ids;    // the tokens [0, pos)
  std::vector<int32_t> pages;  // physical KV pages of [0, pos) (one reference each)
  std::vector<int32_t> hp;     // host KV page indices (QJET_KV_RAM_GIB); when non-empty, pages is empty
  int slot = -1;               // host state slot
  bool ring = false;           // the draft's context ring is valid for [pos - 2048, pos)
  uint64_t last_use = 0;
  int pos() const { return int(ids.size()); }
  const std::vector<int32_t>& tokens() const { return ids; }
  const std::vector<int32_t>& kv_pages() const { return pages; }
};

// The host memory of the checkpoints' states: up to max() slots, allocated as they are needed (or by grow, which the
// server calls while the engine is idle).
class StateSlots {
 public:
  // alloc(slots so far): the memory of another slot, null when there is none to have: the cache then does with the
  // slots it has, perhaps none.
  void init(int max, std::function<void*(int)> alloc) { max_ = std::max(0, max), alloc_ = std::move(alloc); }
  int max() const { return max_; }
  int size() const { return int(mem_.size()); }
  char* operator[](int slot) const { return mem_[size_t(slot)]; }
  const std::vector<char*>& memory() const { return mem_; }
  // Allocates up to n more; how many it did.
  int grow(int n) {
    int added = 0;
    for (; added < n && size() < max_; added++) {
      void* m = alloc_(size());
      if (!m) {
        max_ = size();
        break;
      }
      mem_.push_back(static_cast<char*>(m));
      used_.push_back(false);
    }
    return added;
  }
  // A slot, in use from here on: the first free one, else another; -1 when every one is in use.
  int take() {
    int i = int(std::find(used_.begin(), used_.end(), false) - used_.begin());
    if (i == size() && !grow(1)) return -1;
    used_[size_t(i)] = true;
    return i;
  }
  void give_back(int slot) {
    if (slot >= 0) used_[size_t(slot)] = false;
  }

 private:
  int max_ = 0;
  std::function<void*(int)> alloc_;
  std::vector<char*> mem_;
  std::vector<bool> used_;
};

struct CacheStats {
  int64_t lookups = 0, hits = 0, prompt_tokens = 0, cached_tokens = 0, saved = 0, evicted = 0;
};

// The checkpoints. C: Checkpoint, or a model's own with its slot, last_use, pos(), tokens() and kv_pages().
template <class C>
class CheckpointList {
 public:
  using iterator = typename std::vector<C>::iterator;
  iterator begin() { return list_.begin(); }
  iterator end() { return list_.end(); }
  typename std::vector<C>::const_iterator begin() const { return list_.begin(); }
  typename std::vector<C>::const_iterator end() const { return list_.end(); }
  int size() const { return int(list_.size()); }
  bool empty() const { return list_.empty(); }

  void touch(C& c) { c.last_use = ++clock_; }
  void add(C c) {
    touch(c);
    list_.push_back(std::move(c));
    branch_.emplace_back();
    stats.saved++;
  }
  void erase(iterator it) {
    branch_.erase(branch_.begin() + (it - list_.begin()));
    list_.erase(it);
    stats.evicted++;
  }

  // Refreshes LRU recency on shared branch-point ancestors (prefixes matched by >=2 distinct continuations) so
  // multi-agent system/repo roots are not evicted once active conversations progress deeper.
  void touch_shared(const int32_t* ids, int n) {
    constexpr int kBranchWindow = 256;
    for (size_t i = 0; i < list_.size(); i++) {
      C& c = list_[i];
      const int p = c.pos();
      if (p >= n || !std::equal(c.tokens().begin(), c.tokens().end(), ids)) continue;
      Branch& b = branch_[i];
      if (!b.shared) {
        const int want = std::min(n - p, kBranchWindow);
        const int cmp = std::min(int(b.cont.size()), want);
        if (cmp > 0 && !std::equal(b.cont.begin(), b.cont.begin() + cmp, ids + p)) {
          b.shared = true;
          b.cont.clear();
        } else if (want > int(b.cont.size())) {
          b.cont.assign(ids + p, ids + p + want);
        }
      }
      if (b.shared) touch(c);
    }
  }

  // The checkpoint of exactly the tokens ids [n] and then more [nmore], which counts as used; null without one. ok(c):
  // whether c will do.
  template <class F>
  C* same(const int32_t* ids, int n, const int32_t* more, int nmore, F ok) {
    for (C& c : list_) {
      const auto& t = c.tokens();
      if (c.pos() == n + nmore && ok(c) && std::equal(t.begin(), t.begin() + n, ids) &&
          std::equal(t.begin() + n, t.begin() + n + nmore, more)) {
        touch(c);
        return &c;
      }
    }
    return nullptr;
  }
  C* same(const std::vector<int32_t>& ids, int n) {
    return same(ids.data(), n, nullptr, 0, [](const C&) { return true; });
  }

  // The longest checkpoint the prompt ids [n] starts with and goes on after (the last token always runs), or null.
  template <class F>
  C* longest(const int32_t* ids, int n, F ok) {
    touch_shared(ids, n);
    C* best = nullptr;
    for (C& c : list_)
      if (c.pos() < n && ok(c) && (!best || c.pos() > best->pos()) &&
          std::equal(c.tokens().begin(), c.tokens().end(), ids))
        best = &c;
    return best;
  }
  C* longest(const int32_t* ids, int n) {
    return longest(ids, n, [](const C&) { return true; });
  }

  // The least recently used one that ok(c) allows; end() without one.
  template <class F>
  iterator oldest(F ok) {
    auto best = list_.end();
    for (auto it = list_.begin(); it != list_.end(); ++it)
      if (ok(*it) && (best == list_.end() || it->last_use < best->last_use)) best = it;
    return best;
  }
  // Drops the least recently used one: its pages' references and its slot go back. False when there is none.
  bool evict(PagePool& pool, StateSlots& slots) {
    auto it = oldest([](const C&) { return true; });
    if (it == list_.end()) return false;
    for (int32_t p : it->kv_pages()) pool.unref(p);
    slots.give_back(it->slot);
    erase(it);
    return true;
  }

  // A slot for another checkpoint, the least recently used one's when all are in use; -1 without any.
  int take_slot(PagePool& pool, StateSlots& slots) {
    const int slot = slots.take();
    return slot < 0 && evict(pool, slots) ? slots.take() : slot;
  }

  // Pages only checkpoints hold: as many references (refs(p)) as checkpoints listing them. The scheduler counts them as
  // room for a new request.
  template <class F>
  int own_pages(int pages, F refs) const {
    std::vector<int32_t> n(size_t(pages), 0);
    int k = 0;
    for (const C& c : list_)
      for (int32_t p : c.kv_pages()) k += ++n[size_t(p)] == int32_t(refs(p));
    return k;
  }

  // q27_cache_stats, for a model whose pages are a PagePool.
  void report(int64_t* out, const PagePool& pool, int park_pages, int slots) const {
    const int64_t v[12] = {stats.lookups,
                           stats.hits,
                           stats.prompt_tokens,
                           stats.cached_tokens,
                           stats.saved,
                           stats.evicted,
                           size(),
                           pool.free_pages(),
                           own_pages(pool.pages(), [&](int32_t p) { return pool.refs(p); }),
                           pool.pages() - 1,
                           park_pages,
                           slots};
    std::copy(v, v + 12, out);
  }

  CacheStats stats;

 private:
  struct Branch {
    std::vector<int32_t> cont;  // first tokens seen past pos() while only one continuation has matched
    bool shared = false;        // true once >=2 distinct continuations have matched this prefix
  };
  std::vector<C> list_;
  std::vector<Branch> branch_;
  uint64_t clock_ = 0;
};

// Where the prefill of a prompt of n tokens, `cached` of them reused, saves checkpoints (ascending): the positions
// asked for (at [nat]), and the last few multiples of `interval` (0: none) more than 64 tokens away from those and from
// both ends, as a chunk of 64 tokens or fewer runs on other kernels. Rounded down to multiples of 64: the prefill cuts
// its chunks there, so nearby positions (some depend on earlier requests) cut at the same place, and a prefill resumed
// there matches one that ran through.
// chunk > 0 (the tokens of a prefill pass, a multiple of 64): the multiples count from `cached`, in whole passes, so that
// they fall where a pass ends anyway.
inline std::vector<int32_t> checkpoint_plan(const int32_t* at, int nat, int cached, int n, int interval, int chunk = 0) {
  constexpr int kGrain = 64, kMultiples = 4;
  std::vector<int32_t> plan;
  for (int i = 0; i < nat; i++)
    if (const int32_t p = at[i] / kGrain * kGrain; p > cached && p < n) plan.push_back(p);
  std::vector<int32_t> fixed = plan;
  fixed.push_back(cached);
  fixed.push_back(n);
  const bool passes = chunk > 0 && chunk % kGrain == 0 && cached % kGrain == 0;
  const int from = passes ? cached : 0;
  if (interval > 0 && passes) interval = std::max(1, (interval + chunk / 2) / chunk) * chunk;
  if (interval > 0)
    for (int p = from + (n - 1 - from) / interval * interval, k = 0; p > cached && k < kMultiples; p -= interval, k++)
      if (std::all_of(fixed.begin(), fixed.end(), [&](int32_t q) { return std::abs(q - p) > kGrain; })) plan.push_back(p);
  std::sort(plan.begin(), plan.end());
  plan.erase(std::unique(plan.begin(), plan.end()), plan.end());
  return plan;
}

}  // namespace q27
