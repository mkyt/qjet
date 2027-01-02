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
#include <unordered_map>
#include <utility>
#include <vector>

namespace q27 {

using PagePairs = std::vector<std::pair<int32_t, int32_t>>;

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
  // A pool that grows and shrinks (Qwen4): pages 0 .. pages - 1, page 0 like the others; up to `most` with add and remove.
  void init_growing(int pages, int most) {
    ref_.assign(size_t(most), 0);
    free_.clear();
    high_ = false;
    add(0, pages);
  }
  void add(int lo, int hi) {
    for (int p = lo; p < hi; p++) free_.insert(p);
  }
  // Takes the pages [lo, hi) out, which are free.
  void remove(int lo, int hi) { free_.erase(free_.lower_bound(lo), free_.lower_bound(hi)); }
  int pages() const { return int(ref_.size()); }
  int free_pages() const { return int(free_.size()); }
  int refs(int p) const { return p < 0 ? host_ref_[size_t(-1 - p)] : ref_[size_t(p)]; }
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
    return free_pages() - free_inside(lo, hi);
  }
  int free_inside(int lo, int hi) const { return int(std::distance(free_.lower_bound(lo), free_.lower_bound(hi))); }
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
  void ref(int p) { (p < 0 ? host_ref_[size_t(-1 - p)] : ref_[size_t(p)])++; }
  void unref(int p) {
    if (p < 0) {
      if (--host_ref_[size_t(-1 - p)] == 0) host_free_.insert(-1 - p);
    } else if (--ref_[p] == 0) {
      free_.insert(p);
    }
  }

  // Pages in host memory, for checkpoints only (CheckpointList::to_host): page h is -1 - h wherever a page is named, so a
  // page list may mix both. Up to `bytes` of them, allocated host_chunk() pages at a time as they are needed (some 96 MiB:
  // WSL2 gives a process about 1000 host allocations); alloc: the memory of a chunk, null when there is none to have (the
  // pool then stays as it is).
  void init_host(size_t bytes, size_t page_bytes, std::function<void*(size_t)> alloc) {
    page_bytes_ = page_bytes, host_alloc_ = std::move(alloc);
    host_chunk_ = page_bytes ? int(std::clamp<size_t>((size_t(96) << 20) / page_bytes, 1, 256)) : 1;
    host_chunks_max_ = page_bytes ? bytes / (page_bytes * size_t(host_chunk_)) : 0;
  }
  int host_chunk() const { return host_chunk_; }
  // A page in host memory; 0 when there is none.
  int alloc_host() {
    if (host_free_.empty()) {
      if (host_chunks_.size() >= host_chunks_max_) return 0;
      void* m = host_alloc_(page_bytes_ * size_t(host_chunk_));
      if (!m) {
        host_chunks_max_ = host_chunks_.size();
        return 0;
      }
      const int base = int(host_ref_.size());
      host_chunks_.push_back(static_cast<char*>(m));
      host_ref_.resize(host_ref_.size() + size_t(host_chunk_), 0);
      for (int h = base; h < base + host_chunk_; h++) host_free_.insert(host_free_.end(), h);
    }
    const int h = *host_free_.begin();
    host_free_.erase(host_free_.begin());
    host_ref_[size_t(h)] = 1;
    return -1 - h;
  }
  char* host_page(int p) const { return host_chunks_[size_t((-1 - p) / host_chunk_)] + size_t((-1 - p) % host_chunk_) * page_bytes_; }
  int host_used() const { return int(host_ref_.size() - host_free_.size()); }
  size_t host_bytes() const { return host_chunks_max_ * size_t(host_chunk_) * page_bytes_; }  // (the most it takes)
  const std::vector<char*>& host_memory() const { return host_chunks_; }

 private:
  std::vector<int32_t> host_ref_;
  std::set<int32_t> host_free_;
  std::vector<char*> host_chunks_;
  size_t host_chunks_max_ = 0, page_bytes_ = 0;
  int host_chunk_ = 1;
  std::function<void*(size_t)> host_alloc_;
  std::vector<int32_t> ref_;
  std::set<int32_t> free_;
  bool high_ = false;
};

struct Checkpoint {
  std::vector<int32_t> ids;    // the tokens [0, pos)
  std::vector<int32_t> pages;  // physical KV pages of [0, pos) (one reference each; PagePool: those < 0 are in host memory)
  int slot = -1;               // host state slot
  bool ring = false;           // the draft's context ring is valid for [pos - 2048, pos)
  uint64_t last_use = 0;
  int pos() const { return int(ids.size()); }
  const std::vector<int32_t>& tokens() const { return ids; }
  void set_tokens(const std::vector<int32_t>& t) { ids = t; }
  const std::vector<int32_t>& kv_pages() const { return pages; }
  std::vector<int32_t>& kv_pages() { return pages; }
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
  int64_t to_host = 0, from_host = 0;  // KV pages moved to host memory, and back
};

// The checkpoints. C: Checkpoint, or a model's own with its slot, last_use, pos(), tokens(), set_tokens() and kv_pages().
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
  // Before it is added, the conversation's checkpoints at multiples of interval_ (checkpoint_plan's own; a next turn goes on
  // from the later ones) become the first to go: with Qwen3.8-27B's 21 slots they would push out other conversations.
  void add(C c) {
    if (interval_ > 0)
      for (size_t i = 0; i < list_.size(); i++)
        if (C& x = list_[i]; x.last_use && x.pos() % interval_ == 0 && x.pos() < c.pos() && !branch_[i].shared &&
                             std::equal(x.tokens().begin(), x.tokens().end(), c.tokens().begin()))
          x.last_use = 0;
    touch(c);
    list_.push_back(std::move(c));
    branch_.emplace_back();
    stats.saved++;
  }
  // Gives the pages' references and the slot back.
  void drop(iterator it, PagePool& pool, StateSlots& slots) {
    for (int32_t p : it->kv_pages()) pool.unref(p);
    slots.give_back(it->slot);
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
    drop(it, pool, slots);
    return true;
  }

  // Room in the pool: pages that only checkpoints hold move to host memory (copy: to_host's), or without room there a
  // checkpoint is dropped. False: nothing more to gain.
  template <class F>
  bool make_room(PagePool& pool, StateSlots& slots, F copy) {
    return to_host(pool, pool.host_chunk(), copy) > 0 || evict_page(pool, slots);
  }

  // Moves up to n pages that only checkpoints hold to host memory, those of the least recently used ones first; how many.
  // A page several checkpoints share moves once, for all of them. copy(pages): {device page, host page} each, done when it returns.
  template <class F>
  int to_host(PagePool& pool, int n, F copy) {
    if (!pool.host_bytes()) return 0;
    const std::vector<Use> use = uses(pool);
    std::vector<int32_t> own = own_list(pool);
    std::stable_sort(own.begin(), own.end(), [&](int32_t a, int32_t b) { return use[size_t(a)].last < use[size_t(b)].last; });
    PagePairs moved;
    for (size_t i = 0; i < own.size() && int(i) < n; i++) {
      const int32_t h = pool.alloc_host();
      if (!h) break;
      moved.push_back({own[i], h});
    }
    if (moved.empty()) return 0;
    copy(moved);
    replace(pool, moved);
    for (auto& m : moved) pool.unref(m.second);  // (the checkpoints hold it now)
    stats.to_host += int64_t(moved.size());
    return int(moved.size());
  }
  // Every checkpoint with page .first has page .second instead.
  void replace(PagePool& pool, const PagePairs& pages) {
    const std::unordered_map<int32_t, int32_t> to(pages.begin(), pages.end());
    for (C& c : list_)
      for (int32_t& p : c.kv_pages())
        if (auto it = to.find(p); it != to.end()) pool.ref(it->second), pool.unref(p), p = it->second;
  }

  // Drops a checkpoint for its pages: the least recently used one that alone holds a page (here or in host memory, which
  // then has room), else one that holds a page with other checkpoints. False when that would not free a page of the pool:
  // the sequences hold them all.
  bool evict_page(PagePool& pool, StateSlots& slots) {
    if (!own_pages(pool)) return false;
    const std::vector<Use> use = uses(pool);
    auto it = oldest([&](const C& c) {
      return std::any_of(c.kv_pages().begin(), c.kv_pages().end(), [&](int32_t p) { return pool.refs(p) == 1; });
    });
    if (it == list_.end())
      it = oldest([&](const C& c) {
        return std::any_of(c.kv_pages().begin(), c.kv_pages().end(),
                           [&](int32_t p) { return p < 0 || use[size_t(p)].holders == pool.refs(p); });
      });
    drop(it, pool, slots);
    return true;
  }

  // The pages of a sequence that goes on from a checkpoint with the pages `from`: into `to`, a reference each. The first
  // `shared` are the checkpoint's, back from host memory where they were there; the others, which the sequence writes
  // into, copies. alloc(): a free page (making room, which may drop the checkpoint: nothing of it is used after the
  // call), -1 without one; dup(to, from): starts the copy of a page; copy(pages): {device page, host page} each, called
  // once, and every copy is done when it returns. False: no room; `to` is empty then.
  template <class A, class D, class F>
  bool restore(PagePool& pool, const std::vector<int32_t> from, size_t shared, std::vector<int32_t>& to, A alloc, D dup, F copy) {
    for (int32_t p : from) pool.ref(p);
    to.clear();
    PagePairs back, ours;  // {device, host} of all pages to copy, {host, device} of the shared ones
    bool room = true;
    for (size_t i = 0; i < from.size(); i++) {
      if (from[i] >= 0 && i < shared) {
        pool.ref(from[i]), to.push_back(from[i]);
        continue;
      }
      const int p = alloc();
      if (!(room = p >= 0)) break;
      to.push_back(p);
      if (from[i] >= 0) dup(p, from[i]);
      else back.push_back({p, from[i]});
      if (from[i] < 0 && i < shared) ours.push_back({from[i], p});
    }
    if (room) {
      copy(back);
      replace(pool, ours);
      stats.from_host += int64_t(back.size());
    } else {
      for (int32_t p : to) pool.unref(p);
      to.clear();
    }
    for (int32_t p : from) pool.unref(p);
    return room;
  }

  // A slot for another checkpoint, the least recently used one's when all are in use; -1 without any.
  int take_slot(PagePool& pool, StateSlots& slots) {
    const int slot = slots.take();
    return slot < 0 && evict(pool, slots) ? slots.take() : slot;
  }

  // Pages of the pool that only checkpoints hold (as many references as checkpoints with them), ascending.
  std::vector<int32_t> own_list(const PagePool& pool) const {
    const std::vector<Use> use = uses(pool);
    std::vector<int32_t> own;
    for (int32_t p = 0; p < pool.pages(); p++)
      if (use[size_t(p)].holders && use[size_t(p)].holders == pool.refs(p)) own.push_back(p);
    return own;
  }
  // How many: the scheduler counts them as room for a new request.
  int own_pages(const PagePool& pool) const { return int(own_list(pool).size()); }

  // q27_cache_stats, for a model whose pages are a PagePool.
  void report(int64_t* out, const PagePool& pool, int park_pages, int slots) const {
    const int64_t v[15] = {stats.lookups,
                           stats.hits,
                           stats.prompt_tokens,
                           stats.cached_tokens,
                           stats.saved,
                           stats.evicted,
                           size(),
                           pool.free_pages(),
                           own_pages(pool),
                           pool.pages() - 1,
                           park_pages,
                           slots,
                           pool.host_used(),
                           stats.to_host,
                           stats.from_host};
    std::copy(v, v + 15, out);
  }

  // The distance of checkpoint_plan's own checkpoints (0: none).
  void set_interval(int tokens) { interval_ = tokens; }

  CacheStats stats;

 private:
  int interval_ = 0;
  struct Use {  // of a device page: the checkpoints that have it, when one of them was last used
    int32_t holders = 0;
    uint64_t last = 0;
  };
  std::vector<Use> uses(const PagePool& pool) const {
    std::vector<Use> use(size_t(pool.pages()));
    for (const C& c : list_)
      for (int32_t p : c.kv_pages())
        if (p >= 0) use[size_t(p)].holders++, use[size_t(p)].last = std::max(use[size_t(p)].last, c.last_use);
    return use;
  }
  struct Branch {
    std::vector<int32_t> cont;  // first tokens seen past pos() while only one continuation has matched
    bool shared = false;        // true once >=2 distinct continuations have matched this prefix
  };
  std::vector<C> list_;
  std::vector<Branch> branch_;
  uint64_t clock_ = 0;
};

// An interval between checkpoints in whole prefill passes of `chunk` tokens, the nearest number of them.
inline int interval_in_passes(int interval, int chunk) { return std::max(1, (interval + chunk / 2) / chunk) * chunk; }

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
  if (interval > 0 && passes) interval = interval_in_passes(interval, chunk);
  if (interval > 0)
    for (int p = from + (n - 1 - from) / interval * interval, k = 0; p > cached && k < kMultiples; p -= interval, k++)
      if (std::all_of(fixed.begin(), fixed.end(), [&](int32_t q) { return std::abs(q - p) > kGrain; })) plan.push_back(p);
  std::sort(plan.begin(), plan.end());
  plan.erase(std::unique(plan.begin(), plan.end()), plan.end());
  return plan;
}

}  // namespace q27
