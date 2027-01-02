"""The host side of the prefix cache that every model shares (common/prefix_cache.h): slots, checkpoints, the plan of a
prefill's checkpoints. Compiled with the host compiler; no GPU."""

import pathlib
import shutil
import subprocess

import pytest

SRC = pathlib.Path(__file__).resolve().parents[1] / "src"

CODE = r"""
#include <cstdio>
#include "prefix_cache.h"
using namespace q27;
#define CHECK(x) do { if (!(x)) { printf("line %d: %s\n", __LINE__, #x); return 1; } } while (0)

struct Moved {  // (a model's own checkpoint: tokens and pages elsewhere, as Qwen4-35B-A3B's)
  struct { std::vector<int32_t> hist, pt; } h;
  int slot = -1;
  uint64_t last_use = 0;
  int pos() const { return int(h.hist.size()); }
  const std::vector<int32_t>& tokens() const { return h.hist; }
  const std::vector<int32_t>& kv_pages() const { return h.pt; }
  std::vector<int32_t>& kv_pages() { return h.pt; }
};

int slots() {
  static char mem[8];
  int calls = 0, have = 3;
  StateSlots s;
  CHECK(s.take() == -1 && s.max() == 0);  // (no cache)
  s.init(5, [&](int n) -> void* { calls++; return n < have ? mem + n : nullptr; });
  CHECK(s.size() == 0 && s.take() == 0 && s.size() == 1);
  CHECK(s.grow(1) == 1 && s.size() == 2);
  CHECK(s.take() == 1 && s.take() == 2 && s[2] == mem + 2);
  s.give_back(1);
  CHECK(s.take() == 1);
  CHECK(s.max() == 5 && s.take() == -1 && s.max() == 3 && calls == 4);  // (no more memory: it stays at 3)
  have = 5;
  CHECK(s.grow(2) == 0 && s.take() == -1 && calls == 4);
  StateSlots none;
  none.init(4, [](int) -> void* { return nullptr; });
  CHECK(none.take() == -1 && none.max() == 0 && none.size() == 0);
  return 0;
}

// The checkpoints a prompt's interval saved go before older ones of other conversations, once a later one is there.
int intervals() {
  static char mem[8];
  PagePool pool;
  pool.init(2);
  StateSlots s;
  s.init(4, [&](int n) -> void* { return mem + n; });
  CheckpointList<Checkpoint> list;
  list.set_interval(2);
  auto save = [&](std::vector<int32_t> ids) {
    Checkpoint c;
    c.slot = list.take_slot(pool, s), c.ids = ids;
    list.add(std::move(c));
  };
  save({1, 1, 1}), save({2, 2}), save({2, 2, 2, 2});
  CHECK(list.oldest([](const Checkpoint&) { return true; })->pos() == 2);  // (not conversation 1's)
  save({2, 2, 2, 2, 2}), save({3, 3});
  CHECK(list.size() == 4 && !list.same({2, 2}, 2));
  save({3, 3, 3});
  CHECK(list.size() == 4 && !list.same({2, 2, 2, 2}, 4) && list.same({1, 1, 1}, 3) && list.same({2, 2, 2, 2, 2}, 5));
  return 0;
}

int checkpoints() {
  static char mem[8];
  PagePool pool;
  pool.init(10);
  StateSlots s;
  s.init(2, [&](int n) -> void* { return mem + n; });
  CheckpointList<Checkpoint> list;
  CHECK(!list.evict(pool, s));
  auto save = [&](std::vector<int32_t> ids, std::vector<int32_t> pages, bool ring) {
    Checkpoint c;
    c.slot = list.take_slot(pool, s);
    c.ids = ids, c.pages = pages, c.ring = ring;
    for (int p : pages) pool.ref(p);
    list.add(c);
    return c.slot;
  };
  const int a = pool.alloc(), b = pool.alloc();
  CHECK(save({1, 2}, {a}, false) == 0 && save({1, 2, 3}, {a, b}, true) == 1);
  const int32_t p[] = {1, 2, 3, 4};
  auto any = [](const Checkpoint&) { return true; };
  auto ring = [](const Checkpoint& c) { return c.ring; };
  CHECK(list.longest(p, 4)->pos() == 3 && list.longest(p, 3)->pos() == 2 && !list.longest(p, 2));
  CHECK(!list.longest(p, 3, ring) && !list.longest(p + 1, 3));
  CHECK(list.same(p, 1, p + 1, 1, any) && list.same({1, 2, 9}, 2) && !list.same({1, 3}, 2));
  CHECK(!list.same(p, 2, nullptr, 0, ring));
  // a and b belong to the sequence that made them too, until it gives them back.
  CHECK(list.own_pages(pool) == 0);
  pool.unref(a), pool.unref(b);
  CHECK(list.own_pages(pool) == 2 && pool.free_pages() == 7);
  list.touch(*list.longest(p, 4));  // ({1, 2} is the oldest now)
  CHECK(save({7}, {}, false) == 0 && list.size() == 2 && !list.longest(p, 3) && list.longest(p, 4));
  CHECK(list.oldest(ring)->pos() == 3 && list.oldest([](const Checkpoint&) { return false; }) == list.end());
  int64_t out[15];
  list.report(out, pool, 5, s.size());
  CHECK(out[4] == 3 && out[5] == 1 && out[6] == 2 && out[7] == 7 && out[8] == 2 && out[9] == 9 && out[10] == 5 && out[11] == 2);
  CHECK(list.evict(pool, s) && list.evict(pool, s) && !list.evict(pool, s) && pool.free_pages() == 9);
  CheckpointList<Moved> own;
  Moved m;
  m.h.hist = {1, 2}, m.h.pt = {pool.alloc()};
  own.add(m);
  CHECK(own.longest(p, 4) && own.same({1, 2}, 2) && own.own_pages(pool) == 1);
  return 0;
}

// Pages in host memory: shared by the checkpoints that have them, the least recently used first, never a sequence's.
int host_pages() {
  static char mem[8];
  static std::vector<char> ram(2 * 256 * 4);  // (two chunks)
  PagePool pool;
  pool.init(8);  // (pages 1 .. 7)
  StateSlots s;
  s.init(4, [&](int n) -> void* { return mem + n; });
  CheckpointList<Checkpoint> list;
  auto save = [&](std::vector<int32_t> ids, std::vector<int32_t> pages) {
    Checkpoint c;
    c.slot = list.take_slot(pool, s);
    c.ids = std::move(ids), c.pages = std::move(pages);
    for (int p : c.pages) pool.ref(p);
    list.add(c);
  };
  int copies = 0;
  auto copy = [&](const std::vector<std::pair<int32_t, int32_t>>& m) {
    for (auto& x : m) pool.host_page(x.second)[0] = char(x.first), copies++;
  };
  int p[6];
  for (int& x : p) x = pool.alloc();
  save({1}, {p[0]}), save({1, 2}, {p[0], p[1]}), save({5}, {p[2]}), save({6}, {p[3]});
  for (int i = 0; i < 5; i++)
    if (i != 2) pool.unref(p[i]);  // (p[2] and p[5] stay a sequence's)
  CHECK(pool.free_pages() == 2 && list.to_host(pool, 9, copy) == 0);  // (no host memory)
  int chunks = 0;
  pool.init_host(ram.size(), 4, [&](size_t n) -> void* { return chunks++ ? nullptr : ram.data() + 0 * n; });
  CHECK(pool.host_bytes() == ram.size());
  list.touch(*list.same({1, 2}, 2));
  CHECK(list.to_host(pool, 1, copy) == 1 && copies == 1);  // {6}'s, the oldest that only checkpoints hold
  CHECK(list.same({6}, 1)->pages[0] == -1 && pool.host_page(-1)[0] == char(p[3]) && pool.free_pages() == 3);
  CHECK(list.to_host(pool, 9, copy) == 2 && copies == 3 && pool.free_pages() == 5);
  const int h = list.same({1}, 1)->pages[0];
  CHECK(h < 0 && list.same({1, 2}, 2)->pages[0] == h && pool.refs(p[2]) == 2 && list.same({5}, 1)->pages[0] == p[2]);
  CHECK(pool.host_used() == 3 && list.own_pages(pool) == 0);
  // Back: every checkpoint has the device page again, and the host page is free.
  const int d = pool.alloc();
  list.replace(pool, {{h, d}});
  CHECK(list.same({1}, 1)->pages[0] == d && list.same({1, 2}, 2)->pages[0] == d && pool.refs(d) == 3 && pool.host_used() == 2);
  pool.unref(d);
  while (list.evict(pool, s)) {}
  CHECK(pool.host_used() == 0 && pool.free_pages() == 5);
  CHECK(pool.host_chunk() == 256);
  for (int i = 0; i < 256; i++) CHECK(pool.alloc_host() < 0);
  CHECK(pool.alloc_host() == 0 && chunks == 2 && pool.host_bytes() == ram.size() / 2);  // (no more memory: it stays)
  return 0;
}

// A checkpoint's pages for a sequence that goes on from it, and room made for them.
int restored() {
  static char mem[8], ram[1024];
  PagePool pool;
  pool.init(8);  // (pages 1 .. 7)
  StateSlots s;
  s.init(4, [&](int n) -> void* { return mem + n; });
  pool.init_host(sizeof ram, 4, [&](size_t) -> void* { return ram; });
  CheckpointList<Checkpoint> list;
  char dev[8] = {0, 11, 12, 13, 14, 15, 16, 17};  // (what the pages hold)
  auto out = [&](const PagePairs& m) { for (auto& x : m) pool.host_page(x.second)[0] = dev[x.first], dev[x.first] = 0; };
  auto back = [&](const PagePairs& m) { for (auto& x : m) dev[x.first] = pool.host_page(x.second)[0]; };
  auto dup = [&](int to, int from) { dev[to] = dev[from]; };
  auto save = [&](std::vector<int32_t> ids, std::vector<int32_t> pages) {
    Checkpoint c;
    c.slot = list.take_slot(pool, s), c.ids = std::move(ids), c.pages = std::move(pages);
    for (int p : c.pages) pool.ref(p);
    list.add(c);
  };
  auto alloc = [&] {
    int p;
    while ((p = pool.alloc()) < 0 && list.make_room(pool, s, out)) {}
    return p;
  };
  const int a = pool.alloc(), b = pool.alloc(), c = pool.alloc();
  save({1, 2, 3}, {a, b, c}), save({1, 2, 4}, {a, b});
  for (int p : {a, b, c}) pool.unref(p);
  // On the device: two pages shared, the last one copied.
  std::vector<int32_t> q;
  CHECK(list.restore(pool, list.same({1, 2, 3}, 3)->pages, 2, q, alloc, dup, back));
  CHECK(q.size() == 3 && q[0] == a && q[1] == b && q[2] != c && dev[q[2]] == 13 && pool.refs(a) == 3 && pool.refs(c) == 1);
  for (int p : q) pool.unref(p);
  // From host memory: the shared pages are the checkpoints' again, the last one stays there.
  CHECK(list.to_host(pool, 9, out) == 3 && pool.free_pages() == 7 && pool.host_used() == 3);
  CHECK(list.restore(pool, list.same({1, 2, 3}, 3)->pages, 2, q, alloc, dup, back) && list.stats.from_host == 3);
  const auto& p3 = list.same({1, 2, 3}, 3)->pages;
  CHECK(dev[q[0]] == 11 && dev[q[1]] == 12 && dev[q[2]] == 13 && p3[0] == q[0] && p3[1] == q[1] && p3[2] < 0);
  CHECK(list.same({1, 2, 4}, 3)->pages[0] == q[0] && pool.refs(q[0]) == 3 && pool.host_used() == 1 && pool.free_pages() == 4);
  // No room: every reference as before.
  std::vector<int32_t> rest;
  while (pool.free_pages()) rest.push_back(pool.alloc());
  std::vector<int32_t> q2;
  CHECK(!list.restore(pool, p3, 2, q2, alloc, dup, back) && q2.empty() && pool.refs(q[0]) == 3 && pool.host_used() == 1);
  CHECK(!list.make_room(pool, s, out) && list.size() == 2);  // (the sequences hold every page: no checkpoint is dropped for nothing)
  for (int p : rest) pool.unref(p);
  for (int p : q) pool.unref(p);
  while (list.evict(pool, s)) {}
  CHECK(pool.free_pages() == 7 && pool.host_used() == 0);
  return 0;
}

// Without host memory checkpoints go, the least recently used one that alone holds a page first. A pool that grows.
int dropped() {
  static char mem[8];
  PagePool pool;
  pool.init_growing(3, 8);  // (pages 0 .. 2)
  StateSlots s;
  s.init(4, [&](int n) -> void* { return mem + n; });
  CheckpointList<Checkpoint> list;
  auto save = [&](std::vector<int32_t> ids, std::vector<int32_t> pages) {
    Checkpoint c;
    c.slot = list.take_slot(pool, s), c.ids = std::move(ids), c.pages = std::move(pages);
    for (int p : c.pages) pool.ref(p);
    list.add(c);
  };
  auto copy = [](const PagePairs&) {};
  CHECK(pool.free_pages() == 3 && pool.alloc() == 0 && pool.alloc() == 1 && pool.alloc() == 2 && pool.alloc() < 0);
  save({1}, {0}), save({1, 2}, {0, 1}), save({1, 3}, {0}), save({5}, {2});
  pool.unref(0), pool.unref(1);  // (page 2 stays a sequence's)
  CHECK(list.own_list(pool) == (std::vector<int32_t>{0, 1}));
  CHECK(list.make_room(pool, s, copy) && !list.same({1, 2}, 2) && list.same({1}, 1) && pool.free_pages() == 1);
  CHECK(list.make_room(pool, s, copy) && list.make_room(pool, s, copy) && pool.free_pages() == 2);  // (page 0: both go)
  CHECK(!list.make_room(pool, s, copy) && list.size() == 1);
  pool.add(3, 6);
  CHECK(pool.free_pages() == 5 && pool.free_inside(3, 6) == 3 && pool.free_inside(0, 3) == 2);
  pool.remove(3, 6);
  CHECK(pool.free_pages() == 2 && pool.free_inside(3, 8) == 0);
  return 0;
}

int plan() {
  using V = std::vector<int32_t>;
  auto of = [](V at, int cached, int n, int interval) { return checkpoint_plan(at.data(), int(at.size()), cached, n, interval); };
  CHECK(of({}, 0, 100, 8192).empty());
  CHECK((of({200, 130, 190, 64, 63, 300}, 64, 300, 0) == V{128, 192, 256}));  // (rounded down, once, inside)
  CHECK((of({}, 0, 40000, 8192) == V{8192, 16384, 24576, 32768}));
  CHECK((of({}, 0, 60000, 8192) == V{32768, 40960, 49152, 57344}));  // (the last four)
  CHECK((of({}, 8192, 24576, 8192) == V{16384}));                     // (never an end)
  CHECK((of({16384 + 70, 8192 + 130}, 0, 24576 + 64, 8192) == V{8192, 8320, 16448}));  // (more than 64 from the others)
  // In whole passes from the restored prefix (Qwen4): the interval rounded to them.
  CHECK((checkpoint_plan(nullptr, 0, 0, 40000, 8192, 5376) == V{10752, 21504, 32256}));
  CHECK((checkpoint_plan(nullptr, 0, 640, 24000, 8192, 4096) == V{640 + 8192, 640 + 16384}));
  CHECK((checkpoint_plan(nullptr, 0, 0, 20000, 1024, 5376) == V{5376, 10752, 16128}));
  return 0;
}

int shared_branch_lru() {
  static char mem[8];
  PagePool pool;
  pool.init(16);
  StateSlots s;
  s.init(3, [&](int n) -> void* { return mem + n; });
  CheckpointList<Checkpoint> list;
  auto save = [&](std::vector<int32_t> ids) {
    Checkpoint c;
    c.slot = list.take_slot(pool, s);
    c.ids = std::move(ids);
    list.add(c);
    return c.slot;
  };
  // Shared root {1, 2}, agent A tip {1, 2, 3, 4}, unrelated older checkpoint {9, 9}.
  save({1, 2});
  save({9, 9});
  save({1, 2, 3, 4});
  // Agent A grows linearly ({1, 2, 3, 4, 5}): {1, 2} has only seen one continuation so it is not shared yet.
  const int32_t a1[] = {1, 2, 3, 4, 5};
  CHECK(list.longest(a1, 5)->pos() == 4);
  const int32_t a2[] = {1, 2, 3, 4, 5, 6};
  CHECK(list.longest(a2, 6)->pos() == 4);
  // Agent B branches from {1, 2} with a distinct continuation {7, 8}: {1, 2} becomes a shared branch point.
  const int32_t b1[] = {1, 2, 7, 8};
  CHECK(list.longest(b1, 4)->pos() == 2);
  // Touch {9, 9} so it is newer than {1, 2}, then hit & restore agent A's deeper tip: both tip and shared root {1, 2} refresh past {9, 9}.
  const int32_t other[] = {9, 9, 10};
  list.touch(*list.longest(other, 3));
  list.touch(*list.longest(a2, 6));
  // Saving a 4th checkpoint must evict {9, 9} (not the shared root {1, 2} or agent A's tip) and keep branch metadata aligned.
  save({20, 21});
  CHECK(!list.same({9, 9}, 2));
  CHECK(list.same({1, 2}, 2) != nullptr);
  CHECK(list.same({1, 2, 3, 4}, 4) != nullptr);
  return 0;
}

int main() { return slots() || intervals() || checkpoints() || host_pages() || restored() || dropped() || plan() || shared_branch_lru(); }
"""


def test_prefix_cache(tmp_path):
    cxx = shutil.which("g++") or shutil.which("clang++")
    if not cxx:
        pytest.skip("no host C++ compiler")
    (tmp_path / "t.cc").write_text(CODE)
    subprocess.run([cxx, "-std=c++17", "-Wall", "-Werror", "-I", str(SRC / "common"), str(tmp_path / "t.cc"), "-o", str(tmp_path / "t")],
                   check=True)
    r = subprocess.run([str(tmp_path / "t")], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout
