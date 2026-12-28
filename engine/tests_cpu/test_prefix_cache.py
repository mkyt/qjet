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
  auto refs = [&](int32_t q) { return pool.refs(q); };
  CHECK(list.own_pages(10, refs) == 0);
  pool.unref(a), pool.unref(b);
  CHECK(list.own_pages(10, refs) == 2 && pool.free_pages() == 7);
  list.touch(*list.longest(p, 4));  // ({1, 2} is the oldest now)
  CHECK(save({7}, {}, false) == 0 && list.size() == 2 && !list.longest(p, 3) && list.longest(p, 4));
  CHECK(list.oldest(ring)->pos() == 3 && list.oldest([](const Checkpoint&) { return false; }) == list.end());
  int64_t out[12];
  list.report(out, pool, 5, s.size());
  CHECK(out[4] == 3 && out[5] == 1 && out[6] == 2 && out[7] == 7 && out[8] == 2 && out[9] == 9 && out[10] == 5 && out[11] == 2);
  CHECK(list.evict(pool, s) && list.evict(pool, s) && !list.evict(pool, s) && pool.free_pages() == 9);
  CheckpointList<Moved> own;
  Moved m;
  m.h.hist = {1, 2}, m.h.pt = {3};
  own.add(m);
  CHECK(own.longest(p, 4) && own.same({1, 2}, 2) && own.own_pages(10, [](int32_t) { return uint16_t(1); }) == 1);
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

int main() { return slots() || checkpoints() || plan() || shared_branch_lru(); }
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
