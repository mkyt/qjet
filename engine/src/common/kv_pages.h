// What the models share of a KV page on the GPU: the arrays it lies in, its copies, and the pool's pages in host memory
// (QJET_KV_RAM_GIB; the bookkeeping is prefix_cache.h's).
#pragma once

#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "common.h"
#include "disk_cache.h"
#include "memory.h"
#include "prefix_cache.h"

namespace q27 {

// An array of the KV cache (a layer's K, say): page p is the `bytes` at base + p * bytes.
struct PagePlane {
  char* base;
  size_t bytes;
};
using PagePlanes = std::vector<PagePlane>;

inline size_t kv_page_bytes(const PagePlanes& planes) {
  size_t n = 0;
  for (const PagePlane& k : planes) n += k.bytes;
  return n;
}

// Page src -> page dst, on s.
inline void copy_kv_page(const PagePlanes& planes, int dst, int src, cudaStream_t s) {
  for (const PagePlane& k : planes)
    Q27_CUDA(cudaMemcpyAsync(k.base + size_t(dst) * k.bytes, k.base + size_t(src) * k.bytes, k.bytes, cudaMemcpyDeviceToDevice, s));
}

// `n` pages from `dev` on <-> host memory, where a page's planes lie one after the other; on s.
inline void copy_kv_run(const PagePlanes& planes, size_t page_bytes, int dev, int n, char* host, bool to_host, cudaStream_t s) {
  for (const PagePlane& k : planes) {
    char* d = k.base + size_t(dev) * k.bytes;
    if (to_host) Q27_CUDA(cudaMemcpy2DAsync(host, page_bytes, d, k.bytes, k.bytes, size_t(n), cudaMemcpyDeviceToHost, s));
    else Q27_CUDA(cudaMemcpy2DAsync(d, k.bytes, host, page_bytes, k.bytes, size_t(n), cudaMemcpyHostToDevice, s));
    host += k.bytes;
  }
}

// The copies of CheckpointList::to_host and restore ({device page, host page} each), done when it returns. Neighbours on
// both sides go in one copy a plane. wall: no run goes on from the page below it to it (Qwen4's first page in host memory).
inline void copy_host_pages(const PagePool& pool, const PagePlanes& planes, const PagePairs& pages, bool to_host, cudaStream_t s,
                            int wall = -1) {
  const size_t bytes = kv_page_bytes(planes);
  for (size_t i = 0, n; i < pages.size(); i += n) {
    char* host = pool.host_page(pages[i].second);
    for (n = 1; i + n < pages.size() && pages[i + n].first == pages[i].first + int(n) && pages[i + n].first != wall &&
                pool.host_page(pages[i + n].second) == host + n * bytes;)
      n++;
    copy_kv_run(planes, bytes, pages[i].first, int(n), host, to_host, s);
  }
  Q27_CUDA(cudaStreamSynchronize(s));
}

// The pool's pages in host memory: as many as QJET_KV_RAM_GIB says, allocated as needed.
inline void init_host_pages(PagePool& pool, size_t page_bytes) {
  constexpr size_t kRoom = size_t(3) << 29;  // (left to the server, beside QJET_RAM_RESERVE_GIB)
  const size_t budget = kv_ram_budget();
  pool.init_host(budget, page_bytes, [](size_t bytes) {
    return host_alloc_optional(bytes, cudaHostAllocDefault, "more checkpoint KV pages (QJET_KV_RAM_GIB)", kRoom);
  });
  if (budget)
    log("prefix cache: up to %.2f GiB of pinned host memory for KV pages (QJET_KV_RAM_GIB, %.2f MiB a page)",
        double(pool.host_bytes()) / double(1 << 30), double(page_bytes) / 1048576.0);
}

inline void free_host_pages(PagePool& pool) {
  for (char* m : pool.host_memory()) cudaFreeHost(m);
}

// Their lines of q27_memory_report; `more`: other KV in host memory.
inline std::string host_pages_report(const PagePool& pool, const char* more = nullptr, size_t more_bytes = 0) {
  if (!pool.host_bytes() && !more_bytes) return "";
  std::string r = "pool\tKV in host RAM\t1\t" + std::to_string(pool.host_bytes() + more_bytes) + "\n";
  if (pool.host_bytes()) r += "item\tKV in host RAM\tcheckpoint KV pages (QJET_KV_RAM_GIB)\t" + std::to_string(pool.host_bytes()) + "\n";
  if (more_bytes) r += std::string("item\tKV in host RAM\t") + more + "\t" + std::to_string(more_bytes) + "\n";
  return r;
}

// The disk cache's access to the pages. copy(p, host, to_host) starts the copy of a device page; sync: DiskCache::Io's.
template <class F, class S>
DiskCache::Io disk_io(const PagePool& pool, size_t page_bytes, size_t slot_bytes, F copy, S sync) {
  DiskCache::Io io;
  io.page_bytes = page_bytes, io.slot_bytes = slot_bytes;
  io.page = [&pool, page_bytes, copy](int p, char* host, bool to_host) {
    if (p < 0) memcpy(host, pool.host_page(p), page_bytes);  // (a save: a page in host memory)
    else copy(p, host, to_host);
  };
  io.sync = sync;
  return io;
}

}  // namespace q27
