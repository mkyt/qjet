// The routed experts: which are in VRAM and which in pinned host memory (read by the GPU over PCIe), at load time and
// as they are used. Where an expert is does not change any result, only what a step costs.
#include <algorithm>
#include <cmath>
#include <cstdlib>

#include "model.h"

namespace q27 {

namespace {
constexpr int kE = NemoChonkModel::M::kExperts;
constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
}  // namespace

// What VRAM is left after everything else holds experts (the same share of every layer's), pinned host memory the rest.
void NemoChonkModel::place_experts() {
  size_t fr = 0, tot = 0;
  Q27_CUDA(cudaMemGetInfo(&fr, &tot));
  const char* mg = getenv("NEMOCHONK_VRAM_MARGIN_GIB");
  const double margin = mg && *mg ? atof(mg) : 1.0;
  const char* vb = getenv("NEMOCHONK_EXPERTS_VRAM_GIB");
  std::vector<size_t> eb(layers_.size(), 0);
  size_t all = 0, widest = 0;
  for (size_t i = 0; i < layers_.size(); i++) {
    if (!layers_[i].moe) continue;
    moe_.push_back(int(i));
    eb[i] = size_t(layers_[i].ex[0].bytes() + layers_[i].ex[1].bytes());
    all += eb[i] * kE, widest = std::max(widest, eb[i]);
  }
  // (load-time staging: a batch of experts as stored, and tiled)
  const size_t staging = 3 * widest * nc::Weights::kExpertBatch;
  double room = double(fr) - margin * kGiB - double(staging);
  if (vb && *vb) room = std::min(room, atof(vb) * kGiB);
  if (const char* b = getenv("VRAM_BUDGET_GIB"); b && *b)  // (of the whole engine: what the rest took is gone)
    room = std::min(room, atof(b) * kGiB - double(free_at_start_ - std::min(fr, free_at_start_)) - double(staging));
  room = std::max(room, 0.0);
  const double share = std::min(1.0, room / double(all));
  std::vector<int> nv(layers_.size(), 0);
  size_t vram = 0;
  for (int i : moe_) nv[size_t(i)] = std::min(kE, int(share * kE)), vram += eb[size_t(i)] * size_t(nv[size_t(i)]);
  const size_t ram = all - vram;
  expert_vram_ = vram, expert_ram_ = ram;
  log("nemochonk: %.2f GiB of routed experts: %.2f GiB in VRAM, %.2f GiB in pinned host memory", all / kGiB, vram / kGiB,
      ram / kGiB);
  if (ram) {
    host_ram_check(ram, "the routed experts outside VRAM");
    Q27_CUDA(cudaHostAlloc(reinterpret_cast<void**>(&ex_host_), ram, cudaHostAllocMapped));
  }
  const size_t entries = moe_.size() * size_t(kE);
  auto* tab = dalloc_t<const uint8_t*>(2 * entries, "expert table");
  uses_ = dalloc_t<uint32_t>(entries, "expert table");
  Q27_CUDA(cudaMemset(uses_, 0, entries * 4));
  Q27_CUDA(cudaHostAlloc(reinterpret_cast<void**>(&tab_h_), 2 * entries * sizeof(*tab_h_), cudaHostAllocDefault));
  Q27_CUDA(cudaHostAlloc(reinterpret_cast<void**>(&uses_h_), entries * 4, cudaHostAllocDefault));
  seen_.assign(entries, 0), score_.assign(entries, 0.f), in_ram_.assign(entries, 0);
  if (ram && vram) swap_ = static_cast<uint8_t*>(dalloc(widest, "expert table"));
  uint8_t* tiled = nullptr;
  Q27_CUDA(cudaMalloc(&tiled, widest * nc::Weights::kExpertBatch));
  size_t used = 0, l = 0;
  for (int i : moe_) {
    const uint8_t** row = tab_h_ + 2 * size_t(kE) * l;
    Layer& L = layers_[size_t(i)];
    const int n = nv[size_t(i)];
    uint8_t* dev = n ? static_cast<uint8_t*>(dalloc(eb[size_t(i)] * size_t(n), "routed experts")) : nullptr;
    for (int d = 0; d < 2; d++) {
      const size_t b = size_t(L.ex[d].bytes()), off = d ? size_t(L.ex[0].bytes()) : 0;
      for (int e0 = 0; e0 < kE; e0 += nc::Weights::kExpertBatch) {
        const int m = std::min(nc::Weights::kExpertBatch, kE - e0);
        w_->experts(i, d == 1, e0, m, tiled, s_);
        for (int e = e0; e < e0 + m; e++) {
          const uint8_t* src = tiled + size_t(e - e0) * b;
          // (expert e < n in VRAM slot e; the others in host slot e - n of the layer)
          uint8_t* dst = e < n ? dev + size_t(e) * eb[size_t(i)] + off : ex_host_ + used + size_t(e - n) * eb[size_t(i)] + off;
          Q27_CUDA(cudaMemcpyAsync(dst, src, b, e < n ? cudaMemcpyDeviceToDevice : cudaMemcpyDeviceToHost, s_));
          void* dp = dst;
          if (e >= n) Q27_CUDA(cudaHostGetDevicePointer(&dp, dst, 0));
          row[size_t(d) * kE + size_t(e)] = static_cast<const uint8_t*>(dp), in_ram_[l * size_t(kE) + size_t(e)] = e >= n;
        }
        Q27_CUDA(cudaStreamSynchronize(s_));
      }
    }
    used += eb[size_t(i)] * size_t(kE - n);
    L.tab[0] = tab + 2 * size_t(kE) * l, L.tab[1] = L.tab[0] + kE, L.uses = uses_ + size_t(kE) * l;
    l++;
  }
  Q27_CUDA(cudaFree(tiled));
  tab_ = tab;
  Q27_CUDA(cudaMemcpy(tab, tab_h_, 2 * entries * sizeof(*tab_h_), cudaMemcpyHostToDevice));
}

// The router counts each layer's uses on the device; the counts come to the host with a step's tokens (the prompt's
// chunks: with the next synchronization), and rebalance() then exchanges the experts used most outside VRAM with the
// ones used least in it.
void NemoChonkModel::count_uses(int rows) {
  if (!swap_ || !adapt_) return;
  rows_seen_ += rows, steps_seen_++;
  if (rows < kAdaptRows && steps_seen_ < kAdaptSteps) return;
  Q27_CUDA(cudaMemcpyAsync(uses_h_, uses_, moe_.size() * size_t(kE) * 4, cudaMemcpyDeviceToHost, s_));
  uses_pending_ = true;
}

void NemoChonkModel::rebalance() {
  uses_pending_ = false;
  const float keep = std::exp2(-float(rows_seen_) / kAdaptHalfLife);
  const int most = rows_seen_ >= 512 ? kSwapsPrompt : kSwapsStep;
  rows_seen_ = steps_seen_ = 0;
  struct Swap {
    float gain;
    int l, hot, cold;
  };
  std::vector<Swap> todo;
  std::vector<int> ram, vram;
  for (size_t l = 0; l < moe_.size(); l++) {
    ram.clear(), vram.clear();
    float* sc = score_.data() + l * size_t(kE);
    for (int e = 0; e < kE; e++) {
      const size_t at = l * size_t(kE) + size_t(e);
      sc[e] = sc[e] * keep + float(uses_h_[at] - seen_[at]), seen_[at] = uses_h_[at];
      (in_ram_[at] ? ram : vram).push_back(e);
    }
    std::sort(ram.begin(), ram.end(), [&](int a, int b) { return sc[a] > sc[b]; });
    std::sort(vram.begin(), vram.end(), [&](int a, int b) { return sc[a] < sc[b]; });
    for (size_t k = 0; k < std::min(ram.size(), vram.size()); k++) {
      const float gain = sc[ram[k]] - sc[vram[k]];
      if (gain < kSwapGain) break;
      todo.push_back({gain, int(l), ram[k], vram[k]});
    }
  }
  if (todo.empty()) return;
  const size_t n = std::min(todo.size(), size_t(most));
  std::partial_sort(todo.begin(), todo.begin() + long(n), todo.end(), [](const Swap& a, const Swap& b) { return a.gain > b.gain; });
  std::vector<bool> touched(moe_.size());
  for (size_t k = 0; k < n; k++) {
    const Swap& w = todo[k];
    const Layer& L = layers_[size_t(moe_[size_t(w.l)])];
    const uint8_t** row = tab_h_ + 2 * size_t(kE) * size_t(w.l);
    // (an expert's two matrices are next to each other; host addresses are the device's: unified addressing)
    auto *h = const_cast<uint8_t*>(row[w.hot]), *d = const_cast<uint8_t*>(row[w.cold]);
    const size_t b = size_t(L.ex[0].bytes() + L.ex[1].bytes());
    Q27_CUDA(cudaMemcpyAsync(swap_, h, b, cudaMemcpyHostToDevice, s_));
    Q27_CUDA(cudaMemcpyAsync(h, d, b, cudaMemcpyDeviceToHost, s_));
    Q27_CUDA(cudaMemcpyAsync(d, swap_, b, cudaMemcpyDeviceToDevice, s_));
    std::swap(row[w.hot], row[w.cold]), std::swap(row[kE + w.hot], row[kE + w.cold]);
    const size_t at = size_t(w.l) * size_t(kE);
    in_ram_[at + size_t(w.hot)] = 0, in_ram_[at + size_t(w.cold)] = 1;
    touched[size_t(w.l)] = true;
  }
  for (size_t l = 0; l < moe_.size(); l++)
    if (touched[l])
      Q27_CUDA(cudaMemcpyAsync(tab_ + 2 * size_t(kE) * l, tab_h_ + 2 * size_t(kE) * l, 2 * size_t(kE) * sizeof(*tab_h_),
                               cudaMemcpyHostToDevice, s_));
  swaps_ += n;
}

}  // namespace q27
