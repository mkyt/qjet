// The routed experts: which are in VRAM and which in pinned host memory (read by the GPU over PCIe), at load time and
// as they are used (ops.h exchange_experts). Where an expert is does not change any result, only what a step costs.
#include <algorithm>
#include <cstdlib>
#include <future>
#include <numeric>

#include "model.h"

namespace q27 {

namespace {
constexpr int kE = NemoChonkModel::M::kExperts;
constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
// How often the model uses each expert, over texts of many kinds: 255 sqrt(uses a token).
constexpr uint8_t kUses[] = {
#include "expert_uses.inc"
};
float uses_a_token(size_t entry) {  // [layer with experts][expert]
  const float x = entry < sizeof kUses ? float(kUses[entry]) / 255.f : 0.f;
  return x * x;
}
}  // namespace

// What VRAM is left after everything else holds experts (the same share of every layer's: those the model uses most),
// pinned host memory the rest;
// `fr` bytes are left.
NemoChonkModel::Split NemoChonkModel::split_experts(size_t fr) const {
  const char* mg = getenv("NEMOCHONK_VRAM_MARGIN_GIB");
  const double margin = mg && *mg ? atof(mg) : 0.6;
  const char* vb = getenv("NEMOCHONK_EXPERTS_VRAM_GIB");
  Split p;
  p.eb.assign(layers_.size(), 0);
  for (size_t i = 0; i < layers_.size(); i++) {
    if (!layers_[i].moe) continue;
    p.eb[i] = size_t(layers_[i].ex[0].bytes() + layers_[i].ex[1].bytes());
    p.all += p.eb[i] * kE, p.widest = std::max(p.widest, p.eb[i]);
  }
  // (load-time staging: a batch of experts as stored, and tiled)
  // Experts in host memory are the CPU's in a step (expert_tier.h), when it takes their formats; with a few slots free in
  // both memories, for moves: kMost for each of the formats' classes at most, by their layers.
  const char* ce = getenv("NEMOCHONK_CPU_EXPERTS");
  bool tier = (!ce || !*ce || atoi(ce) != 0) && nc::CpuExperts::supported();
  std::vector<std::pair<nc::ExpertKind, int>> classes;  // .. and their layers
  std::vector<size_t> bytes;
  p.cls.assign(layers_.size(), 0);
  int moes = 0;
  for (size_t i = 0; i < layers_.size(); i++) {
    const Layer& L = layers_[i];
    if (!L.moe) continue;
    moes++;
    const nc::ExpertKind k = expert_kind(L);
    tier = tier && (k.gg ? joins(true) && nc::CpuExperts::supported(k) : L.ex[0].mx && L.ex[1].mx && L.ex[0].f == nc::Mx::W4 && L.ex[1].f == nc::Mx::W4);
    size_t c = 0;
    while (c < classes.size() && !(classes[c].first == k)) c++;
    if (c == classes.size()) classes.emplace_back(k, 0), bytes.push_back(p.eb[i]);
    classes[c].second++, p.cls[i] = int(c);
  }
  size_t spare = 0;
  for (size_t c = 0; c < classes.size(); c++) {
    const int n = classes.size() == 1 ? nc::ExpertMoves::kMost : std::max(4, nc::ExpertMoves::kMost * classes[c].second / moes);
    p.spares.push_back({n, bytes[c]}), spare += size_t(n) * bytes[c];
  }
  const size_t staging = 2 * p.widest * nc::Weights::kExpertBatch + (size_t(64) << 20);
  double room = double(fr) - margin * kGiB - double(staging);
  if (vb && *vb) room = std::min(room, atof(vb) * kGiB);
  if (const char* b = getenv("VRAM_BUDGET_GIB"); b && *b)  // (of the whole engine: what the rest took is gone)
    room = std::min(room, atof(b) * kGiB - double(free_at_start_ - std::min(fr, free_at_start_)) - double(staging));
  if (tier && room < double(p.all)) room -= double(spare);
  room = std::max(room, 0.0);
  const double share = std::min(1.0, room / double(p.all));
  p.nv.assign(layers_.size(), 0);
  for (size_t i = 0; i < layers_.size(); i++)
    if (layers_[i].moe) p.nv[i] = std::min(kE, int(share * kE)), p.vram += p.eb[i] * size_t(p.nv[i]);
  p.ram = p.all - p.vram;
  p.tier = tier && p.ram && p.vram;
  p.spare = p.tier ? spare : 0;
  return p;
}

nc::ExpertKind NemoChonkModel::expert_kind(const Layer& L) {
  nc::ExpertKind k;
  k.gg = !L.ex[0].mx && !L.ex[1].mx;
  if (k.gg) k.up = L.ex[0].gt, k.down = L.ex[1].gt;
  return k;
}

void NemoChonkModel::place_experts() {
  w_->free_stage();
  size_t fr = 0, tot = 0;
  Q27_CUDA(cudaMemGetInfo(&fr, &tot));
  for (size_t i = 0; i < layers_.size(); i++)
    if (layers_[i].moe) moe_.push_back(int(i));
  const Split split = split_experts(fr);
  const auto& [eb, nv, cls, spares, all, widest, vram, ram, spare, tier] = split;
  expert_vram_ = vram, expert_ram_ = ram;
  log("nemochonk: %.2f GiB of routed experts: %.2f GiB in VRAM, %.2f GiB in pinned host memory", all / kGiB, vram / kGiB,
      ram / kGiB);
  if (ram) {
    host_ram_check(ram + spare, "the routed experts outside VRAM");
    Q27_CUDA(cudaHostAlloc(reinterpret_cast<void**>(&ex_host_), ram + spare, cudaHostAllocMapped));
    ex_host_bytes_ = ram + spare;
  }
  const size_t entries = moe_.size() * size_t(kE);
  auto* tab = dalloc_t<const uint8_t*>(2 * entries, "expert table");
  std::vector<const uint8_t*> tab_h(2 * entries);
  if (ram && vram && !tier) {
    prio_ = dalloc_t<float>(entries, "expert table"), exchange_ = dalloc_t<nc::Exchange>(moe_.size(), "expert table");
    Q27_CUDA(cudaMemset(prio_, 0, entries * 4));
    Q27_CUDA(cudaMemset(exchange_, 0, moe_.size() * sizeof(nc::Exchange)));
  }
  // Batches of experts are read ahead (one batch while the one before it is tiled and copied to its place).
  constexpr int kB = nc::Weights::kExpertBatch;
  struct Batch {
    int i, d, e0;
  };
  std::vector<Batch> plan;
  size_t sb = 0;
  for (int i : moe_)
    for (int d = 0; d < 2; d++) {
      sb = std::max(sb, size_t(w_->stored_expert_bytes(i, d == 1)) * kB);
      for (int e0 = 0; e0 < kE; e0 += kB) plan.push_back({i, d, e0});
    }
  uint8_t *tiled = nullptr, *raw = nullptr, *host = nullptr;
  Q27_CUDA(cudaMalloc(&tiled, widest * kB));
  Q27_CUDA(cudaMalloc(&raw, sb));
  Q27_CUDA(cudaHostAlloc(reinterpret_cast<void**>(&host), 2 * sb, cudaHostAllocDefault));
  auto read = [&](size_t k) {
    return std::async(std::launch::async,
                      [this, b = plan[k], dst = host + (k & 1) * sb] { w_->read_experts(b.i, b.d == 1, b.e0, kB, dst); });
  };
  std::future<void> ahead = read(0);
  nc::ExpertTier::Places at_;
  at_.tab = tab;
  for (int i : moe_) {
    const Layer& L = layers_[size_t(i)];
    at_.layers.push_back({expert_kind(L), L.ex[0].bytes(), int64_t(eb[size_t(i)]), cls[size_t(i)]});
  }
  at_.vram.assign(entries, nullptr), at_.host.assign(entries, nullptr);
  size_t used = 0, l = 0, at = 0;
  for (int i : moe_) {
    const uint8_t** row = tab_h.data() + 2 * size_t(kE) * l;
    Layer& L = layers_[size_t(i)];
    const int n = nv[size_t(i)];
    // Expert e: VRAM slot slot[e] of the layer, or host slot slot[e] - n
    std::vector<int> order(static_cast<size_t>(kE)), slot(static_cast<size_t>(kE));
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return uses_a_token(l * size_t(kE) + size_t(a)) > uses_a_token(l * size_t(kE) + size_t(b)); });
    std::sort(order.begin(), order.begin() + n), std::sort(order.begin() + n, order.end());
    for (int k = 0; k < kE; k++) slot[size_t(order[size_t(k)])] = k;
    uint8_t* dev = n ? static_cast<uint8_t*>(dalloc(eb[size_t(i)] * size_t(n), "routed experts")) : nullptr;
    for (int d = 0; d < 2; d++) {
      const size_t b = size_t(L.ex[d].bytes()), off = d ? size_t(L.ex[0].bytes()) : 0;
      for (int e0 = 0; e0 < kE; e0 += kB, at++) {
        ahead.get();
        if (at + 1 < plan.size()) ahead = read(at + 1);
        Q27_CUDA(cudaMemcpyAsync(raw, host + (at & 1) * sb, size_t(w_->stored_expert_bytes(i, d == 1)) * kB,
                                 cudaMemcpyHostToDevice, s_));
        w_->tile_experts(i, d == 1, kB, raw, tiled, s_);
        const bool cols = d == 1 && L.ex[1].mx && L.ex[1].f == nc::Mx::W4;  // (what raw held is tiled)
        if (cols) nc::mx_columns(kB, L.ex[1].N, L.ex[1].K, tiled, raw, int64_t(b), s_);
        for (int e = e0; e < e0 + kB; e++) {
          const int k = slot[size_t(e)];
          const uint8_t* src = (cols ? raw : tiled) + size_t(e - e0) * b;
          uint8_t* dst = k < n ? dev + size_t(k) * eb[size_t(i)] + off : ex_host_ + used + size_t(k - n) * eb[size_t(i)] + off;
          Q27_CUDA(cudaMemcpyAsync(dst, src, b, k < n ? cudaMemcpyDeviceToDevice : cudaMemcpyDeviceToHost, s_));
          void* dp = dst;
          if (k >= n) Q27_CUDA(cudaHostGetDevicePointer(&dp, dst, 0));
          row[size_t(d) * kE + size_t(e)] = static_cast<const uint8_t*>(dp);
          if (d == 0) (k < n ? at_.vram : at_.host)[l * size_t(kE) + size_t(e)] = dst;
        }
        Q27_CUDA(cudaStreamSynchronize(s_));
      }
    }
    used += eb[size_t(i)] * size_t(kE - n);
    L.tab[0] = tab + 2 * size_t(kE) * l, L.tab[1] = L.tab[0] + kE, L.at = int(l);
    l++;
  }
  Q27_CUDA(cudaFreeHost(host));
  Q27_CUDA(cudaFree(raw));
  Q27_CUDA(cudaFree(tiled));
  Q27_CUDA(cudaMemcpy(tab, tab_h.data(), 2 * entries * sizeof(tab_h[0]), cudaMemcpyHostToDevice));
  if (!tier) return;
  for (size_t k = 0; k < entries; k++) at_.uses.push_back(uses_a_token(k));
  auto* sv = static_cast<uint8_t*>(dalloc(spare, "routed experts"));
  size_t o = 0;
  for (const auto& [n, bytes] : spares) {
    at_.spare_vram.emplace_back(), at_.spare_host.emplace_back();
    for (int k = 0; k < n; k++, o += bytes) at_.spare_vram.back().push_back(sv + o), at_.spare_host.back().push_back(ex_host_ + ram + o);
  }
  const char* th = getenv("NEMOCHONK_CPU_THREADS");
  const int hw = int(std::thread::hardware_concurrency());
  const int threads = th && *th ? std::max(1, atoi(th)) : std::clamp(hw - 2, 1, 12);
  size_t slot = 0, hosts = 0;
  for (const auto& y : at_.layers)
    if (y.kind.gg) slot = std::max(slot, (nc::ColumnCopies::bytes_of(y.kind.down) + 4095) / 4096 * 4096);
  for (const uint8_t* p : at_.host) hosts += p != nullptr;
  if (slot) {
    // (ordinary memory that only makes it faster: those used most, and what the prefix cache and other programs may want
    // stays free)
    const char* cg = getenv("NEMOCHONK_CPU_COPIES_GIB");
    at_.copies = std::min(hosts, size_t(std::max(0.0, cg && *cg ? atof(cg) : 4.0) * kGiB) / slot);
    const size_t free = std::max(size_t(6) << 30, size_t((opt_.state_cache_gib + 2) * kGiB) + kv_ram_budget());
    while (at_.copies && !host_ram_fits(at_.copies * slot + free)) at_.copies -= (at_.copies + 15) / 16;
    log("nemochonk: %.2f GiB of host memory for copies of %zu of its %zu experts for the CPU", double(at_.copies * slot) / kGiB, at_.copies, hosts);
  }
  tier_ = std::make_unique<nc::ExpertTier>(std::move(at_), threads);
  tier_->set_moves(adapt_);
  log("nemochonk: the CPU computes a step's experts in host memory (%d threads)", threads);
}

std::vector<uint64_t> NemoChonkModel::expert_uses() {
  if (!tier_) return {};
  sync(), tier_->idle();
  return tier_->uses();
}

NemoChonkModel::ExpertStats NemoChonkModel::expert_stats() {
  ExpertStats t;
  if (tier_) {
    sync(), tier_->idle();
    const auto s = tier_->stats();
    t.in_vram = s.in_vram, t.in_ram = s.in_ram, t.moved = s.moved;
    return t;
  }
  if (!exchange_) return t;
  std::vector<nc::Exchange> x(moe_.size());
  sync();
  Q27_CUDA(cudaMemcpy(x.data(), exchange_, x.size() * sizeof(x[0]), cudaMemcpyDeviceToHost));
  for (const nc::Exchange& e : x) t.in_vram += e.uses[0], t.in_ram += e.uses[1], t.moved += e.moved;
  return t;
}

}  // namespace q27
