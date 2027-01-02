#include "expert_tier.h"

#include <immintrin.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace q27::nc {

namespace {
using Clock = std::chrono::steady_clock;
// Uses (kUseHalfLife's sum) a move has to gain: its bytes, read and written, cost the RAM what about three uses there do.
constexpr float kMoveGain = 2.f;
constexpr auto kSpin = std::chrono::milliseconds(5);  // the threads sleep after this long without a step
}  // namespace

ExpertTier::ExpertTier(Places p, int threads) : p_(std::move(p)) {
  const size_t L = p_.layers.size();
  auto mapped = [](auto*& h, auto*& d, size_t n) {
    Q27_CUDA(cudaHostAlloc(reinterpret_cast<void**>(&h), n * sizeof(*h), cudaHostAllocMapped));
    memset(static_cast<void*>(h), 0, n * sizeof(*h));
    void* q = nullptr;
    Q27_CUDA(cudaHostGetDevicePointer(&q, h, 0));
    d = static_cast<std::remove_reference_t<decltype(d)>>(q);
  };
  mapped(mail_, mail_d_, L), mapped(reply_, reply_d_, 2), mapped(fail_, fail_d_, 4);
  Q27_CUDA(cudaMalloc(&tick_d_, L * 4));
  Q27_CUDA(cudaMemset(tick_d_, 0, L * 4));
  tick_.assign(L, 0), prio_.assign(L * kE, 0.f), uses_.assign(L * kE, 0), is_wanted_.assign(L * kE, 0);
  // (as if a long text had gone before)
  for (size_t i = 0; i < p_.uses.size(); i++) prio_[i] = p_.uses[i] * kUseHalfLife / 0.693f;
  mapped(list_, list_d_, 1);
  for (const Places::Layer& l : p_.layers) list_->bytes = std::max(list_->bytes, l.bytes);
  Q27_CUDA(cudaMalloc(&copied_d_, 8));
  Q27_CUDA(cudaMemset(copied_d_, 0, 8));
  cpu_ = std::make_unique<CpuExperts>(threads);
  if (p_.copies) {
    std::vector<ColumnCopies::Source> first;
    for (size_t i = 0; i < L * kE; i++)
      if (p_.host[i] && ColumnCopies::bytes_of(layer_of(int(i)).kind.down)) first.push_back(copy_source(int(i)));
    std::stable_sort(first.begin(), first.end(), [&](const auto& a, const auto& b) { return prio_[size_t(a.expert)] > prio_[size_t(b.expert)]; });
    size_t slot = 0;
    for (const Places::Layer& l : p_.layers) slot = std::max(slot, ColumnCopies::bytes_of(l.kind.down));
    copies_ = std::make_unique<ColumnCopies>(L * kE, p_.copies, slot, first, threads);
  }
  thread_ = std::thread([this] { loop(); });
}

ExpertTier::~ExpertTier() {
  {
    std::lock_guard<std::mutex> g(mu_);
    stop_ = true;
  }
  cv_.notify_all();
  thread_.join();
  cudaFree(tick_d_), cudaFree(copied_d_);
  cudaFreeHost(list_), cudaFreeHost(mail_), cudaFreeHost(reply_), cudaFreeHost(fail_);
}

ColumnCopies::Source ExpertTier::copy_source(int expert) const {
  const Places::Layer& l = layer_of(expert);
  return {expert, l.kind.down, p_.host[size_t(expert)] + l.up_bytes};
}

ExpertLink ExpertTier::link(int layer) const {
  ExpertLink k;
  k.mail = mail_d_ + layer, k.reply = reply_d_ + layer % 2, k.tick = tick_d_ + layer, k.fail = fail_d_;
  return k;
}

void ExpertTier::expect(int first, int count, int T, cudaStream_t s) {
  Item it;
  it.first = first, it.count = count, it.T = T;
  if (state_.load(std::memory_order_acquire) == kReady) {
    PlacePatch patch;
    for (const Move& m : moving_) {
      patch.add(m.hot, m.v, layer_of(m.hot).up_bytes);
      void* d = nullptr;
      Q27_CUDA(cudaHostGetDevicePointer(&d, m.h, 0));
      patch.add(m.cold, static_cast<const uint8_t*>(d), layer_of(m.cold).up_bytes);
    }
    patch_places(patch, p_.tab, s);
    it.flip = true;
    state_.store(kFlipping, std::memory_order_relaxed);
  }
  {
    std::lock_guard<std::mutex> g(mu_);
    queue_.push_back(it);
    pending_.fetch_add(1, std::memory_order_release);
  }
  cv_.notify_one();
}

void ExpertTier::idle() {
  while (pending_.load(std::memory_order_acquire) > 0) _mm_pause();
}

void ExpertTier::check() const {
  const volatile uint32_t* f = fail_;
  if (!f[0]) return;
  const ExpertMail& m = mail_[f[1]];
  // (not a failed check, after which an engine goes on: this one has to start again)
  throw std::runtime_error("nemochonk: the GPU waited in vain for the experts on the CPU (layer " + std::to_string(f[1]) + ", step " +
                       std::to_string(f[2]) + ": answered " + std::to_string(f[3]) + ", now " +
                       std::to_string(reply_[f[1] % 2].tick[f[1]]) + "; mail " + std::to_string(m.tick) + ", read " +
                       std::to_string(tick_[f[1]]) + "; steps waiting " + std::to_string(pending_.load()) + ", moves " +
                       std::to_string(state_.load()) + ")");
}

void ExpertTier::loop() {
  auto last = Clock::now();
  for (;;) {
    if (pending_.load(std::memory_order_acquire) == 0) {
      copied();
      if (Clock::now() - last < kSpin) {
        _mm_pause();
        std::lock_guard<std::mutex> g(mu_);
        if (stop_) return;
        continue;
      }
      cpu_->active(false);
      std::unique_lock<std::mutex> g(mu_);
      cv_.wait(g, [&] { return stop_ || !queue_.empty(); });
      if (stop_) return;
      g.unlock();
      cpu_->active(true);
      last = Clock::now();
      continue;
    }
    Item it;
    {
      std::lock_guard<std::mutex> g(mu_);
      it = queue_.front();
      queue_.pop_front();
    }
    serve(it);
    pending_.fetch_sub(1, std::memory_order_release);
    last = Clock::now();
  }
}

void ExpertTier::copied() {
  if (state_.load(std::memory_order_relaxed) == kCopying &&
      reinterpret_cast<std::atomic<uint32_t>*>(&list_->done)->load(std::memory_order_acquire) == list_->goal)
    state_.store(kReady, std::memory_order_release);
}

// The moves in flight are done: the tables of the step that follows name the new places. (The old ones are free for the
// next moves: the kernels that copy those come after this step's first, which waited for the steps before.)
void ExpertTier::apply() {
  for (const Move& m : moving_) {
    const size_t c = size_t(layer_of(m.hot).cls);
    p_.spare_host[c].push_back(p_.host[size_t(m.hot)]), p_.spare_vram[c].push_back(p_.vram[size_t(m.cold)]);
    p_.vram[size_t(m.hot)] = m.v, p_.host[size_t(m.hot)] = nullptr;
    p_.host[size_t(m.cold)] = m.h, p_.vram[size_t(m.cold)] = nullptr;
    if (copies_) copies_->drop(m.hot), copies_->add(copy_source(m.cold));
  }
  moved_ += moving_.size();
  moving_.clear();
  state_.store(kNone, std::memory_order_relaxed);
}

void ExpertTier::serve(const Item& it) {
  if (it.flip) apply();
  use_ *= std::exp2(float(it.T) / kUseHalfLife * (it.count > 1 ? 1.f : 0.f));
  if (use_ > 1e30f) {
    for (float& x : prio_) x /= use_;
    use_ = 1.f;
  }
  constexpr int kA = M::kExpertsUsed;
  const int A = it.T * kA;
  CpuJob jobs[kStepRows * kA];
  const int8_t* q[kStepRows * kA];
  const uint8_t* e[kStepRows * kA];
  const float* d[kStepRows * kA];
  float* out[kStepRows * kA];
  for (int l = it.first; l < it.first + it.count; l++) {
    ExpertMail& m = mail_[l];
    ExpertReply& r = reply_[l % 2];
    const uint32_t want = ++tick_[size_t(l)];
    const auto t0 = Clock::now();
    uint32_t tick;
    for (int k = 0; int32_t((tick = reinterpret_cast<std::atomic<uint32_t>*>(&m.tick)->load(std::memory_order_acquire)) - want) < 0; k++) {
      _mm_pause();
      if (k % 4096 == 4095 && Clock::now() - t0 > std::chrono::seconds(20)) return;  // (the step never ran)
    }
    // The GPU waits for a reply only when it needs one: with all of a layer's experts in VRAM it may have published the
    // layer's next step before this thread came to read this one (the MTP block runs several times in a row).
    if (tick != want) continue;
    // (a copy: the next step may be written over it even now, and then nobody waits for this one's reply)
    int32_t ids[kStepRows * kA];
    std::copy(m.ids, m.ids + A, ids);
    int n = 0, rows = 0, hits = 0;
    int job_of[kE];
    const size_t base = size_t(l) * kE;
    // (the assignments of an expert next to each other: counted, then placed)
    int cnt[kE] = {};
    for (int a = 0; a < A; a++) {
      const int x = ids[a];
      prio_[base + size_t(x)] += use_, uses_[base + size_t(x)]++;
      if (cnt[x]++ == 0) {
        if (!p_.host[base + size_t(x)]) hits++;
        else job_of[x] = n, jobs[n++].up = p_.host[base + size_t(x)];
        if (p_.host[base + size_t(x)] && !is_wanted_[base + size_t(x)])
          is_wanted_[base + size_t(x)] = 1, wanted_.push_back(int(base) + x);
      }
    }
    if (n) {
      for (int a = 0; a < A; a++) {
        const int x = ids[a];
        if (!p_.host[base + size_t(x)] || cnt[x] < 0) continue;
        CpuJob& j = jobs[job_of[x]];
        const Places::Layer& at = p_.layers[size_t(l)];
        j.kind = at.kind, j.down = j.up + at.up_bytes, j.cols = copies_ ? copies_->at(base + size_t(x)) : nullptr, j.n = cnt[x], j.q = q + rows, j.e = e + rows, j.d = d + rows, j.out = out + rows;
        for (int b = a; b < A; b++)
          if (ids[b] == x) q[rows] = m.q[b / kA], e[rows] = m.e[b / kA], d[rows] = m.d[b / kA], out[rows++] = r.y[b];
        cnt[x] = -1;
      }
      cpu_->run(jobs, n);
      reinterpret_cast<std::atomic<uint32_t>*>(&r.tick[l])->store(want, std::memory_order_release);
    }
    hits_ += uint64_t(hits), misses_ += uint64_t(n);
  }
  copied();
  if (state_.load(std::memory_order_relaxed) == kNone && moves_) start_moves();
}

void ExpertTier::start_moves() {
  // (those that came to VRAM with the last moves are wanted no more)
  wanted_.erase(std::remove_if(wanted_.begin(), wanted_.end(), [&](int i) {
    if (p_.host[size_t(i)]) return false;
    is_wanted_[size_t(i)] = 0;
    return true;
  }), wanted_.end());
  if (wanted_.empty()) return;
  auto hotter = [&](int a, int b) { return prio_[size_t(a)] > prio_[size_t(b)]; };
  for (size_t c = 0; c < p_.spare_vram.size() && moving_.size() < size_t(ExpertMoves::kMost); c++) {
    std::vector<uint8_t*>&free_vram = p_.spare_vram[c], &free_host = p_.spare_host[c];
    // (the class's among those wanted, next to each other)
    const auto first = wanted_.begin(), end = std::partition(first, wanted_.end(), [&](int i) { return size_t(layer_of(i).cls) == c; });
    const size_t most = std::min({free_vram.size(), free_host.size(), size_t(end - first), size_t(ExpertMoves::kMost) - moving_.size()});
    if (!most) continue;
    std::partial_sort(first, first + std::ptrdiff_t(most), end, hotter);
    // The coldest experts in VRAM, as many (a heap of the lowest: its top the highest of them).
    std::vector<std::pair<float, int>> cold;
    for (size_t l = 0; l < p_.layers.size(); l++) {
      if (size_t(p_.layers[l].cls) != c) continue;
      for (size_t i = l * kE; i < (l + 1) * kE; i++) {
        if (!p_.vram[i] || (cold.size() == most && prio_[i] >= cold.front().first)) continue;
        if (cold.size() == most) std::pop_heap(cold.begin(), cold.end()), cold.pop_back();
        cold.emplace_back(prio_[i], int(i));
        std::push_heap(cold.begin(), cold.end());
      }
    }
    std::sort(cold.begin(), cold.end());
    for (size_t k = 0; k < most && k < cold.size(); k++) {
      if (prio_[size_t(wanted_[k])] <= cold[k].first + std::max(cold[k].first, kMoveGain * use_)) break;
      Move m;
      m.hot = wanted_[k], m.cold = cold[k].second;
      m.v = free_vram.back(), m.h = free_host.back();
      free_vram.pop_back(), free_host.pop_back();
      const size_t i = moving_.size();
      void *hot = nullptr, *host = nullptr;
      Q27_CUDA(cudaHostGetDevicePointer(&hot, p_.host[size_t(m.hot)], 0));
      Q27_CUDA(cudaHostGetDevicePointer(&host, m.h, 0));
      list_->hot[i] = static_cast<const uint8_t*>(hot), list_->vram[i] = m.v;
      list_->cold[i] = p_.vram[size_t(m.cold)], list_->host[i] = static_cast<uint8_t*>(host);
      list_->size[i] = layer_of(m.hot).bytes;
      moving_.push_back(m);
    }
  }
  for (int i : wanted_) is_wanted_[size_t(i)] = 0;
  wanted_.clear();
  if (moving_.empty()) return;
  list_->chunks = uint32_t(moving_.size()) * uint32_t(ExpertMoves::chunks_of(list_->bytes));
  state_.store(kCopying, std::memory_order_relaxed);
  auto* goal = reinterpret_cast<std::atomic<uint32_t>*>(&list_->goal);
  goal->store(goal->load(std::memory_order_relaxed) + list_->chunks, std::memory_order_release);
}

}  // namespace q27::nc
