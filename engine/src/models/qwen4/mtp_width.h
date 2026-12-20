#pragma once

#include <algorithm>
#include <array>
#include <cstdint>

namespace q27::qw4 {

// Per-request trials. Hold the layout for a full window so graph captures
// are amortized. Re-probe even workers that stopped verifying drafts.
struct MtpLane {
  int trials = 0, accepted = 0;
  int depth(int limit) const {
    if (trials < 16) return 1;
    return accepted <= 6 ? 0 : accepted >= 14 ? std::min(limit, 2) : 1;
  }
  void record(bool hit) {
    if (trials < 16 && hit) ++accepted;
    if (++trials == 80) *this = {};
  }
};

// One controller per active lane count. Depth d costs one anchor and d drafts
// per lane. Only observations from completed target steps affect the choice.
class MtpWidth {
 public:
  static constexpr int kMaxDepth = 3;

  int choose(int limit, bool allow_zero = false) const {
    const int cap = std::min(limit, kMaxDepth);
    if (cap <= 0 || (!allow_zero && cap == 1)) return cap;
    if (!allow_zero && !current_) return 1;
    if (current_ > cap) return cap;
    if (held_ < 5) return current_;

    // Estimate the cost of anchor-only steps from real trials (including KV upkeep).
    // Probe drafting again after 32 plain steps since acceptance is invisible at depth zero.
    if (!current_ && age_[1] >= 32) return 1;
    if (allow_zero && current_ == 1 && accept_[1] < 0.75f && times_[1].ready() && !times_[0].ready())
      return 0;

    // Sample a deeper chain when first-token agreement rises, or periodically
    // to observe tail acceptance that the current depth cannot measure.
    if (current_ > 0 && current_ < cap && (age_[cap] >= kProbeInterval ||
        (accept_[1] > 0.77f && accept_[1] > last_probe_[cap] + 0.10f))) {
      // Measure the intermediate width on the way up if it is still unknown.
      if (current_ == 1 && cap == 3 && !times_[2].ready()) return 2;
      return cap;
    }

    // Relative step costs from the 32-lane sweep until a width has enough
    // warm observations. Use measured medians to reject scheduling spikes.
    constexpr float prior[] = {0.f, 1.f, 1.30f, 1.55f};
    float base = 1.f;
    for (int d = 1; d <= cap; d++)
      if (times_[d].ready()) {
        base = times_[d].median() / prior[d];
        break;
      }
    float rate[kMaxDepth + 1] = {};
    float tokens = 1.f, survival = 1.f;
    int best = 1;
    if (allow_zero && times_[0].ready()) {
      rate[0] = 1.f / times_[0].median();
      best = 0;
    }
    for (int d = 1; d <= cap; d++) {
      survival *= accept_[d];
      tokens += survival;
      const float cost = times_[d].ready() ? times_[d].median() : base * prior[d];
      rate[d] = tokens / cost;
      if (rate[d] > rate[best]) best = d;
    }
    return rate[best] > rate[current_] * 1.02f ? best : current_;
  }

  void record(int depth, const int32_t* counts, int n, float ms) {
    if (depth != current_) held_ = 0;
    current_ = depth;
    held_ = std::min(held_ + 1, 5);
    // The first step after a change also processes rows kept at the old width.
    if (ms > 0.f && held_ > 1) times_[depth].push(ms);
    int reached = n;
    for (int d = 1; d <= kMaxDepth; d++) {
      if (d > depth) {
        age_[d] = std::min(age_[d] + 1, kProbeInterval);
        continue;
      }
      age_[d] = 0;
      // counts include the target's final token. Estimate conditional
      // acceptance so a shallow step can still update all predicted lengths.
      int accepted = 0;
      for (int z = 0; z < n; z++) accepted += counts[z] > d;
      if (reached) accept_[d] += 0.30f * (float(accepted) / reached - accept_[d]);
      reached = accepted;
    }
    for (int d = 2; d <= depth; d++) last_probe_[d] = accept_[1];
  }

 private:
  static constexpr int kProbeInterval = 128;
  struct Times {
    std::array<float, 7> values{};
    int size = 0, next = 0;
    bool ready() const { return size >= 3; }
    void push(float ms) {
      values[next] = ms;
      next = (next + 1) % int(values.size());
      size = std::min(size + 1, int(values.size()));
    }
    float median() const {
      auto sorted = values;
      std::sort(sorted.begin(), sorted.begin() + size);
      return sorted[size / 2];
    }
  };
  Times times_[kMaxDepth + 1];
  float accept_[kMaxDepth + 1] = {0.f, 0.65f, 0.70f, 0.65f};
  int age_[kMaxDepth + 1] = {};
  int current_ = 1, held_ = 0;
  float last_probe_[kMaxDepth + 1] = {};
};

}  // namespace q27::qw4
