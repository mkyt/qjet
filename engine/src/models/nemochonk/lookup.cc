#include "lookup.h"

#include <algorithm>

#include "nemochonk.h"

namespace q27::nc {

namespace {
using M = NemoChonk95B;
// Numbers are written in groups of three digits from the right, each a token.
constexpr int32_t kNumbers[1110] = {
#include "numbers.inc"
};
constexpr int kOf[4] = {0, 0, 10, 110}, kTen[4] = {1, 10, 100, 1000};  // where the tokens of n digits start; 10^n
struct Digits {
  std::vector<int16_t> at = std::vector<int16_t>(M::kVocab, -1);  // a token's index in kNumbers, or -1
  Digits() {
    for (int i = 0; i < 1110; i++) at[size_t(kNumbers[i])] = int16_t(i);
  }
};
uint64_t mix(uint64_t h, int64_t x) { return (h ^ uint64_t(x)) * 0x100000001B3ull; }
uint32_t slot(uint64_t h, int bits) { return uint32_t((h * 0x9E3779B97F4A7C15ull) >> (64 - bits)); }
int width(int64_t v) {
  int n = 1;
  while (v >= 10) v /= 10, n++;
  return n;
}
}  // namespace

void Lookup::close(const Element& e) {
  elements_.push_back(e);
  const int64_t n = int64_t(elements_.size());
  int32_t prev = -1;
  if (n >= kContext) {
    uint64_t h = 7;
    for (int64_t i = n - kContext; i < n; i++) h = mix(h, elements_[size_t(i)].token);
    int32_t& at = head_[slot(h, kBits)];
    prev = at, at = int32_t(n - 1);
  }
  before_.push_back(prev);
}

void Lookup::follow(const std::vector<int32_t>& ids, int32_t last, uint64_t owner) {
  if (owner != owner_ || head_.empty() || seen_ > ids.size() + 1) {
    owner_ = owner, seen_ = grams_ = 0;
    elements_.clear(), before_.clear(), open_ = {}, open_tokens_ = 0;
    head_.assign(size_t(1) << kBits, -1);
    for (auto& t : latest_) t.assign(size_t(1) << kBits, -1);
    window_ = kFirst, wait_ = fails_ = 0, running_ = false;
  }
  static const Digits digits;
  for (; seen_ <= ids.size(); seen_++) {
    const int32_t t = seen_ < ids.size() ? ids[seen_] : last;
    if (const int i = t >= 0 && t < M::kVocab ? digits.at[size_t(t)] : -1; i >= 0) {
      const int n = i >= kOf[3] ? 3 : i >= kOf[2] ? 2 : 1;
      open_.token = kNumber, open_.digits += n, open_tokens_++;
      if (open_.digits <= kDigits) open_.value = open_.value * kTen[n] + (i - kOf[n]);
      continue;
    }
    if (open_.digits) close(open_), open_ = {}, open_tokens_ = 0;
    close({t, 0, 0});
  }
}

bool Lookup::holds(int64_t i, int64_t lag) const {
  const Element &a = elements_[size_t(i)], &b = elements_[size_t(i - lag)];
  if (a.token != b.token) return false;
  if (a.token != kNumber) return true;
  const Element& c = elements_[size_t(i - 2 * lag)];
  return c.token == kNumber && std::max({a.digits, b.digits, c.digits}) <= kDigits && a.value - b.value == b.value - c.value;
}

int Lookup::pattern(int skip, int most, int32_t* out) const {
  const int64_t n = int64_t(elements_.size());
  if (n < 3 * kContext) return 0;
  int64_t p = before_[size_t(n - 1)];
  for (int k = 0; k < kTries && p >= 0; k++, p = before_[size_t(p)]) {
    const int64_t lag = n - 1 - p, need = std::max<int64_t>(lag, kLeast);
    if (lag > kLag || need + 2 * lag > n) return 0;
    int64_t i = n - 1;
    while (i >= n - need && holds(i, lag)) i--;
    if (i >= n - need) continue;
    // Go on: element n + j from the ones before it, found or guessed
    std::vector<Element> more;
    auto at = [&](int64_t x) -> const Element& { return x < n ? elements_[size_t(x)] : more[size_t(x - n)]; };
    int got = 0;
    auto put = [&](int32_t t) {
      if (skip > 0) skip--;
      else out[got++] = t;
    };
    for (int64_t j = n; got < most; j++) {
      Element e = at(j - lag);
      if (e.token != kNumber) {
        if (j == n && open_.digits) return 0;  // (the sequence is in a number)
        if (e.token < 0 || e.token >= M::kVocab) return got;  // (an image's)
        put(e.token);
      } else {
        const Element& c = at(j - 2 * lag);
        const int64_t v = 2 * e.value - c.value;
        if (c.token != kNumber || std::max(e.digits, c.digits) > kDigits || v < 0) return got;
        e.digits = std::max(width(v), e.digits > width(e.value) ? e.digits : 0);  // (leading zeros keep the width)
        e.value = v;
        if (e.digits > kDigits) return got;
        int32_t text[kDigits / 3];
        int n3 = (e.digits + 2) / 3;
        int64_t x = v, start = v;
        for (int g = n3, left = e.digits; g-- > 0; x /= 1000, left -= 3) text[g] = kNumbers[kOf[std::min(left, 3)] + x % 1000];
        int from = 0;
        if (j == n && open_.digits) {  // (what is there of it must be how it starts)
          from = open_tokens_;
          for (int g = from; g < n3; g++) start /= 1000;
          if (from > n3 || start != open_.value || open_.digits != e.digits - 3 * (n3 - from)) return 0;
        }
        for (int g = from; g < n3 && got < most; g++) put(text[g]);
      }
      more.push_back(e);
    }
    return got;
  }
  return 0;
}

int Lookup::copy(const std::vector<int32_t>& ids, int32_t last, int skip, int most, int32_t* out, int* match) const {
  const int64_t L = int64_t(ids.size());
  auto S = [&](int64_t i) { return i < L ? ids[size_t(i)] : last; };
  constexpr int kRun[2] = {kLong, kShort};
  int64_t best = -1;
  int longest = 0;
  for (int t = 0; t < 2 && longest < kLong; t++) {
    if (L + 1 < kRun[t]) continue;
    uint64_t h = 7;
    for (int j = 0; j < kRun[t]; j++) h = mix(h, S(L - j));
    const int64_t p = latest_[t][slot(h, kBits)];
    if (p < 0) continue;
    int m = 0;
    while (m < kMatch && p - m >= 0 && S(p - m) == S(L - m)) m++;
    if (m > longest) longest = m, best = p;
  }
  *match = longest;
  int n = 0;
  if (longest >= kShort)
    for (int64_t c = best + 1 + skip; n < most && c <= L && S(c) >= 0 && S(c) < M::kVocab; c++) out[n++] = S(c);
  return n;
}

Lookup::Guess Lookup::guess(const std::vector<int32_t>& ids, int32_t last, uint64_t owner, int skip, int most, int32_t* out) {
  follow(ids, last, owner);
  // (the tokens before S's last: an earlier occurrence ends before it)
  for (; grams_ < ids.size(); grams_++)
    for (int t = 0; t < 2; t++) {
      const int run = t ? kShort : kLong;
      if (grams_ + 1 < size_t(run)) continue;
      uint64_t h = 7;
      for (int j = 0; j < run; j++) h = mix(h, ids[grams_ - size_t(j)]);
      latest_[t][slot(h, kBits)] = int32_t(grams_);
    }
  Guess g;
  if (wait_ > 0) {
    wait_--;
    return g;
  }
  g.n = pattern(0, std::min(most, window_), out);
  if (g.n > skip) {
    g.sure = true;
    return g;
  }
  int match = 0;
  g.n = copy(ids, last, 0, std::min(most, window_), out, &match);
  if (g.n > skip && match >= kMatch) {
    g.sure = true;
    return g;
  }
  if (match < (running_ ? kShort : kLong)) return {};
  g.n = std::min(g.n - skip, most - skip);
  if (g.n <= 0) return {};
  std::copy(out + skip, out + skip + g.n, out);
  return g;
}

void Lookup::result(int skip, int n, int m) {
  if (n <= 0) return void(running_ = m == skip + 1);
  const int took = m - 1 - skip;
  if (took >= 0) {  // (the walk came to the guess)
    if (took >= std::max(2, n / 4)) fails_ = 0;
    else fails_ = std::min(fails_ + 1, 6), wait_ = 1 << fails_;
  }
  running_ = took == n;
  window_ = running_ ? std::min(2 * window_ + 1, int(kMost)) : kFirst;
}

}  // namespace q27::nc
