// Drafts from the sequence itself, on the host, for a single sequence's decode steps (NEMOCHONK_LOOKUP). Two rules:
//
// pattern: the text repeats with a period, but for numbers that advance by a constant step each time (the rows of a
//   table or of a JSON array, counters, cycles of names). A run of digits is one element whatever its length; the
//   shortest lag at which the whole last period follows the rule is continued.
// copy: the tokens after the latest earlier occurrence of those that end the sequence.
//
// Only guesses: the model's rows verify them like any draft.
#pragma once

#include <cstdint>
#include <vector>

namespace q27::nc {

class Lookup {
 public:
  static constexpr int kMost = 31;
  struct Guess {
    int n = 0;          // tokens
    bool sure = false;  // worth a step without the MTP block's drafts
  };
  // For a sequence S = ids, last (its next token to run); owner: changes whenever ids is not the one of the last call
  // with tokens added. Up to `most` tokens that may follow S, those from the skip-th on (skip: tokens drafted by others).
  Guess guess(const std::vector<int32_t>& ids, int32_t last, uint64_t owner, int skip, int most, int32_t* out);
  // The step ran `skip` other drafts, then n of the last guess; it kept m tokens (its own included).
  void result(int skip, int n, int m);

 private:
  struct Element {
    int32_t token = 0;  // or kNumber
    int32_t digits = 0;
    int64_t value = 0;
  };
  static constexpr int32_t kNumber = -1;
  static constexpr int kDigits = 15;                  // a longer number is no pattern's
  static constexpr int kContext = 4, kTries = 24, kLag = 1024, kLeast = 6;
  static constexpr int kLong = 8, kShort = 3, kMatch = 32, kBits = 18;
  static constexpr int kFirst = 15;                   // the first guess's tokens; twice as many while all are right

  void follow(const std::vector<int32_t>& ids, int32_t last, uint64_t owner);
  void close(const Element& e);
  bool holds(int64_t i, int64_t lag) const;           // element i follows from those one and two lags before it
  int pattern(int skip, int most, int32_t* out) const;
  int copy(const std::vector<int32_t>& ids, int32_t last, int skip, int most, int32_t* out, int* match) const;

  uint64_t owner_ = 0;
  size_t seen_ = 0;                                   // tokens of S in elements_ and open_
  std::vector<Element> elements_;
  std::vector<int32_t> before_;                       // the previous element with the same context, or -1
  std::vector<int32_t> head_;                         // [1 << kBits] the latest element of a context
  Element open_;                                      // the number S ends with (digits 0: none): it may go on
  int open_tokens_ = 0;                               // its tokens
  size_t grams_ = 0;                                  // tokens in latest_
  std::vector<int32_t> latest_[2];                    // [1 << kBits] the latest end of a run of kLong, kShort tokens
  int window_ = kFirst, wait_ = 0, fails_ = 0;
  bool running_ = false;                              // the last guess was right to its end
};

}  // namespace q27::nc
