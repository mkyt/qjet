// The routed experts of decode steps, each in VRAM or in pinned host memory (one of them only). A step's kernels compute
// the ones in VRAM; those in host memory are computed by the CPU at the same time: the GPU leaves a layer's choices and
// activations in its mail, a thread here answers with the results and a sequence number the GPU waits for (ops.h
// publish, combine). The results have the same bits wherever an expert is (expert_math.h).
//
// The experts used most move into VRAM between steps: the hottest ones the last steps found in host memory are copied to
// spare slots by the steps' kernels, beside their products (and the coldest ones in VRAM to spare host slots); the next
// step's table then names the new places and the old ones become the spare slots.
#pragma once

#include <atomic>
#include <deque>
#include <memory>
#include <mutex>
#include <condition_variable>
#include <thread>
#include <vector>

#include "column_copies.h"
#include "cpu_experts.h"
#include "ops.h"

namespace q27::nc {

class ExpertTier {
 public:
  struct Places {
    struct Layer {
      ExpertKind kind;
      int64_t up_bytes = 0, bytes = 0;  // an expert's first matrix, both
      int cls = 0;                      // layers of one class have experts of one kind, which trade places
    };
    std::vector<Layer> layers;        // those with experts
    std::vector<uint8_t*> vram, host; // [layers][kExperts] its address there (null: in the other one)
    std::vector<std::vector<uint8_t*>> spare_vram, spare_host;  // [class]
    std::vector<float> uses;          // [layers][kExperts] a token, what to expect at the start
    const uint8_t** tab = nullptr;    // (device) [layers][2][kExperts]
    size_t copies = 0;                // column_copies.h: how many
  };
  ExpertTier(Places p, int threads);
  ~ExpertTier();
  ExpertTier(const ExpertTier&) = delete;
  ExpertTier& operator=(const ExpertTier&) = delete;

  ExpertLink link(int layer) const;   // what the kernels of a layer get
  // Before a step on s of T rows through the layers [first, first + count): moves that are complete take effect.
  void expect(int first, int count, int T, cudaStream_t s);
  MovesLink moves() const { return {list_d_, copied_d_}; }  // what the steps' joined launches copy
  void set_moves(bool on) { moves_ = on; }
  void idle();                        // waits until the thread has answered everything
  void check() const;                 // fails when the GPU gave up waiting
  struct Stats {
    uint64_t in_vram = 0, in_ram = 0, moved = 0;
  };
  const std::vector<uint64_t>& uses() const { return uses_; }  // [layers][kExperts] in all steps (after idle())
  Stats stats() const { return {hits_.load(), misses_.load(), moved_.load()}; }

 private:
  static constexpr int kE = M::kExperts;
  struct Move {
    int hot = 0, cold = 0;            // [layer][expert] indices
    uint8_t *v = nullptr, *h = nullptr;  // the slots they move to
  };
  struct Item {
    int first = 0, count = 0, T = 0;
    bool flip = false;                // the moves in flight take effect before the step
    cudaEvent_t after = nullptr;      // (then: when the steps before it are done)
  };
  void loop();
  void serve(const Item& it);
  void apply();
  void copied();
  void start_moves();
  ColumnCopies::Source copy_source(int expert) const;
  const Places::Layer& layer_of(int expert) const { return p_.layers[size_t(expert / kE)]; }

  Places p_;
  std::unique_ptr<CpuExperts> cpu_;
  std::unique_ptr<ColumnCopies> copies_;
  ExpertMail *mail_ = nullptr, *mail_d_ = nullptr;    // [layers]
  ExpertReply *reply_ = nullptr, *reply_d_ = nullptr;  // [2]
  uint32_t* fail_ = nullptr;          // (mapped) the GPU's give-up flag
  uint32_t* fail_d_ = nullptr;
  uint32_t* tick_d_ = nullptr;        // (device) [layers]: steps published
  std::vector<uint32_t> tick_;
  std::vector<float> prio_;           // [layers][kExperts]
  std::vector<uint64_t> uses_;
  float use_ = 1.f;                   // what a use adds now (grows: the earlier ones halve every kUseHalfLife tokens)
  std::vector<int> wanted_;           // experts the last steps found in host memory
  std::vector<uint8_t> is_wanted_;
  // Moves in flight
  ExpertMoves *list_ = nullptr, *list_d_ = nullptr;
  uint32_t* copied_d_ = nullptr;      // (device) MovesLink::count
  std::vector<Move> moving_;
  enum { kNone, kCopying, kReady, kFlipping };
  std::atomic<int> state_{kNone};
  std::atomic<bool> moves_{true};
  std::atomic<uint64_t> hits_{0}, misses_{0}, moved_{0};
  // The queue
  std::mutex mu_;
  std::condition_variable cv_;
  std::deque<Item> queue_;
  std::atomic<int> pending_{0};
  bool stop_ = false;
  std::thread thread_;
};

}  // namespace q27::nc
