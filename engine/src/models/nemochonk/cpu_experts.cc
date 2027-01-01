#include "cpu_experts.h"

#include <immintrin.h>

#include <algorithm>
#include <cstring>
#ifdef _MSC_VER
#include <intrin.h>
#endif

#include "cpu_gguf.h"
#include "expert_math.h"
#include "mx.h"
#include "nemochonk.h"

#if defined(__GNUC__) || defined(__clang__)
#define NC_TARGET(x) __attribute__((target(x)))
#else
#define NC_TARGET(x)
#endif

namespace q27::nc {
namespace {

using M = NemoChonk95B;
constexpr float kTanhP[7] = {NC_TANH_P}, kTanhQ[4] = {NC_TANH_Q};
constexpr int kSegSteps = mx_seg(Mx::W4) / 32;
constexpr int kUpTiles = M::kExpertInter / 16;
constexpr int kUpChunk = 16;                // tiles a piece of work
constexpr int kUpChunks = kUpTiles / kUpChunk, kDownChunks = M::kLatent / kColRows;
constexpr int kGgUp = 8, kGgDown = 2;       // .. of GGUF types: tiles of either matrix
constexpr int kGgCols = M::kLatent / kGgColRows;  // .. by columns
constexpr int kColsMost = 6;                // rows of activations up to which that is the faster way
static_assert(kGgUp % 2 == 0 && kGgUp <= kUpChunk);

struct Cpu {
  bool avx2 = false, vnni = false;
  Cpu() {
#ifdef _MSC_VER
    int r[4];
    __cpuid(r, 0);
    const int top = r[0];
    __cpuidex(r, 1, 0);
    const bool fma = r[2] & (1 << 12), os = r[2] & (1 << 27);
    if (top < 7 || !os || (_xgetbv(0) & 6) != 6) return;
    __cpuidex(r, 7, 0);
    avx2 = fma && (r[1] & (1 << 5)) && (r[1] & (1 << 3));  // (and BMI1)
    if (r[0] >= 1) __cpuidex(r, 7, 1), vnni = avx2 && (r[0] & (1 << 4));
#else
    __builtin_cpu_init();
    avx2 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("bmi");
    vnni = avx2 && __builtin_cpu_supports("avxvnni");
#endif
  }
};
const Cpu& cpu() {
  static const Cpu c;
  return c;
}

// An activation row, its blocks' values in the order of a tile's bytes, and what the products need of its blocks.
struct ActRow {
  alignas(32) int8_t q[M::kExpertInter];
  int32_t off[M::kExpertInter / 32];  // 12 x the block's sum (the weights are read as value + 12)
  float s[M::kExpertInter / 32];
  uint32_t some[M::kExpertInter / 32];  // its values other than 0 (bits, in that order)
};

inline float scale_of(uint8_t e) {
  const uint32_t u = uint32_t(e) << 23;
  float f;
  memcpy(&f, &u, 4);
  return f;
}

NC_TARGET("avx2,fma") void prepare(const int8_t* q, const uint8_t* e, int b0, int b1, ActRow& a) {
  // Values 0-3 16-19 4-7 20-23 | 8-11 24-27 12-15 28-31 of a block (mx.h: the lanes' fragments).
  const __m256i at = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
  const __m256i one8 = _mm256_set1_epi8(1), one16 = _mm256_set1_epi16(1);
  for (int b = b0; b < b1; b++) {
    const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + b * 32));
    _mm256_store_si256(reinterpret_cast<__m256i*>(a.q + b * 32), _mm256_permutevar8x32_epi32(v, at));
    const __m256i s = _mm256_madd_epi16(_mm256_maddubs_epi16(one8, v), one16);
    __m128i t = _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
    t = _mm_hadd_epi32(t, t), t = _mm_hadd_epi32(t, t);
    a.off[b] = 12 * _mm_cvtsi128_si32(t);
    a.s[b] = scale_of(e[b]);
    a.some[b] = ~uint32_t(_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(a.q + b * 32)), _mm256_setzero_si256())));
  }
}

// The sums of eight registers' values, in order.
NC_TARGET("avx2,fma") inline __m256i sums8(const __m256i* d) {
  const __m256i a = _mm256_hadd_epi32(_mm256_hadd_epi32(d[0], d[1]), _mm256_hadd_epi32(d[2], d[3]));
  const __m256i b = _mm256_hadd_epi32(_mm256_hadd_epi32(d[4], d[5]), _mm256_hadd_epi32(d[6], d[7]));
  return _mm256_add_epi32(_mm256_permute2x128_si256(a, b, 0x20), _mm256_permute2x128_si256(a, b, 0x31));
}

struct Maddubs {
  NC_TARGET("avx2,fma") static inline __m256i dot(__m256i u, __m256i s) {  // (at most 2 x 24 x 127: no saturation)
    return _mm256_madd_epi16(_mm256_maddubs_epi16(u, s), _mm256_set1_epi16(1));
  }
};

// Tile `w` (16 rows) by one activation row -> out[16]. A register holds rows r (low nibbles) and r + 8 of a block.
#define NC_TILE_BODY(DOT)                                                                                          \
  const int steps = K / 32;                                                                                        \
  const uint8_t* ws = w + int64_t(steps) * 256;                                                                    \
  const __m256i lut = _mm256_broadcastsi128_si256(_mm_setr_epi8(12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0)); \
  const __m256i low = _mm256_set1_epi8(15), byte = _mm256_set1_epi32(255);                                         \
  __m256 t0 = _mm256_setzero_ps(), t1 = t0;                                                                        \
  for (int s0 = 0; s0 < steps; s0 += kSegSteps) {                                                                  \
    __m256 c0 = _mm256_setzero_ps(), c1 = c0;                                                                      \
    for (int st = s0; st < std::min(steps, s0 + kSegSteps); st++) {                                                \
      const uint8_t* c = w + int64_t(st) * 256;                                                                    \
      _mm_prefetch(reinterpret_cast<const char*>(c + 1024), _MM_HINT_T0);                                          \
      _mm_prefetch(reinterpret_cast<const char*>(c + 1088), _MM_HINT_T0);                                          \
      _mm_prefetch(reinterpret_cast<const char*>(c + 1152), _MM_HINT_T0);                                          \
      _mm_prefetch(reinterpret_cast<const char*>(c + 1216), _MM_HINT_T0);                                          \
      const __m256i x = _mm256_load_si256(reinterpret_cast<const __m256i*>(a.q + st * 32));                        \
      __m256i lo[8], hi[8];                                                                                        \
      for (int r = 0; r < 8; r++) {                                                                                \
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(c + r * 32));                        \
        lo[r] = DOT(_mm256_shuffle_epi8(lut, _mm256_and_si256(v, low)), x);                                        \
        hi[r] = DOT(_mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(v, 4), low)), x);                  \
      }                                                                                                            \
      const __m256i off = _mm256_set1_epi32(a.off[st]);                                                            \
      const __m256 as = _mm256_set1_ps(a.s[st]);                                                                   \
      const __m128i sh = _mm_cvtsi32_si128(8 * (st % 4));                                                          \
      const __m256i* e = reinterpret_cast<const __m256i*>(ws + st / 4 * 64);                                       \
      const __m256i e0 = _mm256_and_si256(_mm256_srl_epi32(_mm256_loadu_si256(e), sh), byte);                      \
      const __m256i e1 = _mm256_and_si256(_mm256_srl_epi32(_mm256_loadu_si256(e + 1), sh), byte);                  \
      const __m256 f0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(sums8(lo), off));                                      \
      const __m256 f1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(sums8(hi), off));                                      \
      c0 = _mm256_fmadd_ps(f0, _mm256_mul_ps(_mm256_castsi256_ps(_mm256_slli_epi32(e0, 23)), as), c0);             \
      c1 = _mm256_fmadd_ps(f1, _mm256_mul_ps(_mm256_castsi256_ps(_mm256_slli_epi32(e1, 23)), as), c1);             \
    }                                                                                                              \
    t0 = _mm256_add_ps(t0, c0), t1 = _mm256_add_ps(t1, c1);                                                        \
  }                                                                                                                \
  _mm256_storeu_ps(out, t0), _mm256_storeu_ps(out + 8, t1);

NC_TARGET("avx2,fma") void tile_avx2(const uint8_t* w, int K, const ActRow& a, float* out) { NC_TILE_BODY(Maddubs::dot) }
#define NC_VNNI(u, s) _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), u, s)
NC_TARGET("avx2,fma,avxvnni") void tile_vnni(const uint8_t* w, int K, const ActRow& a, float* out) { NC_TILE_BODY(NC_VNNI) }

void rows(const uint8_t* w, int K, int t0, int t1, const ActRow& a, float* out) {
  const int64_t tb = mx_tile_bytes(Mx::W4, K);
  const auto f = cpu().vnni ? tile_vnni : tile_avx2;
  for (int t = t0; t < t1; t++) f(w + t * tb, K, a, out + (t - t0) * 16);
}

// 128 rows by columns (mx.h) by an activation row of values >= 0 -> out[128]: the columns of the values other than 0
// only. The activation function leaves about one in seven, so most of the matrix is not read from memory, whose
// bandwidth is what an expert costs. The blocks' sums and their order are the tiles' above.
NC_TARGET("avx2,fma,bmi") void columns(const uint8_t* w, int K, const ActRow& a, float* out) {
  const __m256i lut = _mm256_broadcastsi128_si256(_mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12));
  const __m256i low = _mm256_set1_epi8(15);
  constexpr int kG = kColRows / 8, kAhead = 4, kPairs = 10;  // (10 x 2 x 12 x 127 fit 16 bits)
  const int steps = K / 32;
  __m256 t[kG], c[kG];
  for (auto& v : t) v = _mm256_setzero_ps();
  auto fetch = [&](int b) NC_TARGET("avx2,fma,bmi") {
    if (b >= steps || !a.some[b]) return;
    const char* p = reinterpret_cast<const char*>(w) + int64_t(b) * kColRecord;
    _mm_prefetch(p, _MM_HINT_T0), _mm_prefetch(p + 64, _MM_HINT_T0);
    for (uint32_t m = a.some[b]; m; m &= m - 1) _mm_prefetch(p + 128 + 64 * _tzcnt_u32(m), _MM_HINT_T0);
  };
  for (int b = 0; b < kAhead; b++) fetch(b);
  for (int s0 = 0; s0 < steps; s0 += kSegSteps) {
    for (auto& v : c) v = _mm256_setzero_ps();
    for (int b = s0; b < std::min(steps, s0 + kSegSteps); b++) {
      fetch(b + kAhead);
      const uint8_t* p = w + int64_t(b) * kColRecord;
      uint32_t m = a.some[b];
      if (!m) continue;  // (adds 0)
      __m256i sum[kG];
      for (auto& v : sum) v = _mm256_setzero_si256();
      while (m) {
        // h[g][n][u]: the low / high nibbles (rows r, r + 8) of the tiles 4 g + u, 4 g + u + 2
        __m256i h[2][2][2];
        for (auto& g : h)
          for (auto& n : g) n[0] = n[1] = _mm256_setzero_si256();
        for (int k = 0; k < kPairs && m; k++) {
          const int i = int(_tzcnt_u32(m));
          m &= m - 1;
          const int j = m ? int(_tzcnt_u32(m)) : i, qj = m ? a.q[b * 32 + j] : 0;
          m &= m - 1;
          const __m256i q = _mm256_set1_epi16(short(a.q[b * 32 + i] | qj << 8));
          for (int g = 0; g < 2; g++) {
            const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 128 + 64 * i + 32 * g));
            const __m256i y = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 128 + 64 * j + 32 * g));
            for (int n = 0; n < 2; n++) {
              const __m256i u = _mm256_shuffle_epi8(lut, _mm256_and_si256(n ? _mm256_srli_epi16(x, 4) : x, low));
              const __m256i v = _mm256_shuffle_epi8(lut, _mm256_and_si256(n ? _mm256_srli_epi16(y, 4) : y, low));
              h[g][n][0] = _mm256_add_epi16(h[g][n][0], _mm256_maddubs_epi16(q, _mm256_unpacklo_epi8(u, v)));
              h[g][n][1] = _mm256_add_epi16(h[g][n][1], _mm256_maddubs_epi16(q, _mm256_unpackhi_epi8(u, v)));
            }
          }
        }
        for (int g = 0; g < 2; g++)
          for (int n = 0; n < 2; n++)
            for (int u = 0; u < 2; u++) {
              __m256i &x = sum[2 * (4 * g + u) + n], &y = sum[2 * (4 * g + u + 2) + n];
              x = _mm256_add_epi32(x, _mm256_cvtepi16_epi32(_mm256_castsi256_si128(h[g][n][u])));
              y = _mm256_add_epi32(y, _mm256_cvtepi16_epi32(_mm256_extracti128_si256(h[g][n][u], 1)));
            }
      }
      const __m256 as = _mm256_set1_ps(a.s[b]);
      for (int g = 0; g < kG; g++) {
        const __m256i e = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p + 8 * g)));
        c[g] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum[g]), _mm256_mul_ps(_mm256_castsi256_ps(_mm256_slli_epi32(e, 23)), as), c[g]);
      }
    }
    for (int g = 0; g < kG; g++) t[g] = _mm256_add_ps(t[g], c[g]);
  }
  for (int g = 0; g < kG; g++) _mm256_storeu_ps(out + 8 * g, t[g]);
}

// The activation function of 32 values (ops.cu relu2f) -> v, and the largest result.
NC_TARGET("avx2,fma") inline float relu2_32(const float* x, __m256* v) {
  __m256 mx = _mm256_setzero_ps();
  const __m256 zero = _mm256_setzero_ps();
  for (int i = 0; i < 4; i++) {
    const __m256 t = _mm256_loadu_ps(x + 8 * i);
    const __m256 pos = _mm256_cmp_ps(t, zero, _CMP_GT_OQ);
    const __m256 y = _mm256_min_ps(_mm256_mul_ps(t, _mm256_set1_ps(0.0625f)), _mm256_set1_ps(kTanhMax)), z = _mm256_mul_ps(y, y);
    __m256 p = _mm256_set1_ps(kTanhP[0]), d = _mm256_set1_ps(kTanhQ[0]);
    for (int k = 1; k < 7; k++) p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(kTanhP[k]));
    for (int k = 1; k < 4; k++) d = _mm256_fmadd_ps(d, z, _mm256_set1_ps(kTanhQ[k]));
    const __m256 r = _mm256_mul_ps(_mm256_set1_ps(16.f), _mm256_div_ps(_mm256_mul_ps(p, y), d));
    v[i] = _mm256_and_ps(_mm256_mul_ps(r, r), pos), mx = _mm256_max_ps(mx, v[i]);
  }
  __m128 m = _mm_max_ps(_mm256_castps256_ps128(mx), _mm256_extractf128_ps(mx, 1));
  m = _mm_max_ps(m, _mm_movehl_ps(m, m)), m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
  return _mm_cvtss_f32(m);
}
NC_TARGET("avx2,fma") inline void pack_block(const __m256i* c, int8_t* q) {
  const __m256i a = _mm256_packs_epi32(c[0], c[1]), b = _mm256_packs_epi32(c[2], c[3]);
  const __m256i o = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(a, b), _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
  _mm256_storeu_si256(reinterpret_cast<__m256i*>(q), o);
}
// Then a q8_1 block (common/q8_1.cuh): halves away from zero, of values >= 0; its factor as the products use it.
NC_TARGET("avx2,fma,f16c") void relu2_block_q8(const float* x, int8_t* q, float* d16) {
  __m256 v[4];
  const float most = relu2_32(x, v), d = most / 127.f;
  __m256i c[4];
  for (int i = 0; i < 4; i++) {
    const __m256 y = most == 0.f ? _mm256_setzero_ps() : _mm256_div_ps(v[i], _mm256_set1_ps(d));
    const __m256 t = _mm256_round_ps(y, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
    const __m256 up = _mm256_and_ps(_mm256_cmp_ps(_mm256_sub_ps(y, t), _mm256_set1_ps(0.5f), _CMP_GE_OQ), _mm256_set1_ps(1.f));
    c[i] = _mm256_cvttps_epi32(_mm256_add_ps(t, up));
  }
  pack_block(c, q);
  *d16 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtps_ph(_mm_set_ss(d), _MM_FROUND_TO_NEAREST_INT)));
}
// Then an int8 block (mx.cuh store_mi8).
NC_TARGET("avx2,fma") void relu2_block(const float* x, int8_t* q, uint8_t* e) {
  __m256 v[4];
  const float most = relu2_32(x, v);
  uint32_t u;
  memcpy(&u, &most, 4);
  const int s = std::min(std::max(int(u >> 23) - 6, 1), 253);
  const __m256 inv = _mm256_set1_ps(scale_of(uint8_t(254 - s)));
  __m256i c[4];
  for (int i = 0; i < 4; i++) c[i] = _mm256_cvtps_epi32(_mm256_mul_ps(v[i], inv));  // (0 .. 128)
  pack_block(c, q);
  *e = uint8_t(s);
}

}  // namespace

struct CpuExperts::Work {
  struct Row {
    ActRow in, mid;
  };
  const CpuJob* jobs = nullptr;
  int n = 0, up = 0, down = 0;       // jobs; the pieces of one
  std::vector<int> first;            // a job's first row in `rows`
  std::vector<Row*> rows;
  std::vector<std::unique_ptr<Row>> own;
  std::unique_ptr<std::atomic<int>[]> left;  // up pieces of a job not done
  int room = 0;
  std::atomic<int> next{0}, done{0};
};

CpuExperts::CpuExperts(int threads) : work_(new Work) {
  for (int i = 1; i < threads; i++) pool_.emplace_back([this] { loop(); });
}

CpuExperts::~CpuExperts() {
  {
    std::lock_guard<std::mutex> g(mu_);
    stop_ = true;
  }
  cv_.notify_all();
  for (auto& t : pool_) t.join();
  delete work_;
}

bool CpuExperts::supported() { return cpu().avx2; }
bool CpuExperts::supported(const ExpertKind& k) { return supported() && (!k.gg || (gg_cpu_supported(k.up) && gg_cpu_supported(k.down))); }

void CpuExperts::active(bool on) {
  if (active_.load(std::memory_order_relaxed) == on) return;
  {
    std::lock_guard<std::mutex> g(mu_);
    active_ = on;
  }
  if (on) cv_.notify_all();
}

void CpuExperts::loop() {
  uint64_t seen = 0;
  for (;;) {
    while (epoch_.load(std::memory_order_acquire) == seen) {
      if (stop_) return;
      if (active_.load(std::memory_order_relaxed)) {
        _mm_pause();
      } else {
        std::unique_lock<std::mutex> g(mu_);
        cv_.wait(g, [&] { return stop_ || active_ || epoch_.load(std::memory_order_acquire) != seen; });
      }
    }
    // (busy_ keeps the work alive; a thread that comes after its end finds the next epoch)
    busy_.fetch_add(1);
    seen = epoch_.load(std::memory_order_acquire);
    if (seen % 2) help(*work_);
    busy_.fetch_sub(1, std::memory_order_release);
  }
}

void CpuExperts::help(Work& w) {
  const int up = w.n * w.up, all = up + w.n * w.down;
  for (int k; (k = w.next.fetch_add(1, std::memory_order_relaxed)) < all;) {
    if (k < up) {
      const int j = k / w.up;
      const CpuJob& job = w.jobs[j];
      const int tiles = job.kind.gg ? kGgUp : kUpChunk, t0 = k % w.up * tiles;
      alignas(32) float x[kUpChunk * 16];
      alignas(32) int8_t q[kUpChunk * 16];
      uint8_t e[kUpChunk / 2];
      for (int r = 0; r < job.n && !job.kind.gg; r++) {
        Work::Row& row = *w.rows[size_t(w.first[size_t(j)] + r)];
        rows(job.up, M::kLatent, t0, t0 + kUpChunk, row.in, x);
        for (int b = 0; b < kUpChunk / 2; b++) relu2_block(x + b * 32, q + b * 32, e + b);
        // (prepare() reads block b at q + 32 b: shifted to this piece's blocks)
        const int b0 = t0 / 2;
        prepare(q - b0 * 32, e - b0, b0, b0 + kUpChunk / 2, row.mid);
      }
      if (job.kind.gg) {
        // (all rows at once: the weights are decoded once)
        constexpr int kMost = 4;
        alignas(32) float xs[kMost][kUpChunk * 16];
        for (int r0 = 0; r0 < job.n; r0 += kMost) {
          const int n = std::min(kMost, job.n - r0);
          const int8_t* in[kMost];
          const float* ds[kMost];
          float* to[kMost];
          for (int r = 0; r < n; r++) in[r] = job.q[r0 + r], ds[r] = job.d[r0 + r], to[r] = xs[r];
          gg_cpu_rows(job.kind.up, cpu().vnni, job.up, M::kLatent, t0, t0 + tiles, n, in, ds, to);
          for (int r = 0; r < n; r++) {
            ActRow& mid = w.rows[size_t(w.first[size_t(j)] + r0 + r)]->mid;
            for (int b = 0; b < tiles / 2; b++) relu2_block_q8(xs[r] + b * 32, mid.q + (t0 / 2 + b) * 32, mid.s + t0 / 2 + b);
          }
        }
      }
      w.left[size_t(j)].fetch_sub(1, std::memory_order_release);
    } else {
      const int j = (k - up) / w.down, c = (k - up) % w.down;
      const CpuJob& job = w.jobs[j];
      const bool cols = job.cols && job.n <= kColsMost;
      if (cols && c >= kGgCols) {
        w.done.fetch_add(1, std::memory_order_release);
        continue;
      }
      while (w.left[size_t(j)].load(std::memory_order_acquire) > 0) _mm_pause();
      if (cols) {
        const int64_t bytes = gg_columns_bytes(job.kind.down, M::kExpertInter);
        for (int r = 0; r < job.n; r++) {
          const ActRow& mid = w.rows[size_t(w.first[size_t(j)] + r)]->mid;
          gg_cpu_columns(job.kind.down, cpu().vnni, job.cols + c * bytes, M::kExpertInter, mid.q, mid.s, job.out[r] + c * kGgColRows);
        }
      } else if (job.kind.gg) {
        constexpr int kMost = 4;
        for (int r0 = 0; r0 < job.n; r0 += kMost) {
          const int n = std::min(kMost, job.n - r0);
          const int8_t* in[kMost];
          const float* ds[kMost];
          float* to[kMost];
          for (int r = 0; r < n; r++) {
            const ActRow& mid = w.rows[size_t(w.first[size_t(j)] + r0 + r)]->mid;
            in[r] = mid.q, ds[r] = mid.s, to[r] = job.out[r0 + r] + c * kGgDown * 16;
          }
          gg_cpu_rows(job.kind.down, cpu().vnni, job.down, M::kExpertInter, c * kGgDown, (c + 1) * kGgDown, n, in, ds, to);
        }
      }
      for (int r = 0; r < job.n && !job.kind.gg; r++)
        columns(job.down + int64_t(c) * (M::kExpertInter / 32) * kColRecord, M::kExpertInter, w.rows[size_t(w.first[size_t(j)] + r)]->mid,
                job.out[r] + c * kColRows);
    }
    w.done.fetch_add(1, std::memory_order_release);
  }
}

void CpuExperts::run(const CpuJob* jobs, int n) {
  if (n <= 0) return;
  Work& w = *work_;
  while (busy_.load(std::memory_order_acquire)) _mm_pause();
  w.jobs = jobs, w.n = n;
  const bool gg = jobs[0].kind.gg;  // (a model's experts are all of either kind)
  w.up = gg ? kUpTiles / kGgUp : kUpChunks, w.down = gg ? kGgCols : kDownChunks;
  for (int j = 0; j < n && gg; j++)
    if (!jobs[j].cols || jobs[j].n > kColsMost) w.down = M::kLatent / 16 / kGgDown;
  if (n > w.room) w.left.reset(new std::atomic<int>[size_t(n)]), w.room = n;
  w.first.resize(size_t(n));
  int at = 0;
  for (int j = 0; j < n; j++) w.first[size_t(j)] = at, at += jobs[j].n;
  while (int(w.own.size()) < at) w.own.push_back(std::make_unique<Work::Row>()), w.rows.push_back(w.own.back().get());
  for (int j = 0; j < n; j++) {
    w.left[size_t(j)].store(w.up, std::memory_order_relaxed);
    for (int r = 0; r < jobs[j].n && !jobs[j].kind.gg; r++) prepare(jobs[j].q[r], jobs[j].e[r], 0, M::kLatent / 32, w.rows[size_t(w.first[size_t(j)] + r)]->in);
  }
  w.next.store(0, std::memory_order_relaxed), w.done.store(0, std::memory_order_relaxed);
  epoch_.fetch_add(1);  // (odd: there is work)
  if (!active_) {
    std::lock_guard<std::mutex> g(mu_);
    cv_.notify_all();
  }
  help(w);
  while (w.done.load(std::memory_order_acquire) < n * (w.up + w.down)) _mm_pause();
  epoch_.fetch_add(1);
}

}  // namespace q27::nc
