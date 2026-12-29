// A drafter's candidates (the target head's top kSelK of each drafted row) without reading the head: its rows and the
// drafter's output rows are projected on the directions where those outputs vary (512 of 6,656, measured once by
// tools/draft_basis.py), the whole vocabulary is ranked with the projected head (NVFP4, 1/13 of the head's bytes), and
// only the ids that rank best are multiplied by the head itself. On prompts the basis was not measured on,
// 99.2% of the true top 16 are among the projection's 512 best. A drafter's candidates need not be exact (the verify is),
// and the values of the picks are the head's own.
//
// Kernel: a CTA per row and segment of the ids. A segment takes every kSegs-th line of 32 ids, so that the frequent
// ids, neighbours in the vocabulary, spread over all segments. It keeps the ~kKeep ids of the best projected logits (a
// histogram between the segment's mean and its largest), computes their products in full, and leaves the kSelK best as a
// sorted list for topk_merge.
#include "common.h"
#include "draft.h"
#include "launch.cuh"
#include "spec.h"

namespace q27 {
namespace {

using namespace ddims;

constexpr int kSegs = 32, kKeep = 16, kCap = 64, kBins = 128, kLine = 32;
constexpr int kThreads = 256, kWarps = kThreads / 32;
constexpr float kBad = 1e30f;  // (every slot gets an id of the vocabulary, whatever the rows hold)
constexpr int kLines = (dims::kVocab / kLine + kSegs - 1) / kSegs;  // of a segment
constexpr int kMine = (kLines + kWarps - 1) / kWarps;                // of a warp
constexpr int kUnits = kHidden / 32;                                 // a thread takes 32 inputs of every product
static_assert(kUnits <= kThreads && kCap % 8 == 0 && kKeep <= kSelK * 2);

struct Pick {  // (sampling.cu's)
  float v;
  int i;
};

__device__ __forceinline__ float e4m3(uint8_t b) {
  uint32_t h;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h) : "h"(uint16_t(b)));
  return __half2float(__ushort_as_half(uint16_t(h)));
}

__global__ void __launch_bounds__(kThreads) rescore_kernel(const float* score, int N, const float* h, const uint8_t* w,
                                                           const uint8_t* sf, float alpha, Pick* cand) {
  __shared__ float2 lut[256];  // a byte's two e2m1 values (low nibble first)
  __shared__ float mx[kWarps], sum[kWarps], part[kCap][kWarps], val[kCap], th[2];
  __shared__ uint32_t hist[kBins], cnt;
  __shared__ int id[kCap], bin_max;
  const int me = threadIdx.x, warp = me / 32, lane = me % 32, seg = blockIdx.x, row = blockIdx.y;
  pdl_trigger();
  {
    auto v = [](int c) {
      const float m = 0.5f * float((0xC8643210u >> (4 * (c & 7))) & 15);
      return c & 8 ? -m : m;
    };
    lut[me] = make_float2(v(me & 15), v(me >> 4));
    if (me < kBins) hist[me] = 0;
    if (me == 0) cnt = 0;
  }
  const float* s = score + int64_t(row) * N;
  const int lines = N / kLine;
  pdl_wait();
  // The segment's scores (a warp a line), in registers.
  float x[kMine], hi = -INFINITY, total = 0.f;
#pragma unroll
  for (int j = 0; j < kMine; j++) {
    const int l = seg + kSegs * (warp + kWarps * j);
    x[j] = l < lines ? fminf(fmaxf(s[l * kLine + lane], -kBad), kBad) : -INFINITY;  // (a NaN: -kBad)
  }
  float hk[32];
  if (me < kUnits) {
    const float4* p = reinterpret_cast<const float4*>(h + int64_t(row) * kHidden + me * 32);
#pragma unroll
    for (int j = 0; j < 8; j++) {
      const float4 f = p[j];
      hk[4 * j] = f.x, hk[4 * j + 1] = f.y, hk[4 * j + 2] = f.z, hk[4 * j + 3] = f.w;
    }
  }
#pragma unroll
  for (int j = 0; j < kMine; j++) hi = fmaxf(hi, x[j]), total += x[j] > -INFINITY ? x[j] : 0.f;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    hi = fmaxf(hi, __shfl_xor_sync(~0u, hi, o)), total += __shfl_xor_sync(~0u, total, o);
  if (lane == 0) mx[warp] = hi, sum[warp] = total;
  __syncthreads();
  hi = mx[0], total = sum[0];
#pragma unroll
  for (int i = 1; i < kWarps; i++) hi = fmaxf(hi, mx[i]), total += sum[i];
  const int n_seg = ((lines - seg + kSegs - 1) / kSegs) * kLine;
  const float scale = float(kBins) / fmaxf(hi - total / float(n_seg), 1e-20f);
  auto bin = [&](float v) { return int(fminf((hi - v) * scale, float(kBins))); };  // (kBins: at most the mean)
#pragma unroll
  for (int j = 0; j < kMine; j++) {
    const int b = bin(x[j]);
    if (b < kBins) atomicAdd(&hist[b], 1u);
  }
  __syncthreads();
  if (warp == 0) {  // the first bin that brings the count to kKeep, or the one before when that is too many
    uint32_t c[kBins / 32], y = 0;
#pragma unroll
    for (int j = 0; j < kBins / 32; j++) c[j] = hist[lane * (kBins / 32) + j], y += c[j];
    const uint32_t own = y;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const uint32_t q = __shfl_up_sync(~0u, y, o);
      if (lane >= o) y += q;
    }
    y -= own;
    int best = kBins - 1;
#pragma unroll
    for (int j = kBins / 32 - 1; j >= 0; j--) {
      uint32_t before = y;
#pragma unroll
      for (int i = 0; i < kBins / 32; i++) before += i < j ? c[i] : 0;
      if (before + c[j] >= kKeep) best = before + c[j] > kCap ? lane * (kBins / 32) + j - 1 : lane * (kBins / 32) + j;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) best = min(best, __shfl_xor_sync(~0u, best, o));
    if (lane == 0) bin_max = max(best, 0);  // (more than kCap ids in the best bin: any kCap of them)
  }
  __syncthreads();
  const int bm = bin_max;
#pragma unroll
  for (int j = 0; j < kMine; j++)
    if (bin(x[j]) <= bm) {
      const uint32_t at = atomicAdd(&cnt, 1u);
      if (at < kCap) id[at] = (seg + kSegs * (warp + kWarps * j)) * kLine + lane;
    }
  __syncthreads();
  const int n = min(int(cnt), kCap);
  // Their products: thread t holds the inputs 32 t .. + 31 (two blocks) of every id; a warp's sums by a transpose.
  for (int e0 = 0; e0 < n; e0 += 8) {
    uint4 q[8];
    uint16_t f[8];
#pragma unroll
    for (int e = 0; e < 8; e++) {
      const bool ok = e0 + e < n && me < kUnits;
      const int64_t r = ok ? id[e0 + e] : 0;
      q[e] = ok ? *reinterpret_cast<const uint4*>(w + r * (kHidden / 2) + me * 16) : make_uint4(0, 0, 0, 0);
      f[e] = ok ? *reinterpret_cast<const uint16_t*>(sf + r * (kHidden / 16) + me * 2) : uint16_t(0);
    }
    float v[8];
#pragma unroll
    for (int e = 0; e < 8; e++) {
      v[e] = 0.f;
      if (me >= kUnits) continue;
      const uint32_t wd[4] = {q[e].x, q[e].y, q[e].z, q[e].w};
      float b[2] = {0.f, 0.f};
#pragma unroll
      for (int j = 0; j < 16; j++) {
        const float2 t = lut[(wd[j / 4] >> (8 * (j % 4))) & 255];
        b[j / 8] = fmaf(t.y, hk[2 * j + 1], fmaf(t.x, hk[2 * j], b[j / 8]));
      }
      v[e] = fmaf(b[1], e4m3(uint8_t(f[e] >> 8)), b[0] * e4m3(uint8_t(f[e])));
    }
#pragma unroll
    for (int e = 0; e < 4; e++) {
      const bool up = lane & 1;
      v[e] = (up ? v[2 * e + 1] : v[2 * e]) + __shfl_xor_sync(~0u, up ? v[2 * e] : v[2 * e + 1], 1);
    }
#pragma unroll
    for (int e = 0; e < 2; e++) {
      const bool up = lane & 2;
      v[e] = (up ? v[2 * e + 1] : v[2 * e]) + __shfl_xor_sync(~0u, up ? v[2 * e] : v[2 * e + 1], 2);
    }
    {
      const bool up = lane & 4;
      v[0] = (up ? v[1] : v[0]) + __shfl_xor_sync(~0u, up ? v[0] : v[1], 4);
    }
    v[0] += __shfl_xor_sync(~0u, v[0], 8);
    v[0] += __shfl_xor_sync(~0u, v[0], 16);
    if (lane < 8) part[e0 + lane][warp] = v[0];
  }
  __syncthreads();
  if (me < n) {
    float v = part[me][0];
#pragma unroll
    for (int i = 1; i < kWarps; i++) v += part[me][i];
    v *= alpha;
    val[me] = fmaxf(v, -kBad);
  }
  __syncthreads();
  Pick* out = cand + (int64_t(row) * kSegs + seg) * kSelK;
  if (me < n) {
    const float v = val[me];
    const int i = id[me];
    int r = 0;
    for (int e = 0; e < n; e++) r += val[e] > v || (val[e] == v && id[e] < i);
    if (r < kSelK) out[r] = Pick{v, i};
  } else if (me < kSelK) {
    out[me] = Pick{-INFINITY, 0x7fffffff};
  }
}

}  // namespace

void draft_head_rescore(const float* score, int T, int N, const float* h, const uint8_t* w, const uint8_t* sf, float alpha,
                        float* vals, int32_t* ids, cudaStream_t s) {
  Q27_CHECK(N % kLine == 0 && N <= dims::kVocab, "draft_head_rescore: out of range");
  launch_pdl(rescore_kernel, dim3(kSegs, T), dim3(kThreads), 0, s, score, N, h, w, sf, alpha,
             static_cast<Pick*>(topk_lists()));
  topk_merge(T, kSegs, kSelK, vals, ids, s);
}

}  // namespace q27
