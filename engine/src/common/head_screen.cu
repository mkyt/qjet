// The top k of a Q8_0 output head's logits for up to 8 rows, reading half of its bytes: a copy of the codes' high 4 bits
// (with the scales) is multiplied for every token id, the full codes only for the ids that can still be among the top k.
// The copy is two planes: the scales and the codes' bits 7..6, and the bits 5..4. Where the picks need not be exact (a
// drafter's candidates) the first plane alone ranks the ids, a quarter of the bytes, and the best few hundred are
// multiplied in full: on real rows the true first is among the best 105 in all of 1,000, the 16 first among 800 in 99%.
//
// A code w = 16 h + l, l in 0..15, is taken as 16 h + 8, so an id's approximate logit is off by the sum of s d (8 - l) x
// over its inputs (s the block's weight scale, d the row's activation scale). The low bits of trained weights are as good
// as random to the input: the error is a sum of 2,048 small independent terms with the variance sum (s d)^2 21.5 sum x^2,
// which the kernel computes for each id and row. kSigmas of it bound the logit from both sides (measured on real rows:
// a deviation of 1.03 of the computed one, 5.9 at most in 12 million); the ids whose upper bound reaches the k-th best
// lower bound are multiplied again in full, with gguf.cu's arithmetic, so the picks and their values are those of the
// whole product bit for bit.
//
//   screen_kernel: a CTA an SM, warps streaming 16-row groups (as gg_flow_kernel); the upper bounds to up [M][N], a
//     histogram of the lower bounds to hist [8][kBins].
//   rescore_kernel: the threshold from the histogram, the candidates of the CTA's groups, their full products, and the
//     CTA's top k of every row as a sorted list (sampling.cu merges the lists).
#include <algorithm>

#include "common.h"
#include "kernels.h"
#include "launch.cuh"
#include "mma.cuh"
#include "spec.h"

namespace q27 {
namespace {

constexpr int kRows = 8;                                  // rows (tokens) at most
constexpr int kU8 = gg_unit_bytes(GgType::kQ8_0);  // a row's 256 inputs: 8 scales, then the codes
// The planes' units. A 32-bit word holds 2 bits of 16 codes for the MMA's 4-byte operands: of the byte j, bits 7..6 are
// input j of the lane's 4 in block 2 p, 5..4 input 16 + j, 3..2 and 1..0 the same of block 2 p + 1.
constexpr int kUh = 80, kUl = 64;
constexpr int kTile = 16 * (kUh + kUl);  // (the ring's slot: 16 rows of the first plane, then of the second)
constexpr int kWarps = 8, kSlots = 3;
constexpr int kBins = 512;
constexpr float kPerUnit = 4.f;  // bins a unit of logit, around 0
constexpr float kSigmas = 8.f, kVar = 21.5f;
constexpr int kMaxK = 64, kMaxGroups = 120;  // (groups of 16 rows a CTA of rescore_kernel)

struct Pick {  // (sampling.cu's)
  float v;
  int i;
};

struct Screen {
  int M, N, K, k;
  int keep;             // the ids a row to multiply in full at least (exact: k)
  const int8_t* a;      // [M][K]
  const float2* ds;     // [M][K / 32]
  const uint8_t* w;     // the head (Q8_0 tiles)
  HeadBits b;           // its high bits, in the same order
  float* up;            // [M][N]
  uint32_t* hist;       // [kRows][kBins]
  Pick* cand;           // [M][CTAs][k]
};

__device__ __forceinline__ int bin_of(float x) {
  return int(fminf(fmaxf((x + kBins / 2 / kPerUnit) * kPerUnit, 0.f), float(kBins - 1)));
}

// One thread per unit (row, chunk of 256).
__global__ void hi_kernel(const uint8_t* w, int64_t units, uint8_t* hi, uint8_t* lo) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= units) return;
  const uint8_t* s = w + i * kU8;
  uint8_t *h = hi + i * kUh, *l = lo + i * kUl;
  for (int j = 0; j < 16; j++) h[j] = s[j];
  for (int p = 0; p < 4; p++)
    for (int j = 0; j < 16; j++) {
      const uint8_t* c = s + 16 + 64 * p + j;
      const uint32_t c0 = c[0], c1 = c[16], c2 = c[32], c3 = c[48];
      h[16 + 16 * p + j] = uint8_t((c0 & 0xC0) | (c1 >> 2 & 0x30) | (c2 >> 4 & 0x0C) | c3 >> 6);
      l[16 * p + j] = uint8_t((c0 << 2 & 0xC0) | (c1 & 0x30) | (c2 >> 2 & 0x0C) | (c3 >> 4 & 0x03));
    }
}

// kRough: the first plane only, the ids ranked by their approximate logits.
template <bool kRough>
__global__ void __launch_bounds__(kWarps * 32, 1) screen_kernel(Screen p) {
  extern __shared__ __align__(16) uint8_t smem[];
  constexpr int kSlot = kRough ? 16 * kUh : kTile, kDepth = kRough ? kSlots * kTile / kSlot : kSlots;  // (the ring)
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
  const int groups = p.N / 16, chunks = p.K / 256, kb = p.K / 32, arow = p.K + 16;
  const int first = blockIdx.x + gridDim.x * warp, stride = gridDim.x * kWarps;
  const int steps = first < groups ? (groups - first + stride - 1) / stride * chunks : 0;
  uint32_t* hist = reinterpret_cast<uint32_t*>(smem);  // [kRows][kBins]
  uint8_t* act = smem + kRows * kBins * 4;
  float* dsc = reinterpret_cast<float*>(act + kRows * arow);  // [K / 32][kRows] d, then the error's variance a scale^2
  uint8_t* ring = reinterpret_cast<uint8_t*>(dsc + 2 * kb * kRows) + warp * kSlots * kTile;
  const uint32_t ringa = uint32_t(__cvta_generic_to_shared(ring));
  int gi = first, gc = 0, left = steps;
  auto issue = [&](int slot) {
    if (left > 0) {
      const int64_t tile = int64_t(gi) * chunks + gc;
      const uint8_t *hi = p.b.hi + tile * (16 * kUh), *lo = p.b.lo + tile * (16 * kUl) - 16 * kUh;
      const uint32_t dst = ringa + slot * kSlot;
      for (int i = lane; i < (kRough ? kUh : kUh + kUl); i += 32)
        cp_async16z(dst + 16 * i, (i < kUh ? hi : lo) + 16 * i, true);
      if (++gc == chunks) gc = 0, gi += stride;
      left--;
    }
    cp_commit();
  };
#pragma unroll
  for (int i = 0; i < kDepth - 1; i++) issue(i);
  pdl_trigger();
  for (int i = threadIdx.x; i < kRows * kBins; i += kWarps * 32) hist[i] = 0;
  pdl_wait();
  for (int i = threadIdx.x; i < p.M * (p.K / 16); i += kWarps * 32) {
    const int tok = i / (p.K / 16), at = i % (p.K / 16);
    reinterpret_cast<uint4*>(act + tok * arow)[at] = reinterpret_cast<const uint4*>(p.a + int64_t(tok) * p.K)[at];
  }
  __syncthreads();
  for (int i = threadIdx.x; i < p.M * kb; i += kWarps * 32) {
    const int tok = i / kb, u = i % kb;
    const float d = p.ds[int64_t(tok) * kb + u].x;
    const int8_t* x = reinterpret_cast<const int8_t*>(act + tok * arow + 32 * u);
    int s = 0;
#pragma unroll
    for (int j = 0; j < 32; j++) s += int(x[j]) * int(x[j]);
    dsc[u * kRows + tok] = d;
    dsc[(kb + u) * kRows + tok] = d * d * float(s) * (kSigmas * kSigmas * kVar);
  }
  __syncthreads();
  const int ta = min(2 * t, p.M - 1), tb = min(2 * t + 1, p.M - 1);
  const uint8_t* xr = act + min(g, p.M - 1) * arow + 4 * t;
  const uint8_t *r0 = ring + g * kUh, *r1 = r0 + 8 * kUh, *l0 = ring + 16 * kUh + g * kUl, *l1 = l0 + 8 * kUl;
  float acc[4] = {}, var[4] = {};
  int ch = 0, group = first;
  for (int s = 0; s < steps; s++) {
    cp_wait<kDepth - 2>();
    __syncwarp();
    issue((s + kDepth - 1) % kDepth);
    const int slot = (s % kDepth) * kSlot;
#pragma unroll
    for (int u = 0; u < 8; u++) {
      const int at = slot + 16 * (u / 2) + 4 * t, sh = u % 2 * 4;
      const uint32_t h0 = *reinterpret_cast<const uint32_t*>(r0 + at + 16) << sh;
      const uint32_t h1 = *reinterpret_cast<const uint32_t*>(r1 + at + 16) << sh;
      const float s0 = __half2float(*reinterpret_cast<const __half*>(r0 + slot + 2 * u));
      const float s1 = __half2float(*reinterpret_cast<const __half*>(r1 + slot + 2 * u));
      constexpr uint32_t kTop = 0xC0C0C0C0u, kNext = 0x30303030u, kMid = kRough ? 0x20202020u : 0x08080808u;
      uint32_t a[4] = {(h0 & kTop) | kMid, (h1 & kTop) | kMid, ((h0 << 2) & kTop) | kMid, ((h1 << 2) & kTop) | kMid};
      if constexpr (!kRough) {
        const uint32_t n0 = *reinterpret_cast<const uint32_t*>(l0 + at) << sh;
        const uint32_t n1 = *reinterpret_cast<const uint32_t*>(l1 + at) << sh;
        a[0] |= (n0 >> 2) & kNext, a[1] |= (n1 >> 2) & kNext, a[2] |= n0 & kNext, a[3] |= n1 & kNext;
      }
      const uint8_t* xb = xr + ch * 256 + 32 * u;
      const uint32_t b[2] = {*reinterpret_cast<const uint32_t*>(xb), *reinterpret_cast<const uint32_t*>(xb + 16)};
      const float *du = dsc + (ch * 8 + u) * kRows, *eu = du + kb * kRows;
      int c[4] = {0, 0, 0, 0};
      mma_s8_16832(c, a, b);
      acc[0] = fmaf(s0 * du[ta], float(c[0]), acc[0]), acc[1] = fmaf(s0 * du[tb], float(c[1]), acc[1]);
      acc[2] = fmaf(s1 * du[ta], float(c[2]), acc[2]), acc[3] = fmaf(s1 * du[tb], float(c[3]), acc[3]);
      if constexpr (!kRough) {
        const float v0 = s0 * s0, v1 = s1 * s1, ea = eu[ta], eb = eu[tb];
        var[0] = fmaf(v0, ea, var[0]), var[1] = fmaf(v0, eb, var[1]);
        var[2] = fmaf(v1, ea, var[2]), var[3] = fmaf(v1, eb, var[3]);
      }
    }
    if (++ch < chunks) continue;
    ch = 0;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const int row = group * 16 + g + 8 * (j / 2), tok = 2 * t + j % 2;
      if (tok < p.M) {
        const float e = kRough ? 0.f : sqrtf(var[j]) + 1e-3f;  // (and the fp32 sums' rounding)
        p.up[int64_t(tok) * p.N + row] = acc[j] + e;
        atomicAdd(hist + tok * kBins + bin_of(acc[j] - e), 1u);
      }
      acc[j] = var[j] = 0.f;
    }
    group += stride;
  }
  cp_wait<0>();
  __syncthreads();
  // the bins of the CTA's own `keep` best lower bounds, row `warp`, into the common histogram
  if (warp >= p.M) return;
  uint32_t above = 0;
  for (int r = kBins / 32 - 1; r >= 0 && above < uint32_t(p.keep); r--) {
    const int b = r * 32 + lane;
    const uint32_t n = hist[warp * kBins + b];
    uint32_t s = n;  // the bins b .. the round's last
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const uint32_t x = __shfl_down_sync(0xffffffffu, s, o);
      if (lane + o < 32) s += x;
    }
    if (n && above + s - n < uint32_t(p.keep)) atomicAdd(p.hist + warp * kBins + b, n);
    above += __shfl_sync(0xffffffffu, s, 0);
  }
}

__device__ __forceinline__ int dot4(uint32_t a, uint32_t b) {
  int s = 0;
#pragma unroll
  for (int j = 0; j < 4; j++) s += int(int8_t(a >> (8 * j))) * int(int8_t(b >> (8 * j)));
  return s;
}

__global__ void __launch_bounds__(kWarps * 32, 1) rescore_kernel(Screen p) {
  extern __shared__ __align__(16) uint8_t smem[];
  const int me = threadIdx.x, warp = me / 32, lane = me % 32, C = gridDim.x;
  const int groups = p.N / 16, chunks = p.K / 256, mine = (groups - int(blockIdx.x) + C - 1) / C;  // groups blockIdx.x + C j
  const int cap = kMaxGroups * 16 * kRows;
  float* th = reinterpret_cast<float*>(smem);                       // [kRows]
  uint32_t* cnt = reinterpret_cast<uint32_t*>(smem + kRows * 4);    // [4]
  float* sdc = reinterpret_cast<float*>(smem + 64);                 // [kWarps][64][2]: a block's scale and sum
  float* val = sdc + kWarps * 128;                                  // [cap]
  uint16_t* list = reinterpret_cast<uint16_t*>(val + cap);          // [cap]: (j * 16 + row) * 8 + token
  pdl_trigger();
  if (me == 0) cnt[0] = 0;
  pdl_wait();
  if (warp < p.M) {
    uint32_t above = 0;
    int bin = 0;
    for (int r = kBins / 32 - 1; r >= 0; r--) {
      uint32_t s = p.hist[warp * kBins + r * 32 + lane];
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const uint32_t x = __shfl_down_sync(0xffffffffu, s, o);
        if (lane + o < 32) s += x;
      }
      const uint32_t m = __ballot_sync(0xffffffffu, above + s >= uint32_t(p.keep));
      if (m) {
        bin = r * 32 + 31 - __clz(m);
        break;
      }
      above += __shfl_sync(0xffffffffu, s, 0);
    }
    if (lane == 0) th[warp] = bin ? float(bin) / kPerUnit - kBins / 2 / kPerUnit : -INFINITY;
  }
  __syncthreads();
  const int total = mine * 16 * p.M;
  constexpr int kBatch = 16;  // (loads on their way at once)
  for (int i0 = me; i0 < total; i0 += kBatch * kWarps * 32) {
    float v[kBatch];
#pragma unroll
    for (int b = 0; b < kBatch; b++) {
      const int i = i0 + b * kWarps * 32, r = i / p.M;
      v[b] = i < total ? p.up[int64_t(i % p.M) * p.N + int64_t(blockIdx.x + C * (r / 16)) * 16 + r % 16] : -INFINITY;
    }
#pragma unroll
    for (int b = 0; b < kBatch; b++) {
      const int i = i0 + b * kWarps * 32;
      if (i < total && v[b] >= th[i % p.M]) list[atomicAdd(cnt, 1u)] = uint16_t(i / p.M * 8 + i % p.M);
    }
  }
  __syncthreads();
  const int n = int(cnt[0]), kb = p.K / 32;
  for (int e = warp; e < n; e += kWarps) {
    const int c = list[e], tok = c % 8, r = c / 8;
    const int64_t group = blockIdx.x + C * (r / 16);
    const uint8_t* w = p.w + (group * chunks * 16 + r % 16) * kU8;
    const uint32_t* x = reinterpret_cast<const uint32_t*>(p.a + int64_t(tok) * p.K);
    uint32_t wv[2][8], xv[2][8];
    float s[2], d[2];
#pragma unroll
    for (int q = 0; q < 2; q++) {  // the lane's blocks of 32 inputs (K = 2048: 2)
      const int b = lane + 32 * q;
      const uint8_t* u = w + int64_t(b / 8) * 16 * kU8;
      s[q] = __half2float(*reinterpret_cast<const __half*>(u + 2 * (b % 8)));
      d[q] = p.ds[int64_t(tok) * kb + b].x;
      const uint4* wq = reinterpret_cast<const uint4*>(u + 16 + 32 * (b % 8));
      const uint4* xq = reinterpret_cast<const uint4*>(x + 8 * b);
#pragma unroll
      for (int j = 0; j < 2; j++) {
        const uint4 a = wq[j], y = xq[j];
        wv[q][4 * j] = a.x, wv[q][4 * j + 1] = a.y, wv[q][4 * j + 2] = a.z, wv[q][4 * j + 3] = a.w;
        xv[q][4 * j] = y.x, xv[q][4 * j + 1] = y.y, xv[q][4 * j + 2] = y.z, xv[q][4 * j + 3] = y.w;
      }
    }
    float* sd = sdc + warp * 128;
#pragma unroll
    for (int q = 0; q < 2; q++) {
      int sum = 0;
#pragma unroll
      for (int j = 0; j < 8; j++) sum += dot4(wv[q][j], xv[q][j]);
      sd[2 * (lane + 32 * q)] = s[q] * d[q], sd[2 * (lane + 32 * q) + 1] = float(sum);
    }
    __syncwarp();
    if (lane == 0) {  // (the whole product's order of sums)
      float acc = 0.f;
#pragma unroll 8
      for (int b = 0; b < 64; b++) acc = fmaf(sd[2 * b], sd[2 * b + 1], acc);
      val[e] = acc;
    }
    __syncwarp();
  }
  __syncthreads();
  if (warp >= p.M) return;
  Pick last{INFINITY, -1};
  for (int r = 0; r < p.k; r++) {  // the next best after `last`: higher values first, ties by the lower id
    Pick best{-INFINITY, 0x7fffffff};
    auto take = [&](Pick q) {
      if (q.v > best.v || (q.v == best.v && q.i < best.i)) best = q;
    };
    if (last.i != 0x7fffffff)
      for (int e = lane; e < n; e += 32) {
        const int c = list[e];
        if (c % 8 != warp) continue;
        const int j = c / 8;
        const Pick q{val[e], (int(blockIdx.x) + C * (j / 16)) * 16 + j % 16};
        if (q.v < last.v || (q.v == last.v && q.i > last.i)) take(q);
      }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
      take(Pick{__shfl_xor_sync(0xffffffffu, best.v, o), __shfl_xor_sync(0xffffffffu, best.i, o)});
    if (lane == 0) p.cand[(int64_t(warp) * C + blockIdx.x) * p.k + r] = best;
    last = best;
  }
}

}  // namespace

size_t head_screen_bytes(int N, int K) { return size_t(N) * (K / 256) * (kUh + kUl); }

HeadBits head_bits(const uint8_t* mem, int N, int K) { return {mem, mem + size_t(N) * (K / 256) * kUh}; }

HeadBits head_bits_from(HeadBits b, int row, int K) {
  return {b.hi + int64_t(row) * (K / 256) * kUh, b.lo + int64_t(row) * (K / 256) * kUl};
}
size_t head_screen_ws_bytes() { return size_t(kRows) * kBins * 4; }

void head_screen_make(const uint8_t* w, int N, int K, uint8_t* mem, void* ws, cudaStream_t s) {
  const int64_t units = int64_t(N) * (K / 256);
  hi_kernel<<<unsigned((units + 255) / 256), 256, 0, s>>>(w, units, mem, mem + units * kUh);
  Q27_CUDA(cudaGetLastError());
  Q27_CUDA(cudaMemsetAsync(ws, 0, head_screen_ws_bytes(), s));
}

void head_topk(const uint8_t* w, HeadBits b, int M, int N, int K, const int8_t* a, const float2* ds, int k,
               float* scratch, void* ws, float* vals, int32_t* ids, cudaStream_t s, int rough) {
  const int groups = N / 16, C = std::min({groups, device_sms(), kTopkMaxLists});
  Q27_CHECK(M >= 1 && M <= kRows && K == 2048 && N % 16 == 0 && k >= 1 && k <= kMaxK &&
                (groups + C - 1) / C <= kMaxGroups && gg_splits(N, K) == 1, "head_topk: out of range");
  const Screen p{M, N, K, k, std::max(k, rough), a, ds, w, b, scratch, static_cast<uint32_t*>(ws), static_cast<Pick*>(topk_lists())};
  const size_t m1 = size_t(kRows) * kBins * 4 + kRows * (K + 16) + 2 * (K / 32) * kRows * 4 + kWarps * kSlots * kTile;
  const size_t m2 = 64 + kWarps * 128 * 4 + size_t(kMaxGroups) * 16 * kRows * 6;
  static const bool set = [&] {
    Q27_CUDA(cudaFuncSetAttribute(screen_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(m1)));
    Q27_CUDA(cudaFuncSetAttribute(screen_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(m1)));
    Q27_CUDA(cudaFuncSetAttribute(rescore_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(m2)));
    return true;
  }();
  (void)set;
  launch_pdl(rough ? screen_kernel<true> : screen_kernel<false>, dim3(C), dim3(kWarps * 32), m1, s, p);
  launch_pdl(rescore_kernel, dim3(C), dim3(kWarps * 32), m2, s, p);
  Q27_CUDA(cudaGetLastError());
  topk_merge(M, C, k, vals, ids, s);
}

void head_topk_reset(void* ws, cudaStream_t s) { Q27_CUDA(cudaMemsetAsync(ws, 0, head_screen_ws_bytes(), s)); }

}  // namespace q27
