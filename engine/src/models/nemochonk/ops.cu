// See ops.h and reference/nemochonk/model.py.
#include "ops.h"

#include <algorithm>
#include <climits>

#include "kernels_dev.cuh"
#include "launch.cuh"
#include "mma.cuh"
#include "mx.cuh"

namespace q27::nc {
void gdp_replay(const float* k, const float* v, const float* g, const float* beta, int rows, int layers,
                const LaneMap* lm, const int32_t* keep, int lanes, float* ssm, int64_t stride, cudaStream_t s);  // gdn.cu
namespace {

constexpr int kD = M::kHidden, kS = M::kStreams;

__device__ __forceinline__ float warp_sum(float v) {
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
__device__ __forceinline__ float sigmoidf(float x) { return 1.f / (1.f + expf(-x)); }
__device__ __forceinline__ float siluf(float x) { return x * sigmoidf(x); }
__device__ __forceinline__ float softplusf(float x) { return x > 20.f ? x : log1pf(expf(x)); }
__device__ __forceinline__ float relu2f(float x) {
  const float r = fmaxf(M::kClamp * tanhf(x * (1.f / M::kClamp)), 0.f);
  return r * r;
}
// Value n of row t of a product: its partials in order.
__device__ __forceinline__ float at(const Part& p, int64_t t, int n) {
  const int64_t i = t * p.N + n, stride = int64_t(p.rows) * p.N;
  float v = 0.f;
  for (int j = 0; j < p.splits; j++) v += p.p[j * stride + i];
  return v;
}

// 32 values for the next product: block b of row t, rows of K values.
__device__ __forceinline__ void emit32(const Out& o, int64_t t, int K, int b, const float* v) {
  const int64_t i = t * (K / 32) + b;
  if (o.x)
#pragma unroll
    for (int j = 0; j < 8; j++)
      reinterpret_cast<float4*>(o.x + i * 32)[j] = make_float4(v[4 * j], v[4 * j + 1], v[4 * j + 2], v[4 * j + 3]);
  if (o.a.q) store_mx8(v, o.a.q + i * 32, o.a.e + i);
  if (o.a.b) store_bf16x32(v, o.a.b + i * 32);
}

// ---------------------------------------------------------------- residual

__global__ void embed_kernel(const bf16* table, const bf16* mm, const int32_t* ids, int T, float* h) {
  pdl_trigger();
  pdl_wait();
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;  // 8 values each
  if (i >= int64_t(T) * (kD / 8)) return;
  const int64_t t = i / (kD / 8), n = i % (kD / 8) * 8;
  const int id = ids[t];
  const uint4 w = *reinterpret_cast<const uint4*>((id >= M::kVocab ? mm + int64_t(id - M::kVocab) * kD
                                                                    : table + int64_t(id) * kD) + n);
  const uint32_t u[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
  for (int s = 0; s < kS; s++)
#pragma unroll
    for (int j = 0; j < 4; j++)
      *reinterpret_cast<float2*>(h + (t * kS + s) * kD + n + 2 * j) =
          __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u[j]));
}

struct Reads {
  float c[kS];
};
// A block a token, a thread per 32 values.
__global__ void read_norm_kernel(const float* h, Reads rd, const float* w, Out o) {
  pdl_trigger();
  pdl_wait();
  const int64_t t = blockIdx.x;
  const int b = threadIdx.x;
  float v[32], sq = 0.f;
#pragma unroll
  for (int j = 0; j < 8; j++) {
    float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int s = 0; s < kS; s++) {
      const float4 x = reinterpret_cast<const float4*>(h + (t * kS + s) * kD + b * 32)[j];
      a.x += rd.c[s] * x.x, a.y += rd.c[s] * x.y, a.z += rd.c[s] * x.z, a.w += rd.c[s] * x.w;
    }
    v[4 * j] = a.x, v[4 * j + 1] = a.y, v[4 * j + 2] = a.z, v[4 * j + 3] = a.w;
  }
#pragma unroll
  for (int j = 0; j < 32; j++) sq += v[j] * v[j];
  const float r = rsqrtf(block_sum(sq) / kD + M::kEps);
#pragma unroll
  for (int j = 0; j < 8; j++) {
    const float4 g = reinterpret_cast<const float4*>(w + b * 32)[j];
    v[4 * j] *= r * g.x, v[4 * j + 1] *= r * g.y, v[4 * j + 2] *= r * g.z, v[4 * j + 3] *= r * g.w;
  }
  emit32(o, t, kD, b, v);
}

struct Writes {
  float mix[kS][kS], w[kS];
};
__global__ void write_back_kernel(float* h, int T, const __grid_constant__ Writes c, Part y0, Part y1) {
  pdl_trigger();
  pdl_wait();
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= int64_t(T) * kD) return;
  const int64_t t = i / kD;
  const int n = int(i % kD);
  float y = at(y0, t, n);
  if (y1.p) y += at(y1, t, n);
  float x[kS];
#pragma unroll
  for (int s = 0; s < kS; s++) x[s] = h[(t * kS + s) * kD + n];
#pragma unroll
  for (int r = 0; r < kS; r++) {
    float v = c.w[r] * y;
#pragma unroll
    for (int s = 0; s < kS; s++) v += c.mix[r][s] * x[s];
    h[(t * kS + r) * kD + n] = v;
  }
}

__global__ void reduce_kernel(Part in, bool relu2, Out o) {
  pdl_trigger();
  pdl_wait();
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= int64_t(in.rows) * (in.N / 32)) return;
  const int64_t stride = int64_t(in.rows) * in.N;
  float v[32];
#pragma unroll
  for (int j = 0; j < 32; j++) v[j] = 0.f;
  for (int k = 0; k < in.splits; k++) {
    const float4* p = reinterpret_cast<const float4*>(in.p + k * stride + i * 32);
#pragma unroll
    for (int j = 0; j < 8; j++) {
      const float4 x = p[j];
      v[4 * j] += x.x, v[4 * j + 1] += x.y, v[4 * j + 2] += x.z, v[4 * j + 3] += x.w;
    }
  }
  if (relu2)
#pragma unroll
    for (int j = 0; j < 32; j++) v[j] = relu2f(v[j]);
  emit32(o, i / (in.N / 32), in.N, int(i % (in.N / 32)), v);
}

__global__ void copy_cols_kernel(Part in, int n, float* dst, int ld, int col) {
  pdl_trigger();
  pdl_wait();
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= int64_t(in.rows) * n) return;
  dst[i / n * ld + col + i % n] = at(in, i / n, int(i % n));
}

// ---------------------------------------------------------------- GDP

// Block (token, head): 5 warps: q, k of the 3 updates (4 channels a thread), v (warp 4: 6 a thread).
constexpr int kPrepThreads = 160;
__global__ void gdp_prep_kernel(const float* x, int ld, Part ab, const float* conv, const float* cw, const float* a,
                                const float* dt, float* q, float* k, float* v, float* g, float* beta, const LaneMap* lm,
                                int64_t stride) {
  pdl_trigger();
  pdl_wait();
  constexpr int H = M::kKHeads, R = M::kUpdates, DK = M::kKDim, DV = M::kVDim, W = M::kConvK;
  const int t = blockIdx.x, h = blockIdx.y, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int dep = lm ? lm->depth[t] : t;  // rows of the sequence before it in the call
  if (lm) conv += lm->slot[t] * stride;
  auto channel = [&](int c) {
    float y = 0.f;
#pragma unroll
    for (int i = 0; i < W; i++) {
      const int p = i - (W - 1);
      y += cw[c * W + i] * (dep + p < 0 ? conv[c * (W - 1) + dep + p + W - 1] : x[int64_t(t + p) * ld + c]);
    }
    return siluf(y);
  };
  const int64_t row = int64_t(t) * R;
  if (warp < 4) {
    const int c0 = warp == 0 ? h * DK : M::kQ + ((warp - 1) * H + h) * DK;
    float y[DK / 32], sq = 0.f;
#pragma unroll
    for (int i = 0; i < DK / 32; i++) y[i] = channel(c0 + lane * (DK / 32) + i), sq += y[i] * y[i];
    float r = rsqrtf(warp_sum(sq) + 1e-6f);
    if (warp == 0) r *= 0.08838834764831845f;  // 1 / sqrt(128)
#pragma unroll
    for (int i = 0; i < DK / 32; i++) {
      const int d = lane * (DK / 32) + i;
      if (warp == 0) {
#pragma unroll
        for (int u = 0; u < R; u++) q[((row + u) * H + h) * DK + d] = u == R - 1 ? y[i] * r : 0.f;
      } else {
        k[((row + warp - 1) * H + h) * DK + d] = y[i] * r;
      }
    }
    return;
  }
#pragma unroll
  for (int u = 0; u < R; u++) {
    const int c0 = M::kQ + R * M::kQ + (u * H + h) * DV;
#pragma unroll
    for (int i = 0; i < DV / 32; i++)
      v[((row + u) * H + h) * DV + lane * (DV / 32) + i] = channel(c0 + lane * (DV / 32) + i);
  }
  if (lane < R) {
    beta[(row + lane) * H + h] = sigmoidf(at(ab, t, H + lane * H + h));
    g[(row + lane) * H + h] = lane ? 0.f : softplusf(at(ab, t, h) + dt[h]) * a[h];
  }
}

__global__ void gdp_conv_state_kernel(const float* x, int ld, int T, const float* conv, float* out) {
  pdl_trigger();
  pdl_wait();
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= M::kConvDim) return;
  constexpr int P = M::kConvK - 1;
  float v[P];
#pragma unroll
  for (int i = 0; i < P; i++) v[i] = T + i < P ? conv[c * P + T + i] : x[int64_t(T + i - P) * ld + c];
#pragma unroll
  for (int i = 0; i < P; i++) out[c * P + i] = v[i];
}

// gdp_conv_state of each lane's kept rows: x [layers][rows][kGdpIn], blocks (channels, layer, lane).
__global__ void conv_commit_kernel(const float* x, int rows, const LaneMap* lm, const int32_t* keep, float* conv0,
                                   int64_t stride) {
  pdl_trigger();
  pdl_wait();
  const int c = blockIdx.x * blockDim.x + threadIdx.x, l = blockIdx.y, z = blockIdx.z, T = keep[z];
  if (c >= M::kConvDim || T <= 0) return;
  constexpr int P = M::kConvK - 1;
  float* conv = conv0 + lm->lane_slot[z] * stride + l * kConvState + c * P;
  x += (int64_t(l) * rows + lm->first[z]) * M::kGdpIn + c;
  float v[P];
#pragma unroll
  for (int i = 0; i < P; i++) v[i] = T + i < P ? conv[T + i] : x[int64_t(T + i - P) * M::kGdpIn];
#pragma unroll
  for (int i = 0; i < P; i++) conv[i] = v[i];
}

// A thread per (token, head).
__global__ void gdp_out_kernel(const float* o, const float* z, int ldz, const float* w, int T, Out out) {
  pdl_trigger();
  pdl_wait();
  constexpr int H = M::kVHeads, D = M::kVDim;
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= int64_t(T) * H) return;
  const int64_t t = i / H;
  const int h = int(i % H);
  const float* src = o + ((t * M::kUpdates + M::kUpdates - 1) * H + h) * D;
  float v[D], sq = 0.f;
#pragma unroll
  for (int d = 0; d < D; d++) v[d] = src[d] * siluf(z[t * ldz + h * D + d]), sq += v[d] * v[d];
  const float r = rsqrtf(sq / D + M::kEps);
#pragma unroll
  for (int d = 0; d < D; d++) v[d] *= r * w[h * D + d];
#pragma unroll
  for (int b = 0; b < D / 32; b++) emit32(out, t, H * D, h * (D / 32) + b, v + 32 * b);
}

// ---------------------------------------------------------------- the cache

constexpr int kP = kPageTokens;
constexpr int kVAt = kP * M::kHeadDim, kIAt = 2 * kVAt, kKeAt = kIAt + kP * M::kIdxDim, kVeAt = kKeAt + 2 * kP,
              kIeAt = kVeAt + 2 * kP;

// Codes of 128 values (a warp, 4 a lane) under one scale; returns the scale's code.
__device__ __forceinline__ uint8_t warp_fp8(const float* v, uint32_t* codes) {
  float amax = 0.f;
#pragma unroll
  for (int i = 0; i < 4; i++) amax = fmaxf(amax, fabsf(v[i]));
  for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
  const uint8_t e = e8m0_for(amax);
  const float inv = e8m0_inv(e);
  *codes = pack_e4m3x4(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv);
  return e;
}

// Block per token, 5 warps: K's two halves, V's, the indexer's key.
__global__ void kv_store_kernel(const float* x, int ld, int k_at, int v_at, Part ik, const float* nw, const float* nb,
                                Seq sq, uint8_t* pool) {
  pdl_trigger();
  pdl_wait();
  const int t = blockIdx.x, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int p = sq.pos(t), c = p % kP;
  uint8_t* page = pool + int64_t(sq.table(t)[p / kP]) * kPageBytes;
  float v[4];
  uint32_t codes;
  if (warp < 4) {
    const float4 f = *reinterpret_cast<const float4*>(x + int64_t(t) * ld + (warp < 2 ? k_at : v_at) + (warp % 2) * 128 +
                                                      lane * 4);
    v[0] = f.x, v[1] = f.y, v[2] = f.z, v[3] = f.w;
    const uint8_t e = warp_fp8(v, &codes);
    *reinterpret_cast<uint32_t*>(page + (warp < 2 ? 0 : kVAt) + c * M::kHeadDim + (warp % 2) * 128 + lane * 4) = codes;
    if (lane == 0) page[(warp < 2 ? kKeAt : kVeAt) + 2 * c + warp % 2] = e;
    return;
  }
  float mean = 0.f, var = 0.f;
#pragma unroll
  for (int i = 0; i < 4; i++) v[i] = at(ik, t, lane * 4 + i), mean += v[i];
  mean = warp_sum(mean) / M::kIdxDim;
#pragma unroll
  for (int i = 0; i < 4; i++) v[i] -= mean, var += v[i] * v[i];
  const float r = rsqrtf(warp_sum(var) / M::kIdxDim + M::kIdxEps);
#pragma unroll
  for (int i = 0; i < 4; i++) v[i] = v[i] * r * nw[lane * 4 + i] + nb[lane * 4 + i];
  const uint8_t e = warp_fp8(v, &codes);
  *reinterpret_cast<uint32_t*>(page + kIAt + c * M::kIdxDim + lane * 4) = codes;
  if (lane == 0) page[kIeAt + c] = e;
}

__global__ void layer_norm_kernel(const float* x, const float* w, const float* bias, Out o) {
  pdl_trigger();
  pdl_wait();
  const int64_t t = blockIdx.x;
  const int b = threadIdx.x;
  float v[32], sum = 0.f, sq = 0.f;
#pragma unroll
  for (int j = 0; j < 32; j++) v[j] = x[t * kD + b * 32 + j], sum += v[j];
  const float mean = block_sum(sum) / kD;
#pragma unroll
  for (int j = 0; j < 32; j++) v[j] -= mean, sq += v[j] * v[j];
  const float r = rsqrtf(block_sum(sq) / kD + M::kIdxEps);
#pragma unroll
  for (int j = 0; j < 32; j++) v[j] = v[j] * r * w[b * 32 + j] + bias[b * 32 + j];
  emit32(o, t, kD, b, v);
}

// ---------------------------------------------------------------- the indexer

// Query rows as FP8: codes [T][4][128], and per (token, head) the factor of its scores (the scale times the head's
// weight / sqrt(4 x 128)); the relu is before the weight, so the factor may be negative.
__global__ void idx_query_kernel(const __grid_constant__ Part iq, const __grid_constant__ Part iw, int t0, uint32_t* codes,
                                 float* fac) {
  pdl_trigger();
  pdl_wait();
  const int t = blockIdx.x, h = threadIdx.x / 32, lane = threadIdx.x % 32;
  float v[4];
#pragma unroll
  for (int i = 0; i < 4; i++) v[i] = at(iq, t0 + t, h * M::kIdxDim + lane * 4 + i);
  uint32_t c;
  const uint8_t e = warp_fp8(v, &c);
  codes[(t * M::kIdxHeads + h) * 32 + lane] = c;
  if (lane == 0) fac[t * M::kIdxHeads + h] = e8m0_value(e) * (at(iw, t0 + t, h) * 0.04419417382415922f);  // 512^-0.5
}

// Order-preserving map to unsigned (larger float: larger key), never 0.
__device__ __forceinline__ uint32_t order_key(float x) {
  const uint32_t u = __float_as_uint(x + 0.f);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Warp: 16 cells (a page holds 4 such tiles) against G groups of 2 tokens x 4 heads, m16n8k32 E4M3.
template <int G>
__global__ void __launch_bounds__(256) idx_score_kernel(const uint32_t* codes, const float* fac, int T, int t0, Seq sq,
                                                        const uint8_t* pool, uint32_t* keys, int64_t stride) {
  pdl_trigger();
  pdl_wait();
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, r0 = lane / 4, t4 = lane % 4;
  const int c0 = (blockIdx.x * 8 + warp) * 16, tk0 = sq.lm ? sq.lm->pair[blockIdx.y] : blockIdx.y * 2 * G;
  if (sq.lm) T = tk0 + sq.lm->pair_n[blockIdx.y];
  const int p0 = sq.pos(t0 + tk0) - tk0, last = p0 + T - 1;  // row 0's position, had it been the sequence's; the last
  if (c0 > last || last < M::kIdxTopK) return;      // (every token of the round sees at most kIdxTopK cells)
  const uint8_t* page = pool + int64_t(sq.table(t0 + tk0)[c0 / kP]) * kPageBytes;
  const uint8_t* k = page + kIAt + (c0 % kP + r0) * M::kIdxDim + t4 * 4;
  float acc[G][4];
#pragma unroll
  for (int g = 0; g < G; g++)
#pragma unroll
    for (int i = 0; i < 4; i++) acc[g][i] = 0.f;
#pragma unroll
  for (int st = 0; st < M::kIdxDim / 32; st++) {
    const uint32_t* kr = reinterpret_cast<const uint32_t*>(k + st * 32);
    constexpr int R8 = 8 * M::kIdxDim / 4;
    const uint32_t a[4] = {kr[0], kr[R8], kr[4], kr[R8 + 4]};
#pragma unroll
    for (int g = 0; g < G; g++) {
      const int tk = tk0 + 2 * g + r0 / 4;
      const bool ok = tk < T;
      const uint32_t* q = codes + (int64_t(ok ? tk : 0) * M::kIdxHeads + r0 % 4) * 32 + st * 8 + t4;
      const uint32_t b[2] = {ok ? q[0] : 0u, ok ? q[4] : 0u};
      mma_e4m3_16832(acc[g], a, b);
    }
  }
  const float s0 = e8m0_value(page[kIeAt + c0 % kP + r0]), s1 = e8m0_value(page[kIeAt + c0 % kP + r0 + 8]);
#pragma unroll
  for (int g = 0; g < G; g++) {
    const int tk = tk0 + 2 * g + t4 / 2, h = t4 % 2 * 2;  // the lane's columns: heads h, h + 1 of token tk
    const float f0 = tk < T ? fac[tk * M::kIdxHeads + h] : 0.f, f1 = tk < T ? fac[tk * M::kIdxHeads + h + 1] : 0.f;
    float u = fmaxf(acc[g][0], 0.f) * f0 + fmaxf(acc[g][1], 0.f) * f1;
    float d = fmaxf(acc[g][2], 0.f) * f0 + fmaxf(acc[g][3], 0.f) * f1;
    u += __shfl_xor_sync(0xffffffffu, u, 1), d += __shfl_xor_sync(0xffffffffu, d, 1);
    if (t4 % 2 || tk >= T) continue;
    const int p = p0 + tk;
    if (c0 + r0 <= p) keys[tk * stride + c0 + r0] = order_key(u * s0);
    if (c0 + r0 + 8 <= p) keys[tk * stride + c0 + r0 + 8] = order_key(d * s1);
  }
}

constexpr int kSelThreads = 1024;
__device__ int block_scan(int v, int* total) {  // exclusive prefix sum over the block
  __shared__ int ws[kSelThreads / 32];
  __shared__ int tot;
  const int lane = threadIdx.x % 32, w = threadIdx.x / 32, nw = blockDim.x / 32;
  int x = v;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int a = __shfl_up_sync(0xffffffffu, x, d);
    if (lane >= d) x += a;
  }
  __syncthreads();
  if (lane == 31) ws[w] = x;
  __syncthreads();
  if (w == 0) {
    const int own = lane < nw ? ws[lane] : 0;
    int y = own;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int a = __shfl_up_sync(0xffffffffu, y, d);
      if (lane >= d) y += a;
    }
    if (lane < nw) ws[lane] = y - own;
    if (lane == nw - 1) tot = y;
  }
  __syncthreads();
  *total = tot;
  return ws[w] + x - v;
}

// Block per token: a radix select of the kIdxTopK-th largest key, then the cells above it and the first ones equal to
// it, in position order.
__global__ void __launch_bounds__(kSelThreads) idx_select_kernel(const uint32_t* keys0, int64_t stride, int t0, Seq sq,
                                                                 int32_t* sel, int32_t* nsel) {
  pdl_trigger();
  pdl_wait();
  constexpr int S = M::kIdxTopK;
  const int t = t0 + blockIdx.x, n = sq.pos(t) + 1;
  int32_t* out = sel + int64_t(t) * S;
  if (n <= S) {
    for (int c = threadIdx.x; c < n; c += kSelThreads) out[c] = c;
    if (threadIdx.x == 0) nsel[t] = n;
    return;
  }
  const uint32_t* keys = keys0 + int64_t(blockIdx.x) * stride;
  __shared__ int hist[256];
  __shared__ uint32_t s_prefix;
  __shared__ int s_left;
  uint32_t prefix = 0, mask = 0;
  int left = S;
  for (int shift = 24; shift >= 0; shift -= 8) {
    if (threadIdx.x < 256) hist[threadIdx.x] = 0;
    __syncthreads();
    for (int c = threadIdx.x; c < n; c += kSelThreads) {
      const uint32_t key = keys[c];
      if ((key & mask) == prefix) atomicAdd(&hist[(key >> shift) & 255], 1);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      int cum = 0, d = 255;
      for (; d > 0 && cum + hist[d] < left; d--) cum += hist[d];
      s_prefix = prefix | (uint32_t(d) << shift), s_left = left - cum;
    }
    __syncthreads();
    prefix = s_prefix, left = s_left, mask |= 255u << shift;
  }
  const int per = (n + kSelThreads - 1) / kSelThreads, c0 = min(n, int(threadIdx.x) * per), c1 = min(n, c0 + per);
  int eq = 0, tot;
  for (int c = c0; c < c1; c++) eq += keys[c] == prefix;
  const int rank = block_scan(eq, &tot);
  int cnt = 0;
  for (int c = c0, r = rank; c < c1; c++) cnt += keys[c] > prefix || (keys[c] == prefix && r++ < left);
  int o = block_scan(cnt, &tot);
  for (int c = c0, r = rank; c < c1; c++)
    if (keys[c] > prefix || (keys[c] == prefix && r++ < left)) out[o++] = c;
  if (threadIdx.x == 0) nsel[t] = tot;
}

// ---------------------------------------------------------------- attention

// Block (token, split): the split's cells in tiles of 32, staged in shared memory; warp w: query heads 2 w, 2 w + 1. A
// lane scores its cell of the tile, then sums its 8 value dimensions over the tile. Partials per (split, head): the
// largest score m, l = sum exp(score - m), and the values' sum [256].
constexpr int kAttnTile = 32, kAttnTiles = 2, kAttnSplits = M::kIdxTopK / (kAttnTile * kAttnTiles);  // 32
constexpr int kPartRow = M::kHeadDim + 2;
__global__ void __launch_bounds__(256) attn_kernel(const float* q, int ld, int t0, const int32_t* sel,
                                                   const int32_t* nsel, Seq sq, const uint8_t* pool, float* part) {
  pdl_trigger();
  pdl_wait();
  constexpr int D = M::kHeadDim, H = M::kHeads, C = kAttnTile;
  __shared__ __align__(16) float sq_[H][D];
  __shared__ uint32_t sk[D / 4][C];            // K codes, transposed: a lane reads its cell's column
  __shared__ __align__(8) uint32_t sv[C][D / 4];
  __shared__ float se[4][C];                   // the scales of K's halves and V's
  __shared__ float sp[H][C];
  const int t = t0 + blockIdx.x, split = blockIdx.y, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int n = nsel[t];
  float* out = part + (int64_t(blockIdx.x) * kAttnSplits + split) * H * kPartRow;
  float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f}, acc[2][8] = {};
  const int c0 = split * C * kAttnTiles;
  if (c0 < n) {
    for (int i = threadIdx.x; i < H * D / 4; i += 256)
      reinterpret_cast<float4*>(sq_)[i] = reinterpret_cast<const float4*>(q + int64_t(t) * ld)[i];
    for (int tile = 0; tile < kAttnTiles; tile++) {
      const int b = c0 + tile * C, cells = min(C, n - b);
      if (cells <= 0) break;
      __syncthreads();
      if (lane < cells) {  // warp w stages 32 bytes of K and V of each cell
        const int p = sel[int64_t(t) * M::kIdxTopK + b + lane], c = p % kP;
        const uint8_t* page = pool + int64_t(sq.table(t)[p / kP]) * kPageBytes;
#pragma unroll
        for (int h = 0; h < 2; h++) {
          const uint4 kx = reinterpret_cast<const uint4*>(page + c * D + warp * 32)[h];
          const uint4 vx = reinterpret_cast<const uint4*>(page + kVAt + c * D + warp * 32)[h];
          const int w0 = warp * 8 + h * 4;
          sk[w0][lane] = kx.x, sk[w0 + 1][lane] = kx.y, sk[w0 + 2][lane] = kx.z, sk[w0 + 3][lane] = kx.w;
          sv[lane][w0] = vx.x, sv[lane][w0 + 1] = vx.y, sv[lane][w0 + 2] = vx.z, sv[lane][w0 + 3] = vx.w;
        }
        if (warp < 4) se[warp][lane] = e8m0_value(page[(warp < 2 ? kKeAt : kVeAt) + 2 * c + warp % 2]);
      }
      __syncthreads();
      float sc[2] = {0.f, 0.f};
      const bool ok = lane < cells;
#pragma unroll
      for (int half = 0; half < 2; half++) {
        float d[2] = {0.f, 0.f};
#pragma unroll 8
        for (int i = 0; i < D / 8; i++) {
          const int w = half * (D / 8) + i;
          const float4 k = e4m3x4_to_float4(sk[w][lane]);
#pragma unroll
          for (int h = 0; h < 2; h++) {
            const float4 x = *reinterpret_cast<const float4*>(&sq_[2 * warp + h][4 * w]);
            d[h] = fmaf(k.x, x.x, fmaf(k.y, x.y, fmaf(k.z, x.z, fmaf(k.w, x.w, d[h]))));
          }
        }
        sc[0] += d[0] * se[half][lane], sc[1] += d[1] * se[half][lane];
      }
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const float x = ok ? sc[h] * (1.f / 16.f) : -INFINITY;  // 1 / sqrt(256)
        float mx = x;
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        const float nm = fmaxf(m[h], mx), keep = l[h] > 0.f ? expf(m[h] - nm) : 0.f;
        const float e = ok ? expf(x - nm) : 0.f;
        m[h] = nm, l[h] = l[h] * keep + warp_sum(e);
#pragma unroll
        for (int i = 0; i < 8; i++) acc[h][i] *= keep;
        sp[2 * warp + h][lane] = e;
      }
      __syncwarp();
      const int half = lane / 16;  // (the lane's 8 dimensions: 8 lane ..)
      for (int c = 0; c < cells; c++) {
        const uint2 vw = *reinterpret_cast<const uint2*>(&sv[c][2 * lane]);
        const float4 a = e4m3x4_to_float4(vw.x), b4 = e4m3x4_to_float4(vw.y);
        const float ve = se[2 + half][c];
#pragma unroll
        for (int h = 0; h < 2; h++) {
          const float pw = sp[2 * warp + h][c] * ve;
          acc[h][0] = fmaf(pw, a.x, acc[h][0]), acc[h][1] = fmaf(pw, a.y, acc[h][1]);
          acc[h][2] = fmaf(pw, a.z, acc[h][2]), acc[h][3] = fmaf(pw, a.w, acc[h][3]);
          acc[h][4] = fmaf(pw, b4.x, acc[h][4]), acc[h][5] = fmaf(pw, b4.y, acc[h][5]);
          acc[h][6] = fmaf(pw, b4.z, acc[h][6]), acc[h][7] = fmaf(pw, b4.w, acc[h][7]);
        }
      }
    }
  }
#pragma unroll
  for (int h = 0; h < 2; h++) {
    float* o = out + (2 * warp + h) * kPartRow;
    if (lane == 0) o[0] = m[h], o[1] = l[h];
#pragma unroll
    for (int i = 0; i < 8; i++) o[2 + lane * 8 + i] = acc[h][i];
  }
}

// A thread per (token, head, 32 dimensions).
__global__ void attn_combine_kernel(const float* part, int t0, int T, Out o) {
  pdl_trigger();
  pdl_wait();
  constexpr int D = M::kHeadDim, H = M::kHeads;
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= int64_t(T) * H * (D / 32)) return;
  const int64_t t = i / (H * (D / 32));
  const int h = int(i / (D / 32) % H), b = int(i % (D / 32));
  const float* p = part + (t * kAttnSplits * H + h) * kPartRow;
  constexpr int S = H * kPartRow;
  float mx = -INFINITY;
#pragma unroll
  for (int j = 0; j < kAttnSplits; j++) mx = fmaxf(mx, p[j * S]);
  float l = 0.f, v[32] = {};
  for (int j = 0; j < kAttnSplits; j++) {
    if (p[j * S + 1] == 0.f) continue;
    const float e = expf(p[j * S] - mx);
    l += p[j * S + 1] * e;
#pragma unroll
    for (int d = 0; d < 32; d++) v[d] = fmaf(p[j * S + 2 + b * 32 + d], e, v[d]);
  }
  const float inv = 1.f / l;
#pragma unroll
  for (int d = 0; d < 32; d++) v[d] *= inv;
  emit32(o, t0 + t, H * D, h * (D / 32) + b, v);
}

// ---------------------------------------------------------------- MoE

// Warp per token: lane l holds experts l + 32 j.
__global__ void route_kernel(const __grid_constant__ Part logits, const float* bias, int T, int32_t* ids, float* w) {
  pdl_trigger();
  pdl_wait();
  constexpr int J = M::kExperts / 32, K = M::kExpertsUsed;
  const int t = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x % 32;
  if (t >= T) return;
  float sc[J], v[J];
#pragma unroll
  for (int j = 0; j < J; j++) sc[j] = sigmoidf(at(logits, t, lane + 32 * j)), v[j] = sc[j] + bias[lane + 32 * j];
  float top[K];
  int topi[K];
#pragma unroll
  for (int k = 0; k < K; k++) {
    float bv = -INFINITY;
    int bi = INT_MAX;
#pragma unroll
    for (int j = 0; j < J; j++)
      if (v[j] > bv) bv = v[j], bi = lane + 32 * j;
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (ov > bv || (ov == bv && oi < bi)) bv = ov, bi = oi;
    }
    float s = 0.f;
#pragma unroll
    for (int j = 0; j < J; j++)
      if (lane + 32 * j == bi) s = sc[j], v[j] = -INFINITY;
    top[k] = __shfl_sync(0xffffffffu, s, bi % 32), topi[k] = bi;
  }
  if (lane == 0) {
    float sum = 0.f;
#pragma unroll
    for (int k = 0; k < K; k++) sum += top[k];
#pragma unroll
    for (int k = 0; k < K; k++) {
      ids[t * K + k] = topi[k], w[t * K + k] = top[k] / sum * M::kRoutedScale;
    }
  }
}

// The thread (of 512) with the largest key, the lowest one of equals; -1 when no key is > none.
__device__ int argmax_512(float key, float none, float* red, int* arg) {
  int e = threadIdx.x;
  for (int o = 16; o > 0; o >>= 1) {
    const float k = __shfl_xor_sync(0xffffffffu, key, o);
    const int f = __shfl_xor_sync(0xffffffffu, e, o);
    if (k > key || (k == key && f < e)) key = k, e = f;
  }
  if (threadIdx.x % 32 == 0) red[threadIdx.x / 32] = key, arg[threadIdx.x / 32] = e;
  __syncthreads();
  key = none, e = -1;
  for (int w = 0; w < M::kExperts / 32; w++)
    if (red[w] > key) key = red[w], e = arg[w];
  __syncthreads();
  return e;
}

// One block, a thread per expert.
__global__ void exchange_plan_kernel(const int32_t* ids, int T, const uint8_t** tab, int64_t up_bytes, const uint8_t* host,
                                     size_t host_bytes, float keep, float* prio, Exchange* x) {
  pdl_trigger();
  pdl_wait();
  constexpr int E = M::kExperts;
  static_assert(E == 512);
  __shared__ int cnt[E], arg[2][E / 32];
  __shared__ float red[2][E / 32];
  __shared__ const uint8_t* at[2];
  __shared__ float pr[2];
  const int e = threadIdx.x;
  cnt[e] = 0;
  __syncthreads();
  for (int a = e; a < T * M::kExpertsUsed; a += E) atomicAdd(&cnt[ids[a]], 1);
  __syncthreads();
  const int c = cnt[e];
  const float p = prio[e] * keep + float(c);
  prio[e] = p;
  const bool few = T <= kExchangeT, ram = size_t(tab[e] - host) < host_bytes;
  bool hot = ram && c > 0, cold = !ram && (!few || c == 0);
  if (few && c > 0) atomicAdd(reinterpret_cast<unsigned long long*>(&x->uses[ram]), 1ull);
  int n = 0;
  for (; n < (few ? kExchanges : kExchangesPrompt); n++) {
    const int h = argmax_512(hot ? p : -1.f, -1.f, red[0], arg[0]);
    const int v = argmax_512(cold ? -p : -INFINITY, -INFINITY, red[1], arg[1]);
    if (h < 0 || v < 0) break;
    if (e == h) at[0] = tab[e], pr[0] = p;
    if (e == v) at[1] = tab[e], pr[1] = p;
    __syncthreads();
    if (!few && pr[0] <= 1.25f * pr[1] + 2.f) break;
    if (e == h) x->hot[n] = at[0], tab[e] = at[1], tab[E + e] = at[1] + up_bytes, hot = false;
    if (e == v) x->cold[n] = at[1], tab[e] = at[0], tab[E + e] = at[0] + up_bytes, cold = false;
    __syncthreads();
  }
  if (e == 0) x->n = n, x->moved += n;
}

// The planned experts trade places, 4 KB a block at a time.
constexpr int kCopyBlocks = 336, kCopyThreads = 256;
__global__ void exchange_kernel(const Exchange* x, int64_t words) {
  pdl_trigger();
  pdl_wait();
  const int64_t units = (words + kCopyThreads - 1) / kCopyThreads, all = units * x->n;
  for (int64_t u = blockIdx.x; u < all; u += kCopyBlocks) {
    const int64_t i = u / units, w = (u % units) * kCopyThreads + threadIdx.x;
    if (w >= words) continue;
    auto* h = reinterpret_cast<uint4*>(const_cast<uint8_t*>(x->hot[i])) + w;
    auto* c = reinterpret_cast<uint4*>(const_cast<uint8_t*>(x->cold[i])) + w;
    const uint4 a = *h, b = *c;
    *c = a, *h = b;
  }
}

__global__ void __launch_bounds__(kSelThreads) group_kernel(const int32_t* eids, int A, int tile_rows, int max_tiles,
                                                            int32_t* slot, int32_t* map, int4* tiles) {
  pdl_trigger();
  pdl_wait();
  constexpr int E = M::kExperts;
  __shared__ int cnt[E], off[E];
  const int e = threadIdx.x;
  if (e < E) cnt[e] = 0;
  __syncthreads();
  for (int a = e; a < A; a += kSelThreads) slot[a] = atomicAdd(&cnt[eids[a]], 1);
  __syncthreads();
  const int c = e < E ? cnt[e] : 0, tc = (c + tile_rows - 1) / tile_rows;
  int tot;
  const int o = block_scan(c, &tot), to = block_scan(tc, &tot);
  if (e < E) off[e] = o;
  for (int i = tot + e; i < max_tiles; i += kSelThreads) tiles[i] = make_int4(-1, 0, 0, 0);
  for (int j = 0; j < tc; j++) tiles[to + j] = make_int4(e, o + j * tile_rows, o + c, 0);
  __syncthreads();
  for (int a = e; a < A; a += kSelThreads) {
    const int r = off[eids[a]] + slot[a];
    slot[a] = r, map[r] = a / M::kExpertsUsed;
  }
}

// A block a token, a thread per 32 values.
__global__ void combine_kernel(const __grid_constant__ Part y, const int32_t* slot, const float* w, const float* nw,
                               Out out) {
  pdl_trigger();
  pdl_wait();
  const int64_t t = blockIdx.x;
  const int b = threadIdx.x;
  float v[32], sq = 0.f;
#pragma unroll
  for (int d = 0; d < 32; d++) v[d] = 0.f;
  const int64_t stride = int64_t(y.rows) * y.N;
  for (int j = 0; j < M::kExpertsUsed; j++) {
    const int64_t a = t * M::kExpertsUsed + j;
    const float* p = y.p + int64_t(slot ? slot[a] : a) * y.N + b * 32;
    float u[32];
#pragma unroll
    for (int d = 0; d < 32; d++) u[d] = 0.f;
    for (int k = 0; k < y.splits; k++)
#pragma unroll
      for (int d = 0; d < 32; d++) u[d] += p[k * stride + d];
#pragma unroll
    for (int d = 0; d < 32; d++) v[d] += u[d] * w[a];
  }
#pragma unroll
  for (int d = 0; d < 32; d++) sq += v[d] * v[d];
  // (24 threads: a sum over one warp, the idle lanes absent)
  __shared__ float red[M::kLatent / 32];
  red[b] = sq;
  __syncthreads();
  float sum = 0.f;
#pragma unroll
  for (int i = 0; i < M::kLatent / 32; i++) sum += red[i];
  const float r = rsqrtf(sum / M::kLatent + M::kEps);
#pragma unroll
  for (int d = 0; d < 32; d++) v[d] *= r * nw[b * 32 + d];
  emit32(out, t, M::kLatent, b, v);
}

// Rows map[r] of a q8_1 activation (codes [K], scales [K / 32]) -> row r. A thread per 32 values.
__global__ void gather_kernel(const int8_t* q, const float2* ds, const int32_t* map, int n, int K, int8_t* dq,
                              float2* dds) {
  pdl_trigger();
  pdl_wait();
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= int64_t(n) * (K / 32)) return;
  const int64_t src = int64_t(map[i / (K / 32)]) * (K / 32) + i % (K / 32);
  const uint4* a = reinterpret_cast<const uint4*>(q + src * 32);
  uint4* b = reinterpret_cast<uint4*>(dq + i * 32);
  b[0] = a[0], b[1] = a[1], dds[i] = ds[src];
}

// A block a token, a thread per 32 values.
__global__ void add_norm_kernel(Part a, Part b, Part c, const float* w, float* sum, Out o) {
  pdl_trigger();
  pdl_wait();
  const int64_t t = blockIdx.x;
  const int k = threadIdx.x;
  float v[32], sq = 0.f;
#pragma unroll
  for (int j = 0; j < 32; j++) {
    v[j] = at(a, t, k * 32 + j);
    if (b.p) v[j] += at(b, t, k * 32 + j);
    if (c.p) v[j] += at(c, t, k * 32 + j);
    if (sum) sum[t * kD + k * 32 + j] = v[j];
    sq += v[j] * v[j];
  }
  const float r = rsqrtf(block_sum(sq) / kD + M::kEps);
#pragma unroll
  for (int j = 0; j < 32; j++) v[j] *= r * w[k * 32 + j];
  emit32(o, t, kD, k, v);
}

// Blocks (token, half): the embedding's, the hidden row's.
__global__ void mtp_input_kernel(const bf16* table, const bf16* mm, const int32_t* ids, const float* hid, const float* we,
                                 const float* wh, Out o) {
  pdl_trigger();
  pdl_wait();
  const int64_t t = blockIdx.x;
  const int k = threadIdx.x;
  const bool e = blockIdx.y == 0;
  float v[32], sq = 0.f;
  const bf16* er = ids[t] >= M::kVocab ? mm + int64_t(ids[t] - M::kVocab) * kD : table + int64_t(ids[t]) * kD;
#pragma unroll
  for (int j = 0; j < 32; j++) {
    v[j] = e ? __bfloat162float(er[k * 32 + j]) : hid[t * kD + k * 32 + j];
    sq += v[j] * v[j];
  }
  const float r = rsqrtf(block_sum(sq) / kD + M::kEps);
  const float* w = e ? we : wh;
#pragma unroll
  for (int j = 0; j < 32; j++) v[j] *= r * w[k * 32 + j];
  emit32(o, t, 2 * kD, (e ? 0 : kD / 32) + k, v);
}

__global__ void lane_hidden_kernel(float* rows, const LaneMap* lm, float* at0, int64_t stride, bool to_slot) {
  pdl_trigger();
  pdl_wait();
  const int t = blockIdx.x;
  float4* a = reinterpret_cast<float4*>(rows + int64_t(t) * kD);
  float4* b = reinterpret_cast<float4*>(at0 + lm->slot[t] * stride + int64_t(lm->depth[t]) * kD);
  for (int i = threadIdx.x; i < kD / 4; i += blockDim.x) {
    if (to_slot) b[i] = a[i];
    else a[i] = b[i];
  }
}

__global__ void verify_ids_kernel(const LaneMap* lm, int lanes, const int32_t* last, const int32_t* drafts, int32_t* ids) {
  pdl_trigger();
  pdl_wait();
  const int z = threadIdx.x / kLaneRows, d = threadIdx.x % kLaneRows;
  if (z >= lanes || lm->first[z] + d >= lm->first[z + 1]) return;
  ids[lm->first[z] + d] = d ? drafts[(d - 1) * kMaxLanes + z] : last[z];
}

inline dim3 per_item(int64_t n, int threads) { return dim3(unsigned((n + threads - 1) / threads)); }

}  // namespace

void embed(const bf16* table, const bf16* mm, const int32_t* ids, int T, float* h, cudaStream_t s) {
  launch_pdl(embed_kernel, per_item(int64_t(T) * (kD / 8), 128), dim3(128), 0, s, table, mm, ids, T, h);
  Q27_CUDA(cudaGetLastError());
}

void read_norm(const float* h, int T, const float* read, const float* w, const Out& out, cudaStream_t s) {
  Reads r;
  for (int i = 0; i < kS; i++) r.c[i] = read[i];
  launch_pdl(read_norm_kernel, dim3(T), dim3(kD / 32), 0, s, h, r, w, out);
  Q27_CUDA(cudaGetLastError());
}

void write_back(float* h, int T, const float* mix, const float* write, const Part& y0, const Part& y1, cudaStream_t s) {
  Writes c;
  for (int r = 0; r < kS; r++) {
    c.w[r] = write[r];
    for (int k = 0; k < kS; k++) c.mix[r][k] = mix[r * kS + k];
  }
  launch_pdl(write_back_kernel, per_item(int64_t(T) * kD, 256), dim3(256), 0, s, h, T, c, y0, y1);
  Q27_CUDA(cudaGetLastError());
}

void reduce(const Part& in, bool relu2, const Out& out, cudaStream_t s) {
  Q27_CHECK(in.N % 32 == 0, "reduce: rows a multiple of 32");
  launch_pdl(reduce_kernel, per_item(int64_t(in.rows) * (in.N / 32), 128), dim3(128), 0, s, in, relu2, out);
  Q27_CUDA(cudaGetLastError());
}

void copy_cols(const Part& in, int n, float* dst, int ld, int col, cudaStream_t s) {
  launch_pdl(copy_cols_kernel, per_item(int64_t(in.rows) * n, 256), dim3(256), 0, s, in, n, dst, ld, col);
  Q27_CUDA(cudaGetLastError());
}

void gdp_prep(const float* qkvz, int ld, const Part& ab, const float* conv, const float* conv_w, const float* a,
              const float* dt, int T, float* q, float* k, float* v, float* g, float* beta, cudaStream_t s,
              const LaneMap* lm, int64_t stride) {
  launch_pdl(gdp_prep_kernel, dim3(T, M::kKHeads), dim3(kPrepThreads), 0, s, qkvz, ld, ab, conv, conv_w, a, dt, q, k, v,
             g, beta, lm, stride);
  Q27_CUDA(cudaGetLastError());
}

void gdp_conv_state(const float* qkvz, int ld, int T, const float* conv, float* conv_out, cudaStream_t s) {
  launch_pdl(gdp_conv_state_kernel, per_item(M::kConvDim, 256), dim3(256), 0, s, qkvz, ld, T, conv, conv_out);
  Q27_CUDA(cudaGetLastError());
}

void gdp_out(const float* o, const float* z, int ldz, const float* w, int T, const Out& out, cudaStream_t s) {
  launch_pdl(gdp_out_kernel, per_item(int64_t(T) * M::kVHeads, 32), dim3(32), 0, s, o, z, ldz, w, T, out);
  Q27_CUDA(cudaGetLastError());
}

void kv_store(const float* qkv, int ld, int k_at, int v_at, const Part& ik, const float* ikn_w, const float* ikn_b,
              int T, const Seq& q, uint8_t* pool, cudaStream_t s) {
  launch_pdl(kv_store_kernel, dim3(T), dim3(160), 0, s, qkv, ld, k_at, v_at, ik, ikn_w, ikn_b, q, pool);
  Q27_CUDA(cudaGetLastError());
}

void layer_norm(const float* x, int T, const float* w, const float* b, const Out& out, cudaStream_t s) {
  launch_pdl(layer_norm_kernel, dim3(T), dim3(kD / 32), 0, s, x, w, b, out);
  Q27_CUDA(cudaGetLastError());
}

size_t select_ws_bytes(int T, int len) {
  const size_t r = std::min(T, kSelRows);
  return r * (M::kIdxHeads * (M::kIdxDim + 4) + size_t(round_up(len, 64)) * 4);
}

void select_cells(const Part& iq, const Part& iw, int T, int len, const Seq& q, const uint8_t* pool, int32_t* sel,
                  int32_t* nsel, void* ws, cudaStream_t s) {
  const int64_t stride = round_up(len, 64);
  const int R = std::min(T, kSelRows);
  uint32_t* keys = static_cast<uint32_t*>(ws);
  uint32_t* codes = keys + R * stride;
  float* fac = reinterpret_cast<float*>(codes + R * M::kIdxHeads * (M::kIdxDim / 4));
  for (int t0 = 0; t0 < T; t0 += R) {
    const int n = std::min(R, T - t0);
    if (len > M::kIdxTopK) {
      launch_pdl(idx_query_kernel, dim3(n), dim3(32 * M::kIdxHeads), 0, s, iq, iw, t0, codes, fac);
      Q27_CUDA(cudaGetLastError());
      const unsigned cells = unsigned((len + 127) / 128);
      if (q.lm)
        launch_pdl(idx_score_kernel<1>, dim3(cells, q.pairs), dim3(256), 0, s, codes, fac, n, t0, q, pool, keys, stride);
      else if (n <= 2) launch_pdl(idx_score_kernel<1>, dim3(cells, 1), dim3(256), 0, s, codes, fac, n, t0, q, pool, keys, stride);
      else launch_pdl(idx_score_kernel<8>, dim3(cells, (n + 15) / 16), dim3(256), 0, s, codes, fac, n, t0, q, pool, keys, stride);
      Q27_CUDA(cudaGetLastError());
    }
    launch_pdl(idx_select_kernel, dim3(n), dim3(kSelThreads), 0, s, keys, stride, t0, q, sel, nsel);
    Q27_CUDA(cudaGetLastError());
  }
}

size_t attention_ws_bytes(int T) {
  return size_t(std::min(T, kSelRows)) * kAttnSplits * M::kHeads * kPartRow * 4;
}

void attention(const float* q, int ld, int T, const int32_t* sel, const int32_t* nsel, const Seq& sq,
               const uint8_t* pool, const Out& out, void* ws, cudaStream_t s) {
  float* part = static_cast<float*>(ws);
  for (int t0 = 0; t0 < T; t0 += kSelRows) {
    const int n = std::min(kSelRows, T - t0);
    launch_pdl(attn_kernel, dim3(n, kAttnSplits), dim3(256), 0, s, q, ld, t0, sel, nsel, sq, pool, part);
    Q27_CUDA(cudaGetLastError());
    launch_pdl(attn_combine_kernel, per_item(int64_t(n) * M::kHeads * (M::kHeadDim / 32), 128), dim3(128), 0, s, part,
               t0, n, out);
    Q27_CUDA(cudaGetLastError());
  }
}

void route(const Part& logits, const float* bias, int T, int32_t* ids, float* w, cudaStream_t s) {
  launch_pdl(route_kernel, per_item(T, 4), dim3(128), 0, s, logits, bias, T, ids, w);
  Q27_CUDA(cudaGetLastError());
}

void exchange_experts(const int32_t* ids, int T, const uint8_t** tab, int64_t up_bytes, int64_t bytes, const uint8_t* host,
                      size_t host_bytes, float* prio, Exchange* x, cudaStream_t s) {
  const float keep = std::exp2(-float(T) / kUseHalfLife);
  launch_pdl(exchange_plan_kernel, dim3(1), dim3(M::kExperts), 0, s, ids, T, tab, up_bytes, host, host_bytes, keep, prio, x);
  launch_pdl(exchange_kernel, dim3(kCopyBlocks), dim3(kCopyThreads), 0, s, x, bytes / 16);
  Q27_CUDA(cudaGetLastError());
}

int group_tiles(int A, int tile_rows) { return std::min(A, M::kExperts) + A / tile_rows; }

void group(const int32_t* eids, int A, int tile_rows, int max_tiles, int32_t* slot, int32_t* map, int4* tiles,
           cudaStream_t s) {
  launch_pdl(group_kernel, dim3(1), dim3(kSelThreads), 0, s, eids, A, tile_rows, max_tiles, slot, map, tiles);
  Q27_CUDA(cudaGetLastError());
}

void combine(const Part& y, const int32_t* slot, const float* w, const float* nw, int T, const Out& out,
             cudaStream_t s) {
  launch_pdl(combine_kernel, dim3(T), dim3(M::kLatent / 32), 0, s, y, slot, w, nw, out);
  Q27_CUDA(cudaGetLastError());
}

void gather_q8(const int8_t* q, const float2* ds, const int32_t* map, int n, int K, int8_t* dq, float2* dds,
               cudaStream_t s) {
  launch_pdl(gather_kernel, per_item(int64_t(n) * (K / 32), 128), dim3(128), 0, s, q, ds, map, n, K, dq, dds);
  Q27_CUDA(cudaGetLastError());
}

void add_norm(const Part& a, const Part& b, const Part& c, const float* w, float* sum, const Out& out, cudaStream_t s) {
  launch_pdl(add_norm_kernel, dim3(a.rows), dim3(kD / 32), 0, s, a, b, c, w, sum, out);
  Q27_CUDA(cudaGetLastError());
}

void mtp_input(const bf16* table, const bf16* mm, const int32_t* ids, const float* hid, const float* we, const float* wh, int T,
               const Out& out, cudaStream_t s) {
  launch_pdl(mtp_input_kernel, dim3(T, 2), dim3(kD / 32), 0, s, table, mm, ids, hid, we, wh, out);
  Q27_CUDA(cudaGetLastError());
}

void lane_hidden(float* rows, const LaneMap* lm, int T, float* at0, int64_t stride, bool to_slot, cudaStream_t s) {
  launch_pdl(lane_hidden_kernel, dim3(T), dim3(256), 0, s, rows, lm, at0, stride, to_slot);
  Q27_CUDA(cudaGetLastError());
}

void verify_ids(const LaneMap* lm, int lanes, const int32_t* last, const int32_t* drafts, int32_t* ids, cudaStream_t s) {
  launch_pdl(verify_ids_kernel, dim3(1), dim3(kStepRows), 0, s, lm, lanes, last, drafts, ids);
  Q27_CUDA(cudaGetLastError());
}

void gdp_commit(const float* qkv, const float* k, const float* v, const float* g, const float* beta, int rows, int layers,
                const LaneMap* lm, const int32_t* keep, int lanes, float* conv, float* ssm, int64_t stride,
                cudaStream_t s) {
  gdp_replay(k, v, g, beta, rows, layers, lm, keep, lanes, ssm, stride, s);
  launch_pdl(conv_commit_kernel, dim3(per_item(M::kConvDim, 256).x, layers, lanes), dim3(256), 0, s, qkv, rows, lm, keep,
             conv, stride);
  Q27_CUDA(cudaGetLastError());
}

}  // namespace q27::nc
