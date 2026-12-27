// See mx.h. The weights are the A operand (16 rows a warp), the activations the B operand (8 rows an MMA).
#include "mx.h"

#include <algorithm>

#include "launch.cuh"
#include "mma.cuh"
#include "mx.cuh"
#include "mx_gemm.cuh"

namespace q27::nc {
namespace {

template <Mx F, int G>
__global__ void __launch_bounds__(kWarps * 32) mx_gemm_kernel(const __grid_constant__ GemmArgs p) {
  pdl_trigger();
  pdl_wait();
  mx_gemm_body<F, G>(p, blockIdx.x, blockIdx.y, blockIdx.z);
}

// Many rows: 128 of them (a tile of an expert's, `by`) by 128 weight rows a CTA. The warps share the activations: they
// come through a ring of stages in shared memory (128 bytes a row and the rows' scales), the weights straight into the
// registers a stage ahead. The sums and their order are mx_gemm_body's, so are the bits.
constexpr int kRows = kMxGroupRows, kGroups = kRows / 8, kRing = 3, kRowBytes = 128;
__device__ __forceinline__ void cp_async4(uint32_t smem, const void* g) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(smem), "l"(g));
}

// C: the matrix by columns. Its codes come through the ring too, [step][two tiles][byte] 16 bytes: read in place, each
// lane's would be on a cache line of its own.
constexpr int kCodes = 4 * 2048;
template <Mx F, bool C>
__global__ void __launch_bounds__(kWarps * 32) mx_gemm_rows_kernel(const __grid_constant__ GemmArgs p) {
  __shared__ __align__(128) uint8_t ring[kRing][kRows * kRowBytes];
  __shared__ uint32_t scale[kRing][kRows];
  __shared__ __align__(16) uint8_t codes[C ? kRing * kCodes : 16];
  pdl_trigger();
  pdl_wait();
  constexpr bool kB16 = F == Mx::B16;
  constexpr int kSteps = kB16 ? 2 : 4, L = int(mx_step_bytes(F) / 32), R = L / 4;  // steps a stage; a lane's bytes, words
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, r0 = lane / 4, t4 = lane % 4;
  const uint8_t* w = p.w;
  int first = blockIdx.y * kRows, end = p.rows;
  if (p.tiles) {
    const int4 t = p.tiles[blockIdx.y];
    if (t.x < 0) return;
    w = p.tab[t.x], first = t.y, end = t.z;
  }
  const int count = min(kRows, end - first), groups = (count + 7) / 8;
  const int tile = blockIdx.x * kWarps + warp;
  const bool mine = tile * 16 < p.N;
  const uint8_t* piece = w + blockIdx.x * kWarps * mx_tile_bytes(F, p.K);  // (by columns)
  w += tile * mx_tile_bytes(F, p.K);
  const int steps = p.K / 32, stages = steps / kSteps, seg_stages = mx_seg(F) / 32 / kSteps;

  // Two threads a row, 64 bytes each; the 16-byte pieces of row r at c ^ (r % 8): ldmatrix without bank conflicts
  const int row = threadIdx.x / 2, half = threadIdx.x % 2;
  const int64_t ar = row < count ? (p.map ? p.map[first + row] : first + row) : -1;
  const uint8_t* q = p.q + ar * (int64_t(p.K) * (kB16 ? 2 : 1)) + half * 64;
  const uint8_t* e = p.e + ar * steps;
  const uint32_t ring0 = uint32_t(__cvta_generic_to_shared(ring)), scale0 = uint32_t(__cvta_generic_to_shared(scale)), codes0 = uint32_t(__cvta_generic_to_shared(codes));
  auto fetch = [&](int i) {
    if (i < stages && ar >= 0) {
      const uint32_t d = ring0 + (i % kRing * kRows + row) * kRowBytes;
#pragma unroll
      for (int c = 0; c < 4; c++) cp_async16z(d + ((half * 4 + c) ^ (row % 8)) * 16, q + int64_t(i) * kRowBytes + c * 16, true);
      if (!kB16 && half == 0) cp_async4(scale0 + (i % kRing * kRows + row) * 4, e + i * 4);
    }
    if constexpr (C) {
      for (int x = threadIdx.x; i < stages && x < kCodes / 16; x += kWarps * 32) {
        const int j = x / 128, b = x % 128 / 4, u = x % 4;
        cp_async16z(codes0 + (i % kRing * kCodes / 16 + j * 128 + u * 32 + b) * 16, piece + (i * kSteps + j) * kColRecord + 128 + (b * 4 + u) * 16, true);
      }
    }
    cp_commit();
  };
  uint32_t next[kSteps][R], nscale[2] = {0u, 0u};
  auto weights = [&](int i) {
    if (!mine || i >= stages) return;
#pragma unroll
    for (int j = 0; j < kSteps; j++) {
      const uint8_t* src = w + (i * kSteps + j) * mx_step_bytes(F) + lane * L;
      if constexpr (R == 2) {
        if (C) break;  // (from the ring)
        const uint2 v = __ldg(reinterpret_cast<const uint2*>(src));
        next[j][0] = v.x, next[j][1] = v.y;
      } else {
#pragma unroll
        for (int k = 0; k < R; k += 4) {
          const uint4 v = __ldg(reinterpret_cast<const uint4*>(src) + k / 4);
          next[j][k] = v.x, next[j][k + 1] = v.y, next[j][k + 2] = v.z, next[j][k + 3] = v.w;
        }
      }
    }
    if constexpr (!kB16) {
      const uint32_t* sw = reinterpret_cast<const uint32_t*>(w + steps * mx_step_bytes(F) + i * 64);
      if constexpr (C) column_scales(piece + i * kSteps * kColRecord, warp, nscale);
      else if constexpr (F == Mx::W4) nscale[0] = __ldg(sw + r0), nscale[1] = __ldg(sw + r0 + 8);
      else nscale[0] = __ldg(sw + r0 + (t4 == 1 ? 8 : 0));
    }
  };

  float tot[kGroups][4], acc[kGroups][4];
#pragma unroll
  for (int g = 0; g < kGroups; g++)
#pragma unroll
    for (int i = 0; i < 4; i++) tot[g][i] = 0.f, acc[g][i] = 0.f;
  fetch(0), fetch(1);
  weights(0);
  for (int i = 0; i < stages; i++) {
    cp_wait<1>();
    __syncthreads();  // (stage i is there, and every warp is done with stage i - 1: its place takes stage i + 2)
    fetch(i + 2);
    if (!mine) continue;
    uint32_t a[kSteps][F == Mx::W4 ? 4 : R], sw[2] = {nscale[0], nscale[1]};
#pragma unroll
    for (int j = 0; j < kSteps; j++) {
      if constexpr (C) {
        const uint2 v = column_turn(*reinterpret_cast<const uint2*>(codes + i % kRing * kCodes + (j * 128 + warp / 2 * 32 + column_byte()) * 16 + warp % 2 * 8));
        next[j][0] = v.x, next[j][1] = v.y;
      }
      if constexpr (F == Mx::W4) {
        a[j][0] = e2m1_to_i8(next[j][0]), a[j][1] = e2m1_to_i8(next[j][0] >> 4);
        a[j][2] = e2m1_to_i8(next[j][1]), a[j][3] = e2m1_to_i8(next[j][1] >> 4);
      } else {
#pragma unroll
        for (int k = 0; k < R; k++) a[j][k] = next[j][k];
      }
    }
    weights(i + 1);
    const uint32_t base = ring0 + i % kRing * (kRows * kRowBytes) + lane % 8 * kRowBytes;
    const uint32_t* sr = scale[i % kRing];
#pragma unroll
    for (int g = 0; g < kGroups; g++) {
      if (g >= groups) break;
      uint32_t b[2][4];
#pragma unroll
      for (int h = 0; h < 2; h++) ldsm_x4(b[h], base + g * 8 * kRowBytes + ((h * 4 + lane / 8) ^ (lane % 8)) * 16);
      if constexpr (kB16) {
#pragma unroll
        for (int j = 0; j < 2; j++) mma_bf16_16816(acc[g], a[j], b[j]), mma_bf16_16816(acc[g], a[j] + 4, b[j] + 2);
      } else if constexpr (F == Mx::W8) {
        const uint32_t sa = sr[g * 8 + r0];
#pragma unroll
        for (int j = 0; j < 4; j++) mma_mx8(acc[g], a[j], b[j / 2] + j % 2 * 2, (sw[0] >> (8 * j)) & 255u, (sa >> (8 * j)) & 255u);
      } else {
        const uint32_t c0 = sr[g * 8 + 2 * t4], c1 = sr[g * 8 + 2 * t4 + 1];
#pragma unroll
        for (int j = 0; j < 4; j++) {
          // The integer sums (below 2^17) on top of 1.5 x 2^23: read as floats, less that, they are the values
          constexpr int kBias = 0x4b400000;
          int d[4] = {kBias, kBias, kBias, kBias};
          mma_i8_16832(d, a[j], b[j / 2] + j % 2 * 2);
          const float s0 = e8m0_value((sw[0] >> (8 * j)) & 255u), s1 = e8m0_value((sw[1] >> (8 * j)) & 255u);
          const float x0 = e8m0_value((c0 >> (8 * j)) & 255u), x1 = e8m0_value((c1 >> (8 * j)) & 255u);
          auto f = [&](int k) { return __int_as_float(d[k]) - 12582912.f; };
          acc[g][0] = fmaf(f(0), s0 * x0, acc[g][0]), acc[g][1] = fmaf(f(1), s0 * x1, acc[g][1]);
          acc[g][2] = fmaf(f(2), s1 * x0, acc[g][2]), acc[g][3] = fmaf(f(3), s1 * x1, acc[g][3]);
        }
      }
    }
    if ((i + 1) % seg_stages == 0 || i + 1 == stages) {
#pragma unroll
      for (int g = 0; g < kGroups; g++)
#pragma unroll
        for (int k = 0; k < 4; k++) tot[g][k] += acc[g][k], acc[g][k] = 0.f;
    }
  }
  if (!mine) return;
#pragma unroll
  for (int g = 0; g < kGroups; g++)
#pragma unroll
    for (int i = 0; i < 2; i++) {
      const int r = g * 8 + 2 * t4 + i;
      if (r >= count) continue;
      float* o = p.part + int64_t(first + r) * p.N + tile * 16 + r0;
      o[0] = tot[g][i], o[8] = tot[g][2 + i];
    }
}
void launch_rows(Mx f, dim3 grid, const GemmArgs& p, cudaStream_t s) {
  const dim3 block(kWarps * 32);
  if (f == Mx::W8) launch_pdl(mx_gemm_rows_kernel<Mx::W8, false>, grid, block, 0, s, p);
  else if (f == Mx::W4 && p.columns) launch_pdl(mx_gemm_rows_kernel<Mx::W4, true>, grid, block, 0, s, p);
  else if (f == Mx::W4) launch_pdl(mx_gemm_rows_kernel<Mx::W4, false>, grid, block, 0, s, p);
  else launch_pdl(mx_gemm_rows_kernel<Mx::B16, false>, grid, block, 0, s, p);
  Q27_CUDA(cudaGetLastError());
}

template <Mx F>
void launch(int G, dim3 grid, const GemmArgs& p, cudaStream_t s) {
  const dim3 block(kWarps * 32);
  switch (G) {
    case 1: launch_pdl(mx_gemm_kernel<F, 1>, grid, block, 0, s, p); break;
    case 2: launch_pdl(mx_gemm_kernel<F, 2>, grid, block, 0, s, p); break;
    default: launch_pdl(mx_gemm_kernel<F, 4>, grid, block, 0, s, p); break;
  }
  Q27_CUDA(cudaGetLastError());
}
void launch(Mx f, int G, dim3 grid, const GemmArgs& p, cudaStream_t s) {
  if (f == Mx::W8) launch<Mx::W8>(G, grid, p, s);
  else if (f == Mx::W4) launch<Mx::W4>(G, grid, p, s);
  else launch<Mx::B16>(G, grid, p, s);
}

void check(Mx f, int N, int K, const MxAct& a) {
  Q27_CHECK(N % 16 == 0 && K % 128 == 0, "mx: N a multiple of 16, K of 128");
  Q27_CHECK(f == Mx::B16 ? a.b != nullptr : f == Mx::W4 ? a.i && a.ie : a.q && a.e, "mx: the activations' format is missing");
}

// Thread per (tile, step, lane): the lane's fragment of the step.
__global__ void mx_tile_kernel(Mx f, MxSrc from, const uint8_t* src, const uint8_t* scales, int64_t rows, int K,
                               uint8_t* dst) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const int steps = K / 32;
  if (i >= rows / 16 * steps * 32) return;
  const int64_t tile = i / (int64_t(steps) * 32);
  const int st = int(i / 32 % steps), lane = int(i % 32), r0 = lane / 4, t4 = lane % 4;
  uint8_t* base = dst + tile * mx_tile_bytes(f, K);
  uint8_t* out = base + st * mx_step_bytes(f) + lane * (mx_step_bytes(f) / 32);
  if (f == Mx::B16) {
    uint32_t* o = reinterpret_cast<uint32_t*>(out);
    for (int h = 0; h < 2; h++)      // (the two k16 halves of the step)
      for (int j = 0; j < 4; j++) {  // a[j]: row r0 + 8 (j % 2), values 8 (j / 2) + 2 t4 ..
        const int64_t at = (tile * 16 + r0 + 8 * (j % 2)) * K + st * 32 + h * 16 + 8 * (j / 2) + 2 * t4;
        o[4 * h + j] = *reinterpret_cast<const uint32_t*>(src + at * 2);
      }
    return;
  }
  uint32_t word[4] = {};  // (W4: a nibble a byte)
  uint8_t sc[2];
  for (int j = 0; j < 2; j++) {
    const int64_t row = tile * 16 + r0 + 8 * j;
    const int64_t blk = row * steps + st;
    if (from == MxSrc::BF16) {
      const bf16* v = reinterpret_cast<const bf16*>(src) + blk * 32;
      if (scales) {
        sc[j] = scales[blk];
      } else {
        float amax = 0.f;
        for (int k = 0; k < 32; k++) amax = fmaxf(amax, fabsf(__bfloat162float(v[k])));
        sc[j] = e8m0_for(amax);
      }
      const float inv = e8m0_inv(sc[j]);
      for (int h = 0; h < 2; h++) {
        const bf16* u = v + 16 * h + 4 * t4;
        word[j + 2 * h] = pack_e4m3x4(__bfloat162float(u[0]) * inv, __bfloat162float(u[1]) * inv,
                                      __bfloat162float(u[2]) * inv, __bfloat162float(u[3]) * inv);
      }
    } else {
      const uint8_t* b = from == MxSrc::MXFP4 ? src + blk * 16 : src + blk * 17 + 1;
      sc[j] = from == MxSrc::MXFP4 ? scales[blk] : src[blk * 17];
      sc[j] = uint8_t(min(max(int(sc[j]) - 1, 1), 254));  // (e2m1_to_i8)
      for (int h = 0; h < 2; h++)
        for (int k = 0; k < 4; k++) {
          const int v = 16 * h + 4 * t4 + k;
          const uint32_t n = from == MxSrc::MXFP4 ? (b[v / 2] >> (4 * (v % 2))) & 15u : (b[v % 16] >> (4 * (v / 16))) & 15u;
          word[j + 2 * h] |= n << (8 * k);
        }
    }
  }
  uint32_t* o = reinterpret_cast<uint32_t*>(out);
  if (f == Mx::W8)
    o[0] = word[0], o[1] = word[1], o[2] = word[2], o[3] = word[3];
  else
    o[0] = word[0] | (word[1] << 4), o[1] = word[2] | (word[3] << 4);
  if (t4 == 0)
    for (int j = 0; j < 2; j++) base[steps * mx_step_bytes(f) + st / 4 * 64 + (r0 + 8 * j) * 4 + st % 4] = sc[j];
}

// Thread per 16 bytes of a matrix by columns: matrix, then the record and its word.
__global__ void mx_columns_kernel(int n, int N, int K, const uint8_t* src, uint8_t* dst, int64_t stride) {
  constexpr int kWords = kColRecord / 16;
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x, bytes = mx_bytes(Mx::W4, N, K), tb = mx_tile_bytes(Mx::W4, K);
  const int64_t m = i / (bytes / 16), at = i % (bytes / 16) * 16;
  if (m >= n) return;
  const int steps = K / 32, st = int(at / kColRecord % steps), x = int(at % kColRecord / 16);
  const uint8_t* tile = src + m * stride + at / kColRecord / steps * (kColRows / 16) * tb;
  static_assert(kWords == 8 + 128);
  uint32_t w[4] = {0, 0, 0, 0};
  for (int j = 0; j < 16; j++) {
    // (x < 8: tile x's 16 rows; else byte p of two tiles' registers)
    const int p = (x - 8) / 4, t = (x - 8) % 4 * 2 + j / 8;
    const uint32_t b = x < 8 ? tile[x * tb + steps * 256 + st / 4 * 64 + j * 4 + st % 4] : tile[t * tb + st * 256 + j % 8 * 32 + p];
    w[j / 4] |= b << (8 * (j % 4));
  }
  *reinterpret_cast<uint4*>(dst + m * stride + at) = make_uint4(w[0], w[1], w[2], w[3]);
}

// Thread per 32 values.
__global__ void mx_quant_kernel(const float* x, int64_t ld, int rows, int K, MxAct a) {
  pdl_trigger();
  pdl_wait();
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= int64_t(rows) * (K / 32)) return;
  const int64_t r = i / (K / 32), b = i % (K / 32);
  float v[32];
  const float4* src = reinterpret_cast<const float4*>(x + r * ld + b * 32);
#pragma unroll
  for (int j = 0; j < 8; j++) {
    const float4 f = src[j];
    v[4 * j] = f.x, v[4 * j + 1] = f.y, v[4 * j + 2] = f.z, v[4 * j + 3] = f.w;
  }
  if (a.q) store_mx8(v, a.q + i * 32, a.e + i);
  if (a.b) store_bf16x32(v, a.b + i * 32);
  if (a.i) store_mi8(v, a.i + i * 32, a.ie + i);
}

}  // namespace

void mx_columns(int n, int N, int K, const uint8_t* src, uint8_t* dst, int64_t stride, cudaStream_t s) {
  Q27_CHECK(N % kColRows == 0 && K % 128 == 0, "mx_columns: rows and K multiples of 128");
  mx_columns_kernel<<<dim3(unsigned((n * mx_bytes(Mx::W4, N, K) / 16 + 255) / 256)), dim3(256), 0, s>>>(n, N, K, src, dst, stride);
  Q27_CUDA(cudaGetLastError());
}

void mx_tile(Mx f, MxSrc from, const uint8_t* src, const uint8_t* scales, int64_t rows, int K, uint8_t* dst,
             cudaStream_t s) {
  Q27_CHECK(rows % 16 == 0 && K % 128 == 0, "mx_tile: rows a multiple of 16, K of 128");
  Q27_CHECK((f == Mx::W4) == (from != MxSrc::BF16), "mx_tile: MXFP4 from MXFP4, the others from BF16");
  Q27_CHECK(from != MxSrc::MXFP4 || scales, "mx_tile: MXFP4 scales");
  const int64_t n = rows * K / 16;
  mx_tile_kernel<<<dim3(unsigned((n + 255) / 256)), dim3(256), 0, s>>>(f, from, src, scales, rows, K, dst);
  Q27_CUDA(cudaGetLastError());
}

void mx_quant(const float* x, int64_t ld, int rows, int K, const MxAct& a, cudaStream_t s) {
  launch_pdl(mx_quant_kernel, dim3((int64_t(rows) * (K / 32) + 127) / 128), dim3(128), 0, s, x, ld, rows, K, a);
  Q27_CUDA(cudaGetLastError());
}

int mx_splits(Mx f, int rows, int K) { return rows > 32 ? 1 : (K + mx_seg(f) - 1) / mx_seg(f); }

int mx_gemm(Mx f, int rows, int N, int K, const MxAct& a, const uint8_t* w, float* part, cudaStream_t s) {
  if (rows == 0) return 1;
  check(f, N, K, a);
  const int splits = mx_splits(f, rows, K);
  GemmArgs p = {};
  p.rows = rows, p.N = N, p.K = K, p.segs = splits > 1 ? 1 : (K + mx_seg(f) - 1) / mx_seg(f), p.div = 1;
  set_act(p, f, a), p.w = w, p.part = part;
  // (a narrow result has few such blocks: those of 8 rows keep more of the GPU busy)
  if (rows > 32 && row_blocks(N) > 1) {
    launch_rows(f, dim3(row_blocks(N), (rows + kRows - 1) / kRows), p, s);
    return splits;
  }
  const int G = rows <= 8 || rows > 32 ? 1 : rows <= 16 ? 2 : 4;
  launch(f, G, dim3(row_blocks(N), (rows + 8 * G - 1) / (8 * G), splits), p, s);
  return splits;
}

int mx_experts_each(Mx f, int n, int N, int K, const MxAct& a, int div, const int32_t* eids, const uint8_t* const* tab,
                    float* part, cudaStream_t s, bool columns, const uint8_t* skip, size_t skip_bytes) {
  check(f, N, K, a);
  const int splits = (K + mx_seg(f) - 1) / mx_seg(f);
  GemmArgs p = {};
  p.rows = n, p.N = N, p.K = K, p.segs = 1, p.div = div;
  set_act(p, f, a), p.tab = tab, p.eids = eids, p.part = part;
  p.skip = skip, p.skip_bytes = skip_bytes, p.columns = columns;
  launch(f, 1, dim3(row_blocks(N), n, splits), p, s);
  return splits;
}

void mx_experts_grouped(Mx f, int ntiles, int N, int K, const MxAct& a, const int32_t* map, const int4* tiles,
                        const uint8_t* const* tab, float* d, cudaStream_t s, bool columns) {
  check(f, N, K, a);
  GemmArgs p = {};
  p.rows = 0, p.N = N, p.K = K, p.segs = (K + mx_seg(f) - 1) / mx_seg(f), p.div = 1;
  set_act(p, f, a), p.tab = tab, p.tiles = tiles, p.map = map;
  p.part = d, p.columns = columns;
  launch_rows(f, dim3(row_blocks(N), ntiles), p, s);
}

}  // namespace q27::nc
