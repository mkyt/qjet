// See mx.h. The weights are the A operand (16 rows a warp), the activations the B operand (8 rows an MMA).
#include "mx.h"

#include <algorithm>

#include "launch.cuh"
#include "mma.cuh"
#include "mx.cuh"

namespace q27::nc {
namespace {

constexpr int kWarps = 8;  // 128 weight rows a CTA

// FP8 m16n8k32 with E8M0 scales: sfa holds row r0's scale in the lanes l % 4 == 0 and row r0 + 8's in l % 4 == 1, sfb
// column r0's in l % 4 == 0 (PTX ISA, "Block Scaling for mma.sync", scale_vec::1X, selectors 0). D = C + (A sa)(B sb).
__device__ __forceinline__ void mma_mx8(float* acc, const uint32_t* a, const uint32_t* b, uint32_t sfa, uint32_t sfb) {
  asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%11, %12};\n"
      : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sfa), "h"(uint16_t(0)),
        "h"(uint16_t(0)), "r"(sfb));
}

// E2M1 nibbles (one a byte) as E4M3: shifted into place the code reads as the value times 2^-6 (0.5 as a subnormal);
// mx_tile adds 6 to the scales.
__device__ __forceinline__ uint32_t e2m1_to_e4m3(uint32_t x) {
  return ((x & 0x07070707u) << 2) | ((x & 0x08080808u) << 4);
}

struct GemmArgs {
  int rows, N, K, segs;         // segs: segments a split
  const uint8_t* q;             // activations: codes (BF16 rows for B16)
  const uint8_t* e;
  const uint8_t* w;             // one matrix, or
  const uint8_t* const* tab;    // the experts'
  const int32_t* eids;          // _each: row r's expert
  const int4* tiles;            // _grouped
  const int32_t* map;           // activation row of row r (null: r / div)
  int div;
  float* part;
};

template <Mx F, int G>
__global__ void __launch_bounds__(kWarps * 32) mx_gemm_kernel(const __grid_constant__ GemmArgs p) {
  pdl_trigger();
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, r0 = lane / 4, t4 = lane % 4;
  const int tile = blockIdx.x * kWarps + warp;
  const int64_t tb = mx_tile_bytes(F, p.K);
  if (tile * 16 >= p.N) return;
  pdl_wait();
  const uint8_t* w = p.w;
  int first = p.eids ? blockIdx.y : blockIdx.y * 8 * G;
  int count = p.eids ? 1 : min(8 * G, p.rows - first);
  if (p.tiles) {
    const int4 t = p.tiles[blockIdx.y];
    if (t.x < 0) return;
    w = p.tab[t.x], first = t.y, count = min(8 * G, t.z - t.y);
  } else if (p.eids) {
    w = p.tab[p.eids[first]];
  }
  w += tile * tb;
  const uint8_t* ws = w + p.K / 32 * mx_step_bytes(F) + (t4 == 1 ? r0 + 8 : r0) * 4;
  constexpr int kActBytes = F == Mx::B16 ? 2 : 1;
  int64_t ar[G];  // the lane's activation row a group (-1: past the end)
#pragma unroll
  for (int g = 0; g < G; g++) {
    const int r = g * 8 + r0;
    ar[g] = r < count ? (p.map ? p.map[first + r] : (first + r) / p.div) : -1;
  }
  const int steps = p.K / 32, seg_steps = kMxSeg / 32;
  const int st0 = blockIdx.z * p.segs * seg_steps, st1 = min(steps, st0 + p.segs * seg_steps);
  float tot[G][4], acc[G][4];
#pragma unroll
  for (int g = 0; g < G; g++)
#pragma unroll
    for (int i = 0; i < 4; i++) tot[g][i] = 0.f, acc[g][i] = 0.f;
  uint32_t sw = 0, sa[G];
  for (int st = st0; st < st1; st += 4) {  // (a segment is a multiple of 4 steps, K of 128)
    if constexpr (F != Mx::B16) {
      sw = __ldg(reinterpret_cast<const uint32_t*>(ws + st / 4 * 64));
#pragma unroll
      for (int g = 0; g < G; g++)
        sa[g] = ar[g] >= 0 ? *reinterpret_cast<const uint32_t*>(p.e + ar[g] * steps + st) : 0u;
    }
    uint32_t a[4][F == Mx::B16 ? 8 : 4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const uint8_t* src = w + (st + j) * mx_step_bytes(F) + lane * (mx_step_bytes(F) / 32);
      if constexpr (F == Mx::W8) {
        const uint4 v = __ldg(reinterpret_cast<const uint4*>(src));
        a[j][0] = v.x, a[j][1] = v.y, a[j][2] = v.z, a[j][3] = v.w;
      } else if constexpr (F == Mx::W4) {
        const uint2 v = __ldg(reinterpret_cast<const uint2*>(src));
        a[j][0] = e2m1_to_e4m3(v.x), a[j][1] = e2m1_to_e4m3(v.x >> 4);
        a[j][2] = e2m1_to_e4m3(v.y), a[j][3] = e2m1_to_e4m3(v.y >> 4);
      } else {
        const uint4 v = __ldg(reinterpret_cast<const uint4*>(src)), u = __ldg(reinterpret_cast<const uint4*>(src) + 1);
        a[j][0] = v.x, a[j][1] = v.y, a[j][2] = v.z, a[j][3] = v.w;
        a[j][4] = u.x, a[j][5] = u.y, a[j][6] = u.z, a[j][7] = u.w;
      }
    }
#pragma unroll
    for (int g = 0; g < G; g++) {
      const uint8_t* row = p.q + ar[g] * p.K * kActBytes + (st * 32 + t4 * (F == Mx::B16 ? 2 : 4)) * kActBytes;
      const bool ok = ar[g] >= 0;
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const uint32_t* b = reinterpret_cast<const uint32_t*>(row + j * 32 * kActBytes);
        if constexpr (F == Mx::B16) {
          const uint32_t b0[2] = {ok ? b[0] : 0u, ok ? b[4] : 0u}, b1[2] = {ok ? b[8] : 0u, ok ? b[12] : 0u};
          mma_bf16_16816(acc[g], a[j], b0);
          mma_bf16_16816(acc[g], a[j] + 4, b1);
        } else {
          const uint32_t bb[2] = {ok ? b[0] : 0u, ok ? b[4] : 0u};
          mma_mx8(acc[g], a[j], bb, (sw >> (8 * j)) & 255u, (sa[g] >> (8 * j)) & 255u);
        }
      }
    }
    if ((st + 4) % seg_steps == 0 || st + 4 >= st1) {
#pragma unroll
      for (int g = 0; g < G; g++)
#pragma unroll
        for (int i = 0; i < 4; i++) tot[g][i] += acc[g][i], acc[g][i] = 0.f;
    }
  }
  // C fragment: c[0..1] row r0, columns 2 t4 .. + 1; c[2..3] row r0 + 8.
  float* out = p.part + int64_t(blockIdx.z) * p.rows * p.N;
#pragma unroll
  for (int g = 0; g < G; g++)
#pragma unroll
    for (int i = 0; i < 2; i++) {
      const int r = g * 8 + 2 * t4 + i;
      if (r >= count) continue;
      float* o = out + int64_t(first + r) * p.N + tile * 16 + r0;
      o[0] = tot[g][i], o[8] = tot[g][2 + i];
    }
}

template <Mx F>
void launch(int G, dim3 grid, const GemmArgs& p, cudaStream_t s) {
  const dim3 block(kWarps * 32);
  switch (G) {
    case 1: launch_pdl(mx_gemm_kernel<F, 1>, grid, block, 0, s, p); break;
    case 2: launch_pdl(mx_gemm_kernel<F, 2>, grid, block, 0, s, p); break;
    case 4: launch_pdl(mx_gemm_kernel<F, 4>, grid, block, 0, s, p); break;
    case 8: launch_pdl(mx_gemm_kernel<F, 8>, grid, block, 0, s, p); break;
    default: launch_pdl(mx_gemm_kernel<F, 16>, grid, block, 0, s, p); break;
  }
  Q27_CUDA(cudaGetLastError());
}
void launch(Mx f, int G, dim3 grid, const GemmArgs& p, cudaStream_t s) {
  if (f == Mx::W8) launch<Mx::W8>(G, grid, p, s);
  else if (f == Mx::W4) launch<Mx::W4>(G, grid, p, s);
  else launch<Mx::B16>(G, grid, p, s);
}

int row_blocks(int N) { return (N + 16 * kWarps - 1) / (16 * kWarps); }
void check(Mx f, int N, int K, const MxAct& a) {
  Q27_CHECK(N % 16 == 0 && K % 128 == 0, "mx: N a multiple of 16, K of 128");
  Q27_CHECK(f == Mx::B16 ? a.b != nullptr : a.q && a.e, "mx: the activations' format is missing");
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
      sc[j] = uint8_t(min(254, int(sc[j]) + 6));  // (e2m1_to_e4m3)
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
}

}  // namespace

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

int mx_splits(int rows, int K) { return rows > 32 ? 1 : (K + kMxSeg - 1) / kMxSeg; }

int mx_gemm(Mx f, int rows, int N, int K, const MxAct& a, const uint8_t* w, float* part, cudaStream_t s) {
  if (rows == 0) return 1;
  check(f, N, K, a);
  const int splits = mx_splits(rows, K);
  GemmArgs p = {};
  p.rows = rows, p.N = N, p.K = K, p.segs = splits > 1 ? 1 : (K + kMxSeg - 1) / kMxSeg, p.div = 1;
  p.q = f == Mx::B16 ? reinterpret_cast<const uint8_t*>(a.b) : a.q, p.e = a.e, p.w = w, p.part = part;
  const int G = rows <= 8 ? 1 : rows <= 16 ? 2 : rows <= 32 ? 4 : rows <= 64 ? 8 : 16;
  launch(f, G, dim3(row_blocks(N), (rows + 8 * G - 1) / (8 * G), splits), p, s);
  return splits;
}

int mx_experts_each(Mx f, int n, int N, int K, const MxAct& a, int div, const int32_t* eids, const uint8_t* const* tab,
                    float* part, cudaStream_t s) {
  check(f, N, K, a);
  const int splits = (K + kMxSeg - 1) / kMxSeg;
  GemmArgs p = {};
  p.rows = n, p.N = N, p.K = K, p.segs = 1, p.div = div;
  p.q = f == Mx::B16 ? reinterpret_cast<const uint8_t*>(a.b) : a.q, p.e = a.e, p.tab = tab, p.eids = eids, p.part = part;
  launch(f, 1, dim3(row_blocks(N), n, splits), p, s);
  return splits;
}

void mx_experts_grouped(Mx f, int ntiles, int N, int K, const MxAct& a, const int32_t* map, const int4* tiles,
                        const uint8_t* const* tab, float* d, cudaStream_t s) {
  check(f, N, K, a);
  GemmArgs p = {};
  p.rows = 0, p.N = N, p.K = K, p.segs = (K + kMxSeg - 1) / kMxSeg, p.div = 1;
  p.q = f == Mx::B16 ? reinterpret_cast<const uint8_t*>(a.b) : a.q, p.e = a.e, p.tab = tab, p.tiles = tiles, p.map = map;
  p.part = d;
  launch(f, kMxGroupRows / 8, dim3(row_blocks(N), ntiles, 1), p, s);
}

}  // namespace q27::nc
