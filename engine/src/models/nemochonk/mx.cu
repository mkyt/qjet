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
  const int G = rows <= 8 ? 1 : rows <= 16 ? 2 : rows <= 32 ? 4 : rows <= 64 ? 8 : 16;
  launch(f, G, dim3(row_blocks(N), (rows + 8 * G - 1) / (8 * G), splits), p, s);
  return splits;
}

int mx_experts_each(Mx f, int n, int N, int K, const MxAct& a, int div, const int32_t* eids, const uint8_t* const* tab,
                    float* part, cudaStream_t s, const uint8_t* skip, size_t skip_bytes) {
  check(f, N, K, a);
  const int splits = (K + mx_seg(f) - 1) / mx_seg(f);
  GemmArgs p = {};
  p.rows = n, p.N = N, p.K = K, p.segs = 1, p.div = div;
  set_act(p, f, a), p.tab = tab, p.eids = eids, p.part = part;
  p.skip = skip, p.skip_bytes = skip_bytes;
  launch(f, 1, dim3(row_blocks(N), n, splits), p, s);
  return splits;
}

void mx_experts_grouped(Mx f, int ntiles, int N, int K, const MxAct& a, const int32_t* map, const int4* tiles,
                        const uint8_t* const* tab, float* d, cudaStream_t s) {
  check(f, N, K, a);
  GemmArgs p = {};
  p.rows = 0, p.N = N, p.K = K, p.segs = (K + mx_seg(f) - 1) / mx_seg(f), p.div = 1;
  set_act(p, f, a), p.tab = tab, p.tiles = tiles, p.map = map;
  p.part = d;
  launch(f, kMxGroupRows / 8, dim3(row_blocks(N), ntiles, 1), p, s);
}

}  // namespace q27::nc
