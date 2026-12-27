// Device helpers of the MXFP8 activations: a block of 32 values as E4M3 codes under one E8M0 (power-of-two) scale, the
// smallest that brings the largest magnitude within E4M3's 448 (reference/nemochonk/model.py, fp8_blocks).
#pragma once

#include <cuda_bf16.h>

#include "expert_math.h"
#include "mma.cuh"
#include "mx.h"

namespace q27::nc {
namespace {

__device__ __forceinline__ uint8_t e8m0_for(float amax) {
  const uint32_t u = __float_as_uint(amax / 448.f);
  const int e = int(u >> 23) + ((u & 0x7fffffu) != 0);
  return uint8_t(min(max(e, 1), 254));
}
__device__ __forceinline__ float e8m0_value(uint32_t e) { return __uint_as_float(e << 23); }  // 1 <= e <= 254
__device__ __forceinline__ float e8m0_inv(uint32_t e) {  // 2^(127 - e): normal for e <= 253
  return e >= 254 ? 0x1p-127f : __uint_as_float((254u - e) << 23);
}

// v[0..32) -> codes at q (16-byte aligned) and the scale at e.
__device__ __forceinline__ void store_mx8(const float* v, uint8_t* q, uint8_t* e) {
  float amax = 0.f;
#pragma unroll
  for (int j = 0; j < 32; j++) amax = fmaxf(amax, fabsf(v[j]));
  const uint8_t s = e8m0_for(amax);
  const float inv = e8m0_inv(s);
#pragma unroll
  for (int h = 0; h < 2; h++) {
    uint32_t w[4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const float* u = v + 16 * h + 4 * j;
      w[j] = pack_e4m3x4(u[0] * inv, u[1] * inv, u[2] * inv, u[3] * inv);
    }
    reinterpret_cast<uint4*>(q)[h] = make_uint4(w[0], w[1], w[2], w[3]);
  }
  *e = s;
}
// Int8 blocks (expert_math.h): the scale 2^(floor(log2 amax) - 6), codes rounded to even and at most 127.
__device__ __forceinline__ void store_mi8(const float* v, int8_t* q, uint8_t* e) {
  float amax = 0.f;
#pragma unroll
  for (int j = 0; j < 32; j++) amax = fmaxf(amax, fabsf(v[j]));
  const int s = min(max(int(__float_as_uint(amax) >> 23) - 6, 1), 253);
  const float inv = __uint_as_float(uint32_t(254 - s) << 23);
#pragma unroll
  for (int h = 0; h < 2; h++) {
    uint32_t w[4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
      w[j] = 0;
#pragma unroll
      for (int k = 0; k < 4; k++) {
        const int c = min(max(int(rintf(v[16 * h + 4 * j + k] * inv)), -127), 127);
        w[j] |= (uint32_t(c) & 255u) << (8 * k);
      }
    }
    reinterpret_cast<uint4*>(q)[h] = make_uint4(w[0], w[1], w[2], w[3]);
  }
  *e = uint8_t(s);
}
__device__ __forceinline__ float relu2f(float x) {  // (kClamp tanh(x / kClamp))^2 of a positive x, else 0
  if (!(x > 0.f)) return 0.f;
  const float y = fminf(x * 0.0625f, kTanhMax), z = y * y;
  constexpr float P[7] = {NC_TANH_P}, Q[4] = {NC_TANH_Q};
  float p = P[0], q = Q[0];
#pragma unroll
  for (int i = 1; i < 7; i++) p = fmaf(p, z, P[i]);
#pragma unroll
  for (int i = 1; i < 4; i++) q = fmaf(q, z, Q[i]);
  const float r = 16.f * ((p * y) / q);
  return r * r;
}
__device__ __forceinline__ void store_bf16x32(const float* v, bf16* b) {
#pragma unroll
  for (int h = 0; h < 4; h++)
    reinterpret_cast<uint4*>(b)[h] = make_uint4(pack_bf16(v[8 * h], v[8 * h + 1]), pack_bf16(v[8 * h + 2], v[8 * h + 3]),
                                                pack_bf16(v[8 * h + 4], v[8 * h + 5]), pack_bf16(v[8 * h + 6], v[8 * h + 7]));
}
// Four E4M3 codes as floats.
__device__ __forceinline__ float4 e4m3x4_to_float4(uint32_t x) {
  uint32_t lo, hi;
  asm("{\n.reg .b16 a, b;\n"
      "mov.b32 {a, b}, %2;\n"
      "cvt.rn.f16x2.e4m3x2 %0, a;\n"
      "cvt.rn.f16x2.e4m3x2 %1, b;\n}"
      : "=r"(lo), "=r"(hi)
      : "r"(x));
  const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&lo));
  const float2 g = __half22float2(*reinterpret_cast<const __half2*>(&hi));
  return make_float4(f.x, f.y, g.x, g.y);
}

// Chunk c of an MXFP4 matrix between tiles and columns (mx.h), by a block of kColThreads through kColChunk bytes of
// shared memory: load it into registers, then stage and store it.
constexpr int kColThreads = 256, kColWords = kColChunk / 16, kColEach = (kColWords + kColThreads - 1) / kColThreads;
struct ColumnChunk {
  int64_t col, tile;  // its first byte as columns; its tiles', of the first one
  int s0;             // its first step
  int64_t tb;
  __device__ __forceinline__ ColumnChunk(int c, int K) {
    const int per = K / 32 / kColSteps, piece = c / per;
    s0 = c % per * kColSteps, tb = mx_tile_bytes(Mx::W4, K);
    col = int64_t(c) * kColChunk, tile = piece * (kColRows / 16) * tb;
  }
  // Word i of the tiles' bytes: 128 of codes a tile, then 8 of scales a tile.
  __device__ __forceinline__ int64_t tile_word(int i, int K) const {
    if (i < 1024) return tile + i / 128 * tb + s0 * 256 + i % 128 * 16;
    i -= 1024;
    return tile + i / 8 * tb + K / 32 * 256 + s0 / 4 * 64 + i % 8 * 16;
  }
};
__device__ __forceinline__ void column_load(bool to, const ColumnChunk& c, int K, const uint8_t* src, uint4* v) {
#pragma unroll
  for (int k = 0; k < kColEach; k++) {
    const int i = k * kColThreads + threadIdx.x;
    if (i < kColWords) v[k] = __ldcg(reinterpret_cast<const uint4*>(src + (to ? c.tile_word(i, K) : c.col + i * 16)));
  }
}
__device__ __forceinline__ void column_store(bool to, const ColumnChunk& c, int K, const uint4* v, uint8_t* dst, uint8_t* m) {
#pragma unroll
  for (int k = 0; k < kColEach; k++)
    if (k * kColThreads + int(threadIdx.x) < kColWords) reinterpret_cast<uint4*>(m)[k * kColThreads + threadIdx.x] = v[k];
  __syncthreads();
#pragma unroll
  for (int k = 0; k < kColEach; k++) {
    const int i = k * kColThreads + threadIdx.x;
    if (i >= kColWords) break;
    int at, step;  // the word's 16 bytes: m[at + j step], but for the scales
    uint32_t w[4] = {};
    if (to) {
      const int st = i / 136, x = i % 136;
      if (x < 8) {  // tile x's 16 rows
        at = 16384 + x * 128 + st / 4 * 64 + st % 4, step = 4;
        for (int j = 0; j < 16; j++) w[j / 4] |= uint32_t(m[at + j * step]) << (8 * (j % 4));
      } else {      // byte p of two tiles' registers
        const int p = (x - 8) / 4, t = (x - 8) % 4 * 2;
        at = t * 2048 + st * 256 + p, step = 32;
        for (int j = 0; j < 16; j++) w[j / 4] |= uint32_t(m[at + j / 8 * 2048 + j % 8 * step]) << (8 * (j % 4));
      }
      *reinterpret_cast<uint4*>(dst + c.col + i * 16) = make_uint4(w[0], w[1], w[2], w[3]);
    } else {
      if (i < 1024) {
        const int t = i / 128, st = i % 128 / 16, r = i % 16 / 2, h = i % 2;
        at = st * kColRecord + 128 + h * 16 * 64 + t * 8 + r, step = 64;
        for (int j = 0; j < 16; j++) w[j / 4] |= uint32_t(m[at + j * step]) << (8 * (j % 4));
      } else {
        const int t = (i - 1024) / 8, x = (i - 1024) % 8, st = x / 4 * 4, r = x % 4 * 4;  // four rows' scales of four steps
        at = st * kColRecord + t * 16 + r;
        for (int j = 0; j < 16; j++) w[j / 4] |= uint32_t(m[at + j % 4 * kColRecord + j / 4]) << (8 * (j % 4));
      }
      *reinterpret_cast<uint4*>(dst + c.tile_word(i, K)) = make_uint4(w[0], w[1], w[2], w[3]);
    }
  }
}

}  // namespace
}  // namespace q27::nc
