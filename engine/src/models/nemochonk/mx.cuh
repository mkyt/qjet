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

// The tiles' words (mx.h) from a matrix by columns: for the lane's place in tile t (0 .. 7) of a piece, all lanes at
// once. v: of lane 4 j + t4 the 8 registers of its tile at byte 8 t4 + j of a step (column_byte); the lanes of a t4 turn
// their 8 x 8 bytes over.
__device__ __forceinline__ int column_byte() { return threadIdx.x % 4 * 8 + threadIdx.x % 32 / 4; }
__device__ __forceinline__ uint2 column_turn(uint2 v) {
  const int j = threadIdx.x % 32 / 4;
  uint32_t x = v.x, y = v.y;
#pragma unroll
  for (int k = 0; k < 2; k++) {
    const uint32_t m = k ? 0x0000ffffu : 0x00ff00ffu;
    const int sh = 8 << k;
    const bool odd = j >> k & 1;
    const uint32_t a = __shfl_xor_sync(0xffffffffu, odd ? x : x >> sh, 4 << k) & m, b = __shfl_xor_sync(0xffffffffu, odd ? y : y >> sh, 4 << k) & m;
    x = odd ? (x & ~m) | a : (x & m) | a << sh, y = odd ? (y & ~m) | b : (y & m) | b << sh;
  }
  const uint32_t a = __shfl_xor_sync(0xffffffffu, j & 4 ? x : y, 16);
  return j & 4 ? make_uint2(a, y) : make_uint2(x, a);
}
__device__ __forceinline__ uint2 column_codes(const uint8_t* rec, int t) {  // (rec: the step's record)
  return column_turn(__ldg(reinterpret_cast<const uint2*>(rec + 128 + column_byte() * 64 + t * 8)));
}
// Four steps' scales of the lane's rows r0 and r0 + 8, a byte a step (the tiles' words).
__device__ __forceinline__ void column_scales(const uint8_t* rec, int t, uint32_t (&s)[2]) {
  const int lane = threadIdx.x % 32;
  const uint8_t* p = rec + lane % 4 * kColRecord + t * 16 + lane / 4;
  const uint32_t v = __ldg(p) | uint32_t(__ldg(p + 8)) << 8;
  s[0] = s[1] = 0u;
#pragma unroll
  for (int j = 0; j < 4; j++) {
    const uint32_t g = __shfl_sync(0xffffffffu, v, (lane & ~3) + j);
    s[0] |= (g & 255u) << (8 * j), s[1] |= (g >> 8) << (8 * j);
  }
}

}  // namespace
}  // namespace q27::nc
