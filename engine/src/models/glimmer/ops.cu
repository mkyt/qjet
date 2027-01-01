// Muse Glimmer's own kernels (see ops.h).
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include "kv_quant.cuh"
#include "launch.cuh"
#include "mma.cuh"
#include "ops.h"
#include "q8_1.cuh"

namespace q27 {
namespace glimmer {
namespace {


constexpr int kRowThreads = M::kHidden / 16;  // 416: a thread per 16 elements of a hidden row

__device__ float block_sum(float v) {
  __shared__ float red[32];
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  __syncthreads();  // red may still be read by a previous call
  if (lane == 0) red[warp] = v;
  __syncthreads();
  v = lane < int(blockDim.x / 32) ? red[lane] : 0.f;
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

__device__ __forceinline__ void load16(const bf16* p, float* v) {
  const uint4* src = reinterpret_cast<const uint4*>(p);
#pragma unroll
  for (int j = 0; j < 2; j++) {
    const uint4 t = src[j];
    const uint32_t w[4] = {t.x, t.y, t.z, t.w};
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w[k]));
      v[8 * j + 2 * k] = f.x, v[8 * j + 2 * k + 1] = f.y;
    }
  }
}

__device__ __forceinline__ void load16(const float* p, float* v) {
  const float4* src = reinterpret_cast<const float4*>(p);
#pragma unroll
  for (int j = 0; j < 4; j++) {
    const float4 t = src[j];
    v[4 * j] = t.x, v[4 * j + 1] = t.y, v[4 * j + 2] = t.z, v[4 * j + 3] = t.w;
  }
}

__device__ __forceinline__ float e4m3_float(uint8_t b) {
  return float(__half(__nv_cvt_fp8_to_halfraw(__nv_fp8_storage_t(b), __NV_E4M3)));
}

// 16 NVFP4 values (8 code bytes, dim 2i in the low nibble of byte i) times their scale.
__device__ __forceinline__ void fp4x16(const uint8_t* codes, float sf, float* v) {
  const uint2 raw = *reinterpret_cast<const uint2*>(codes);
#pragma unroll
  for (int i = 0; i < 8; i++) {
    const uint32_t byte = ((i < 4 ? raw.x : raw.y) >> (8 * (i % 4))) & 0xffu;
    uint32_t h;
    asm("{\n .reg .b8 t;\n cvt.u8.u32 t, %1;\n cvt.rn.f16x2.e2m1x2 %0, t;\n}" : "=r"(h) : "r"(byte));
    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h));
    v[2 * i] = f.x * sf, v[2 * i + 1] = f.y * sf;
  }
}

__global__ void dequant_rows_kernel(const uint8_t* w, const uint8_t* sf, int K, int64_t n16, bf16* out) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;  // a block of 16 values
  if (i >= n16) return;
  float v[16];
  fp4x16(w + i * 8, e4m3_float(sf[i]), v);
  uint32_t packed[8];
#pragma unroll
  for (int j = 0; j < 8; j++) {
    __nv_bfloat162 b2 = __floats2bfloat162_rn(v[2 * j], v[2 * j + 1]);
    packed[j] = *reinterpret_cast<uint32_t*>(&b2);
  }
  uint4* o = reinterpret_cast<uint4*>(out + i * 16);
  o[0] = make_uint4(packed[0], packed[1], packed[2], packed[3]);
  o[1] = make_uint4(packed[4], packed[5], packed[6], packed[7]);
}

__device__ __forceinline__ float bf16r(float x) { return __bfloat162float(__float2bfloat16(x)); }

__global__ void embed_kernel(const uint8_t* w, const uint8_t* sf, float global, const int32_t* ids, float* x,
                             bool normed) {
  const int t = blockIdx.x, kb = threadIdx.x;
  const int64_t row = ids[t];
  float v[16];
  fp4x16(w + row * (M::kHidden / 2) + kb * 8, e4m3_float(sf[row * (M::kHidden / 16) + kb]), v);
  float ss = 0.f;
#pragma unroll
  for (int j = 0; j < 16; j++) {
    v[j] = bf16r(v[j] * global);
    ss += v[j] * v[j];
  }
  const float r = normed ? rsqrtf(block_sum(ss) / M::kHidden + M::kEps) : 1.f;
  float* o = x + int64_t(t) * M::kHidden + kb * 16;
#pragma unroll
  for (int j = 0; j < 16; j++) o[j] = bf16r(v[j] * r);
}

__global__ void norm_bf16_kernel(const float* x, const bf16* w, float eps, bool offset, bf16* out) {
  const int t = blockIdx.x, kb = threadIdx.x;
  float v[16];
  load16(x + int64_t(t) * M::kHidden + kb * 16, v);
  float ss = 0.f;
#pragma unroll
  for (int j = 0; j < 16; j++) ss += v[j] * v[j];
  const float r = rsqrtf(block_sum(ss) / M::kHidden + eps);
  bf16* o = out + int64_t(t) * M::kHidden + kb * 16;
#pragma unroll
  for (int j = 0; j < 16; j++) {
    const float wj = __bfloat162float(w[kb * 16 + j]);
    o[j] = __float2bfloat16(v[j] * r * (offset ? 1.f + wj : wj));
  }
}

__device__ __forceinline__ void put_q8(const float* v, int t, int kb, int D, int8_t* q, float2* ds) {
  quant_q8_1_16(v, q + int64_t(t) * D + kb * 16, ds + int64_t(t) * (D / kQ8Block) + kb / 2, kb % 2 == 0);
}

__global__ void norm_q8_kernel(const float* x, const bf16* w, float eps, bool offset, int8_t* q, float2* ds) {
  const int t = blockIdx.x, kb = threadIdx.x;
  float v[16];
  load16(x + int64_t(t) * M::kHidden + kb * 16, v);
  float ss = 0.f;
#pragma unroll
  for (int j = 0; j < 16; j++) ss += v[j] * v[j];
  const float r = rsqrtf(block_sum(ss) / M::kHidden + eps);
#pragma unroll
  for (int j = 0; j < 16; j++) {
    const float wj = __bfloat162float(w[kb * 16 + j]);
    v[j] = v[j] * r * (offset ? 1.f + wj : wj);
  }
  put_q8(v, t, kb, M::kHidden, q, ds);
}

// A block a row (a thread per 16 values).
__global__ void quant_q8_bf16_kernel(const bf16* x, int D, int8_t* q, float2* ds) {
  const int t = blockIdx.x, kb = threadIdx.x;
  float v[16];
  load16(x + int64_t(t) * D + kb * 16, v);
  put_q8(v, t, kb, D, q, ds);
}

// Row ids[t] of the table in mapped host memory -> out [t][words].
__global__ void gather_rows_kernel(const uint32_t* table, int words, const int32_t* ids, uint32_t* out) {
  const uint32_t* src = table + int64_t(ids[blockIdx.x]) * words;
  uint32_t* dst = out + int64_t(blockIdx.x) * words;
  for (int i = threadIdx.x; i < words; i += blockDim.x) dst[i] = src[i];
}

__global__ void embed_rows_kernel(const bf16* rows, float* x, bool normed) {
  const int t = blockIdx.x, kb = threadIdx.x;
  float v[16];
  load16(rows + int64_t(t) * M::kHidden + kb * 16, v);
  float ss = 0.f;
#pragma unroll
  for (int j = 0; j < 16; j++) ss += v[j] * v[j];
  const float r = normed ? rsqrtf(block_sum(ss) / M::kHidden + M::kEps) : 1.f;
  float* o = x + int64_t(t) * M::kHidden + kb * 16;
#pragma unroll
  for (int j = 0; j < 16; j++) o[j] = __bfloat162float(__float2bfloat16(v[j] * r));
}

__global__ void post_norm_add_kernel(float* x, const float* y, const bf16* w) {
  const int t = blockIdx.x, kb = threadIdx.x;
  float v[16];
  load16(y + int64_t(t) * M::kHidden + kb * 16, v);
  float ss = 0.f;
#pragma unroll
  for (int j = 0; j < 16; j++) ss += v[j] * v[j];
  const float r = rsqrtf(block_sum(ss) / M::kHidden + M::kPostEps);
  float* o = x + int64_t(t) * M::kHidden + kb * 16;
#pragma unroll
  for (int j = 0; j < 16; j++) o[j] += bf16r(v[j] * r * (1.f + __bfloat162float(w[kb * 16 + j])));
}

// ---------------------------------------------------------------- KV rows


__device__ __forceinline__ int64_t kv_slot(const int32_t* pages, int pos, int head) {
  return (int64_t(pages[pos / kPageTokens]) * kPageTokens + pos % kPageTokens) * M::kKvHeads + head;
}

// An INT8 page: the codes of its kPageRows rows (kHeadDim bytes each), then the rows' scales (ops.h).
constexpr int kPageRows = kPageTokens * M::kKvHeads;
__device__ __forceinline__ int64_t i8_row(int64_t slot) {
  return slot * M::kHeadDim + slot / kPageRows * (kPageRows * kI8Scale);
}
__device__ __forceinline__ int64_t i8_scale(int64_t slot) {
  const int64_t page = slot / kPageRows;
  return page * (kPageRows * (M::kHeadDim + kI8Scale)) + kPageRows * M::kHeadDim + slot % kPageRows * kI8Scale;
}
__device__ __forceinline__ float i8_scale_of(const void* plane, int64_t slot) {
  return *reinterpret_cast<const float*>(static_cast<const char*>(plane) + i8_scale(slot));
}
// The largest v of the block's kHeadDim threads.
__device__ float block_max(float v) {
  __shared__ float red[4];
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  const int warp = threadIdx.x / 32;
  __syncthreads();
  if (threadIdx.x % 32 == 0) red[warp] = v;
  __syncthreads();
  return fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
}

// Thread d of kHeadDim writes dim d of a row.
__device__ __forceinline__ void kv_store(void* plane, KvType type, int64_t slot, float x, int d) {
  if (type == KvType::INT8) {  // (symmetric: the largest magnitude is 127)
    char* p = static_cast<char*>(plane);
    const float s = block_max(fabsf(x)) * (1.f / 127.f);
    p[i8_row(slot) + d] = char(s > 0.f ? max(-127, min(127, __float2int_rn(x / s))) : 0);
    if (d == 0) *reinterpret_cast<float*>(p + i8_scale(slot)) = s;
    return;
  }
  char* row = static_cast<char*>(plane) + slot * kv_row_bytes(type);
  if (type == KvType::BF16)
    reinterpret_cast<bf16*>(row)[d] = __float2bfloat16(x);
  else if (type == KvType::FP8)
    reinterpret_cast<uint8_t*>(row)[d] = to_kv<uint8_t>(x);
  else
    store_fp4<M>(reinterpret_cast<uint8_t*>(row), x, d);
}

// 16 dims d0 .. d0 + 15 of a row as floats.
__device__ __forceinline__ void kv_load16(const void* plane, KvType type, int64_t slot, int d0, float* x) {
  if (type == KvType::INT8) {
    const char* p = static_cast<const char*>(plane);
    const uint4 raw = *reinterpret_cast<const uint4*>(p + i8_row(slot) + d0);
    const float s = i8_scale_of(p, slot);
#pragma unroll
    for (int i = 0; i < 16; i++) x[i] = float(reinterpret_cast<const int8_t*>(&raw)[i]) * s;
    return;
  }
  const char* row = static_cast<const char*>(plane) + slot * kv_row_bytes(type);
  if (type == KvType::BF16) {
    load16(reinterpret_cast<const bf16*>(row) + d0, x);
  } else if (type == KvType::FP8) {
    const uint4 raw = *reinterpret_cast<const uint4*>(row + d0);
    const uint8_t* b = reinterpret_cast<const uint8_t*>(&raw);
#pragma unroll
    for (int i = 0; i < 16; i++) x[i] = e4m3_float(b[i]);
  } else {
    load8_fp4<M>(reinterpret_cast<const uint8_t*>(row), d0, x);
    load8_fp4<M>(reinterpret_cast<const uint8_t*>(row), d0 + 8, x + 8);
  }
}

// A row's 16 dims d0 .. d0 + 15 as stored (kv_raw_load), then as floats (kv_raw_cvt; kv_load16's values): a load issued
// ahead of its use. BF16: a, b; FP8: a; INT8: a, the scale in b.x; NVFP4: the 8 code bytes in a.x, a.y and the scale byte in a.z.
struct KvRaw {
  uint4 a, b;
};
__device__ __forceinline__ void kv_raw_load(const void* plane, KvType type, int64_t slot, int d0, KvRaw& r) {
  if (type == KvType::INT8) {
    const char* p = static_cast<const char*>(plane);
    r.a = *reinterpret_cast<const uint4*>(p + i8_row(slot) + d0);
    r.b.x = __float_as_uint(i8_scale_of(p, slot));
    return;
  }
  const char* row = static_cast<const char*>(plane) + slot * kv_row_bytes(type);
  if (type == KvType::BF16) {
    const uint4* p = reinterpret_cast<const uint4*>(row + 2 * d0);
    r.a = p[0], r.b = p[1];
  } else if (type == KvType::FP8) {
    r.a = *reinterpret_cast<const uint4*>(row + d0);
  } else {
    const uint2 c = *reinterpret_cast<const uint2*>(row + d0 / 2);
    r.a.x = c.x, r.a.y = c.y, r.a.z = uint8_t(row[M::kHeadDim / 2 + d0 / 16]);
  }
}
__device__ __forceinline__ void kv_raw_cvt(KvType type, const KvRaw& r, float* x) {
  if (type == KvType::BF16) {
    const uint32_t w[8] = {r.a.x, r.a.y, r.a.z, r.a.w, r.b.x, r.b.y, r.b.z, r.b.w};
#pragma unroll
    for (int k = 0; k < 8; k++) {
      const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w[k]));
      x[2 * k] = f.x, x[2 * k + 1] = f.y;
    }
  } else if (type == KvType::INT8) {
    const float s = __uint_as_float(r.b.x);
#pragma unroll
    for (int i = 0; i < 16; i++) x[i] = float(reinterpret_cast<const int8_t*>(&r.a)[i]) * s;
  } else if (type == KvType::FP8) {
    const uint8_t* b = reinterpret_cast<const uint8_t*>(&r.a);
#pragma unroll
    for (int i = 0; i < 16; i++) x[i] = e4m3_float(b[i]);
  } else {
    const float sf = float(__half(__nv_cvt_fp8_to_halfraw(__nv_fp8_storage_t(uint8_t(r.a.z)), __NV_E4M3)));
#pragma unroll
    for (int hh = 0; hh < 2; hh++) {
      const uint32_t w = hh ? r.a.y : r.a.x;
#pragma unroll
      for (int i = 0; i < 4; i++) {
        uint32_t h;
        asm("{\n .reg .b8 t;\n cvt.u8.u32 t, %1;\n cvt.rn.f16x2.e2m1x2 %0, t;\n}" : "=r"(h) : "r"((w >> (8 * i)) & 0xffu));
        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h));
        x[8 * hh + 2 * i] = f.x * sf, x[8 * hh + 2 * i + 1] = f.y * sf;
      }
    }
  }
}

// ---------------------------------------------------------------- q / k prep

constexpr int kD = M::kHeadDim;
__constant__ double c_rope_inv[kD / 2];  // theta^(-2 i / kHeadDim), set once (rope_table)

// A block per row and kHpb heads (q heads, k heads, v heads in order; 36 in all): the RoPE table of the row once per
// block. kHpb 1 (decode, verify: many blocks for few rows) or 36 (prefill: the double sincos once per row, not once
// per head); the same values either way.
template <int kHpb>
__global__ void __launch_bounds__(kD) qk_prep_kernel(const float* p, int ldp, const int32_t* pos_dev, bool rope,
                                                      GKv kv, float* q_out) {
  __shared__ float cs[kD];  // cos | sin of the 64 frequencies at this position
  __shared__ float xs[kD];
  pdl_trigger();
  const int t = blockIdx.x, d = threadIdx.x;
  const int32_t* pages = kv.pages;
  const SpecTree* tree = kv.tree;
  int pos = *pos_dev, node = t;
  if (kv.rlane) {
    const int z = kv.rlane[t];
    pages += int64_t(z) * kv.lane_stride, pos = pos_dev[z], node = t - kv.lfirst[z];
    if (tree) tree += z;
  }
  const int rpos = pos + (tree ? tree->depth[node] : node);  // (a tree's node: its depth; its cell: pos)
  pos += node;
  const int h0 = blockIdx.y * kHpb;
  if (rope && h0 < M::kHeads + M::kKvHeads && d < kD / 2) {
    double sn, cn;
    sincos(double(rpos) * c_rope_inv[d], &sn, &cn);
    cs[d] = float(cn);
    cs[kD / 2 + d] = float(sn);
  }
  pdl_wait();
  __syncthreads();
  const float* row = p + int64_t(t) * ldp;
#pragma unroll 1
  for (int h = h0; h < h0 + kHpb; h++) {
    float x = row[h * kD + d];
    if (h < M::kHeads + M::kKvHeads) {  // q, k: weightless RMSNorm (+ RoPE)
      const float r = rsqrtf(block_sum(x * x) / kD + M::kEps);
      x *= r;
      if (h < M::kHeads) x *= M::kQkScale;
      if (rope) {
        __syncthreads();
        xs[d] = x;
        __syncthreads();
        const int i = d % (kD / 2);
        const float c = cs[i], s = cs[kD / 2 + i];
        x = d < kD / 2 ? x * c - xs[d + kD / 2] * s : x * c + xs[d - kD / 2] * s;
      }
    }
    if (h < M::kHeads) {
      q_out[(int64_t(t) * M::kHeads + h) * kD + d] = bf16r(x);
    } else if (h < M::kHeads + M::kKvHeads) {
      kv_store(kv.k, kv.ktype, kv_slot(pages, pos, h - M::kHeads), x, d);
    } else {
      kv_store(kv.v, kv.vtype, kv_slot(pages, pos, h - M::kHeads - M::kKvHeads), x, d);
    }
  }
}

// ---------------------------------------------------------------- attention
//
// CTA = (KV head g, kAQ query tokens): its 64 rows are the 16 query heads of g for each token (row = token * 16 +
// head). Keys in tiles of 32 through shared memory (fp32); a quad of threads owns a row: scores of 8 keys each,
// online softmax over the quad, then 32 of the row's 128 output dims (d = lane % 4 + 4 i).

constexpr int kAQ = kAttnGroup;
constexpr int kARows = kAQ * M::kGqa;  // 64
constexpr int kAK = 32;
constexpr int kAThreads = 256;
constexpr int kQPad = kD + 4, kKPad = kD + 1, kPPad = kAK + 1;
constexpr size_t kASmem = (size_t(kARows) * kQPad + size_t(kAK) * kKPad + size_t(kAK) * kD + size_t(kARows) * kPPad) * 4;

__global__ void __launch_bounds__(kAThreads) attention_kernel(const float* q, const float* gate, int ldg, int T,
                                                              const int32_t* pos_dev, int window, GKv kv, bf16* out) {
  extern __shared__ float sm[];
  float* sQ = sm;
  float* sK = sQ + kARows * kQPad;
  float* sV = sK + kAK * kKPad;
  float* sP = sV + kAK * kD;
  const int g = blockIdx.x, tid = threadIdx.x;
  // (pos0 + t: row t's position; a batched step's group is rows of one lane)
  int t0 = blockIdx.y * kAQ, nq = min(kAQ, T - t0), pos0 = *pos_dev;
  const int32_t* pages = kv.pages;
  if (kv.rlane) {
    t0 = kv.lgroup[blockIdx.y];
    const int z = kv.rlane[t0];
    nq = min(kAQ, kv.lfirst[z + 1] - t0), pos0 = pos_dev[z] - kv.lfirst[z], pages += int64_t(z) * kv.lane_stride;
  }
  for (int i = tid; i < kARows * kD; i += kAThreads) {
    const int r = i / kD, d = i % kD, tq = r / M::kGqa, h = g * M::kGqa + r % M::kGqa;
    sQ[r * kQPad + d] = tq < nq ? q[(int64_t(t0 + tq) * M::kHeads + h) * kD + d] : 0.f;
  }
  const int r = tid / 4, part = tid % 4;
  const int tq = r / M::kGqa;
  const int qpos = pos0 + t0 + tq;
  const bool live = tq < nq;
  const int khi = pos0 + t0 + nq - 1;  // keys kmin .. khi
  const int kmin = window > 0 ? max(0, pos0 + t0 - window + 1) : 0;
  const float scale = rsqrtf(float(kD));
  float m = -INFINITY, l = 0.f, acc[32];
#pragma unroll
  for (int i = 0; i < 32; i++) acc[i] = 0.f;
  const int lk = tid / 8, ld = (tid % 8) * 16;  // loader: key lk, dims ld .. ld + 15
  for (int k0 = kmin / kAK * kAK; k0 <= khi; k0 += kAK) {
    __syncthreads();  // the previous tile's reads are done (and sQ is visible on the first pass)
    {
      const int kpos = k0 + lk;
      float kx[16], vx[16];
      if (kpos >= kmin && kpos <= khi) {
        const int64_t slot = kv_slot(pages, kpos, g);
        kv_load16(kv.k, kv.ktype, slot, ld, kx);
        kv_load16(kv.v, kv.vtype, slot, ld, vx);
      } else {
#pragma unroll
        for (int i = 0; i < 16; i++) kx[i] = vx[i] = 0.f;
      }
#pragma unroll
      for (int i = 0; i < 16; i++) sK[lk * kKPad + ld + i] = kx[i], sV[lk * kD + ld + i] = vx[i];
    }
    __syncthreads();
    float s[8];
    float tmax = -INFINITY;
#pragma unroll
    for (int e = 0; e < 8; e++) {
      const int j = part + 4 * e, kpos = k0 + j;
      float dot = 0.f;
#pragma unroll 8
      for (int d = 0; d < kD; d++) dot += sQ[r * kQPad + d] * sK[j * kKPad + d];
      const bool ok = live && kpos >= kmin && kpos <= qpos && (window <= 0 || kpos > qpos - window);
      s[e] = ok ? dot * scale : -INFINITY;
      tmax = fmaxf(tmax, s[e]);
    }
    tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 1));
    tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 2));
    const float mnew = fmaxf(m, tmax);
    const float alpha = mnew == -INFINITY ? 1.f : expf(m - mnew);
    float psum = 0.f;
#pragma unroll
    for (int e = 0; e < 8; e++) {
      const float pe = mnew == -INFINITY ? 0.f : expf(s[e] - mnew);
      sP[r * kPPad + part + 4 * e] = pe;
      psum += pe;
    }
    psum += __shfl_xor_sync(0xffffffffu, psum, 1);
    psum += __shfl_xor_sync(0xffffffffu, psum, 2);
    l = l * alpha + psum;
    m = mnew;
    __syncwarp();  // the quad's P is visible to it (a quad is one warp's lanes)
#pragma unroll
    for (int i = 0; i < 32; i++) acc[i] *= alpha;
    for (int j = 0; j < kAK; j++) {
      const float pj = sP[r * kPPad + j];
#pragma unroll
      for (int i = 0; i < 32; i++) acc[i] += pj * sV[j * kD + part + 4 * i];
    }
  }
  if (!live) return;
  const int h = g * M::kGqa + r % M::kGqa, t = t0 + tq;
  const float inv = l > 0.f ? 1.f / l : 0.f;
  const float* gr = gate + int64_t(t) * ldg + h * kD;
  bf16* o = out + (int64_t(t) * M::kHeads + h) * kD;
#pragma unroll
  for (int i = 0; i < 32; i++) {
    const int d = part + 4 * i;
    o[d] = __float2bfloat16(acc[i] * inv * (1.f / (1.f + expf(-gr[d]))));
  }
}


// Decode attention (steps of up to 16 rows, batched steps), split over the keys (flash-decoding): CTA = (KV head g,
// group of up to 4 rows of one sequence, split s). Each row splits its own keys kmin(p) .. p (p its position; kmin the
// window's start) into kDecSplits parts of the same size (a multiple of 64, at least 64), so its partials depend only on
// p: a row's result is the same alone, in a verify block or in a batched step. The keys are walked in tiles of 32 at
// absolute positions, as attention_kernel does, each row masking the keys outside its own part. Partials: acc (not
// normalized), m, l per (row of the pass, head, split); attention_combine merges the splits in order.
constexpr int kDecSplits = 64;
constexpr int kDPart = kD + 4;  // a partial: acc [kD], m, l (rows 16-byte aligned)
constexpr int kDecPassRows = 32;  // rows per pass (the partials' workspace)
constexpr int kDKPad = kD + 4;    // (key rows read as float4)
template <int kQ>
constexpr size_t dec_smem() {
  return (size_t(kQ) * M::kGqa * (kQPad + kPPad) + size_t(kAK) * kDKPad + size_t(kAK) * kD) * 4;
}

__device__ __forceinline__ void dec_range(int p, int window, int s, int& ks, int& ke) {
  const int kmin = window > 0 ? max(0, p - window + 1) : 0, nk = p - kmin + 1;
  const int kps = max(64, ((nk + kDecSplits - 1) / kDecSplits + 63) & ~63);
  ks = kmin + s * kps, ke = min(ks + kps, p + 1);
}

template <int kQ>
__global__ void __launch_bounds__(kQ * M::kGqa * 4) attention_dec_kernel(const float* q, int T, const int32_t* pos_dev,
                                                                        int window, GKv kv, int g0, int prow0, float* parts) {
  constexpr int kRows = kQ * M::kGqa, kThr = kRows * 4, kC = kAK * 8 / kThr;  // (kC: K / V chunks a thread stages)
  extern __shared__ float sm[];
  float* sQ = sm;
  float* sK = sQ + kRows * kQPad;
  float* sV = sK + kAK * kDKPad;
  float* sP = sV + kAK * kD;
  const int g = blockIdx.x, split = blockIdx.z, tid = threadIdx.x;
  int t0 = (g0 + blockIdx.y) * kQ, nq = min(kQ, T - t0), pos0 = *pos_dev;
  const int32_t* pages = kv.pages;
  if (kv.rlane) {
    t0 = kv.lgroup[g0 + blockIdx.y];
    const int z = kv.rlane[t0];
    nq = min(kQ, kv.lfirst[z + 1] - t0), pos0 = pos_dev[z] - kv.lfirst[z], pages += int64_t(z) * kv.lane_stride;
  }
  // (a tree verify: row t is at its node's depth, its keys past tree0 the cells of its path's nodes; a tile holding
  // tree keys runs once per row of the group, the others masked, which leaves their state as it was, bit for bit)
  const int tree0 = pos0;
  int dep[kQ];  // (the group's rows' depths, loaded together)
#pragma unroll
  for (int j = 0; j < kQ; j++) dep[j] = kv.tree && j < nq ? kv.tree->depth[t0 + j] : 0;
  auto rpos = [&](int j) {
    int dj = dep[0];
#pragma unroll
    for (int i = 1; i < kQ; i++) dj = j == i ? dep[i] : dj;
    return kv.tree ? tree0 + dj : pos0 + t0 + j;
  };
  const int r = tid / 4, part = tid % 4;
  const int tq = r / M::kGqa;
  const bool live = tq < nq, live_warp = (tid / 32) * 8 / M::kGqa < nq;  // (a warp's 8 rows: one token)
  int ks, ke;  // this row's keys of the split
  dec_range(rpos(min(tq, nq - 1)), window, split, ks, ke);
  // The group's keys: the union of its rows' parts (each row masks the others').
  int lo, hi;
  if (kv.tree) {
    lo = INT_MAX, hi = -1;
    for (int j = 0; j < nq; j++) {
      int a, b;
      dec_range(rpos(j), window, split, a, b);
      if (a < b) lo = min(lo, a), hi = max(hi, b - 1);
    }
  } else {
    int a, b;
    dec_range(pos0 + t0, window, split, lo, a);
    dec_range(pos0 + t0 + nq - 1, window, split, b, hi);
    lo = min(lo, b), hi = max(a, hi) - 1;
  }
  if (lo > hi) {  // (no keys in this split for any of the rows: an empty partial)
    if (live && part == 0) {
      float* pp = parts + ((int64_t(t0 + tq - prow0) * M::kHeads + g * M::kGqa + r % M::kGqa) * kDecSplits + split) *
                              kDPart;
      pp[kD] = -INFINITY, pp[kD + 1] = 0.f;
    }
    return;
  }
#pragma unroll
  for (int i = tid; i < kRows * kD / 4; i += kThr) {  // (float4: all of a thread's loads in flight at once)
    const int r = i / (kD / 4), d = 4 * (i % (kD / 4)), tq = r / M::kGqa, h = g * M::kGqa + r % M::kGqa;
    *reinterpret_cast<float4*>(sQ + r * kQPad + d) =
        tq < nq ? *reinterpret_cast<const float4*>(q + (int64_t(t0 + tq) * M::kHeads + h) * kD + d)
                : make_float4(0.f, 0.f, 0.f, 0.f);
  }
  const float scale = rsqrtf(float(kD));
  float m = -INFINITY, l = 0.f, acc[32];
#pragma unroll
  for (int i = 0; i < 32; i++) acc[i] = 0.f;
  // The passes: the tiles of 32 keys from lo, a tile holding tree keys once per row of the group (sub). A pass's K / V
  // cells are read one pass ahead into registers (raw), so that their loads (path, page table, cells) overlap the
  // arithmetic of the pass before; the arithmetic is unchanged.
  auto subs_of = [&](int k0) { return kv.tree && k0 + kAK > tree0 ? nq : 0; };
  // (thread tid stages key (tid + kThr c) / 8, dims 16 ((tid + kThr c) % 8) .., c < kC)
  KvRaw rk[kC], rv[kC];
  bool rin[kC];
  auto fetch = [&](int k0, int sub) {
    const int tr = subs_of(k0) ? t0 + sub : -1;
#pragma unroll
    for (int c = 0; c < kC; c++) {
      const int idx = tid + kThr * c, kpos = k0 + idx / 8;
      // (a tree row's keys past tree0: its path's cells, up to its own depth)
      rin[c] = kpos >= lo && kpos <= hi && (tr < 0 || kpos < tree0 || kpos - tree0 <= kv.tree->depth[tr]);
      if (rin[c]) {
        const int64_t slot = kv_slot(pages, tr >= 0 && kpos >= tree0 ? tree0 + kv.tree->path[tr][kpos - tree0] : kpos, g);
        kv_raw_load(kv.k, kv.ktype, slot, (idx % 8) * 16, rk[c]);
        kv_raw_load(kv.v, kv.vtype, slot, (idx % 8) * 16, rv[c]);
      }
    }
  };
  int k0 = lo / kAK * kAK, sub = 0;
  fetch(k0, sub);
  while (k0 <= hi) {
    const int ck0 = k0, csub = sub, subs = subs_of(k0);
    __syncthreads();
#pragma unroll
    for (int c = 0; c < kC; c++) {
      const int idx = tid + kThr * c, lk = idx / 8, ld = (idx % 8) * 16;
      float kx[16], vx[16];
      if (rin[c]) {
        kv_raw_cvt(kv.ktype, rk[c], kx);
        kv_raw_cvt(kv.vtype, rv[c], vx);
      } else {
#pragma unroll
        for (int i = 0; i < 16; i++) kx[i] = vx[i] = 0.f;
      }
#pragma unroll
      for (int i = 0; i < 16; i++) sK[lk * kDKPad + ld + i] = kx[i], sV[lk * kD + ld + i] = vx[i];
    }
    __syncthreads();
    if (++sub >= max(subs, 1)) sub = 0, k0 += kAK;
    if (k0 <= hi) fetch(k0, sub);
    if (!live_warp || (subs && (tid / 32) * 8 / M::kGqa != csub)) continue;  // (padding rows, or rows masked in this pass: nothing to add)
    float sc[8], dot[8];
    float tmax = -INFINITY;
#pragma unroll
    for (int e = 0; e < 8; e++) dot[e] = 0.f;
    {
      const float* qr = sQ + r * kQPad;
#pragma unroll 4
      for (int d = 0; d < kD; d += 4) {  // (each dot in d order, as one key at a time)
        const float4 qv = *reinterpret_cast<const float4*>(qr + d);
#pragma unroll
        for (int e = 0; e < 8; e++) {
          const float4 kv4 = *reinterpret_cast<const float4*>(sK + (part + 4 * e) * kDKPad + d);
          dot[e] = fmaf(qv.x, kv4.x, dot[e]);
          dot[e] = fmaf(qv.y, kv4.y, dot[e]);
          dot[e] = fmaf(qv.z, kv4.z, dot[e]);
          dot[e] = fmaf(qv.w, kv4.w, dot[e]);
        }
      }
    }
#pragma unroll
    for (int e = 0; e < 8; e++) {
      const int kpos = ck0 + part + 4 * e;
      const bool ok = live && kpos >= ks && kpos < ke && (!subs || tq == csub);
      sc[e] = ok ? dot[e] * scale : -INFINITY;
      tmax = fmaxf(tmax, sc[e]);
    }
    tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 1));
    tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 2));
    const float mnew = fmaxf(m, tmax);
    const float alpha = mnew == -INFINITY ? 1.f : expf(m - mnew);
    float psum = 0.f;
#pragma unroll
    for (int e = 0; e < 8; e++) {
      const float pe = mnew == -INFINITY ? 0.f : expf(sc[e] - mnew);
      sP[r * kPPad + part + 4 * e] = pe;
      psum += pe;
    }
    psum += __shfl_xor_sync(0xffffffffu, psum, 1);
    psum += __shfl_xor_sync(0xffffffffu, psum, 2);
    l = l * alpha + psum;
    m = mnew;
    __syncwarp();
#pragma unroll
    for (int i = 0; i < 32; i++) acc[i] *= alpha;
    for (int j = 0; j < kAK; j++) {  // (acc[4 i + c]: dim 16 i + 4 part + c)
      const float pj = sP[r * kPPad + j];
      const float* vr = sV + j * kD + 4 * part;
#pragma unroll
      for (int i = 0; i < 8; i++) {
        const float4 v = *reinterpret_cast<const float4*>(vr + 16 * i);
        acc[4 * i] += pj * v.x, acc[4 * i + 1] += pj * v.y, acc[4 * i + 2] += pj * v.z, acc[4 * i + 3] += pj * v.w;
      }
    }
  }
  if (!live) return;
  const int h = g * M::kGqa + r % M::kGqa, pr = t0 + tq - prow0;
  float* pp = parts + ((int64_t(pr) * M::kHeads + h) * kDecSplits + split) * kDPart;
#pragma unroll
  for (int c = 0; c < 8; c++)  // (acc[4 c .. 4 c + 3]: dims 16 c + 4 part ..)
    *reinterpret_cast<float4*>(pp + 16 * c + 4 * part) = make_float4(acc[4 * c], acc[4 * c + 1], acc[4 * c + 2], acc[4 * c + 3]);
  if (part == 0) pp[kD] = m, pp[kD + 1] = l;
}

// ---------------------------------------------------------------- prefill attention (tensor cores)
//
// Flash attention for a prefill chunk (T > kGemvMaxRows): CTA = (64-token query tile at absolute positions, kFH query
// heads of one KV head, key split), 4 warps of 16 tokens per head; the heads share the staged keys. Keys go in 32-key
// chunks at absolute positions through two cp.async stages (FP8 / NVFP4 rows converted to BF16 in shared memory, exact),
// rows XOR-swizzled by 16-byte unit for ldmatrix. S = Q K^T (mma m16n8k16; q is BF16 already), the softmax scale and
// the masks (causal, the sliding layers' window) on S in FP32, the online softmax in registers, O += P V with P rounded
// to BF16. A tile's keys split in two (pf_splits: partials merged by
// prefill_combine_kernel). The chunks and the split depend only on the tile, and a chunk a row does not see leaves its
// state unchanged, so a prefill cut anywhere gives the same rows.
constexpr int kFQ = 64, kFH = 2, kFWarps = kFH * kFQ / 16, kFK = 32, kFSplitMin = 1024;
constexpr int kFRow = 2 * kD;                // a BF16 row (bytes)
constexpr int kFChunk = 2 * kFK * kFRow;     // a chunk's K then V in BF16
template <int kT>
constexpr int kFKeys = kT == 7 ? 64 : kFK;   // keys of a chunk
// kT: 0 BF16 KV, 1 FP8 KV (converted to BF16), 2 NVFP4 KV (to BF16), 3 FP8 KV on FP8 MMAs (below), 4 BF16 KV on FP8
// MMAs (each chunk's K and V rounded to E4M3 in shared memory as the FP8 cache stores them: the sliding layers), 5 FP8 K
// and NVFP4 V on FP8 MMAs (V rounded to E4M3 as its transpose is made: a product of a code and its scale has at most 5
// significant bits, E4M3 holds 4), 6 the same KV converted to BF16, 7 INT8 KV on integer MMAs: as 3, with Q in INT8 with a
// scale per row, S = the exact integer sums times the two rows' scales, and P times the values' scales in U8 with a
// scale per row and chunk (i8_probs); chunks of 64 keys (half the barriers and sums to convert); the chunk's scales
// follow its rows in the stage.
template <int kT>
constexpr int kFRaw = kT == 0 || kT == 4 ? kFRow : kT == 2 ? kD / 2 + kD / 16 : kD;  // a cache row of K: BF16, NVFP4, E4M3
template <int kT>
constexpr int kFRawV = kT == 5 || kT == 6 ? kD / 2 + kD / 16 : kFRaw<kT>;  // (of V)
template <int kT>
constexpr int kFStage = kFKeys<kT> * (kFRaw<kT> + kFRawV<kT> + (kT == 7 ? 2 * kI8Scale : 0));
constexpr int kFVt = kD * kFK;  // V^T of a chunk in E4M3 (kT 3 - 5)
template <int kT>
constexpr int kFSmem = 2 * kFStage<kT> + (kT == 3 || kT == 5 ? kFVt : kT == 7 ? 2 * kFVt : kT == 4 ? 2 * kFK * kD + kFVt : kT ? kFChunk : 0);

// The split of a tile ending at bend: a global layer's at half the tile end past kFSplitMin; a sliding layer's at the
// middle of its keys, past 1,568 (unsplit, the 2 x 32 x 16 CTAs of a 2,048-row chunk filled 3.01 waves of 170 SMs).
__host__ __device__ constexpr int pf_split_at(int bend, int window) {
  return window == 0 ? bend / 2 : bend - (kFQ + window) / 2;
}
__host__ __device__ constexpr int pf_splits(int bend, int window) {
  return (window == 0 ? bend > kFSplitMin : pf_split_at(bend, window) > kFSplitMin / 2) ? 2 : 1;
}
// INT8 KV (kT 7): a tile that sees more than kFSplitMin keys splits them 4 : 4 : 1 at whole chunks. The CTAs of a
// 2,048-row chunk, 512 a split, fill 3.01 waves of 170 SMs: equal halves left a seventh wave of 4 CTAs as long as the
// others. The long splits run first, the short ones fill the SMs up behind them.
constexpr int kI8Splits = 3;
__host__ __device__ constexpr int i8_keys_lo(int bend, int window) {  // (the first key a full tile sees, chunk-aligned)
  return window == 0 || bend - kFQ - window + 1 <= 0 ? 0 : (bend - kFQ - window + 1) / kFQ * kFQ;
}
__host__ __device__ constexpr int i8_splits(int bend, int window) {
  return bend - i8_keys_lo(bend, window) > kFSplitMin ? kI8Splits : 1;
}
__host__ __device__ constexpr int i8_split_at(int bend, int window, int split) {  // (split 1 or 2: its first key)
  const int lo = i8_keys_lo(bend, window);
  return lo + split * int((int64_t(bend - lo) * 4 / 9 + kFQ / 2) / kFQ * kFQ);
}
template <bool kI8>
__host__ __device__ constexpr int pf_splits_of(int bend, int window) {
  return kI8 ? i8_splits(bend, window) : pf_splits(bend, window);
}
__device__ __forceinline__ uint32_t fswz(int row, int unit) { return row * kFRow + ((unit ^ (row & 7)) << 4); }
// kT 3 (FP8 MMAs, as Qwen3.8-27B's attention_fa_kernel mode 2): the raw E4M3 rows XOR-swizzled by 16-byte unit (f8swz)
// for ldmatrix; Q in E4M3 with a scale per row (applied to S); each chunk's V transposed in shared memory into V^T
// (128 dims x 32 keys, segment (dim d, keys 16 hh ..) at f8vt) with the keys in the order a thread holds P in the S
// accumulators (k 4j .. 4j + 3 = keys 2j, 2j + 1, 2j + 8, 2j + 9, and + 16), so P packs into the A fragment as it is;
// the softmax in base 2, P as 256 p in E4M3; a chunk's P V from zero, added to the rescaled O in FP32.
__device__ __forceinline__ uint32_t f8swz(int row, int unit) { return row * kD + ((unit ^ (row & 7)) << 4); }
__device__ __forceinline__ uint32_t f8vt(int d, int hh) { return uint32_t((2 * d + hh) ^ ((d >> 2) & 7)) << 4; }
__device__ __forceinline__ void cp_async8z(uint32_t smem, const void* g, bool ok) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;" ::"r"(smem), "l"(g), "r"(ok ? 8 : 0));
}
__device__ __forceinline__ void cp_async4z(uint32_t smem, const void* g, bool ok) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::"r"(smem), "l"(g), "r"(ok ? 4 : 0));
}
__device__ __forceinline__ void st_shared4(uint32_t a, const uint32_t* w) {
  asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};" ::"r"(a), "r"(w[0]), "r"(w[1]), "r"(w[2]), "r"(w[3]));
}

// Integer MMAs (INT8 KV): 32-bit sums that start at the bits of 1.5 x 2^23, so that a sum read as a float is that plus
// the sum (exact below 2^22: 128 products of 127 x 127, 32 of 255 x 127).
constexpr int kI8Zero = 0x4b400000;
constexpr float kI8Bias = 12582912.f;
__device__ __forceinline__ float i8_sum(int acc) { return __uint_as_float(uint32_t(acc)) - kI8Bias; }
// The low bytes of four values rounded to integers (-127 .. 127, or 0 .. 255).
__device__ __forceinline__ uint32_t pack_i8x4(float a, float b, float c, float d) {
  const uint32_t ab = __byte_perm(__float_as_uint(a + kI8Bias), __float_as_uint(b + kI8Bias), 0x0040);
  const uint32_t cd = __byte_perm(__float_as_uint(c + kI8Bias), __float_as_uint(d + kI8Bias), 0x0040);
  return __byte_perm(ab, cd, 0x5410);
}
__device__ __forceinline__ void mma_u8s8_16832(int* acc, const uint32_t* a, const uint32_t* b) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+r"(acc[0]), "+r"(acc[1]), "+r"(acc[2]), "+r"(acc[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ float2 ld_shared_f2(uint32_t a) {
  float2 f;
  asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];" : "=f"(f.x), "=f"(f.y) : "r"(a));
  return f;
}
// The softmax needs no running maximum with INT8 KV: q and k are RMS-normed, so |q k / sqrt(128)| <= 3.87 sqrt(128) = 43.8
// (63.2 in log2 units), and the weights 2^s, their sums over 2^20 keys and those times the values stay within FP32.
// A tile's P for the integer P V, over its H x 32 keys: w[i][nt][e] (the softmax weights of two rows over 8 of the 32 keys,
// keys nt * 8 + c2 + (e & 1), row e / 2) times the keys' value scales sv[i][nt][e & 1], as U8 with a scale per row: pf[i]
// the A fragment whose k 4j .. 4j + 3 are keys 2j, 2j + 1, 2j + 8, 2j + 9 (and + 16), sp the scales; l += the sums of w.
template <int H>
__device__ __forceinline__ void i8_probs(const float (&w)[H][4][4], const float (&sv)[H][4][2], uint32_t (&pf)[H][4], float* l,
                                         float* sp) {
#pragma unroll
  for (int r = 0; r < 2; r++) {
    float pv[H][4][2], mx = 0.f, sum = 0.f;
#pragma unroll
    for (int i = 0; i < H * 8; i++) {
      const float x = w[i / 8][i / 2 % 4][2 * r + i % 2];
      pv[i / 8][i / 2 % 4][i % 2] = x * sv[i / 8][i / 2 % 4][i % 2];
      mx = fmaxf(mx, pv[i / 8][i / 2 % 4][i % 2]), sum += x;
    }
#pragma unroll
    for (int o = 1; o < 4; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o)), sum += __shfl_xor_sync(0xffffffffu, sum, o);
    const float inv = mx > 1e-30f ? 255.f * rcp_ftz(mx) : 0.f;
#pragma unroll
    for (int i = 0; i < H * 2; i++) {
      const float(&x)[4][2] = pv[i / 2];
      const int nt = i % 2 * 2;
      pf[i / 2][nt + r] = pack_i8x4(x[nt][0] * inv, x[nt][1] * inv, x[nt + 1][0] * inv, x[nt + 1][1] * inv);
    }
    l[r] += sum, sp[r] = mx * (1.f / 255.f);
  }
}

// The two NVFP4 codes of a byte (the low 8 bits), the even dim in the low nibble.
__device__ __forceinline__ float2 fp4pair(uint32_t byte) {
  uint32_t h;
  asm("{\n .reg .b8 t;\n cvt.u8.u32 t, %1;\n cvt.rn.f16x2.e2m1x2 %0, t;\n}" : "=r"(h) : "r"(byte & 0xffu));
  return __half22float2(*reinterpret_cast<const __half2*>(&h));
}

template <int kT>
__global__ void __launch_bounds__(kFWarps * 32, 1) prefill_attn_kernel(const float* q, const float* gate, int ldg, int T,
                                                                       int pos0, int window, GKv kv, bf16* out,
                                                                       float* part) {
  constexpr int kFK = kFKeys<kT>, kRaw = kFRaw<kT>, kRawV = kFRawV<kT>, kStage = kFStage<kT>;
  extern __shared__ __align__(128) uint8_t fsm[];
  const uint32_t sbase = uint32_t(__cvta_generic_to_shared(fsm)), cbase = sbase + 2 * kStage;
  const int lead = pos0 % kFQ, ntiles = (lead + T + kFQ - 1) / kFQ;
  constexpr bool kI8 = kT == 7, kF8 = (kT >= 3 && kT <= 5) || kI8;  // (kF8: 8-bit MMAs)
  // Longest first: kI8 has the heads in x and the splits outermost.
  const int tile = ntiles - 1 - (kI8 ? int(blockIdx.y) % ntiles : int(blockIdx.x) / 2);
  const int split = kI8 ? int(blockIdx.y) / ntiles : int(blockIdx.x) % 2;
  const int q0 = tile * kFQ - lead;  // this call's index of the tile's first row (negative: rows before pos0)
  const int bend = pos0 + q0 + kFQ, nsplit = pf_splits_of<kI8>(bend, window);
  if (split >= nsplit) return;
  const int warp = threadIdx.x / 32 % (kFQ / 16), lane = threadIdx.x % 32;
  const int h = (kI8 ? blockIdx.x : blockIdx.y) * kFH + threadIdx.x / (kFQ / 16 * 32), g = h / M::kGqa;
  const int rfirst = max(pos0, bend - kFQ), rend = min(bend, pos0 + T);  // the tile's rows of this call
  const int kmin = window > 0 ? max(0, rfirst - window + 1) : 0;        // (keys below: no row of the call sees them)
  auto cut = [&](int i) { return kI8 ? i8_split_at(bend, window, i) : pf_split_at(bend, window); };
  const int kbeg = split ? cut(split) : kmin, kend = split + 1 < nsplit ? cut(split + 1) : rend;
  const int cbeg = kbeg / kFK, cend = kend > kbeg ? (kend + kFK - 1) / kFK : cbeg;
  const char* kp = static_cast<const char*>(kv.k);
  const char* vp = static_cast<const char*>(kv.v);

  auto issue = [&](int c) {
    const uint32_t st = sbase + (c % 2) * kStage;
    if constexpr (kT == 2) {  // (72-byte rows: 8-byte copies)
      for (int u = threadIdx.x; u < kFK * (kRaw / 8); u += kFWarps * 32) {
        const int r = u / (kRaw / 8), col = u % (kRaw / 8), key = c * kFK + r;
        const bool ok = key >= kbeg && key < kend;
        const int64_t slot = ok ? kv_slot(kv.pages, key, g) : 0;
        cp_async8z(st + r * kRaw + col * 8, kp + slot * kRaw + col * 8, ok);
        cp_async8z(st + kFK * kRaw + r * kRaw + col * 8, vp + slot * kRaw + col * 8, ok);
      }
    } else {
#pragma unroll
      for (int j = 0; j < kFK * (kRaw / 16) / (kFWarps * 32); j++) {
        const int u = threadIdx.x + j * kFWarps * 32, r = u / (kRaw / 16), col = u % (kRaw / 16), key = c * kFK + r;
        const bool ok = key >= kbeg && key < kend;
        const int64_t slot = ok ? kv_slot(kv.pages, key, g) : 0;
        const uint32_t off = kT == 0 ? fswz(r, col) : kT == 3 || kT == 5 || kT == 7 ? f8swz(r, col) : r * kRaw + col * 16;
        const int64_t row = kT == 7 ? i8_row(slot) : slot * kRaw;
        cp_async16z(st + off, kp + row + col * 16, ok);
        if constexpr (kT < 5 || kT == 7) cp_async16z(st + kFK * kRaw + off, vp + row + col * 16, ok);
      }
      if constexpr (kT == 7) {  // (the scales: K's, then V's)
        if (threadIdx.x < 2 * kFK) {
          const int key = c * kFK + threadIdx.x % kFK;
          const bool ok = key >= kbeg && key < kend;
          const int64_t slot = ok ? kv_slot(kv.pages, key, g) : 0;
          cp_async4z(st + 2 * kFK * kD + threadIdx.x * kI8Scale, (threadIdx.x < kFK ? kp : vp) + i8_scale(slot), ok);
        }
      }
      if constexpr (kT == 5 || kT == 6) {  // (V: 72-byte rows)
        for (int u = threadIdx.x; u < kFK * (kRawV / 8); u += kFWarps * 32) {
          const int r = u / (kRawV / 8), col = u % (kRawV / 8), key = c * kFK + r;
          const bool ok = key >= kbeg && key < kend;
          const int64_t slot = ok ? kv_slot(kv.pages, key, g) : 0;
          cp_async8z(st + kFK * kRaw + r * kRawV + col * 8, vp + slot * kRawV + col * 8, ok);
        }
      }
    }
  };
  if (cend > cbeg) issue(cbeg);
  cp_commit();
  if (cend - cbeg > 1) issue(cbeg + 1);
  cp_commit();

  // Q of this warp's 16 tokens as A fragments (rows = tokens, k = dims); rows outside the call are zeros.
  const int r0 = lane / 4, c2 = 2 * (lane % 4), lm = lane / 8, lr = lane % 8;
  const int ta = warp * 16 + r0, tb = ta + 8;
  uint32_t qa[kF8 ? kD / 32 : kD / 16][4];
  float sq[2] = {1.f, 1.f};  // kF8: the rows' Q scales (times the softmax scale and log2 e)
  if constexpr (kF8) {
    auto ld4 = [&](int t, int d) {
      if (q0 + t < 0 || q0 + t >= T) return make_float4(0.f, 0.f, 0.f, 0.f);
      return *reinterpret_cast<const float4*>(q + (int64_t(q0 + t) * M::kHeads + h) * kD + d);
    };
    float inv[2];
#pragma unroll
    for (int r = 0; r < 2; r++) {
      float mx = 0.f;
#pragma unroll
      for (int kk = 0; kk < kD / 16; kk++) {
        const float4 v = ld4(r ? tb : ta, kk * 16 + 2 * c2);
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
      }
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
      constexpr float kTop = kI8 ? 127.f : 448.f;
      inv[r] = mx > 0.f ? kTop / mx : 0.f;
      sq[r] = mx * (1.f / kTop) * rsqrtf(float(kD)) * 1.4426950408889634f;
    }
#pragma unroll
    for (int kk = 0; kk < kD / 32; kk++)
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const int r = i % 2;
        const float4 v = ld4(r ? tb : ta, kk * 32 + 16 * (i / 2) + 2 * c2);
        qa[kk][i] = kI8 ? pack_i8x4(v.x * inv[r], v.y * inv[r], v.z * inv[r], v.w * inv[r])
                        : pack_e4m3x4(v.x * inv[r], v.y * inv[r], v.z * inv[r], v.w * inv[r]);
      }
  } else {
    auto ld = [&](int t, int d) {
      if (q0 + t < 0 || q0 + t >= T) return make_float2(0.f, 0.f);
      return *reinterpret_cast<const float2*>(q + (int64_t(q0 + t) * M::kHeads + h) * kD + d);
    };
#pragma unroll
    for (int kk = 0; kk < kD / 16; kk++) {
      const float2 a = ld(ta, kk * 16 + c2), b = ld(tb, kk * 16 + c2), c = ld(ta, kk * 16 + c2 + 8),
                   d = ld(tb, kk * 16 + c2 + 8);
      qa[kk][0] = pack_bf16(a.x, a.y), qa[kk][1] = pack_bf16(b.x, b.y);
      qa[kk][2] = pack_bf16(c.x, c.y), qa[kk][3] = pack_bf16(d.x, d.y);
    }
  }
  const uint32_t vtbase = sbase + 2 * kStage + (kT == 4 ? 2 * kFK * kD : 0);  // (kF8)
  const float scale = rsqrtf(float(kD));
  const int pa = pos0 + q0 + ta, pb = pos0 + q0 + tb;  // the two rows' positions
  const int wfirst = pos0 + q0 + warp * 16;              // the warp's first row
  const bool wlive = q0 + warp * 16 + 15 >= 0 && q0 + warp * 16 < T;
  const int wlo = window > 0 ? wfirst - window + 1 : 0, whi = min(wfirst + 16, kend);  // keys the warp sees
  float o[kD / 8][4];
#pragma unroll
  for (int i = 0; i < kD / 8; i++) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
  float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};

  for (int c = cbeg; c < cend; c++) {
    cp_wait<1>();
    __syncthreads();
    uint32_t ks = sbase + (c % 2) * kStage;
    if constexpr (kT != 0 && !kF8) {  // the stage's K and V rows -> BF16 (exact): unit = 16 values -> two swizzled units
#pragma unroll
      for (int j = 0; j < 2 * kFK * 8 / (kFWarps * 32); j++) {
        const int u = threadIdx.x + j * kFWarps * 32, kvh = u / (kFK * 8), r = u / 8 % kFK, col = u % 8;
        const uint32_t row = ks + (kvh ? kFK * kRaw + r * kRawV : r * kRaw);
        uint32_t b[8];
        if (kT == 1 || (kT == 6 && !kvh)) {  // E4M3
          uint32_t w[4];
          asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];"
                       : "=r"(w[0]), "=r"(w[1]), "=r"(w[2]), "=r"(w[3])
                       : "r"(row + col * 16));
#pragma unroll
          for (int x = 0; x < 8; x++) {
            const __half2_raw h2 = __nv_cvt_fp8x2_to_halfraw2(__nv_fp8x2_storage_t(w[x / 2] >> (16 * (x % 2))), __NV_E4M3);
            const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h2));
            b[x] = pack_bf16(f.x, f.y);
          }
        } else {  // NVFP4: 8 code bytes and their scale
          uint32_t w[2], sc;
          asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(w[0]), "=r"(w[1]) : "r"(row + col * 8));
          asm volatile("ld.shared.u8 %0, [%1];" : "=r"(sc) : "r"(row + kD / 2 + col));
          const float sf = float(__half(__nv_cvt_fp8_to_halfraw(__nv_fp8_storage_t(sc), __NV_E4M3)));
#pragma unroll
          for (int x = 0; x < 8; x++) {
            const float2 f = fp4pair(w[x / 4] >> (8 * (x % 4)));
            b[x] = pack_bf16(f.x * sf, f.y * sf);
          }
        }
        const uint32_t d = cbase + kvh * kFK * kFRow;
        st_shared4(d + fswz(r, 2 * col), b), st_shared4(d + fswz(r, 2 * col + 1), b + 4);
      }
    }
    if constexpr (kT == 4) {  // BF16 -> E4M3 (to_kv): unit = 8 values -> 8 bytes of a swizzled E4M3 row
#pragma unroll
      for (int j = 0; j < 2 * kFK * 16 / (kFWarps * 32); j++) {
        const int u = threadIdx.x + j * kFWarps * 32, kvh = u / (kFK * 16), r = u / 16 % kFK, col = u % 16;
        uint32_t w[4];
        asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(w[0]), "=r"(w[1]), "=r"(w[2]), "=r"(w[3])
                     : "r"(ks + (kvh * kFK + r) * kRaw + col * 16));
        uint32_t b[2];
#pragma unroll
        for (int x = 0; x < 2; x++) {
          const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w[2 * x]));
          const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w[2 * x + 1]));
          b[x] = uint32_t(__nv_cvt_float_to_fp8(f0.x, __NV_SATFINITE, __NV_E4M3)) |
                 uint32_t(__nv_cvt_float_to_fp8(f0.y, __NV_SATFINITE, __NV_E4M3)) << 8 |
                 uint32_t(__nv_cvt_float_to_fp8(f1.x, __NV_SATFINITE, __NV_E4M3)) << 16 |
                 uint32_t(__nv_cvt_float_to_fp8(f1.y, __NV_SATFINITE, __NV_E4M3)) << 24;
        }
        asm volatile("st.shared.v2.u32 [%0], {%1, %2};" ::"r"(cbase + kvh * kFK * kD + f8swz(r, col / 2) + (col % 2) * 8),
                     "r"(b[0]), "r"(b[1]));
      }
      __syncthreads();
      ks = cbase;
    }
    if constexpr (kF8) {
      // V^T: thread = (4 dims 4 dg .. 4 dg + 3, key group j, half hh); 4 words of V -> 4 words of V^T.
      const uint32_t vraw = ks + kFK * kD;
      const int u = threadIdx.x, j = u & 3, dg = (u >> 2) & 31, hh = u >> 7;
      static_assert(kFWarps * 32 == 256 && kD == 128, "V^T: one 4-dim group, key group and half per thread");
#pragma unroll
      for (int h32 = 0; h32 < kFK / 32; h32++) {
      uint32_t w[4];
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const int key = 32 * h32 + 16 * hh + 2 * j + (i & 1) + 8 * (i >> 1);
        if constexpr (kT == 5) {  // (NVFP4 -> E4M3)
          uint32_t cb, sc;
          asm volatile("ld.shared.u16 %0, [%1];" : "=r"(cb) : "r"(vraw + key * kRawV + 2 * dg));
          asm volatile("ld.shared.u8 %0, [%1];" : "=r"(sc) : "r"(vraw + key * kRawV + kD / 2 + dg / 4));
          const float sf = float(__half(__nv_cvt_fp8_to_halfraw(__nv_fp8_storage_t(sc), __NV_E4M3)));
          const float2 f0 = fp4pair(cb), f1 = fp4pair(cb >> 8);
          w[i] = pack_e4m3x4(f0.x * sf, f0.y * sf, f1.x * sf, f1.y * sf);
        } else {
          asm volatile("ld.shared.u32 %0, [%1];" : "=r"(w[i]) : "r"(vraw + f8swz(key, dg / 4) + 4 * (dg % 4)));
        }
      }
      const uint32_t t0 = __byte_perm(w[0], w[1], 0x5140), t1 = __byte_perm(w[2], w[3], 0x5140);
      const uint32_t t2 = __byte_perm(w[0], w[1], 0x7362), t3 = __byte_perm(w[2], w[3], 0x7362);
      const uint32_t y[4] = {__byte_perm(t0, t1, 0x5410), __byte_perm(t0, t1, 0x7632), __byte_perm(t2, t3, 0x5410),
                             __byte_perm(t2, t3, 0x7632)};
#pragma unroll
      for (int i = 0; i < 4; i++)
        asm volatile("st.shared.u32 [%0], %1;" ::"r"(vtbase + h32 * kFVt + f8vt(4 * dg + i, hh) + 4 * j), "r"(y[i]));
      }
      __syncthreads();
    } else if constexpr (kT != 0) {
      __syncthreads();
      ks = cbase;
    }
    const uint32_t vs = ks + kFK * kFRow;
    if (wlive && c * kFK < whi && c * kFK + kFK - 1 >= wlo) {
      if constexpr (kI8) {  // (no running maximum: i8_probs)
        constexpr int kH = kFK / 32;
        const int k0 = c * kFK;
        const bool all = k0 + kFK - 1 <= wfirst && k0 >= kbeg && (window == 0 || k0 > wfirst + 15 - window);
        float w[kH][4][4], svi[kH][4][2], sp[2];
#pragma unroll
        for (int i = 0; i < kH; i++) {
          int si[4][4];
#pragma unroll
          for (int nt = 0; nt < 4; nt++) si[nt][0] = si[nt][1] = si[nt][2] = si[nt][3] = kI8Zero;
#pragma unroll
          for (int kk = 0; kk < kD / 32; kk++)
#pragma unroll
            for (int p = 0; p < 2; p++) {
              uint32_t b[4];
              ldsm_x4(b, ks + f8swz(32 * i + 16 * p + lr + 8 * (lm / 2), 2 * kk + lm % 2));
              mma_s8_16832(si[2 * p], qa[kk], b);
              mma_s8_16832(si[2 * p + 1], qa[kk], b + 2);
            }
#pragma unroll
          for (int nt = 0; nt < 4; nt++) {
            const uint32_t a = ks + 2 * kFK * kD + (32 * i + nt * 8 + c2) * kI8Scale;
            const float2 k2 = ld_shared_f2(a), v2 = ld_shared_f2(a + kFK * kI8Scale);
            svi[i][nt][0] = v2.x, svi[i][nt][1] = v2.y;
#pragma unroll
            for (int e = 0; e < 4; e++) w[i][nt][e] = ex2_approx(i8_sum(si[nt][e]) * ((e & 1) ? k2.y : k2.x) * sq[e / 2]);
          }
        }
        if (!all) {  // (some of the keys are masked for some of the warp's rows)
#pragma unroll
          for (int i = 0; i < kH * 16; i++) {
            const int key = k0 + i / 16 * 32 + i / 4 % 4 * 8 + c2 + (i & 1), p = i % 4 < 2 ? pa : pb;
            if (!(key <= p && key >= kbeg && (window == 0 || key > p - window))) w[i / 16][i / 4 % 4][i % 4] = 0.f;
          }
        }
        uint32_t pf[kH][4];
        i8_probs(w, svi, pf, l, sp);
#pragma unroll
        for (int dp = 0; dp < kD / 16; dp++) {
          int t[2][4] = {{kI8Zero, kI8Zero, kI8Zero, kI8Zero}, {kI8Zero, kI8Zero, kI8Zero, kI8Zero}};
#pragma unroll
          for (int i = 0; i < kH; i++) {
            uint32_t b[4];
            ldsm_x4(b, vtbase + i * kFVt + f8vt(16 * dp + 8 * (lm / 2) + lr, lm % 2));
            mma_u8s8_16832(t[0], pf[i], b);
            mma_u8s8_16832(t[1], pf[i], b + 2);
          }
#pragma unroll
          for (int x = 0; x < 2; x++)
#pragma unroll
            for (int e = 0; e < 4; e++) o[2 * dp + x][e] = fmaf(i8_sum(t[x][e]), sp[e / 2], o[2 * dp + x][e]);
        }
      } else {
      float sc[4][4] = {};
      if constexpr (kF8) {
#pragma unroll
        for (int kk = 0; kk < kD / 32; kk++)
#pragma unroll
          for (int p = 0; p < 2; p++) {
            uint32_t b[4];
            ldsm_x4(b, ks + f8swz(16 * p + lr + 8 * (lm / 2), 2 * kk + lm % 2));
            mma_e4m3_16832(sc[2 * p], qa[kk], b);
            mma_e4m3_16832(sc[2 * p + 1], qa[kk], b + 2);
          }
      } else {
#pragma unroll
        for (int kk = 0; kk < kD / 16; kk++)
#pragma unroll
          for (int p = 0; p < 2; p++) {
            uint32_t b[4];
            ldsm_x4(b, ks + fswz(16 * p + lr + 8 * (lm / 2), 2 * kk + lm % 2));
            mma_bf16_16816(sc[2 * p], qa[kk], b);
            mma_bf16_16816(sc[2 * p + 1], qa[kk], b + 2);
          }
      }
      float mx[2] = {-INFINITY, -INFINITY};
#pragma unroll
      for (int nt = 0; nt < 4; nt++)
#pragma unroll
        for (int e = 0; e < 4; e++) {
          const int key = c * kFK + nt * 8 + c2 + (e & 1), p = e < 2 ? pa : pb;
          const bool ok = key <= p && key >= kbeg && (window == 0 || key > p - window);
          sc[nt][e] = ok ? sc[nt][e] * (kF8 ? sq[e / 2] : scale) : -INFINITY;
          mx[e / 2] = fmaxf(mx[e / 2], sc[nt][e]);
        }
      float corr[2];
#pragma unroll
      for (int r = 0; r < 2; r++) {
        mx[r] = fmaxf(mx[r], __shfl_xor_sync(0xffffffffu, mx[r], 1));
        mx[r] = fmaxf(mx[r], __shfl_xor_sync(0xffffffffu, mx[r], 2));
        const float mn = fmaxf(m[r], mx[r]);
        corr[r] = mn == -INFINITY ? 1.f : kF8 ? ex2_approx(m[r] - mn) : __expf(m[r] - mn);
        m[r] = mn;
      }
      float ps[2] = {0.f, 0.f};
      if constexpr (kF8) {
        // P x 256 = 2^(s - m + 8) as one E4M3 A fragment over the 32 keys in V^T's order.
        uint32_t pf[4];
#pragma unroll
        for (int r = 0; r < 2; r++) {
          const float b = 8.f - (m[r] == -INFINITY ? 0.f : m[r]);
          uint32_t hq[4];
#pragma unroll
          for (int nt = 0; nt < 4; nt++) hq[nt] = exp2_e4m3x2(sc[nt][2 * r] + b, sc[nt][2 * r + 1] + b);
          pf[r] = hq[0] | hq[1] << 16;
          pf[2 + r] = hq[2] | hq[3] << 16;
          ps[r] = sum_e4m3x4(pf[r]) + sum_e4m3x4(pf[2 + r]);
        }
#pragma unroll
        for (int r = 0; r < 2; r++) {
          ps[r] += __shfl_xor_sync(0xffffffffu, ps[r], 1);
          ps[r] += __shfl_xor_sync(0xffffffffu, ps[r], 2);
          l[r] = l[r] * corr[r] + ps[r];
        }
#pragma unroll
        for (int dp = 0; dp < kD / 16; dp++) {
          float t[2][4] = {};
          uint32_t b[4];
          ldsm_x4(b, vtbase + f8vt(16 * dp + 8 * (lm / 2) + lr, lm % 2));
          mma_e4m3_16832(t[0], pf, b);
          mma_e4m3_16832(t[1], pf, b + 2);
#pragma unroll
          for (int x = 0; x < 2; x++)
#pragma unroll
            for (int e = 0; e < 4; e++) o[2 * dp + x][e] = o[2 * dp + x][e] * corr[e / 2] + t[x][e];
        }
      } else {
      uint32_t pf[2][4];  // P as A fragments, keys 0-15 and 16-31
#pragma unroll
      for (int nt = 0; nt < 4; nt++)
#pragma unroll
        for (int r = 0; r < 2; r++) {
          const float p0 = m[r] == -INFINITY ? 0.f : __expf(sc[nt][2 * r] - m[r]);
          const float p1 = m[r] == -INFINITY ? 0.f : __expf(sc[nt][2 * r + 1] - m[r]);
          const uint32_t pb2 = pack_bf16(p0, p1);
          const float2 pr = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pb2));
          ps[r] += pr.x + pr.y;
          pf[nt / 2][(nt % 2) * 2 + r] = pb2;
        }
#pragma unroll
      for (int r = 0; r < 2; r++) {
        ps[r] += __shfl_xor_sync(0xffffffffu, ps[r], 1);
        ps[r] += __shfl_xor_sync(0xffffffffu, ps[r], 2);
        l[r] = l[r] * corr[r] + ps[r];
      }
#pragma unroll
      for (int dt = 0; dt < kD / 8; dt++) o[dt][0] *= corr[0], o[dt][1] *= corr[0], o[dt][2] *= corr[1], o[dt][3] *= corr[1];
#pragma unroll
      for (int j = 0; j < 2; j++)
#pragma unroll
        for (int dp = 0; dp < kD / 16; dp++) {
          uint32_t b[4];
          ldsm_x4_trans(b, vs + fswz(16 * j + lr + 8 * (lm % 2), 2 * dp + lm / 2));
          mma_bf16_16816(o[2 * dp], pf[j], b);
          mma_bf16_16816(o[2 * dp + 1], pf[j], b + 2);
        }
      }
      }
    }
    __syncthreads();  // every warp is done with the stage (and the converted chunk)
    if (c + 2 < cend) issue(c + 2);
    cp_commit();
  }
  // One split: normalize, gate, write the two rows. Two: the unnormalized partials (o, m, l).
#pragma unroll
  for (int r = 0; r < 2; r++) {
    const int t = q0 + (r ? tb : ta);
    if (t < 0 || t >= T) continue;
    const int64_t row = int64_t(t) * M::kHeads + h;
    if (nsplit > 1) {
      if constexpr (kI8) {  // (normalized, in BF16: half the traffic; then the sum of the weights)
        const float inv = l[r] > 0.f ? 1.f / l[r] : 0.f;
        __nv_bfloat162* po = reinterpret_cast<__nv_bfloat162*>(part) + (row * kI8Splits + split) * (kD / 2);
#pragma unroll
        for (int dt = 0; dt < kD / 8; dt++) po[(dt * 8 + c2) / 2] = __floats2bfloat162_rn(o[dt][2 * r] * inv, o[dt][2 * r + 1] * inv);
        if (c2 == 0) part[int64_t(T) * M::kHeads * kI8Splits * (kD / 2) + row * kI8Splits + split] = l[r];
        continue;
      }
      float* po = part + (row * 2 + split) * kD;
#pragma unroll
      for (int dt = 0; dt < kD / 8; dt++)
        *reinterpret_cast<float2*>(po + dt * 8 + c2) = make_float2(o[dt][2 * r], o[dt][2 * r + 1]);
      if (c2 == 0)
        *reinterpret_cast<float2*>(part + int64_t(T) * M::kHeads * 2 * kD + (row * 2 + split) * 2) =
            make_float2(kF8 ? m[r] * 0.6931471805599453f : m[r], l[r]);  // (kF8: m in log2 units)
      continue;
    }
    const float inv = l[r] > 0.f ? 1.f / l[r] : 0.f;
    const float* gr = gate + int64_t(t) * ldg + h * kD;
    bf16* dst = out + row * kD;
#pragma unroll
    for (int dt = 0; dt < kD / 8; dt++) {
      const int d = dt * 8 + c2;
      const float v0 = o[dt][2 * r] * inv * (1.f / (1.f + expf(-gr[d])));
      const float v1 = o[dt][2 * r + 1] * inv * (1.f / (1.f + expf(-gr[d + 1])));
      *reinterpret_cast<__nv_bfloat162*>(dst + d) = __floats2bfloat162_rn(v0, v1);
    }
  }
}

// ---------------------------------------------------------------- decode attention (tensor cores)
//
// attention_dec on mma (the default; GLIMMER_DEC_TC=0: attention_dec_kernel): CTA = (KV head g, group of up to kQ
// rows of one sequence, split s), a warp per row with the row's 16 query heads of g as the MMA's 16 rows. The same
// splits (dec_range) and 32-key tiles at absolute positions as attention_dec_kernel, the keys staged once for the
// group's rows. S = Q K^T with Q rounded to BF16 and the keys converted to BF16 (exact), the softmax in FP32,
// O += P V with P rounded to BF16, as prefill_attn_kernel. A tree row gathers its keys past tree0 from the staged tree
// cells by its path (ldmatrix takes a row address per lane), so a row's partials depend only on its position and its
// keys: the same alone, in a verify block, a tree or a batched step. On CUDA cores the 256 query rows of a 16-row
// verify made the attention compute bound (64K context: 12 ms a step against 0.25 ms of KV reads).
constexpr int kTcCells = kTreeMax;  // tree cells staged (a verify's rows)
constexpr size_t kDecTcSmem = size_t(2 * kAK + 2 * kTcCells) * kFRow;
// kI8 (INT8 K and V): the codes staged as they are, Q in INT8 with a scale per row, S = exact integer sums times the
// rows' scales, P times the values' scales in U8 (i8_probs), P V in integers. ldmatrix.trans gives a thread two keys'
// pairs of dims, so a byte_perm of two registers makes the B fragments of the even and of the odd dims.
constexpr size_t kDecI8Smem = size_t(2 * kAK + 2 * kTcCells) * (kD + kI8Scale);

template <int kQ, bool kI8>
__global__ void __launch_bounds__(kQ * 32) attention_dec_tc_kernel(const float* q, int T, const int32_t* pos_dev,
                                                                   int window, GKv kv, int g0, int prow0, float* parts) {
  constexpr int kThr = kQ * 32, kSeg = kAK * 8, kC = (kSeg + kThr - 1) / kThr;  // (16-dim segments of a tile's keys)
  extern __shared__ __align__(128) uint8_t tsm[];
  constexpr int kRow = kI8 ? kD : kFRow;
  const uint32_t sK = uint32_t(__cvta_generic_to_shared(tsm)), sV = sK + kAK * kRow;
  const uint32_t tK = sV + kAK * kRow, tV = tK + kTcCells * kRow;
  const uint32_t sS = tV + kTcCells * kRow, tS = sS + 2 * kAK * kI8Scale;  // (kI8: a key's K and V scales)
  const int g = blockIdx.x, split = blockIdx.z, tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  int t0 = (g0 + blockIdx.y) * kQ, nq = min(kQ, T - t0), pos0 = *pos_dev;
  const int32_t* pages = kv.pages;
  const SpecTree* tree = kv.tree;
  int n0 = 0, cells = min(T, kTcCells);  // (a tree's first row and its rows)
  if (kv.rlane) {
    t0 = kv.lgroup[g0 + blockIdx.y];
    if (t0 < 0) return;  // (kv.pass_groups: a pass with fewer groups)
    const int z = kv.rlane[t0], end = kv.lfirst[z + 1];
    n0 = kv.lfirst[z], cells = end - n0;
    nq = min(kQ, (kv.pass_groups ? min(end, prow0 + kDecPassRows) : end) - t0);
    pos0 = pos_dev[z] - n0, pages += int64_t(z) * kv.lane_stride;
    if (tree) tree += z;
  }
  const int tree0 = pos0 + n0;
  const bool live = warp < nq;
  const int t = t0 + min(warp, nq - 1);
  const int dep = tree ? tree->depth[t - n0] : 0, p = tree ? tree0 + dep : pos0 + t;
  int ks, ke;  // this row's keys of the split
  dec_range(p, window, split, ks, ke);
  int lo, hi;  // the group's keys: the union of its rows' parts
  if (tree) {
    lo = INT_MAX, hi = -1;
    for (int j = 0; j < nq; j++) {
      int a, b;
      dec_range(tree0 + tree->depth[t0 - n0 + j], window, split, a, b);
      if (a < b) lo = min(lo, a), hi = max(hi, b - 1);
    }
  } else {
    int a, b;
    dec_range(pos0 + t0, window, split, lo, a);
    dec_range(pos0 + t0 + nq - 1, window, split, b, hi);
    lo = min(lo, b), hi = max(a, hi) - 1;
  }
  const int r0 = lane / 4, c2 = 2 * (lane % 4), lm = lane / 8, lr = lane % 8;
  if (lo > hi) {  // (no keys in this split for any of the rows: empty partials)
    if (live && lane < M::kGqa) {
      float* pp = parts + ((int64_t(t - prow0) * M::kHeads + g * M::kGqa + lane) * kDecSplits + split) * kDPart;
      pp[kD] = -INFINITY, pp[kD + 1] = 0.f;
    }
    return;
  }
  auto stage = [&](uint32_t base, int row, int seg, const float* x) {
    uint32_t b[8];
#pragma unroll
    for (int i = 0; i < 8; i++) b[i] = pack_bf16(x[2 * i], x[2 * i + 1]);
    st_shared4(base + fswz(row, 2 * seg), b), st_shared4(base + fswz(row, 2 * seg + 1), b + 4);
  };
  // kI8: 16 codes of K and of V, and in segment 0 the scales.
  auto i8_load = [&](int64_t slot, int seg, uint4& k, uint4& v, float2& sc) {
    const char *kp = static_cast<const char*>(kv.k), *vp = static_cast<const char*>(kv.v);
    const int64_t row = i8_row(slot) + seg * 16;
    k = *reinterpret_cast<const uint4*>(kp + row), v = *reinterpret_cast<const uint4*>(vp + row);
    if (seg == 0) {
      sc = make_float2(i8_scale_of(kp, slot), i8_scale_of(vp, slot));
    }
  };
  auto i8_stage = [&](uint32_t bk, uint32_t bv, uint32_t bs, int row, int seg, const uint4& k, const uint4& v, float2 sc) {
    const uint32_t off = f8swz(row, seg), kw[4] = {k.x, k.y, k.z, k.w}, vw[4] = {v.x, v.y, v.z, v.w};
    st_shared4(bk + off, kw), st_shared4(bv + off, vw);
    if (seg == 0) asm volatile("st.shared.v2.f32 [%0], {%1, %2};" ::"r"(bs + row * 2 * kI8Scale), "f"(sc.x), "f"(sc.y));
  };
  if (tree && hi >= tree0) {  // the tree's cells (node j at tree0 + j)
    for (int idx = tid; idx < cells * 8; idx += kThr) {
      const int cell = idx / 8, seg = idx % 8;
      const int64_t slot = kv_slot(pages, tree0 + cell, g);
      if constexpr (kI8) {
        uint4 k, v;
        float2 sc;
        i8_load(slot, seg, k, v, sc);
        i8_stage(tK, tV, tS, cell, seg, k, v, sc);
      } else {
        KvRaw rk, rv;
        kv_raw_load(kv.k, kv.ktype, slot, seg * 16, rk);
        kv_raw_load(kv.v, kv.vtype, slot, seg * 16, rv);
        float x[16];
        kv_raw_cvt(kv.ktype, rk, x);
        stage(tK, cell, seg, x);
        kv_raw_cvt(kv.vtype, rv, x);
        stage(tV, cell, seg, x);
      }
    }
  }
  // Q of the row's 16 heads as A fragments (rows = heads, k = dims).
  uint32_t qa[kI8 ? kD / 32 : kD / 16][4];
  const float* qr = q + (int64_t(t) * M::kHeads + g * M::kGqa) * kD;
  float sq[2];  // (kI8: the rows' Q scales, times the softmax scale and log2 e)
  if constexpr (kI8) {
    auto ld4 = [&](int r, int d) { return *reinterpret_cast<const float4*>(qr + (r0 + 8 * r) * kD + d); };
    float inv[2];
#pragma unroll
    for (int r = 0; r < 2; r++) {
      float mx = 0.f;
#pragma unroll
      for (int kk = 0; kk < kD / 16; kk++) {
        const float4 v = ld4(r, kk * 16 + 2 * c2);
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
      }
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
      inv[r] = mx > 0.f ? 127.f / mx : 0.f;
      sq[r] = mx * (1.f / 127.f) * rsqrtf(float(kD)) * 1.4426950408889634f;
    }
#pragma unroll
    for (int kk = 0; kk < kD / 32; kk++)
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const int r = i % 2;
        const float4 v = ld4(r, kk * 32 + 16 * (i / 2) + 2 * c2);
        qa[kk][i] = pack_i8x4(v.x * inv[r], v.y * inv[r], v.z * inv[r], v.w * inv[r]);
      }
  } else {
#pragma unroll
    for (int kk = 0; kk < kD / 16; kk++) {
      const float2 a = *reinterpret_cast<const float2*>(qr + r0 * kD + kk * 16 + c2);
      const float2 b = *reinterpret_cast<const float2*>(qr + (r0 + 8) * kD + kk * 16 + c2);
      const float2 c = *reinterpret_cast<const float2*>(qr + r0 * kD + kk * 16 + c2 + 8);
      const float2 d = *reinterpret_cast<const float2*>(qr + (r0 + 8) * kD + kk * 16 + c2 + 8);
      qa[kk][0] = pack_bf16(a.x, a.y), qa[kk][1] = pack_bf16(b.x, b.y);
      qa[kk][2] = pack_bf16(c.x, c.y), qa[kk][3] = pack_bf16(d.x, d.y);
    }
  }
  // The tile's keys at their positions (keys past tree0: from the tree cells), loaded a tile ahead.
  KvRaw rk[kC], rv[kC];
  float2 rs[kC];
  bool rin[kC];
  auto fetch = [&](int c) {
#pragma unroll
    for (int cc = 0; cc < kC; cc++) {
      const int idx = tid + kThr * cc, key = c * kAK + idx / 8;
      rin[cc] = idx < kSeg && key >= lo && key <= hi && !(tree && key >= tree0);
      if (rin[cc]) {
        const int64_t slot = kv_slot(pages, key, g);
        if constexpr (kI8) {
          i8_load(slot, idx % 8, rk[cc].a, rv[cc].a, rs[cc]);
        } else {
          kv_raw_load(kv.k, kv.ktype, slot, (idx % 8) * 16, rk[cc]);
          kv_raw_load(kv.v, kv.vtype, slot, (idx % 8) * 16, rv[cc]);
        }
      }
    }
  };
  const float scale = rsqrtf(float(kD));
  float o[kD / 8][4];
#pragma unroll
  for (int i = 0; i < kD / 8; i++) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
  float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
  const int c0 = lo / kAK, c1 = hi / kAK;
  fetch(c0);
  for (int c = c0; c <= c1; c++) {
    __syncthreads();  // (every warp is done with the previous tile)
#pragma unroll
    for (int cc = 0; cc < kC; cc++) {
      const int idx = tid + kThr * cc;
      if (idx >= kSeg) continue;
      if constexpr (kI8) {
        if (!rin[cc]) rk[cc].a = rv[cc].a = make_uint4(0, 0, 0, 0), rs[cc] = make_float2(0.f, 0.f);
        i8_stage(sK, sV, sS, idx / 8, idx % 8, rk[cc].a, rv[cc].a, rs[cc]);
      } else {
        float x[16];
        if (rin[cc]) {
          kv_raw_cvt(kv.ktype, rk[cc], x);
        } else {
#pragma unroll
          for (int i = 0; i < 16; i++) x[i] = 0.f;
        }
        stage(sK, idx / 8, idx % 8, x);
        if (rin[cc]) kv_raw_cvt(kv.vtype, rv[cc], x);
        stage(sV, idx / 8, idx % 8, x);
      }
    }
    __syncthreads();
    if (c < c1) fetch(c + 1);
    if (!live || c * kAK + kAK <= ks || c * kAK >= ke) continue;
    // A key's row: kl of the tile at its position, or the tree cell of its path (past the row's depth: masked).
    auto krow = [&](uint32_t base, uint32_t tbase, int kl, int& row) {
      const int pos = c * kAK + kl;
      row = kl;
      uint32_t b = base;
      if (tree && pos >= tree0) {
        const int d = pos - tree0;
        row = d <= dep ? tree->path[t - n0][d] : 0, b = tbase;
      }
      return b;
    };
    auto kaddr = [&](uint32_t base, uint32_t tbase, int kl, int unit) {
      int row;
      const uint32_t b = krow(base, tbase, kl, row);
      return b + (kI8 ? f8swz(row, unit) : fswz(row, unit));
    };
    float sc[4][4] = {};
    float svi[1][4][2];  // (kI8: the value scales of the keys this thread holds)
    if constexpr (kI8) {
      int si[4][4];
#pragma unroll
      for (int nt = 0; nt < 4; nt++) si[nt][0] = si[nt][1] = si[nt][2] = si[nt][3] = kI8Zero;
#pragma unroll
      for (int p2 = 0; p2 < 2; p2++) {
        int row;
        const uint32_t b0 = krow(sK, tK, 16 * p2 + lr + 8 * (lm / 2), row);
#pragma unroll
        for (int kk = 0; kk < kD / 32; kk++) {
          uint32_t b[4];
          ldsm_x4(b, b0 + f8swz(row, 2 * kk + lm % 2));
          mma_s8_16832(si[2 * p2], qa[kk], b);
          mma_s8_16832(si[2 * p2 + 1], qa[kk], b + 2);
        }
      }
#pragma unroll
      for (int nt = 0; nt < 4; nt++)
#pragma unroll
        for (int e = 0; e < 2; e++) {
          int row;
          const uint32_t b = krow(sS, tS, nt * 8 + c2 + e, row);
          const float2 s2 = ld_shared_f2(b + row * 2 * kI8Scale);
          svi[0][nt][e] = s2.y;
          sc[nt][e] = i8_sum(si[nt][e]) * s2.x, sc[nt][2 + e] = i8_sum(si[nt][2 + e]) * s2.x;
        }
    } else
#pragma unroll
    for (int p2 = 0; p2 < 2; p2++) {
      const int kl = 16 * p2 + lr + 8 * (lm / 2);
#pragma unroll
      for (int kk = 0; kk < kD / 16; kk++) {
        uint32_t b[4];
        ldsm_x4(b, kaddr(sK, tK, kl, 2 * kk + lm % 2));
        mma_bf16_16816(sc[2 * p2], qa[kk], b);
        mma_bf16_16816(sc[2 * p2 + 1], qa[kk], b + 2);
      }
    }
    if constexpr (kI8) {  // (no running maximum: i8_probs)
      uint32_t pf8[1][4];
      float w[1][4][4], sp[2];
#pragma unroll
      for (int nt = 0; nt < 4; nt++)
#pragma unroll
        for (int e = 0; e < 4; e++) {
          const int key = c * kAK + nt * 8 + c2 + (e & 1);
          w[0][nt][e] = key >= ks && key < ke ? ex2_approx(sc[nt][e] * sq[e / 2]) : 0.f;
        }
      i8_probs(w, svi, pf8, l, sp);
      int row;
      const uint32_t b0 = krow(sV, tV, 8 * lm + lr, row);
#pragma unroll
      for (int dp = 0; dp < kD / 16; dp++) {  // (o[2 dp + x]: dims 16 dp + 2 col + x)
        uint32_t b[4];
        ldsm_x4_trans(b, b0 + f8swz(row, dp));
#pragma unroll
        for (int x = 0; x < 2; x++) {
          int t[4] = {kI8Zero, kI8Zero, kI8Zero, kI8Zero};
          const uint32_t sel = x ? 0x7531 : 0x6420;
          const uint32_t bb[2] = {__byte_perm(b[0], b[1], sel), __byte_perm(b[2], b[3], sel)};
          mma_u8s8_16832(t, pf8[0], bb);
#pragma unroll
          for (int e = 0; e < 4; e++)
            o[2 * dp + x][e] = fmaf(i8_sum(t[e]), sp[e / 2], o[2 * dp + x][e]);
        }
      }
      continue;
    }
    float mx[2] = {-INFINITY, -INFINITY};
#pragma unroll
    for (int nt = 0; nt < 4; nt++)
#pragma unroll
      for (int e = 0; e < 4; e++) {
        const int key = c * kAK + nt * 8 + c2 + (e & 1);
        sc[nt][e] = key >= ks && key < ke ? sc[nt][e] * scale : -INFINITY;
        mx[e / 2] = fmaxf(mx[e / 2], sc[nt][e]);
      }
    float corr[2];
#pragma unroll
    for (int r = 0; r < 2; r++) {
      mx[r] = fmaxf(mx[r], __shfl_xor_sync(0xffffffffu, mx[r], 1));
      mx[r] = fmaxf(mx[r], __shfl_xor_sync(0xffffffffu, mx[r], 2));
      const float mn = fmaxf(m[r], mx[r]);
      corr[r] = mn == -INFINITY ? 1.f : __expf(m[r] - mn);
      m[r] = mn;
    }
    float ps[2] = {0.f, 0.f};
    uint32_t pf[2][4];  // P as A fragments, keys 0-15 and 16-31
#pragma unroll
    for (int nt = 0; nt < 4; nt++)
#pragma unroll
      for (int r = 0; r < 2; r++) {
        const float p0 = m[r] == -INFINITY ? 0.f : __expf(sc[nt][2 * r] - m[r]);
        const float p1 = m[r] == -INFINITY ? 0.f : __expf(sc[nt][2 * r + 1] - m[r]);
        const uint32_t pb2 = pack_bf16(p0, p1);
        const float2 pr = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pb2));
        ps[r] += pr.x + pr.y;
        pf[nt / 2][(nt % 2) * 2 + r] = pb2;
      }
#pragma unroll
    for (int r = 0; r < 2; r++) {
      ps[r] += __shfl_xor_sync(0xffffffffu, ps[r], 1);
      ps[r] += __shfl_xor_sync(0xffffffffu, ps[r], 2);
      l[r] = l[r] * corr[r] + ps[r];
    }
#pragma unroll
    for (int dt = 0; dt < kD / 8; dt++) o[dt][0] *= corr[0], o[dt][1] *= corr[0], o[dt][2] *= corr[1], o[dt][3] *= corr[1];
#pragma unroll
    for (int j = 0; j < 2; j++) {
      const int kl = 16 * j + lr + 8 * (lm % 2);
#pragma unroll
      for (int dp = 0; dp < kD / 16; dp++) {
        uint32_t b[4];
        ldsm_x4_trans(b, kaddr(sV, tV, kl, 2 * dp + lm / 2));
        mma_bf16_16816(o[2 * dp], pf[j], b);
        mma_bf16_16816(o[2 * dp + 1], pf[j], b + 2);
      }
    }
  }
  if (!live) return;
#pragma unroll
  for (int r = 0; r < 2; r++) {
    float* pp = parts + ((int64_t(t - prow0) * M::kHeads + g * M::kGqa + r0 + 8 * r) * kDecSplits + split) * kDPart;
#pragma unroll
    for (int dt = 0; dt < kD / 8; dt++)
      if constexpr (!kI8)
        *reinterpret_cast<float2*>(pp + dt * 8 + c2) = make_float2(o[dt][2 * r], o[dt][2 * r + 1]);
      else if (dt % 2 == 0)
        *reinterpret_cast<float4*>(pp + dt * 8 + 2 * c2) =
            make_float4(o[dt][2 * r], o[dt + 1][2 * r], o[dt][2 * r + 1], o[dt + 1][2 * r + 1]);
    if (lane % 4 == 0) pp[kD] = kI8 ? (l[r] > 0.f ? 0.f : -INFINITY) : m[r], pp[kD + 1] = l[r];
  }
}

// Block per token, a thread per (head, 4 dims) of 8 heads: merge the key splits of the rows whose tile was split,
// normalize, apply sigmoid(gate). kI8: the splits of an INT8 KV (normalized BF16 rows, then the sums of their weights).
template <bool kI8>
__global__ void __launch_bounds__(256) prefill_combine_kernel(const float* gate, int ldg, int T, int pos0, int window,
                                                              const float* part, bf16* out) {
  constexpr int kS = kI8 ? kI8Splits : 2;
  const int t = blockIdx.x, p = pos0 + t;
  if (pf_splits_of<kI8>((p | (kFQ - 1)) + 1, window) == 1) return;
  const int h = blockIdx.y * 8 + threadIdx.x / (kD / 4), d = threadIdx.x % (kD / 4) * 4;
  const int64_t row = int64_t(t) * M::kHeads + h;
  const float* ml = part + int64_t(T) * M::kHeads * kS * (kI8 ? kD / 2 : kD) + row * kS * (kI8 ? 1 : 2);
  const float mx = kI8 ? 0.f : fmaxf(ml[0], ml[2]);
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  float l = 0.f;
#pragma unroll
  for (int s = 0; s < kS; s++) {
    float w;
    float4 o;
    if constexpr (kI8) {
      const uint2 u = *reinterpret_cast<const uint2*>(reinterpret_cast<const bf16*>(part) + (row * kS + s) * kD + d);
      const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
      const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
      o = make_float4(a.x, a.y, b.x, b.y), w = ml[s], l += w;
    } else {
      o = *reinterpret_cast<const float4*>(part + (row * kS + s) * kD + d);
      w = ml[2 * s] == -INFINITY ? 0.f : __expf(ml[2 * s] - mx), l += ml[2 * s + 1] * w;
    }
    acc.x += o.x * w, acc.y += o.y * w, acc.z += o.z * w, acc.w += o.w * w;
  }
  const float inv = l > 0.f ? 1.f / l : 0.f;
  const float* gr = gate + int64_t(t) * ldg + h * kD + d;
  bf16* dst = out + row * kD + d;
  dst[0] = __float2bfloat16(acc.x * inv * (1.f / (1.f + expf(-gr[0]))));
  dst[1] = __float2bfloat16(acc.y * inv * (1.f / (1.f + expf(-gr[1]))));
  dst[2] = __float2bfloat16(acc.z * inv * (1.f / (1.f + expf(-gr[2]))));
  dst[3] = __float2bfloat16(acc.w * inv * (1.f / (1.f + expf(-gr[3]))));
}

// out[t][h] = sum_s acc_s exp(m_s - M) / sum_s l_s exp(m_s - M) * sigmoid(gate), the splits in order (a split with no
// keys: m -inf, l 0).
__global__ void __launch_bounds__(kD) attention_combine_kernel(const float* part, const float* gate, int ldg,
                                                               int prow0, int splits, bf16* out) {
  pdl_trigger();
  const int pr = blockIdx.x / M::kHeads, h = blockIdx.x % M::kHeads, d = threadIdx.x, t = prow0 + pr;
  const float* pp = part + (int64_t(pr) * M::kHeads + h) * kDecSplits * kDPart;
  float mx = -INFINITY;
  for (int s = 0; s < splits; s++) mx = fmaxf(mx, pp[s * kDPart + kD]);
  float L = 0.f, a = 0.f;
  for (int s = 0; s < splits; s++) {
    const float ms = pp[s * kDPart + kD];
    if (ms == -INFINITY) continue;
    const float w = expf(ms - mx);
    L += pp[s * kDPart + kD + 1] * w;
    a += pp[s * kDPart + d] * w;
  }
  const float g = gate[int64_t(t) * ldg + h * kD + d];
  out[(int64_t(t) * M::kHeads + h) * kD + d] = __float2bfloat16(a * (L > 0.f ? 1.f / L : 0.f) * (1.f / (1.f + expf(-g))));
}

// One block of 16 values to NVFP4 (quant_block16's arithmetic): codes at q[m][kb * 8], the scale swizzled.
__device__ __forceinline__ void quant16(const float* v, float input_scale, int m, int kb, int K, uint8_t* q, uint8_t* sf) {
  float amax = 0.f;
#pragma unroll
  for (int j = 0; j < 16; j++) amax = fmaxf(amax, fabsf(v[j]));
  const float gs = 1.f / input_scale;
  const __nv_fp8_storage_t sfq = __nv_cvt_float_to_fp8(gs * amax / 6.f, __NV_SATFINITE, __NV_E4M3);
  const float sff = e4m3_float(sfq);
  const float inv = sff != 0.f ? gs / sff : 0.f;
  uint32_t packed[2] = {0, 0};
#pragma unroll
  for (int j = 0; j < 8; j++) packed[j / 4] |= uint32_t(cvt_e2m1x2(v[2 * j] * inv, v[2 * j + 1] * inv)) << (8 * (j % 4));
  *reinterpret_cast<uint2*>(q + int64_t(m) * (K / 2) + kb * 8) = make_uint2(packed[0], packed[1]);
  sf[sf_offset(m, kb, K / 16)] = sfq;
}

__global__ void norm_quant_kernel(const float* x, const bf16* w, float input_scale, uint8_t* q, uint8_t* sf) {
  const int t = blockIdx.x, kb = threadIdx.x;
  float v[16];
  load16(x + int64_t(t) * M::kHidden + kb * 16, v);
  float ss = 0.f;
#pragma unroll
  for (int j = 0; j < 16; j++) ss += v[j] * v[j];
  const float r = rsqrtf(block_sum(ss) / M::kHidden + M::kEps);
#pragma unroll
  for (int j = 0; j < 16; j++) v[j] = bf16r(v[j] * r * (1.f + __bfloat162float(w[kb * 16 + j])));
  quant16(v, input_scale, t, kb, M::kHidden, q, sf);
}

// x += post_norm(y) as post_norm_add, then the next norm of the new x as norm_bf16 (out), norm_quant (q, sf) or norm_q8
// (q, sf: its int8 and float2): the same arithmetic as the two kernels in a row (bit for bit), one launch and x read once.
enum NextNorm { kToBf16, kToFp4, kToQ8 };
template <NextNorm kTo>
__global__ void post_add_norm_kernel(float* x, const float* y, const bf16* wp, const bf16* wn, float eps, bool offset,
                                     float input_scale, bf16* out, uint8_t* q, uint8_t* sf) {
  const int t = blockIdx.x, kb = threadIdx.x;
  pdl_trigger();
  // (every load first, together; x and the norms' weights while the kernel that writes y runs)
  float v[16], xv[16], wpv[16], wnv[16];
  float* o = x + int64_t(t) * M::kHidden + kb * 16;
  load16(o, xv);
  load16(wp + kb * 16, wpv);
  load16(wn + kb * 16, wnv);
  pdl_wait();
  load16(y + int64_t(t) * M::kHidden + kb * 16, v);
  float ss = 0.f;
#pragma unroll
  for (int j = 0; j < 16; j++) ss += v[j] * v[j];
  const float r = rsqrtf(block_sum(ss) / M::kHidden + M::kPostEps);
#pragma unroll
  for (int j = 0; j < 16; j++) xv[j] += bf16r(v[j] * r * (1.f + wpv[j]));
#pragma unroll
  for (int j = 0; j < 4; j++) reinterpret_cast<float4*>(o)[j] = make_float4(xv[4 * j], xv[4 * j + 1], xv[4 * j + 2], xv[4 * j + 3]);
  float s2 = 0.f;
#pragma unroll
  for (int j = 0; j < 16; j++) s2 += xv[j] * xv[j];
  const float r2 = rsqrtf(block_sum(s2) / M::kHidden + eps);
  if constexpr (kTo == kToQ8) {
#pragma unroll
    for (int j = 0; j < 16; j++) v[j] = xv[j] * r2 * (1.f + wnv[j]);
    put_q8(v, t, kb, M::kHidden, reinterpret_cast<int8_t*>(q), reinterpret_cast<float2*>(sf));
  } else if constexpr (kTo == kToFp4) {
#pragma unroll
    for (int j = 0; j < 16; j++) v[j] = bf16r(xv[j] * r2 * (1.f + wnv[j]));
    quant16(v, input_scale, t, kb, M::kHidden, q, sf);
  } else {
    uint32_t pk[8];
#pragma unroll
    for (int j = 0; j < 8; j++) {
      const __nv_bfloat162 b2 = __floats2bfloat162_rn(xv[2 * j] * r2 * (offset ? 1.f + wnv[2 * j] : wnv[2 * j]),
                                                      xv[2 * j + 1] * r2 * (offset ? 1.f + wnv[2 * j + 1] : wnv[2 * j + 1]));
      pk[j] = *reinterpret_cast<const uint32_t*>(&b2);
    }
    uint4* ob = reinterpret_cast<uint4*>(out + int64_t(t) * M::kHidden + kb * 16);
    ob[0] = make_uint4(pk[0], pk[1], pk[2], pk[3]), ob[1] = make_uint4(pk[4], pk[5], pk[6], pk[7]);
  }
}

__device__ __forceinline__ float as_float(float x) { return x; }
__device__ __forceinline__ float as_float(bf16 x) { return __bfloat162float(x); }

// gu [T][2 I]: the interleaved gate | up (kernels.h glu_row) before their alphas; thread per 16 outputs.
template <class G>
__global__ void silu_quant_kernel(const G* gu, int T, float ag, float au, float input_scale, uint8_t* q, uint8_t* sf) {
  pdl_trigger();
  constexpr int I = M::kInter;
  const int t = blockIdx.y, kb = blockIdx.x * blockDim.x + threadIdx.x;
  if (kb >= I / 16) return;
  const G* row = gu + int64_t(t) * 2 * I;
  float v[16];
#pragma unroll
  for (int j = 0; j < 16; j++) {
    const int c = kb * 16 + j;
    const float g = bf16r(as_float(row[glu_row(c, 0)])) * ag, u = bf16r(as_float(row[glu_row(c, 1)])) * au;
    v[j] = bf16r(g / (1.f + expf(-g)) * u);
  }
  quant16(v, input_scale, t, kb, I, q, sf);
}


// W4A16 GEMV: TM activation rows (T live) against weight row r, a warp; each lane 32 values (two scale blocks) per
// step, the rows (BF16) from L1 / L2.
template <int TM>
__device__ __forceinline__ void gemv_rows(const uint8_t* wr, const uint8_t* sr, float global, int r, int K,
                                          const bf16* x, int T, float* out, int ldo, int lane) {
  float acc[TM];
#pragma unroll
  for (int t = 0; t < TM; t++) acc[t] = 0.f;
  for (int p = lane; p < K / 32; p += 32) {
    const uint16_t s2 = *reinterpret_cast<const uint16_t*>(sr + 2 * p);
    float v[32];
    fp4x16(wr + 16 * p, e4m3_float(uint8_t(s2 & 0xffu)), v);
    fp4x16(wr + 16 * p + 8, e4m3_float(uint8_t(s2 >> 8)), v + 16);
#pragma unroll
    for (int t = 0; t < TM; t++) {
      if (t < T) {
        float a[32];
        load16(x + int64_t(t) * K + 32 * p, a);
        load16(x + int64_t(t) * K + 32 * p + 16, a + 16);
        float d = 0.f;
#pragma unroll
        for (int j = 0; j < 32; j++) d = fmaf(v[j], a[j], d);
        acc[t] += d;
      }
    }
  }
#pragma unroll
  for (int t = 0; t < TM; t++) {
    float a = acc[t];
    for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
    if (lane == 0 && t < T) out[int64_t(t) * ldo + r] = a * global;
  }
}

// W4A16 GEMV (decode, and a batched step's rows in chunks of TM): out[t][r] = global * sum_k x[t][k] * w[r][k], a warp per weight row, each lane 32 values (two
// scale blocks) per step; the T activation rows (BF16) are read from L1 / L2.
template <int TM>
__global__ void __launch_bounds__(256) gemv_fp4_kernel(const uint8_t* w, const uint8_t* sf, float global, int rows, int K,
                                                       const bf16* x, int T, float* out, int ldo) {
  const int r = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
  if (r >= rows) return;
  const uint8_t* wr = w + int64_t(r) * K / 2;
  const uint8_t* sr = sf + int64_t(r) * K / 16;
  for (int c0 = 0; c0 < T; c0 += TM, x += int64_t(TM) * K, out += int64_t(TM) * ldo)  // (chunks: from L1 / L2)
    gemv_rows<TM>(wr, sr, global, r, K, x, min(TM, T - c0), out, ldo, lane);
}

// Two NVFP4 codes (one byte, the even dim in the low nibble) times their scale, as BF16 (exact: 2 x 4 significant bits).
__device__ __forceinline__ uint32_t fp4pair_bf16(uint32_t byte, float sf) {
  uint32_t h;
  asm("{\n .reg .b8 t;\n cvt.u8.u32 t, %1;\n cvt.rn.f16x2.e2m1x2 %0, t;\n}" : "=r"(h) : "r"(byte));
  const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h));
  const __nv_bfloat162 b = __floats2bfloat162_rn(f.x * sf, f.y * sf);
  return *reinterpret_cast<const uint32_t*>(&b);
}

__device__ __forceinline__ void mma_bf16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// W4A16 on tensor cores (decode, verify and batched rows): mma m16n8k16 with A = 16 weight rows (dequantized to BF16,
// exact) and B = 8 activation rows, FP32 accumulators. The 8 warps of a block take the K chunks of 128 values w, w + 8,
// ... and their sums are added in warp order, so an output depends only on its weight row and its activation row:
// the same for 1 row, a verify block or a batched step (whatever RT, NT and the row's place in its tile). In a chunk,
// lane (g, q) holds values 32 q .. 32 q + 31 of rows g and g + 8; its mma i takes values 4 i .. 4 i + 3 (k slots
// 2 q, 2 q + 1, 2 q + 8, 2 q + 9), the activations in the same order.
constexpr int kTcSplit = 8;
template <int RT, int NT>
__global__ void __launch_bounds__(256) gemv_tc_kernel(const uint8_t* w, const uint8_t* sf, float global, int rows,
                                                      int K, const bf16* x, int T, float* out, int ldo) {
  __shared__ float red[kTcSplit][RT * 16][NT * 8 + 1];
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane >> 2, q = lane & 3;
  const int r0 = blockIdx.x * RT * 16;
  float acc[RT][NT][4];
#pragma unroll
  for (int i = 0; i < RT; i++)
#pragma unroll
    for (int j = 0; j < NT; j++) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.f;
  const uint8_t* wr[RT][2];
  const uint8_t* sr[RT][2];
#pragma unroll
  for (int i = 0; i < RT; i++)
#pragma unroll
    for (int h = 0; h < 2; h++) {
      const int r = min(r0 + i * 16 + g + 8 * h, rows - 1);  // (rows past the end: computed, not stored)
      wr[i][h] = w + int64_t(r) * K / 2;
      sr[i][h] = sf + int64_t(r) * K / 16;
    }
  // The next chunk's weights, scales and activations are loaded before this chunk's arithmetic (registers).
  uint4 wn[RT][2];
  uint32_t sn[RT][2];
  uint32_t bn[NT][16];
  auto load = [&](int c) {
    const int kb = c * 128 + 32 * q;
#pragma unroll
    for (int j = 0; j < NT; j++) {
      const int n = j * 8 + g;
      if (n < T) {
        const uint4* src = reinterpret_cast<const uint4*>(x + int64_t(n) * K + kb);
#pragma unroll
        for (int u = 0; u < 4; u++) {
          const uint4 v = src[u];
          bn[j][4 * u] = v.x, bn[j][4 * u + 1] = v.y, bn[j][4 * u + 2] = v.z, bn[j][4 * u + 3] = v.w;
        }
      } else {
#pragma unroll
        for (int u = 0; u < 16; u++) bn[j][u] = 0u;
      }
    }
#pragma unroll
    for (int i = 0; i < RT; i++)
#pragma unroll
      for (int h = 0; h < 2; h++) {
        wn[i][h] = *reinterpret_cast<const uint4*>(wr[i][h] + kb / 2);
        sn[i][h] = *reinterpret_cast<const uint16_t*>(sr[i][h] + kb / 16);
      }
  };
  const int nc = K / 128;
  if (warp < nc) load(warp);
  pdl_trigger();
  for (int c = warp; c < nc; c += kTcSplit) {
    uint32_t b[NT][16];
    uint4 wc[RT][2];
    uint32_t sc[RT][2];
#pragma unroll
    for (int j = 0; j < NT; j++)
#pragma unroll
      for (int u = 0; u < 16; u++) b[j][u] = bn[j][u];
#pragma unroll
    for (int i = 0; i < RT; i++)
#pragma unroll
      for (int h = 0; h < 2; h++) wc[i][h] = wn[i][h], sc[i][h] = sn[i][h];
    if (c + kTcSplit < nc) load(c + kTcSplit);
#pragma unroll
    for (int i = 0; i < RT; i++) {
      uint32_t wv[2][4];
      float s[2][2];
#pragma unroll
      for (int h = 0; h < 2; h++) {
        wv[h][0] = wc[i][h].x, wv[h][1] = wc[i][h].y, wv[h][2] = wc[i][h].z, wv[h][3] = wc[i][h].w;
        s[h][0] = e4m3_float(uint8_t(sc[i][h] & 0xffu)), s[h][1] = e4m3_float(uint8_t((sc[i][h] >> 8) & 0xffu));
      }
#pragma unroll
      for (int m = 0; m < 8; m++) {
        uint32_t a[4];
#pragma unroll
        for (int h = 0; h < 2; h++) {
          const uint32_t word = wv[h][m / 2] >> (16 * (m % 2));  // bytes 2 m, 2 m + 1: values 4 m .. 4 m + 3
          a[h] = fp4pair_bf16(word & 0xffu, s[h][m / 4]);
          a[2 + h] = fp4pair_bf16((word >> 8) & 0xffu, s[h][m / 4]);
        }
#pragma unroll
        for (int j = 0; j < NT; j++) mma_bf16(acc[i][j], a, b[j][2 * m], b[j][2 * m + 1]);
      }
    }
  }
#pragma unroll
  for (int i = 0; i < RT; i++)
#pragma unroll
    for (int j = 0; j < NT; j++)
#pragma unroll
      for (int e = 0; e < 4; e++) red[warp][i * 16 + g + 8 * (e / 2)][j * 8 + 2 * q + (e % 2)] = acc[i][j][e];
  __syncthreads();
  for (int o = threadIdx.x; o < RT * 16 * NT * 8; o += blockDim.x) {
    const int rr = o / (NT * 8), n = o % (NT * 8), r = r0 + rr;
    if (r >= rows || n >= T) continue;
    float v = 0.f;
#pragma unroll
    for (int k = 0; k < kTcSplit; k++) v += red[k][rr][n];
    out[int64_t(n) * ldo + r] = v * global;
  }
}

// stage [plane][n][page_bytes] <-> page pages[j] of each plane (to_stage: from the pages).
__global__ void copy_pages_kernel(char* const* planes, const int32_t* pages, size_t page_bytes, char* stage, int n,
                                  bool to_stage) {
  const int j = blockIdx.x, pl = blockIdx.y;
  uint4* pg = reinterpret_cast<uint4*>(planes[pl] + size_t(pages[j]) * page_bytes);
  uint4* st = reinterpret_cast<uint4*>(stage + (size_t(pl) * n + j) * page_bytes);
  for (size_t i = threadIdx.x; i < page_bytes / 16; i += blockDim.x) {
    if (to_stage)
      st[i] = pg[i];
    else
      pg[i] = st[i];
  }
}

__global__ void softcap_kernel(float* x, int64_t n, float scale) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) x[i] = tanhf(x[i] * scale / M::kSoftcap) * M::kSoftcap;
}

}  // namespace

void dequant_fp4_rows(const Fp4Rows& m, int r0, int n, bf16* out, cudaStream_t s) {
  const int64_t n16 = int64_t(n) * m.K / 16;
  if (n16 == 0) return;
  dequant_rows_kernel<<<unsigned((n16 + 255) / 256), 256, 0, s>>>(m.w + int64_t(r0) * m.K / 2,
                                                                  m.sf + int64_t(r0) * m.K / 16, m.K, n16, out);
  Q27_CUDA(cudaGetLastError());
}

void gemv_fp4_bf16(const Fp4Rows& m, const bf16* x, int T, float* out, int ldo, cudaStream_t s) {
  Q27_CHECK(T >= 1 && T <= kGemvLaneRows && m.K % 32 == 0, "gemv_fp4_bf16: 1..128 rows, K a multiple of 32");
  const dim3 grid(unsigned((m.rows + 7) / 8));
  if (T == 1)
    gemv_fp4_kernel<1><<<grid, 256, 0, s>>>(m.w, m.sf, m.global, m.rows, m.K, x, T, out, ldo);
  else if (T <= 2)
    gemv_fp4_kernel<2><<<grid, 256, 0, s>>>(m.w, m.sf, m.global, m.rows, m.K, x, T, out, ldo);
  else if (T <= 4)
    gemv_fp4_kernel<4><<<grid, 256, 0, s>>>(m.w, m.sf, m.global, m.rows, m.K, x, T, out, ldo);
  else if (T <= 8)
    gemv_fp4_kernel<8><<<grid, 256, 0, s>>>(m.w, m.sf, m.global, m.rows, m.K, x, T, out, ldo);
  else
    gemv_fp4_kernel<16><<<grid, 256, 0, s>>>(m.w, m.sf, m.global, m.rows, m.K, x, T, out, ldo);
  Q27_CUDA(cudaGetLastError());
}

template <int RT, int NT>
static void gemv_tc_launch(const Fp4Rows& m, const bf16* x, int T, float* out, int ldo, cudaStream_t s) {
  const unsigned grid = unsigned((m.rows + RT * 16 - 1) / (RT * 16));
  gemv_tc_kernel<RT, NT><<<grid, 32 * kTcSplit, 0, s>>>(m.w, m.sf, m.global, m.rows, m.K, x, T, out, ldo);
}

void gemv_fp4_tc(const Fp4Rows& m, const bf16* x, int T, float* out, int ldo, cudaStream_t s) {
  Q27_CHECK(T >= 1 && T <= kGemvLaneRows && m.K % 128 == 0, "gemv_fp4_tc: 1..128 rows, K a multiple of 128");
  for (int c0 = 0; c0 < T; c0 += 32) {  // (32 activation rows a launch)
    const int n = min(32, T - c0);
    const bf16* xc = x + int64_t(c0) * m.K;
    float* oc = out + int64_t(c0) * ldo;
    // (more weight rows a warp for more activation rows, where there are blocks enough: the activations are read
    // once for RT row tiles; an output's arithmetic is the same whatever RT)
    const int rt = n <= 8 ? 1 : m.rows >= 340 * 64 ? 4 : m.rows >= 170 * 32 ? 2 : 1;
    if (n <= 8)
      gemv_tc_launch<1, 1>(m, xc, n, oc, ldo, s);
    else if (n <= 16)
      rt >= 4 ? gemv_tc_launch<4, 2>(m, xc, n, oc, ldo, s) : rt == 2 ? gemv_tc_launch<2, 2>(m, xc, n, oc, ldo, s)
              : gemv_tc_launch<1, 2>(m, xc, n, oc, ldo, s);
    else
      rt >= 2 ? gemv_tc_launch<2, 4>(m, xc, n, oc, ldo, s) : gemv_tc_launch<1, 4>(m, xc, n, oc, ldo, s);
  }
  Q27_CUDA(cudaGetLastError());
}

void embed_fp4(const Fp4Rows& table, const int32_t* ids, int T, float* x, cudaStream_t s, bool normed) {
  if (T == 0) return;
  embed_kernel<<<T, kRowThreads, 0, s>>>(table.w, table.sf, table.global, ids, x, normed);
  Q27_CUDA(cudaGetLastError());
}

__global__ void rows_bf16_kernel(const float* x, int D, bf16* out, int64_t ld) {
  const float* r = x + int64_t(blockIdx.x) * D;
  bf16* o = out + int64_t(blockIdx.x) * ld;
  for (int c = threadIdx.x; c < D; c += blockDim.x) o[c] = __float2bfloat16(r[c]);
}

void rows_bf16(const float* x, int T, int D, bf16* out, int64_t ld, cudaStream_t s) {
  if (T == 0) return;
  rows_bf16_kernel<<<T, 256, 0, s>>>(x, D, out, ld);
  Q27_CUDA(cudaGetLastError());
}

void norm_bf16(const float* x, const bf16* w, int T, float eps, bool offset, bf16* out, cudaStream_t s) {
  if (T == 0) return;
  norm_bf16_kernel<<<T, kRowThreads, 0, s>>>(x, w, eps, offset, out);
  Q27_CUDA(cudaGetLastError());
}

void post_norm_add(float* x, const float* y, const bf16* w, int T, cudaStream_t s) {
  if (T == 0) return;
  post_norm_add_kernel<<<T, kRowThreads, 0, s>>>(x, y, w);
  Q27_CUDA(cudaGetLastError());
}

void qk_prep(const float* p, int ldp, int T, const int32_t* pos_dev, bool rope, GKv kv, float* q_out, cudaStream_t s) {
  static bool table = false;
  if (!table) {  // (the RoPE frequencies, in double on the host: pow per thread and head was a third of qk_prep)
    double inv[kD / 2];
    for (int i = 0; i < kD / 2; i++) inv[i] = std::pow(double(M::kRopeTheta), -double(2 * i) / kD);
    Q27_CUDA(cudaMemcpyToSymbol(c_rope_inv, inv, sizeof(inv)));
    table = true;
  }
  if (T == 0) return;
  constexpr int kH = M::kHeads + 2 * M::kKvHeads;
  if (T > 64 && !kv.rlane && !kv.tree)  // (prefill)
    qk_prep_kernel<kH><<<dim3(T, 1), kD, 0, s>>>(p, ldp, pos_dev, rope, kv, q_out);
  else
    launch_pdl(qk_prep_kernel<1>, dim3(T, kH), dim3(kD), 0, s, p, ldp, pos_dev, rope, kv, q_out);
  Q27_CUDA(cudaGetLastError());
}

void attention(const float* q, const float* gate, int ldg, int T, const int32_t* pos_dev, int window, GKv kv, bf16* out,
               cudaStream_t s) {
  if (T == 0) return;
  static bool attr = false;
  if (!attr) {
    Q27_CUDA(cudaFuncSetAttribute(attention_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(kASmem)));
    attr = true;
  }
  const int groups = kv.rlane ? kv.ngroups : (T + kAQ - 1) / kAQ;
  attention_kernel<<<dim3(M::kKvHeads, groups), kAThreads, kASmem, s>>>(q, gate, ldg, T, pos_dev, window, kv, out);
  Q27_CUDA(cudaGetLastError());
}

// The sliding layers' keys and values in INT8 for a chunk's attention (swa_i8_kernel): the pages of the keys it sees.
constexpr size_t kI8PageBytes = size_t(kPageRows) * (kD + kI8Scale);
static int swa_i8_pages(int T) { return (M::kWindow + T) / kPageTokens + 2; }
static size_t i8_partial_bytes(int T) { return round_up(size_t(T) * M::kHeads * kI8Splits * (kD * 2 + 4), size_t(16)); }
size_t prefill_attention_ws_bytes(int T) {
  return std::max(size_t(T) * M::kHeads * 2 * (kD + 2) * 4,
                  i8_partial_bytes(T) + swa_i8_pages(T) * (2 * kI8PageBytes + sizeof(int32_t)));
}

// BF16 K and V rows of the positions key0 .. kend - 1 (from kmin: the ones before it may be gone) -> INT8 pages at dk and
// dv, page i the one of position key0 + i * kPageTokens, and ids[i] = i, a page table for them. Block = (kSwaKeys
// positions, K or V), 16 lanes a row: a lane's 8 values, the row's scale in registers.
constexpr int kSwaKeys = 64 / M::kKvHeads;
__global__ void __launch_bounds__(256) swa_i8_kernel(GKv kv, int key0, int kmin, int kend, char* dk, char* dv, int32_t* ids) {
  const int lane = threadIdx.x % 16;
  const bf16* src = static_cast<const bf16*>(blockIdx.y ? kv.v : kv.k);
  char* dst = blockIdx.y ? dv : dk;
  if (threadIdx.x == 0 && blockIdx.y == 0 && blockIdx.x % (kPageTokens / kSwaKeys) == 0)
    ids[blockIdx.x / (kPageTokens / kSwaKeys)] = blockIdx.x / (kPageTokens / kSwaKeys);
#pragma unroll
  for (int j = 0; j < 4; j++) {
    const int r = j * 16 + threadIdx.x / 16, rel = blockIdx.x * kSwaKeys + r / M::kKvHeads, key = key0 + rel, g = r % M::kKvHeads;
    if (key < kmin || key >= kend) continue;  // (the same for the lanes of a row; a warp's two rows: one position)
    const uint4 w = *reinterpret_cast<const uint4*>(src + kv_slot(kv.pages, key, g) * kD + lane * 8);
    const uint32_t u[4] = {w.x, w.y, w.z, w.w};
    float2 f[4];
    float mx = 0.f;
#pragma unroll
    for (int i = 0; i < 4; i++) {
      f[i] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u[i]));
      mx = fmaxf(mx, fmaxf(fabsf(f[i].x), fabsf(f[i].y)));
    }
#pragma unroll
    for (int o = 1; o < 16; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    const float inv = mx > 0.f ? 127.f / mx : 0.f;
    const int64_t slot = int64_t(rel) * M::kKvHeads + g;
    *reinterpret_cast<uint2*>(dst + i8_row(slot) + lane * 8) =
        make_uint2(pack_i8x4(f[0].x * inv, f[0].y * inv, f[1].x * inv, f[1].y * inv),
                   pack_i8x4(f[2].x * inv, f[2].y * inv, f[3].x * inv, f[3].y * inv));
    if (lane == 0) *reinterpret_cast<float*>(dst + i8_scale(slot)) = mx * (1.f / 127.f);
  }
}

template <int kT>
static void prefill_launch(const float* q, const float* gate, int ldg, int T, int pos0, int window, const GKv& kv,
                           bf16* out, float* ws, cudaStream_t s) {
  static bool attr = false;
  if (!attr) {
    Q27_CUDA(cudaFuncSetAttribute(prefill_attn_kernel<kT>, cudaFuncAttributeMaxDynamicSharedMemorySize, kFSmem<kT>));
    attr = true;
  }
  const int ntiles = (pos0 % kFQ + T + kFQ - 1) / kFQ;
  const dim3 grid = kT == 7 ? dim3(M::kHeads / kFH, kI8Splits * ntiles) : dim3(2 * ntiles, M::kHeads / kFH);
  prefill_attn_kernel<kT><<<grid, kFWarps * 32, kFSmem<kT>, s>>>(q, gate, ldg, T, pos0, window, kv, out, ws);
}

static KvType swa_type_ = KvType::INT8;
void set_prefill_swa(KvType t) { swa_type_ = t; }

void prefill_attention(const float* q, const float* gate, int ldg, int T, int pos0, int window, GKv kv, bf16* out,
                       float* ws, cudaStream_t s, bool fp8_mma) {
  if (T == 0) return;
  if (kv.ktype == KvType::BF16 && window > 0 && swa_type_ == KvType::INT8) {  // (converted once for all the chunk's CTAs)
    Q27_CHECK(window <= M::kWindow, "prefill_attention: window");
    const int kmin = std::max(0, pos0 - window + 1), base = kmin / kPageTokens, key0 = base * kPageTokens, kend = pos0 + T;
    const int np = swa_i8_pages(T);
    char* dk = reinterpret_cast<char*>(ws) + i8_partial_bytes(T);
    char* dv = dk + np * kI8PageBytes;
    int32_t* ids = reinterpret_cast<int32_t*>(dv + np * kI8PageBytes);
    swa_i8_kernel<<<dim3((kend - key0 + kSwaKeys - 1) / kSwaKeys, 2), 256, 0, s>>>(kv, key0, kmin, kend, dk, dv, ids);
    kv.k = dk, kv.v = dv, kv.ktype = kv.vtype = KvType::INT8;
    kv.pages = ids - base;  // (read at position / kPageTokens >= base)
  }
  auto launch = [&](auto t) { prefill_launch<decltype(t)::value>(q, gate, ldg, T, pos0, window, kv, out, ws, s); };
  if (kv.ktype == KvType::INT8)
    launch(std::integral_constant<int, 7>());
  else if (kv.ktype == KvType::BF16)
    fp8_mma && swa_type_ != KvType::BF16 ? launch(std::integral_constant<int, 4>()) : launch(std::integral_constant<int, 0>());
  else if (kv.ktype == KvType::NVFP4)
    launch(std::integral_constant<int, 2>());
  else if (kv.vtype == KvType::NVFP4)
    fp8_mma ? launch(std::integral_constant<int, 5>()) : launch(std::integral_constant<int, 6>());
  else
    fp8_mma ? launch(std::integral_constant<int, 3>()) : launch(std::integral_constant<int, 1>());
  const int last = ((pos0 + T - 1) | (kFQ - 1)) + 1;  // (the last tile splits: the combine has rows)
  const dim3 grid(T, M::kHeads / 8);
  if (kv.ktype == KvType::INT8) {
    if (i8_splits(last, window) > 1) prefill_combine_kernel<true><<<grid, 256, 0, s>>>(gate, ldg, T, pos0, window, ws, out);
  } else if (pf_splits(last, window) > 1) {
    prefill_combine_kernel<false><<<grid, 256, 0, s>>>(gate, ldg, T, pos0, window, ws, out);
  }
  Q27_CUDA(cudaGetLastError());
}

namespace {
bool dec_tc_ = true;  // (GLIMMER_DEC_TC=0: the decode attention on CUDA cores)
}
void set_dec_tc(bool on) { dec_tc_ = on; }
bool dec_tc() { return dec_tc_; }

size_t attention_dec_ws_bytes() { return size_t(kDecPassRows) * M::kHeads * kDecSplits * kDPart * 4; }

void attention_dec(const float* q, const float* gate, int ldg, int T, const int32_t* pos_dev, int window, GKv kv,
                   const int32_t* lgroup_host, bf16* out, float* ws, cudaStream_t s) {
  if (T == 0) return;
  static bool attr = false;
  if (!attr) {
    Q27_CUDA(cudaFuncSetAttribute(attention_dec_kernel<kAQ>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  int(dec_smem<kAQ>())));
    Q27_CUDA(cudaFuncSetAttribute(attention_dec_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  int(dec_smem<1>())));
    attr = true;
  }
  const bool i8 = kv.ktype == KvType::INT8;
  auto tc = [&](int ngroups, int splits, int g0, int prow0) {
    const dim3 grid(M::kKvHeads, ngroups, splits);
    if (i8)
      attention_dec_tc_kernel<kAQ, true><<<grid, kAQ * 32, kDecI8Smem, s>>>(q, T, pos_dev, window, kv, g0, prow0, ws);
    else
      attention_dec_tc_kernel<kAQ, false><<<grid, kAQ * 32, kDecTcSmem, s>>>(q, T, pos_dev, window, kv, g0, prow0, ws);
  };
  // Tensor cores: groups of kAQ rows (a single row: a CTA of kAQ warps, the others only staging keys; 1 or 16 rows a
  // CTA were slower). CUDA cores: one row a CTA for several rows of one sequence (no padding rows, a tree's rows
  // without their passes of each other's tree keys: the same partials), one row with 256 threads staging its keys.
  // A batched step: the groups of kAQ rows its upload names.
  const int gq = dec_tc_ || kv.rlane || T == 1 ? kAQ : 1;
  // A sliding layer's keys fill window / 64 splits at most (64 keys a split up to 64 x 64 keys): the splits past them
  // are always empty, so they are not launched (the same partials, bit for bit).
  const int splits = window > 0 ? std::min(kDecSplits, (window + 63) / 64) : kDecSplits;
  // Passes of whole groups, kDecPassRows rows at most (the groups of a batched step: lgroup_host).
  const int groups = kv.rlane ? kv.ngroups : (T + gq - 1) / gq;
  auto first = [&](int gi) { return gi >= groups ? T : kv.rlane ? lgroup_host[gi] : gi * gq; };
  if (kv.pass_groups) {  // (the groups of each pass from the device, the lanes' rows being split there)
    Q27_CHECK(dec_tc_ && kv.rlane, "attention_dec: groups split on the device run on tensor cores");
    for (int r0 = 0, p = 0; r0 < T; r0 += kDecPassRows, p++) {
      tc(kv.pass_groups, splits, p * kv.pass_groups, r0);
      Q27_CUDA(cudaGetLastError());
      attention_combine_kernel<<<std::min(kDecPassRows, T - r0) * M::kHeads, kD, 0, s>>>(ws, gate, ldg, r0, splits, out);
      Q27_CUDA(cudaGetLastError());
    }
    return;
  }
  for (int g0 = 0; g0 < groups;) {
    int g1 = g0 + 1;
    while (g1 < groups && first(g1 + 1) - first(g0) <= kDecPassRows) g1++;
    const int prow0 = first(g0), rows = first(g1) - prow0;
    if (dec_tc_)
      tc(g1 - g0, splits, g0, prow0);
    else if (gq == 1)
      attention_dec_kernel<1><<<dim3(M::kKvHeads, g1 - g0, splits), M::kGqa * 4, dec_smem<1>(), s>>>(q, T, pos_dev,
                                                                                                window, kv, g0, prow0, ws);
    else
      attention_dec_kernel<kAQ><<<dim3(M::kKvHeads, g1 - g0, splits), kAQ * M::kGqa * 4, dec_smem<kAQ>(), s>>>(
          q, T, pos_dev, window, kv, g0, prow0, ws);
    Q27_CUDA(cudaGetLastError());
    attention_combine_kernel<<<rows * M::kHeads, kD, 0, s>>>(ws, gate, ldg, prow0, splits, out);
    Q27_CUDA(cudaGetLastError());
    g0 = g1;
  }
}

// CTA (layer, K or V, lane).
__global__ void tree_compact_kernel(KvPlanes kv, int lane_stride, const TreeKept* kept) {
  const int l = blockIdx.x, z = blockIdx.z;
  const KvType type = KvType(blockIdx.y ? kv.vtype[l] : kv.ktype[l]);
  char* base = static_cast<char*>(blockIdx.y ? kv.v[l] : kv.k[l]);
  const int32_t* pages = kv.pages[l] + int64_t(z) * lane_stride;
  const bool i8 = type == KvType::INT8;  // (a cell: its codes, then its scales further on in the page)
  const int cell = (i8 ? M::kHeadDim : kv_row_bytes(type)) * M::kKvHeads;
  const int words = (cell + (i8 ? kI8Scale * M::kKvHeads : 0)) / 4;
  auto at = [&](int pos, int w) {
    if (!i8)
      return reinterpret_cast<uint32_t*>(
                 base + (int64_t(pages[pos / kPageTokens]) * kPageTokens + pos % kPageTokens) * cell) + w;
    const int64_t slot = kv_slot(pages, pos, 0);
    return reinterpret_cast<uint32_t*>(base + (w < cell / 4 ? i8_row(slot) + 4 * w : i8_scale(slot) + 4 * w - cell));
  };
  pdl_trigger();
  pdl_wait();
  kept += z;
  const int m = kept->m, pos0 = kept->pos0;
  for (int k = 1; k < m; k++) {
    const int from = kept->path[k];
    if (from == k) continue;
    for (int w = threadIdx.x; w < words; w += blockDim.x) *at(pos0 + k, w) = *at(pos0 + from, w);
  }
}

void tree_compact(const KvPlanes& kv, const TreeKept* kept, cudaStream_t s, int lanes, int lane_stride) {
  launch_pdl(tree_compact_kernel, dim3(M::kLayers, 2, lanes), dim3(128), 0, s, kv, lane_stride, kept);
  Q27_CUDA(cudaGetLastError());
}

// The kept path: from the root through the child whose token is its parent's draw. T: the tree's rows (its first nodes),
// their draws tok; pos0: the root's position. Returns the kept rows.
__device__ int accept_path(const SpecTree* tree, const int32_t* tok, int T, int pos0, TreeKept* kept, int32_t* map,
                           int32_t* anchor, TreeResult* host) {
  const int n = min(int(tree->n), T);
  volatile TreeResult* h = host;
  int cur = 0, m = 1, deep = 0, last = tok[0];
  kept->path[0] = 0, h->out[0] = last;
  for (int c = 1; c < n; c++) {  // (a child comes after its parent)
    const int d = tree->depth[c];
    deep = max(deep, d);
    if (d == m && tree->path[c][m - 1] == cur && tree->tok[c] == last) {
      cur = c, last = tok[c];
      kept->path[m] = c, h->out[m] = last, m++;
    }
  }
  for (int k = m; k < kSpecDepth; k++) kept->path[k] = 0;
  if (map)
    for (int k = 0; k < kLaneSlot; k++) map[k] = kept->path[k];
  kept->m = m, kept->pos0 = pos0, *anchor = last;
  h->m = m, h->deep = deep, h->rows = T;
  __threadfence_system();
  h->seq = h->seq + 1;
  return m;
}

__global__ void tree_accept_kernel(const SpecTree* tree, const int32_t* tok, int T, int32_t* pos, TreeKept* kept,
                                   int32_t* block, TreeResult* host) {
  pdl_trigger();
  pdl_wait();
  const int pos0 = *pos - T;
  *pos = pos0 + accept_path(tree, tok, T, pos0, kept, nullptr, block, host);
}

void tree_accept(const SpecTree* tree, const int32_t* tok, int T, int32_t* pos, TreeKept* kept, int32_t* block,
                 TreeResult* host, cudaStream_t s) {
  launch_pdl(tree_accept_kernel, dim3(1), dim3(1), 0, s, tree, tok, T, pos, kept, block, host);
  Q27_CUDA(cudaGetLastError());
}

// CTA per lane.
__global__ void lanes_accept_kernel(const SpecTree* trees, const int32_t* tok, LaneSplit x, TreeKept* kept, int32_t* map,
                                    int32_t* n_kept, int32_t* blocks, TreeResult* host) {
  pdl_trigger();
  pdl_wait();
  const int z = blockIdx.x, r0 = x.lfirst[z], pos0 = x.pos[z];
  const int m = accept_path(trees + z, tok + r0, x.lfirst[z + 1] - r0, pos0, kept + z, map + kLaneSlot * z,
                            blocks + kSpecBlock * z, host + z);
  x.next[z] = pos0 + m, n_kept[z] = m;
}

void lanes_accept(const SpecTree* trees, const int32_t* tok, int n, const LaneSplit& x, TreeKept* kept, int32_t* map,
                  int32_t* n_kept, int32_t* blocks, TreeResult* host, cudaStream_t s) {
  launch_pdl(lanes_accept_kernel, dim3(n), dim3(1), 0, s, trees, tok, x, kept, map, n_kept, blocks, host);
  Q27_CUDA(cudaGetLastError());
}

__global__ void lanes_share_kernel(const SpecTree* trees, int n, int R, int pass_groups, LaneSplit x) {
  __shared__ float lp[kMaxLanes][kShareNodes];
  __shared__ int kept[kMaxLanes], first[kMaxLanes + 1];
  const int z = threadIdx.x / kShareNodes, i = threadIdx.x % kShareNodes;
  pdl_trigger();
  pdl_wait();
  const SpecTree* tr = trees + z;
  const bool node = z < n && i < tr->n;
  const float v = node ? tr->q[i][0] : -INFINITY;
  lp[z][i] = v;
  if (i == 0) kept[z] = 0;
  __syncthreads();
  // A node is in when fewer than R come before it: every lane's anchor, then by path probability. A tree's nodes were
  // added in that order, so each lane gets its first ones.
  int before = 0;
  for (int a = 0; a < n; a++)
    for (int b = 0; b < kShareNodes; b++) {
      const float w = lp[a][b];
      const bool root = b == 0, me = i == 0;
      before += root != me ? root : w > v || (w == v && (b < i || (b == i && a < z)));
    }
  const bool in = node && before < R;
  if (in) atomicAdd(&kept[z], 1);
  __syncthreads();
  if (threadIdx.x == 0) {
    int f = 0;
    for (int a = 0; a < kMaxLanes; a++) {
      first[a] = x.lfirst[a] = f;
      f += a < n ? kept[a] : 0;
    }
    first[kMaxLanes] = x.lfirst[kMaxLanes] = f;
    LaneRows lr;
    lr.n = n;
    for (int a = 0; a <= kMaxLanes; a++) lr.row0[a] = uint8_t(first[a]);
    *x.lr = lr;
    for (int p = 0; p * kDecPassRows < R; p++) {  // the attention's groups: up to kAQ rows of one lane, in one pass
      int g = 0;
      for (int a = 0; a < n; a++) {
        const int lo = max(first[a], p * kDecPassRows), hi = min(first[a + 1], (p + 1) * kDecPassRows);
        for (int r = lo; r < hi; r += kAQ) x.lgroup[p * pass_groups + g++] = r;
      }
      for (; g < pass_groups; g++) x.lgroup[p * pass_groups + g] = -1;
    }
  }
  __syncthreads();
  if (z < n && i == 0) x.pos[z] = x.next[z];
  if (in) {
    const int row = first[z] + i;
    x.rlane[row] = z, x.ids[row] = tr->tok[i];
    x.keys[row] = sample_key(x.seed[z], int64_t(x.next[z]) + 1 + tr->depth[i]);
  }
}

void lanes_share(const SpecTree* trees, int n, int R, int pass_groups, const LaneSplit& x, cudaStream_t s) {
  Q27_CHECK(n >= 1 && n <= kMaxLanes && R >= n && R <= n * kShareNodes && R <= kGemvLaneRows, "lanes_share: out of range");
  launch_pdl(lanes_share_kernel, dim3(1), dim3(kMaxLanes * kShareNodes), 0, s, trees, n, R, pass_groups, x);
  Q27_CUDA(cudaGetLastError());
}

int lane_pass_groups(int n, int R) { return (std::min(R, kDecPassRows) + (kAQ - 1) * n) / kAQ; }

__global__ void set_int_kernel(int32_t* p, int v) { *p = v; }

void set_int(int32_t* p, int v, cudaStream_t s) {
  set_int_kernel<<<1, 1, 0, s>>>(p, v);
  Q27_CUDA(cudaGetLastError());
}

__global__ void tree_keys_kernel(const SpecTree* tree, const uint64_t* seed, const int32_t* pos, int T, uint64_t* keys) {
  const int r = threadIdx.x;
  const uint64_t sd = *seed;
  const int p = *pos;
  __syncthreads();  // (seed may be keys' last slot)
  if (r < T) keys[r] = sample_key(sd, int64_t(p) + 1 + tree->depth[r]);
}

void tree_keys(const SpecTree* tree, const uint64_t* seed, const int32_t* pos, int T, uint64_t* keys, cudaStream_t s) {
  tree_keys_kernel<<<1, 32, 0, s>>>(tree, seed, pos, T, keys);
  Q27_CUDA(cudaGetLastError());
}

void post_add_norm_bf16(float* x, const float* y, const bf16* wp, const bf16* wn, int T, float eps, bool offset, bf16* out,
                        cudaStream_t s) {
  if (T == 0) return;
  launch_pdl(post_add_norm_kernel<kToBf16>, dim3(T), dim3(kRowThreads), 0, s, x, y, wp, wn, eps, offset, 0.f, out,
             nullptr, nullptr);
  Q27_CUDA(cudaGetLastError());
}

void post_add_norm_quant(float* x, const float* y, const bf16* wp, const bf16* wn, int T, float input_scale, uint8_t* q,
                         uint8_t* sf, cudaStream_t s) {
  if (T == 0) return;
  launch_pdl(post_add_norm_kernel<kToFp4>, dim3(T), dim3(kRowThreads), 0, s, x, y, wp, wn, M::kEps, true, input_scale, nullptr, q, sf);
  Q27_CUDA(cudaGetLastError());
}

void post_add_norm_q8(float* x, const float* y, const bf16* wp, const bf16* wn, int T, float eps, int8_t* q, float2* ds,
                      cudaStream_t s) {
  if (T == 0) return;
  post_add_norm_kernel<kToQ8><<<T, kRowThreads, 0, s>>>(x, y, wp, wn, eps, true, 1.f, nullptr,
                                                        reinterpret_cast<uint8_t*>(q), reinterpret_cast<uint8_t*>(ds));
  Q27_CUDA(cudaGetLastError());
}

void norm_q8(const float* x, const bf16* w, int T, float eps, bool offset, int8_t* q, float2* ds, cudaStream_t s) {
  if (T == 0) return;
  norm_q8_kernel<<<T, kRowThreads, 0, s>>>(x, w, eps, offset, q, ds);
  Q27_CUDA(cudaGetLastError());
}

void quant_q8_bf16(const bf16* x, int T, int D, int8_t* q, float2* ds, cudaStream_t s) {
  Q27_CHECK(D % 512 == 0 && D <= 16384, "quant_q8_bf16: rows of whole warps of 16 values a thread");
  if (T == 0) return;
  quant_q8_bf16_kernel<<<T, D / 16, 0, s>>>(x, D, q, ds);
  Q27_CUDA(cudaGetLastError());
}

void embed_gg(GgType type, const uint8_t* table, int64_t row_bytes, const int32_t* ids, int T, uint8_t* raw, bf16* dec,
              float* x, cudaStream_t s, bool normed) {
  if (T == 0) return;
  gather_rows_kernel<<<T, 256, 0, s>>>(reinterpret_cast<const uint32_t*>(table), int(row_bytes / 4), ids,
                                       reinterpret_cast<uint32_t*>(raw));
  gg_dequant(type, raw, T, M::kHidden, row_bytes, dec, s);
  embed_rows_kernel<<<T, kRowThreads, 0, s>>>(dec, x, normed);
  Q27_CUDA(cudaGetLastError());
}

void norm_quant_fp4(const float* x, const bf16* w, int T, float input_scale, uint8_t* q, uint8_t* sf, cudaStream_t s) {
  if (T == 0) return;
  norm_quant_kernel<<<T, kRowThreads, 0, s>>>(x, w, input_scale, q, sf);
  Q27_CUDA(cudaGetLastError());
}

template <class G>
void silu_quant_fp4(const G* gu, int T, float ag, float au, float input_scale, uint8_t* q, uint8_t* sf, cudaStream_t s) {
  if (T == 0) return;
  silu_quant_kernel<G><<<dim3((M::kInter / 16 + 127) / 128, T), 128, 0, s>>>(gu, T, ag, au, input_scale, q, sf);
  Q27_CUDA(cudaGetLastError());
}
template void silu_quant_fp4<float>(const float*, int, float, float, float, uint8_t*, uint8_t*, cudaStream_t);
template void silu_quant_fp4<bf16>(const bf16*, int, float, float, float, uint8_t*, uint8_t*, cudaStream_t);

void copy_pages(char* const* planes, int nplanes, const int32_t* pages, int n, size_t page_bytes, char* stage,
                bool to_stage, cudaStream_t s) {
  if (n == 0) return;
  copy_pages_kernel<<<dim3(n, nplanes), 256, 0, s>>>(planes, pages, page_bytes, stage, n, to_stage);
  Q27_CUDA(cudaGetLastError());
}

void softcap(float* logits, int64_t n, float scale, cudaStream_t s) {
  if (n == 0) return;
  softcap_kernel<<<unsigned((n + 255) / 256), 256, 0, s>>>(logits, n, scale);
  Q27_CUDA(cudaGetLastError());
}

}  // namespace glimmer
}  // namespace q27
