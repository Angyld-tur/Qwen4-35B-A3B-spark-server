// Sizes of the model, number formats and packed layouts.
//
// W8  (FP8 weights, N outputs x K inputs):  [N/32][K/32][2 frags of 16 rows][32 lanes][16 B]
// X8  (FP8 activations, M tokens x K):      [M/32][K/32][2 halves of 16 tokens][32 lanes][16 B]
// W4  (NVFP4 weights):                      [N/32][K/64]{ [2 frags][32 lanes][16 B], [32 lanes][4 B scales] }  = 1152 B
// All of them are the exact register fragments of the m16n8k32 / m16n8k64 tensor-core instructions, so a warp
// loads them with coalesced 16-byte loads and no permutation.
#pragma once
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include "mma.h"

#define CK(x)                                                                            \
  do {                                                                                   \
    cudaError_t e_ = (x);                                                                \
    if (e_) {                                                                            \
      fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
      abort();                                                                           \
    }                                                                                    \
  } while (0)
typedef uint16_t bf16, f16;
#define HD __host__ __device__ __forceinline__
#define DV __device__ __forceinline__

DV float bf2f(bf16 v) { return __uint_as_float((uint32_t)v << 16); }

DV uint32_t fp8x4(float a, float b, float c, float d) {
  uint32_t l = __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
  uint32_t h = __nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3);
  return l | (h << 16);
}
DV uint8_t fp8x1(float a) { return (uint8_t)__nv_cvt_float2_to_fp8x2(make_float2(a, 0.f), __NV_SATFINITE, __NV_E4M3); }
DV float half2f(uint16_t h) {
  __half_raw r;
  r.x = h;
  return __half2float(*(__half*)&r);
}
DV float2 fp8x2_to_f(uint16_t v) {
  uint32_t h;
  asm("{cvt.rn.f16x2.e4m3x2 %0, %1;}" : "=r"(h) : "h"(v));
  return make_float2(half2f((uint16_t)h), half2f((uint16_t)(h >> 16)));
}
DV float f16f(f16 v) { return half2f(v); }
DV f16 ff16(float x) {
  __half h = __float2half_rn(fminf(fmaxf(x, -65504.f), 65504.f));
  return *(f16*)&h;
}
DV float4 f16x4(const f16* p) {
  const uint2 v = *(const uint2*)p;
  return make_float4(half2f((uint16_t)v.x), half2f((uint16_t)(v.x >> 16)), half2f((uint16_t)v.y), half2f((uint16_t)(v.y >> 16)));
}
DV void put_f16x4(f16* p, float a, float b, float c, float d) {
  *(uint2*)p = make_uint2(ff16(a) | (uint32_t)ff16(b) << 16, ff16(c) | (uint32_t)ff16(d) << 16);
}
DV uint32_t fp4x2(float a, float b) { return __nv_cvt_float2_to_fp4x2(make_float2(a, b), __NV_E2M1, cudaRoundNearest) & 0xffu; }
DV float silu(float x) { return x / (1.f + expf(-x)); }
DV float sigmoidf(float x) { return 1.f / (1.f + expf(-x)); }
template <class T>
DV T warp_max(T v) {
  for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}
DV float warp_sum(float v) {
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
// 4-way atomic add of consecutive floats (16-byte aligned), sm_90+
DV void red_add4(float* p, float4 v) {
  asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1,%2,%3,%4};" ::"l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}
// eight half-precision accumulators in one atomic
DV void red_add8h(void* p, uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
  asm volatile("red.relaxed.gpu.global.add.noftz.v4.f16x2 [%0], {%1,%2,%3,%4};" ::"l"(p), "r"(a), "r"(b), "r"(c), "r"(d) : "memory");
}
DV uint32_t f2h2(float lo, float hi) {
  __half2 h = __floats2half2_rn(lo, hi);
  return *(uint32_t*)&h;
}

// Sizes of Qwen4-35B-A3B. D_MIX: rank of the matrices that mix the residual streams (four inject outputs follow), Q_PER_KV: query heads per
// key/value head. The rest counts blocks: H_BLOCKS and W_BLOCKS of 128 values in a row and in a wide row (four streams), MIX_BLOCKS of 64 in the
// mixing rank, H_TILES tiles of 32 in a row.
enum { D_MODEL = 2048, D_WIDE = 4 * D_MODEL, D_EXPERT = 512, N_EXPERT = 256, D_MIX = 256, Q_PER_KV = 8 };
enum { H_BLOCKS = D_MODEL / 128, W_BLOCKS = D_WIDE / 128, MIX_BLOCKS = D_MIX / 64, H_TILES = D_MODEL / 32 };
HD int div_up(int a, int b) { return (a + b - 1) / b; }
