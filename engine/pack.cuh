// Repacking of checkpoint tensors on the GPU into the fragment layouts of the tensor cores, and BF16 -> FP8 / NVFP4 for the tensors that the
// checkpoint stores in BF16: output head, shared experts and the experts of the draft layer.
#pragma once
#include "formats.cuh"

DV size_t w8_byte(int r, int k, int KB) {
  const int rr = r & 15, kk = k & 31;
  return ((size_t)(r >> 5) * KB + (k >> 5)) * 1024 + ((r >> 4) & 1) * 512 + ((rr & 7) * 4 + ((kk & 15) >> 2)) * 16 + ((kk >> 4) * 2 + (rr >> 3)) * 4 +
         (kk & 3);
}
// byte holding values k,k+1 (k even) of row/column r; role 0: A (rows), role 1: B (columns)
DV size_t w4_byte(int role, int r, int k, int KB) {
  const int g = (r >> 3) & 1, kk = k & 63;
  return ((size_t)(r >> 5) * KB + (k >> 6)) * 1152 + ((r >> 4) & 1) * 512 + ((r & 7) * 4 + ((kk & 31) >> 3)) * 16 +
         (role ? g * 2 + (kk >> 5) : (kk >> 5) * 2 + g) * 4 + ((kk & 7) >> 1);
}
DV size_t w4_scale(int role, int r, int b, int KB) {
  const int lane = role ? (r & 7) * 4 + ((r & 31) >> 3) : (r & 7) * 4 + ((r >> 4) & 1) * 2 + ((r >> 3) & 1);
  return ((size_t)(r >> 5) * KB + (b >> 2)) * 1152 + 1024 + lane * 4 + (b & 3);
}
#define FORALL(i, n) for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < (n); i += (size_t)gridDim.x * blockDim.x)
__global__ void k_pack4(const uint8_t* src, const uint8_t* sc, int R, int K, uint8_t* dst, int KB, int role) {
  const int B = K / 2, S = K / 16;
  FORALL(i, (size_t)R * B) {
    int r = i / B, k = (i % B) * 2;
    dst[w4_byte(role, r, k, KB)] = src[i];
    if (!(k & 15)) dst[w4_scale(role, r, k >> 4, KB)] = sc[(size_t)r * S + (k >> 4)];
  }
}
__global__ void k_absmax(const bf16* s, int R, int K, float* out) {  // per row
  FORALL(r, (size_t)R) {
    float m = 0;
    for (int k = 0; k < K; k++) m = fmaxf(m, fabsf(bf2f(s[r * K + k])));
    out[r] = fmaxf(m, 1e-12f);
  }
}
__global__ void k_q8(const bf16* s, const float* mx, int R, int K, uint8_t* dst, float* sw, int row0, int KB) {
  FORALL(i, (size_t)R * K) {
    int r = i / K, k = i % K;
    dst[w8_byte(row0 + r, k, KB)] = fp8x1(bf2f(s[i]) * (448.f / mx[r]));
    if (!k) sw[row0 + r] = mx[r] / 448.f;
  }
}
__global__ void k_q4(const bf16* s, int R, int K, float gs, uint8_t* dst, int KB, int role) {
  const int S = K / 16;
  FORALL(i, (size_t)R * S) {
    int r = i / S, b = i % S;
    const bf16* p = s + (size_t)r * K + b * 16;
    float m = 0;
    for (int j = 0; j < 16; j++) m = fmaxf(m, fabsf(bf2f(p[j])));
    uint32_t c = fp8x1(m / 6.f * gs);
    if (!c) c = 1;
    const float iv = gs / fp8x2_to_f((uint16_t)c).x;
    dst[w4_scale(role, r, b, KB)] = (uint8_t)c;
    for (int j = 0; j < 16; j += 2) dst[w4_byte(role, r, b * 16 + j, KB)] = (uint8_t)fp4x2(bf2f(p[j]) * iv, bf2f(p[j + 1]) * iv);
  }
}
