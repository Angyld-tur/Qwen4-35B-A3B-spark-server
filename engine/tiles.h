// Host side: rounds BF16 matrices to int8 or to the 4-bit code book and groups the rows into the tiles of dense.cuh.
#pragma once
#include <omp.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include "dense.cuh"

inline float g_f16(uint16_t h) {
  const uint32_t s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023;
  uint32_t u;
  if (e == 31) u = 0x7f800000u | m << 13;
  else if (e) u = (e + 112) << 23 | m << 13;
  else {
    const float f = m * (1.f / 16777216);
    return s ? -f : f;
  }
  u |= s << 31;
  float f;
  memcpy(&f, &u, 4);
  return f;
}
inline float g_bf16(uint16_t h) {
  const uint32_t u = (uint32_t)h << 16;
  float f;
  memcpy(&f, &u, 4);
  return f;
}
// the 16 levels of the code book, the table of the IQ4_NL format in llama.cpp / ggml
static const int8_t g_nl4[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
inline uint16_t h_f16(float x) {  // round to nearest even
  uint32_t u;
  memcpy(&u, &x, 4);
  const uint32_t s = u >> 16 & 0x8000;
  u &= 0x7fffffff;
  if (u >= 0x477ff000) return (uint16_t)(s | 0x7bff);
  if (u < 0x33000001) return (uint16_t)s;
  if (u < 0x38800000) {
    const int e = 126 - (int)(u >> 23);
    const uint32_t m = (u & 0x7fffff) | 0x800000, r = m >> e, rem = m & ((1u << e) - 1), h = 1u << (e - 1);
    return (uint16_t)(s | (r + (rem > h || (rem == h && (r & 1)))));
  }
  const uint32_t r = (u - 0x38000000) >> 13, rem = u & 0x1fff;
  return (uint16_t)(s | (r + (rem > 0x1000 || (rem == 0x1000 && (r & 1)))));
}
inline void or_nib(uint8_t* p, int i, int v) { p[i >> 1] |= (uint8_t)(v << (4 * (i & 1))); }

// One tile of T_NL4 from 32 consecutive rows as quant_nl4 writes them (18 bytes per 32 values: scale, then the codes k and k + 16 of a byte).
inline void pack_tile_nl4(const uint8_t* src, int K, uint8_t* out) {
  const size_t ch = tile_bytes(T_NL4, 128), rb = K / 32 * 18;
  memset(out, 0, ch * (K / 128));
  for (int c0 = 0; c0 < K / 128; c0++, out += ch)
    for (int n = 0; n < 32; n++) {
      const int g = n & 7, q = n >> 3;
      for (int kb = 0; kb < 4; kb++) {
        const uint8_t* p = src + n * rb + (c0 * 4 + kb) * 18;
        memcpy(out + 2048 + g * 32 + (kb * 4 + q) * 2, p, 2);
        for (int k = 0; k < 32; k++) {
          const uint8_t x = p[2 + (k & 15)];
          or_nib(out + kb * 512 + (4 * g + (k >> 3)) * 16 + q * 4, k & 7, k < 16 ? x & 15 : x >> 4);
        }
      }
    }
}
// One tile of float rows (null: zeros) rounded to int8 with one scale per row and block of 128 (T_I8) or 64 (T_I8S) columns.
inline void pack_tile_i8(int fmt, const float* const* rows, int K, uint8_t* out) {
  const int cols = fmt_cols(fmt);
  const size_t ch = tile_bytes(fmt, cols);
  memset(out, 0, ch * (K / cols));
  for (int n = 0; n < 32; n++)
    if (rows[n])
      for (int c0 = 0; c0 < K / cols; c0++) {
        const float* x = rows[n] + c0 * cols;
        uint8_t* o = out + c0 * ch;
        const int g = n & 7, q = n >> 3;
        float m = 0;
        for (int i = 0; i < cols; i++) m = std::max(m, fabsf(x[i]));
        const float s = m / 127, r = m > 0 ? 127 / m : 0;
        memcpy(o + 32 * cols + g * 16 + q * 4, &s, 4);
        for (int k = 0; k < cols; k++)
          o[((k >> 5) * 2 + (q >> 1)) * 512 + (4 * g + (k >> 3 & 3)) * 16 + (q & 1) * 8 + (k & 7)] = (uint8_t)(int8_t)lrintf(x[k] * r);
      }
}
// One row in the 4-bit code book, one scale per 32 values. The scale is refined by least squares from several starting points.
inline void quant_nl4(const float* x, int n, uint8_t* o) {
  for (int b = 0; b < n / 32; b++, x += 32, o += 18) {
    float m = 0;
    int mi = 0;
    for (int i = 0; i < 32; i++)
      if (fabsf(x[i]) > m) m = fabsf(x[i]), mi = i;
    float best = 1e30f, bs = 0;
    if (m > 0)
      for (int t = -6; t <= 6; t++) {
        float s = (x[mi] < 0 ? m : -m) / 127 * (1 + 0.03f * t);
        for (int it = 0; it < 2; it++) {
          double xq = 0, qq = 0, e = 0;
          for (int i = 0; i < 32; i++) {
            const float v = x[i] / s;
            int k = 0;
            while (k < 15 && v > 0.5f * (g_nl4[k] + g_nl4[k + 1])) k++;
            xq += x[i] * g_nl4[k];
            qq += g_nl4[k] * g_nl4[k];
            e += (x[i] - s * g_nl4[k]) * (x[i] - s * g_nl4[k]);
          }
          if (e < best) best = (float)e, bs = s;
          if (qq > 0 && xq != 0) s = (float)(xq / qq);
        }
      }
    const uint16_t h = h_f16(bs);
    bs = g_f16(h);
    memcpy(o, &h, 2);
    memset(o + 2, 0, 16);
    for (int i = 0; i < 32; i++) {
      const float v = bs != 0 ? x[i] / bs : 0;
      int k = 0;
      while (k < 15 && v > 0.5f * (g_nl4[k] + g_nl4[k + 1])) k++;
      o[2 + (i & 15)] |= (uint8_t)(k << (i < 16 ? 0 : 4));
    }
  }
}
