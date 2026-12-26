// Dense matrix products on int8 activations, with weights in int8 or in a 4-bit code book.
//
// Activations: Q[row][K] int8 in natural order with one scale per block of 128 values, sQ[row][K / 128] (64 for the mixing matrices). A product
// always adds the same K ranges ("parts") in the same order, so a result does not depend on the batch.
//
// Weights are grouped so that a lane loads whole 16-byte words. One warp owns a tile of 32 output rows and walks along K. In every step of
// 32 columns ("kb") lane 4 g + c holds the eight consecutive values 32 kb + 8 c .. + 7 of the rows g, g + 8 (fragment 0), g + 16, g + 24
// (fragment 1); activations use the same column order, so the sum over K is the plain one. The tensor cores add up exact 32-bit integers;
// scales are applied outside.
#pragma once
#include "formats.cuh"

DV int s8r(float x) {
  int i;
  asm("cvt.rni.s32.f32 %0, %1;" : "=r"(i) : "f"(x));
  return i;
}
DV uint32_t s8x4(float a, float b, float c, float d) { return (s8r(a) & 255) | (s8r(b) & 255) << 8 | (s8r(c) & 255) << 16 | (uint32_t)s8r(d) << 24; }
// one warp rounds 128 values (v: four per lane, in order) to int8 and returns their scale
DV float quant128(uint8_t* Q, const float (&v)[4]) {
  const float m = warp_max(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])))), q = m > 1e-30f ? 127.f / m : 0.f;
  ((uint32_t*)Q)[threadIdx.x & 31] = s8x4(v[0] * q, v[1] * q, v[2] * q, v[3] * q);
  return m * (1.f / 127);
}

// ---- weight formats ----
// T_I8: int8 with one scale per row and 128 columns. T_I8S: the same for 64 columns, used for the narrow mixing matrices. T_NL4: indices into
// a table of 16 levels with one f16 scale per row and 32 columns.
enum { T_NL4, T_I8, T_I8S };
DV float u4h(const uint4& v, int i) { return half2f((uint16_t)((&v.x)[i >> 1] >> (16 * (i & 1)))); }
DV uint32_t nl4(uint32_t c) {
  const uint32_t i = c & 0x7777u, m = __byte_perm(0x0000ff00u, 0, c >> 3 & 0x1111u);
  return (__byte_perm(0xbfad9881u, 0xf6eaddcfu, i) & ~m) | (__byte_perm(0x26190d01u, 0x71594535u, i) & m);
}  // four indices -> four levels
// Fmt<T>: a step covers KB products of 32 columns and CH bytes of a tile; INT8: the products of a step are added before the scale is applied.
template <int T>
struct Fmt;
template <>
struct Fmt<T_NL4> {  // codes[2048] scales[256]
  static constexpr int KB = 4, CH = 2304;
  static constexpr bool INT8 = false;
  struct Raw {
    uint4 c[4], f[2];
  };
  static DV void load(Raw& r, const uint8_t* p, int l) {
    const int g = l >> 2;
#pragma unroll
    for (int j = 0; j < 4; j++) r.c[j] = ((const uint4*)p)[32 * j + l];
    r.f[0] = ((const uint4*)(p + 2048))[g * 2];
    r.f[1] = ((const uint4*)(p + 2048))[g * 2 + 1];
  }
  static DV void dec(const Raw& r, int kb, int q, uint32_t& a, uint32_t& b) {
    const uint32_t c = (&r.c[kb].x)[q];
    a = nl4(c);
    b = nl4(c >> 16);
  }
  static DV float scale(const Raw& r, int kb, int q) { return u4h(r.f[kb >> 1], (kb & 1) * 4 + q); }
};
template <int KBN, int COLS>
struct FmtI8 {  // codes[32 COLS] scales f32[32]
  static constexpr int KB = KBN, CH = 32 * COLS + 128;
  static constexpr bool INT8 = true;
  struct Raw {
    uint4 c[2 * KBN];
    float4 f;
  };
  static DV void load(Raw& r, const uint8_t* p, int l) {
#pragma unroll
    for (int j = 0; j < 2 * KBN; j++) r.c[j] = ((const uint4*)p)[32 * j + l];
    r.f = ((const float4*)(p + 32 * COLS))[l >> 2];
  }
  static DV void dec(const Raw& r, int kb, int q, uint32_t& a, uint32_t& b) {
    const uint4& v = r.c[kb * 2 + (q >> 1)];
    a = q & 1 ? v.z : v.x;
    b = q & 1 ? v.w : v.y;
  }
  static DV float scale(const Raw& r, int, int q) { return (&r.f.x)[q]; }
};
template <>
struct Fmt<T_I8> : FmtI8<4, 128> {};
template <>
struct Fmt<T_I8S> : FmtI8<2, 64> {};
inline int fmt_cols(int t) { return t == T_I8S ? 64 : 128; }
inline size_t tile_bytes(int t, int K) {
  return (size_t)K / fmt_cols(t) * (t == T_NL4 ? Fmt<T_NL4>::CH : t == T_I8S ? Fmt<T_I8S>::CH : Fmt<T_I8>::CH);
}

template <int T>
DV void step_load(typename Fmt<T>::Raw& r, const uint8_t* W, int j) {
  Fmt<T>::load(r, W + (size_t)j * Fmt<T>::CH, threadIdx.x & 31);
}
// o[fragment][group of 8 tokens][4] += one step of a tile * activations.
// x(kb, g): eight activation bytes of the lane's token in group g (kb counts from the start of the row); xs(j, g, e): scale of token
// 8 g + 2 c + e in step j.
template <int T, int G, class FX, class FS>
DV void tile_step(const typename Fmt<T>::Raw& r, int j, FX x, FS xs, float (&o)[2][G][4]) {
  typedef Fmt<T> F;
  int ai[2][G][4];
  float af[2][G][4];
#pragma unroll
  for (int i = 0; i < 8 * G; i++) {
    if (F::INT8) ((int*)ai)[i] = 0;
    else ((float*)af)[i] = 0.f;
  }
#pragma unroll
  for (int kb = 0; kb < F::KB; kb++) {
    uint2 b[G];
#pragma unroll
    for (int g = 0; g < G; g++) b[g] = x(j * F::KB + kb, g);
#pragma unroll
    for (int f = 0; f < 2; f++) {
      uint32_t a0, a1, a2, a3;
      F::dec(r, kb, 2 * f, a0, a2);
      F::dec(r, kb, 2 * f + 1, a1, a3);
#pragma unroll
      for (int g = 0; g < G; g++) {
        if constexpr (F::INT8) mma_s8(ai[f][g], a0, a1, a2, a3, b[g].x, b[g].y);
        else {
          int d[4] = {0, 0, 0, 0};
          mma_s8(d, a0, a1, a2, a3, b[g].x, b[g].y);
          const float m0 = F::scale(r, kb, 2 * f), m1 = F::scale(r, kb, 2 * f + 1);
          af[f][g][0] += (float)d[0] * m0;
          af[f][g][1] += (float)d[1] * m0;
          af[f][g][2] += (float)d[2] * m1;
          af[f][g][3] += (float)d[3] * m1;
        }
      }
    }
  }
#pragma unroll
  for (int g = 0; g < G; g++) {
    const float s0 = xs(j, g, 0), s1 = xs(j, g, 1);
#pragma unroll
    for (int f = 0; f < 2; f++) {
      float b0 = 1.f, b1 = 1.f;
      if constexpr (F::INT8) {
        b0 = F::scale(r, 0, 2 * f);
        b1 = F::scale(r, 0, 2 * f + 1);
      }
      auto v = [&](int i) { return F::INT8 ? (float)ai[f][g][i] : af[f][g][i]; };
      o[f][g][0] += v(0) * b0 * s0;
      o[f][g][1] += v(1) * b0 * s1;
      o[f][g][2] += v(2) * b1 * s0;
      o[f][g][3] += v(3) * b1 * s1;
    }
  }
}
// Steps j0 .. j1 - 1 of a tile by one warp; the weights are loaded PF steps ahead.
template <int T, int G, int PF = 1, class FX, class FS>
DV void tile_mul(const uint8_t* W, int j0, int j1, FX x, FS xs, float (&o)[2][G][4]) {
  typename Fmt<T>::Raw R_[PF], N_[PF];
  auto fetch = [&](typename Fmt<T>::Raw(&q)[PF], int j) {
#pragma unroll
    for (int i = 0; i < PF; i++)
      if (j + i < j1) step_load<T>(q[i], W, j + i);
  };
  fetch(R_, j0);
  for (int j = j0; j < j1; j += PF) {
    fetch(N_, j + PF);
#pragma unroll
    for (int i = 0; i < PF; i++)
      if (j + i < j1) tile_step<T, G>(R_[i], j + i, x, xs, o);
#pragma unroll
    for (int i = 0; i < PF; i++) R_[i] = N_[i];
  }
}

// ---- few rows ----
struct Mat {
  const uint8_t* W;
  int fmt;
  size_t tb;
  int N, K, parts;
};  // tb: bytes per tile of 32 rows
enum { O_F16, O_F32 };
struct MulP {
  Mat w;
  const uint8_t* Q;
  const float* sQ;
  void* out;
  int M, stride, spread, tokfirst;
};
// spread: the parts of a tile are computed by different warps of the block (small batches), otherwise one warp walks through them.
template <int T, int G, int OUT>
__global__ void k_mul(MulP p) {
  const int nw = blockDim.x >> 5, wid = threadIdx.x >> 5, lane = threadIdx.x & 31, S = p.w.parts, tN = p.w.N / 32, tG = div_up(p.M, 8 * G);
  int n, s, m;
  if (p.spread) {
    const int u = (blockIdx.x * nw + wid) / S;
    s = (blockIdx.x * nw + wid) % S;
    n = u % tN;
    m = u / tN;
  } else {
    s = 0;
    const int bg = min(nw, tG), nbg = div_up(tG, bg), bn = nw / bg;
    const int b0 = p.tokfirst ? blockIdx.x / div_up(tN, bn) : blockIdx.x % nbg, b1 = p.tokfirst ? blockIdx.x % div_up(tN, bn) : blockIdx.x / nbg;
    m = b0 * bg + wid % bg;
    n = b1 * bn + wid / bg;
    if (wid / bg >= bn) n = tN;
  }
  extern __shared__ float part[];
  const bool on = n < tN && m < tG;
  float o[2][G][4];
#pragma unroll
  for (int i = 0; i < 8 * G; i++) ((float*)o)[i] = 0.f;
  const int r = lane >> 2, c = lane & 3, r0 = m * 8 * G;
  if (on) {
    const uint8_t* W = p.w.W + (size_t)n * p.w.tb;
    const uint8_t* X = p.Q + (size_t)r0 * p.w.K + c * 8;
    const int nb = p.w.K / 128;
    auto x = [&](int kb, int g) {
      const int t = g * 8 + r;
      return r0 + t < p.M ? *(const uint2*)(X + (size_t)t * p.w.K + kb * 32) : make_uint2(0, 0);
    };
    auto xs = [&](int b, int g, int e) {
      const int t = r0 + g * 8 + 2 * c + e;
      return t < p.M ? p.sQ[(size_t)t * nb + b] : 0.f;
    };
    if (p.spread) tile_mul<T, G, G == 1 && T == T_I8 ? 2 : 1>(W, nb * s / S, nb * (s + 1) / S, x, xs, o);
    else if (S == 1) tile_mul<T, G>(W, 0, nb, x, xs, o);
    else
      for (int q = 0; q < S; q++) {
        float z[2][G][4];
#pragma unroll
        for (int i = 0; i < 8 * G; i++) ((float*)z)[i] = 0.f;
        tile_mul<T, G>(W, nb * q / S, nb * (q + 1) / S, x, xs, z);
#pragma unroll
        for (int i = 0; i < 8 * G; i++) ((float*)o)[i] += ((float*)z)[i];
      }
  }
  if (p.spread && S > 1) {
#pragma unroll
    for (int i = 0; i < 8 * G; i++) part[(wid * 8 * G + i) * 32 + lane] = ((float*)o)[i];
    __syncthreads();
    if (s || !on) return;
#pragma unroll
    for (int i = 0; i < 8 * G; i++) {
      float v = 0;
      for (int j = 0; j < S; j++) v += part[((wid + j) * 8 * G + i) * 32 + lane];
      ((float*)o)[i] = v;
    }
  }
  if (!on) return;
#pragma unroll
  for (int g = 0; g < G; g++)
#pragma unroll
    for (int e = 0; e < 2; e++) {
      const int t = r0 + g * 8 + 2 * c + e;
      if (t >= p.M) continue;
      const size_t d = (size_t)t * p.stride + n * 32 + r;
#pragma unroll
      for (int f = 0; f < 2; f++) {
        if (OUT == O_F16) {
          ((f16*)p.out)[d + f * 16] = ff16(o[f][g][e]);
          ((f16*)p.out)[d + f * 16 + 8] = ff16(o[f][g][2 + e]);
        } else {
          ((float*)p.out)[d + f * 16] = o[f][g][e];
          ((float*)p.out)[d + f * 16 + 8] = o[f][g][2 + e];
        }
      }
    }
}
template <int T, int G, int OUT>
inline void launch_mul(MulP p, cudaStream_t st) {
  const int tN = p.w.N / 32, tG = div_up(p.M, 8 * G);
  if (p.spread) {
    const int S = p.w.parts, nw = std::max(S, 8) / S * S;
    const size_t shared = S > 1 ? nw * 8 * G * 128 : 0;
    k_mul<T, G, OUT><<<div_up((size_t)tN * tG * S, nw), nw * 32, shared, st>>>(p);
    return;
  }
  const int nw = tG >= 4 ? 4 : tG >= 2 ? 2 : 4, bg = std::min(nw, tG), bn = nw / bg;
  k_mul<T, G, OUT><<<div_up(tG, bg) * div_up(tN, bn), nw * 32, 0, st>>>(p);
}

// ---- many rows ----
// The warps of a block share their activations: every step the block copies the next 128 columns into shared memory while the tensor cores
// work on the ones before, so no warp ever waits for the L2 cache in the middle of a tile.
//   issue(j): start loading step j into registers; commit(j): registers -> buffer j & 1.
template <int T, int G, class FI, class FC, class FX, class FS, class FE>
DV void staged_mul(const uint8_t* W, int ns, FI issue, FC commit, FX x, FS xs, float (&o)[2][G][4], FE end) {
  typename Fmt<T>::Raw cur, nxt;
  step_load<T>(cur, W, 0);
  issue(0);
  for (int j = 0; j < ns; j++) {
    commit(j);
    if (j + 1 < ns) {
      step_load<T>(nxt, W, j + 1);
      issue(j + 1);
    }
    __syncthreads();
    tile_step<T, G>(cur, j, x, xs, o);
    end(j);
    cur = nxt;
  }
}
struct BigP {
  const uint8_t* W;
  size_t tb;
  int tiles, parts, K;
  const uint8_t* Q;
  const float* sQ;
  void* out;
  int M, stride;
};
template <int T, int OUT>
__global__ __launch_bounds__(256) void k_big(BigP p) {  // 64 rows x 128 outputs per block: warp = 32 rows x 32 outputs
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, r = lane >> 2, c = lane & 3, nT = div_up(p.M, 64), m0 = blockIdx.x % nT * 64,
            tl = blockIdx.x / nT * 4 + (wid >> 1), t0 = (wid & 1) * 32, ns = p.K / 128, ps = ns / p.parts;
  const bool on = tl < p.tiles;
  __shared__ uint4 A[2][512];
  __shared__ float sc[2][64];
  uint4 a[2];
  float as = 0;
  float o[2][4][4], z[2][4][4];
#pragma unroll
  for (int i = 0; i < 32; i++) ((float*)o)[i] = ((float*)z)[i] = 0.f;
  auto issue = [&](int j) {
#pragma unroll
    for (int i = 0; i < 2; i++) {
      const int w = tid + 256 * i, t = m0 + (w >> 3);
      a[i] = t < p.M ? *(const uint4*)(p.Q + (size_t)t * p.K + j * 128 + (w & 7) * 16) : make_uint4(0, 0, 0, 0);
    }
    if (tid < 64) as = m0 + tid < p.M ? p.sQ[(size_t)(m0 + tid) * ns + j] : 0.f;
  };
  auto commit = [&](int j) {
    A[j & 1][tid] = a[0];
    A[j & 1][tid + 256] = a[1];
    if (tid < 64) sc[j & 1][tid] = as;
  };
  auto x = [&](int kb, int g) { return *(const uint2*)((const char*)A[kb >> 2 & 1] + (t0 + g * 8 + r) * 128 + (kb & 3) * 32 + c * 8); };
  auto xs = [&](int j, int g, int e) { return sc[j & 1][t0 + g * 8 + 2 * c + e]; };
  auto end = [&](int j) {
    if ((j + 1) % ps == 0)
#pragma unroll
      for (int i = 0; i < 32; i++) {
        ((float*)o)[i] += ((float*)z)[i];
        ((float*)z)[i] = 0.f;
      }
  };
  const uint8_t* W = p.W + (size_t)min(tl, p.tiles - 1) * p.tb;
  staged_mul<T, 4>(W, ns, issue, commit, x, xs, z, end);
  if (OUT == O_F16) __syncthreads();
#pragma unroll
  for (int g = 0; g < 4; g++)
#pragma unroll
    for (int e = 0; e < 2; e++) {
      const int t = t0 + g * 8 + 2 * c + e;
#pragma unroll
      for (int f = 0; f < 4; f++) {
        const float v = o[f >> 1][g][(f & 1) * 2 + e];
        if (OUT == O_F16) ((f16*)A)[t * 128 + (wid >> 1) * 32 + f * 8 + r] = ff16(v);
        else if (on && m0 + t < p.M) ((float*)p.out)[(size_t)(m0 + t) * p.stride + tl * 32 + f * 8 + r] = v;
      }
    }
  if (OUT == O_F16) {
    __syncthreads();
    const int q = blockIdx.x / nT * 4;
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const int w = tid + 256 * i, t = m0 + (w >> 4), n = (w & 15) * 8;
      if (t < p.M && q * 32 + n < p.tiles * 32) *(uint4*)((f16*)p.out + (size_t)t * p.stride + q * 32 + n) = A[w >> 9][w & 511];
    }
  }
}

// out[M][stride] = Q * w^T, as f16 or f32
template <int T, int OUT>
inline void run_mul_t(const Mat& w, const uint8_t* Q, const float* sQ, void* out, int M, int stride, cudaStream_t st) {
  if (M > 32) {
    const BigP b{w.W, w.tb, w.N / 32, w.parts, w.K, Q, sQ, out, M, stride};
    k_big<T, OUT><<<div_up(M, 64) * div_up(b.tiles, 4), 256, 0, st>>>(b);
    return;
  }
  const MulP p{w, Q, sQ, out, M, stride, w.parts > 1, w.N < M};
  if (M <= 8) launch_mul<T, 1, OUT>(p, st);
  else if (M <= 16) launch_mul<T, 2, OUT>(p, st);
  else launch_mul<T, 4, OUT>(p, st);
}
template <int OUT>
inline void run_mul(const Mat& w, const uint8_t* Q, const float* sQ, void* out, int M, int stride, cudaStream_t st) {
  if (w.fmt == T_I8) run_mul_t<T_I8, OUT>(w, Q, sQ, out, M, stride, st);
  else if (w.fmt == T_NL4) run_mul_t<T_NL4, OUT>(w, Q, sQ, out, M, stride, st);
  else {
    fprintf(stderr, "no dense kernel for format %d\n", w.fmt);
    abort();
  }
}
// Copies single rows between tiles of T_NL4 (draft head); rows[i] = {from, to}.
__global__ void k_nl4_rows(const uint8_t* src, uint8_t* dst, size_t tb, const int2* rows, int n, int K) {
  const int W = K / 8;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < (size_t)n * W; i += (size_t)gridDim.x * blockDim.x) {
    const int2 r = rows[i / W];
    const int w = i % W, kb = w >> 2 & 3, c = w & 3;
    const size_t ch = (size_t)(w >> 4) * 2304;
    auto code = [&](int r) { return (r >> 5) * tb + ch + kb * 512 + ((r & 7) * 4 + c) * 16 + (r >> 3 & 3) * 4; };
    auto scale = [&](int r) { return (r >> 5) * tb + ch + 2048 + (r & 7) * 32 + (kb * 4 + (r >> 3 & 3)) * 2; };
    *(uint32_t*)(dst + code(r.y)) = *(const uint32_t*)(src + code(r.x));
    if (!c) *(uint16_t*)(dst + scale(r.y)) = *(const uint16_t*)(src + scale(r.x));
  }
}
