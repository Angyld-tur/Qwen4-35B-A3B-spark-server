// The residual of Qwen4 consists of four streams of the model width: mixed read, injected write, embedding and the n-gram memory before layer 1.
#pragma once
#include "dense.cuh"
struct Seg {
  int slot, row0, T, pos0, pg0;
};  // rows [row0, row0 + T) are positions pos0 ..; pg0: first page in the page list
struct HcwP {
  const f16 *xin, *y;
  const float* yf;
  const float *inj, *gn;
  f16* x;
  uint8_t* Q;
  float *sQ, *rs;
  int M;
};
// x = xin + inj * (y | yf), then the normed read gain * x * rs as int8.
__global__ void k_hcw(HcwP a) {  // one block per row and stream, a warp for every two pieces of 128
  const int g = blockIdx.x, m = g >> 2, c = g & 3, lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  if (m >= a.M) return;
  __shared__ float LS[H_BLOCKS / 2], SC[H_BLOCKS];
  const float inj = a.inj ? a.inj[g] : 1.f;
  float ss = 0;
#pragma unroll
  for (int b = 0; b < 2; b++) {
    const int kb = wid * 2 + b, n = kb * 128 + lane * 4;
    const size_t d = (size_t)m * D_WIDE + c * D_MODEL + n, e = (size_t)m * D_MODEL + n;
    float4 x = make_float4(0, 0, 0, 0), y = x;
    if (a.xin) x = f16x4(a.xin + d);
    if (a.y) y = f16x4(a.y + e);
    if (a.yf) y = *(const float4*)(a.yf + e);
    x.x += y.x * inj;
    x.y += y.y * inj;
    x.z += y.z * inj;
    x.w += y.w * inj;
    put_f16x4(a.x + d, x.x, x.y, x.z, x.w);
    const float4 w = ((const float4*)(a.gn + c * D_MODEL))[n >> 2];
    ss += x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w;
    const float v[4] = {x.x * w.x, x.y * w.y, x.z * w.z, x.w * w.w}, s = quant128(a.Q + (size_t)m * D_WIDE + c * D_MODEL + kb * 128, v);
    if (lane == 0) SC[kb] = s;
  }
  ss = warp_sum(ss);
  if (lane == 0) LS[wid] = ss;
  __syncthreads();
  if (wid) return;
  ss = 0;
  for (int i = 0; i < H_BLOCKS / 2; i++) ss += LS[i];
  const float rs = rsqrtf(ss * (1.f / D_MODEL) + 1e-6f);
  if (lane == 0) a.rs[g] = rs;
  if (lane < H_BLOCKS) a.sQ[(size_t)m * W_BLOCKS + c * H_BLOCKS + lane] = SC[lane] * rs;
}
// ---- mixed read ----
// h = silu(down * normed streams / 4) as int8 per 64 values, and the four inject gains 2 sigmoid(.. / 4).
#define HCD_PARTS 8
struct HcdP {
  const uint8_t* W;
  size_t tb;
  int pairs;
  const uint8_t* Qw;
  const float* sQw;
  uint8_t* Qr;
  float *sQr, *inj;
  int M;
};  // pairs of tiles: MIX_BLOCKS, one more with the inject rows
// the second half of both kernels: o holds the sums of tile tl of pair pr for G x 8 rows from r0 on (only where on is set)
template <int G>
DV void hcd_silu(float (&o)[2][G][4], float (*mx)[8 * G], int tl, bool on) {
  const int lane = threadIdx.x & 31, r = lane >> 2, c = lane & 3;
  if (on)
#pragma unroll
    for (int g = 0; g < G; g++)
#pragma unroll
      for (int e = 0; e < 2; e++) {
        float m = 0;
#pragma unroll
        for (int i = 0; i < 4; i++) {
          float& v = o[i >> 1][g][(i & 1) * 2 + e];
          v = silu(v * 0.25f);
          m = fmaxf(m, fabsf(v));
        }
        for (int j = 4; j < 32; j <<= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, j));
        if (r == 0) mx[tl][g * 8 + 2 * c + e] = m;
      }
}
template <int G>
DV void hcd_put(const HcdP& a, const float (&o)[2][G][4], const float (*mx)[8 * G], int pr, int tl, int r0) {
  const int lane = threadIdx.x & 31, r = lane >> 2, c = lane & 3;
#pragma unroll
  for (int g = 0; g < G; g++)
#pragma unroll
    for (int e = 0; e < 2; e++) {
      const int i = g * 8 + 2 * c + e, t = r0 + i;
      if (t >= a.M) continue;
      const float m = fmaxf(mx[0][i], mx[1][i]), q = m > 1e-30f ? 127.f / m : 0.f;
      if (tl == 0 && r == 0) a.sQr[t * MIX_BLOCKS + pr] = m * (1.f / 127);
      uint8_t* d = a.Qr + (size_t)t * D_MIX + pr * 64 + tl * 32 + r;
#pragma unroll
      for (int f = 0; f < 4; f++) d[f * 8] = (uint8_t)s8r(o[f >> 1][g][(f & 1) * 2 + e] * q);
    }
}
template <int G>
DV void hcd_inject(const HcdP& a, const float (&o)[2][G][4], int r0) {
  const int lane = threadIdx.x & 31, r = lane >> 2, c = lane & 3;
  if (r < 4 && a.inj)
#pragma unroll
    for (int g = 0; g < G; g++)
#pragma unroll
      for (int e = 0; e < 2; e++) {
        const int t = r0 + g * 8 + 2 * c + e;
        if (t < a.M) a.inj[t * 4 + r] = 2.f * sigmoidf(o[0][g][e] * 0.25f);
      }
}
// few rows: a block computes one pair of output tiles for eight rows, every part of the K sum has its own warp
__global__ __launch_bounds__(512) void k_hcdn(HcdP a) {
  const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31, r = lane >> 2, c = lane & 3, pr = blockIdx.x % a.pairs, r0 = blockIdx.x / a.pairs * 8,
            tl = wid / HCD_PARTS, s = wid % HCD_PARTS;
  __shared__ float part[2 * HCD_PARTS][8][32], mx[2][8];
  float o[2][1][4];
  const uint8_t *W = a.W + (pr * 2 + tl) * a.tb, *X = a.Qw + (size_t)r0 * D_WIDE + c * 8;
  auto x = [&](int kb, int) { return r0 + r < a.M ? *(const uint2*)(X + (size_t)r * D_WIDE + kb * 32) : make_uint2(0, 0); };
  auto xs = [&](int b, int, int e) {
    const int t = r0 + 2 * c + e;
    return t < a.M ? a.sQw[(size_t)t * W_BLOCKS + b] : 0.f;
  };
#pragma unroll
  for (int i = 0; i < 8; i++) ((float*)o)[i] = 0.f;
  if (pr < MIX_BLOCKS || tl == 0) tile_mul<T_I8, 1>(W, W_BLOCKS / HCD_PARTS * s, W_BLOCKS / HCD_PARTS * (s + 1), x, xs, o);
#pragma unroll
  for (int i = 0; i < 8; i++) part[wid][i][lane] = ((float*)o)[i];
  __syncthreads();
  if (s == 0)
#pragma unroll
    for (int i = 0; i < 8; i++) {
      float v = 0;
#pragma unroll
      for (int j = 0; j < HCD_PARTS; j++) v += part[wid + j][i][lane];
      ((float*)o)[i] = v;
    }
  if (pr == MIX_BLOCKS) {
    if (wid == 0) hcd_inject<1>(a, o, r0);
    return;
  }
  hcd_silu<1>(o, mx, tl, s == 0);
  __syncthreads();
  if (s == 0) hcd_put<1>(a, o, mx, pr, tl, r0);
}
// many rows: a block owns 16 rows, one warp per output tile
__global__ __launch_bounds__((MIX_BLOCKS + 1) * 64) void k_hcdn_big(HcdP a) {
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, r = lane >> 2, c = lane & 3, r0 = blockIdx.x * 16, pr = wid >> 1, tl = wid & 1;
  __shared__ uint4 A[2][128];
  __shared__ float sc[2][16], mx[MIX_BLOCKS + 1][2][16];
  uint4 b = {0, 0, 0, 0};
  float bs = 0, o[2][2][4], z[2][2][4];
#pragma unroll
  for (int i = 0; i < 16; i++) ((float*)o)[i] = ((float*)z)[i] = 0.f;
  auto issue = [&](int j) {
    if (tid < 128 && r0 + (tid >> 3) < a.M) b = *(const uint4*)(a.Qw + (size_t)(r0 + (tid >> 3)) * D_WIDE + j * 128 + (tid & 7) * 16);
    if (tid < 16 && r0 + tid < a.M) bs = a.sQw[(size_t)(r0 + tid) * W_BLOCKS + j];
  };
  auto commit = [&](int j) {
    if (tid < 128) A[j & 1][tid] = b;
    if (tid < 16) sc[j & 1][tid] = bs;
  };
  auto x = [&](int kb, int g) { return *(const uint2*)((const char*)A[kb >> 2 & 1] + (g * 8 + r) * 128 + (kb & 3) * 32 + c * 8); };
  auto xs = [&](int j, int g, int e) { return sc[j & 1][g * 8 + 2 * c + e]; };
  auto end = [&](int j) {
    if ((j + 1) % (W_BLOCKS / HCD_PARTS) == 0)
#pragma unroll
      for (int i = 0; i < 16; i++) {
        ((float*)o)[i] += ((float*)z)[i];
        ((float*)z)[i] = 0.f;
      }
  };
  staged_mul<T_I8, 2>(a.W + min(wid, 2 * MIX_BLOCKS) * a.tb, W_BLOCKS, issue, commit, x, xs, z, end);
  if (pr == MIX_BLOCKS && tl == 0) hcd_inject<2>(a, o, r0);
  hcd_silu<2>(o, mx[pr], tl, pr < MIX_BLOCKS);
  __syncthreads();
  if (pr < MIX_BLOCKS) hcd_put<2>(a, o, mx[pr], pr, tl, r0);
}
// Mean over the streams of sigmoid(up * h) * normed stream, rounded per 128 values. A block owns 128 outputs.
struct HcuP {
  const uint8_t* W;
  size_t tb;
  const uint8_t* Qr;
  const float *sQr, *gn, *rs;
  const f16* x;
  uint8_t* Q;
  float* sQ;
  int M;
  uint8_t *x4 = nullptr, *x4s = nullptr;
  float igs = 1;
  float *yo = nullptr, *zero = nullptr;
};  // optional: the result as NVFP4 rows (one scale per 16 values, times igs) and as floats; zero: rows of this width to be cleared
DV float hcu_term(float u, f16 x, float gn, float rs) {
  return __fmul_rn(__fmul_rn(__fmul_rn(sigmoidf(u), f16f(x)), gn), rs);
}  // spelled out: both kernels have to round alike
template <int G>
DV void hcu_max(const float (&v)[2][G][4], float (*mx)[8 * G], int tl) {
  const int lane = threadIdx.x & 31, r = lane >> 2, c = lane & 3;
#pragma unroll
  for (int g = 0; g < G; g++)
#pragma unroll
    for (int e = 0; e < 2; e++) {
      float m = 0;
#pragma unroll
      for (int i = 0; i < 4; i++) m = fmaxf(m, fabsf(v[i >> 1][g][(i & 1) * 2 + e]));
      for (int j = 4; j < 32; j <<= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, j));
      if (r == 0) mx[tl][g * 8 + 2 * c + e] = m;
    }
}
template <int G>
DV void hcu_fp4(const HcuP& a, const float (&v)[2][G][4], int n0, int r0) {  // n0: first of the 32 columns of this warp
  const int lane = threadIdx.x & 31, r = lane >> 2, c = lane & 3;
  if (!a.x4 && !a.yo && !a.zero) return;
#pragma unroll
  for (int g = 0; g < G; g++)
#pragma unroll
    for (int e = 0; e < 2; e++) {
      const int t = r0 + g * 8 + 2 * c + e;
      const bool on = t < a.M;
      const size_t o = (size_t)t * D_MODEL + n0 + r;
#pragma unroll
      for (int f = 0; f < 4; f++)
        if (on) {
          if (a.yo) a.yo[o + f * 8] = v[f >> 1][g][(f & 1) * 2 + e];
          if (a.zero) a.zero[o + f * 8] = 0.f;
        }
      if (a.x4)
#pragma unroll
        for (int h = 0; h < 2; h++) {
          float x = v[h][g][e], y = v[h][g][2 + e], m = fmaxf(fabsf(x), fabsf(y));
#pragma unroll
          for (int j = 4; j < 32; j <<= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, j));
          uint32_t s8 = fp8x1(m * (1.f / 6) * a.igs);
          if (!s8) s8 = 1;
          const float q = a.igs / fp8x2_to_f((uint16_t)s8).x;
          x *= q;
          y *= q;
          const float x2 = __shfl_xor_sync(~0u, x, 4), y2 = __shfl_xor_sync(~0u, y, 4);
          if (!on) continue;
          if (!(r & 1)) {
            uint8_t* p = a.x4 + (o >> 1) + h * 8;
            p[0] = (uint8_t)fp4x2(x, x2);
            p[4] = (uint8_t)fp4x2(y, y2);
          }
          if (r == 0) a.x4s[(o >> 4) + h] = (uint8_t)s8;
        }
    }
}
template <int G>
DV void hcu_put(const HcuP& a, const float (&v)[2][G][4], const float (*mx)[8 * G], int b, int tl, int r0) {
  const int lane = threadIdx.x & 31, r = lane >> 2, c = lane & 3;
#pragma unroll
  for (int g = 0; g < G; g++)
#pragma unroll
    for (int e = 0; e < 2; e++) {
      const int i = g * 8 + 2 * c + e, t = r0 + i;
      if (t >= a.M) continue;
      const float m = fmaxf(fmaxf(mx[0][i], mx[1][i]), fmaxf(mx[2][i], mx[3][i])), q = m > 1e-30f ? 127.f / m : 0.f;
      uint8_t* d = a.Q + (size_t)t * D_MODEL + b * 128 + tl * 32 + r;
#pragma unroll
      for (int f = 0; f < 4; f++) d[f * 8] = (uint8_t)s8r(v[f >> 1][g][(f & 1) * 2 + e] * q);
      if (r == 0 && tl == 0) a.sQ[(size_t)t * H_BLOCKS + b] = m * (1.f / 127);
    }
  hcu_fp4<G>(a, v, b * 128 + tl * 32, r0);
}
__global__ __launch_bounds__(512) void k_hcup(HcuP a) {  // few rows: a warp per tile and stream
  const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31, r = lane >> 2, c = lane & 3, b = blockIdx.x % H_BLOCKS, r0 = blockIdx.x / H_BLOCKS * 8,
            tl = wid & 3, h = wid >> 2, n = h * D_MODEL + b * 128 + tl * 32 + r;
  __shared__ float part[16][8][32], mx[4][8];
  float v[2][1][4];
  const uint8_t* X = a.Qr + (size_t)(r0 + r) * D_MIX + c * 8;
  auto x = [&](int kb, int) { return r0 + r < a.M ? *(const uint2*)(X + kb * 32) : make_uint2(0, 0); };
  auto xs = [&](int k, int, int e) {
    const int t = r0 + 2 * c + e;
    return t < a.M ? a.sQr[(size_t)t * MIX_BLOCKS + k] : 0.f;
  };
#pragma unroll
  for (int i = 0; i < 8; i++) ((float*)v)[i] = 0.f;
  tile_mul<T_I8S, 1, 2>(a.W + (h * H_TILES + b * 4 + tl) * a.tb, 0, MIX_BLOCKS, x, xs, v);
#pragma unroll
  for (int f = 0; f < 4; f++) {
    const float gn = a.gn[n + f * 8] * 0.25f;
#pragma unroll
    for (int e = 0; e < 2; e++) {
      const int t = r0 + 2 * c + e;
      float& z = v[f >> 1][0][(f & 1) * 2 + e];
      z = t < a.M ? hcu_term(z, a.x[(size_t)t * D_WIDE + n + f * 8], gn, a.rs[t * 4 + h]) : 0.f;
    }
  }
#pragma unroll
  for (int i = 0; i < 8; i++) part[wid][i][lane] = ((float*)v)[i];
  __syncthreads();
  if (wid < 4) {
#pragma unroll
    for (int i = 0; i < 8; i++) {
      float z = 0;
#pragma unroll
      for (int h = 0; h < 4; h++) z = __fadd_rn(z, part[h * 4 + wid][i][lane]);
      ((float*)v)[i] = z;
    }
    hcu_max<1>(v, mx, wid);
  }
  __syncthreads();
  if (wid < 4) hcu_put<1>(a, v, mx, b, wid, r0);
}
__global__ __launch_bounds__(128) void k_hcup_big(HcuP a) {  // many rows: 32 per block, a warp per tile adds the streams one after the other
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, r = lane >> 2, c = lane & 3, b = blockIdx.x % H_BLOCKS,
            r0 = blockIdx.x / H_BLOCKS * 32;
  __shared__ uint4 A[128 * MIX_BLOCKS];
  __shared__ float sc[32 * MIX_BLOCKS], mx[4][32], rs[32][4];
  __shared__ f16 S[32][128];
  float v[2][4][4];
#pragma unroll
  for (int i = 0; i < 32; i++) ((float*)v)[i] = 0.f;
  uint4 q[MIX_BLOCKS];
#pragma unroll
  for (int i = 0; i < MIX_BLOCKS; i++) {
    const int w = tid + 128 * i, t = r0 + w / (D_MIX / 16);
    q[i] = t < a.M ? *(const uint4*)(a.Qr + (size_t)t * D_MIX + w % (D_MIX / 16) * 16) : make_uint4(0, 0, 0, 0);
  }
  for (int i = tid; i < 32 * MIX_BLOCKS; i += 128) sc[i] = r0 + i / MIX_BLOCKS < a.M ? a.sQr[(size_t)r0 * MIX_BLOCKS + i] : 0.f;
  rs[tid >> 2][tid & 3] = r0 + (tid >> 2) < a.M ? a.rs[r0 * 4 + tid] : 0.f;
  auto x = [&](int kb, int g) { return *(const uint2*)((const char*)A + (g * 8 + r) * D_MIX + kb * 32 + c * 8); };
  auto xs = [&](int k, int g, int e) { return sc[(g * 8 + 2 * c + e) * MIX_BLOCKS + k]; };
  for (int h = 0; h < 4; h++) {
    uint4 y[4];  // this stream's values are on their way while the product runs
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const int w = tid + 128 * i, t = r0 + (w >> 4);
      y[i] = t < a.M ? *(const uint4*)(a.x + (size_t)t * D_WIDE + h * D_MODEL + b * 128 + (w & 15) * 8) : make_uint4(0, 0, 0, 0);
    }
    if (h == 0) {
#pragma unroll
      for (int i = 0; i < MIX_BLOCKS; i++) A[tid + 128 * i] = q[i];
      __syncthreads();
    }
    float o[2][4][4];
#pragma unroll
    for (int i = 0; i < 32; i++) ((float*)o)[i] = 0.f;
    tile_mul<T_I8S, 4>(a.W + (h * H_TILES + b * 4 + wid) * a.tb, 0, MIX_BLOCKS, x, xs, o);
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 4; i++) ((uint4*)S)[tid + 128 * i] = y[i];
    __syncthreads();
#pragma unroll
    for (int f = 0; f < 4; f++) {
      const int n = wid * 32 + f * 8 + r;
      const float gn = a.gn[h * D_MODEL + b * 128 + n] * 0.25f;
#pragma unroll
      for (int g = 0; g < 4; g++)
#pragma unroll
        for (int e = 0; e < 2; e++) {
          const int t = g * 8 + 2 * c + e;
          float& z = v[f >> 1][g][(f & 1) * 2 + e];
          z = __fadd_rn(z, hcu_term(o[f >> 1][g][(f & 1) * 2 + e], S[t][n], gn, rs[t][h]));
        }
    }
  }
  hcu_max<4>(v, mx, wid);
  __syncthreads();
  hcu_put<4>(a, v, mx, b, wid, r0);
}
__global__ void k_embed(const uint16_t* rows, int M, f16* y) {
  const int m = blockIdx.x;
  if (m >= M) return;
  for (int i = threadIdx.x; i < D_MODEL; i += blockDim.x) y[(size_t)m * D_MODEL + i] = ff16(bf2f(rows[(size_t)m * D_MODEL + i]));
}
// n-gram rows: 16 heads x 128 values in FP8 with one scale for all
__global__ void k_ple_in(const uint8_t* rows, float es, int M, uint8_t* Q, float* sQ) {
  const int w = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), m = w / H_BLOCKS, kb = w % H_BLOCKS, lane = threadIdx.x & 31;
  if (m >= M) return;
  const uint32_t x = ((const uint32_t*)(rows + (size_t)m * D_MODEL + kb * 128))[lane];
  const float2 a = fp8x2_to_f((uint16_t)x), b = fp8x2_to_f((uint16_t)(x >> 16));
  const float v[4] = {a.x * es, a.y * es, b.x * es, b.y * es}, s = quant128(Q + (size_t)m * D_MODEL + kb * 128, v);
  if (lane == 0) sQ[(size_t)m * H_BLOCKS + kb] = s;
}
#define RING 32  // positions kept in the rings that windows reach back into
struct PleP {
  const f16 *kv, *x;
  const float *nk, *nq, *nc, *conv;
  f16 *gv, *cv, *xo;
  const Seg* seg;
  const int* rseg;
  const f16* ring;
  int M;
};  // kv [row][D_WIDE + D_MODEL]: key, value
__global__ void k_ple_mid(PleP a) {  // one warp per row and stream
  const int g = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), m = g >> 2, c = g & 3, lane = threadIdx.x & 31;
  if (m >= a.M) return;
  const f16 *K = a.kv + (size_t)m * (D_WIDE + D_MODEL) + c * D_MODEL, *V = a.kv + (size_t)m * (D_WIDE + D_MODEL) + D_WIDE,
            *X = a.x + (size_t)m * D_WIDE + c * D_MODEL;
  float sk = 0, sx = 0, sv = 0, dot = 0;
  for (int n = lane * 4; n < D_MODEL; n += 128) {
    const float4 k = f16x4(K + n), v = f16x4(V + n), x = f16x4(X + n), nk = *(const float4*)(a.nk + c * D_MODEL + n),
                 nq = *(const float4*)(a.nq + c * D_MODEL + n);
    sk += k.x * k.x + k.y * k.y + k.z * k.z + k.w * k.w;
    sx += x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w;
    sv += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    dot += k.x * nk.x * x.x * nq.x + k.y * nk.y * x.y * nq.y + k.z * nk.z * x.z * nq.z + k.w * nk.w * x.w * nq.w;
  }
  auto rs = [](float s) { return rsqrtf(warp_sum(s) * (1.f / D_MODEL) + 1e-6f); };
  const float d = warp_sum(dot) * rs(sk) * rs(sx) * (1.f / 45.254834f), q = sqrtf(fmaxf(fabsf(d), 1e-6f)), s = sigmoidf(d < 0 ? -q : q),
              rv = s * rsqrtf(s * s * warp_sum(sv) * (1.f / D_MODEL) + 1e-6f);
  for (int n = lane * 4; n < D_MODEL; n += 128) {
    const float4 v = f16x4(V + n), w = *(const float4*)(a.nc + c * D_MODEL + n);
    const size_t o = (size_t)m * D_WIDE + c * D_MODEL + n;
    put_f16x4(a.gv + o, v.x * s, v.y * s, v.z * s, v.w * s);
    put_f16x4(a.cv + o, v.x * rv * w.x, v.y * rv * w.y, v.z * rv * w.z, v.w * rv * w.w);
  }
}
__global__ void k_ple_add(PleP a) {  // x += gv + silu(conv(cv)) over the positions t, t - 3, t - 6, t - 9
  const int g = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), m = g >> 2, c = g & 3, lane = threadIdx.x & 31;
  if (m >= a.M) return;
  const Seg s = a.seg[a.rseg[m]];
  const int pos = s.pos0 + m - s.row0;
  for (int n = lane * 4; n < D_MODEL; n += 128) {
    const int d = c * D_MODEL + n;
    float v[4] = {0, 0, 0, 0};
    const float* w = a.conv + (size_t)d * 4;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const int p = pos - 3 * (3 - j);
      if (p < 0) continue;
      const float4 x =
          f16x4((p >= s.pos0 ? a.cv + (size_t)(s.row0 + p - s.pos0) * D_WIDE : a.ring + ((size_t)s.slot * RING + p % RING) * D_WIDE) + d);
      v[0] += x.x * w[j];
      v[1] += x.y * w[4 + j];
      v[2] += x.z * w[8 + j];
      v[3] += x.w * w[12 + j];
    }
    const size_t o = (size_t)m * D_WIDE + d;
    const float4 gv = f16x4(a.gv + o), x = f16x4(a.x + o);
    put_f16x4(a.xo + o, x.x + gv.x + silu(v[0]), x.y + gv.y + silu(v[1]), x.z + gv.z + silu(v[2]), x.w + gv.w + silu(v[3]));
  }
}
// Keeps the last rows of every segment in a ring indexed by position: ring [slot][RING][n] <- src [row][stride], from column col.
__global__ void k_ring(const Seg* seg, int ns, const f16* src, int stride, int col, int n, f16* ring) {
  const int g = blockIdx.x, j = g % RING;
  if (g / RING >= ns) return;
  const Seg s = seg[g / RING];
  const int t = s.T - 1 - j;
  if (t < 0) return;
  const f16* p = src + (size_t)(s.row0 + t) * stride + col;
  f16* q = ring + ((size_t)s.slot * RING + (s.pos0 + t) % RING) * n;
  for (int i = threadIdx.x * 4; i < n; i += blockDim.x * 4) *(uint2*)(q + i) = *(const uint2*)(p + i);
}
// ---- MTP input ----
__global__ void k_mtp_hidden(const f16* const* hp, const float* gn, int M, uint8_t* Q, float* sQ) {  // four rows per token; block = row and stream
  const int g = blockIdx.x, c = g & 3, lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  const f16* h = hp[g >> 2] + c * D_MODEL;
  __shared__ float LS[H_BLOCKS / 2], SC[H_BLOCKS];
  float ss = 0;
#pragma unroll
  for (int b = 0; b < 2; b++) {
    const int kb = wid * 2 + b, n = kb * 128 + lane * 4;
    const float4 x = f16x4(h + n), w = *(const float4*)(gn + c * D_MODEL + n);
    ss += x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w;
    const float v[4] = {x.x * w.x, x.y * w.y, x.z * w.z, x.w * w.w}, s = quant128(Q + (size_t)g * D_MODEL + kb * 128, v);
    if (lane == 0) SC[kb] = s;
  }
  ss = warp_sum(ss);
  if (lane == 0) LS[wid] = ss;
  __syncthreads();
  if (wid) return;
  ss = 0;
  for (int i = 0; i < H_BLOCKS / 2; i++) ss += LS[i];
  const float rs = rsqrtf(ss * (1.f / D_MODEL) + 1e-6f);
  if (lane < H_BLOCKS) sQ[(size_t)g * H_BLOCKS + lane] = SC[lane] * rs;
}
__global__ void k_mtp_emb(const f16* e, const float* gn, int M, uint8_t* Q, float* sQ) {
  const int m = blockIdx.x, lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  const f16* h = e + (size_t)m * D_MODEL;
  __shared__ float LS[H_BLOCKS / 2], SC[H_BLOCKS];
  float ss = 0;
#pragma unroll
  for (int b = 0; b < 2; b++) {
    const int kb = wid * 2 + b, n = kb * 128 + lane * 4;
    const float4 x = f16x4(h + n), w = *(const float4*)(gn + n);
    ss += x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w;
    const float v[4] = {x.x * w.x, x.y * w.y, x.z * w.z, x.w * w.w}, s = quant128(Q + (size_t)m * D_MODEL + kb * 128, v);
    if (lane == 0) SC[kb] = s;
  }
  ss = warp_sum(ss);
  if (lane == 0) LS[wid] = ss;
  __syncthreads();
  if (wid) return;
  ss = 0;
  for (int i = 0; i < H_BLOCKS / 2; i++) ss += LS[i];
  const float rs = rsqrtf(ss * (1.f / D_MODEL) + 1e-6f);
  if (lane < H_BLOCKS) sQ[(size_t)m * H_BLOCKS + lane] = SC[lane] * rs;
}
struct RowCopy {
  const char* s;
  char* d;
  size_t row;
};  // d[i] = s[rows[i]]
__global__ void k_rows(const RowCopy* c, const int* rows, int n) {
  const int g = blockIdx.x, i = g % n;
  const RowCopy r = c[g / n];
  const uint4* s = (const uint4*)(r.s + rows[i] * r.row);
  uint4* d = (uint4*)(r.d + i * r.row);
  for (size_t j = threadIdx.x; j < r.row / 16; j += blockDim.x) d[j] = s[j];
}
__global__ void k_save(const f16* x, const int* rows, f16* const* dst) {
  const uint4* s = (const uint4*)(x + (size_t)rows[blockIdx.x] * D_WIDE);
  uint4* d = (uint4*)dst[blockIdx.x];
  for (int j = threadIdx.x; j < D_WIDE / 8; j += blockDim.x) d[j] = s[j];
}
