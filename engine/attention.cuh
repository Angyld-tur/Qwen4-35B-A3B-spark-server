// Attention with a sparse index: every token attends to the 512 best blocks of four positions, chosen by a small query/key pair, plus the
// open block. 2 Q_PER_KV query heads share two key/value heads of 256 dims.
//
// KV page = 256 positions, per layer: keys int8 [2][64 blocks][4 kb pairs][4 positions][4 lanes][16 B], values int8
// [2][64 blocks][8 x 32 dims][8 lanes][4 dims][4 positions], one scale per position and head, and the index keys as f16 fragments.
#pragma once
#include "streams.cuh"
#define PG 256
#define SELECT 512
enum { KV_KEY = 0, KV_VAL = 131072, KV_SK = 262144, KV_SV = 264192, KV_BK = 266240, KV_BYTES = 282624 };
enum {
  AR_K = 2 * Q_PER_KV * 512,
  AR_V = AR_K + 512,
  AR_IQ = AR_V + 512,
  AR_IK = AR_IQ + 512
};  // columns of the fused input product; queries: [head][q 256 | gate 256]
struct KvU {
  int seg, blk;
};
struct AttP {
  const f16* raw;
  int stride;
  char* pool;
  size_t page_bytes, off;
  const int* pages;
  const Seg* seg;
  const int* rseg;
  const float *qn, *kn, *iqn, *ikn;
  const f16* ring;
  f16* iq;
  f16* sc;
  int maxblk, row0;
  uint16_t* sel;
  int* nsel;
  uint8_t* Q;
  float* sQ;
};
DV void rope2(float& a, float& b, int pos) {
  float s, c;
  sincosf((float)pos * expf(-0.503690489f * (float)(threadIdx.x & 31)), &s, &c);
  const float x = a * c - b * s;
  b = b * c + a * s;
  a = x;
}  // ln(1e7) / 32; a lane holds dims l and l + 32
template <int N>
DV void rmsn(float (&v)[N], const float* gain) {
  float s = 0;
  const int l = threadIdx.x & 31;
#pragma unroll
  for (int i = 0; i < N; i++) s += v[i] * v[i];
  const float f = rsqrtf(warp_sum(s) * (1.f / (32 * N)) + 1e-6f);
#pragma unroll
  for (int i = 0; i < N; i++) v[i] *= f * gain[l + 32 * i];
}
// Stores keys and values of the positions of a block (item 9 u + 2 position + head) and, once the block is complete, its index key (9 u + 8).
__global__ void k_kv(AttP a, const KvU* us, int nu) {
  const int w = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), l = threadIdx.x & 31, sub = w % 9;
  if (w >= nu * 9) return;
  const KvU u = us[w / 9];
  const Seg s = a.seg[u.seg];
  const int p0 = u.blk * 4, bi = u.blk & 63;
  char* P = a.pool + (size_t)a.pages[s.pg0 + u.blk / 64] * a.page_bytes + a.off;
  if (sub < 8) {
    const int j = sub >> 1, h = sub & 1, p = p0 + j, t = p - s.pos0;
    if (t < 0 || t >= s.T) return;
    const f16* q = a.raw + (size_t)(s.row0 + t) * a.stride + h * 256 + l;
    float v[8], m = 0;
#pragma unroll
    for (int i = 0; i < 8; i++) v[i] = f16f(q[AR_K + 32 * i]);
    rmsn(v, a.kn);
    rope2(v[0], v[1], p);
#pragma unroll
    for (int i = 0; i < 8; i++) m = fmaxf(m, fabsf(v[i]));
    m = warp_max(m);
    float f = m > 1e-30f ? 127.f / m : 0.f;
    uint8_t* d = (uint8_t*)P + KV_KEY + ((size_t)h * 64 + bi) * 1024;
#pragma unroll
    for (int i = 0; i < 8; i++) d[(i >> 1) * 256 + j * 64 + (l >> 3) * 16 + (i & 1) * 8 + (l & 7)] = (uint8_t)s8r(v[i] * f);
    if (l == 0) ((float*)(P + KV_SK))[h * PG + bi * 4 + j] = m * (1.f / 127);
    m = 0;
#pragma unroll
    for (int i = 0; i < 8; i++) {
      v[i] = f16f(q[AR_V + 32 * i]);
      m = fmaxf(m, fabsf(v[i]));
    }
    m = warp_max(m);
    f = m > 1e-30f ? 127.f / m : 0.f;
    d = (uint8_t*)P + KV_VAL + ((size_t)h * 64 + bi) * 1024;
#pragma unroll
    for (int i = 0; i < 8; i++) d[i * 128 + l * 4 + j] = (uint8_t)s8r(v[i] * f);
    if (l == 0) ((float*)(P + KV_SV))[h * PG + bi * 4 + j] = m * (1.f / 127);
    return;
  }
  if (p0 + 3 < s.pos0 || p0 + 3 >= s.pos0 + s.T) return;
  float v[4] = {0, 0, 0, 0};
  for (int j = 0; j < 4; j++) {
    const int p = p0 + j;
    const f16* q = p >= s.pos0 ? a.raw + (size_t)(s.row0 + p - s.pos0) * a.stride + AR_IK : a.ring + ((size_t)s.slot * RING + p % RING) * 128;
#pragma unroll
    for (int i = 0; i < 4; i++) v[i] += 0.25f * f16f(q[l + 32 * i]);
  }
  rmsn(v, a.ikn);
  rope2(v[0], v[1], p0);
  f16* B = (f16*)(P + KV_BK) + (bi >> 4) * 2048;  // dim d = 16 kb + 4 c + e -> lane 4 (row & 7) + c, word 2 (e >> 1) + (row >> 3)
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const int d = l + 32 * i, e = d & 3;
    B[(d >> 4) * 256 + ((bi & 7) * 4 + (d >> 2 & 3)) * 8 + ((e >> 1) * 2 + (bi >> 3 & 1)) * 2 + (e & 1)] = ff16(v[i]);
  }
}
__global__ void k_iq(AttP a, int M) {  // index queries [row][4 heads][128], one warp each
  const int w = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), r = w >> 2, h = w & 3, l = threadIdx.x & 31;
  if (r >= M) return;
  const Seg s = a.seg[a.rseg[r]];
  const f16* q = a.raw + (size_t)r * a.stride + AR_IQ + h * 128 + l;
  float v[4];
#pragma unroll
  for (int i = 0; i < 4; i++) v[i] = f16f(q[32 * i]);
  rmsn(v, a.iqn);
  rope2(v[0], v[1], s.pos0 + r - s.row0);
#pragma unroll
  for (int i = 0; i < 4; i++) a.iq[((size_t)r * 4 + h) * 128 + l + 32 * i] = ff16(v[i]);
}
struct ScU {
  int seg, row, n, p0, p1;
};  // rows [row, row + n), n <= 4, against the blocks of pages [p0, p1)
__global__ void k_score(AttP a, const ScU* us, int nu) {
  const int w = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), l = threadIdx.x & 31, g = l >> 2, c = l & 3;
  if (w >= nu) return;
  const ScU u = us[w];
  const Seg s = a.seg[u.seg];
  uint2 q[2][8];
#pragma unroll
  for (int t = 0; t < 2; t++)
#pragma unroll
    for (int kb = 0; kb < 8; kb++)
      q[t][kb] = t * 2 + (g >> 2) < u.n ? *(const uint2*)(a.iq + ((size_t)(u.row + t * 2 + (g >> 2)) * 4 + (g & 3)) * 128 + kb * 16 + c * 4)
                                        : make_uint2(0, 0);
  for (int p = u.p0; p < u.p1; p++) {
    const uint4* K = (const uint4*)(a.pool + (size_t)a.pages[s.pg0 + p] * a.page_bytes + a.off + KV_BK) + l;
#pragma unroll
    for (int m = 0; m < 4; m++) {
      float d[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
#pragma unroll
      for (int kb = 0; kb < 8; kb++) {
        const uint4 x = K[m * 256 + kb * 32];
#pragma unroll
        for (int t = 0; t < 2; t++) mma_f16(d[t], x.x, x.y, x.z, x.w, q[t][kb].x, q[t][kb].y);
      }
#pragma unroll
      for (int t = 0; t < 2; t++) {
        float v0 = fmaxf(d[t][0], 0.f) + fmaxf(d[t][1], 0.f), v1 = fmaxf(d[t][2], 0.f) + fmaxf(d[t][3], 0.f);
        v0 += __shfl_xor_sync(~0u, v0, 1);
        v1 += __shfl_xor_sync(~0u, v1, 1);
        const int k = t * 2 + (c >> 1);
        if (!(c & 1) && k < u.n) {
          f16* o = a.sc + (size_t)(u.row - a.row0 + k) * a.maxblk + p * 64 + m * 16 + g;
          o[0] = ff16(v0);
          o[8] = ff16(v1);
        }
      }
    }
  }
}
__global__ __launch_bounds__(256) void k_select(AttP a) {  // the best 512 blocks of a token in ascending order; ties go to earlier blocks
  const int r = blockIdx.x + a.row0, it = threadIdx.x, wv = it >> 5, l = it & 31;
  const Seg s = a.seg[a.rseg[r]];
  const int nb = (s.pos0 + r - s.row0 + 1) / 4;
  uint16_t* out = a.sel + (size_t)r * SELECT;
  if (nb <= SELECT) {
    for (int i = it; i < nb; i += 256) out[i] = i;
    if (it == 0) a.nsel[r] = nb;
    return;
  }
  __shared__ int H[256], C[8][2], TH[2];
  const uint16_t* sc = (const uint16_t*)a.sc + (size_t)(r - a.row0) * a.maxblk;
  auto walk = [&](int n) {
    int acc = 0, b = 255;
    for (; b > 0; b--) {
      if (acc + H[b] >= n) break;
      acc += H[b];
    }
    TH[0] = b;
    TH[1] = n - acc;
  };  // bin that holds the n-th largest, and how many are still wanted from it
  H[it] = 0;
  __syncthreads();
  for (int i = it; i < nb; i += 256) atomicAdd(&H[sc[i] >> 7], 1);
  __syncthreads();
  if (it == 0) walk(SELECT);
  __syncthreads();
  const int hi = TH[0], want = TH[1];
  __syncthreads();
  H[it] = 0;
  __syncthreads();
  for (int i = it; i < nb; i += 256)
    if (sc[i] >> 7 == hi) atomicAdd(&H[sc[i] & 127], 1);
  __syncthreads();
  if (it == 0) walk(want);
  __syncthreads();
  const int thr = hi << 7 | TH[0], ties = TH[1];
  const int n = (nb + 255) / 256 * 32, i0 = wv * n, i1 = min(nb, i0 + n);
  int cg = 0, ce = 0;
  for (int i = i0; i < i1; i += 32) {
    const bool in = i + l < i1;
    const int v = in ? sc[i + l] : 0;
    cg += in && v > thr;
    ce += in && v == thr;
  }
  for (int o = 16; o; o >>= 1) {
    cg += __shfl_xor_sync(~0u, cg, o);
    ce += __shfl_xor_sync(~0u, ce, o);
  }
  if (l == 0) {
    C[wv][0] = cg;
    C[wv][1] = ce;
  }
  __syncthreads();
  int o = 0, e = 0;
  for (int w = 0; w < wv; w++) {
    e += C[w][1];
    o += C[w][0];
  }
  o += min(e, ties);
  const uint32_t below = (1u << l) - 1;
  for (int i = i0; i < i1; i += 32) {
    const bool in = i + l < i1;
    const int v = in ? sc[i + l] : 0;
    const uint32_t me = __ballot_sync(~0u, in && v == thr);
    const bool k = in && (v > thr || (v == thr && e + __popc(me & below) < ties));
    const uint32_t mk = __ballot_sync(~0u, k);
    if (k) out[o + __popc(mk & below)] = i + l;
    e += __popc(me);
    o += __popc(mk);
  }
  if (it == 0) a.nsel[r] = SELECT;
}
// One token and one KV head (Q_PER_KV query heads, 8 warps). Groups of eight chosen blocks (32 positions): first all weights (u8 per group and
// head, times the value scale), then the softmax normaliser, then the weighted values, gated and rounded to int8.
enum { GROUPS = SELECT / 8 + 1 };  // groups of blocks
__global__ __launch_bounds__(256) void k_attn(AttP a, const int* rows, int n_) {
  const int bi = blockIdx.x, kv = bi & 1, ri = bi >> 1;
  if (ri >= n_) return;
  const int r = rows ? rows[ri] : ri, wv = threadIdx.x >> 5, l = threadIdx.x & 31, g = l >> 2, c = l & 3;
  const Seg s = a.seg[a.rseg[r]];
  const int pos = s.pos0 + r - s.row0, nb = (pos + 1) / 4, ns = a.nsel[r], tail = (pos + 1) & 3, n = ns + (tail ? 1 : 0), ng = (n + 7) / 8;
  const uint16_t* sel = a.sel + (size_t)r * SELECT;
  const f16* raw = a.raw + (size_t)r * a.stride + kv * Q_PER_KV * 512;
  __shared__ __align__(16) union {
    uint8_t P[GROUPS][Q_PER_KV][32];
    float O[Q_PER_KV][256];
  } U;
  __shared__ __align__(16) uint8_t LQ[Q_PER_KV][256];
  __shared__ float sq[Q_PER_KV], gm[GROUPS][Q_PER_KV], gw[GROUPS][Q_PER_KV], gz[GROUPS][Q_PER_KV];
  for (int h = wv; h < Q_PER_KV; h += 8) {
    float v[8], m = 0;
#pragma unroll
    for (int i = 0; i < 8; i++) v[i] = f16f(raw[h * 512 + l + 32 * i]);
    rmsn(v, a.qn);
    rope2(v[0], v[1], pos);
#pragma unroll
    for (int i = 0; i < 8; i++) m = fmaxf(m, fabsf(v[i]));
    m = warp_max(m);
    const float f = m > 1e-30f ? 127.f / m : 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) LQ[h][i * 32 + l] = (uint8_t)s8r(v[i] * f);
    if (l == 0) sq[h] = m * (1.f / (127 * 16));
  }
  __syncthreads();
  uint2 q[8];
#pragma unroll
  for (int kb = 0; kb < 8; kb++) q[kb] = *(const uint2*)&LQ[g][kb * 32 + c * 8];
  auto blk = [&](int i) { return i < ns ? (int)sel[i] : i < n ? nb : 0; };
  auto base = [&](int b) { return (const char*)a.pool + (size_t)a.pages[s.pg0 + b / 64] * a.page_bytes + a.off; };
  for (int k = wv; k < ng; k += 8) {
    uint4 A[2][2][4];
    float sk[2][2], sv[2][2];
    bool in[2][2];
#pragma unroll
    for (int m = 0; m < 2; m++)
#pragma unroll
      for (int f = 0; f < 2; f++) {
        const int i = k * 8 + m * 4 + f * 2 + (g >> 2), b = blk(i), j = g & 3;
        const char* P = base(b);
        const uint4* K = (const uint4*)(P + KV_KEY + ((size_t)kv * 64 + (b & 63)) * 1024) + j * 4 + c;
#pragma unroll
        for (int t = 0; t < 4; t++) A[m][f][t] = K[t * 16];
        sk[m][f] = ((const float*)(P + KV_SK))[kv * PG + (b & 63) * 4 + j];
        sv[m][f] = ((const float*)(P + KV_SV))[kv * PG + (b & 63) * 4 + j];
        in[m][f] = i < n && b * 4 + j <= pos;
      }
    int d[2][4];
    float z[2][4];
#pragma unroll
    for (int i = 0; i < 8; i++) ((int*)d)[i] = 0;
#pragma unroll
    for (int m = 0; m < 2; m++)
#pragma unroll
      for (int t = 0; t < 4; t++) {
        const uint4 x = A[m][0][t], y = A[m][1][t];
        mma_s8(d[m], x.x, y.x, x.y, y.y, q[2 * t].x, q[2 * t].y);
        mma_s8(d[m], x.z, y.z, x.w, y.w, q[2 * t + 1].x, q[2 * t + 1].y);
      }
#pragma unroll
    for (int o = 0; o < 2; o++) {
      const int h = 2 * c + o;
      float m = -1e30f;
      const float qs = sq[h];
#pragma unroll
      for (int i = 0; i < 4; i++) {
        float& v = z[i >> 1][(i & 1) * 2 + o];
        v = in[i >> 1][i & 1] ? (float)d[i >> 1][(i & 1) * 2 + o] * sk[i >> 1][i & 1] * qs : -1e30f;
        m = fmaxf(m, v);
      }
      for (int x = 4; x < 32; x <<= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, x));
      float w[4], mx = 0, zs = 0;
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const float v = z[i >> 1][(i & 1) * 2 + o], p = v > -1e29f ? expf(v - m) : 0.f;
        zs += p;
        w[i] = p * sv[i >> 1][i & 1];
        mx = fmaxf(mx, w[i]);
      }
      for (int x = 4; x < 32; x <<= 1) {
        mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, x));
        zs += __shfl_xor_sync(~0u, zs, x);
      }
      const float f = mx > 1e-30f ? 255.f / mx : 0.f;
#pragma unroll
      for (int i = 0; i < 4; i++) U.P[k][h][i * 8 + g] = (uint8_t)s8r(w[i] * f);
      if (g == 0) {
        gm[k][h] = m;
        gw[k][h] = mx * (1.f / 255);
        gz[k][h] = zs;
      }
    }
  }
  __syncthreads();
  if (threadIdx.x < Q_PER_KV) {
    const int h = threadIdx.x;
    float m = -1e30f, z = 0;
    for (int k = 0; k < ng; k++) m = fmaxf(m, gm[k][h]);
    for (int k = 0; k < ng; k++) {
      const float e = expf(gm[k][h] - m);
      z += gz[k][h] * e;
      gw[k][h] *= e;
    }
    gz[0][h] = 1.f / z;
  }
  __syncthreads();
  float o[2][4];
#pragma unroll
  for (int i = 0; i < 8; i++) ((float*)o)[i] = 0.f;
  for (int k0 = 0; k0 < ng; k0 += 4) {
    uint4 A[4][2];
#pragma unroll
    for (int u = 0; u < 4; u++)
      if (k0 + u < ng)
#pragma unroll
        for (int f = 0; f < 2; f++) {
          const int b = blk((k0 + u) * 8 + 2 * c + f);
          A[u][f] = *((const uint4*)(base(b) + KV_VAL + ((size_t)kv * 64 + (b & 63)) * 1024) + wv * 8 + g);
        }
#pragma unroll
    for (int u = 0; u < 4; u++)
      if (k0 + u < ng) {
        const int k = k0 + u;
        const uint4 x = A[u][0], y = A[u][1];
        const uint2 p = *(const uint2*)&U.P[k][g][c * 8];
        int d0[4] = {0, 0, 0, 0}, d1[4] = {0, 0, 0, 0};
        mma_s8u8(d0, x.x, x.y, y.x, y.y, p.x, p.y);
        mma_s8u8(d1, x.z, x.w, y.z, y.w, p.x, p.y);
        const float w0 = gw[k][2 * c], w1 = gw[k][2 * c + 1];
        o[0][0] += d0[0] * w0;
        o[0][1] += d0[1] * w1;
        o[0][2] += d0[2] * w0;
        o[0][3] += d0[3] * w1;
        o[1][0] += d1[0] * w0;
        o[1][1] += d1[1] * w1;
        o[1][2] += d1[2] * w0;
        o[1][3] += d1[3] * w1;
      }
  }
  __syncthreads();
#pragma unroll
  for (int j = 0; j < 2; j++) {
    const int h = 2 * c + j;
    const float iz = gz[0][h];
    float* O = &U.O[h][wv * 32 + g * 4];
    O[0] = o[0][j] * iz;
    O[1] = o[0][2 + j] * iz;
    O[2] = o[1][j] * iz;
    O[3] = o[1][2 + j] * iz;
  }
  __syncthreads();
  for (int i = wv; i < 2 * Q_PER_KV; i += 8) {
    const int h = i >> 1, b = i & 1;
    const float4 z = f16x4(raw + h * 512 + 256 + b * 128 + l * 4), x = ((const float4*)U.O[h])[b * 32 + l];
    const float v[4] = {x.x * sigmoidf(z.x), x.y * sigmoidf(z.y), x.z * sigmoidf(z.z), x.w * sigmoidf(z.w)};
    const int k = (kv * Q_PER_KV + h) * 2 + b;
    const float f = quant128(a.Q + (size_t)ri * (Q_PER_KV * 512) + k * 128, v);
    if (l == 0) a.sQ[(size_t)ri * (Q_PER_KV * 4) + k] = f;
  }
}
