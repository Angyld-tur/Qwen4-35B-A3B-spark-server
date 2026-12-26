// Output head in two stages. A 2-bit rotated copy of the matrix scores the whole vocabulary (a quarter of the bytes); the best rows are scored
// again with the FP8 matrix, so every candidate that reaches the sampler carries the exact value. Only the normaliser uses the rough scores.
#pragma once
#include <algorithm>
#include <vector>
#include "pack.cuh"

// ---- the exact FP8 product: out[M][N] = (X .* sx) (W .* sw)^T; the server uses the matrix only for the candidates (k_exact), the tests for whole rows ----
struct Lin8 {
  const uint4* w;
  const float* sw;
  int N, K;
};  // W8 layout, one scale per row; N and K are multiples of 32
// address of 32-bit word wi of token m in X8 layout with KB k-blocks
DV size_t x8_word(int m, int wi, int KB) {
  const int kb = wi >> 3, q = wi & 7;
  return ((size_t)(m >> 5) * KB + kb) * 256 + (((m >> 4) & 1) * 32 + (m & 7) * 4 + (q & 3)) * 4 + ((m >> 3) & 1) * 2 + (q >> 2);
}
// One row of H floats per block, rounded to FP8 with one scale per row.
__global__ void k_quant8(const float* x, int H, int M, uint32_t* x8, float* sx) {
  __shared__ float red[32];
  const int m = blockIdx.x;
  if (m >= M) return;
  const int tid = threadIdx.x, W = H / 4, nt = blockDim.x;
  const float4* src = (const float4*)(x + (size_t)m * H);
  float mx = 0;
  for (int i = tid; i < W; i += nt) {
    const float4 v = src[i];
    mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
  }
  mx = warp_max(mx);
  if (!(tid & 31)) red[tid >> 5] = mx;
  __syncthreads();
  mx = 1e-12f;
  for (int w = 0; w < (nt >> 5); w++) mx = fmaxf(mx, red[w]);
  const float iv = 448.f / mx;
  if (tid == 0) sx[m] = mx * (1.f / 448);
  for (int i = tid; i < W; i += nt) {
    const float4 v = src[i];
    x8[x8_word(m, i, H / 32)] = fp8x4(v.x * iv, v.y * iv, v.z * iv, v.w * iv);
  }
}
// MG: token groups of 8 columns per warp tile (1..4); PF: k-blocks loaded ahead of use.
template <int MG, int PF>
__global__ void k_lin8(Lin8 L, const uint4* x, const float* sx, float* out, int M) {
  const int KB = L.K / 32, tN = L.N / 32, tM = div_up(M, 32);
  const int bM = tM >= 4 ? 4 : (tM >= 2 ? 2 : 1), warps = blockDim.x / 32, bN = warps / bM;
  const int nbM = div_up(tM, bM), wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int nt = (blockIdx.x / nbM) * bN + wid / bM, mt = (blockIdx.x % nbM) * bM + wid % bM;
  if (nt >= tN || mt >= tM) return;
  float d[2][MG][4];
#pragma unroll
  for (int f = 0; f < 2; f++)
#pragma unroll
    for (int g = 0; g < MG; g++)
#pragma unroll
      for (int i = 0; i < 4; i++) d[f][g][i] = 0.f;
  const uint4* W = L.w + (size_t)nt * KB * 64 + lane;
  const uint4* X = x + (size_t)mt * KB * 64 + lane;
  for (int kb = 0; kb < KB; kb += PF) {
    uint4 w[PF][2], xx[PF][2];
#pragma unroll
    for (int p = 0; p < PF; p++) {
      w[p][0] = W[(kb + p) * 64];
      w[p][1] = W[(kb + p) * 64 + 32];
      xx[p][0] = X[(kb + p) * 64];
      if (MG > 2) xx[p][1] = X[(kb + p) * 64 + 32];
    }
#pragma unroll
    for (int p = 0; p < PF; p++)
#pragma unroll
      for (int f = 0; f < 2; f++) {
        uint4 a = w[p][f];
#pragma unroll
        for (int g = 0; g < MG; g++) {
          uint4 b = xx[p][g >> 1];
          mma_f8(d[f][g], a.x, a.y, a.z, a.w, (g & 1) ? b.z : b.x, (g & 1) ? b.w : b.y);
        }
      }
  }
  const int r = lane >> 2, c = (lane & 3) * 2;
#pragma unroll
  for (int f = 0; f < 2; f++) {
    int n0 = nt * 32 + f * 16 + r;
    float s0 = L.sw[n0], s1 = L.sw[n0 + 8];
#pragma unroll
    for (int g = 0; g < MG; g++)
#pragma unroll
      for (int j = 0; j < 2; j++) {
        int m = mt * 32 + g * 8 + c + j;
        if (m >= M) continue;
        float s = sx[m], v0 = d[f][g][j] * s0 * s, v1 = d[f][g][2 + j] * s1 * s;
        size_t o = (size_t)m * L.N;
        out[o + n0] = v0;
        out[o + n0 + 8] = v1;
      }
  }
}
// Many rows: warp tiles of (32*NT) x (32*MT), BN x BM warps per block; block k+1 is loaded while block k is multiplied.
template <int NT, int MT, int BN, int BM, int U>
__global__ void k_lin8_big(Lin8 L, const uint4* x, const float* sx, float* out, int M) {
  const int KB = L.K / 32, tN = L.N / 32, tM = div_up(M, 32), wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int nbM = div_up(tM, BM * MT), nt0 = (blockIdx.x / nbM) * BN * NT + (wid / BM) * NT, mt0 = (blockIdx.x % nbM) * BM * MT + (wid % BM) * MT;
  if (nt0 >= tN || mt0 >= tM) return;
  float d[NT][2][MT][4][4];
#pragma unroll
  for (int i = 0; i < 32 * NT * MT; i++) ((float*)d)[i] = 0.f;
  struct Blk {
    uint4 a[U][NT][2], b[U][MT][2];
  } c[2];  // U k-blocks of 32 per step; K must be a multiple of 32 U
  auto load = [&](Blk& q, int kb) {
#pragma unroll
    for (int u = 0; u < U; u++) {
#pragma unroll
      for (int i = 0; i < NT; i++) {
        const uint4* a = L.w + ((size_t)min(nt0 + i, tN - 1) * KB + kb + u) * 64 + lane;
        q.a[u][i][0] = a[0];
        q.a[u][i][1] = a[32];
      }
#pragma unroll
      for (int i = 0; i < MT; i++) {
        const uint4* b = x + ((size_t)min(mt0 + i, tM - 1) * KB + kb + u) * 64 + lane;
        q.b[u][i][0] = b[0];
        q.b[u][i][1] = b[32];
      }
    }
  };
  auto mul = [&](const Blk& q) {
#pragma unroll
    for (int u = 0; u < U; u++)
#pragma unroll
      for (int i = 0; i < NT; i++)
#pragma unroll
        for (int f = 0; f < 2; f++) {
          const uint4 a = q.a[u][i][f];
#pragma unroll
          for (int j = 0; j < MT; j++)
#pragma unroll
            for (int g = 0; g < 4; g++) {
              const uint4 b = q.b[u][j][g >> 1];
              const uint32_t p = (g & 1) ? b.z : b.x, v = (g & 1) ? b.w : b.y;
              mma_f8(d[i][f][j][g], a.x, a.y, a.z, a.w, p, v);
            }
        }
  };
  load(c[0], 0);
  int kb = U;
  for (; kb + U < KB; kb += 2 * U) {
    load(c[1], kb);
    mul(c[0]);
    load(c[0], kb + U);
    mul(c[1]);
  }
  if (kb < KB) {
    load(c[1], kb);
    mul(c[0]);
    mul(c[1]);
  } else mul(c[0]);
  const int r = lane >> 2, cc = (lane & 3) * 2;
#pragma unroll
  for (int i = 0; i < NT; i++)
    if (nt0 + i < tN)
#pragma unroll
      for (int f = 0; f < 2; f++) {
        const int n0 = (nt0 + i) * 32 + f * 16 + r;
        const float s0 = L.sw[n0], s1 = L.sw[n0 + 8];
#pragma unroll
        for (int j = 0; j < MT; j++)
#pragma unroll
          for (int g = 0; g < 4; g++)
#pragma unroll
            for (int z = 0; z < 2; z++) {
              const int m = (mt0 + j) * 32 + g * 8 + cc + z;
              if (m >= M) continue;
              const float s = sx[m], v0 = d[i][f][j][g][z] * s0 * s, v1 = d[i][f][j][g][2 + z] * s1 * s;
              const size_t o = (size_t)m * L.N;
              out[o + n0] = v0;
              out[o + n0 + 8] = v1;
            }
      }
}
inline void run_lin8(const Lin8& L, const uint4* x, const float* sx, float* out, int M, cudaStream_t st) {
  if (M >= 64) {
    k_lin8_big<2, 2, 2, 2, 2><<<div_up(M, 128) * div_up(L.N, 128), 128, 0, st>>>(L, x, sx, out, M);
    return;
  }
  const int tM = div_up(M, 32), bM = tM >= 2 ? 2 : 1, grid = div_up(tM, bM) * div_up(L.N / 32, 16 / bM);
  if (M <= 8) k_lin8<1, 4><<<grid, 512, 0, st>>>(L, x, sx, out, M);
  else if (M <= 16) k_lin8<2, 2><<<grid, 512, 0, st>>>(L, x, sx, out, M);
  else k_lin8<4, 2><<<grid, 512, 0, st>>>(L, x, sx, out, M);
}

// ---- the first look ----
#define ROT 1024  // columns per Hadamard block

struct Head2 {
  const uint32_t* w = nullptr;
  const float* sw;
  int N, K;
};  // W8 layout with 2 bits per value: bit 0 magnitude (1 or 3), bit 1 sign
// fixed pseudo-random sign of column k
DV float rot_sign(int k) {
  uint32_t x = (uint32_t)k * 0x9E3779B9u;
  x ^= x >> 15;
  x *= 0x85EBCA6Bu;
  return (x >> 31) ? -1.f : 1.f;
}
// Walsh-Hadamard transform of ROT values in shared memory, 256 threads
DV void fwht(float* s) {
  const int t = threadIdx.x;
  for (int h = 1; h < ROT; h <<= 1) {
#pragma unroll
    for (int q = 0; q < ROT / 512; q++) {
      const int i = t + q * 256, a = ((i & ~(h - 1)) << 1) | (i & (h - 1));
      const float x = s[a], y = s[a + h];
      s[a] = x + y;
      s[a + h] = x - y;
    }
    __syncthreads();
  }
}
__global__ void k_rot(const float* x, int H, float* y) {  // rows of H floats; one block per row and ROT columns, 256 threads
  __shared__ float s[ROT];
  const int nb = H / ROT, r = blockIdx.x / nb, b = blockIdx.x % nb, t = threadIdx.x;
  const float* p = x + (size_t)r * H + b * ROT;
  float* o = y + (size_t)r * H + b * ROT;
  for (int i = t; i < ROT; i += 256) s[i] = p[i] * rot_sign(b * ROT + i);
  __syncthreads();
  fwht(s);
  for (int i = t; i < ROT; i += 256) o[i] = s[i] * (1.f / 32);
}
// one block per matrix row, 256 threads: rotate, quantise to -3, -1, 1, 3 times a step
__global__ void k_head2_pack(const uint8_t* w8, const float* sw8, int row0, int K, uint32_t* w, float* sw) {
  __shared__ float s[ROT];
  __shared__ float red[2][8];
  const int r = row0 + blockIdx.x, KB = K / 32, t = threadIdx.x;
  const float f = sw8[r];
  float ss = 0;
  for (int k = t; k < K; k += 256) {
    const float v = fp8x2_to_f(w8[w8_byte(r, k, KB)]).x * f;
    ss += v * v;
  }
  ss = warp_sum(ss);
  if (!(t & 31)) red[0][t >> 5] = ss;
  __syncthreads();
  ss = 0;
  for (int i = 0; i < 8; i++) ss += red[0][i];
  const float step = 0.5f * 0.996f * sqrtf(ss / K) + 1e-20f;
  float num = 0, den = 0;  // levels are step * (-3, -1, 1, 3)
  for (int b = 0; b < K / ROT; b++) {
    for (int i = t; i < ROT; i += 256) s[i] = fp8x2_to_f(w8[w8_byte(r, b * ROT + i, KB)]).x * f * rot_sign(b * ROT + i);
    __syncthreads();
    fwht(s);
    for (int i = t; i < ROT; i += 256) {
      const float v = s[i] * (1.f / 32);
      const uint32_t big = fabsf(v) > 2 * step, neg = v < 0;
      const float q = (big ? 3.f : 1.f) * (neg ? -1.f : 1.f);
      num += v * q;
      den += q * q;
      const size_t at = w8_byte(r, b * ROT + i, KB);
      atomicOr(w + (at >> 4), (big | neg << 1) << ((at & 15) * 2));
    }
    __syncthreads();
  }
  num = warp_sum(num);
  den = warp_sum(den);
  if (!(t & 31)) {
    red[0][t >> 5] = num;
    red[1][t >> 5] = den;
  }
  __syncthreads();
  if (!t) {
    num = den = 0;
    for (int i = 0; i < 8; i++) {
      num += red[0][i];
      den += red[1][i];
    }
    sw[r] = num / den;
  }
}
// 16 values of 2 bits -> FP8
DV uint4 head2_fp8(uint32_t c) {
  auto e = [](uint32_t b) {
    b = (b | b << 12) & 0x000F000Fu;
    b = (b | b << 6) & 0x03030303u;
    return 0x38383838u + (b & 0x01010101u) * 12u + ((b & 0x02020202u) << 6);
  };
  return make_uint4(e(c & 255), e(c >> 8 & 255), e(c >> 16 & 255), e(c >> 24));
}
// as k_lin8, MG groups of 8 activation rows per warp tile
template <int MG, int PF>
__global__ void k_head2(Head2 L, const uint4* x, const float* sx, float* out, int M) {
  const int KB = L.K / 32, tN = L.N / 32, tM = div_up(M, 32), wid = threadIdx.x >> 5, lane = threadIdx.x & 31,
            w = blockIdx.x * (blockDim.x >> 5) + wid, mt = w % tM, nt = w / tM;
  if (nt >= tN) return;
  float d[2][MG][4];
#pragma unroll
  for (int i = 0; i < 8 * MG; i++) ((float*)d)[i] = 0.f;
  const uint32_t* W = L.w + (size_t)nt * KB * 64 + lane;
  const uint4* X = x + (size_t)mt * KB * 64 + lane;
  uint32_t c[PF][2], n[PF][2];
#pragma unroll
  for (int p = 0; p < PF; p++) {
    c[p][0] = W[p * 64];
    c[p][1] = W[p * 64 + 32];
  }
  for (int kb = 0; kb < KB; kb += PF) {
    const bool more = kb + PF < KB;
    uint4 b[PF][2];
#pragma unroll
    for (int p = 0; p < PF; p++) {
      if (more) {
        n[p][0] = W[(kb + PF + p) * 64];
        n[p][1] = W[(kb + PF + p) * 64 + 32];
      }
      b[p][0] = X[(kb + p) * 64];
      if (MG > 2) b[p][1] = X[(kb + p) * 64 + 32];
    }
#pragma unroll
    for (int p = 0; p < PF; p++)
#pragma unroll
      for (int f = 0; f < 2; f++) {
        const uint4 a = head2_fp8(c[p][f]);
#pragma unroll
        for (int g = 0; g < MG; g++) {
          const uint4 q = b[p][g >> 1];
          mma_f8(d[f][g], a.x, a.y, a.z, a.w, (g & 1) ? q.z : q.x, (g & 1) ? q.w : q.y);
        }
        c[p][f] = n[p][f];
      }
  }
  const int r = lane >> 2, cc = (lane & 3) * 2;
#pragma unroll
  for (int f = 0; f < 2; f++) {
    const int n0 = nt * 32 + f * 16 + r;
    const float s0 = L.sw[n0], s1 = L.sw[n0 + 8];
#pragma unroll
    for (int g = 0; g < MG; g++)
#pragma unroll
      for (int j = 0; j < 2; j++) {
        const int m = mt * 32 + g * 8 + cc + j;
        if (m >= M) continue;
        float* o = out + (size_t)m * L.N + n0;
        o[0] = d[f][g][j] * s0 * sx[m];
        o[8] = d[f][g][2 + j] * s1 * sx[m];
      }
  }
}
inline void run_head2(const Head2& L, const uint4* x, const float* sx, float* out, int M, cudaStream_t st) {
  const int grid = div_up(L.N / 32 * div_up(M, 32), 8);
  if (M <= 8) k_head2<1, 8><<<grid, 256, 0, st>>>(L, x, sx, out, M);
  else if (M <= 16) k_head2<2, 8><<<grid, 256, 0, st>>>(L, x, sx, out, M);
  else k_head2<4, 4><<<grid, 256, 0, st>>>(L, x, sx, out, M);
}

// ---- candidates: per row, chunk maxima -> threshold -> candidate list (superset of the top K) and log-sum-exp ----
#define LCH 256  // values per chunk
#define MAXCAND 2048
struct TopOut {
  int n;
  float lse, max, thr;
  int id[MAXCAND];
  float v[MAXCAND];
};
__global__ void k_chunkmax(const float* l, int V, int R, float* cm) {  // blockDim 256: one chunk per block-iteration
  const int nc = V / LCH;
  const size_t tot = (size_t)nc * R;
  const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
  for (size_t w = (size_t)blockIdx.x * (blockDim.x >> 5) + wid; w < tot; w += (size_t)gridDim.x * (blockDim.x >> 5)) {
    const float* p = l + (w / nc) * V + (w % nc) * LCH;
    float m = -1e30f;
#pragma unroll
    for (int j = 0; j < 2; j++) {
      float4 a = ((const float4*)p)[j * 32 + lane];
      m = fmaxf(m, fmaxf(fmaxf(a.x, a.y), fmaxf(a.z, a.w)));
    }
    m = warp_max(m);
    if (lane == 0) cm[w] = m;
  }
}
__global__ void k_thresh(const float* cm, int V, int K, TopOut* out) {  // one block per row: K-th largest chunk maximum
  const int nc = V / LCH;
  const float* c = cm + (size_t)blockIdx.x * nc;
  TopOut* o = out + blockIdx.x;
  float b = 1e30f, m = -1e30f;
  for (int i = threadIdx.x; i < nc; i += blockDim.x) {
    float v = c[i];
    m = fmaxf(m, v);
    int r = 0;
    for (int j = 0; j < nc; j++) r += c[j] > v;
    if (r < K) b = fminf(b, v);
  }
  m = warp_max(m);
  b = -warp_max(-b);
  __shared__ float rb[32], rm[32];
  if ((threadIdx.x & 31) == 0) {
    rb[threadIdx.x >> 5] = b;
    rm[threadIdx.x >> 5] = m;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int i = 0; i < blockDim.x / 32; i++) {
      b = fminf(b, rb[i]);
      m = fmaxf(m, rm[i]);
    }
    o->n = 0;
    o->lse = 0;
    o->max = m;
    o->thr = b;
  }
}
__global__ void k_cands(const float* l, int V, int R, TopOut* out) {
  const int nr = gridDim.x / R, row = blockIdx.x / nr, part = blockIdx.x % nr;
  if (row >= R) return;
  TopOut* o = out + row;
  const float thr = o->thr, mx = o->max;
  const float* p = l + (size_t)row * V;
  float s = 0;
  for (int i = part * blockDim.x + threadIdx.x; i < V; i += nr * blockDim.x) {
    const float v = p[i];
    s += expf(v - mx);
    if (v >= thr) {
      int k = atomicAdd(&o->n, 1);
      if (k < MAXCAND) {
        o->id[k] = i;
        o->v[k] = v;
      }
    }
  }
  s = warp_sum(s);
  if ((threadIdx.x & 31) == 0) atomicAdd(&o->lse, s);
}
// best candidates of R rows of V logits, copied to the host: at least the top K of every row; cm: scratch for R * V / LCH chunk maxima
inline void run_cands(const float* l, int V, int R, int K, float* cm, TopOut* top, TopOut* host, cudaStream_t st) {
  k_chunkmax<<<std::min(192, div_up(R * (V / LCH), 8)), 256, 0, st>>>(l, V, R, cm);
  k_thresh<<<R, 512, 0, st>>>(cm, V, K, top);
  k_cands<<<R * 16, 512, 0, st>>>(l, V, R, top);
  if (host) CK(cudaMemcpyAsync(host, top, R * sizeof(TopOut), cudaMemcpyDeviceToHost, st));
}

// ---- the second look ----
// Exact scores of the listed rows, then maximum and normaliser again. One block of 256 threads per activation row and part; a warp takes every nw-th candidate.
__global__ void k_exact(Lin8 L, const uint32_t* x, const float* sx, int R, TopOut* out) {
  const int np = gridDim.x / R, m = blockIdx.x / np, KB = L.K / 32, wid = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = np * (blockDim.x >> 5);
  if (m >= R) return;
  TopOut* o = out + m;
  const int n = min(o->n, MAXCAND);
  const uint8_t* W = (const uint8_t*)L.w;
  for (int j = (blockIdx.x % np) * (blockDim.x >> 5) + wid; j < n; j += nw) {
    const int id = o->id[j];
    float s = 0;
    for (int k = lane * 4; k < L.K; k += 128) {
      const uint32_t a = *(const uint32_t*)(W + w8_byte(id, k, KB)), b = x[x8_word(m, k >> 2, KB)];
      const float2 a0 = fp8x2_to_f((uint16_t)a), a1 = fp8x2_to_f((uint16_t)(a >> 16)), b0 = fp8x2_to_f((uint16_t)b),
                   b1 = fp8x2_to_f((uint16_t)(b >> 16));
      s += a0.x * b0.x + a0.y * b0.y + a1.x * b1.x + a1.y * b1.y;
    }
    s = warp_sum(s) * L.sw[id] * sx[m];
    if (!lane) o->v[j] = s;
  }
}
__global__ void k_renorm(const float* rough, int V, TopOut* out) {  // one block of 256 threads per row
  TopOut* o = out + blockIdx.x;
  const float* p = rough + (size_t)blockIdx.x * V;
  const int n = min(o->n, MAXCAND), t = threadIdx.x;
  __shared__ float red[2][8];
  const float old = o->max;
  float mx = -1e30f;
  for (int i = t; i < n; i += 256) mx = fmaxf(mx, o->v[i]);
  mx = warp_max(mx);
  if (!(t & 31)) red[0][t >> 5] = mx;
  __syncthreads();
  for (int i = 0; i < 8; i++) mx = fmaxf(mx, red[0][i]);
  float a = 0, b = 0;
  for (int i = t; i < n; i += 256) {
    a += expf(o->v[i] - mx);
    b += expf(p[o->id[i]] - old);
  }
  a = warp_sum(a);
  b = warp_sum(b);
  if (!(t & 31)) {
    red[0][t >> 5] = a;
    red[1][t >> 5] = b;
  }
  __syncthreads();
  if (!t) {
    a = b = 0;
    for (int i = 0; i < 8; i++) {
      a += red[0][i];
      b += red[1][i];
    }
    o->lse = a + fmaxf(0.f, o->lse - b) * expf(old - mx);
    o->max = mx;
  }
}

// ---- rows of the draft head ----
struct DraftOut {
  int tok;
  float p;
};
// Rows of the draft head. It is read once per draft pass, so it holds only the first ND ids (the frequent ones), the special tokens at the end
// of the vocabulary and, in the rows after those, the rare tokens that occur in the texts being worked on; new ones replace the oldest.
struct HeadRows {
  static constexpr int ND = 24576, CAP = 8192, PIN = 512, ROWS = ND + CAP;
  std::vector<int> id, at;
  int n = 0, next = PIN;
  std::vector<int2> todo;  // todo: {token, row} still to be copied
  void init(int V) {
    id.assign(CAP, 0);
    at.assign(V, -1);
    std::vector<int> t(PIN);
    for (int i = 0; i < PIN; i++) t[i] = V - PIN + i;
    seen(t.data(), PIN);
  }
  void seen(const int* t, int k) {
    for (int i = 0; i < k; i++)
      if (t[i] >= ND && at[t[i]] < 0 && todo.size() < CAP - PIN) {
        int r = n;
        if (n < CAP) n++;
        else {
          r = next;
          next = next + 1 < CAP ? next + 1 : PIN;
          at[id[r]] = -1;
        }
        id[r] = t[i];
        at[t[i]] = r;
        todo.push_back(make_int2(t[i], ND + r));
      }
  }
  int rows() const { return ND + div_up(n, LCH) * LCH; }
  DraftOut pick(TopOut& t) const {  // turns rows into token ids; returns the best draft and its probability
    int k = 0;
    const int c = std::min(t.n, (int)MAXCAND);
    for (int j = 0; j < c; j++) {
      if (t.id[j] >= ND) t.id[j] = id[t.id[j] - ND];
      if (t.v[j] > t.v[k] || (t.v[j] == t.v[k] && t.id[j] < t.id[k])) k = j;
    }
    return {t.id[k], 1.f / t.lse};
  }
};
