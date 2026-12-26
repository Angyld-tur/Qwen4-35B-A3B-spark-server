// Mixture of experts in NVFP4. Work unit = (expert, up to 32 tokens); blocks pull units from a shared counter.
#pragma once
#include "formats.cuh"

// Per expert (index NE = shared expert): gate and up as A-role W4 tiles, down as B-role W4 tiles.
//  gu:   [exp][2: gate|up][16 tiles][32 kb]{[2 frags][32 lanes][16B],[32 lanes][4B]}   K=2048, 512 rows each
//  down: [exp][64 tiles][8 kb]{[2 halves][32 lanes][16B],[32 lanes][4B]}               K=512, 2048 rows
#define BLK4 1152
struct MoeW {
  const char *gu, *down;
  const float* sc;
};  // sc[exp][4] = 1/gs_gate, 1/gs_up, 1/gs_down, igs_down
struct MoeUnit {
  int e, start, m, xt;
};  // xt: first X4 tile of a gathered (prefill) unit
struct MoeP {
  MoeW w;
  int H, I;  // hidden, intermediate
  const uint32_t* x4;
  const uint32_t* x4s;
  float iigs;  // row-major FP4 activations [M][H/8 words], scales [M][H/64 words], 1/igs
  const MoeUnit* units;
  const int* nunits;
  int* ctr;
  const int* tok;
  const float* prob;  // unit member lists
  float* y;
  int stride;  // residual [M][H]
  __half* acc;  // prefill: half-precision sum of the expert outputs [M][H]
  char* xt;  // gathered X4 tiles for units with more than 32 tokens
};

// SwiGLU, then dynamic NVFP4 quantisation of the intermediate per 16 outputs, stored as A-role fragments
template <int G, int S = 1024>
DV void swiglu_mid(float (&d)[2][2][G][4], const float4 sc, float iigs, int nt, uint8_t* mid, uint8_t* mids) {
  const int lane = threadIdx.x & 31;
  const float fg = sc.x * iigs, fu = sc.y * iigs, gs = sc.w;
  const int r = lane >> 2, c = (lane & 3) * 2;
#pragma unroll
  for (int f = 0; f < 2; f++)
#pragma unroll
    for (int g = 0; g < G; g++)
#pragma unroll
      for (int j = 0; j < 2; j++) {
        float a = silu(d[0][f][g][j] * fg) * (d[1][f][g][j] * fu), b = silu(d[0][f][g][2 + j] * fg) * (d[1][f][g][2 + j] * fu);
        float mx = fmaxf(fabsf(a), fabsf(b));
#pragma unroll
        for (int o = 16; o >= 4; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, o));
        uint32_t s8 = fp8x1(mx * (1.f / 6) * gs);
        if (!s8) s8 = 1;
        float inv = gs / fp8x2_to_f((uint16_t)s8).x;
        a *= inv;
        b *= inv;
        float a2 = __shfl_xor_sync(~0u, a, 4), b2 = __shfl_xor_sync(~0u, b, 4);  // neighbouring row
        const int m = g * 8 + c + j, mf = m >> 4, rr = m & 15, k0 = nt * 32 + f * 16, kb = k0 >> 6;
        uint8_t* q = mid + kb * S + mf * 512;
        if (!(r & 1)) {
          const int ka = (k0 & 63) + r, kc = ka + 8;
          q[((rr & 7) * 4 + ((ka & 31) >> 3)) * 16 + ((ka >> 5) * 2 + (rr >> 3)) * 4 + ((ka & 7) >> 1)] = (uint8_t)fp4x2(a, a2);
          q[((rr & 7) * 4 + ((kc & 31) >> 3)) * 16 + ((kc >> 5) * 2 + (rr >> 3)) * 4 + ((kc & 7) >> 1)] = (uint8_t)fp4x2(b, b2);
        }
        if (r == 0) mids[kb * (S == 1024 ? 128 : S) + ((rr & 7) * 4 + mf * 2 + (rr >> 3)) * 4 + ((k0 & 63) >> 4)] = (uint8_t)s8;
      }
}
template <int MF, int S = 1024, int PF = 1>
DV void down_mma(float (&d)[MF][4][4], const char* wp, const uint8_t* mid, const uint8_t* mids, int KM) {
  const int lane = threadIdx.x & 31;
  for (int kb = 0; kb < KM; kb += PF) {
    uint4 b0[PF], b1[PF], a[PF][MF];
    uint32_t sb[PF], sa[PF];
#pragma unroll
    for (int q = 0; q < PF; q++) {
      const char* b = wp + (kb + q) * BLK4;
      b0[q] = ((const uint4*)b)[lane];
      b1[q] = ((const uint4*)b)[32 + lane];
      sb[q] = ((const uint32_t*)(b + 1024))[lane];
      sa[q] = ((const uint32_t*)(mids + (kb + q) * (S == 1024 ? 128 : S)))[lane];
#pragma unroll
      for (int f = 0; f < MF; f++) a[q][f] = ((const uint4*)(mid + (kb + q) * S))[f * 32 + lane];
    }
#pragma unroll
    for (int q = 0; q < PF; q++) {
#define MD(f)                                                                     \
  {                                                                               \
    const uint4 v = a[q][f];                                                      \
    mma_nvfp4<f, 0>(d[f][0], v.x, v.y, v.z, v.w, b0[q].x, b0[q].y, sa[q], sb[q]); \
    mma_nvfp4<f, 1>(d[f][1], v.x, v.y, v.z, v.w, b0[q].z, b0[q].w, sa[q], sb[q]); \
    mma_nvfp4<f, 2>(d[f][2], v.x, v.y, v.z, v.w, b1[q].x, b1[q].y, sa[q], sb[q]); \
    mma_nvfp4<f, 3>(d[f][3], v.x, v.y, v.z, v.w, b1[q].z, b1[q].w, sa[q], sb[q]); \
  }
      MD(0)
      if constexpr (MF > 1) MD(1)
#undef MD
    }
  }
}
template <int MF>
DV void down_out(const MoeP& p, const MoeUnit& u, float (&d)[MF][4][4], int nt, int m0, float fd) {
  const int lane = threadIdx.x & 31;
  const int r = lane >> 2, odd = lane & 1, n0 = nt * 32 + ((lane & 3) >> 1) * 4;
#pragma unroll
  for (int f = 0; f < MF; f++) {
    const int m = m0 + f * 16 + r + odd * 8;
    const bool ok = m < u.m;
    float* y = nullptr;
    float s = 0;
    if (ok) {
      y = p.y + (size_t)p.tok[u.start + m] * p.stride + n0;
      s = p.prob[u.start + m] * fd;
    }
#pragma unroll
    for (int g = 0; g < 4; g++) {  // even lanes collect row r, odd lanes row r+8, four consecutive outputs each
      float2 mine = odd ? make_float2(d[f][g][2], d[f][g][3]) : make_float2(d[f][g][0], d[f][g][1]);
      float2 give = odd ? make_float2(d[f][g][0], d[f][g][1]) : make_float2(d[f][g][2], d[f][g][3]);
      float2 got;
      got.x = __shfl_xor_sync(~0u, give.x, 1);
      got.y = __shfl_xor_sync(~0u, give.y, 1);
      if (ok) {
        float4 v = odd ? make_float4(got.x * s, got.y * s, mine.x * s, mine.y * s) : make_float4(mine.x * s, mine.y * s, got.x * s, got.y * s);
        red_add4(y + g * 8, v);
      }
    }
  }
}

// Prefill: accumulate in half precision. The buffer stays in L2 next to the streamed weights, unlike the f32 residual.
template <int MF>
DV void down_out_h(const MoeP& p, const MoeUnit& u, float (&d)[MF][4][4], int nt, int m0, float fd) {
  const int lane = threadIdx.x & 31, r = lane >> 2, odd = lane & 1, hi = (lane >> 1) & 1;
#pragma unroll
  for (int f = 0; f < MF; f++) {
    const int m = m0 + f * 16 + r + odd * 8;
    const bool ok = m < u.m;
    const float s = ok ? p.prob[u.start + m] * fd : 0.f;
    __half* y = ok ? p.acc + (size_t)p.tok[u.start + m] * p.stride + nt * 32 : nullptr;
    uint32_t v[4][2];
#pragma unroll
    for (int g = 0; g < 4; g++) {
      const float gx = odd ? d[f][g][0] : d[f][g][2], gy = odd ? d[f][g][1] : d[f][g][3];
      const float a = __shfl_xor_sync(~0u, gx, 1), b = __shfl_xor_sync(~0u, gy, 1);
      v[g][0] = odd ? f2h2(a * s, b * s) : f2h2(d[f][g][0] * s, d[f][g][1] * s);
      v[g][1] = odd ? f2h2(d[f][g][2] * s, d[f][g][3] * s) : f2h2(a * s, b * s);
    }
#pragma unroll
    for (int g = 0; g < 4; g += 2) {  // lanes with hi=0 finish block g, lanes with hi=1 block g+1 (eight outputs each)
      const uint32_t s0 = hi ? v[g][0] : v[g + 1][0], s1 = hi ? v[g][1] : v[g + 1][1], q0 = __shfl_xor_sync(~0u, s0, 2),
                     q1 = __shfl_xor_sync(~0u, s1, 2);
      if (ok) {
        if (hi) red_add8h(y + (g + 1) * 8, q0, q1, v[g + 1][0], v[g + 1][1]);
        else red_add8h(y + g * 8, v[g][0], v[g][1], q0, q1);
      }
    }
  }
}
__global__ void k_acc_add(const __half2* a, float* y, size_t n) {  // y += a
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n / 2; i += (size_t)gridDim.x * blockDim.x) {
    const float2 v = __half22float2(a[i]);
    float2* q = (float2*)y + i;
    const float2 o = *q;
    *q = make_float2(o.x + v.x, o.y + v.y);
  }
}

template <int G>
DV void moe_unit(const MoeP& p, const MoeUnit& u, uint4* sx, uint32_t* sxs, uint8_t* mid, uint8_t* mids) {
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, nw = blockDim.x >> 5;
  const int KB = p.H / 64, KM = p.I / 64, NT = p.I / 32;  // 32, 8, 16
  // gather activations into B-role fragments: sx[kb][half][lane], sxs[kb][lane]
  {
    const int W = KB * 8, tot = u.m * W;
    for (int i = tid; i < tot; i += blockDim.x) {
      int j = i / W, wi = i % W, kb = wi >> 3, q = wi & 7;
      uint32_t v = p.x4[(size_t)p.tok[u.start + j] * W + wi];
      ((uint32_t*)&sx[kb * 64 + (j >> 4) * 32 + (j & 7) * 4 + (q & 3)])[((j >> 3) & 1) * 2 + (q >> 2)] = v;
    }
    const int ts = u.m * KB;
    for (int i = tid; i < ts; i += blockDim.x) {
      int j = i / KB, kb = i % KB;
      sxs[kb * 32 + (j & 7) * 4 + (j >> 3)] = p.x4s[(size_t)p.tok[u.start + j] * KB + kb];
    }
  }
  __syncthreads();
  const float4 sc = ((const float4*)p.w.sc)[u.e];
  for (int nt = wid; nt < NT; nt += nw) {
    float d[2][2][G][4];
#pragma unroll
    for (int i = 0; i < 16 * G; i++) ((float*)d)[i] = 0.f;
    const char* base = p.w.gu + (size_t)u.e * 2 * NT * KB * BLK4;
    const char* wp[2] = {base + (size_t)nt * KB * BLK4, base + (size_t)(NT + nt) * KB * BLK4};
    for (int kb = 0; kb < KB; kb++) {
      uint4 w[2][2];
      uint32_t sa[2];
#pragma unroll
      for (int v = 0; v < 2; v++) {
        const char* b = wp[v] + kb * BLK4;
        w[v][0] = ((const uint4*)b)[lane];
        w[v][1] = ((const uint4*)b)[32 + lane];
        sa[v] = ((const uint32_t*)(b + 1024))[lane];
      }
      uint4 b0 = sx[kb * 64 + lane], b1;
      if (G > 2) b1 = sx[kb * 64 + 32 + lane];
      const uint32_t sb = sxs[kb * 32 + lane];
#pragma unroll
      for (int v = 0; v < 2; v++) {
#define MM(f, TA)                                                                                                       \
  mma_nvfp4<TA, 0>(d[v][f][0], w[v][f].x, w[v][f].y, w[v][f].z, w[v][f].w, b0.x, b0.y, sa[v], sb);                      \
  if constexpr (G > 1) mma_nvfp4<TA, 1>(d[v][f][1], w[v][f].x, w[v][f].y, w[v][f].z, w[v][f].w, b0.z, b0.w, sa[v], sb); \
  if constexpr (G > 2) {                                                                                                \
    mma_nvfp4<TA, 2>(d[v][f][2], w[v][f].x, w[v][f].y, w[v][f].z, w[v][f].w, b1.x, b1.y, sa[v], sb);                    \
    mma_nvfp4<TA, 3>(d[v][f][3], w[v][f].x, w[v][f].y, w[v][f].z, w[v][f].w, b1.z, b1.w, sa[v], sb);                    \
  }
        MM(0, 0) MM(1, 1)
#undef MM
      }
    }
    swiglu_mid<G>(d, sc, p.iigs, nt, mid, mids);
  }
  __syncthreads();
  const int DT = p.H / 32;
  const float fd = sc.z / sc.w;
  const char* db = p.w.down + (size_t)u.e * DT * KM * BLK4;
  constexpr int MF = G > 2 ? 2 : 1;
  for (int nt = wid; nt < DT; nt += nw) {
    float d[MF][4][4];
#pragma unroll
    for (int i = 0; i < 16 * MF; i++) ((float*)d)[i] = 0.f;
    down_mma<MF>(d, db + (size_t)nt * KM * BLK4, mid, mids, KM);
    down_out<MF>(p, u, d, nt, 0, fd);
  }
  __syncthreads();
}

#define UMAX 128  // tokens per unit in the prefill path
// Prefill path in three stages. Units hold up to 128 tokens (4 tiles); the weights of a unit are streamed once per warp
// group: warps that share a weight tile run in lockstep and hit in L1. X4 tiles and the SwiGLU output live in global memory.
__global__ void k_moe_gather(MoeP p, const int2* tiles, const int* ntiles) {  // tiles[t] = {first member, count}
  const int KB = p.H / 64, tot = *ntiles * KB, wid = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
  for (int w = blockIdx.x * nw + wid; w < tot; w += gridDim.x * nw) {
    const int t = w / KB, kb = w % KB, W = KB * 8;
    const int2 tl = tiles[t];
    char* o = p.xt + (size_t)w * BLK4;
    const int cc = lane >> 2, q = lane & 3;
    uint4 v[2];
    int rows[4];
#pragma unroll
    for (int g = 0; g < 4; g++) {
      const int j = g * 8 + cc;
      rows[g] = j < tl.y ? p.tok[tl.x + j] : -1;
    }
#pragma unroll
    for (int h = 0; h < 2; h++) {
      const int r0 = rows[h * 2], r1 = rows[h * 2 + 1];
      const uint32_t *a = p.x4 + (size_t)r0 * W + kb * 8 + q, *b = p.x4 + (size_t)r1 * W + kb * 8 + q;
      v[h].x = r0 < 0 ? 0 : a[0];
      v[h].y = r0 < 0 ? 0 : a[4];
      v[h].z = r1 < 0 ? 0 : b[0];
      v[h].w = r1 < 0 ? 0 : b[4];
    }
    const int js = rows[q];
    const uint32_t sc = js < 0 ? 0x01010101u : p.x4s[(size_t)js * KB + kb];  // lane = col*4 + group
    ((uint4*)o)[lane] = v[0];
    ((uint4*)o)[32 + lane] = v[1];
    ((uint32_t*)(o + 1024))[lane] = sc;
  }
}
template <int STAGE>  // 0: gate/up + SwiGLU -> mid tiles, 1: down + accumulate
__global__ __launch_bounds__(STAGE ? 512 : 256, STAGE ? 1 : 2) void k_moe_big(MoeP p, char* midg) {
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, KB = p.H / 64, KM = p.I / 64, NT = p.I / 32, DT = p.H / 32, SUBS = STAGE ? 4 : 8,
            n = *p.nunits * SUBS;
  __shared__ int cur;
  while (true) {
    if (tid == 0) cur = atomicAdd(p.ctr + STAGE, 1);
    __syncthreads();
    const int it = cur;
    __syncthreads();
    if (it >= n) break;
    const MoeUnit u = p.units[it / SUBS];
    const int sub = it % SUBS, tm = div_up(u.m, 32), wm = tm > 2 ? 4 : tm, wn = (blockDim.x >> 5) / wm, mt = wid % wm;
    if (mt >= tm) continue;
    const float4 sc = ((const float4*)p.w.sc)[u.e];
    const char* mid = midg + (size_t)(u.xt + mt) * KM * BLK4;
    if (STAGE == 0) {
      if (sub * wn >= NT) continue;
      const int nt = sub * wn + wid / wm;
      const char* X = p.xt + (size_t)(u.xt + mt) * KB * BLK4;
      const char* base = p.w.gu + (size_t)u.e * 2 * NT * KB * BLK4;
      float d[2][2][4][4];
#pragma unroll
      for (int i = 0; i < 64; i++) ((float*)d)[i] = 0.f;
      const char* wp[2] = {base + (size_t)nt * KB * BLK4, base + (size_t)(NT + nt) * KB * BLK4};
      constexpr int PF = 2;
      for (int kb = 0; kb < KB; kb += PF) {
        uint4 w[PF][2][2], b0[PF], b1[PF];
        uint32_t sa[PF][2], sb[PF];
#pragma unroll
        for (int q = 0; q < PF; q++) {
          const char* xb = X + (kb + q) * BLK4;
          b0[q] = ((const uint4*)xb)[lane];
          b1[q] = ((const uint4*)xb)[32 + lane];
          sb[q] = ((const uint32_t*)(xb + 1024))[lane];
#pragma unroll
          for (int v = 0; v < 2; v++) {
            const char* b = wp[v] + (kb + q) * BLK4;
            w[q][v][0] = ((const uint4*)b)[lane];
            w[q][v][1] = ((const uint4*)b)[32 + lane];
            sa[q][v] = ((const uint32_t*)(b + 1024))[lane];
          }
        }
#pragma unroll
        for (int q = 0; q < PF; q++)
#pragma unroll
          for (int v = 0; v < 2; v++) {
#define MM(f)                                                                           \
  {                                                                                     \
    const uint4 a = w[q][v][f];                                                         \
    mma_nvfp4<f, 0>(d[v][f][0], a.x, a.y, a.z, a.w, b0[q].x, b0[q].y, sa[q][v], sb[q]); \
    mma_nvfp4<f, 1>(d[v][f][1], a.x, a.y, a.z, a.w, b0[q].z, b0[q].w, sa[q][v], sb[q]); \
    mma_nvfp4<f, 2>(d[v][f][2], a.x, a.y, a.z, a.w, b1[q].x, b1[q].y, sa[q][v], sb[q]); \
    mma_nvfp4<f, 3>(d[v][f][3], a.x, a.y, a.z, a.w, b1[q].z, b1[q].w, sa[q][v], sb[q]); \
  }
            MM(0) MM(1)
#undef MM
          }
      }
      swiglu_mid<4, 1152>(d, sc, p.iigs, nt, (uint8_t*)mid, (uint8_t*)mid + 1024);
    } else {
      const float fd = sc.z / sc.w;
      const char* db = p.w.down + (size_t)u.e * DT * KM * BLK4;
      for (int nt = sub * (DT / 4) + wid / wm; nt < (sub + 1) * (DT / 4); nt += wn) {
        float d[2][4][4];
#pragma unroll
        for (int i = 0; i < 32; i++) ((float*)d)[i] = 0.f;
        down_mma<2, 1152, 4>(d, db + (size_t)nt * KM * BLK4, (const uint8_t*)mid, (const uint8_t*)mid + 1024, KM);
        down_out_h<2>(p, u, d, nt, mt * 32, fd);
      }
    }
  }
}
__global__ __launch_bounds__(512, 1) void k_moe(MoeP p) {
  __shared__ __align__(16) uint4 sx[32 * 64];
  __shared__ uint32_t sxs[32 * 32];
  __shared__ __align__(16) uint8_t mid[8 * 64 * 16];
  __shared__ __align__(4) uint8_t mids[8 * 32 * 4];
  __shared__ int cur;
  const int n = *p.nunits;
  while (true) {
    if (threadIdx.x == 0) cur = atomicAdd(p.ctr, 1);
    __syncthreads();
    const int c = cur;
    __syncthreads();
    if (c >= n) break;
    const MoeUnit u = p.units[c];
    if (u.m <= 8) moe_unit<1>(p, u, sx, sxs, mid, mids);
    else if (u.m <= 16) moe_unit<2>(p, u, sx, sxs, mid, mids);
    else moe_unit<4>(p, u, sx, sxs, mid, mids);
  }
}

// Router: softmax over NE logits, top-8 renormalised; plus the shared expert's sigmoid gate (logit column NE).
__global__ void k_route(const float* logits, int stride, int NE, int M, int* idx, float* w) {
  const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31, m = blockIdx.x * (blockDim.x >> 5) + wid;
  if (m >= M) return;
  const float* l = logits + (size_t)m * stride;
  const int n = NE / 32;
  float v[8];
  for (int i = 0; i < n; i++) v[i] = l[i * 32 + lane];
  float pr[8];
  int id[8];
  for (int t = 0; t < 8; t++) {
    int b = 0;
    for (int i = 1; i < n; i++)
      if (v[i] > v[b]) b = i;
    float best = warp_max(v[b]);
    uint32_t who = __ballot_sync(~0u, v[b] == best);
    int src = __ffs(who) - 1;
    id[t] = __shfl_sync(~0u, b * 32 + lane, src);
    if (lane == src) v[b] = -1e30f;
  }
  if (lane == 0) {
    float s = 0;
    const float top = l[id[0]];
    for (int t = 0; t < 8; t++) {
      pr[t] = expf(l[id[t]] - top);
      s += pr[t];
    }
    for (int t = 0; t < 8; t++) {
      idx[m * 9 + t] = id[t];
      w[m * 9 + t] = pr[t] / s;
    }
    idx[m * 9 + 8] = NE;
    w[m * 9 + 8] = sigmoidf(l[NE]);
  }
}
// Routing and grouping for small batches in one block: M <= 16 rows, one warp each, then an all-pairs grouping.
__global__ void k_route_small(const float* logits, int stride, int NE, int M, int* tok, float* prob, MoeUnit* units, int* nunits, int* ctr) {
  __shared__ int se[160];
  __shared__ float sw[160];
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, n = NE / 32, tot = M * 8;
  if (wid < M) {
    const float* l = logits + (size_t)wid * stride;
    float v[8];
#pragma unroll
    for (int i = 0; i < 8; i++) v[i] = i < n ? l[i * 32 + lane] : -1e30f;
    float pr[8], s = 0;
    int id[8];
#pragma unroll
    for (int t = 0; t < 8; t++) {
      int b = 0;
      float mv = v[0];
#pragma unroll
      for (int i = 1; i < 8; i++)
        if (v[i] > mv) {
          mv = v[i];
          b = i;
        }
      const float best = warp_max(mv);
      const int src = __ffs(__ballot_sync(~0u, mv == best)) - 1;
      id[t] = __shfl_sync(~0u, b * 32 + lane, src);
      pr[t] = best;
      if (lane == src)
#pragma unroll
        for (int i = 0; i < 8; i++)
          if (i == b) v[i] = -1e30f;
    }
    const float top = pr[0];
#pragma unroll
    for (int t = 0; t < 8; t++) {
      pr[t] = expf(pr[t] - top);
      s += pr[t];
    }
    if (lane == 0) {
#pragma unroll
      for (int t = 0; t < 8; t++) {
        se[wid * 8 + t] = id[t];
        sw[wid * 8 + t] = pr[t] / s;
      }
      tok[wid] = wid;
      prob[wid] = sigmoidf(l[NE]);  // shared expert: unit 0
    }
  }
  if (tid == 0) {
    units[0].e = NE;
    units[0].start = 0;
    units[0].m = M;
    *ctr = 0;
  }
  __syncthreads();
  __shared__ int less_[128], same_[128];
  __shared__ uint8_t first_[128];
  if (tid < tot) {
    const int e = se[tid];
    int less = 0, same = 0, before = 0;
    for (int j = 0; j < tot; j++) {
      const int x = se[j];
      less += x < e;
      same += x == e;
      before += x == e && j < tid;
    }
    tok[M + less + before] = tid >> 3;
    prob[M + less + before] = sw[tid];
    less_[tid] = less;
    same_[tid] = same;
    first_[tid] = before == 0;
  }
  __syncthreads();
  if (tid < tot) {
    int rank = 0, total = 0;
    for (int j = 0; j < tot; j++) {
      rank += first_[j] && less_[j] < less_[tid];
      total += first_[j];
    }
    if (first_[tid]) {
      MoeUnit& u = units[1 + rank];
      u.e = se[tid];
      u.start = M + less_[tid];
      u.m = same_[tid];
    }
    if (tid == 0) *nunits = 1 + total;
  }
}
// Counting sort of (token, expert) pairs into per-expert lists, then units of <= 32 tokens. Single block.
__global__ void k_group(const int* idx, const float* w, int M, int NE, int* tok, float* prob, MoeUnit* units, int* nunits, int* ctr, int US,
                        int2* tiles) {
  __shared__ int cnt[260], off[261];
  const int tid = threadIdx.x, tot = M * 9;
  if (tid < 260) cnt[tid] = 0;
  __syncthreads();
  for (int i = tid; i < tot; i += blockDim.x) atomicAdd(&cnt[idx[i]], 1);
  __syncthreads();
  if (tid == 0) {
    int a = 0, n = 0, xt = 0;
    off[0] = 0;
    for (int e = 0; e <= NE; e++) {
      off[e] = a;
      int c = cnt[e], s = a;
      a += c;
      cnt[e] = 0;
      while (c > 0) {
        units[n].e = e;
        units[n].start = s;
        units[n].m = min(c, US);
        units[n].xt = xt;
        if (US > 32)
          for (int q = 0; q < min(c, US); q += 32) {
            tiles[xt + (q >> 5)].x = s + q;
            tiles[xt + (q >> 5)].y = min(32, min(c, US) - q);
          }
        if (US > 32) xt += div_up(min(c, US), 32);
        s += US;
        c -= US;
        n++;
      }
    }
    nunits[0] = n;
    nunits[1] = xt;
    ctr[0] = ctr[1] = 0;
  }
  __syncthreads();
  for (int i = tid; i < tot; i += blockDim.x) {
    int e = idx[i], p = off[e] + atomicAdd(&cnt[e], 1);
    tok[p] = i / 9;
    prob[p] = w[i];
  }
}
