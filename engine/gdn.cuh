// Gated DeltaNet recurrence: 16 key heads, each shared by two neighbouring value heads (32), sigmoid output gate, f16 inputs, int8 output.
//
// One block owns one (sequence, value head): the 128x128 state lives in registers (512 threads x 32 floats).
// Speculative decoding needs rollback: a forward with T <= TD tokens never commits them. It stores the per-token
// rank-1 updates (k, d, decay) as "pending"; the next forward replays only the accepted ones while it loads the
// state anyway. So a rejected draft costs no state copy.
#pragma once
#include "dense.cuh"
#define TD 16  // max tokens per sequence in an uncommitted (decode) forward

struct GdnSeg {  // one sequence segment in the batch (shared by all layers)
  int row0, T;  // rows [row0,row0+T) of the batch
  int npend, histoff;  // accepted tokens of the previous forward to replay; row offset of the conv window
  int commit, pad;  // 1: fold all T tokens into the state (prefill)
  float4* S;  // [layer][HV][8][512]
  const f16* hist_in;
  f16* hist_out;  // [layer][3+TD][qkv]
  const float* pend_in;
  float* pend_out;  // [layer]{k[TD][HK][128], d[TD][HV][128], g[TD][HV]}
};
HD size_t gdn_pend_floats(int HK, int HV) { return (size_t)TD * (HK * 128 + HV * 128 + HV); }
struct GdnP {
  int HK, HV, gl, stride;  // gl: index among GDN layers; stride of raw rows
  const f16* raw;  // [M][stride] = q|k|v|z|b|a
  const float* conv;  // [qkv][4]
  const float *A, *dt, *nw;  // decay rate[HV], dt_bias[HV], norm weight[128]
  uint8_t* Q;
  float* sQ;  // [M][HV*128] int8, [M][HV]
};
#define GCH 16
// which key head a value head uses, and which value head writes the key head's rows
#define KEYHEAD(hv) ((hv) >> 1)
#define KEYOWN(hv) (!((hv) & 1))
__global__ void k_gdn(GdnP p, const GdnSeg* segs) {
  const int hv = blockIdx.x % p.HV;
  const GdnSeg s = segs[blockIdx.x / p.HV];
  const int hk = KEYHEAD(hv), qkv = (2 * p.HK + p.HV) * 128;
  const size_t po = p.gl * gdn_pend_floats(p.HK, p.HV), ho = (size_t)p.gl * (3 + TD) * qkv, dk = (size_t)TD * p.HK * 128,
               dg = dk + (size_t)TD * p.HV * 128;
  const float *pk_in = s.pend_in + po, *pd_in = pk_in + dk, *pg_in = pk_in + dg;
  float *pk_out = s.pend_out + po, *pd_out = pk_out + dk, *pg_out = pk_out + dg;
  const f16* hist_in = s.hist_in + ho;
  f16* hist_out = s.hist_out + ho;
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, ks = lane >> 2, vi = wid * 8 + (lane & 3) * 2;
  __shared__ float sk[GCH][128], sq[GCH][128], sv[GCH][128], so[GCH][128];
  __shared__ float sb[GCH], sg[GCH], skq[GCH];
  float4 S[8];
  float4* Sg = s.S + ((size_t)p.gl * p.HV + hv) * 4096 + tid;
#pragma unroll
  for (int j = 0; j < 8; j++) S[j] = Sg[j * 512];
  for (int n = 0; n < s.npend; n++) {
    const float4* k4 = (const float4*)(pk_in + ((size_t)n * p.HK + hk) * 128) + ks * 4;
    float2 d = *(const float2*)(pd_in + ((size_t)n * p.HV + hv) * 128 + vi);
    float g = pg_in[n * p.HV + hv];
#pragma unroll
    for (int i = 0; i < 4; i++) {
      float4 k = k4[i];
      float4 &a = S[i * 2], &b = S[i * 2 + 1];
      a.x = a.x * g + k.x * d.x;
      a.y = a.y * g + k.x * d.y;
      a.z = a.z * g + k.y * d.x;
      a.w = a.w * g + k.y * d.y;
      b.x = b.x * g + k.z * d.x;
      b.y = b.y * g + k.z * d.y;
      b.z = b.z * g + k.w * d.x;
      b.w = b.w * g + k.w * d.y;
    }
  }
  if (!s.commit && s.npend)
#pragma unroll
    for (int j = 0; j < 8; j++) Sg[j * 512] = S[j];
  // conv window: thread d<384 owns one dim of q (0), k (1) or v (2)
  const int ty = tid >> 7, dd = tid & 127;
  const int dim = ty == 0 ? hk * 128 + dd : ty == 1 ? (p.HK + hk) * 128 + dd : (2 * p.HK + hv) * 128 + dd;
  const bool own = ty == 2 || (ty < 2 && KEYOWN(hv));
  float w0 = 0, w1 = 0, w2 = 0, c0 = 0, c1 = 0, c2 = 0, c3 = 0;
  f16 l0 = 0, l1 = 0, l2 = 0;
  if (ty < 3) {
    l0 = hist_in[(size_t)s.histoff * qkv + dim];
    l1 = hist_in[(size_t)(s.histoff + 1) * qkv + dim];
    l2 = hist_in[(size_t)(s.histoff + 2) * qkv + dim];
    w0 = f16f(l0);
    w1 = f16f(l1);
    w2 = f16f(l2);
    if (own && !s.commit) {
      hist_out[dim] = l0;
      hist_out[qkv + dim] = l1;
      hist_out[2 * (size_t)qkv + dim] = l2;
    }
    const float4 c = ((const float4*)p.conv)[dim];
    c0 = c.x;
    c1 = c.y;
    c2 = c.z;
    c3 = c.w;
  }
  float G = 1.f;
  for (int t0 = 0; t0 < s.T; t0 += GCH) {
    const int nt = min(GCH, s.T - t0);
    if (ty < 3) {
      float* dst = ty == 0 ? &sq[0][dd] : ty == 1 ? &sk[0][dd] : &sv[0][dd];
      const f16* rp = p.raw + (size_t)(s.row0 + t0) * p.stride + dim;
      f16 rw[GCH];  // issue all loads before the first use: one global round trip per chunk
#pragma unroll
      for (int t = 0; t < GCH; t++)
        if (t < nt) rw[t] = rp[(size_t)t * p.stride];
#pragma unroll
      for (int t = 0; t < GCH; t++)
        if (t < nt) {
          const f16 raw = rw[t];
          const float x = f16f(raw);
          if (own && !s.commit) hist_out[(size_t)(3 + t) * qkv + dim] = raw;
          dst[t * 128] = silu(c0 * w0 + c1 * w1 + c2 * w2 + c3 * x);
          w0 = w1;
          w1 = w2;
          w2 = x;
          l0 = l1;
          l1 = l2;
          l2 = raw;
        }
    } else if (dd < nt) {
      const f16* ab = p.raw + (size_t)(s.row0 + t0 + dd) * p.stride + qkv + p.HV * 128;
      sb[dd] = sigmoidf(f16f(ab[hv]));
      float a = f16f(ab[p.HV + hv]) + p.dt[hv];
      sg[dd] = expf(-p.A[hv] * (a > 20.f ? a : log1pf(expf(a))));
    }
    __syncthreads();
    if (wid < nt) {  // l2 norm of q,k and k.q for token wid
      float4 q = ((float4*)sq[wid])[lane], k = ((float4*)sk[wid])[lane];
      float nq = warp_sum(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w), nk = warp_sum(k.x * k.x + k.y * k.y + k.z * k.z + k.w * k.w);
      float iq = rsqrtf(nq + 1e-6f) * 0.08838834764831845f, ik = rsqrtf(nk + 1e-6f);
      q.x *= iq;
      q.y *= iq;
      q.z *= iq;
      q.w *= iq;
      k.x *= ik;
      k.y *= ik;
      k.z *= ik;
      k.w *= ik;
      ((float4*)sq[wid])[lane] = q;
      ((float4*)sk[wid])[lane] = k;
      float kq = warp_sum(q.x * k.x + q.y * k.y + q.z * k.z + q.w * k.w);
      if (lane == 0) skq[wid] = kq;
      if (!s.commit) {
        if (KEYOWN(hv)) ((float4*)(pk_out + ((size_t)wid * p.HK + hk) * 128))[lane] = k;
        if (lane == 0) pg_out[wid * p.HV + hv] = sg[wid];
      }
    }
    __syncthreads();
    for (int t = 0; t < nt; t++) {
      float4 k[4], q[4];
      float a0 = 0, a1 = 0, b0 = 0, b1 = 0;
#pragma unroll
      for (int i = 0; i < 4; i++) {
        k[i] = ((float4*)sk[t])[ks * 4 + i];
        q[i] = ((float4*)sq[t])[ks * 4 + i];
      }
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const float4 a = S[i * 2], b = S[i * 2 + 1];
        a0 += a.x * k[i].x + a.z * k[i].y + b.x * k[i].z + b.z * k[i].w;
        a1 += a.y * k[i].x + a.w * k[i].y + b.y * k[i].z + b.w * k[i].w;
        b0 += a.x * q[i].x + a.z * q[i].y + b.x * q[i].z + b.z * q[i].w;
        b1 += a.y * q[i].x + a.w * q[i].y + b.y * q[i].z + b.w * q[i].w;
      }
#pragma unroll
      for (int o = 16; o >= 4; o >>= 1) {
        a0 += __shfl_xor_sync(~0u, a0, o);
        a1 += __shfl_xor_sync(~0u, a1, o);
        b0 += __shfl_xor_sync(~0u, b0, o);
        b1 += __shfl_xor_sync(~0u, b1, o);
      }
      const float be = sb[t], Gn = G * sg[t], kq = skq[t];
      const float2 v = *(float2*)&sv[t][vi];
      const float d0 = be * (v.x - Gn * a0), d1 = be * (v.y - Gn * a1);
      if (ks == 0) {
        *(float2*)&so[t][vi] = make_float2(Gn * b0 + kq * d0, Gn * b1 + kq * d1);
        if (!s.commit) *(float2*)(pd_out + ((size_t)t * p.HV + hv) * 128 + vi) = make_float2(d0, d1);
      }
      if (Gn < 1e-10f) {  // fold the lazy decay before it underflows; some heads decay to exactly 0 per token
#pragma unroll
        for (int j = 0; j < 8; j++) {
          S[j].x *= Gn;
          S[j].y *= Gn;
          S[j].z *= Gn;
          S[j].w *= Gn;
        }
        G = 1.f;
      } else G = Gn;
      const float ig = 1.f / G, e0 = d0 * ig, e1 = d1 * ig;
#pragma unroll
      for (int i = 0; i < 4; i++) {
        float4 &a = S[i * 2], &b = S[i * 2 + 1];
        a.x += k[i].x * e0;
        a.y += k[i].x * e1;
        a.z += k[i].y * e0;
        a.w += k[i].y * e1;
        b.x += k[i].z * e0;
        b.y += k[i].z * e1;
        b.z += k[i].w * e0;
        b.w += k[i].w * e1;
      }
    }
    __syncthreads();
    if (wid < nt) {
      float4 o = ((float4*)so[wid])[lane];
      const float4 w = ((const float4*)p.nw)[lane];
      float n = rsqrtf(warp_sum(o.x * o.x + o.y * o.y + o.z * o.z + o.w * o.w) * (1.f / 128) + 1e-6f);
      const size_t row = s.row0 + t0 + wid;
      const float4 z = f16x4(p.raw + row * p.stride + qkv + hv * 128 + lane * 4);
      const float y[4] = {o.x * n * w.x * sigmoidf(z.x), o.y * n * w.y * sigmoidf(z.y), o.z * n * w.z * sigmoidf(z.z), o.w * n * w.w * sigmoidf(z.w)};
      const float q = quant128(p.Q + (row * p.HV + hv) * 128, y);
      if (lane == 0) p.sQ[row * p.HV + hv] = q;
    }
    __syncthreads();
  }
  if (s.commit) {
#pragma unroll
    for (int j = 0; j < 8; j++) {
      float4 a = S[j];
      a.x *= G;
      a.y *= G;
      a.z *= G;
      a.w *= G;
      Sg[j * 512] = a;
    }
    if (own) {
      hist_out[dim] = l0;
      hist_out[qkv + dim] = l1;
      hist_out[2 * (size_t)qkv + dim] = l2;
    }
  }
}

// ---- prefill: blocked recurrence ----
// Over a block of 16 tokens the reads S0^T k_t, S0^T q_t and the update S += sum k_t d_t^T are matrix products and run on
// the tensor cores; only a 16x16 triangular system per value dimension is solved token by token. The state stays in f32 and
// is split into two f16 terms for the reads; k, q and d enter rounded to f16, consistently in all places (f16 is too coarse here: small
// differences in the first layer grow by a factor of 20 on the way to the last one).
//
// [16 x 8] accumulator layout (row lane/4 and +8, column pair lane%4) -> B-role fragment of the same matrix
DV void acc_to_b(f16 a00, f16 a01, f16 a10, f16 a11, uint32_t& b0, uint32_t& b1) {
  const int lane = threadIdx.x & 31, v = lane >> 2, q = lane & 3, s0 = q * 8 + (v >> 1), s1 = s0 + 4;
  const uint32_t u0 = a00 | ((uint32_t)a01 << 16), u1 = a10 | ((uint32_t)a11 << 16);
  const uint32_t x0 = __shfl_sync(~0u, u0, s0), x1 = __shfl_sync(~0u, u0, s1), y0 = __shfl_sync(~0u, u1, s0), y1 = __shfl_sync(~0u, u1, s1);
  b0 = (v & 1) ? (x0 >> 16) | (x1 & 0xffff0000u) : (x0 & 0xffffu) | (x1 << 16);
  b1 = (v & 1) ? (y0 >> 16) | (y1 & 0xffff0000u) : (y0 & 0xffffu) | (y1 << 16);
}
__global__ __launch_bounds__(512, 1) void k_gdn_block(GdnP p, const GdnSeg* segs) {
  const int hv = blockIdx.x % p.HV;
  const GdnSeg s = segs[blockIdx.x / p.HV];
  const int hk = KEYHEAD(hv), qkv = (2 * p.HK + p.HV) * 128;
  const size_t po = p.gl * gdn_pend_floats(p.HK, p.HV), ho = (size_t)p.gl * (3 + TD) * qkv, dk = (size_t)TD * p.HK * 128,
               dg = dk + (size_t)TD * p.HV * 128;
  const float *pk_in = s.pend_in + po, *pd_in = pk_in + dk, *pg_in = pk_in + dg;
  const f16* hist_in = s.hist_in + ho;
  f16* hist_out = s.hist_out + ho;
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, r = lane >> 2, c = lane & 3, vi = wid * 8 + c * 2;
  __shared__ __align__(16) uint4 Kf[8][32], Qf[8][32], KT[8][32];
  __shared__ __align__(16) float4 W[16][8];
  __shared__ __align__(16) float sk[16][128], sq[16][128], sv[16][128], so[16][128];
  __shared__ float sb[16], sg[16];
  // S[kt][0|1][0|1]: k = kt*16 + r (+8), v = vi (+1); memory keeps the layout of k_gdn
  float S[8][2][2];
  float4* Sg = s.S + ((size_t)p.gl * p.HV + hv) * 4096;
  auto cell = [&](int kt, int h) {
    const int k = r + h * 8;
    return (float2*)(Sg + ((k >> 2) * 2 + ((k >> 1) & 1)) * 512 + wid * 32 + kt * 4 + c) + (k & 1);
  };
#pragma unroll
  for (int kt = 0; kt < 8; kt++)
#pragma unroll
    for (int h = 0; h < 2; h++) {
      const float2 a = *cell(kt, h);
      S[kt][h][0] = a.x;
      S[kt][h][1] = a.y;
    }
  for (int n = 0; n < s.npend; n++) {
    const float* k = pk_in + ((size_t)n * p.HK + hk) * 128;
    const float2 d = *(const float2*)(pd_in + ((size_t)n * p.HV + hv) * 128 + vi);
    const float g = pg_in[n * p.HV + hv];
#pragma unroll
    for (int kt = 0; kt < 8; kt++)
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const float x = k[kt * 16 + r + h * 8];
        S[kt][h][0] = S[kt][h][0] * g + x * d.x;
        S[kt][h][1] = S[kt][h][1] * g + x * d.y;
      }
  }
  const int ty = tid >> 7, dd = tid & 127, dim = ty == 0 ? hk * 128 + dd : ty == 1 ? (p.HK + hk) * 128 + dd : (2 * p.HK + hv) * 128 + dd;
  const bool own = ty == 2 || (ty < 2 && KEYOWN(hv));
  float c0 = 0, c1 = 0, c2 = 0, c3 = 0;
  f16 l0 = 0, l1 = 0, l2 = 0;
  if (ty < 3) {
    l0 = hist_in[(size_t)s.histoff * qkv + dim];
    l1 = hist_in[(size_t)(s.histoff + 1) * qkv + dim];
    l2 = hist_in[(size_t)(s.histoff + 2) * qkv + dim];
    const float4 cc = ((const float4*)p.conv)[dim];
    c0 = cc.x;
    c1 = cc.y;
    c2 = cc.z;
    c3 = cc.w;
  }
  // Inputs come from DRAM. The loads of a block are issued while the block before it is computed.
  f16 rw[16];
  float ab0 = 0, ab1 = 0;
  float4 z = {0, 0, 0, 0};
  const float Ah = p.A[hv], dth = p.dt[hv];
  auto fetch = [&](int t0) {
    if (ty < 3) {
      const f16* rp = p.raw + (size_t)(s.row0 + t0) * p.stride + dim;
#pragma unroll
      for (int t = 0; t < 16; t++)
        if (t0 + t < s.T) rw[t] = rp[(size_t)t * p.stride];
    } else if (dd < 16 && t0 + dd < s.T) {
      const f16* ab = p.raw + (size_t)(s.row0 + t0 + dd) * p.stride + qkv + p.HV * 128;
      ab0 = f16f(ab[hv]);
      ab1 = f16f(ab[p.HV + hv]);
    }
  };
  fetch(0);
  for (int t0 = 0; t0 < s.T; t0 += 16) {
    const int nt = min(16, s.T - t0);
    if (ty < 3) {
      float* dst = ty == 0 ? &sq[0][dd] : ty == 1 ? &sk[0][dd] : &sv[0][dd];
      float w0 = f16f(l0), w1 = f16f(l1), w2 = f16f(l2);
#pragma unroll
      for (int t = 0; t < 16; t++)
        if (t < nt) {
          const float x = f16f(rw[t]);
          dst[t * 128] = silu(c0 * w0 + c1 * w1 + c2 * w2 + c3 * x);
          w0 = w1;
          w1 = w2;
          w2 = x;
          l0 = l1;
          l1 = l2;
          l2 = rw[t];
        } else dst[t * 128] = 0.f;
    } else if (dd < 16) {
      if (dd < nt) {
        const float a = ab1 + dth;
        sb[dd] = sigmoidf(ab0);
        sg[dd] = expf(-Ah * (a > 20.f ? a : log1pf(expf(a))));
      } else {
        sb[dd] = 0.f;
        sg[dd] = 1.f;
      }
    }
    if (t0 + 16 < s.T) fetch(t0 + 16);
    if (wid < nt) z = f16x4(p.raw + (size_t)(s.row0 + t0 + wid) * p.stride + qkv + hv * 128 + lane * 4);
    __syncthreads();
    {  // token wid: normalise q and k, store them as fragments
      const float4 q = ((float4*)sq[wid])[lane], k = ((float4*)sk[wid])[lane];
      const float iq = rsqrtf(warp_sum(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w) + 1e-6f) * 0.08838834764831845f,
                  ik = rsqrtf(warp_sum(k.x * k.x + k.y * k.y + k.z * k.z + k.w * k.w) + 1e-6f);
      const f16 k4[4] = {ff16(k.x * ik), ff16(k.y * ik), ff16(k.z * ik), ff16(k.w * ik)};
      const int kt = lane >> 2, k0 = (lane & 3) * 4, t = wid;
#pragma unroll
      for (int i = 0; i < 4; i += 2) {
        const int kk = k0 + i, l = (t & 7) * 4 + ((kk & 7) >> 1), g = (kk >> 3) * 2 + (t >> 3);
        ((uint32_t*)&Kf[kt][l])[g] = k4[i] | ((uint32_t)k4[i + 1] << 16);
        ((uint32_t*)&Qf[kt][l])[g] = ff16((i ? q.z : q.x) * iq) | ((uint32_t)ff16((i ? q.w : q.y) * iq) << 16);
      }
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const int kk = k0 + i;
        ((f16*)&KT[kt][(kk & 7) * 4 + ((t & 7) >> 1)])[((t >> 3) * 2 + (kk >> 3)) * 2 + (t & 1)] = k4[i];
      }
    }
    __syncthreads();
    if (wid < 2) {  // W[j][t%8] = decay(j+1..t) * {k_j.k_t (t > j), k_j.q_t (t >= j)}
      float kk[4] = {0, 0, 0, 0}, kq[4] = {0, 0, 0, 0};
#pragma unroll
      for (int kt = 0; kt < 8; kt++) {
        const uint4 a = Kf[kt][lane], q = Qf[kt][lane];
        mma_f16(kk, a.x, a.y, a.z, a.w, wid ? a.y : a.x, wid ? a.w : a.z);
        mma_f16(kq, a.x, a.y, a.z, a.w, wid ? q.y : q.x, wid ? q.w : q.z);
      }
#pragma unroll
      for (int h = 0; h < 2; h++)
#pragma unroll
        for (int e = 0; e < 2; e++) {
          const int j = r + h * 8, t = wid * 8 + c * 2 + e;
          float g = 1.f;
          for (int i = j + 1; i <= t; i++) g *= sg[i];
          float* o = (float*)&W[j][t & 7];
          o[wid] = t > j ? g * kk[h * 2 + e] : 0.f;
          o[2 + wid] = t >= j ? g * kq[h * 2 + e] : 0.f;
        }
    }
    float A[4] = {0, 0, 0, 0}, B[4] = {0, 0, 0, 0};  // rows t = r, r+8; columns vi, vi+1
#pragma unroll
    for (int kt = 0; kt < 8; kt++) {
      f16 hi[4], lo[4];
      const float* x = &S[kt][0][0];
#pragma unroll
      for (int i = 0; i < 4; i++) {
        hi[i] = ff16(x[i]);
        lo[i] = ff16(x[i] - f16f(hi[i]));
      }
      uint32_t h0, h1, g0, g1;
      acc_to_b(hi[0], hi[1], hi[2], hi[3], h0, h1);
      acc_to_b(lo[0], lo[1], lo[2], lo[3], g0, g1);
      const uint4 k = Kf[kt][lane], q = Qf[kt][lane];
      mma_f16(A, k.x, k.y, k.z, k.w, h0, h1);
      mma_f16(B, q.x, q.y, q.z, q.w, h0, h1);
      mma_f16(A, k.x, k.y, k.z, k.w, g0, g1);
      mma_f16(B, q.x, q.y, q.z, q.w, g0, g1);
    }
    __syncthreads();
    float P0 = 1.f, tail0 = 1.f, tail1 = 1.f, all = 1.f;  // decay products: tokens 0..r, r+1..15, r+9..15, 0..15
#pragma unroll
    for (int i = 0; i < 16; i++) {
      const float g = sg[i];
      all *= g;
      if (i <= r) P0 *= g;
      else tail0 *= g;
      if (i > r + 8) tail1 *= g;
    }
    float P1 = P0;
#pragma unroll
    for (int i = 1; i < 16; i++)
      if (i > r && i <= r + 8) P1 *= sg[i];
    A[0] *= P0;
    A[1] *= P0;
    A[2] *= P1;
    A[3] *= P1;
    B[0] *= P0;
    B[1] *= P0;
    B[2] *= P1;
    B[3] *= P1;
    const float be0 = sb[r], be1 = sb[r + 8];
    const float2 v0 = *(float2*)&sv[r][vi], v1 = *(float2*)&sv[r + 8][vi];
    f16 D[4];
    float d[4] = {0, 0, 0, 0};
#pragma unroll
    for (int j = 0; j < 16; j++) {
      const bool hi = j >= 8;
      float x = hi ? be1 * (v1.x - A[2]) : be0 * (v0.x - A[0]), y = hi ? be1 * (v1.y - A[3]) : be0 * (v0.y - A[1]);
      if (r == (j & 7)) {
        d[hi ? 2 : 0] = x;
        d[hi ? 3 : 1] = y;
      }
      x = __shfl_sync(~0u, x, (j & 7) * 4 + c);
      y = __shfl_sync(~0u, y, (j & 7) * 4 + c);
      const float4 w = W[j][r];
      if (!hi) {
        A[0] += w.x * x;
        A[1] += w.x * y;
        B[0] += w.z * x;
        B[1] += w.z * y;
      }
      A[2] += w.y * x;
      A[3] += w.y * y;
      B[2] += w.w * x;
      B[3] += w.w * y;
    }
    *(float2*)&so[r][vi] = make_float2(B[0], B[1]);
    *(float2*)&so[r + 8][vi] = make_float2(B[2], B[3]);
    D[0] = ff16(d[0] * tail0);
    D[1] = ff16(d[1] * tail0);
    D[2] = ff16(d[2] * tail1);
    D[3] = ff16(d[3] * tail1);
    uint32_t b0, b1;
    acc_to_b(D[0], D[1], D[2], D[3], b0, b1);
#pragma unroll
    for (int kt = 0; kt < 8; kt++) {
      float* x = &S[kt][0][0];
      x[0] *= all;
      x[1] *= all;
      x[2] *= all;
      x[3] *= all;
      const uint4 a = KT[kt][lane];
      mma_f16(x, a.x, a.y, a.z, a.w, b0, b1);
    }
    __syncthreads();
    if (wid < nt) {
      const float4 o = ((float4*)so[wid])[lane], w = ((const float4*)p.nw)[lane];
      const float n = rsqrtf(warp_sum(o.x * o.x + o.y * o.y + o.z * o.z + o.w * o.w) * (1.f / 128) + 1e-6f);
      const size_t row = s.row0 + t0 + wid;
      const float y[4] = {o.x * n * w.x * sigmoidf(z.x), o.y * n * w.y * sigmoidf(z.y), o.z * n * w.z * sigmoidf(z.z), o.w * n * w.w * sigmoidf(z.w)};
      const float q = quant128(p.Q + (row * p.HV + hv) * 128, y);
      if (lane == 0) p.sQ[row * p.HV + hv] = q;
    }
  }
#pragma unroll
  for (int kt = 0; kt < 8; kt++)
#pragma unroll
    for (int h = 0; h < 2; h++) *cell(kt, h) = make_float2(S[kt][h][0], S[kt][h][1]);
  if (own) {
    hist_out[dim] = l0;
    hist_out[qkv + dim] = l1;
    hist_out[2 * (size_t)qkv + dim] = l2;
  }
}
