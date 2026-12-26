// Weights and forward pass of Qwen4-35B-A3B (NVFP4 checkpoint): four residual streams with mixed reads and injected writes, gated DeltaNet and
// sparse-attention layers, experts, an n-gram memory and a draft (MTP) layer.
#pragma once
#include <time.h>
#include <algorithm>
#include <cmath>
#include <functional>
#include <map>
#include <thread>
#include "api.h"
#include "attention.cuh"
#include "checkpoint.h"
#include "gdn.cuh"
#include "head.cuh"
#include "moe.cuh"
#include "pack.cuh"
#include "tiles.h"

// Rows of one sequence in a batch. commit: prompt text, else a decode step whose rows may be rejected; prev: tokens at pos0 - 1 and pos0 - 2.
struct SegIn {
  int slot, T, pos0, commit;
  const int* toks;
  const int* pages;
  int npages;
  int prev[2] = {-1, -1};
};
// State of a running sequence: last hidden state, recurrent state, convolution windows and updates that are not folded into the state yet (see gdn.cuh).
struct Slot {
  f16* h;
  float4* S;
  f16* hist[2];
  float* pend[2];
  int flip = 0, npend = 0, histoff = 0;
};

struct Model {
  static constexpr int NLAYER = 40, HK = 16, HV = 32, NGDN = 30,
                       NATT = 11;  // key and value heads of the recurrent layers; NATT includes the draft layer
  static constexpr int EMB = 4096, NGR = 2048;  // bytes per row of the embedding and of the n-gram rows
  static constexpr int QKV = (2 * HK + HV) * 128, RTR = N_EXPERT + 32;  // router product: logits, gate of the shared expert, padding
  static constexpr int NMETA = 4;
  static constexpr size_t META = (size_t)8192 * (EMB + NGR), HBUF = 256 << 20;
  struct Streams {
    Mat down, up;
    float* gn;
  };  // mixed read and injected write of a block
  struct Layer {
    bool attn;
    int idx;
    Streams ha, hf;
    Mat in, out, kv, rt;
    float *conv, *A, *dt, *nw, *qn, *kn, *iqn, *ikn;
    MoeW moe;
    float igs;
  };
  struct Ngram {
    Mat kv;
    float *nk, *nq, *nc, *conv;
    uint64_t mult[3];
    int64_t off[16], voc[16];
    int eos;
    std::vector<const uint8_t*> shard;
    int64_t shard_rows = 1;
    float scale = 1;
  };

  int V = 0, MMAX, RMAX, NSLOT, npages, M = 0;  // vocabulary, most rows per batch, most rows with logits, sequences, KV pages, rows of this batch
  bool drafts_on = true, full_head = false;
  Checkpoint ck;
  std::vector<Layer> L;
  Streams hout, hmtp;
  Mat dfull, dhead, fch, fce;
  HeadRows hr;
  Lin8 lm8;
  Head2 lm2;
  float *mtp_nh, *mtp_ne;
  Ngram ple;
  const uint8_t* emb;
  cudaStream_t st;
  size_t mem = 0;
  uint8_t* hbuf = nullptr;

  // working buffers
  f16 *X, *XM, *XG, *mh, *y, *e0, *raw, *u, *cv, *iq, *sc, *ringp, *ringi;
  uint8_t *Qw, *Qr, *Q, *Qo;
  float *sQw, *sQr, *sQ, *sQo, *hd, *inj, *rs, *logits, *cm, *dl;
  float *esum, *hf32, *hrot, *sx8, *sxr, *rlog, *w9, *prob;
  uint32_t *x4, *x4s, *x8, *x8r;
  MoeUnit* munits;
  int2* tiles;
  char *x4g, *midg;
  __half* hacc;
  int *idx, *tok, *nu, *ctr, *nsel;
  uint16_t* sel;
  TopOut *top, *top_h, *dtop, *dtop_h;
  DraftOut* dout;
  size_t sc_elems = 32 << 20;
  std::vector<Slot> slots;
  char* pool;
  size_t page_bytes, s_bytes, h_bytes;

  // ---- helpers ----
  char *meta_h[NMETA], *meta_d[NMETA];
  cudaEvent_t meta_e[NMETA];
  int mi = 0;
  char* staging() {
    mi = (mi + 1) % NMETA;
    CK(cudaEventSynchronize(meta_e[mi]));
    return meta_h[mi];
  }
  void staged() { CK(cudaEventRecord(meta_e[mi], st)); }
  // batch metadata stays referenced until the pass has run: every staging buffer used since gets its event at the end
  void staged_all() {
    CK(cudaEventRecord(meta_e[mi], st));
    CK(cudaEventRecord(meta_e[(mi + NMETA - 1) % NMETA], st));
  }
  static double sec() {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
  }
  void check() {
    const cudaError_t e = cudaGetLastError();
    if (e) {
      fprintf(stderr, "kernel launch failed: %s\n", cudaGetErrorString(e));
      abort();
    }
  }
  void sync() { CK(cudaStreamSynchronize(st)); }
  template <class T>
  T* dev(size_t n) {
    void* p;
    const size_t b = std::max<size_t>(n * sizeof(T), 16);
    CK(cudaMalloc(&p, b));
    mem += b;
    return (T*)p;
  }
  template <class T>
  T* pin(size_t n) {
    void* p;
    CK(cudaHostAlloc(&p, n * sizeof(T), cudaHostAllocDefault));
    return (T*)p;
  }
  template <class T>
  T* put(const T* p, size_t n) {
    T* d = dev<T>(n);
    CK(cudaMemcpy(d, p, n * sizeof(T), cudaMemcpyHostToDevice));
    return d;
  }
  static int gr(size_t items, int per) { return (int)((items + per - 1) / per); }  // blocks for a number of warps
  static int grid(size_t n, int thr) { return (int)std::min<size_t>(4096, (n + thr - 1) / thr); }
  std::function<void(const char*, const void*, size_t)> tap;  // debugging: called with intermediate tensors
  void dbg(const char* n, int i, const void* p, size_t bytes) {
    if (!tap) return;
    char b[32];
    snprintf(b, 32, "%s%d", n, i);
    sync();
    tap(b, p, bytes);
  }
  bool prof = false;
  std::map<std::string, std::pair<double, int>> pt;
  double plast = 0;  // optional profile per kernel, synchronises after every kernel
  void pr(const char* n) {
    if (!prof) return;
    if (cudaStreamSynchronize(st) != cudaSuccess) fprintf(stderr, "failed in %s\n", n);
    sync();
    const double t = sec();
    auto& e = pt[n];
    e.first += t - plast;
    e.second++;
    plast = sec();
  }

  // ---- loading ----
  const uint16_t* bf(const std::string& n) {
    const Tensor& t = ck.get(n);
    if (t.dtype != "BF16") {
      fprintf(stderr, "%s is %s, not BF16\n", n.c_str(), t.dtype.c_str());
      exit(1);
    }
    return (const uint16_t*)t.p;
  }
  float scalar(const std::string& n) {
    float f;
    memcpy(&f, ck.get(n).p, 4);
    return f;
  }
  std::vector<float> values(const std::string& n, float add = 0) {
    const uint16_t* p = bf(n);
    std::vector<float> v(ck.get(n).bytes / 2);
    for (size_t i = 0; i < v.size(); i++) v[i] = g_bf16(p[i]) + add;
    return v;
  }
  float* vec(const std::string& n, float add = 0) {
    const auto v = values(n, add);
    return put(v.data(), v.size());
  }  // most norms are stored as gain minus one
  // Rows of several BF16 matrices stacked and padded to a multiple of 32, rounded to int8 (one scale per row and 128 or 64 columns) or to the 4-bit code book.
  Mat dense(const std::vector<std::string>& names, int parts, int fmt = -1) {
    std::vector<const uint16_t*> row;
    int K = 0;
    for (auto& n : names) {
      const Tensor& t = ck.get(n);
      const uint16_t* p = bf(n);
      K = (int)t.shape[1];
      for (long r = 0; r < t.shape[0]; r++) row.push_back(p + r * K);
    }
    while (row.size() % 32) row.push_back(nullptr);
    const int tN = (int)row.size() / 32, f = fmt >= 0 ? fmt : K == D_MIX ? T_I8S : T_I8;
    const size_t tb = tile_bytes(f, K);
    uint8_t* d = dev<uint8_t>(tN * tb);
    const int per = (int)(HBUF / tb);
    for (int t0 = 0; t0 < tN; t0 += per) {
      const int n = std::min(per, tN - t0);
#pragma omp parallel for schedule(dynamic, 4)
      for (int t = 0; t < n; t++) {
        std::vector<float> v((size_t)32 * K);
        const float* p[32];
        for (int i = 0; i < 32; i++) {
          const uint16_t* s = row[(size_t)(t0 + t) * 32 + i];
          p[i] = s ? &v[(size_t)i * K] : nullptr;
          if (s)
            for (int k = 0; k < K; k++) v[(size_t)i * K + k] = g_bf16(s[k]);
        }
        if (f == T_NL4) {
          const size_t rb = K / 32 * 18;
          std::vector<uint8_t> q(32 * rb);
          for (int i = 0; i < 32; i++) quant_nl4(&v[(size_t)i * K], K, &q[i * rb]);
          pack_tile_nl4(q.data(), K, hbuf + t * tb);
        } else pack_tile_i8(f, p, K, hbuf + t * tb);
      }
      CK(cudaMemcpy(d + t0 * tb, hbuf, n * tb, cudaMemcpyHostToDevice));
    }
    return {d, f, tb, tN * 32, K, parts};
  }
  static Mat below(Mat m, int row) {
    m.W += row / 32 * m.tb;
    m.N -= row;
    return m;
  }  // the matrix without its first rows
  Streams streams(const std::string& p, bool inject = true) {
    std::vector<std::string> r{p + ".input_mix_weight_down.weight"};
    if (inject) r.push_back(p + ".block_inject_weight.weight");
    return {dense(r, HCD_PARTS), dense({p + ".input_mix_weight_up.weight"}, 1), vec(p + ".hc_norm.weight", 1)};
  }
  static constexpr size_t GU = (size_t)2 * (D_EXPERT / 32) * (D_MODEL / 64) * BLK4,
                          DN = (size_t)(D_MODEL / 32) * (D_EXPERT / 64) * BLK4;  // bytes per expert
  // One BF16 expert rounded to NVFP4. Global scale: the largest weight becomes 6 times the largest FP8 scale.
  void expert_bf(Layer& l, int e, const uint16_t* g, const uint16_t* u, const uint16_t* d, float* sc, float igd) {
    const size_t n = (size_t)D_EXPERT * D_MODEL;
    auto amax = [&](const uint16_t* p) {
      float a = 1e-9f;
      for (size_t i = 0; i < n; i++) a = std::max(a, fabsf(g_bf16(p[i])));
      return a;
    };
    const float a = 2688.f / amax(g), b = 2688.f / amax(u), q = 2688.f / amax(d);
    uint8_t *G = (uint8_t*)l.moe.gu + GU * e, *D = (uint8_t*)l.moe.down + DN * e;
    k_q4<<<grid(n / 16, 256), 256, 0, st>>>(g, D_EXPERT, D_MODEL, a, G, D_MODEL / 64, 0);
    k_q4<<<grid(n / 16, 256), 256, 0, st>>>(u, D_EXPERT, D_MODEL, b, G + GU / 2, D_MODEL / 64, 0);
    k_q4<<<grid(n / 16, 256), 256, 0, st>>>(d, D_MODEL, D_EXPERT, q, D, D_EXPERT / 64, 1);
    sc[0] = 1 / a;
    sc[1] = 1 / b;
    sc[2] = 1 / q;
    sc[3] = igd;
  }
  void load_moe(Layer& l, const std::string& P, bool draft) {  // the shared expert (BF16) becomes expert number N_EXPERT
    l.rt = dense({P + "gate.weight", P + "shared_expert_gate.weight"}, 4);
    l.moe.gu = dev<char>(GU * (N_EXPERT + 1));
    l.moe.down = dev<char>(DN * (N_EXPERT + 1));
    std::vector<float> sc((N_EXPERT + 1) * 4);
    float in = 0, id = 0;
    if (draft) {  // the experts of the draft layer are BF16 in the checkpoint
      in = 1 / 60.f;
      id = 60.f / 2688;
      const uint16_t *G = bf(P + "experts.gate_up_proj"), *D = bf(P + "experts.down_proj");
      const size_t n = (size_t)D_EXPERT * D_MODEL;
      for (int e = 0; e < N_EXPERT; e++) expert_bf(l, e, G + e * 2 * n, G + (e * 2 + 1) * n, D + e * n, &sc[e * 4], 1 / id);
    } else
      for (int e = 0; e < N_EXPERT; e++) {
        const std::string q = P + "experts." + std::to_string(e) + ".";
        auto pack = [&](const char* n, char* dst, int role) {
          const Tensor& t = ck.get(q + n + ".weight");
          const int R = t.shape[0], K = t.shape[1] * 2;
          k_pack4<<<grid(t.bytes, 256), 256, 0, st>>>(t.p, ck.get(q + n + ".weight_scale").p, R, K, (uint8_t*)dst, K / 64, role);
          return scalar(q + n + ".weight_scale_2");
        };
        sc[e * 4] = pack("gate_proj", (char*)l.moe.gu + GU * e, 0);
        sc[e * 4 + 1] = pack("up_proj", (char*)l.moe.gu + GU * e + GU / 2, 0);
        sc[e * 4 + 2] = pack("down_proj", (char*)l.moe.down + DN * e, 1);
        const float d = scalar(q + "down_proj.input_scale");
        sc[e * 4 + 3] = 1 / d;
        id = std::max(id, d);
        in = std::max(in, std::max(scalar(q + "gate_proj.input_scale"), scalar(q + "up_proj.input_scale")));
      }
    // Activation blocks get their FP8 scale at run time; the global factor only places its range, so the widest one serves the whole layer.
    l.igs = 1 / in;
    expert_bf(l, N_EXPERT, bf(P + "shared_expert.gate_proj.weight"), bf(P + "shared_expert.up_proj.weight"), bf(P + "shared_expert.down_proj.weight"),
              &sc[N_EXPERT * 4], 1 / (4 * id));
    sync();
    l.moe.sc = put(sc.data(), sc.size());
  }
  void load_head() {  // FP8 for the exact scores, a rotated 2-bit copy for the first look, 4 bits for the drafts
    const Tensor& t = ck.get("lm_head.weight");
    uint8_t* w = dev<uint8_t>((size_t)V * D_MODEL);
    float *sw = dev<float>(V), *mx = dev<float>(V);
    k_absmax<<<grid(V, 256), 256, 0, st>>>((const bf16*)t.p, V, D_MODEL, mx);
    k_q8<<<grid((size_t)V * D_MODEL, 256), 256, 0, st>>>((const bf16*)t.p, mx, V, D_MODEL, w, sw, 0, D_MODEL / 32);
    lm8 = {(uint4*)w, sw, V, D_MODEL};
    full_head = getenv("QWEN4_FULL_HEAD");
    lm2 = Head2{dev<uint32_t>((size_t)V * D_MODEL / 16), dev<float>(V), V, D_MODEL};
    CK(cudaMemsetAsync((void*)lm2.w, 0, (size_t)V * D_MODEL / 4, st));
    for (int r = 0; r < V; r += 32768) k_head2_pack<<<std::min(32768, V - r), 256, 0, st>>>(w, sw, r, D_MODEL, (uint32_t*)lm2.w, (float*)lm2.sw);
    dfull = dense({"lm_head.weight"}, 1, T_NL4);
    dhead = dfull;
    dhead.N = HeadRows::ROWS;
    const size_t n = dhead.N / 32 * dhead.tb;
    uint8_t* d = dev<uint8_t>(n);
    CK(cudaMemcpy(d, dfull.W, n, cudaMemcpyDeviceToDevice));
    dhead.W = d;
    hr.init(V);
  }
  void load_ngrams(const std::string& P) {
    const std::string E = P + "ple_embedding.";
    ple.kv = dense({P + "key_proj.weight", P + "value_proj.weight"}, 1);
    ple.nk = vec(P + "norm_key.weight", 1);
    ple.nq = vec(P + "norm_query.weight", 1);
    ple.nc = vec(P + "norm_conv.weight", 1);
    ple.conv = vec(P + "conv1d.weight");
    ple.scale = scalar(E + "ngram_embedding.weight_scale");
    ple.eos = 248044;
    memcpy(ple.mult, ck.get(E + "layer_multipliers").p, 24);
    memcpy(ple.off, ck.get(E + "ngram_heads_offsets").p, 128);
    memcpy(ple.voc, ck.get(E + "ngram_heads_vocab_sizes").p, 128);
    for (int i = 0; ck.has(E + "ngram_embedding.shard_" + std::to_string(i) + ".weight"); i++) {
      const Tensor& t = ck.get(E + "ngram_embedding.shard_" + std::to_string(i) + ".weight");
      ple.shard.push_back(t.p);
      ple.shard_rows = t.shape[0];
    }
  }
  void load(const std::string& dir, int mmax, int rmax, int nslot, int pages) {
    MMAX = mmax;
    RMAX = rmax;
    NSLOT = nslot;
    npages = pages;
    CK(cudaStreamCreate(&st));
    hbuf = pin<uint8_t>(HBUF);
    const double t0 = sec();
    omp_set_num_threads(std::min(20, omp_get_num_procs()));
    ck.open(dir);
    const std::string B0 = "model.language_model.";
    emb = ck.get(B0 + "embed_tokens.weight").p;
    V = (int)ck.get("lm_head.weight").shape[0];
    const int IN = getenv("QWEN4_8BIT_INPUTS")
                       ? -1
                       : T_NL4;  // the input products of GDN and attention in 4 bits: 8 % faster with one stream, NLL 1.166 instead of 1.159
    int na = 0, ng = 0;
    for (int i = 0; i <= NLAYER; i++) {
      const bool draft = i == NLAYER;
      Layer l{};
      const std::string B = draft ? "mtp.layers.0." : B0 + "layers." + std::to_string(i) + ".", A = B + "self_attn.", G = B + "linear_attn.";
      l.attn = draft || i % 4 == 3;
      l.idx = draft ? NATT - 1 : l.attn ? na++ : ng++;
      l.ha = streams(B + "attn_hyper_connection");
      l.hf = streams(B + "mlp_hyper_connection");
      if (l.attn) {
        l.in = dense({A + "q_proj.weight", A + "k_proj.weight", A + "v_proj.weight", A + "indexer.index_qk_proj.weight"}, 1, IN);
        l.out = dense({A + "o_proj.weight"}, 4);
        l.kv = below(l.in, AR_K);
        l.qn = vec(A + "q_norm.weight", 1);
        l.kn = vec(A + "k_norm.weight", 1);
        l.iqn = vec(A + "indexer.q_layernorm.weight", 1);
        l.ikn = vec(A + "indexer.k_layernorm.weight", 1);
      } else {
        l.in = dense({G + "in_proj_qkv.weight", G + "in_proj_z.weight", G + "in_proj_b.weight", G + "in_proj_a.weight"}, 1, IN);
        l.out = dense({G + "out_proj.weight"}, 4);
        l.conv = vec(G + "conv1d.weight");
        l.dt = vec(G + "dt_bias");
        l.nw = vec(G + "norm.weight");
        auto a = values(G + "A_log");
        for (auto& x : a) x = expf(x);
        l.A = put(a.data(), a.size());
      }
      load_moe(l, B + "mlp.", draft);
      L.push_back(l);
      if (i % 10 == 0) fprintf(stderr, "layer %d loaded, %.0f s, %.1f GB\n", i, sec() - t0, mem / 1e9);
    }
    hout = streams(B0 + "hyper_connection_mixer", false);
    hmtp = streams("mtp.hyper_connection_mixer", false);
    fch = dense({"mtp.fc_hidden.weight"}, 4);
    fce = dense({"mtp.fc_embedding.weight"}, 4);
    mtp_nh = vec("mtp.pre_fc_norm_hidden.weight", 1);
    mtp_ne = vec("mtp.pre_fc_norm_embedding.weight", 1);
    load_head();
    load_ngrams(B0 + "layers.1.ple.");
    alloc();
    CK(cudaFreeHost(hbuf));
    drafts_on = !getenv("QWEN4_NO_DRAFTS");
    fprintf(stderr, "model ready in %.0f s, %.1f GB on the GPU\n", sec() - t0, mem / 1e9);
  }
  void alloc() {
    const size_t m = MMAX = div_up(MMAX, 32) * 32, r = RMAX, W = D_WIDE;
    // residual streams and dense products
    X = dev<f16>(m * W);
    XM = dev<f16>(m * W);
    XG = dev<f16>(std::max<size_t>(r, NSLOT) * W);
    mh = dev<f16>(NSLOT * W);
    y = dev<f16>(m * D_MODEL);
    e0 = dev<f16>(m * D_MODEL);
    raw = dev<f16>(m * (QKV + HV * 128 + 2 * HV + 32));
    u = dev<f16>(m * W);
    cv = dev<f16>(m * W);
    Qw = dev<uint8_t>(m * W);
    Qr = dev<uint8_t>(m * D_MIX);
    Q = dev<uint8_t>(m * D_MODEL);
    Qo = dev<uint8_t>(m * HV * 128);
    sQw = dev<float>(m * W_BLOCKS);
    sQr = dev<float>(m * MIX_BLOCKS);
    sQ = dev<float>(m * H_BLOCKS);
    sQo = dev<float>(m * HV);
    hd = dev<float>(m * 4);
    inj = dev<float>(m * 4);
    rs = dev<float>(m * 4);
    // attention: index queries, block scores, selected blocks
    iq = dev<f16>(m * 512);
    sc = dev<f16>(sc_elems);
    nsel = dev<int>(m);
    sel = dev<uint16_t>(m * SELECT);
    // experts
    const size_t nt = div_up(MMAX * 9, 32) + 260;
    esum = dev<float>(m * D_MODEL);
    hacc = dev<__half>(m * D_MODEL);
    rlog = dev<float>(m * RTR);
    x4 = dev<uint32_t>(m * D_MODEL / 8);
    x4s = dev<uint32_t>(m * D_MODEL / 64);
    idx = dev<int>(m * 9);
    w9 = dev<float>(m * 9);
    tok = dev<int>(m * 9);
    prob = dev<float>(m * 9);
    munits = dev<MoeUnit>(m * 9 + 300);
    nu = dev<int>(2);
    ctr = dev<int>(2);
    tiles = dev<int2>(nt);
    x4g = dev<char>(nt * (D_MODEL / 64) * BLK4);
    midg = dev<char>(nt * (D_EXPERT / 64) * BLK4);
    // output head
    const size_t h = div_up(std::max<size_t>(r, NSLOT), 32) * 32;
    hf32 = dev<float>(h * D_MODEL);
    hrot = dev<float>(h * D_MODEL);
    x8 = dev<uint32_t>(h * D_MODEL / 4);
    x8r = dev<uint32_t>(h * D_MODEL / 4);
    sx8 = dev<float>(h);
    sxr = dev<float>(h);
    logits = dev<float>(r * V);
    cm = dev<float>(std::max<size_t>(r * V, (size_t)NSLOT * HeadRows::ROWS) / LCH);
    dl = dev<float>((size_t)NSLOT * HeadRows::ROWS);
    top = dev<TopOut>(r);
    dtop = dev<TopOut>(NSLOT);
    top_h = pin<TopOut>(r);
    dtop_h = pin<TopOut>(NSLOT);
    dout = new DraftOut[NSLOT];
    for (int i = 0; i < NMETA; i++) {
      meta_h[i] = pin<char>(META);
      meta_d[i] = dev<char>(META);
      CK(cudaEventCreate(&meta_e[i]));
    }
    // sequence state
    ringp = dev<f16>(NSLOT * RING * W);
    ringi = dev<f16>((size_t)NATT * NSLOT * RING * 128);
    slots.resize(NSLOT);
    s_bytes = (size_t)NGDN * HV * 65536;
    h_bytes = (size_t)NGDN * 3 * QKV * 2;
    for (auto& s : slots) {
      s.h = dev<f16>(W);
      s.S = dev<float4>(s_bytes / 16);
      for (int i = 0; i < 2; i++) {
        s.hist[i] = dev<f16>((size_t)NGDN * (3 + TD) * QKV);
        s.pend[i] = dev<float>(NGDN * gdn_pend_floats(HK, HV));
      }
    }
    page_bytes = (size_t)NATT * KV_BYTES;
    pool = dev<char>(page_bytes * npages);
    for (int i = 0; i < NSLOT; i++) reset_slot(i);
    check();
    sync();
  }
  int open(const char* dir, const os_config& cfg, int maxchunk, int& maxctx) {  // returns the number of KV pages
    const int np = (int)(cfg.kv_gb * 1e9 / ((size_t)NATT * KV_BYTES));
    load(dir, maxchunk + cfg.max_batch * TD, cfg.max_batch * TD, cfg.max_batch, np);
    maxctx = std::min(np * PG - 1024, 262144);
    return np;
  }

  // ---- one batch ----
  struct Batch {
    Seg* seg;
    GdnSeg* gd;
    int *rseg, *lrows, *pages;
    KvU* kv;
    ScU* scu;
    uint8_t *emb, *ng;
    const f16* const* hp;
    int ns = 0, nkv = 0, ngp = 0;
    std::vector<int> scn;
    int maxblk = 0, scrows = 0;
    bool sparse = false;
  } b;
  const uint8_t* ngram_row(int64_t i) const { return ple.shard[i / ple.shard_rows] + (i % ple.shard_rows) * 128; }
  void ngram(int t0, int t1, int t2, int64_t* o)
      const {  // rows of the 16 n-gram heads (8 for two tokens, 8 for three); an earlier end of text (or the start) cuts the context
    if (t1 < 0 || t1 == ple.eos) t1 = t2 = ple.eos;
    else if (t2 < 0) t2 = ple.eos;
    const uint64_t x0 = (uint64_t)t0 * ple.mult[0], x1 = (uint64_t)t1 * ple.mult[1], x2 = (uint64_t)t2 * ple.mult[2];
    const int64_t two = (int64_t)(x0 ^ x1), three = (int64_t)(x0 ^ x1 ^ x2);
    for (int h = 0; h < 16; h++) {
      int64_t v = (h < 8 ? two : three) % ple.voc[h];
      if (v < 0) v += ple.voc[h];
      o[h] = v + ple.off[h];
    }
  }
  // Puts everything the kernels need to know about a batch into one staging buffer: segments, pages, blocks to write and to score, rows of the embedding and of the n-gram memory.
  void upload(const SegIn* sg, int ns, const int* lrows, int R, bool main, const f16* const* hp) {
    char *h = staging(), *d = meta_d[mi];
    size_t off = 0;
    auto put = [&](size_t n) {
      const size_t o = off;
      off = (off + n + 63) & ~63ull;
      if (off > META) {
        fprintf(stderr, "batch metadata too large\n");
        abort();
      }
      return o;
    };
    M = 0;
    int np = 0, maxpos = 0;
    for (int i = 0; i < ns; i++) {
      M += sg[i].T;
      np += sg[i].npages;
      maxpos = std::max(maxpos, sg[i].pos0 + sg[i].T);
    }
    if (M > MMAX || R > RMAX) {
      fprintf(stderr, "batch too large\n");
      abort();
    }
    b.ngp = 0;
    while (b.ngp < ns && !(sg[b.ngp].commit && sg[b.ngp].T > TD)) b.ngp++;
    for (int i = b.ngp; i < ns; i++)
      if (!sg[i].commit) b.ngp = ns;  // segments from ngp on take the block form of the recurrence
    const size_t oS = put(ns * sizeof(Seg)), oG = put(ns * sizeof(GdnSeg)), oR = put(M * 4), oL = put(R * 4 + 4), oP = put(np * 4),
                 oH = put(hp ? M * 8 : 0);
    Seg* fs = (Seg*)(h + oS);
    std::vector<KvU> kv;
    int row = 0, pg = 0;
    if (R) memcpy(h + oL, lrows, R * 4);
    if (hp) memcpy(h + oH, hp, M * 8);
    for (int i = 0; i < ns; i++) {
      const SegIn& s = sg[i];
      Slot& l = slots[s.slot];
      fs[i] = {s.slot, row, s.T, s.pos0, pg};
      ((GdnSeg*)(h + oG))[i] = {
          row, s.T, l.npend, l.histoff, s.commit, 0, l.S, l.hist[l.flip], l.hist[l.flip ^ 1], l.pend[l.flip], l.pend[l.flip ^ 1]};
      if (main) {
        l.flip ^= 1;
        l.npend = l.histoff = 0;
      }
      memcpy(h + oP + pg * 4, s.pages, s.npages * 4);
      for (int t = 0; t < s.T; t++) ((int*)(h + oR))[row + t] = i;
      for (int k = s.pos0 / 4; k <= (s.pos0 + s.T - 1) / 4; k++) kv.push_back({i, k});
      row += s.T;
      pg += s.npages;
    }
    b.maxblk = div_up(maxpos, PG) * 64;
    b.scn.clear();
    b.sparse = maxpos / 4 > SELECT;
    b.scrows = M;
    std::vector<ScU> su;
    if (b.sparse) {  // up to SELECT blocks every token sees all of them and nothing has to be scored
      b.scrows = (int)std::min<int64_t>(M, sc_elems / b.maxblk);
      const int PR = std::max(1, std::min(32, (int)((int64_t)M * div_up(maxpos, PG) / 4 / 384)));
      for (int r0 = 0; r0 < M; r0 += b.scrows) {
        const int n0 = su.size();
        for (int i = 0; i < ns; i++) {
          const Seg& s = fs[i];
          const int a = std::max(r0, s.row0), z = std::min(std::min(M, r0 + b.scrows), s.row0 + s.T);
          for (int r = a; r < z; r += 4) {
            const int n = std::min(4, z - r), last = s.pos0 + r + n - 1 - s.row0;
            if ((last + 1) / 4 <= SELECT) continue;
            const int pe = div_up((last + 1) / 4, 64);
            for (int p = 0; p < pe; p += PR) su.push_back({i, r, n, p, std::min(pe, p + PR)});
          }
        }
        b.scn.push_back((int)su.size() - n0);
      }
    }
    const size_t oK = put(kv.size() * sizeof(KvU)), oU = put(su.size() * sizeof(ScU)), oE = put((size_t)M * EMB),
                 oN = put(main ? (size_t)M * NGR : 0);
    memcpy(h + oK, kv.data(), kv.size() * sizeof(KvU));
    if (!su.empty()) memcpy(h + oU, su.data(), su.size() * sizeof(ScU));
    b.nkv = kv.size();
    b.ns = ns;
    std::vector<int> tk(M);
    std::vector<int64_t> ng(main ? (size_t)M * 16 : 0);
    row = 0;
    for (int i = 0; i < ns; i++)
      for (int t = 0; t < sg[i].T; t++, row++) {
        tk[row] = sg[i].toks[t];
        if (main)
          ngram(tk[row], t >= 1 ? sg[i].toks[t - 1] : sg[i].prev[0],
                t >= 2   ? sg[i].toks[t - 2]
                : t == 1 ? sg[i].prev[0]
                         : sg[i].prev[1],
                &ng[(size_t)row * 16]);
      }
    uint8_t *e = (uint8_t*)h + oE, *n = (uint8_t*)h + oN;
    auto fill = [&](int a, int z) {
      for (int r = a; r < z; r++) {
        memcpy(e + (size_t)r * EMB, emb + (size_t)tk[r] * EMB, EMB);
        if (!main) continue;
        if (r + 4 < z)
          for (int k = 0; k < 16; k++) {
            const uint8_t* q = ngram_row(ng[(size_t)(r + 4) * 16 + k]);
            __builtin_prefetch(q);
            __builtin_prefetch(q + 64);
          }
        for (int k = 0; k < 16; k++) memcpy(n + (size_t)r * NGR + k * (NGR / 16), ngram_row(ng[(size_t)r * 16 + k]), NGR / 16);
      }
    };
    if (M < 64) fill(0, M);
    else {
#pragma omp parallel for num_threads(8) schedule(static)
      for (int k = 0; k < 8; k++) fill((int)((int64_t)M * k / 8), (int)((int64_t)M * (k + 1) / 8));
    }
    CK(cudaMemcpyAsync(d, h, off, cudaMemcpyHostToDevice, st));
    b.seg = (Seg*)(d + oS);
    b.gd = (GdnSeg*)(d + oG);
    b.rseg = (int*)(d + oR);
    b.lrows = (int*)(d + oL);
    b.pages = (int*)(d + oP);
    b.kv = (KvU*)(d + oK);
    b.scu = (ScU*)(d + oU);
    b.emb = (uint8_t*)d + oE;
    b.ng = (uint8_t*)d + oN;
    b.hp = (const f16* const*)(d + oH);
  }

  // ---- residual streams ----
  void write(const f16* xin, f16* x, const float* gn, int R, const f16* yy, const float* ij, const float* yf = nullptr) {
    k_hcw<<<R * 4, H_BLOCKS * 16, 0, st>>>(HcwP{xin, yy, yf, ij, gn, x, Qw, sQw, rs, R});
    pr("hc.write");
  }
  // Adds a block's output (yy, or the expert sums) to the streams and computes the mixed input of the next block; `to`: what the result is needed for.
  enum { MIX, FFN, HEAD };
  void mix(const Streams& w, const f16* xin, f16* x, int R, const f16* yy, const float* ij, bool experts = false, int to = MIX, float igs = 1) {
    write(xin, x, w.gn, R, yy, ij, experts ? esum : nullptr);
    const HcdP d{w.down.W, w.down.tb, MIX_BLOCKS + (w.down.N > D_MIX), Qw, sQw, Qr, sQr, inj, R};
    HcuP u{w.up.W, w.up.tb, Qr, sQr, w.gn, rs, x, Q, sQ, R};
    if (to == FFN) {
      u.x4 = (uint8_t*)x4;
      u.x4s = (uint8_t*)x4s;
      u.igs = igs;
      u.zero = esum;
    }
    if (to == HEAD) u.yo = hf32;
    if (R <= 32) k_hcdn<<<gr(R, 8) * d.pairs, 16 * HCD_PARTS * 4, 0, st>>>(d);
    else k_hcdn_big<<<gr(R, 16), d.pairs * 64, 0, st>>>(d);
    pr("hc.down");
    if (R <= 32) k_hcup<<<gr(R, 8) * H_BLOCKS, 512, 0, st>>>(u);
    else k_hcup_big<<<gr(R, 32) * H_BLOCKS, 128, 0, st>>>(u);
    pr("hc.up");
  }
  void embed() { k_embed<<<M, 256, 0, st>>>((const uint16_t*)b.emb, M, e0); }
  void ngrams(const f16* x) {
    k_ple_in<<<gr((size_t)M * H_BLOCKS, 4), 128, 0, st>>>(b.ng, ple.scale, M, Q, sQ);
    run_mul<O_F16>(ple.kv, Q, sQ, raw, M, ple.kv.N, st);
    const PleP p{raw, x, ple.nk, ple.nq, ple.nc, ple.conv, u, cv, X, b.seg, b.rseg, ringp, M};
    k_ple_mid<<<gr((size_t)M * 4, 4), 128, 0, st>>>(p);
    k_ple_add<<<gr((size_t)M * 4, 4), 128, 0, st>>>(p);
    k_ring<<<b.ns * RING, 256, 0, st>>>(b.seg, b.ns, cv, D_WIDE, 0, D_WIDE, ringp);
    pr("ngrams");
  }

  // ---- blocks ----
  AttP attp(const Layer& l) {
    return {raw,
            l.in.N,
            pool,
            page_bytes,
            (size_t)l.idx * KV_BYTES,
            b.pages,
            b.seg,
            b.rseg,
            l.qn,
            l.kn,
            l.iqn,
            l.ikn,
            ringi + (size_t)l.idx * NSLOT * RING * 128,
            iq,
            sc,
            b.maxblk,
            0,
            sel,
            nsel,
            Qo,
            sQo};
  }
  void attn(const Layer& l, bool kvonly, const int* rows = nullptr,
            int nr = 0) {  // kvonly: only stores keys and values; rows: compute outputs for these rows only
    if (kvonly) run_mul<O_F16>(l.kv, Q, sQ, raw + AR_K, M, l.in.N, st);
    else run_mul<O_F16>(l.in, Q, sQ, raw, M, l.in.N, st);
    pr("attn.in");
    AttP a = attp(l);
    k_kv<<<gr((size_t)b.nkv * 9, 8), 256, 0, st>>>(a, b.kv, b.nkv);
    k_ring<<<b.ns * RING, 32, 0, st>>>(b.seg, b.ns, raw, l.in.N, AR_IK, 128, ringi + (size_t)l.idx * NSLOT * RING * 128);
    pr("attn.kv");
    if (kvonly) return;
    if (b.sparse) {
      k_iq<<<gr((size_t)M * 4, 8), 256, 0, st>>>(a, M);
      int o = 0;
      for (size_t i = 0; i < b.scn.size(); i++) {
        a.row0 = (int)i * b.scrows;
        const int n = std::min(b.scrows, M - a.row0);
        if (b.scn[i]) k_score<<<gr(b.scn[i], 4), 128, 0, st>>>(a, b.scu + o, b.scn[i]);
        k_select<<<n, 256, 0, st>>>(a);
        o += b.scn[i];
      }
      a.row0 = 0;
    } else k_select<<<M, 256, 0, st>>>(a);
    pr("attn.select");
    if (!rows) nr = M;
    k_attn<<<nr * 2, 256, 0, st>>>(a, rows, nr);
    pr("attn.core");
    run_mul<O_F16>(l.out, Qo, sQo, y, nr, D_MODEL, st);
    pr("attn.out");
  }
  GdnP gdnp(const Layer& l) { return {HK, HV, l.idx, l.in.N, raw, l.conv, l.A, l.dt, l.nw, Qo, sQo}; }
  void gdn(const Layer& l) {
    run_mul<O_F16>(l.in, Q, sQ, raw, M, l.in.N, st);
    pr("gdn.in");
    const GdnP p = gdnp(l);
    if (b.ngp) k_gdn<<<b.ngp * HV, 512, 0, st>>>(p, b.gd);
    if (b.ns > b.ngp) k_gdn_block<<<(b.ns - b.ngp) * HV, 512, 0, st>>>(p, b.gd + b.ngp);
    pr("gdn.core");
    run_mul<O_F16>(l.out, Qo, sQo, y, M, D_MODEL, st);
    pr("gdn.out");
  }
  void moe(const Layer& l, int R) {  // adds the expert outputs to esum, which the mixed read before has cleared
    run_mul<O_F32>(l.rt, Q, sQ, rlog, R, RTR, st);
    const MoeP p{l.moe, D_MODEL, D_EXPERT, x4, x4s, 1 / l.igs, munits, nu, ctr, tok, prob, esum, D_MODEL, hacc, x4g};
    if (R <= 16) {
      k_route_small<<<1, 512, 0, st>>>(rlog, RTR, N_EXPERT, R, tok, prob, munits, nu, ctr);
      pr("moe.route");
      k_moe<<<48, 512, 0, st>>>(p);
      pr("moe.experts");
      return;
    }
    const bool big = R > 128;
    k_route<<<div_up(R, 4), 128, 0, st>>>(rlog, RTR, N_EXPERT, R, idx, w9);
    k_group<<<1, 1024, 0, st>>>(idx, w9, R, N_EXPERT, tok, prob, munits, nu, ctr, big ? UMAX : 32, tiles);
    pr("moe.route");
    if (!big) {
      k_moe<<<48, 512, 0, st>>>(p);
      pr("moe.experts");
      return;
    }
    k_moe_gather<<<192, 256, 0, st>>>(p, tiles, nu + 1);
    pr("moe.gather");
    k_moe_big<0><<<192, 256, 0, st>>>(p, midg);
    pr("moe.big.gu");
    CK(cudaMemsetAsync(hacc, 0, (size_t)R * D_MODEL * 2, st));
    k_moe_big<1><<<96, 512, 0, st>>>(p, midg);
    pr("moe.big.down");
    k_acc_add<<<div_up(R, 4), 256, 0, st>>>((const __half2*)hacc, esum, (size_t)R * D_MODEL);
    pr("moe.big.add");
  }

  // ---- output head ----
  void logits_of(int R) {  // hf32: last hidden states
    k_quant8<<<R, 256, 0, st>>>(hf32, D_MODEL, R, x8, sx8);
    if (full_head) return run_lin8(lm8, (uint4*)x8, sx8, logits, R, st);
    k_rot<<<R*(D_MODEL / ROT), 256, 0, st>>>(hf32, D_MODEL, hrot);
    k_quant8<<<R, 256, 0, st>>>(hrot, D_MODEL, R, x8r, sxr);
    run_head2(lm2, (uint4*)x8r, sxr, logits, R, st);
  }
  void topk(int R, int K) {  // the best candidates of every row with exact scores, in top_h
    if (full_head) {
      run_cands(logits, V, R, K, cm, top, top_h, st);
      check();
      return;
    }
    run_cands(logits, V, R, 4 * K, cm, top, nullptr, st);
    k_exact<<<R * 8, 256, 0, st>>>(lm8, x8, sx8, R, top);
    k_renorm<<<R, 256, 0, st>>>(logits, V, top);
    CK(cudaMemcpyAsync(top_h, top, R * sizeof(TopOut), cudaMemcpyDeviceToHost, st));
    pr("topk");
    check();
  }

  // ---- passes ----
  void rows_of(const RowCopy* rc, int nc, int n) {
    char* h = staging();
    memcpy(h, rc, nc * sizeof(RowCopy));
    CK(cudaMemcpyAsync(meta_d[mi], h, nc * sizeof(RowCopy), cudaMemcpyHostToDevice, st));
    k_rows<<<n * nc, 256, 0, st>>>((RowCopy*)meta_d[mi], b.lrows, n);
  }
  void forward(const SegIn* sg, int ns, const int* lrows, int R) {  // logits for the R rows in lrows
    upload(sg, ns, lrows, R, true, nullptr);
    if (prof) {
      sync();
      plast = sec();
    }
    embed();
    mix(L[0].ha, nullptr, X, M, e0, nullptr);
    for (int i = 0; i < NLAYER; i++) {
      const Layer& l = L[i];
      if (i == 1) {
        ngrams(X);
        dbg("ple", 0, X, (size_t)M * D_WIDE * 2);
        mix(l.ha, X, X, M, nullptr, nullptr);
      }
      if (l.attn) attn(l, false);
      else gdn(l);
      if (i == 0) dbg("mix", i, y, (size_t)M * D_MODEL * 2);
      mix(l.hf, X, X, M, y, inj, false, FFN, l.igs);
      moe(l, M);
      if (i == 0 || i + 1 == NLAYER) write(X, X, hout.gn, M, nullptr, inj, esum);
      else mix(L[i + 1].ha, X, X, M, nullptr, inj, true);  // before the n-gram memory and at the end there is no read to join
      dbg("x", i, X, (size_t)M * D_WIDE * 2);
    }
    if (R) {
      const RowCopy rc{(const char*)X, (char*)XG, D_WIDE * 2};
      rows_of(&rc, 1, R);
      staged();
      mix(hout, XG, XG, R, nullptr, nullptr, false, HEAD);
      logits_of(R);
      pr("head");
    }
    staged_all();
    check();
  }
  void head_rows() {  // copies rare tokens into the draft head
    const int n = hr.todo.size();
    if (!n) return;
    char* h = staging();
    memcpy(h, hr.todo.data(), n * 8);
    CK(cudaMemcpyAsync(meta_d[mi], h, n * 8, cudaMemcpyHostToDevice, st));
    k_nl4_rows<<<gr((size_t)n * D_MODEL / 8, 256), 256, 0, st>>>(dfull.W, (uint8_t*)dhead.W, dhead.tb, (int2*)meta_d[mi], n, D_MODEL);
    staged();
    hr.todo.clear();
  }
  // Pass of the draft layer over T rows per segment: row = (wide hidden state of position p, token at p + 1), stored at position p. Leaves the
  // wide output of the last row of each segment in mh and the best draft candidates in dtop_h.
  int ndr = 0;
  void mtp_pass(const SegIn* sg, int ns, const f16* const* hp, bool kvonly) {
    std::vector<int> last(ns);
    int row = 0;
    for (int i = 0; i < ns; i++) {
      row += sg[i].T;
      last[i] = row - 1;
      hr.seen(sg[i].toks, sg[i].T);
    }
    if (!kvonly) head_rows();
    upload(sg, ns, last.data(), kvonly ? 0 : ns, false, hp);
    if (prof) {
      sync();
      plast = sec();
    }
    const Layer& l = L.back();
    k_mtp_hidden<<<M * 4, H_BLOCKS * 16, 0, st>>>(b.hp, mtp_nh, M, Qw, sQw);
    run_mul<O_F16>(fch, Qw, sQw, XM, M * 4, D_MODEL, st);
    embed();
    k_mtp_emb<<<M, H_BLOCKS * 16, 0, st>>>(e0, mtp_ne, M, Q, sQ);
    run_mul<O_F16>(fce, Q, sQ, y, M, D_MODEL, st);
    pr("mtp.in");
    mix(l.ha, XM, XM, M, y, nullptr);
    dbg("m", 0, XM, (size_t)M * D_WIDE * 2);
    attn(l, kvonly, b.lrows, ns);
    if (kvonly) {
      staged();
      check();
      return;
    }
    const RowCopy rc[2] = {{(const char*)XM, (char*)XG, D_WIDE * 2}, {(const char*)inj, (char*)hd, 16}};
    rows_of(rc, 2, ns);
    mix(l.hf, XG, mh, ns, y, hd, false, FFN, l.igs);
    moe(l, ns);
    mix(hmtp, mh, mh, ns, nullptr, inj, true);
    Mat dh = dhead;
    const int N = dh.N = hr.rows();
    run_mul<O_F32>(dh, Q, sQ, dl, ns, N, st);
    run_cands(dl, N, ns, 32, cm, dtop, dtop_h, st);
    ndr = ns;
    pr("mtp.head");
    staged_all();
    check();
  }
  void drafts() {
    sync();
    for (int i = 0; i < ndr; i++) dout[i] = hr.pick(dtop_h[i]);
  }

  // ---- sequence state ----
  void save_rows(const std::vector<int>& rows, const std::vector<f16*>& dst) {  // hidden states of some rows of the last pass
    const int n = rows.size();
    char* h = staging();
    memcpy(h, rows.data(), n * 4);
    memcpy(h + 4096, dst.data(), n * 8);
    CK(cudaMemcpyAsync(meta_d[mi], h, 4096 + n * 8, cudaMemcpyHostToDevice, st));
    k_save<<<n, 256, 0, st>>>(X, (int*)meta_d[mi], (f16* const*)(meta_d[mi] + 4096));
    staged();
  }
  void reset_slot(int i) {
    Slot& s = slots[i];
    s.npend = s.histoff = 0;
    CK(cudaMemsetAsync(s.S, 0, s_bytes, st));
    CK(cudaMemsetAsync(s.hist[s.flip], 0, (size_t)NGDN * (3 + TD) * QKV * 2, st));
  }
  void flush(int slot) {  // fold the pending updates of a slot into its state so it can be copied
    Slot& l = slots[slot];
    if (!l.npend) return;
    const GdnSeg g{0, 0, l.npend, l.histoff, 1, 0, l.S, l.hist[l.flip], l.hist[l.flip ^ 1], l.pend[l.flip], l.pend[l.flip ^ 1]};
    char* h = staging();
    memcpy(h, &g, sizeof g);
    CK(cudaMemcpyAsync(meta_d[mi], h, sizeof g, cudaMemcpyHostToDevice, st));
    l.flip ^= 1;
    l.npend = l.histoff = 0;
    for (int k = 0; k < NLAYER; k++)
      if (!L[k].attn) k_gdn<<<HV, 512, 0, st>>>(gdnp(L[k]), (GdnSeg*)meta_d[mi]);
    staged();
  }
  size_t state_bytes() const { return s_bytes + h_bytes + (size_t)RING * D_WIDE * 2 + (size_t)NATT * RING * 256 + D_WIDE * 2; }
  void copy_state(int slot, char* p, bool save) {  // recurrent state, convolution windows, rings and last hidden state
    Slot& l = slots[slot];
    auto cp = [&](void* a, size_t n) {
      CK(cudaMemcpyAsync(save ? (void*)p : a, save ? a : (void*)p, n, cudaMemcpyDeviceToDevice, st));
      p += n;
    };
    auto cp2 = [&](void* a, size_t pitch, size_t w, size_t n) {
      CK(cudaMemcpy2DAsync(save ? (void*)p : a, save ? w : pitch, save ? a : (void*)p, save ? pitch : w, w, n, cudaMemcpyDeviceToDevice, st));
      p += w * n;
    };
    cp(l.S, s_bytes);
    cp2(l.hist[l.flip], (size_t)(3 + TD) * QKV * 2, (size_t)3 * QKV * 2, NGDN);
    const size_t w = RING * 256;
    cp(ringp + (size_t)slot * RING * D_WIDE, (size_t)RING * D_WIDE * 2);
    cp2((char*)ringi + slot * w, NSLOT * w, w, NATT);
    cp(l.h, D_WIDE * 2);
  }
  void copy_page(int d, int s) {
    CK(cudaMemcpyAsync(pool + (size_t)d * page_bytes, pool + (size_t)s * page_bytes, page_bytes, cudaMemcpyDeviceToDevice, st));
  }
  void thread_init() {
    CK(cudaSetDevice(0));
    omp_set_num_threads(8);
  }
};
