// Checks and timings of the engine without the server. TOKENS.i32: token ids as raw 32-bit integers (tools/tokens.py makes them from a text).
//   engine_test DIR TOKENS.i32 nll CHUNK...    mean negative log-likelihood for several chunk sizes (negative: decode steps of that many rows), run twice, with a hash of the values
//   engine_test DIR TOKENS.i32 roll            steps with wrong drafts, snapshot and restore, a mixed batch, against a clean pass
//                                             (expert outputs are added in changing order, so relative differences of 0.1 to 0.35 of the rough scores are normal; the best token has to agree)
//   engine_test DIR TOKENS.i32 speed CTX CHUNK [PROF]   prefill and decode timings at a context length; PROF: with a profile per kernel
//   engine_test DIR TOKENS.i32 layers OUT      one pass over all tokens, the streams after every layer as raw f16 files in OUT (tools/compare_layers.py)
#include <cstring>
#include <fstream>
#include "../engine/model.cuh"

// -log p(tgt) of every row; one block of 256 threads per row
__global__ void k_nll(const float* l, const int* tgt, int V, float* out) {
  const float* p = l + (size_t)blockIdx.x * V;
  __shared__ float r[8];
  float m = -1e30f, s = 0;
  const int w = threadIdx.x >> 5;
  const bool first = !(threadIdx.x & 31);
  for (int i = threadIdx.x; i < V; i += 256) m = fmaxf(m, p[i]);
  m = warp_max(m);
  if (first) r[w] = m;
  __syncthreads();
  for (int i = 0; i < 8; i++) m = fmaxf(m, r[i]);
  for (int i = threadIdx.x; i < V; i += 256) s += expf(p[i] - m);
  s = warp_sum(s);
  __syncthreads();
  if (first) r[w] = s;
  __syncthreads();
  if (threadIdx.x) return;
  s = 0;
  for (int i = 0; i < 8; i++) s += r[i];
  out[blockIdx.x] = tgt[blockIdx.x] < 0 ? 0 : m + logf(s) - p[tgt[blockIdx.x]];
}

typedef std::vector<int> Ints;
static Model m;
static Ints tk;  // the model and the text
static Ints pages(int n, int from = 0) {
  Ints p(n);
  for (int i = 0; i < n; i++) p[i] = from + i;
  return p;
}
static SegIn seg(int slot, int p, int k, bool commit, const Ints& pg, const int* t, int base = 0) {
  return {slot, k, p, commit, t, pg.data(), (int)pg.size(), {p ? tk[base + p - 1] : -1, p > 1 ? tk[base + p - 2] : -1}};
}

static void nll(const char* dir, int argc, char** argv) {
  const int T = tk.size();
  setenv("QWEN4_FULL_HEAD", "1", 0);  // the server scores only the best candidates exactly, the others stay 2-bit estimates
  m.load(dir, 4096, 4096, 2, T / 256 + 2);
  const Ints pg = pages(T / 256 + 1);
  int* tg = m.dev<int>(4096);
  float* out = m.dev<float>(4096);
  for (int a = 4; a < argc; a++)
    for (int rep = 0; rep < 2; rep++) {
      const int C = atoi(argv[a]), n = abs(C);
      m.reset_slot(0);
      double s = 0, s2 = 0;
      uint64_t h = 0;
      Ints lr(n), t(n);
      std::vector<float> o(n);
      const double t0 = Model::sec();
      for (int p = 0; p < T; p += n) {
        const int k = std::min(n, T - p);
        for (int i = 0; i < k; i++) {
          lr[i] = i;
          t[i] = p + i + 1 < T ? tk[p + i + 1] : -1;
        }
        const SegIn q = seg(0, p, k, C > 0, pg, tk.data() + p);
        m.forward(&q, 1, lr.data(), k);
        if (C < 0) m.slots[0].npend = m.slots[0].histoff = k;
        m.sync();
        CK(cudaMemcpy(tg, t.data(), k * 4, cudaMemcpyHostToDevice));
        k_nll<<<k, 256, 0, m.st>>>(m.logits, tg, m.V, out);
        m.sync();
        CK(cudaMemcpy(o.data(), out, k * 4, cudaMemcpyDeviceToHost));
        for (int i = 0; i < k; i++) {
          s += o[i];
          if (p + i >= T / 2) s2 += o[i];
          uint32_t u;
          memcpy(&u, &o[i], 4);
          h = (h ^ u) * 0x100000001b3ull;
        }
      }
      printf("chunk %5d: NLL %.5f second half %.5f hash %016lx  %.0f tok/s\n", C, s / (T - 1), s2 / (T - 1 - T / 2), (unsigned long)h,
             T / (Model::sec() - t0));
      fflush(stdout);
    }
}

static void roll(const char* dir) {
  const int T = tk.size(), N = T / 256 + 2, E = T - 40;
  m.load(dir, 2048, 64, 6, 8 * N);
  std::vector<float> a(m.V), z(m.V);
  Ints P[5];
  for (int i = 0; i < 5; i++) P[i] = pages(N, i * N);
  auto get = [&](int r, std::vector<float>& v) {
    m.sync();
    CK(cudaMemcpy(v.data(), m.logits + (size_t)r * m.V, m.V * 4, cudaMemcpyDeviceToHost));
  };
  auto cmp = [&](const char* t) {
    double d = 0, n = 0;
    int x = 0, y = 0;
    for (int i = 0; i < m.V; i++) {
      d += (a[i] - z[i]) * (a[i] - z[i]);
      n += a[i] * a[i];
      if (a[i] > a[x]) x = i;
      if (z[i] > z[y]) y = i;
    }
    printf("%-60s rel diff %.2e  top %d %d%s\n", t, sqrt(d / n), x, y, x == y ? "" : "  DIFFERENT");
    fflush(stdout);
  };
  auto run = [&](int slot, int p, int k, bool commit, const int* t, bool logits) {
    const SegIn q = seg(slot, p, k, commit, P[slot], t);
    int lr[16];
    for (int i = 0; i < 16; i++) lr[i] = commit ? k - 1 : i;
    m.forward(&q, 1, lr, !logits ? 0 : commit ? 1 : k);
  };
  auto fill = [&](int slot, int n) {
    m.reset_slot(slot);
    for (int p = 0; p < n; p += 2048) run(slot, p, std::min(2048, n - p), true, tk.data() + p, p + 2048 >= n);
  };
  auto keep = [&](int slot, int n) { m.slots[slot].npend = m.slots[slot].histoff = n; };  // the first n rows of the last step are right
  fill(0, E);
  for (int i = 0; i < 32; i++) {
    run(0, E + i, 1, false, tk.data() + E + i, true);
    keep(0, 1);
  }
  get(0, a);
  fill(1, E);
  for (int i = 0; i < 32;) {
    const int n = std::min(1 + i % 3, 32 - i);
    int t[8];
    for (int j = 0; j < 8; j++) t[j] = j < n ? tk[E + i + j] : 1000 + 37 * i + j;
    run(1, E + i, 8, false, t, true);
    if (i + n >= 32) get(n - 1, z);
    keep(1, n);
    i += n;
  }
  cmp("eight rows per step, one to three right, vs single rows");
  m.flush(1);
  char* sn = m.dev<char>(m.state_bytes());
  m.copy_state(1, sn, true);
  m.reset_slot(2);
  m.copy_state(2, sn, false);
  for (int i = 0; i < N; i++) m.copy_page(P[2][i], P[1][i]);
  const int* last = tk.data() + E + 32;
  run(0, E + 32, 1, false, last, true);
  get(0, a);
  run(2, E + 32, 1, false, last, true);
  get(0, z);
  cmp("one row after a restore, vs the slot of single rows");
  a = z;
  m.slots[1].npend = 0;
  run(1, E + 32, 1, false, last, true);
  get(0, z);
  cmp("snapshot restored in another slot, vs its source");
  std::swap(a, z);
  m.slots[0].npend = 0;
  m.slots[2].npend = 0;
  fill(3, 700);
  m.reset_slot(4);
  const SegIn w[3] = {seg(4, 0, 3, false, P[4], tk.data()), seg(2, E + 32, 1, false, P[2], last), seg(3, 700, 900, true, P[3], tk.data() + 700)};
  const int lr = 3;
  m.forward(w, 3, &lr, 1);
  get(0, z);
  cmp("the same step beside one that decodes and one that prefills");
}

static void speed(const char* dir, int ctx, int C, bool prof) {
  constexpr int NS = 6;
  const int T = tk.size();
  m.load(dir, std::max(C, 2048), 96, NS, NS * (ctx / 256 + 12));
  while ((int)tk.size() < ctx + 64) tk.insert(tk.end(), tk.begin(), tk.begin() + T);
  const int step = std::max(0, ((int)tk.size() - ctx - 64) / 5);
  m.prof = prof;
  std::vector<Ints> pg;
  for (int i = 0; i < NS; i++) pg.push_back(pages(ctx / 256 + 2, i * (ctx / 256 + 2)));
  auto show = [&](const char* t, int reps) {
    double sum = 0;
    std::vector<std::pair<double, std::string>> o;
    for (auto& [k, v] : m.pt) {
      sum += v.first;
      o.push_back({v.first, k});
    }
    std::sort(o.rbegin(), o.rend());
    printf("%s: total %.2f ms\n", t, sum * 1e3 / reps);
    for (auto& [t, k] : o)
      printf("  %-12s %7.2f ms  %6.1f us each x%d\n", k.c_str(), t * 1e3 / reps, t * 1e6 / m.pt[k].second, m.pt[k].second / reps);
    m.pt.clear();
  };
  for (int i = 0; i < NS; i++) {
    const double t0 = Model::sec();
    for (int p = 0; p < ctx; p += C) {
      const int k = std::min(C, ctx - p), lr = k - 1;
      const SegIn q = seg(i, p, k, true, pg[i], tk.data() + i * step + p, i * step);
      if (p + C >= ctx) m.pt.clear();
      m.forward(&q, 1, &lr, 1);
    }
    m.sync();
    if (i < 2) printf("prefill %d tokens in chunks of %d: %.0f tok/s\n", ctx, C, ctx / (Model::sec() - t0));
    if (prof && i == 0) show("last chunk", 1);
  }
  m.pt.clear();
  Ints lr(96);
  for (int i = 0; i < 96; i++) lr[i] = i;
  std::vector<const f16*> hp;
  for (int i = 0; i < NS; i++) hp.push_back(m.X + (size_t)i * D_WIDE);
  const std::pair<int, int> shapes[] = {{1, 1}, {1, 4}, {1, 8}, {2, 6}, {4, 6}, {6, 6}};
  for (auto [n, k] : shapes) {
    std::vector<SegIn> q;
    for (int i = 0; i < n; i++) q.push_back(seg(i, ctx, k, false, pg[i], tk.data() + i * step + ctx, i * step));
    double b = 1e9, b2 = 1e9;
    for (int r = 0; r < 8; r++) {
      const double t0 = Model::sec();
      m.forward(q.data(), n, lr.data(), n * k);
      m.sync();
      b = std::min(b, Model::sec() - t0);
      for (int i = 0; i < n; i++) m.slots[i].npend = 0;
      if (!r) m.pt.clear();
    }
    if (prof) {
      char t[40];
      sprintf(t, "decode %d x %d", n, k);
      show(t, 7);
    }
    for (auto& x : q) x.T = 1;
    for (int r = 0; r < 8; r++) {
      const double t0 = Model::sec();
      m.mtp_pass(q.data(), n, hp.data(), false);
      m.sync();
      b2 = std::min(b2, Model::sec() - t0);
    }
    m.pt.clear();
    printf("decode %d x %d: %.2f ms, draft pass %.2f ms\n", n, k, b * 1e3, b2 * 1e3);
    fflush(stdout);
  }
}

static void layers(const char* dir, const std::string& out) {
  const int T = tk.size();
  m.load(dir, T, 32, 1, T / 256 + 2);
  m.tap = [&](const char* n, const void* p, size_t b) {
    std::vector<char> h(b);
    CK(cudaMemcpy(h.data(), p, b, cudaMemcpyDeviceToHost));
    std::ofstream(out + "/" + n + ".bin", std::ios::binary).write(h.data(), b);
  };
  const Ints pg = pages(T / 256 + 1);
  const SegIn s = seg(0, 0, T, true, pg, tk.data());
  const int lr = T - 1;
  m.forward(&s, 1, &lr, 1);
  std::vector<const f16*> hp;
  for (int i = 0; i + 1 < T; i++) hp.push_back(m.X + (size_t)i * D_WIDE);
  const SegIn q = seg(0, 0, T - 1, true, pg, tk.data() + 1);
  m.mtp_pass(&q, 1, hp.data(), false);
  m.drafts();
  m.dbg("mh", 0, m.mh, D_WIDE * 2);
  printf("draft %d p %.3f\n", m.dout[0].tok, m.dout[0].p);
}

int main(int argc, char** argv) {
  const std::string mode = argc > 3 ? argv[3] : "";
  if (argc > 2) {
    std::ifstream f(argv[2], std::ios::binary);
    for (int v; f.read((char*)&v, 4);) tk.push_back(v);
  }
  if (mode == "nll" && argc > 4) nll(argv[1], argc, argv);
  else if (mode == "roll" && tk.size() > 1700) roll(argv[1]);
  else if (mode == "speed" && argc > 5) speed(argv[1], atoi(argv[4]), atoi(argv[5]), argc > 6);
  else if (mode == "layers" && argc > 4) layers(argv[1], argv[4]);
  else {
    fprintf(stderr, "usage: engine_test DIR TOKENS.i32 nll CHUNK... | roll (more than 1700 tokens) | speed CTX CHUNK [PROF] | layers OUT\n");
    return 1;
  }
}
