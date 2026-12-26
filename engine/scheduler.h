#pragma once
// Scheduler: continuous batching, prefix cache with recurrent-state snapshots, speculative decoding with the MTP head.
#include <condition_variable>
#include <deque>
#include <functional>
#include <list>
#include <map>
#include <mutex>
#include <random>
#include <set>
#include "model.cuh"

typedef unsigned __int128 u128;
struct Hash {
  uint64_t a = 0x9e3779b97f4a7c15ull, b = 0xc2b2ae3d27d4eb4full;
  void add(int t) {
    a = (a ^ (uint64_t)(uint32_t)t) * 0x100000001b3ull;
    a ^= a >> 29;
    b = (b + (uint32_t)t + 1) * 0xff51afd7ed558ccdull;
    b ^= b >> 33;
  }
  bool operator==(const Hash& o) const { return a == o.a && b == o.b; }
};
struct Snap {
  int n;
  Hash h;
  std::vector<int> pages;
  int buf;
  uint64_t used;
  int newer = 0;
  bool root = false, hint = false;
  int64_t conv = 0;
};  // newer: later states of the same conversation; root: end of the system prompt
// Prompt lookup: earlier positions of every 4-gram, used to draft continuations of text that is being copied. An agent reads a file, edits it and
// reads it again, so the latest occurrence is often not the one being copied: the longest common suffix among the latest PROBE ones decides.
struct NGram {
  static constexpr int PROBE = 128, LMAX = 64;
  std::vector<int> tab, prev;
  std::vector<uint32_t> key;
  size_t mask = 0, n = 0;
  static uint32_t h(const int* t) {
    uint64_t x = (uint32_t)t[0];
    for (int i = 1; i < 4; i++) x = x * 0x9E3779B97F4A7C15ull + (uint32_t)t[i];
    return (uint32_t)((x * 0xD6E8FEB86659FD93ull) >> 32) | 1u;
  }
  size_t cell(uint32_t k) const {
    size_t i = (k >> 1) & mask;
    while (key[i] && key[i] != k) i = (i + 1) & mask;
    return i;
  }
  // index all 4-grams ending before the last position, i.e. whose continuation is known; prev links a position to the one before it with the same 4-gram
  void grow(const std::vector<int>& t) {
    if (tab.empty() || t.size() > tab.size() / 2) {
      size_t c = 1024;
      while (c < t.size() * 4) c *= 2;
      tab.assign(c, 0);
      key.assign(c, 0);
      prev.assign(c / 2 + 1, 0);
      mask = c - 1;
      n = 0;
    }
    for (; n + 4 < t.size(); n++) {
      const uint32_t k = h(&t[n]);
      const size_t i = cell(k);
      prev[n + 4] = key[i] ? tab[i] : 0;
      key[i] = k;
      tab[i] = (int)n + 4;
    }
  }
  // position following the best earlier occurrence of the current suffix, with the match length (the latest one among equals)
  int find(const std::vector<int>& t, int& len) const {
    len = 0;
    if (t.size() < 5) return -1;
    const int e = (int)t.size() - 1;
    const size_t i = cell(h(&t[e - 3]));
    if (!key[i]) return -1;
    int best = -1;
    for (int p = tab[i], c = 0; p && c < PROBE && len < LMAX; p = prev[p], c++) {
      int l = 0;
      while (l < LMAX && l < p && t[p - 1 - l] == t[e - l]) l++;
      if (l > len) {
        len = l;
        best = p;
      }
    }
    return len >= 4 ? best : -1;
  }
  static int cls(int len) { return len < 5 ? 0 : len < 7 ? 1 : len < 9 ? 2 : len < 12 ? 3 : len < 16 ? 4 : len < 24 ? 5 : len < 40 ? 6 : 7; }
};
// Processed distribution of one row: candidates with unnormalised weights, best first; a single entry stands for certainty.
struct Dist {
  std::vector<std::pair<float, int>> c;
  std::vector<double> w;
  double z = 0;
  float lz = 0;
  double at(int id) const {
    for (size_t i = 0; i < w.size(); i++)
      if (c[i].second == id) return w[i] / z;
    return 0;
  }
};
// Weighted straight line through (rows, time) of the latest steps.
struct Line {
  double n = 0, x = 0, y = 0, xx = 0, xy = 0;
  void add(double a, double b) {
    for (double* v : {&n, &x, &y, &xx, &xy}) *v *= 0.99;
    n += 1;
    x += a;
    y += b;
    xx += a * a;
    xy += a * b;
  }
  double slope() const {
    const double d = n * xx - x * x;
    return d > 0.5 * n ? std::max(0., (n * xy - x * y) / d) : n > 0 ? 0.3 * y / x : 0;
  }
  double at(double a) const { return n > 0 ? std::max(0.2 * y / n, (y + slope() * (n * a - x)) / n) : 0; }
};
struct Seq {
  int64_t id;
  os_params p;
  std::vector<int> toks;
  int nprompt, slot = -1, fed = 0, cached = 0, out = 0;
  std::vector<int> pages, hints, drafts;
  std::vector<Hash> hs;
  std::mt19937_64 rng;
  std::unordered_map<int, int> counts, all;
  double t0, tq = 0, tf = 0;
  int drafted = 0, accepted = 0;
  bool cancel = false, h_ok = false;
  float cum = 1;
  int64_t epoch = -1, conv = 0;
  NGram ng;
  int ngc = -1;
  int batch_row = 0, batch_T = 0;
  std::vector<Dist> qd;
  std::vector<int> qb;  // distributions the drafts were drawn from (empty: certain), and their confidence classes
  Seq() = default;
  Seq(const Seq&) = delete;
  ~Seq() {
    if (p.guide) p.guide_free(p.guide);
  }
};

struct os_engine {
  Model m;
  os_config cfg;
  std::thread th;
  std::mutex mu;
  std::condition_variable cv, cve;
  std::deque<std::unique_ptr<Seq>> waiting;
  std::vector<std::unique_ptr<Seq>> active;
  std::deque<os_event> events;
  std::set<int64_t> cancels;
  bool stop = false;
  int64_t next_id = 1;
  std::vector<int> refs, freep, freeslots, freebuf;
  std::list<Snap> snaps;
  char* snapmem;
  size_t snap_bytes;
  uint64_t tick = 0;
  os_stats st{};
  int KMAX, maxctx, maxchunk;
  double debt = 0, tfin = 0;
  int64_t nfin = 0, nconv = 0;
  int SMALL = 1024;
  FILE* trace = nullptr;
  static double now() { return Model::sec(); }

  void open(const char* dir, const os_config& c0) {
    cfg = c0;
    for (int i = 0; i < 16; i++) acc[0][i] = (i + 0.5f) / 16, acc[1][i] = 0.8f;
    if (cfg.small > 0) SMALL = cfg.small;
    maxchunk = std::max(cfg.chunk, cfg.chunk_busy);
    KMAX = std::min(cfg.max_draft, TD - 1);
    const int np = m.open(dir, cfg, maxchunk, maxctx);
    if (!m.drafts_on) KMAX = 0;
    refs.assign(np, 0);
    for (int i = np - 1; i >= 0; i--) freep.push_back(i);
    for (int i = cfg.max_batch - 1; i >= 0; i--) freeslots.push_back(i);
    snap_bytes = m.state_bytes();
    const int nb = std::max(4, (int)(cfg.snap_gb * 1e9 / snap_bytes));
    snapmem = m.dev<char>(snap_bytes * nb);
    for (int i = nb - 1; i >= 0; i--) freebuf.push_back(i);
    st.pages_total = np;
    m.sync();
    if (const char* f = getenv("QWEN4_TRACE")) trace = fopen(f, "w");
    fprintf(stderr, "engine: %.1f GB on the GPU, %d KV pages (%d tokens), %d snapshots of %.0f MB\n", m.mem / 1e9, np, np * PG, nb, snap_bytes / 1e6);
    th = std::thread([this] {
      m.thread_init();
      loop();
    });
  }
  // ---- memory ----
  void unref(int p) {
    if (--refs[p] == 0) freep.push_back(p);
  }
  void drop_snap(std::list<Snap>::iterator i) {
    for (int p : i->pages) unref(p);
    freebuf.push_back(i->buf);
    snaps.erase(i);
  }
  // States that their own conversation has left behind go first, then the least recently used. A paused session keeps its latest ones.
  static bool stale(const Snap& x) { return !x.root && x.newer >= (x.hint ? 12 : 3); }
  bool evict_one() {
    if (snaps.empty()) return false;
    auto b = snaps.begin();
    for (auto i = b; i != snaps.end(); ++i)
      if (stale(*i) != stale(*b) ? stale(*i) : i->used < b->used) b = i;
    drop_snap(b);
    return true;
  }
  int page() {
    while (freep.empty())
      if (!evict_one()) return -1;
    int p = freep.back();
    freep.pop_back();
    refs[p] = 1;
    return p;
  }
  bool grow(Seq& s, int n) {
    while ((int)s.pages.size() * PG < n) {
      int p = page();
      if (p < 0) return false;
      s.pages.push_back(p);
    }
    return true;
  }
  // ---- snapshots: recurrent state + conv window + last hidden state; KV pages are shared by reference ----
  void snapshot(Seq& s) {
    const int n = s.fed;
    if (n < 32) return;
    const Hash h = s.hs[n];
    for (auto& x : snaps)
      if (x.n <= n && x.h == s.hs[x.n]) {
        if (x.root) x.used = ++tick;
        if (x.n == n) {
          x.used = ++tick;
          return;
        }
      }
    for (auto& x : snaps)
      if (x.conv == s.conv) x.newer++;  // also ages branches the chat template has cut off
    while (freebuf.empty())
      if (!evict_one()) return;
    Snap x;
    x.n = n;
    x.h = h;
    x.conv = s.conv;
    x.hint = std::binary_search(s.hints.begin(), s.hints.end(), n);
    x.root = !s.hints.empty() && s.hints[0] == n;
    x.buf = freebuf.back();
    freebuf.pop_back();
    x.used = ++tick;
    x.pages.assign(s.pages.begin(), s.pages.begin() + div_up(n, PG));
    for (int p : x.pages) refs[p]++;
    m.flush(s.slot);
    m.copy_state(s.slot, snapmem + snap_bytes * x.buf, true);
    snaps.push_back(std::move(x));
  }
  void hashes(Seq& s) {
    if (s.hs.empty()) s.hs.push_back(Hash());
    while (s.hs.size() <= s.toks.size()) {
      Hash h = s.hs.back();
      h.add(s.toks[s.hs.size() - 1]);
      s.hs.push_back(h);
    }
  }
  void admit(Seq& s) {
    s.slot = freeslots.back();
    freeslots.pop_back();
    s.tq = now() - s.t0;
    Snap* best = nullptr;
    for (auto& x : snaps)
      if (x.n < s.nprompt && x.h == s.hs[x.n] && (!best || x.n > best->n)) best = &x;
    const bool gs = best && !best->root;
    s.conv = gs ? best->conv : ++nconv;  // a request that resumes a state continues its conversation
    if (!best) {
      m.reset_slot(s.slot);
      return;
    }
    best->used = ++tick;
    Slot& l = m.slots[s.slot];
    l.npend = l.histoff = 0;
    m.copy_state(s.slot, snapmem + snap_bytes * best->buf, false);
    s.fed = s.cached = best->n;
    s.h_ok = true;
    s.pages = best->pages;
    for (int p : s.pages) refs[p]++;
    if (best->n % PG) {
      int q = page();
      if (q >= 0) {
        m.copy_page(q, s.pages.back());
        unref(s.pages.back());
        s.pages.back() = q;
      } else {
        unref(s.pages.back());
        s.pages.pop_back();
        s.fed = s.cached = 0;
        for (int p : s.pages) unref(p);
        s.pages.clear();
        s.h_ok = false;
        m.reset_slot(s.slot);
      }
    }
  }
  // another request may have computed a longer shared prefix since this one was admitted
  void adopt(Seq& s) {
    for (auto& x : snaps)
      if (x.n >= s.fed + 256 && x.n < s.nprompt && x.h == s.hs[x.n]) {
        for (int p : s.pages) unref(p);
        s.pages.clear();
        freeslots.push_back(s.slot);
        s.fed = s.cached = 0;
        s.h_ok = false;
        admit(s);
        return;
      }
  }
  // ---- sampling ----
  void dist(Seq& s, const TopOut& t, Dist& d, bool guided = false) {
    const int n = std::min(t.n, (int)MAXCAND);
    auto& c = d.c;
    c.clear();
    d.w.clear();
    const os_params& p = s.p;
    d.lz = t.max + logf(t.lse);
    const bool pen = p.presence != 0 || p.frequency != 0 || p.repetition != 1;
    for (int i = 0; i < n; i++) {
      float v = t.v[i];
      if (pen) {
        auto a = s.counts.find(t.id[i]);
        if (a != s.counts.end()) v -= p.presence + p.frequency * a->second;
        if (p.repetition != 1 && s.all.count(t.id[i])) v = v > 0 ? v / p.repetition : v * p.repetition;
      }
      c.push_back({v, t.id[i]});
    }
    auto better = [](auto& a, auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); };
    if (guided && p.guide) {  // only tokens the constraint allows, best first and no more than can be drawn
      std::sort(c.begin(), c.end(), better);
      size_t k = 0;
      const size_t want = p.temperature <= 0 ? 1 : p.top_k > 0 ? p.top_k : c.size();
      for (size_t i = 0; i < c.size() && k < want; i++)
        if (p.guide_valid(p.guide, c[i].second, i == 0)) c[k++] = c[i];
      if (!k) c[k++] = {c.back().first, p.guide_force(p.guide)};
      c.resize(k);
    }
    if (p.temperature <= 0) {
      std::swap(c[0], *std::min_element(c.begin(), c.end(), better));
      c.resize(1);
      d.w.push_back(d.z = 1);
      return;
    }
    if (p.top_k > 0 && (int)c.size() > p.top_k) {
      std::partial_sort(c.begin(), c.begin() + p.top_k, c.end(), better);
      c.resize(p.top_k);
    } else std::sort(c.begin(), c.end(), better);
    double z = 0;
    for (auto& x : c) {
      d.w.push_back(exp((x.first - c[0].first) / p.temperature));
      z += d.w.back();
    }
    const double cut = p.top_p < 1 ? p.top_p * z : 1e300;
    double acc = 0;
    size_t k = 0;
    for (; k < c.size(); k++) {
      if (k && (acc >= cut || d.w[k] < p.min_p)) break;
      acc += d.w[k];
    }
    c.resize(k);
    d.w.resize(k);
    d.z = acc;
  }
  static double uni(Seq& s) { return std::uniform_real_distribution<double>(0, 1)(s.rng); }
  static int draw(Seq& s, const std::vector<double>& w, double z) {
    if (w.size() == 1) return 0;
    double u = uni(s) * z;
    size_t i = 0;
    for (; i + 1 < w.size(); i++) {
      if (u < w[i]) break;
      u -= w[i];
    }
    return i;
  }
  // Next token of a verified row. With a draft x drawn from q, x is kept with probability min(1, p(x) / q(x)) and otherwise replaced by a draw
  // from max(0, p - q), so the result always follows p. q == nullptr: the draft was certain.
  int sample(Seq& s, const TopOut& t, float* lp, bool drafted, int x, const Dist* q) {
    static thread_local Dist d;
    static thread_local std::vector<double> r;
    dist(s, t, d, true);
    int k = -1;
    if (drafted) {
      const double px = d.at(x), qx = q ? q->at(x) : 1;
      if (px > 0 && (px >= qx || uni(s) * qx < px)) {
        for (size_t i = 0; i < d.w.size(); i++)
          if (d.c[i].second == x) k = i;
      } else {
        r.clear();
        double z = 0;
        for (size_t i = 0; i < d.w.size(); i++) {
          const double y = std::max(0., d.w[i] / d.z - (q ? q->at(d.c[i].second) : d.c[i].second == x));
          r.push_back(y);
          z += y;
        }
        k = z > 1e-9 ? draw(s, r, z) : draw(s, d.w, d.z);
      }
    } else k = draw(s, d.w, d.z);
    *lp = d.c[k].first - d.lz;
    return d.c[k].second;
  }
  // Measured chance that a draft survives, by the probability it was drawn with (0: greedy requests, 1: sampled ones), and per looked-up token by the
  // length of the match.
  float acc[2][16], nga[8] = {.84f, .86f, .88f, .895f, .915f, .93f, .945f, .975f};
  long ngs[8][3] = {};
  static int cls(float q) { return std::min(15, std::max(0, (int)(q * 16))); }
  // Measured costs [s] for draft_p = 0: decode-only steps by rows, steps with 2^i prefill tokens, one draft pass; and the usual chance of a next draft.
  Line tdec;
  double tpre[20] = {}, tpass = 0, pnext = 0.85, ngm = -0.08;
  static int lg(int n) {
    int i = 0;
    while (n >>= 1) i++;
    return std::min(i, 19);
  }
  // ---- main loop ----
  void emit(Seq& s, const int* t, const float* lp, int n, int fin) {
    os_event e{};
    e.id = s.id;
    e.n = n;
    memcpy(e.tokens, t, n * 4);
    memcpy(e.logprobs, lp, n * 4);
    e.finish = fin;
    e.prompt_tokens = s.nprompt;
    e.cached_tokens = s.cached;
    e.completion_tokens = s.out;
    e.drafted = s.drafted;
    e.accepted = s.accepted;
    e.t_queue = s.tq;
    e.t_first = s.tf;
    e.t_total = now() - s.t0;
    {
      std::lock_guard<std::mutex> l(mu);
      events.push_back(e);
    }
    cve.notify_all();
  }
  void release(Seq& s) {
    nfin++;
    for (int p : s.pages) unref(p);
    s.pages.clear();
    freeslots.push_back(s.slot);
    s.slot = -1;
  }
  void loop() {
    while (true) {
      {
        std::unique_lock<std::mutex> l(mu);
        auto gauges = [&] {
          st.active = active.size();
          st.waiting = waiting.size();
          st.pages_free = freep.size();
          st.snaps = snaps.size();
        };
        gauges();
        cv.wait(l, [&] { return stop || !active.empty() || !waiting.empty(); });
        if (stop) return;
        for (auto i = waiting.begin(); i != waiting.end() && !freeslots.empty();) {
          if ((*i)->epoch == nfin && !active.empty()) {
            ++i;
            continue;
          }  // preempted: wait until somebody finishes
          active.push_back(std::move(*i));
          i = waiting.erase(i);
          Seq& s = *active.back();
          hashes(s);
          admit(s);
        }
        for (auto& s : active)
          if (cancels.count(s->id)) {
            s->cancel = true;
            cancels.erase(s->id);
          }
        for (auto i = waiting.begin(); i != waiting.end();)
          if (cancels.count((*i)->id)) {
            Seq& s = **i;
            cancels.erase(s.id);
            os_event e{};
            e.id = s.id;
            e.finish = 3;
            e.prompt_tokens = s.nprompt;
            events.push_back(e);
            i = waiting.erase(i);
          } else ++i;
        gauges();
      }
      for (size_t i = 0; i < active.size();)
        if (active[i]->cancel) {
          emit(*active[i], nullptr, nullptr, 0, 3);
          release(*active[i]);
          active.erase(active.begin() + i);
        } else i++;
      if (active.empty()) continue;
      const double t0 = now();
      step();
      st.busy_s += now() - t0;
      st.steps++;
    }
  }
  bool is_stop(const Seq& s, int t) const {
    if (s.p.ignore_eos) return false;
    for (int i = 0; i < s.p.n_stop; i++)
      if (s.p.stop_ids[i] == t) return true;
    return false;
  }
  void step() {
    std::vector<SegIn> sg;
    std::vector<Seq*> sq;
    std::vector<int> lr;
    std::vector<std::vector<int>> tk;
    tk.reserve(active.size() * 2);
    int row = 0;
    bool dec = false;
    for (auto& s : active) dec |= s->fed >= s->nprompt;
    std::vector<Seq*> fail;
    auto add = [&](Seq& s, int T, bool commit) {
      if (!grow(s, s.fed + T)) {
        fail.push_back(&s);
        return false;
      }
      s.batch_row = row;
      s.batch_T = T;
      tk.push_back(std::vector<int>(s.toks.begin() + s.fed, s.toks.begin() + std::min<size_t>(s.fed + T, s.toks.size())));
      if (!commit) tk.back().insert(tk.back().end(), s.drafts.begin(), s.drafts.end());
      sg.push_back({s.slot,
                    T,
                    s.fed,
                    commit,
                    tk.back().data(),
                    s.pages.data(),
                    (int)s.pages.size(),
                    {s.fed > 0 ? s.toks[s.fed - 1] : -1, s.fed > 1 ? s.toks[s.fed - 2] : -1}});
      sq.push_back(&s);
      row += T;
      return true;
    };
    for (auto& s : active)
      if (s->fed >= s->nprompt) {
        const int T = 1 + (int)s->drafts.size();
        const int r0 = row;
        if (add(*s, T, false))
          for (int i = 0; i < T; i++) lr.push_back(r0 + i);
      }
    // prefill order: shortest remaining prompt first, waiting time counts as progress so that long prompts do not starve
    std::vector<Seq*> pf;
    for (auto& s : active)
      if (s->fed < s->nprompt) {
        adopt(*s);
        pf.push_back(s.get());
      }
    const double tn = now();
    auto key = [&](Seq* s) { return (s->nprompt - s->fed) - 1000.0 * (tn - s->t0); };
    std::sort(pf.begin(), pf.end(), [&](Seq* a, Seq* b) { return key(a) < key(b); });
    int budget = dec ? cfg.chunk_busy : cfg.chunk;
    const int ndec = sg.size();
    const bool small = std::any_of(pf.begin(), pf.end(), [&](Seq* s) { return s->nprompt - s->fed <= SMALL; });
    if (!dec && (active.size() > 1 || now() - tfin < 5))
      budget = std::min(budget, std::max(2048, cfg.chunk_busy));  // others may join soon: keep steps short
    if (small) budget = SMALL;
    else if (dec && debt > 0) budget = 0;  // short prompts run in a step of their own, otherwise pay the decode debt first
    for (Seq* s : pf)
      if (budget > 0) {
        const int left = s->nprompt - s->fed;
        if (small && left > SMALL) continue;
        int T = std::min(budget, left);
        for (int h : s->hints)
          if (h > s->fed) {
            T = std::min(T, h - s->fed);
            break;
          }
        const int r0 = row;
        if (!add(*s, T, true)) continue;
        budget -= T;
        if (s->fed + T == s->nprompt) lr.push_back(r0 + T - 1);
      }
    for (Seq* f : fail) {  // out of KV memory: put a prefilling request back into the queue, abort only as a last resort
      Seq* v = f->fed < f->nprompt && active.size() > 1 ? f : nullptr;
      if (!v)
        for (auto& x : active)
          if (x->fed < x->nprompt && x.get() != f && std::find(sq.begin(), sq.end(), x.get()) == sq.end()) v = x.get();
      const size_t i = std::find_if(active.begin(), active.end(), [&](auto& x) { return x.get() == (v ? v : f); }) - active.begin();
      if (i == active.size()) continue;
      release(*active[i]);
      if (v) {
        nfin--;
        st.preempted++;
        v->fed = v->cached = 0;
        v->h_ok = false;
        v->epoch = nfin;
        std::lock_guard<std::mutex> l(mu);
        waiting.push_front(std::move(active[i]));
      } else {
        fprintf(stderr, "engine: out of KV memory, request %ld aborted\n", (long)f->id);
        emit(*f, nullptr, nullptr, 0, 4);
      }
      active.erase(active.begin() + i);
    }
    if (sg.empty()) return;
    const int64_t out0 = st.output_tokens;
    const int npre = row - (ndec ? sg[ndec - 1].T + sq[ndec - 1]->batch_row : 0);
    const double tf0 = now();
    const int R = lr.size();
    st.rows += row;
    m.forward(sg.data(), sg.size(), lr.data(), R);
    if (R) {
      m.topk(R, 64);
      m.sync();
    }
    const double tf1 = now();
    st.t_forward += tf1 - tf0;
    if (ndec && !npre) tdec.add(row, tf1 - tf0);
    else if (npre) {
      double& t = tpre[lg(npre)];
      t += (tf1 - tf0 - t) * (t > 0 ? 0.1 : 1);
    }
    // verification
    struct Mt {
      Seq* s;
      int T, pos;
    };
    std::vector<Mt> kvo, dr;
    std::vector<const f16*> hk, hd;
    std::vector<int> tkk, tkd;
    std::vector<int> crow;
    std::vector<f16*> cdst;
    std::vector<std::pair<Seq*, int>> fin;
    int lri = 0;
    const int H = D_WIDE;
    for (size_t i = 0; i < sg.size(); i++) {
      Seq& s = *sq[i];
      const bool d = (int)i < ndec;
      if (!d) {  // prefill segment
        const int o = s.fed, T = sg[i].T, r0 = s.batch_row;
        s.fed += T;
        st.prompt_tokens += T;
        if (m.drafts_on) {
          const int f = s.h_ok ? 0 : 1;
          if (T - f > 0) {
            kvo.push_back({&s, T - f, o - 1 + f});
            for (int j = f; j < T; j++) {
              hk.push_back(j ? m.X + (size_t)(r0 + j - 1) * H : m.slots[s.slot].h);
              tkk.push_back(s.toks[o + j]);
            }
          }
          crow.push_back(r0 + T - 1);
          cdst.push_back(m.slots[s.slot].h);
          s.h_ok = true;
        }
        if (s.fed < s.nprompt) continue;
      }
      // sample row by row until a draft is rejected
      int got[TD + 1];
      float lps[TD + 1];
      int n = 0, f = 0;
      const int T = d ? sg[i].T : 1;
      for (int j = 0; j < T && !f; j++) {
        const bool dj = j + 1 < T;
        const bool sm = dj && j < (int)s.qd.size();
        got[n] = sample(s, m.top_h[lri + j], &lps[n], dj, dj ? s.drafts[j] : 0, sm && !s.qd[j].w.empty() ? &s.qd[j] : nullptr);
        if (sm) {
          float& a = acc[s.p.temperature > 0][s.qb[j]];
          a += ((got[n] == s.drafts[j]) - a) * (1.f / 64);
        }
        const int t = got[n++];
        if (s.p.guide) s.p.guide_advance(s.p.guide, t);
        s.toks.push_back(t);
        s.out++;
        s.counts[t]++;
        if (s.p.repetition != 1) s.all[t]++;
        if (is_stop(s, t)) f = 1;
        else if (s.out >= s.p.max_tokens || (int)s.toks.size() >= maxctx) f = 2;
        if (j + 1 < T && s.drafts[j] != t) break;
      }
      lri += T;
      if (s.out == n) {
        s.tf = now() - s.t0;
        st.cached_tokens += s.cached;
      }
      st.output_tokens += n;
      if (d) {
        s.drafted += T - 1;
        s.accepted += n - 1;
        st.drafted += T - 1;
        st.accepted += n - 1;
        if (s.ngc >= 0) {
          const int q = s.qd.size(), a = std::max(0, n - 1 - q);
          st.ngram_drafted += T - 1 - q;
          st.ngram_accepted += a;
          ngs[s.ngc][0]++;
          ngs[s.ngc][1] += T - 1 - q;
          ngs[s.ngc][2] += a;
          if (n - 1 >= q) {
            float& r = nga[s.ngc];
            for (int z = 0; z < a; z++) r += (1 - r) / 256;
            if (n < T && !f) r -= r / 256;
          }
        }
        Slot& l = m.slots[s.slot];
        l.npend = l.histoff = n;
        s.fed += n;
      }
      hashes(s);
      emit(s, got, lps, n, f);
      s.drafts.clear();
      s.qd.clear();
      s.qb.clear();
      s.cum = 1;
      s.ngc = -1;
      if (m.drafts_on) {
        const int rows = d ? n : 1;
        auto& v = f ? kvo : dr;
        auto& hv = f ? hk : hd;
        auto& tv = f ? tkk : tkd;
        v.push_back({&s, rows, s.fed - rows});
        for (int j = 0; j < rows; j++) {
          hv.push_back(m.X + (size_t)(s.batch_row + (d ? j : sg[i].T - 1)) * H);
          tv.push_back(s.toks[s.fed - rows + j + 1]);
        }
      }
      if (f) {
        fin.push_back({&s, f});
        if (d) {
          crow.push_back(s.batch_row + n - 1);
          cdst.push_back(m.slots[s.slot].h);
        }
      }
    }
    if (!kvo.empty()) {
      auto a = segs(kvo, tkk);
      m.mtp_pass(a.data(), a.size(), hk.data(), true);
    }
    if (!crow.empty()) m.save_rows(crow, cdst);
    for (size_t i = ndec; i < sq.size(); i++) {
      const Seq& s = *sq[i];
      if (std::binary_search(s.hints.begin(), s.hints.end(), s.fed) || (s.fed == s.nprompt && (s.hints.empty() || s.hints.back() + 64 < s.nprompt)))
        snapshot(*sq[i]);
    }
    if (!fin.empty()) tfin = now();
    for (auto& [s, f] : fin) {
      snapshot(*s);
      release(*s);
      for (size_t i = 0; i < active.size(); i++)
        if (active[i].get() == s) {
          active.erase(active.begin() + i);
          break;
        }
    }
    const double tf2 = now();
    st.t_cpu += tf2 - tf1;
    // drafting: first pass covers the accepted rows, further passes extend one token at a time
    // A rejected row costs the more the more streams share a step's fixed cost, so the bar rises with their number.
    const int nd = std::max<int>(1, dr.size()), KM = KMAX;
    const float bar = cfg.draft_p + std::max(0.f, 0.65f - cfg.draft_p) * (1 - 1.f / nd);
    // draft_p = 0: a row or a pass is worth it while it brings more tokens per second than the next step has without it.
    const bool aut = cfg.draft_p <= 0;
    int np = 0, left = 0;
    for (auto& s : active)
      if (s->fed < s->nprompt) {
        const int l = s->nprompt - s->fed;
        if (l <= SMALL) np += l;
        else left = std::max(left, l);
      }
    if (np) np = std::min(np, SMALL);
    else if (left && npre <= SMALL && debt <= tf2 - tf0) np = std::min(left, cfg.chunk_busy);
    const double tp = np ? tpre[lg(np)] : 0, cr = tp > 0 ? std::min(tdec.slope(), tp / np) : tdec.slope();
    double T = (tp > 0 ? tp : tdec.at(nd)) + tpass, E = nd;
    int passes = 0;
    const double td0 = now();
    if (KMAX > 0)
      for (int k = 0; !dr.empty() && k < KM; k++) {
        if (aut && k) {
          double g = 0;
          for (auto& x : dr) g += x.s->cum;
          if (g * pnext * T < E * (tpass + cr * dr.size())) break;
          T += tpass;
        }
        bool ok = true;
        for (auto& x : dr) ok &= grow(*x.s, x.pos + x.T + 1);
        if (!ok) break;
        auto a = segs(dr, tkd);
        m.mtp_pass(a.data(), a.size(), hd.data(), false);
        m.drafts();
        st.draft_passes++;
        passes++;
        std::vector<Mt> nx;
        std::vector<const f16*> nh;
        std::vector<int> nt;
        for (size_t i = 0; i < dr.size(); i++) {
          Seq& s = *dr[i].s;
          DraftOut o = m.dout[i];
          Dist q;
          dist(s, m.dtop_h[i], q);
          {
            const int k = draw(s, q.w, q.z);
            o = {q.c[k].second, s.p.temperature > 0 ? (float)(q.w[k] / q.z) : o.p};
          }
          if (s.p.temperature <= 0) q.w.clear();
          const int qc = cls(o.p);
          const float ac = acc[s.p.temperature > 0][qc];
          s.cum *= ac;
          if (k) pnext += (ac - pnext) / 256;
          const int room = s.p.max_tokens - s.out - 1;
          if (cfg.ngram) {  // a lookup match that agrees with the MTP draft replaces the remaining passes
            if (k == 0) s.ng.grow(s.toks);
            s.toks.insert(s.toks.end(), s.drafts.begin(), s.drafts.end());
            int len, q = s.ng.find(s.toks, len);
            const int base = (int)s.toks.size() - (int)s.drafts.size(), nc = NGram::cls(len);
            const float pl = nga[nc];
            std::vector<int> v;
            if (q >= 0 && q < base && s.toks[q] == o.tok && pl > pnext - ngm)
              for (int z = 0; (int)s.drafts.size() + z < std::min(KM, room); z++) v.push_back(q + z < base ? s.toks[q + z] : v[q + z - base]);
            s.toks.resize(base);
            if (v.size() > 2) {
              double c = s.cum;
              for (int t : v) {
                if (aut ? c * T < E * cr : c < bar) break;
                s.drafts.push_back(t);
                E += c;
                T += cr;
                c *= pl;
              }
              s.ngc = nc;
              continue;
            }
          }
          if ((aut ? s.cum * T < E * cr : s.cum < bar) || s.out + (int)s.drafts.size() + 1 >= s.p.max_tokens) continue;
          E += s.cum;
          T += cr;
          s.drafts.push_back(o.tok);
          s.qd.push_back(std::move(q));
          s.qb.push_back(qc);
          if ((int)s.drafts.size() < KM) {
            nx.push_back({&s, 1, dr[i].pos + dr[i].T});
            nh.push_back(m.mh + i * H);
            nt.push_back(o.tok);
          }
        }
        dr.swap(nx);
        hd.swap(nh);
        tkd.swap(nt);
      }
    if (passes) {
      const double t = (now() - td0) / passes;
      tpass += (t - tpass) * (tpass > 0 ? 0.05 : 1);
    }
    const double te = now();
    st.t_draft += te - tf2;
    if (npre > SMALL) debt = cfg.decode_share * (te - tf0);
    else if (debt > 0) debt -= te - tf0;
    if (trace)
      fprintf(trace, "%.6f %d %d %d %.3f %.3f %.3f %d %d\n", te, ndec, row - npre, npre, (tf1 - tf0) * 1e3, (tf2 - tf1) * 1e3, (te - tf2) * 1e3,
              (int)(st.output_tokens - out0),
              passes);  // time, decoding streams, their rows, prefill rows, forward, bookkeeping, drafting [ms], tokens, draft passes
  }
  template <class V>
  std::vector<SegIn> segs(const V& v, const std::vector<int>& t) {
    std::vector<SegIn> a;
    int o = 0;
    for (auto& x : v) {
      a.push_back({x.s->slot, x.T, x.pos, 0, t.data() + o, x.s->pages.data(), (int)x.s->pages.size()});
      o += x.T;
    }
    return a;
  }
};

extern "C" {
os_engine* os_open(const char* d, const os_config* c) {
  auto* e = new os_engine;
  e->open(d, *c);
  return e;
}
int64_t os_submit(os_engine* e, const int* t, int n, const os_params* p, const int* h, int nh) {
  if (n < 1 || n + 1 >= e->maxctx) {
    if (p->guide) p->guide_free(p->guide);
    return -1;
  }
  auto s = std::make_unique<Seq>();
  s->p = *p;
  s->toks.assign(t, t + n);
  s->nprompt = n;
  s->t0 = os_engine::now();
  s->rng.seed(p->seed);
  s->hints.assign(h, h + nh);
  if (p->repetition != 1)
    for (int i = 0; i < n; i++) s->all[t[i]]++;
  std::sort(s->hints.begin(), s->hints.end());
  int64_t id;
  {
    std::lock_guard<std::mutex> l(e->mu);
    id = s->id = e->next_id++;
    e->waiting.push_back(std::move(s));
  }
  e->cv.notify_all();
  return id;
}
void os_cancel(os_engine* e, int64_t id) {
  {
    std::lock_guard<std::mutex> l(e->mu);
    bool live = false;
    for (auto& s : e->active) live |= s->id == id;
    for (auto& s : e->waiting) live |= s->id == id;
    if (live) e->cancels.insert(id);
  }
  e->cv.notify_all();
}
int os_poll(os_engine* e, os_event* o, int max, int ms) {
  std::unique_lock<std::mutex> l(e->mu);
  e->cve.wait_for(l, std::chrono::milliseconds(ms), [&] { return !e->events.empty() || e->stop; });
  int n = 0;
  while (n < max && !e->events.empty()) {
    o[n++] = e->events.front();
    e->events.pop_front();
  }
  return n;
}
void os_get_stats(os_engine* e, os_stats* s) {
  std::lock_guard<std::mutex> l(e->mu);
  *s = e->st;
}
void os_tune(os_engine* e, int k, float p, int c, int b, int g, float d) {
  std::lock_guard<std::mutex> l(e->mu);
  if (k >= 0) e->KMAX = std::min(k, TD - 1);
  if (p >= 0) e->cfg.draft_p = p;
  if (c > 0) e->cfg.chunk = std::min(c, e->maxchunk);
  if (b > 0) e->cfg.chunk_busy = std::min(b, e->maxchunk);
  if (g >= 0) e->cfg.ngram = g;
  if (d >= 0) e->cfg.decode_share = d;
}
int os_max_context(os_engine* e) { return e->maxctx; }
void os_close(os_engine* e) {
  {
    std::lock_guard<std::mutex> l(e->mu);
    e->stop = true;
  }
  e->cv.notify_all();
  e->cve.notify_all();
  e->th.join();
  if (getenv("QWEN4_TRACE")) {
    for (int i = 0; i < 8; i++)
      fprintf(stderr, "lookup class %d: %ld times, %ld tokens, %ld kept, chance %.3f\n", i, e->ngs[i][0], e->ngs[i][1], e->ngs[i][2], e->nga[i]);
    for (int i = 0; i < 16; i++) fprintf(stderr, "%.2f ", e->acc[0][i]);
    fprintf(stderr, "next %.3f pass %.2f ms row %.2f ms\n", e->pnext, e->tpass * 1e3, e->tdec.slope() * 1e3);
  }
  delete e;
}
}
