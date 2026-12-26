// Host side: minimal JSON reader and memory-mapped safetensors.
#pragma once
#include <fcntl.h>
#include <glob.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

struct Json {
  enum T { Nul, Bool, Num, Str, Arr, Obj } t = Nul;
  double n = 0;
  std::string s;
  std::vector<Json> a;
  std::map<std::string, Json> o;
  const Json& operator[](const char* k) const {
    static Json z;
    auto i = o.find(k);
    return i == o.end() ? z : i->second;
  }
  bool has(const char* k) const { return o.count(k); }
  int i(int d = 0) const { return t == Num ? (int)n : d; }
  static void ws(const char*& p) {
    while (*p == ' ' || *p == '\n' || *p == '\t' || *p == '\r') p++;
  }
  static Json parse(const char*& p) {
    Json j;
    ws(p);
    if (*p == '{') {
      j.t = Obj;
      p++;
      ws(p);
      while (*p != '}') {
        Json k = parse(p);
        ws(p);
        p++;
        j.o[k.s] = parse(p);
        ws(p);
        if (*p == ',') {
          p++;
          ws(p);
        }
      }
      p++;
    } else if (*p == '[') {
      j.t = Arr;
      p++;
      ws(p);
      while (*p != ']') {
        j.a.push_back(parse(p));
        ws(p);
        if (*p == ',') {
          p++;
          ws(p);
        }
      }
      p++;
    } else if (*p == '"') {
      j.t = Str;
      p++;
      while (*p != '"') {
        if (*p == '\\') { p++; }
        j.s += *p++;
      }
      p++;
    } else if (*p == 't' || *p == 'f') {
      j.t = Bool;
      j.n = *p == 't';
      p += *p == 't' ? 4 : 5;
    } else if (*p == 'n') p += 4;
    else {
      char* e;
      j.t = Num;
      j.n = strtod(p, &e);
      if (e == p) {
        fprintf(stderr, "bad JSON near %.20s\n", p);
        exit(1);
      }
      p = e;
    }
    return j;
  }
};
inline std::string read_file(const std::string& f) {
  FILE* h = fopen(f.c_str(), "rb");
  if (!h) {
    fprintf(stderr, "cannot open %s\n", f.c_str());
    exit(1);
  }
  std::string s;
  char b[65536];
  size_t n;
  while ((n = fread(b, 1, sizeof b, h))) s.append(b, n);
  fclose(h);
  return s;
}

struct Tensor {
  const uint8_t* p = nullptr;
  std::string dtype;
  std::vector<long> shape;
  size_t bytes = 0;
};
struct Checkpoint {
  Json cfg;
  std::unordered_map<std::string, Tensor> t;
  struct Map {
    void* p;
    size_t n;
    int fd;
  };
  std::vector<Map> maps;
  void open(const std::string& dir) {
    std::string cj = read_file(dir + "/config.json");
    const char* p = cj.c_str();
    cfg = Json::parse(p);
    glob_t g;
    ::glob((dir + "/*.safetensors").c_str(), 0, nullptr, &g);
    for (size_t i = 0; i < g.gl_pathc; i++) {
      int fd = ::open(g.gl_pathv[i], O_RDONLY);
      struct stat st;
      fstat(fd, &st);
      uint8_t* m = (uint8_t*)mmap(nullptr, st.st_size, PROT_READ, MAP_SHARED, fd, 0);
      if (m == MAP_FAILED) {
        perror("mmap");
        exit(1);
      }
      maps.push_back({m, (size_t)st.st_size, fd});
      uint64_t hn = *(uint64_t*)m;
      std::string h((char*)m + 8, hn);
      const char* q = h.c_str();
      header(q, m + 8 + hn);
    }
    globfree(&g);
    // DIR.mtp.safetensors beside the model directory (or $QWEN4_DRAFT): another draft layer; its tensors replace those of the checkpoint
    std::string dl = dir;
    while (!dl.empty() && dl.back() == '/') dl.pop_back();
    dl += ".mtp.safetensors";
    if (const char* e = getenv("QWEN4_DRAFT")) dl = e;
    if (int fd = ::open(dl.c_str(), O_RDONLY); fd >= 0) {
      struct stat st;
      fstat(fd, &st);
      uint8_t* m = (uint8_t*)mmap(nullptr, st.st_size, PROT_READ, MAP_SHARED, fd, 0);
      if (m == MAP_FAILED) {
        perror("mmap");
        exit(1);
      }
      maps.push_back({m, (size_t)st.st_size, fd});
      uint64_t hn = *(uint64_t*)m;
      std::string h((char*)m + 8, hn);
      header(h.c_str(), m + 8 + hn);
      fprintf(stderr, "engine: draft layer from %s\n", dl.c_str());
    }
    // read the files with parallel threads and map every page, so that the packing kernels do not fault on them one by one
    std::vector<std::thread> th;
    const size_t CH = 64ull << 20;
    std::vector<std::pair<uint8_t*, size_t>> work;
    size_t next = 0;
    for (auto& m : maps)
      for (size_t o = 0; o < m.n; o += CH) work.push_back({(uint8_t*)m.p + o, std::min(CH, m.n - o)});
    for (int k = 0; k < 8; k++)
      th.emplace_back([&] {
        for (size_t w; (w = __sync_fetch_and_add(&next, 1)) < work.size();) madvise(work[w].first, work[w].second, 22 /* MADV_POPULATE_READ */);
      });
    for (auto& x : th) x.join();
  }
  void header(const char* p, const uint8_t* base) {  // flat object of {dtype, shape, data_offsets}; far faster than the DOM
    Json::ws(p);
    p++;
    while (true) {
      Json::ws(p);
      if (*p == ',') {
        p++;
        continue;
      }
      if (*p == '}') break;
      Json k = Json::parse(p);
      Json::ws(p);
      p++;
      Json v = Json::parse(p);
      if (k.s == "__metadata__") continue;
      Tensor x;
      x.dtype = v["dtype"].s;
      for (auto& d : v["shape"].a) x.shape.push_back((long)d.n);
      size_t b = (size_t)v["data_offsets"].a[0].n, e = (size_t)v["data_offsets"].a[1].n;
      x.p = base + b;
      x.bytes = e - b;
      t[k.s] = x;
    }
  }
  const Tensor& get(const std::string& n) const {
    auto i = t.find(n);
    if (i == t.end()) {
      fprintf(stderr, "missing tensor %s\n", n.c_str());
      exit(1);
    }
    return i->second;
  }
  bool has(const std::string& n) const { return t.count(n); }
};
