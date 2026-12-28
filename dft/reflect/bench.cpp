// Compare two FFTW libraries through the public API in the same process.
// Build with assertions enabled. See README.md.
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <dlfcn.h>
#include <fftw3.h>
#include <limits>
#include <pthread.h>
#include <random>
#include <string>
#include <vector>

#ifdef NDEBUG
#error This benchmark requires assertions.
#endif

struct Library {
  void *handle;
  void *symbol(const char *name) {
    auto p = dlsym(handle, name);
    assert(p);
    return p;
  }
#define API(name)                                                              \
  decltype(&fftw_##name) name =                                                \
      reinterpret_cast<decltype(&fftw_##name)>(symbol("fftw_" #name))
  API(plan_dft_1d);
  API(execute);
  API(sprint_plan);
  API(free);
  API(forget_wisdom);
  API(destroy_plan);
  API(flops);
#undef API
  explicit Library(const char *path) : handle(open(path)) {}
  static void *open(const char *path) {
    int flags = RTLD_NOW | RTLD_LOCAL;
#ifdef RTLD_FIRST
    flags |= RTLD_FIRST;
#endif
    void *h = dlopen(path, flags);
    if (!h) {
      fprintf(stderr, "%s\n", dlerror());
      abort();
    }
    return h;
  }
};

static uint64_t now() {
#ifdef __APPLE__
  return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
#else
  timespec t;
  assert(clock_gettime(CLOCK_MONOTONIC_RAW, &t) == 0);
  return uint64_t(t.tv_sec) * 1000000000 + t.tv_nsec;
#endif
}
#ifdef __x86_64__
constexpr int min_size = 16;
#else
constexpr int min_size = 32;
#endif
constexpr int capacity = 8192;
alignas(128) static double x[2 * capacity], y[2 * capacity],
    reference[2 * capacity];
static fftw_complex *as_complex(double *p) {
  return reinterpret_cast<fftw_complex *>(p);
}

struct Trial {
  int n, sign;
  unsigned flags;
  const char *mode;
};

static void compare(Library &stock, Library &patch, Trial t, unsigned seed,
                    int rounds, std::mt19937_64 &rng) {
  int n = t.n, len = 2 * n;
  // Every variant uses exactly the same storage. Restore input after planning.
  Library *lib[] = {&stock, &patch};
  fftw_plan plans[2];
  bool reflect[2];
  int first = rng() & 1;
  for (int j = 0; j < 2; j++) {
    int v = first ^ j;
    Library &l = *lib[v];
    l.forget_wisdom();
    auto begin = now();
    plans[v] = l.plan_dft_1d(n, as_complex(x), as_complex(y), t.sign,
                             t.flags | FFTW_PRESERVE_INPUT);
    auto elapsed = now() - begin;
    assert(plans[v]);
    char *p = l.sprint_plan(plans[v]);
    assert(p);
    reflect[v] = strstr(p, "dft-reflect-") != nullptr;
    if (v && t.flags == FFTW_ESTIMATE && n >= min_size && n <= 2048 && !(n & (n - 1)))
      assert(reflect[v]);
    for (char *c = p; *c; c++)
      if (*c == '\n' || *c == ',')
        *c = ' ';
    double a, m, f;
    l.flops(plans[v], &a, &m, &f);
    fprintf(stderr, "%u,%d,%d,%s,%d,%d,%.6f,%.0f,%.0f,%.0f,%s\n", seed, n,
            t.sign, t.mode, v, j, elapsed / 1e6, a, m, f, p);
    l.free(p);
  }
  assert(!reflect[0]);
  int loops = std::max(32, 1048576 / n);
  std::vector<double> saved(len);
  first = rng() & 1;
  for (int r = -1; r < rounds; r++) {
    for (double &a : saved)
      a = std::uniform_real_distribution<>(-1, 1)(rng);
    std::copy(saved.begin(), saved.end(), x);
    stock.execute(plans[0]);
    std::copy_n(y, len, reference);
    double ns[2], err[2];
    int start = first ^ (r & 1);
    for (int j = 0; j < 2; j++) {
      int v = start ^ j;
      auto run = lib[v]->execute;
      auto p = plans[v];
      std::fill_n(y, len, std::numeric_limits<double>::quiet_NaN());
      for (int i = 0; i < 128; i++)
        run(p);
      uint64_t begin = now();
      for (int i = 0; i < loops; i++)
        run(p);
      ns[v] = double(now() - begin) / loops;
      assert(std::equal(saved.begin(), saved.end(), x));
      double s = 0, e = 0;
      for (int k = 0; k < len; k++) {
        double d = y[k] - reference[k];
        e += d * d;
        s += reference[k] * reference[k];
      }
      err[v] = std::sqrt(e / s);
      assert(err[v] < 1e-12);
    }
    if (r >= 0)
      printf("%u,%d,%d,%s,%d,%d,%d,%d,%.6f,%.6f,%.12g\n", seed, n, t.sign,
             t.mode, r, start, loops, reflect[1], ns[0], ns[1], err[1]);
  }
  for (int i = 0; i < 2; i++)
    lib[i]->destroy_plan(plans[i]);
  fflush(stdout);
}

int main(int argc, char **argv) {
  if (argc < 7) {
    fprintf(stderr,
            "usage: %s stock-library patched-library seed rounds modes n...\n",
            argv[0]);
    return 2;
  }
#ifdef __APPLE__
  assert(pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0) == 0);
#endif
  Library stock(argv[1]), patch(argv[2]);
  assert(stock.execute != patch.execute &&
         stock.plan_dft_1d != patch.plan_dft_1d);
  unsigned seed = std::stoul(argv[3]);
  int rounds = std::stoi(argv[4]);
  assert(rounds > 0 && std::stoi(argv[5]) >= 1 && std::stoi(argv[5]) <= 4);
  std::mt19937_64 rng(seed);
  unsigned flags[] = {FFTW_ESTIMATE, FFTW_MEASURE, FFTW_PATIENT,
                      FFTW_EXHAUSTIVE};
  const char *names[] = {"estimate", "measure", "patient", "exhaustive"};
  std::vector<Trial> cases;
  for (int i = 6; i < argc; i++) {
    int n = std::stoi(argv[i]);
    assert(n > 0 && n <= capacity);
    for (int sign : {FFTW_FORWARD, FFTW_BACKWARD})
      for (int mode = 0; mode < std::stoi(argv[5]); mode++) {
        assert(mode < 4);
        cases.push_back({n, sign, flags[mode], names[mode]});
      }
  }
  std::shuffle(cases.begin(), cases.end(), rng);
  for (auto t : cases)
    compare(stock, patch, t, seed, rounds, rng);
}
