// Regression tests for the opt-in solver, using FFTW's public ABI.
#include <algorithm>
#include <cassert>
#include <cmath>
#include <complex>
#include <cstdio>
#include <fftw3.h>
#include <limits>
#include <numbers>
#include <random>
#include <string>
#include <thread>
#include <vector>

#ifdef NDEBUG
#error Tests need assertions.
#endif
using Vec = std::vector<double>;
using Z = std::complex<double>;

static fftw_complex *data(Vec &v, int skip = 0) {
  return reinterpret_cast<fftw_complex *>(v.data() + skip);
}

static std::string describe(fftw_plan p) {
  assert(p);
  char *s = fftw_sprint_plan(p);
  assert(s);
  std::string name(s);
  fftw_free(s);
  return name;
}

static double compare(const Vec &a, const Vec &b) {
  double sq = 0, norm = 0;
  assert(a.size() == b.size());
  for (size_t i = 0; i < a.size(); ++i) {
    double diff = a[i] - b[i];
    sq += diff * diff;
    norm += b[i] * b[i];
  }
  double rel = std::sqrt(sq / norm);
  assert(rel < 1e-12);
  return rel;
}

#ifdef __x86_64__
#define ISA "avx2"
#else
#define ISA "neon"
#endif
static void verify(int n, int sign, int adds, int fmas, int va, int vf) {
  fftw_forget_wisdom();
  Vec x(2 * n), y(2 * n);
  unsigned flags = FFTW_ESTIMATE | FFTW_PRESERVE_INPUT;
  auto p = fftw_plan_dft_1d(n, data(x), data(y), sign, flags);
  std::string expected = "(dft-reflect-" ISA "-" + std::to_string(n) +
                         (sign < 0 ? "-forward)" : "-backward)");
  assert(describe(p) == expected);
  double a, m, f;
  fftw_flops(p, &a, &m, &f);
  assert(a == va && f == vf && m == 0);

  std::vector<Z> roots(n);
  for (int j = 0; j < n; j++)
    roots[j] = std::polar(1., sign * 2 * std::numbers::pi * j / n);
  double worst = 0;
  Vec ref(2 * n);
  std::mt19937_64 rng(8181 + n);
  for (int i = 0; i < 2 * n + 4; ++i) {
    if (i < 2 * n) {
      std::fill(x.begin(), x.end(), 0.);
      x[i] = 1;
    } else {
      for (double &v : x)
        v = std::uniform_real_distribution<>(-1., 1.)(rng);
    }
    auto saved = x;
    std::fill(y.begin(), y.end(), std::numeric_limits<double>::quiet_NaN());
    fftw_execute(p);
    assert(x == saved);
    for (int k = 0; k < n; k++) {
      Z z{};
      if (i < 2 * n)
        z = roots[(k * (i / 2)) % n] * (i % 2 ? Z(0, 1) : Z(1, 0));
      else
        for (int j = 0; j < n; j++)
          z += Z(x[2 * j], x[2 * j + 1]) * roots[(k * j) % n];
      ref[2 * k] = z.real();
      ref[2 * k + 1] = z.imag();
    }
    worst = std::max(worst, compare(y, ref));
  }
  // Two concurrent new-array executions share one plan, not scratch memory.
  auto run = [&](double scale) {
    Vec in = x, out(2 * n), want = y;
    for (double &v : in)
      v *= scale;
    for (double &v : want)
      v *= scale;
    for (int j = 0; j < 256; ++j) {
      fftw_execute_dft(p, data(in), data(out));
      assert(out == want);
    }
  };
  std::thread t(run, -2.);
  run(0.5);
  t.join();

  char *wisdom = fftw_export_wisdom_to_string();
  fftw_destroy_plan(p);
  fftw_forget_wisdom();
  assert(fftw_import_wisdom_from_string(wisdom));
  fftw_free(wisdom);
  p = fftw_plan_dft_1d(n, data(x), data(y), sign, flags | FFTW_WISDOM_ONLY);
  assert(describe(p) == expected);
  fftw_execute(p);
  compare(y, ref);
  fftw_destroy_plan(p);
  printf("%d,%d,%d,%d,%.12g\n", n, sign, adds + fmas, 2 * n, worst);
}

static void fallback() {
  int n = 128;
  Vec x(4 * n), y(4 * n);
  auto check = [](fftw_plan p) {
    assert(!describe(p).starts_with("(dft-reflect-"));
    fftw_execute(p);
    fftw_destroy_plan(p);
    fftw_forget_wisdom();
  };
  fftw_forget_wisdom();
  for (unsigned flag : {FFTW_NO_SIMD, FFTW_CONSERVE_MEMORY, FFTW_NO_BUFFERING})
    check(fftw_plan_dft_1d(n, data(x), data(y), FFTW_FORWARD,
                           FFTW_ESTIMATE | flag));
  check(fftw_plan_dft_1d(n, data(x), data(x), FFTW_BACKWARD, FFTW_ESTIMATE));
  check(fftw_plan_dft_1d(127, data(x), data(y), FFTW_FORWARD, FFTW_ESTIMATE));
  check(fftw_plan_many_dft(1, &n, 2, data(x), nullptr, 1, n, data(y), nullptr,
                           1, n, FFTW_FORWARD, FFTW_ESTIMATE));
  check(fftw_plan_many_dft(1, &n, 1, data(x), nullptr, 2, 1, data(y), nullptr,
                           2, 1, FFTW_BACKWARD, FFTW_ESTIMATE));
  fftw_iodim dim{n, 1, 1};
  check(fftw_plan_guru_split_dft(1, &dim, 0, nullptr, x.data(), x.data() + n,
                                 y.data(), y.data() + n, FFTW_ESTIMATE));
  // Double aligned but not vector aligned.
  x[1] = 1;
  auto p = fftw_plan_dft_1d(n, data(x, 1), data(y, 1), FFTW_FORWARD,
                            FFTW_ESTIMATE | FFTW_UNALIGNED);
  assert(p);
  fftw_execute(p);
  for (int k = 0; k < n; k++)
    assert(y[1 + 2 * k] == 1 && y[2 + 2 * k] == 0);
  fftw_destroy_plan(p);
}

int main() {
  puts("n,sign,scalar_gates,bases,max_relative_l2");
  for (int sign : {FFTW_FORWARD, FFTW_BACKWARD}) {
#ifdef __x86_64__
#define REFLECT(n, a, f, scratch, va, vf) verify(n, sign, a, f, va, vf);
#include "avx2.def"
#else
#define REFLECT(n, a, f, scratch) verify(n, sign, a, f, a / 2, f / 2);
#include "sizes.def"
#endif
#undef REFLECT
  }
  fallback();
  fftw_cleanup();
}
