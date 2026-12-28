# Reflect plans for FFTW on Apple arm64

This fork adds [Reflect](https://github.com/gen740/fft/tree/b4be2c1996b340790c1ef7d59bb2093f35748e1f/reflect)
as an optional solver in FFTW's complex DFT planner. On one M3 Max, a
1,024-point forward transform with `FFTW_MEASURE` took **1.341 µs before
and 1.256 µs after** the patch. The planner chose Reflect in 10 of 10 runs
for that case. At 2,048 points it chose Reflect in only 2 of 10 runs.

## What changed

[The solver](../reflect.c) accepts a single, aligned, out-of-place 1D transform
of contiguous interleaved complex doubles for either sign. It handles powers of
two from 32 through 2,048. It respects FFTW's SIMD, buffering and threading
restrictions. FFTW retains its other solvers for all problems, including
unhandled layouts. Larger plans can contain eligible subproblems.
The default build leaves Reflect off. Applications use the usual FFTW API.
Look for `dft-reflect-neon` in `fftw_sprint_plan` to check which plan was selected.

[The generator](generate.py) pairs corresponding scalar operations from the
two real transforms into NEON lanes. It checks the reference circuit hash,
symbolically replays the allocated registers and spills, then emits assembly.
The forward kernel writes bin k at (−k mod N) to reverse the exponent sign.
Both signs produce natural-order, unnormalized results directly.

* Through 1,024 points the kernels are straight-line code. Each 1,024-point
  transform executes 1,619 two-lane adds/subtracts and 9,300 two-lane fused
  operations, or **21,838 scalar operations** with unit-cost FMA.
* At 2,048 points the generator groups input residues modulo 16 and pairs
  output residues ±k modulo 32. The two passes communicate through a
  16 × 16 × 8 array in consumer order. The 32 calls per sign use 17 distinct
  code blocks per sign, 25 across both signs. They execute 3,315 two-lane
  adds/subtracts and 20,909 two-lane fused operations, or **48,448 scalar
  operations**.

[The counts](sizes.def) exclude shuffles, sign changes, loads, stores and calls.
The timings include them. Scratch space belongs to each execution and requires
20,336 bytes at 1,024 points and 35,072 bytes at 2,048. The uninstalled shared
library grew from 993,344 to 1,704,192 bytes on this build.

## Results on Apple M3 Max

Execution time in ns per transform with `FFTW_MEASURE`. Each arrow shows
the stock and patched medians. Speedup is the median of paired stock/patched
ratios, so it may differ from the ratio of the two medians. The last column
counts processes that selected Reflect, forward and backward respectively.
All plans enter the comparison, including those that did not select Reflect.

| N | Forward ns | Speedup | Backward ns | Speedup | Reflect selected (F, B) |
|---:|---:|---:|---:|---:|---:|
| 32 | 22.31 → 19.52 | 1.121× | 21.91 → 19.31 | 1.141× | 8/10, 9/10 |
| 64 | 50.21 → 47.58 | 1.067× | 51.07 → 46.23 | 1.098× | 6/10, 8/10 |
| 128 | 121.09 → 106.26 | 1.137× | 120.12 → 106.59 | 1.111× | 6/10, 5/10 |
| 256 | 286.78 → 238.25 | 1.185× | 280.61 → 237.98 | 1.163× | 10/10, 10/10 |
| 512 | 609.39 → 552.68 | 1.092× | 603.23 → 550.14 | 1.074× | 9/10, 8/10 |
| 1,024 | 1,341.27 → 1,255.51 | 1.065× | 1,337.40 → 1,248.76 | 1.069× | 10/10, 9/10 |
| 2,048 | 3,015.26 → 2,957.52 | 1.024× | 3,120.93 → 3,039.02 | 1.027× | 2/10, 4/10 |
| 4,096 | 7,621.91 → 7,563.15 | 1.011× | 7,739.09 → 7,503.50 | 1.029× | 0/7, 0/7 |
| 8,192 | 20,144.53 → 20,275.88 | 0.987× | 19,710.29 → 20,008.14 | 0.983× | 0/7, 0/7 |

The 1,024-point case remained faster under all four planning modes. At 2,048
points only `ESTIMATE` selected Reflect consistently. Neither `PATIENT` nor
`EXHAUSTIVE` used it there. The 4,096- and 8,192-point controls also used
ordinary FFTW plans throughout. Those differences illustrate timing and planner
variation and cannot be attributed to a Reflect kernel.

| Planner | 1,024 F / B | 2,048 F / B | Processes |
|:---|---:|---:|---:|
| ESTIMATE | 1.262× / 1.282× | 1.111× / 1.151× | 10 |
| MEASURE | 1.065× / 1.069× | 1.024× / 1.027× | 10 |
| PATIENT | 1.040× / 1.072× | 1.000× / 0.999× | 3 |
| EXHAUSTIVE | 1.051× / 1.072× | 0.999× / 1.010× | 3 |

[Summary](results/summary.csv) · [8,400 paired rounds](results/rows.csv) ·
[Selected plans and planning costs](results/plans.csv) · [Accuracy](results/checks.csv)

## Reproduce

Use a native Apple arm64 shell with Xcode Command Line Tools, Python 3.13+
with assertions enabled, Autoconf, Automake and GNU Libtool. The measured
machine ran macOS 27.3 (26C62), Apple Clang 21.0.0, Python 3.14.10,
Autoconf 2.73, Automake 1.19 and GNU Libtool 2.6.2.

Run from a full checkout of the `reflect-neon` branch with fresh output
directories. The build script uses the committed HEAD and ignores local edits.

```sh
git clone https://github.com/gen740/fft.git ../reflect-source
curl -fLO https://www.fftw.org/fftw-3.3.11.tar.gz
dft/reflect/build-pair.sh fftw-3.3.11.tar.gz ../reflect-source ../build-pair
make -C ../build-pair/patched/tests check
dft/reflect/compare.sh ../build-pair/stock/.libs/libfftw3.3.dylib \
    ../build-pair/patched/.libs/libfftw3.3.dylib ../measurements
```

[build-pair.sh](build-pair.sh) checks the release SHA-256 and takes generated
codelets from the same FFTW 3.3.11 tarball for both builds. It overlays
[upstream a7b679c5](https://github.com/FFTW/fftw3/commit/a7b679c528330cf6258253d6dcf5ec90552e6c93)
and this branch respectively, then rebuilds the configure scripts. Both
use `--enable-neon` and `-O3 -mcpu=native -ffp-contract=fast`. The patched
build also sets `--enable-reflect REFLECT_SRC=/path/to/fft`, with the scalar
generator pinned to `b4be2c1996b340790c1ef7d59bb2093f35748e1f`. No installation
is required. To use this solver in another Autotools build, pass the same
options and regenerate the assembly after changing the scalar source.

A clean repeat build on this machine produced byte-identical libraries.
The measured files had the following SHA-256 hashes.

```text
f882ba8ab10c6c4119735f836fca89a2f5e5133a4b2ecd7ab37b49f5e240cd3b  stock/.libs/libfftw3.3.dylib
a2a1597f22fa625c860e9e5dc4c6bb0787236bf94496e58abcce437ea3658a57  patched/.libs/libfftw3.3.dylib
04b7a64637207f024de366c6b3bbfa805ecee7e56d3e6d2294c9164a5e4d73cf  patched/dft/reflect-kernels.S
```

[compare.sh](compare.sh) first runs [check.cpp](check.cpp) against the
patched library. It compares every output for all 16,256 real basis inputs
across both signs, plus four random inputs per sign and size, against a
direct DFT reference. The maximum observed relative L2 error was 2.34 × 10⁻¹⁵.
It also tests input preservation, concurrent new-array execution, wisdom
round trips and fallback cases. These finite tests give no worst-case
roundoff guarantee.

[bench.cpp](bench.cpp) loads both libraries into one process with separate
symbol lookups and uses the same aligned arrays, `FFTW_PRESERVE_INPUT`
and one execution thread at user-interactive QoS without core pinning.
Each process shuffles the cases, randomizes planning order and clears wisdom
before each plan. Each pair uses the same random input, alternates which
library runs first after a random start, warms up with 128 executions per
library and times `max(32, 1048576 / N)` calls to `fftw_execute` per library.
The first pair is discarded. Each process contributes 20 measured pairs per
case. Input and output checks and planning are outside the execution timer.
These are repeated transforms over warm buffers on one machine. The 20
rounds of a given plan share the same planning decision.

Recompute the summary with `python3 dft/reflect/summarize.py ../measurements`.
