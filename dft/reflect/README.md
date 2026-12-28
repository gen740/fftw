# Reflect plans for FFTW on Apple arm64 and Linux x86-64

This branch adds [Reflect](https://github.com/gen740/fft/tree/b4be2c1996b340790c1ef7d59bb2093f35748e1f/reflect)
as an optional complex DFT solver. The default build leaves it off.
Applications use the usual FFTW API. The [paper](https://github.com/gen740/fft/blob/main/paper/main.pdf)
derives the count and compares the two builds in Table 6.

At 1,024 points, the patch shortened a forward transform on our M3 Max
from **1.336 µs to 1.246 µs** with `FFTW_MEASURE`. On our Core i9-9880H,
the same mode kept ordinary FFTW plans and execution time stayed near
**1.47 µs**. The clearest measured benefit on that CPU came at 16 points,
where the forward median fell from **15.38 to 12.80 ns**.

## What the planner sees

[The solver](../reflect.c) handles a single aligned, out-of-place 1D transform
of contiguous interleaved complex doubles. It supports both signs, preserves
the input and outputs every bin in natural order. It respects FFTW's
SIMD, buffering and threading restrictions. Other FFTW solvers remain
available. Larger plans may contain eligible subproblems.

Use `fftw_sprint_plan` and look for `dft-reflect-neon` or `dft-reflect-avx2`.
Like a direct solver, Reflect allows early pruning. In these tests
`FFTW_ESTIMATE` always used Reflect at supported sizes. The three timing-based
modes compared candidates and frequently chose an existing FFTW plan.

| Target | Powers of two | 1,024-point adds / FMAs¹ | Explicit scratch at 1,024 / 2,048 |
|:---|---:|---:|---:|
| Apple arm64 NEON | 32–2,048 | 1,619 / 9,300 | 20,336 / 35,072 bytes |
| Linux x86-64 AVX2 + FMA3 | 16–2,048 | 852 / 4,904 | 18,848 / 36,224 bytes |

¹ These are vector instructions. Both implementations execute 3,238 real
adds or subtracts and 18,600 FMAs, **21,838 operations** at unit FMA cost.
At 2,048 points both execute **48,448 operations**. Timings include all
shuffles, loads, spills, calls and stores. Each execution owns its workspace.

* [NEON](generate.py) pairs corresponding operations from two real transforms,
  checks the graph hash and replays register allocation symbolically.
  At 2,048 points it groups input residues modulo 16 and pairs output residues
  ±k modulo 32. The two passes reuse 17 code blocks across 32 calls per sign.
* [AVX2](avx2.py) reads a [fixed packing](avx2.schedule) of scalar gate IDs
  into two- and four-lane groups. It checks the graph hash, dependencies,
  coverage and [counts](avx2.def), then generates intrinsics and reuses
  workspace slots across blocks. FFTW calls the generated entry point
  directly. Sizes through 64 require no explicit scratch array.
  [Object audit](audit_avx2.py) · [Measured instruction counts](results/x86_64/instructions.csv)
* Both generators implement the negative exponent by storing bin k at
  (−k mod N). Both use the same unnormalized transform.

## Measured execution time

Each arrow gives stock → patched median nanoseconds per transform under
`FFTW_MEASURE`. Ratios are medians of paired stock/patched times. Values
above one favor the patch. The last column counts processes whose patched
plan contained Reflect, forward and backward respectively. All plans enter
the comparison. Differences where neither sign used Reflect illustrate
the variation in plan selection and timing.

### Apple M3 Max

| N | Forward ns | Ratio | Backward ns | Ratio | Reflect (F, B) |
|---:|---:|---:|---:|---:|---:|
| 32 | 22.47 → 19.69 | 1.147× | 21.80 → 19.46 | 1.109× | 9/10, 8/10 |
| 64 | 49.23 → 47.35 | 1.059× | 52.42 → 46.69 | 1.131× | 6/10, 6/10 |
| 128 | 117.43 → 106.08 | 1.036× | 119.58 → 105.74 | 1.112× | 6/10, 7/10 |
| 256 | 282.30 → 239.33 | 1.139× | 278.77 → 236.54 | 1.168× | 10/10, 10/10 |
| 512 | 607.97 → 550.86 | 1.097× | 621.81 → 552.88 | 1.104× | 10/10, 9/10 |
| 1,024 | 1,335.88 → 1,245.95 | 1.072× | 1,340.98 → 1,253.19 | 1.068× | 10/10, 10/10 |
| 2,048 | 3,111.82 → 2,971.31 | 1.042× | 3,077.35 → 3,012.90 | 1.008× | 3/10, 6/10 |
| 4,096 | 7,721.60 → 7,664.88 | 1.002× | 7,422.53 → 7,397.30 | 1.011× | 0/7, 0/7 |
| 8,192 | 19,512.37 → 19,541.34 | 1.008× | 18,738.61 → 19,203.45 | 0.984× | 0/7, 0/7 |

[Summary](results/arm64/summary.csv) · [8,400 paired rounds](results/arm64/rows.csv) · [Plans and planning costs](results/arm64/plans.csv) · [Accuracy](results/arm64/checks.csv)

### Intel Core i9-9880H

| N | Forward ns | Ratio | Backward ns | Ratio | Reflect (F, B) |
|---:|---:|---:|---:|---:|---:|
| 16 | 15.38 → 12.80 | 1.199× | 16.02 → 12.71 | 1.258× | 10/10, 10/10 |
| 32 | 30.37 → 29.32 | 1.038× | 31.12 → 29.95 | 1.042× | 9/10, 9/10 |
| 64 | 56.09 → 56.15 | 0.999× | 57.62 → 57.65 | 1.000× | 0/10, 0/10 |
| 128 | 117.51 → 116.59 | 1.000× | 118.08 → 116.46 | 1.016× | 0/10, 0/10 |
| 256 | 257.02 → 257.95 | 0.997× | 254.75 → 252.79 | 1.011× | 0/10, 0/10 |
| 512 | 573.93 → 574.44 | 1.001× | 579.22 → 579.16 | 0.999× | 0/10, 0/10 |
| 1,024 | 1,470.92 → 1,471.81 | 1.001× | 1,476.86 → 1,480.41 | 0.996× | 0/10, 0/10 |
| 2,048 | 3,773.05 → 3,740.99 | 1.005× | 3,670.25 → 3,653.21 | 1.004× | 0/10, 0/10 |
| 4,096 | 9,138.69 → 9,272.54 | 0.989× | 9,484.67 → 9,471.39 | 0.999× | 0/7, 0/7 |
| 8,192 | 22,854.56 → 22,704.76 | 1.001× | 22,425.90 → 22,508.40 | 1.012× | 0/7, 0/7 |

[Summary](results/x86_64/summary.csv) · [9,440 paired rounds](results/x86_64/rows.csv) · [Plans and planning costs](results/x86_64/plans.csv) · [Accuracy](results/x86_64/checks.csv)

### Planning mode at 1,024 points

| Planner | M3 Max F / B | Reflect F / B | Core i9 F / B | Reflect F / B | Processes per sign |
|:---|---:|---:|---:|---:|---:|
| ESTIMATE | 1.265× / 1.281× | 10 / 10 | 1.327× / 1.253× | 10 / 10 | 10 |
| MEASURE | 1.072× / 1.068× | 10 / 10 | 1.001× / 0.996× | 0 / 0 | 10 |
| PATIENT | 1.061× / 1.055× | 3 / 3 | 1.009× / 1.004× | 0 / 0 | 3 |
| EXHAUSTIVE | 1.059× / 1.070× | 2 / 3 | 0.988× / 0.993× | 0 / 0 | 3 |

On the Core i9, ESTIMATE cut the forward median from 2.812 to 2.113 µs.
An unpatched MEASURE plan took 1.471 µs. All three timing-based modes
selected Reflect only at 16 and 32 points on this CPU. On the M3 Max,
MEASURE chose Reflect for all 20 plans at 1,024 points and 9 of 20 at 2,048.
Neither architecture used Reflect in the 4,096- or 8,192-point controls.

[Earlier arm64-only comparison](https://github.com/gen740/fftw/tree/5ebe087f8ad85bd6e711510e0c58858144418487/dft/reflect)
uses the CSV files directly under `results/`. The tables above use the
new per-architecture subdirectories.

## Reproduce

Use a native shell, Clang and Clang++ with C++20 support, Python 3.13+
with assertions enabled, Autoconf, Automake, GNU Libtool, Make and a
full Git checkout. The build script takes committed HEAD and needs
fresh output directories. It checks the SHA-256 of the FFTW 3.3.11
release tarball and uses its generated codelets for both builds.
It overlays [upstream a7b679c5](https://github.com/FFTW/fftw3/commit/a7b679c528330cf6258253d6dcf5ec90552e6c93)
and the patched revision respectively. The patch adds `--enable-reflect`
and sets `REFLECT_SRC` to the extracted scalar source at
`b4be2c1996b340790c1ef7d59bb2093f35748e1f`. No installation is needed.

```sh
git clone -b reflect https://github.com/gen740/fftw.git
cd fftw
git clone https://github.com/gen740/fft.git ../reflect-source
curl -fLO https://www.fftw.org/fftw-3.3.11.tar.gz
dft/reflect/build-pair.sh fftw-3.3.11.tar.gz ../reflect-source ../build-pair
make -C ../build-pair/patched/tests check
```

On Linux x86-64 with AVX2 and FMA3, choose a logical CPU available to you.
The object audit uses objdump with AT&T syntax and the measured Clang
instruction set. A different compiler can change instruction selection.

```sh
python3 -B dft/reflect/audit_avx2.py ../build-pair/patched/dft/.libs/reflect-avx2.o
taskset -c 5 dft/reflect/compare.sh ../build-pair/stock/.libs/libfftw3.so.3 \
    ../build-pair/patched/.libs/libfftw3.so.3 ../measurements
```

On Apple arm64 use Xcode Command Line Tools.

```sh
dft/reflect/compare.sh ../build-pair/stock/.libs/libfftw3.3.dylib \
    ../build-pair/patched/.libs/libfftw3.3.dylib ../measurements
```

### Environment and checks

Both [builds](build-pair.sh) used shared libraries, double precision,
`-O3 -ffp-contract=fast`, Python 3.14.10, Autoconf 2.73, Automake 1.19 and
GNU Libtool 2.6.2. We used one execution thread on each machine.

* Apple M3 Max, macOS 27.3 (26C62), Apple Clang 21.0.0,
  `-mcpu=native --enable-neon`, interactive QoS without pinning.
* Intel Core i9-9880H, Linux 6.18.63, Clang 21.1.8,
  `-march=native --enable-sse2 --enable-avx --enable-avx2`, logical CPU 5.
  The generated AVX2 source uses explicit FMA intrinsics.

[compare.sh](compare.sh) first runs [check.cpp](check.cpp) against the
patched library. For each size and sign it compares every output against
a direct DFT on all real basis inputs and four random inputs. Across both
signs this covers 16,256 basis inputs on Apple and 16,320 on Intel. Maximum
relative L2 error was below 2.34 × 10⁻¹⁵ on each machine. Tests include input
preservation, concurrent new-array execution, wisdom round trips and
fallback cases. These finite checks give no worst-case error bound.

[bench.cpp](bench.cpp) loads both libraries into the same process, resolves
their symbols separately and uses the same aligned arrays with
`FFTW_PRESERVE_INPUT`. Each process shuffles cases, randomizes planning
order and clears wisdom before each plan. Each pair uses identical random
input and alternates which library runs first after a random start. The
timer covers `max(32, 1048576 / N)` calls to `fftw_execute` after 128 warm-ups
per library. The first pair is discarded. Planning, input generation and
output checks run outside the execution timer. Each process contributes
20 pairs per case using the same plans. The 4,096- and 8,192-point controls
use only ESTIMATE and MEASURE with seven processes. These are warm-buffer
measurements on two individual machines.

Recompute a summary with `python3 -B dft/reflect/summarize.py ../measurements`.
The raw plans include planning costs. The summary also reports the range of
per-process median ratios, win counts and maximum relative L2 discrepancy
between libraries.

### SHA-256 of measured files

Generated coefficients can differ in the low bits across platforms.
Regenerate on the target machine. The hashes below identify the measured
builds. Library hashes also depend on the toolchain.

```text
f882ba8ab10c6c4119735f836fca89a2f5e5133a4b2ecd7ab37b49f5e240cd3b  stock/.libs/libfftw3.3.dylib
4dc6b19e2f3c72e26332bbe6c7c219d7f6db291da5ab637cbf1506c882a3da6d  patched/.libs/libfftw3.3.dylib
04b7a64637207f024de366c6b3bbfa805ecee7e56d3e6d2294c9164a5e4d73cf  patched/dft/reflect-kernels.S
63d7ecbc0de5e22a712565e06c59cd41a282694713d7cb65727c9cf835779a17  stock/.libs/libfftw3.so.3
96e9e4ba549db57e5b522edbfd8fd2fabaa672d3b0de640ad26e794874226d68  patched/.libs/libfftw3.so.3
cbf41d91a4cb3eeb3d586d7c422ada3b543feeba676cbd7efa7dd1429d600d38  patched/dft/reflect-avx2.c
```
