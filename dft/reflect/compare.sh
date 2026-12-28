#!/bin/sh
# Supply paths to two uninstalled libraries from build-pair.sh.
set -eu
if [ "$#" -ne 3 ]; then
    echo "usage: $0 stock-library patched-library unused-results-dir" >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
stock=$1
patched=$2
out=$3
case "$(uname -s)-$(uname -m)" in
    Darwin-arm64) arch=-mcpu=native; small= ;;
    Linux-x86_64) arch=-march=native; small=16 ;;
    *) echo "Use Apple arm64 or Linux x86-64 with AVX2/FMA3" >&2; exit 1 ;;
esac
mkdir "$out"
compile() {
    # LDFLAGS can specify the location of libc++ on NixOS.
    "${CXX:-clang++}" -std=c++20 -O3 "$arch" -I"$here/../../api" "$@" \
        ${LDFLAGS:-} -ldl -pthread
}
compile "$here/bench.cpp" -o "$out/bench"
compile "$here/check.cpp" "$patched" -o "$out/check"
case "$arch" in
    -mcpu=*) DYLD_LIBRARY_PATH=$(dirname "$patched") "$out/check" >"$out/checks.csv" ;;
    *) LD_LIBRARY_PATH=$(dirname "$patched") "$out/check" >"$out/checks.csv" ;;
esac

echo 'seed,n,sign,mode,round,patched_first,loops,reflect,before_ns,after_ns,relative_l2' >"$out/rows.csv"
echo 'seed,n,sign,mode,patched,order,planning_ms,add,mul,fma,plan' >"$out/plans.csv"
for seed in 98113 49271 62017 17377 43063 81919 35729; do
    echo "ESTIMATE and MEASURE, seed $seed"
    "$out/bench" "$stock" "$patched" "$seed" 20 2 $small 32 64 128 256 512 1024 2048 4096 8192 \
        >>"$out/rows.csv" 2>>"$out/plans.csv"
done
for seed in 94853 32303 20771; do
    echo "All four modes, seed $seed"
    "$out/bench" "$stock" "$patched" "$seed" 20 4 $small 32 64 128 256 512 1024 2048 \
        >>"$out/rows.csv" 2>>"$out/plans.csv"
done
python3 -B "$here/summarize.py" "$out"
