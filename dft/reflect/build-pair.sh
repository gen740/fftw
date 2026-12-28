#!/bin/sh
# Use the same generated FFTW codelets in both trees. The generator and
# codelet rules at the base revision match the fftw-3.3.11 tag.
set -eu
if [ "$#" -ne 3 ]; then
    echo "usage: $0 fftw-3.3.11.tar.gz gen740-fft-checkout unused-build-dir" >&2
    exit 2
fi
tarball=$1
src=$(cd "$(dirname "$0")/../.." && pwd)
base=a7b679c528330cf6258253d6dcf5ec90552e6c93
reflect=b4be2c1996b340790c1ef7d59bb2093f35748e1f
sha=5630c24cdeb33b131612f7eb4b1a9934234754f9f388ff8617458d0be6f239a1
case "$(uname -s)-$(uname -m)" in
    Darwin-arm64)
        CC=/usr/bin/clang
        arch=-mcpu=native
        simd=--enable-neon
        library=libfftw3.3.dylib
        digest=$(shasum -a 256 < "$tarball")
        ;;
    Linux-x86_64)
        CC=${CC:-clang}
        arch=-march=native
        simd="--enable-sse2 --enable-avx --enable-avx2"
        library=libfftw3.so.3
        digest=$(sha256sum < "$tarball")
        ;;
    *) echo "Use Apple arm64 or Linux x86-64 with AVX2/FMA3" >&2; exit 1 ;;
esac
if [ "${digest%% *}" != "$sha" ]; then
    echo "Expected the FFTW 3.3.11 release tarball" >&2
    exit 1
fi
mkdir "$3"
out=$(cd "$3" && pwd)
mkdir "$out/fft"
git -C "$2" archive -o "$out/fft.tar" "$reflect"
tar xf "$out/fft.tar" -C "$out/fft"

export CC CFLAGS="-O3 $arch -ffp-contract=fast" LC_ALL=C
# Avoid depending on sysctl access for libtool's command size probe.
if [ "$arch" = -mcpu=native ]; then export lt_cv_sys_max_cmd_len=196608; fi
for target in stock patched; do
    tree=$out/$target
    mkdir "$tree"
    tar xzf "$tarball" --strip-components 1 -C "$tree"
    if [ "$target" = stock ]; then
        revision=$base
        set --
    else
        revision=HEAD
        set -- --enable-reflect REFLECT_SRC="$out/fft"
    fi
    git -C "$src" archive -o "$tree.tar" "$revision"
    tar xf "$tree.tar" -C "$tree"
    (
        cd "$tree"
        touch ChangeLog
        autoreconf -fi >bootstrap.log 2>&1
        ./configure --disable-static --enable-shared --disable-doc --disable-fortran \
            $simd "$@" >configure.log 2>&1
        make -j"${JOBS:-10}" >make.log 2>&1
        test -f ".libs/$library"
    )
done
