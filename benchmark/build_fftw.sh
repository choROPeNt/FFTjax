#!/usr/bin/env bash
# Build FFTW3 with this CPU's SIMD and rebuild pyFFTW against it, into the
# project venv (PREFIX, default <venv>/opt/fftw-simd). Used by the FFT column
# of benchmark/benchmark_set_freq_sweep.py: the pyFFTW wheel's FFTW has no
# SIMD on Apple Silicon (~8x slower), so a fair number needs this build.
#
#   SIMD: Apple Silicon / aarch64 NEON; x86-64 SSE2 + AVX + AVX2 + FMA,
#         plus AVX-512 when /proc/cpuinfo reports avx512f.
#
# Needs a C compiler, make, curl and the Python headers
# (WSL2/Ubuntu: sudo apt install build-essential python3-dev curl).
#
#   bash benchmark/build_fftw.sh            # PYTHON=... PREFIX=... to override
set -euo pipefail

cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-$( [ -x .venv/bin/python ] && echo .venv/bin/python || echo python3 )}
PREFIX=${PREFIX:-$("$PYTHON" -c 'import sys; print(sys.prefix)')/opt/fftw-simd}
VERSION=3.3.10
MD5=8ccbf6a5ea78a16dbc3e1306e234cc5c
JOBS=$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)

os=$(uname -s)
arch=$(uname -m)
host=()
case "$os-$arch" in
    Darwin-arm64)
        # FFTW's config.guess says "arm"; double-precision NEON needs aarch64
        host=(--build=aarch64-apple-darwin --host=aarch64-apple-darwin)
        simd=(--enable-neon)
        cflags="-O3 -mcpu=apple-m1" ;;
    Linux-aarch64)
        simd=(--enable-neon)
        cflags="-O3 -mcpu=native" ;;
    *-x86_64)
        simd=(--enable-sse2 --enable-avx --enable-avx2 --enable-fma)
        if grep -qw avx512f /proc/cpuinfo 2>/dev/null; then simd+=(--enable-avx512); fi
        cflags="-O3 -march=native" ;;
    *)
        echo "unknown platform $os-$arch: building without SIMD" >&2
        simd=()
        cflags="-O3" ;;
esac
echo "FFTW $VERSION -> $PREFIX  (${simd[*]:-no SIMD}, CFLAGS=$cflags, $JOBS jobs)"

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
curl -fsSL -o "$work/fftw.tar.gz" "https://www.fftw.org/fftw-$VERSION.tar.gz"
sum=$( (md5sum "$work/fftw.tar.gz" 2>/dev/null || md5 -r "$work/fftw.tar.gz") | cut -d' ' -f1)
[ "$sum" = "$MD5" ] || { echo "MD5 mismatch: got $sum, expected $MD5" >&2; exit 1; }
tar xzf "$work/fftw.tar.gz" -C "$work"

for precision in double single; do
    extra=()
    [ "$precision" = single ] && extra=(--enable-single)
    mkdir -p "$work/build-$precision"
    (cd "$work/build-$precision" &&
        "$work/fftw-$VERSION/configure" "${host[@]}" --prefix="$PREFIX" --enable-shared \
            --enable-threads "${simd[@]}" "${extra[@]}" CFLAGS="$cflags" > configure.log &&
        make -j"$JOBS" > make.log && make install > install.log) \
        || { echo "FFTW $precision build failed, logs in $work/build-$precision" >&2; trap - EXIT; exit 1; }
    echo "  built $precision"
done

PYFFTW_INCLUDE="$PREFIX/include" PYFFTW_LIB_DIR="$PREFIX/lib" CFLAGS="-I$PREFIX/include" \
LDFLAGS="-L$PREFIX/lib -Wl,-rpath,$PREFIX/lib" \
    "$PYTHON" -m pip install -q --no-cache-dir --force-reinstall --no-deps --no-binary pyfftw "pyfftw==0.15.1"

"$PYTHON" - <<'EOF'
import time
import numpy as np
import pyfftw

n = (128, 128, 128)
x = np.random.default_rng(0).standard_normal(n) + 0j
a = pyfftw.empty_aligned(n, dtype="complex128")
fft = pyfftw.builders.fftn(a, threads=1, planner_effort="FFTW_MEASURE")
a[:] = x
t0 = time.perf_counter()
out = fft()
dt = (time.perf_counter() - t0) * 1e3
err = np.max(np.abs(out - np.fft.fftn(x))) / np.max(np.abs(out))
print(f"pyFFTW check: 128^3 fftn, 1 thread {dt:.1f} ms, rel. err vs NumPy {err:.1e}")
EOF
