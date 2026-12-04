#!/usr/bin/env bash
# Build the Linux tail for a Pascal (GTX 10-series, sm_61) GPU: the Strata-Tunnel bridge, the dp4a MMQ library from
# Strata v0.2.15, and the Strata v0.2.24 tunnel worker patched for sm_61 and linked with that MMQ library.
#
#   scripts/build-linux-tail.sh            # run from anywhere; builds inside this checkout
#
# Needs (see scripts/setup-linux-tail-deps.sh): CUDA 12.2 at $CUDA_HOME, g++-10, cmake >= 3.24, ninja, git.
# Environment overrides: CUDA_HOME (default /usr/local/cuda-12.2), CC/CXX (default gcc-10/g++-10), ARCH (default 61),
# JOBS (default 3: iq_kernels.cu needs several GB of RAM per compile job).
# Outputs: build-linux/strata_bridge and build-linux-worker-mmq/strata (the two files the head deploys to this tail).
set -euo pipefail

REPO=$(cd "$(dirname "$0")/.." && pwd)
CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-12.2}
CC=${CC:-gcc-10}
CXX=${CXX:-g++-10}
ARCH=${ARCH:-61}
JOBS=${JOBS:-3}
STRATA_URL=https://github.com/Niko1221/Strata.git
STRATA_0224=70ac2f24647cbd6c645de9e8916ea30435aa9f86
export PATH="$HOME/.local/bin:$PATH"
cd "$REPO"

step() { printf '\n== %s\n' "$*"; }
need() { command -v "$1" >/dev/null || { echo "missing: $1 ($2)" >&2; exit 1; }; }

step "Toolchain"
need git "apt-get install git"
need "$CC" "apt-get install gcc-10 g++-10"
need "$CXX" "apt-get install gcc-10 g++-10"
need cmake "python3 -m pip install --user 'cmake>=3.24'"
need ninja "python3 -m pip install --user ninja"
[ -x "$CUDA_HOME/bin/nvcc" ] || { echo "missing: $CUDA_HOME/bin/nvcc (CUDA 12.2 toolkit)" >&2; exit 1; }
python3 - "$(cmake --version | head -1)" <<'EOF'
import re, sys
v = tuple(map(int, re.search(r'(\d+)\.(\d+)', sys.argv[1]).groups()))
sys.exit(0 if v >= (3, 24) else f'cmake {v} is too old; need >= 3.24 (python3 -m pip install --user cmake)')
EOF
cmake --version | head -1; "$CXX" --version | head -1; "$CUDA_HOME/bin/nvcc" --version | tail -1
COMPILERS=(-DCMAKE_C_COMPILER="$CC" -DCMAKE_CXX_COMPILER="$CXX" -DCMAKE_CUDA_HOST_COMPILER="$CXX"
           -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc")

step "Strata-Tunnel bridge (Linux)"
cmake -S . -B build-linux -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER="$CC" -DCMAKE_CXX_COMPILER="$CXX"
cmake --build build-linux --target strata_bridge strata_bridge_probe
ctest --test-dir build-linux --output-on-failure

step "Strata v0.2.24 source + worker, pascal-dotg and external-mmq patches"
if [ ! -d upstream/.git ]; then
    git -c core.autocrlf=false clone --depth 1 --branch v0.2.24 "$STRATA_URL" upstream
fi
[ "$(git -C upstream rev-parse HEAD)" = "$STRATA_0224" ] || { echo "upstream is not at $STRATA_0224" >&2; exit 1; }
for patch in strata-v0.2.24-worker.patch strata-v0.2.24-pascal-dotg.patch strata-v0.2.24-external-mmq.patch; do
    if git -C upstream apply --recount --reverse --check "$REPO/patches/$patch" 2>/dev/null; then
        echo "already applied: $patch"
    else
        git -C upstream apply --recount "$REPO/patches/$patch"
        echo "applied: $patch"
    fi
done
git -C upstream diff --stat | tail -1        # expect: 8 files changed, 717 insertions(+), 8 deletions(-)

step "dp4a MMQ library from Strata v0.2.15 (sm_$ARCH)"
MMQ_SRC=build-deps/strata-v0.2.15
if [ ! -d "$MMQ_SRC/.git" ]; then
    git -c core.autocrlf=false clone --depth 1 --branch v0.2.15 "$STRATA_URL" "$MMQ_SRC"
fi
MMQ=$REPO/build-deps/build-mmq$ARCH
cmake -S "$MMQ_SRC" -B "$MMQ" -G Ninja -DCMAKE_BUILD_TYPE=Release "${COMPILERS[@]}" \
    -DSTRATA_ENABLE_CUDA=ON -DSTRATA_MMQ=ON -DSTRATA_MMQ_KQUANTS=OFF -DSTRATA_MMQ_TAB=OFF \
    -DSTRATA_EXPERIMENTAL_SM60=ON -DSTRATA_BUILD_TESTS=OFF -DSTRATA_BUILD_POLY=OFF -DSTRATA_NATIVE_EXPERTS=ON \
    -DCMAKE_CUDA_ARCHITECTURES="$ARCH"
cmake --build "$MMQ" --target strata_mmq -j "$JOBS"
MMQ_LIBS="$MMQ/libstrata_mmq.a;$MMQ/libstrata_mmq_w4a4.a;$MMQ/ggml/src/libggml-base.a;CUDA::cuda_driver"
for lib in libstrata_mmq.a libstrata_mmq_w4a4.a ggml/src/libggml-base.a; do [ -s "$MMQ/$lib" ] || { echo "missing $MMQ/$lib" >&2; exit 1; }; done

step "Strata v0.2.24 tunnel worker for sm_$ARCH with external MMQ"
cmake -S upstream/engine -B build-linux-worker-mmq -G Ninja -DCMAKE_BUILD_TYPE=Release "${COMPILERS[@]}" \
    -DSTRATA_ENABLE_CUDA=ON -DSTRATA_EXPERIMENTAL_SM60=ON -DSTRATA_BUILD_TESTS=OFF -DSTRATA_BUILD_POLY=OFF \
    -DSTRATA_NATIVE_EXPERTS=ON -DCMAKE_CUDA_ARCHITECTURES="$ARCH" \
    "-DCMAKE_CXX_FLAGS=-DSTRATA_TUNNEL_WORKER -I$REPO" "-DCMAKE_PROJECT_INCLUDE=$REPO/tunnel-worker-build.cmake" \
    "-DSTRATA_EXTERNAL_MMQ_LIBS=$MMQ_LIBS" | tee build-deps/worker-configure.log
grep -q "external MMQ prompt kernels" build-deps/worker-configure.log || { echo "external MMQ was not picked up" >&2; exit 1; }
cmake --build build-linux-worker-mmq --target strata -j "$JOBS"

step "Done: copy these two files to the head (tail_engine_file, tail_bridge_file)"
sha256sum build-linux-worker-mmq/strata build-linux/strata_bridge
