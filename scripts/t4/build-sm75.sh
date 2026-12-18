#!/usr/bin/env bash
# shale-t4 | Build the strata-poly engine for NVIDIA Turing sm_75 (Tesla T4 / T4G 16 GiB).
#
# Produces <BUILD_DIR>/strata-poly only (no tests, no vision binary):
#   CMAKE_CUDA_ARCHITECTURES=75-real   real SASS for sm_75, no PTX fallback needed
#   STRATA_GEOMETRY=flash_next         the Qwen4-35B-A3B shape the sm_75 kernels are tuned for
#
# Usage (from the repo root, on a machine with CUDA 12.x/13.x, CMake >= 3.x, Ninja and a C++17 compiler):
#   bash scripts/t4/build-sm75.sh
# Environment:
#   SRC=<repo root>              default: the repo this script lives in
#   BUILD_DIR=<dir>               default: <SRC>/build-sm75        (delete it to force a full rebuild)
#   CUDA_HOME=<CUDA prefix>      default: /usr/local/cuda         (nvcc is taken from $CUDA_HOME/bin)
#   CMAKE=.. NINJA=.. JOBS=..     tool overrides; JOBS defaults to 4 (nvcc needs ~1.5 GB RAM per job)
#   MEM_MAX=6G MEM_SWAP_MAX=2G   memory cap for each step, applied through systemd-run when available
#   LOG=<file>                   default: <BUILD_DIR>/build.log; stdout/stderr of the whole build
set -uo pipefail

SRC=${SRC:-$(cd "$(dirname "$0")/../.." && pwd)}
BUILD_DIR=${BUILD_DIR:-$SRC/build-sm75}
CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
CMAKE=${CMAKE:-cmake}
NINJA=${NINJA:-ninja}
JOBS=${JOBS:-4}
LOG=${LOG:-$BUILD_DIR/build.log}
export PATH="$CUDA_HOME/bin:$PATH"

[ -f "$SRC/engine/CMakeLists.txt" ] || { echo "no engine/CMakeLists.txt under SRC=$SRC" >&2; exit 2; }
NVCC=${NVCC:-$CUDA_HOME/bin/nvcc}
[ -x "$NVCC" ] || { echo "nvcc not found: $NVCC (set CUDA_HOME)" >&2; exit 2; }
for t in "$CMAKE" "$NINJA"; do command -v "$t" >/dev/null 2>&1 || { echo "missing tool: $t" >&2; exit 2; }; done

mkdir -p "$BUILD_DIR"
cap=()
if command -v systemd-run >/dev/null 2>&1 && [ -d /run/systemd/system ]; then
  cap=(systemd-run --user --scope --quiet -p "MemoryMax=${MEM_MAX:-6G}" -p "MemorySwapMax=${MEM_SWAP_MAX:-2G}" --)
fi

{
  echo "==== $(date "+%F %T") build strata-poly (sm_75) from $SRC"
  echo "commit:   $(git -C "$SRC" log -1 --format="%H %s" 2>/dev/null)"
  echo "toolchain: $("$CMAKE" --version | head -1) | ninja $("$NINJA" --version) | $("$NVCC" --version | tail -1) | gcc $(gcc -dumpfullversion) | -j $JOBS"
  t0=$(date +%s)
  echo "---- configure $(date "+%T")"
  "${cap[@]}" "$CMAKE" -G Ninja -S "$SRC/engine" -B "$BUILD_DIR" \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CUDA_ARCHITECTURES="75-real" \
      -DSTRATA_GEOMETRY=flash_next \
      -DSTRATA_ENABLE_CUDA=ON \
      -DSTRATA_BUILD_TESTS=OFF \
      -DCMAKE_CUDA_COMPILER="$NVCC" || { echo "FAILED configure rc=$?"; exit 1; }
  echo "---- compile $(date "+%T")"
  "${cap[@]}" "$CMAKE" --build "$BUILD_DIR" --target strata-poly -j "$JOBS" || { echo "FAILED compile rc=$? after $(( $(date +%s) - t0 ))s"; exit 1; }
  ls -la "$BUILD_DIR/strata-poly"
  echo "DONE in $(( $(date +%s) - t0 ))s $(date "+%F %T")"
} 2>&1 | tee -a "$LOG"
exit "${PIPESTATUS[0]}"   # propagate a FAILED step as a non-zero exit
