#!/usr/bin/env bash
# build.sh — 兼容 cmake < 3.19（不依赖 --preset）
# Usage:
#   ./build.sh           # GNU release build
#   ./build.sh intel     # Intel oneAPI build
#   ./build.sh clean     # remove build directories

set -euo pipefail
ROOT_DIR="$(cd -- "$(dirname -- "$0")" && pwd)"
cd "$ROOT_DIR"

PRESET="${1:-gnu-linux}"

if [ "$PRESET" = "clean" ]; then
    echo "[build] cleaning build directories..."
    rm -rf "$ROOT_DIR/build"
    echo "[build] done."
    exit 0
fi

case "$PRESET" in
    intel) PRESET="intel-linux" ;;
    gnu)   PRESET="gnu-linux"   ;;
esac

BUILD_DIR="$ROOT_DIR/build/$PRESET"
mkdir -p "$BUILD_DIR"

echo "[build] configuring preset: $PRESET"

if [ "$PRESET" = "intel-linux" ]; then
    cmake -S "$ROOT_DIR" -B "$BUILD_DIR" \
          -G "Unix Makefiles" \
          -DCMAKE_CXX_COMPILER=icpx \
          -DCMAKE_C_COMPILER=icx \
          -DCMAKE_BUILD_TYPE=Release \
          -DCMAKE_CXX_FLAGS="-O2 -xHost -qmkl"
else
    cmake -S "$ROOT_DIR" -B "$BUILD_DIR" \
          -G "Unix Makefiles" \
          -DCMAKE_CXX_COMPILER=g++ \
          -DCMAKE_BUILD_TYPE=Release \
          -DCMAKE_CXX_FLAGS="-O3 -march=native" \
          -DCMAKE_CXX_FLAGS_RELEASE="-DNDEBUG"
fi

echo "[build] building..."
cmake --build "$BUILD_DIR" -j"$(nproc 2>/dev/null || echo 4)"

BIN="$BUILD_DIR/localmc_pbc"
if [ -x "$BIN" ]; then
    echo "[build] SUCCESS: $BIN"
else
    echo "[build] ERROR: binary not found at $BIN" >&2
    exit 1
fi
