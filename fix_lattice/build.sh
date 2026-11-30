#!/bin/bash
# build.sh — 兼容 cmake < 3.19（不依赖 --preset）
# 等价于: cmake --preset gnu-linux && cmake --build build/gnu-linux
set -euo pipefail

SRC_DIR=$(cd -- "$(dirname -- "$0")" && pwd)
BUILD_DIR="$SRC_DIR/build/gnu-linux"

mkdir -p "$BUILD_DIR"

cmake -S "$SRC_DIR" -B "$BUILD_DIR" \
      -G "Unix Makefiles" \
      -DCMAKE_CXX_COMPILER=g++ \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CXX_FLAGS="-O3 -march=native" \
      -DCMAKE_CXX_FLAGS_RELEASE="-DNDEBUG"

cmake --build "$BUILD_DIR" -j"$(nproc 2>/dev/null || echo 4)"
