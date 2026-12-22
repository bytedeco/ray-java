#!/bin/sh
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
OUT=${1:-"$ROOT/target/native"}
mkdir -p "$OUT"

CXX=${CXX:-g++}
COMMON_FLAGS="-O2 -g0 -fPIC -std=c++17 -pthread -fvisibility=default"
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT

$CXX $COMMON_FLAGS -I"$ROOT/src/main/cpp" -I"$ROOT/src/main/resources/org/bytedeco/ray/include" \
  -c "$ROOT/src/main/cpp/ray_compat.cpp" -o "$WORK/ray_compat.o"

$CXX -shared -o "$OUT/libjniray.so" "$WORK/ray_compat.o" \
  -Wl,-rpath,'$ORIGIN/' -Wl,-z,noexecstack -Wl,-Bsymbolic -ldl -lrt -pthread
