#!/usr/bin/env bash
# Builds build/libfow.a (the rules engine) and build/fow_cli.
# Override the compiler or flags with CXX / CXXFLAGS; nothing here is machine
# specific on purpose (no -march=native): the binary must behave the same on
# the Linux x86-64 arena hosts.
set -euo pipefail

cd "$(dirname "$0")"
CXX="${CXX:-c++}"
CXXFLAGS="${CXXFLAGS:--O2 -std=c++17 -Wall -Wextra -Wpedantic}"
OUT="${FOW_BUILD_DIR:-build}"

mkdir -p "$OUT"
STAGE="$(mktemp -d "$OUT/stage.XXXXXX")"
trap 'rm -rf "$STAGE"' EXIT

# shellcheck disable=SC2086  # CXXFLAGS is a flag list
"$CXX" $CXXFLAGS -c fow.cpp -o "$STAGE/fow.o"
ar rcs "$STAGE/libfow.a" "$STAGE/fow.o"
# shellcheck disable=SC2086
"$CXX" $CXXFLAGS fow_cli.cpp fow_selftest.cpp "$STAGE/libfow.a" -o "$STAGE/fow_cli"

# Publish with renames so a concurrent reader never sees a half-written file.
mv -f "$STAGE/libfow.a" "$OUT/libfow.a"
mv -f "$STAGE/fow_cli" "$OUT/fow_cli"
echo "built $OUT/libfow.a and $OUT/fow_cli with $CXX $CXXFLAGS"
