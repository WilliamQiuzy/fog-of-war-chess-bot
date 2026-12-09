#!/usr/bin/env bash
# Builds build/libfowsearch.dylib (macOS) or build/libfowsearch.so (Linux): the
# rules engine, the belief and the search behind the C interface in fowsearch.h.
# Override the compiler or flags with CXX / CXXFLAGS.  Nothing here is machine
# specific on purpose (no -march=native): the library must behave the same on
# the Linux x86-64 arena hosts (g++ 12).
#
#   FOW_SEARCH_BUILD_DIR=dir   put the library somewhere else
set -euo pipefail

cd "$(dirname "$0")"
CXX="${CXX:-c++}"
CXXFLAGS="${CXXFLAGS:--O2 -std=c++17 -fPIC -pthread -Wall -Wextra -Wpedantic}"
OUT="${FOW_SEARCH_BUILD_DIR:-build}"
case "$(uname -s)" in
  Darwin) LIB=libfowsearch.dylib ;;
  *) LIB=libfowsearch.so ;;
esac
SOURCES=(../engine/fow.cpp attacks.cpp particles.cpp belief.cpp recover.cpp features.cpp eval.cpp evalnet.cpp material.cpp oppnet.cpp alphabeta.cpp search.cpp solve.cpp
         search_report.cpp capi.cpp)

mkdir -p "$OUT"
STAGE="$(mktemp -d "$OUT/stage.XXXXXX")"
trap 'rm -rf "$STAGE"' EXIT

# shellcheck disable=SC2086  # CXXFLAGS is a flag list
"$CXX" $CXXFLAGS -shared "${SOURCES[@]}" -o "$STAGE/$LIB"
# Publish with a rename so a process loading the library never sees half of it.
mv -f "$STAGE/$LIB" "$OUT/$LIB"
echo "built $OUT/$LIB with $CXX $CXXFLAGS"

# On x86-64, a second copy that may use the population-count instruction (every server CPU since
# 2008 has it, and the tuned evaluation counts bits all the time).  It computes the same values;
# pywrap.py loads it only where the CPU reports the instruction, so a host without it still plays
# with the copy above.  Not having it is not an error.
if [ "$(uname -m)" = "x86_64" ]; then
  FAST="libfowsearch-popcnt.${LIB##*.}"
  # shellcheck disable=SC2086
  if "$CXX" $CXXFLAGS -mpopcnt -shared "${SOURCES[@]}" -o "$STAGE/$FAST" 2>/dev/null; then
    mv -f "$STAGE/$FAST" "$OUT/$FAST"
    echo "built $OUT/$FAST"
  else
    rm -f "$OUT/$FAST"
    echo "no population-count copy: $CXX does not build it"
  fi
fi

# And a third that may use 256-bit vectors as well: the learned opponent model adds up rows of floats for every
# particle.  Without fused multiply-add, so every element is rounded as in the other copies and the values
# stay the same.  Loaded only where the CPU reports both instruction sets.
if [ "$(uname -m)" = "x86_64" ]; then
  WIDE="libfowsearch-avx2.${LIB##*.}"
  # shellcheck disable=SC2086
  if "$CXX" $CXXFLAGS -mpopcnt -mavx2 -shared "${SOURCES[@]}" -o "$STAGE/$WIDE" 2>/dev/null; then
    mv -f "$STAGE/$WIDE" "$OUT/$WIDE"
    echo "built $OUT/$WIDE"
  else
    rm -f "$OUT/$WIDE"
    echo "no wide-vector copy: $CXX does not build it"
  fi
fi
