#!/usr/bin/env bash
# Build standalone Linux and Windows binaries (x86-64 and x86-64-v3) for all runs
# (or specified run directories) and verify bit-exact bench node counts.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DIST="${DIST:-$ROOT/dist}"
mkdir -p "$DIST"

LINUX_CXX="${LINUX_CXX:-g++}"
MINGW_CXX="${MINGW_CXX:-x86_64-w64-mingw32-g++}"
LINUX_STATIC="${LINUX_STATIC:-1}"
RUN_WINE_BENCH="${RUN_WINE_BENCH:-0}"

if [ "$#" -gt 0 ]; then
  RUN_DIRS=("$@")
else
  mapfile -t RUN_DIRS < <(find "$ROOT/runs" -mindepth 2 -maxdepth 2 -type d | sort)
fi

build_one() {
  local run_dir="$1"
  local meta="$run_dir/run.json"
  if [ ! -f "$meta" ]; then
    echo "Skipping $run_dir (missing run.json)" >&2
    return
  fi

  local bin_name bench_depth bench_nodes
  bin_name="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["binary"])' "$meta")"
  bench_depth="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["bench_depth"])' "$meta")"
  bench_nodes="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["bench_nodes"])' "$meta")"

  local src="$run_dir/source"
  local srcs=(
    "$src/attacks.cpp"
    "$src/zobrist.cpp"
    "$src/position.cpp"
    "$src/movegen.cpp"
    "$src/eval.cpp"
    "$src/search.cpp"
    "$src/uci.cpp"
    "$src/main.cpp"
  )
  if [ -f "$src/nnue.cpp" ]; then
    srcs+=("$src/nnue.cpp")
  fi

  local common_flags="-std=c++20 -O2 -flto=auto -falign-functions=32 -falign-loops=32 -fno-exceptions -fno-rtti -Wall -Wextra -Wa,-I$src"
  local static_flag=""
  if [ "$LINUX_STATIC" = "1" ]; then
    static_flag="-static"
  fi

  echo "=== Building $bin_name ($run_dir) ==="

  if command -v "$LINUX_CXX" >/dev/null 2>&1; then
    for arch in x86-64 x86-64-v3; do
      local out="$DIST/${bin_name}-linux-${arch}"
      "$LINUX_CXX" $common_flags -march="$arch" "${srcs[@]}" $static_flag -pthread -o "$out"
      strip "$out" 2>/dev/null || true
      echo "  built: $out ($(stat -c%s "$out") bytes)"
      if [ "$arch" = "x86-64" ] || grep -q avx2 /proc/cpuinfo 2>/dev/null; then
        local got
        got="$(printf 'bench %s\nquit\n' "$bench_depth" | "$out" | grep -Eo '[0-9]+ nodes' | tail -n 1 | awk '{print $1}')"
        if [ "$got" != "$bench_nodes" ]; then
          echo "ERROR: $out bench $bench_depth got '$got', expected '$bench_nodes'" >&2
          exit 1
        fi
        echo "  verified: bench $bench_depth = $got nodes (exact)"
      fi
    done
  else
    echo "  skipping Linux builds ($LINUX_CXX not found)"
  fi

  if command -v "$MINGW_CXX" >/dev/null 2>&1; then
    for arch in x86-64 x86-64-v3; do
      local out="$DIST/${bin_name}-windows-${arch}.exe"
      "$MINGW_CXX" $common_flags -march="$arch" "${srcs[@]}" -static -pthread -Wl,--stack,16777216 -o "$out"
      x86_64-w64-mingw32-strip "$out" 2>/dev/null || true
      echo "  built: $out ($(stat -c%s "$out") bytes)"
      if [ "$RUN_WINE_BENCH" = "1" ] && command -v wine >/dev/null 2>&1; then
        local got
        got="$(printf 'bench %s\nquit\n' "$bench_depth" | WINEDEBUG=-all wine "$out" 2>/dev/null | grep -Eo '[0-9]+ nodes' | tail -n 1 | awk '{print $1}')"
        if [ "$got" != "$bench_nodes" ]; then
          echo "ERROR: $out (wine) bench $bench_depth got '$got', expected '$bench_nodes'" >&2
          exit 1
        fi
        echo "  verified (wine): bench $bench_depth = $got nodes (exact)"
      fi
    done
  else
    echo "  skipping Windows builds ($MINGW_CXX not found)"
  fi
}

for d in "${RUN_DIRS[@]}"; do
  build_one "$d"
done

(cd "$DIST" && rm -f SHA256SUMS.txt && sha256sum * > SHA256SUMS.txt)
echo "Wrote checksums: $DIST/SHA256SUMS.txt"
