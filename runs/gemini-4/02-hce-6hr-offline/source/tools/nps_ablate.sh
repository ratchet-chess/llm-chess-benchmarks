#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT_DIR="$ROOT_DIR/source/tools/bin/nps_sweep"
PGO_DIR="$ROOT_DIR/source/tools/bin/pgo_data"
mkdir -p "$OUT_DIR" "$PGO_DIR"

SRCS=(
    "$ROOT_DIR/source/attacks.cpp"
    "$ROOT_DIR/source/zobrist.cpp"
    "$ROOT_DIR/source/position.cpp"
    "$ROOT_DIR/source/movegen.cpp"
    "$ROOT_DIR/source/eval.cpp"
    "$ROOT_DIR/source/search.cpp"
    "$ROOT_DIR/source/uci.cpp"
    "$ROOT_DIR/source/main.cpp"
)

bench_bin() {
    local name="$1"
    local bin="$2"
    local sz
    sz=$(size "$bin" | awk 'NR==2{print $1}')
    taskset -c 0 "$bin" <<< $'bench 13\nquit\n' >/dev/null
    local r1 r2
    r1=$(taskset -c 0 "$bin" <<< $'bench 15\nquit\n')
    r2=$(taskset -c 0 "$bin" <<< $'bench 15\nquit\n')
    printf "%-22s | text=%6s | r1: %s | r2: %s\n" "$name" "$sz" "$r1" "$r2"
}

g++ -std=c++20 -O2 -march=x86-64-v3 -flto=auto -falign-functions=32 -falign-loops=32 -fno-exceptions -fno-rtti "${SRCS[@]}" -pthread -o "$OUT_DIR/base_O2"

# TRUE -O2 PGO (matching output path so .gcda loads 100%, 0 warnings!)
rm -rf "$PGO_DIR"/*
g++ -std=c++20 -O2 -march=x86-64-v3 -flto=auto -falign-functions=32 -falign-loops=32 -fno-exceptions -fno-rtti -fprofile-generate="$PGO_DIR" "${SRCS[@]}" -pthread -o "$OUT_DIR/O2_PGO"
"$OUT_DIR/O2_PGO" <<< $'bench 14\nquit\n' >/dev/null
g++ -std=c++20 -O2 -march=x86-64-v3 -flto=auto -falign-functions=32 -falign-loops=32 -fno-exceptions -fno-rtti -fprofile-use="$PGO_DIR" -fprofile-correction "${SRCS[@]}" -pthread -o "$OUT_DIR/O2_PGO"

# TRUE -O2 PGO compact (no unroll/peel/vectorize)
rm -rf "$PGO_DIR"/*
g++ -std=c++20 -O2 -march=x86-64-v3 -flto=auto -falign-functions=32 -falign-loops=32 -fno-exceptions -fno-rtti -fprofile-generate="$PGO_DIR" "${SRCS[@]}" -pthread -o "$OUT_DIR/O2_PGO_small"
"$OUT_DIR/O2_PGO_small" <<< $'bench 14\nquit\n' >/dev/null
g++ -std=c++20 -O2 -march=x86-64-v3 -flto=auto -falign-functions=32 -falign-loops=32 -fno-unroll-loops -fno-peel-loops -fno-tree-vectorize -fno-exceptions -fno-rtti -fprofile-use="$PGO_DIR" -fprofile-correction "${SRCS[@]}" -pthread -o "$OUT_DIR/O2_PGO_small"

# TRUE -O3_compact PGO
rm -rf "$PGO_DIR"/*
g++ -std=c++20 -O3 -march=x86-64-v3 -flto=auto -fno-unroll-loops -fno-peel-loops -fno-tree-vectorize -fno-exceptions -fno-rtti -fprofile-generate="$PGO_DIR" "${SRCS[@]}" -pthread -o "$OUT_DIR/O3c_PGO"
"$OUT_DIR/O3c_PGO" <<< $'bench 14\nquit\n' >/dev/null
g++ -std=c++20 -O3 -march=x86-64-v3 -flto=auto -fno-unroll-loops -fno-peel-loops -fno-tree-vectorize -fno-exceptions -fno-rtti -fprofile-use="$PGO_DIR" -fprofile-correction "${SRCS[@]}" -pthread -o "$OUT_DIR/O3c_PGO"

echo "=== True PGO Sweep on P-core 0 (exact bench 15) ==="
bench_bin "base_O2"       "$OUT_DIR/base_O2"
bench_bin "O2_PGO"        "$OUT_DIR/O2_PGO"
bench_bin "O2_PGO_small"  "$OUT_DIR/O2_PGO_small"
bench_bin "O3c_PGO"       "$OUT_DIR/O3c_PGO"
bench_bin "base_O2_end"   "$OUT_DIR/base_O2"
