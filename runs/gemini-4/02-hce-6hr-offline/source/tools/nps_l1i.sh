#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT_DIR="$ROOT_DIR/source/tools/bin/nps_sweep"
TMP_SRC="$OUT_DIR/src_tmp"
mkdir -p "$OUT_DIR"

build_variant() {
    local name="$1"
    local cflags="$2"
    local src_dir="$3"
    local SRCS=(
        "$src_dir/attacks.cpp"
        "$src_dir/zobrist.cpp"
        "$src_dir/position.cpp"
        "$src_dir/movegen.cpp"
        "$src_dir/eval.cpp"
        "$src_dir/search.cpp"
        "$src_dir/uci.cpp"
        "$src_dir/main.cpp"
    )
    g++ -std=c++20 $cflags -march=x86-64-v3 -flto=auto -falign-functions=32 -falign-loops=32 -fno-exceptions -fno-rtti "${SRCS[@]}" -pthread -o "$OUT_DIR/$name"
}

prep_copy() {
    rm -rf "$TMP_SRC"
    mkdir -p "$TMP_SRC"
    cp "$ROOT_DIR"/source/*.h "$ROOT_DIR"/source/*.cpp "$TMP_SRC/"
}

# 1. base_O2 & O3_compact
build_variant "v_base_O2"    "-O2" "$ROOT_DIR/source"
build_variant "v_O3_compact" "-O3 -fno-unroll-loops -fno-peel-loops -fno-tree-vectorize" "$ROOT_DIR/source"

# 2. noinline_cold (evaluatePawnsAndKings, computeScaleFast, computeMopUp)
prep_copy
python3 - "$TMP_SRC/eval_core.h" << 'EOF'
import sys
p = sys.argv[1]
s = open(p).read()
s = s.replace("inline int computeScaleFast(", "[[gnu::noinline]] inline int computeScaleFast(")
s = s.replace("inline int computeMopUp(", "[[gnu::noinline]] inline int computeMopUp(")
s = s.replace("inline void evaluatePawnsAndKings(", "[[gnu::noinline]] inline void evaluatePawnsAndKings(")
# Inline fast-path guard for mopUp and scaleFast inside evaluateImplW
s = s.replace(
    "    int mopUp  = computeMopUp(pos, st.pawnCount, st.nCount, st.bCount, st.rCount, st.qCount);",
    "    int mopUp = (!moreThanOne(pos.pieces(WHITE)) || !moreThanOne(pos.pieces(BLACK))) ? computeMopUp(pos, st.pawnCount, st.nCount, st.bCount, st.rCount, st.qCount) : 0;"
)
open(p, "w").write(s)
EOF
build_variant "v_noinline_cold" "-O2" "$TMP_SRC"

# 3. noinline_cold + noinline on evaluatePiecesSide / evaluateThreatsAndKSSide
python3 - "$TMP_SRC/eval_core.h" << 'EOF'
import sys
p = sys.argv[1]
s = open(p).read()
s = s.replace("[[gnu::always_inline]] inline void evaluatePiecesSide(", "[[gnu::noinline]] inline void evaluatePiecesSide(")
s = s.replace("[[gnu::always_inline]] inline void evaluateThreatsAndKSSide(", "[[gnu::noinline]] inline void evaluateThreatsAndKSSide(")
open(p, "w").write(s)
EOF
build_variant "v_noinline_sides" "-O2" "$TMP_SRC"

# 4. noinline_cold + smaller L2-friendly eval caches (PK=16K, EC=32K)
prep_copy
python3 - "$TMP_SRC/eval_core.h" << 'EOF'
import sys
p = sys.argv[1]
s = open(p).read()
s = s.replace("inline int computeScaleFast(", "[[gnu::noinline]] inline int computeScaleFast(")
s = s.replace("inline int computeMopUp(", "[[gnu::noinline]] inline int computeMopUp(")
s = s.replace("inline void evaluatePawnsAndKings(", "[[gnu::noinline]] inline void evaluatePawnsAndKings(")
s = s.replace("constexpr size_t PK_HASH_SIZE = 32768;", "constexpr size_t PK_HASH_SIZE = 16384;")
s = s.replace("constexpr size_t EC_HASH_SIZE = 65536;", "constexpr size_t EC_HASH_SIZE = 32768;")
s = s.replace(
    "    int mopUp  = computeMopUp(pos, st.pawnCount, st.nCount, st.bCount, st.rCount, st.qCount);",
    "    int mopUp = (!moreThanOne(pos.pieces(WHITE)) || !moreThanOne(pos.pieces(BLACK))) ? computeMopUp(pos, st.pawnCount, st.nCount, st.bCount, st.rCount, st.qCount) : 0;"
)
open(p, "w").write(s)
EOF
build_variant "v_l2_cache" "-O2" "$TMP_SRC"

rm -rf "$TMP_SRC"

VARIANTS=(v_base_O2 v_O3_compact v_noinline_cold v_noinline_sides v_l2_cache)

echo "=== Binary sizes & evaluateImplW size ==="
for v in "${VARIANTS[@]}"; do
    sz=$(size "$OUT_DIR/$v" | awk 'NR==2{print $1}')
    evsz=$(nm -CS "$OUT_DIR/$v" | grep "evaluateImplW" | awk '{print $2}' | head -n1)
    printf "%-18s text=%6s  evalImplW=0x%s\n" "$v" "$sz" "${evsz:-0}"
done

# Warmup P-core 0
taskset -c 0 "$OUT_DIR/v_base_O2" <<< $'bench 14\nquit\n' >/dev/null

echo "=== Interleaved 3-round P-core 0 bench 15 (exact bit-identical nodes check) ==="
for round in 1 2 3; do
    echo "--- Round $round ---"
    for v in "${VARIANTS[@]}"; do
        out=$(taskset -c 0 "$OUT_DIR/$v" <<< $'bench 15\nquit\n')
        printf "%-18s | %s\n" "$v" "$out"
    done
done
