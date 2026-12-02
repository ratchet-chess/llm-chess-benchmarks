#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
BIN_DIR="$SCRIPT_DIR/bin"
mkdir -p "$BIN_DIR" "$SCRIPT_DIR/data"

FLAGS="-std=c++20 -O2 -march=x86-64-v3 -fno-exceptions -fno-rtti -Wall -Wextra -I$SRC_DIR -Wa,-I$SRC_DIR"
CORE_SRCS=(
    "$SRC_DIR/attacks.cpp"
    "$SRC_DIR/zobrist.cpp"
    "$SRC_DIR/position.cpp"
    "$SRC_DIR/movegen.cpp"
    "$SRC_DIR/nnue.cpp"
    "$SRC_DIR/eval.cpp"
)
ALL_SRCS=("${CORE_SRCS[@]}" "$SRC_DIR/search.cpp")

TARGET="${1:-all}"

build_one() {
    case "$1" in
        perft)
            g++ $FLAGS "$SCRIPT_DIR/perft_test.cpp" "${CORE_SRCS[@]}" -o "$BIN_DIR/perft_test"
            ;;
        nnue_parity)
            g++ $FLAGS "$SCRIPT_DIR/nnue_parity.cpp" "${CORE_SRCS[@]}" -o "$BIN_DIR/nnue_parity"
            ;;
        eval_speed)
            g++ $FLAGS "$SCRIPT_DIR/eval_speed.cpp" "${CORE_SRCS[@]}" -o "$BIN_DIR/eval_speed"
            ;;
        eval_diag)
            g++ $FLAGS -DTOOL_MULTITHREAD "$SCRIPT_DIR/eval_diag.cpp" "${ALL_SRCS[@]}" -pthread -o "$BIN_DIR/eval_diag"
            ;;
        scale_opt)
            g++ $FLAGS "$SCRIPT_DIR/scale_opt.cpp" "${CORE_SRCS[@]}" -o "$BIN_DIR/scale_opt"
            ;;
        lazy_diag)
            g++ $FLAGS "$SCRIPT_DIR/lazy_diag.cpp" "${CORE_SRCS[@]}" -o "$BIN_DIR/lazy_diag"
            ;;
        search_bench)
            g++ $FLAGS "$SCRIPT_DIR/search_bench.cpp" "${ALL_SRCS[@]}" -o "$BIN_DIR/search_bench"
            ;;
        search_profiler)
            g++ $FLAGS -DSEARCH_PROFILE "$SCRIPT_DIR/search_profiler.cpp" "${ALL_SRCS[@]}" -o "$BIN_DIR/search_profiler"
            ;;
        oracle_bench)
            g++ $FLAGS -DTOOL_MULTITHREAD "$SCRIPT_DIR/oracle_bench.cpp" "${ALL_SRCS[@]}" -pthread -o "$BIN_DIR/oracle_bench"
            ;;
        texel_tuner)
            g++ -std=c++20 -O3 -march=x86-64-v3 -fno-exceptions -fno-rtti "$SCRIPT_DIR/texel_tuner.cpp" \
                "$SRC_DIR/attacks.cpp" "$SRC_DIR/zobrist.cpp" "$SRC_DIR/position.cpp" "$SRC_DIR/movegen.cpp" \
                -pthread -o "$BIN_DIR/texel_tuner"
            ;;
        pv_dataset_gen)
            g++ $FLAGS -DTOOL_MULTITHREAD "$SCRIPT_DIR/pv_dataset_gen.cpp" "${ALL_SRCS[@]}" -pthread -o "$BIN_DIR/pv_dataset_gen"
            ;;
        tm_replay)
            g++ $FLAGS -DTOOL_MULTITHREAD "$SCRIPT_DIR/tm_replay.cpp" "${ALL_SRCS[@]}" -pthread -o "$BIN_DIR/tm_replay"
            ;;
        *)
            echo "Unknown tool target: $1" >&2
            exit 1
            ;;
    esac
    echo "Built tool: $BIN_DIR/$1"
}

if [[ "$TARGET" == "all" ]]; then
    for t in perft eval_speed eval_diag scale_opt lazy_diag search_bench search_profiler oracle_bench texel_tuner; do
        build_one "$t"
    done
else
    for t in "$@"; do
        build_one "$t"
    done
fi
