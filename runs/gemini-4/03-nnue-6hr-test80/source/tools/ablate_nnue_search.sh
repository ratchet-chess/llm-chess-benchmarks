#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

SRCS=(source/tools/oracle_bench.cpp source/attacks.cpp source/zobrist.cpp source/position.cpp source/movegen.cpp source/nnue.cpp source/eval.cpp source/search.cpp)
BASE_FLAGS="-std=c++20 -O2 -march=x86-64-v3 -fno-exceptions -fno-rtti -DTOOL_MULTITHREAD -Isource -Wa,-Isource"

run_case() {
    local name="$1"
    local scale="$2"
    shift 2
    g++ $BASE_FLAGS "$@" "${SRCS[@]}" -pthread -o "source/tools/bin/ob_${name}"
    echo ">>> [$name] (scale=$scale, flags=$*)"
    ./source/tools/bin/ob_${name} --suite source/tools/data/oracle_suite_nnue.txt --nodes 100000 --threads 12 --scale "$scale" --label "${name}_100k"
    taskset -c 0,2,4,6 ./source/tools/bin/ob_${name} --suite source/tools/data/oracle_suite_nnue.txt --ms 75 --threads 4 --scale "$scale" --label "${name}_75ms"
}

run_case base175      175
run_case sc195_eg     195 -DNNUE_EG_SCALE
run_case sc205_eg     205 -DNNUE_EG_SCALE
run_case sc215_eg     215 -DNNUE_EG_SCALE
run_case sc195_pure   195
