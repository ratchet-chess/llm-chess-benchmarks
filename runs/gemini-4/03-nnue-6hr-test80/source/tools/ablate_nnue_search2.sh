#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

SRCS=(source/tools/oracle_bench.cpp source/attacks.cpp source/zobrist.cpp source/position.cpp source/movegen.cpp source/nnue.cpp source/eval.cpp source/search.cpp)
BASE_FLAGS="-std=c++20 -O2 -march=x86-64-v3 -fno-exceptions -fno-rtti -DTOOL_MULTITHREAD -DNNUE_EG_SCALE -Isource -Wa,-Isource"

run_case() {
    local name="$1"
    shift
    g++ $BASE_FLAGS "$@" "${SRCS[@]}" -pthread -o "source/tools/bin/ob2_${name}"
    echo ">>> [$name] (flags=$*)"
    ./source/tools/bin/ob2_${name} --suite source/tools/data/oracle_suite_nnue.txt --nodes 100000 --threads 12 --scale 195 --label "${name}_100k"
    taskset -c 0,2,4,6 ./source/tools/bin/ob2_${name} --suite source/tools/data/oracle_suite_nnue.txt --ms 75 --threads 4 --scale 195 --label "${name}_75ms"
}

run_case ref_sc195_eg
run_case corr_n1      -DNNUE_CORR_N1
run_case soft_m1      -DNNUE_SOFT_M1
run_case lmr_eval     -DNNUE_LMR_EVAL
