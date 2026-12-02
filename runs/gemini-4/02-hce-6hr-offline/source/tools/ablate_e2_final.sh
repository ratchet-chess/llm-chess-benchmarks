#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WORK="$ROOT_DIR/source/tools/bin/e2_final"
mkdir -p "$WORK"

run_v() {
    local name="$1"
    local patch_py="$2"
    local S="$WORK/src_$name"
    rm -rf "$S"
    mkdir -p "$S/tools"
    cp "$ROOT_DIR"/source/*.h "$ROOT_DIR"/source/*.cpp "$S/"
    cp "$ROOT_DIR/source/tools/oracle_bench.cpp" "$ROOT_DIR/source/tools/san_helper.h" "$S/tools/"

    if [[ -n "$patch_py" ]]; then
        python3 - "$S" <<< "$patch_py"
    fi

    g++ -std=c++20 -O2 -march=x86-64-v3 -DTOOL_MULTITHREAD -I"$S" \
        "$S/tools/oracle_bench.cpp" \
        "$S/attacks.cpp" "$S/zobrist.cpp" "$S/position.cpp" "$S/movegen.cpp" "$S/eval.cpp" "$S/search.cpp" \
        -pthread -o "$WORK/ob_$name"

    g++ -std=c++20 -O3 -fno-unroll-loops -fno-peel-loops -fno-tree-vectorize -march=x86-64-v3 -flto=auto -falign-functions=32 -falign-loops=32 -fno-exceptions -fno-rtti -I"$S" \
        "$S/attacks.cpp" "$S/zobrist.cpp" "$S/position.cpp" "$S/movegen.cpp" "$S/eval.cpp" "$S/search.cpp" "$S/uci.cpp" "$S/main.cpp" \
        -pthread -o "$WORK/eng_$name"

    echo "==================== $name ===================="
    "$WORK/ob_$name" --suite "$ROOT_DIR/source/tools/data/oracle_suite_v2.txt" --nodes 80000 --threads 12 --label "${name}_80k" | grep -E "OracleBench|Top1_All|Mean WPL|Blund|Score RMSE|Avg Depth"
    "$WORK/ob_$name" --suite "$ROOT_DIR/source/tools/data/oracle_suite_v2.txt" --nodes 200000 --threads 12 --label "${name}_200k" | grep -E "OracleBench|Top1_All|Mean WPL|Blund|Score RMSE|Avg Depth"
    echo -n "  bench14 (P0): "; taskset -c 0 "$WORK/eng_$name" <<< $'bench 14\nquit\n'
    echo -n "  bench15 (P0): "; taskset -c 0 "$WORK/eng_$name" <<< $'bench 15\nquit\n'
    rm -rf "$S"
}

run_v "E2_v1" ""

run_v "E2_v2_npv768" '
import sys
S = sys.argv[1]
h = open(S + "/search.h").read().replace("int reduction = 0;", "int reduction = 0;\n        int cutoffCnt = 0;")
open(S + "/search.h", "w").write(h)
c = open(S + "/search.cpp").read()
c = c.replace("(ss + 1)->doubleExtensions = ss->doubleExtensions;", "(ss + 1)->doubleExtensions = ss->doubleExtensions;\n    (ss + 1)->cutoffCnt = 0;", 1)
c = c.replace("if (cutNode)    r += 1024 + (!improving ? 256 : 0);", "if (cutNode)    r += 1024 + (!improving ? 256 : 0);\n                if (!pvNode && (ss + 1)->cutoffCnt > 3) r += 768;", 1)
c = c.replace("if (alpha >= beta) {", "if (alpha >= beta) {\n                    ss->cutoffCnt++;", 1)
open(S + "/search.cpp", "w").write(c)
'

run_v "E2_v3_nttpv768" '
import sys
S = sys.argv[1]
h = open(S + "/search.h").read().replace("int reduction = 0;", "int reduction = 0;\n        int cutoffCnt = 0;")
open(S + "/search.h", "w").write(h)
c = open(S + "/search.cpp").read()
c = c.replace("(ss + 1)->doubleExtensions = ss->doubleExtensions;", "(ss + 1)->doubleExtensions = ss->doubleExtensions;\n    (ss + 1)->cutoffCnt = 0;", 1)
c = c.replace("if (cutNode)    r += 1024 + (!improving ? 256 : 0);", "if (cutNode)    r += 1024 + (!improving ? 256 : 0);\n                if (!ss->ttPV && (ss + 1)->cutoffCnt > 3) r += 768;", 1)
c = c.replace("if (alpha >= beta) {", "if (alpha >= beta) {\n                    ss->cutoffCnt++;", 1)
open(S + "/search.cpp", "w").write(c)
'

run_v "E2_v4_nttpv1024" '
import sys
S = sys.argv[1]
h = open(S + "/search.h").read().replace("int reduction = 0;", "int reduction = 0;\n        int cutoffCnt = 0;")
open(S + "/search.h", "w").write(h)
c = open(S + "/search.cpp").read()
c = c.replace("(ss + 1)->doubleExtensions = ss->doubleExtensions;", "(ss + 1)->doubleExtensions = ss->doubleExtensions;\n    (ss + 1)->cutoffCnt = 0;", 1)
c = c.replace("if (cutNode)    r += 1024 + (!improving ? 256 : 0);", "if (cutNode)    r += 1024 + (!improving ? 256 : 0);\n                if (!ss->ttPV && (ss + 1)->cutoffCnt > 3) r += 1024;", 1)
c = c.replace("if (alpha >= beta) {", "if (alpha >= beta) {\n                    ss->cutoffCnt++;", 1)
open(S + "/search.cpp", "w").write(c)
'
