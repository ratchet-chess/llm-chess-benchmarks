#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WORK="$ROOT_DIR/source/tools/bin/e2_ablate_r2"
mkdir -p "$WORK"

run_cand() {
    local name="$1"
    local patch_py="$2"
    local S="$WORK/src_$name"
    rm -rf "$S"
    mkdir -p "$S/tools"
    cp "$ROOT_DIR"/source/*.h "$ROOT_DIR"/source/*.cpp "$S/"
    cp "$ROOT_DIR/source/tools/oracle_bench.cpp" "$ROOT_DIR/source/tools/search_profiler.cpp" \
       "$ROOT_DIR/source/tools/san_helper.h" "$ROOT_DIR/source/tools/search_profile_data.h" "$S/tools/"

    if [[ -n "$patch_py" ]]; then
        python3 - "$S" <<< "$patch_py"
    fi

    g++ -std=c++20 -O2 -march=x86-64-v3 -DTOOL_MULTITHREAD -I"$S" \
        "$S/tools/oracle_bench.cpp" \
        "$S/attacks.cpp" "$S/zobrist.cpp" "$S/position.cpp" "$S/movegen.cpp" "$S/eval.cpp" "$S/search.cpp" \
        -pthread -o "$WORK/ob_$name"

    g++ -std=c++20 -O2 -march=x86-64-v3 -DSEARCH_PROFILE -I"$S" \
        "$S/tools/search_profiler.cpp" \
        "$S/attacks.cpp" "$S/zobrist.cpp" "$S/position.cpp" "$S/movegen.cpp" "$S/eval.cpp" "$S/search.cpp" \
        -pthread -o "$WORK/sp_$name"

    echo "==================== $name ===================="
    "$WORK/ob_$name" --suite "$ROOT_DIR/source/tools/data/oracle_suite_v2.txt" --nodes 80000 --threads 12 --label "${name}_80k" | grep -E "OracleBench|Top1_All|Mean WPL|Blund|Score RMSE|Avg Depth"
    "$WORK/ob_$name" --suite "$ROOT_DIR/source/tools/data/oracle_suite_v2.txt" --nodes 200000 --threads 12 --label "${name}_200k" | grep -E "OracleBench|Top1_All|Mean WPL|Blund|Score RMSE|Avg Depth"
    "$WORK/sp_$name" 48 120000 | grep -E "SearchProfiler|Move#1|Quiet   NonCut|Quiet   Cut|Capture NonCut|Capture Cut"
    rm -rf "$S"
}

# 0. E2 core
run_cand "e2_core" ""

# 1. Stockfish cutoffCnt in LMR ((ss+1)->cutoffCnt > 3 -> r += 1024)
run_cand "r2_cutoffcnt" '
import sys
S = sys.argv[1]
h = open(S + "/search.h").read()
assert "int reduction = 0;" in h
h = h.replace("int reduction = 0;", "int reduction = 0;\n        int cutoffCnt = 0;")
open(S + "/search.h", "w").write(h)

c = open(S + "/search.cpp").read()
assert "(ss + 1)->doubleExtensions = ss->doubleExtensions;" in c
c = c.replace("(ss + 1)->doubleExtensions = ss->doubleExtensions;",
              "(ss + 1)->doubleExtensions = ss->doubleExtensions;\n    (ss + 1)->cutoffCnt = 0;", 1)
assert "if (cutNode)    r += 1024 + (!improving ? 256 : 0);" in c
c = c.replace("if (cutNode)    r += 1024 + (!improving ? 256 : 0);",
              "if (cutNode)    r += 1024 + (!improving ? 256 : 0);\n                if ((ss + 1)->cutoffCnt > 3) r += 1024;", 1)
old_cut = "                if (alpha >= beta) {"
new_cut = "                if (alpha >= beta) {\n                    ss->cutoffCnt++;"
assert old_cut in c
c = c.replace(old_cut, new_cut, 1)
open(S + "/search.cpp", "w").write(c)
'

# 2. True Post-LMR contHist[1/2] adjustment ONLY when appliedRed >= 2 re-searched
run_cand "r2_postlmr_fixed" '
import sys
S = sys.argv[1]
c = open(S + "/search.cpp").read()
old1 = "        bool doFullDepth = true;\n        int reDepth = newDepth;"
new1 = "        bool doFullDepth = true;\n        int reDepth = newDepth;\n        int appliedRed = 0;"
assert old1 in c
c = c.replace(old1, new1, 1)
old2 = "            if (red > 0) {\n                ss->reduction = red;"
new2 = "            if (red > 0) {\n                appliedRed = red;\n                ss->reduction = red;"
assert old2 in c
c = c.replace(old2, new2, 1)
old3 = """                score = -negamax(pos, ss + 1, reDepth, -alpha - 1, -alpha, !cutNode);
                if (score > alpha && score < beta) {"""
new3 = """                score = -negamax(pos, ss + 1, reDepth, -alpha - 1, -alpha, !cutNode);
                if (quiet && appliedRed >= 2 && !stopped()) {
                    if (score <= alpha) {
                        int b = std::min(12 * depth * depth, 800);
                        if ((ss - 1)->move != MOVE_NONE && (ss - 1)->movedPiece != NO_PIECE)
                            updateHistory(contHist[(ss - 1)->movedPiece][moveTo((ss - 1)->move)][mover][to], -b);
                        if ((ss - 2)->move != MOVE_NONE && (ss - 2)->movedPiece != NO_PIECE)
                            updateHistory(contHist[(ss - 2)->movedPiece][moveTo((ss - 2)->move)][mover][to], -b);
                    } else if (score < beta) {
                        int b = std::min(12 * depth * depth, 800);
                        if ((ss - 1)->move != MOVE_NONE && (ss - 1)->movedPiece != NO_PIECE)
                            updateHistory(contHist[(ss - 1)->movedPiece][moveTo((ss - 1)->move)][mover][to], b);
                        if ((ss - 2)->move != MOVE_NONE && (ss - 2)->movedPiece != NO_PIECE)
                            updateHistory(contHist[(ss - 2)->movedPiece][moveTo((ss - 2)->move)][mover][to], b);
                    }
                }
                if (score > alpha && score < beta) {"""
assert old3 in c
c = c.replace(old3, new3, 1)
open(S + "/search.cpp", "w").write(c)
'

# 3. Add contHist[3]
run_cand "r2_ch3" '
import sys
S = sys.argv[1]
c = open(S + "/search.cpp").read()
old1 = """                const int16_t (*ch2)[64] = ((ss - 2)->move != MOVE_NONE && (ss - 2)->movedPiece != NO_PIECE)
                    ? s.contHist[(ss - 2)->movedPiece][moveTo((ss - 2)->move)] : EMPTY_CONT_HIST;"""
new1 = old1 + """
                const int16_t (*ch3)[64] = ((ss - 3)->move != MOVE_NONE && (ss - 3)->movedPiece != NO_PIECE)
                    ? s.contHist[(ss - 3)->movedPiece][moveTo((ss - 3)->move)] : EMPTY_CONT_HIST;"""
assert old1 in c
c = c.replace(old1, new1, 1)
c = c.replace("+ int(ch2[p][to])\n                           + int(ch4[p][to]) / 2",
              "+ int(ch2[p][to])\n                           + int(ch3[p][to]) / 2\n                           + int(ch4[p][to]) / 2", 1)
old2 = """        if ((ss - 2)->move != MOVE_NONE && (ss - 2)->movedPiece != NO_PIECE)
            score += int(contHist[(ss - 2)->movedPiece][moveTo((ss - 2)->move)][p][to]);"""
new2 = old2 + """
        if ((ss - 3)->move != MOVE_NONE && (ss - 3)->movedPiece != NO_PIECE)
            score += int(contHist[(ss - 3)->movedPiece][moveTo((ss - 3)->move)][p][to]) / 2;"""
assert old2 in c
c = c.replace(old2, new2, 1)
old3 = """        if ((ss - 2)->move != MOVE_NONE && (ss - 2)->movedPiece != NO_PIECE)
            updateHistory(contHist[(ss - 2)->movedPiece][moveTo((ss - 2)->move)][p][to], bonus);"""
new3 = old3 + """
        if ((ss - 3)->move != MOVE_NONE && (ss - 3)->movedPiece != NO_PIECE)
            updateHistory(contHist[(ss - 3)->movedPiece][moveTo((ss - 3)->move)][p][to], (bonus * 2) / 3);"""
assert old3 in c
c = c.replace(old3, new3, 1)
open(S + "/search.cpp", "w").write(c)
'

# 4. CutNode no-TT extra LMR (+512) + NMP !improving extra R
run_cand "r2_cutnott_nmp" '
import sys
S = sys.argv[1]
c = open(S + "/search.cpp").read()
assert "if (cutNode)    r += 1024 + (!improving ? 256 : 0);" in c
c = c.replace("if (cutNode)    r += 1024 + (!improving ? 256 : 0);",
              "if (cutNode)    r += 1024 + (!improving ? 256 : 0) + (ttMove == MOVE_NONE ? 512 : 0);", 1)
old_nmp = "int R = 3 + depth / 3 + std::min((eval - beta) / std::max(50, SearchParams::nmpEvalDiv), 3);"
new_nmp = "int R = 3 + depth / 3 + std::min((eval - beta) / std::max(50, SearchParams::nmpEvalDiv), 3) + (!improving && eval - beta >= 80 ? 1 : 0);"
assert old_nmp in c
c = c.replace(old_nmp, new_nmp, 1)
open(S + "/search.cpp", "w").write(c)
'
