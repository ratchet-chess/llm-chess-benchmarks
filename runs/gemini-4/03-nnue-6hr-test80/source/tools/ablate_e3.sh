#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WORK="$ROOT_DIR/source/tools/bin/e3_ablate"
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
    "$WORK/ob_$name" --suite "$ROOT_DIR/source/tools/data/oracle_suite_v2.txt" --ms 40 --threads 12 --label "${name}_40ms" | grep -E "OracleBench|Top1_All|Mean WPL|Blund|Score RMSE|Avg Depth"
    "$WORK/ob_$name" --suite "$ROOT_DIR/source/tools/data/oracle_suite_v2.txt" --nodes 80000 --threads 12 --label "${name}_80k" | grep -E "OracleBench|Top1_All|Mean WPL|Blund|Score RMSE|Avg Depth"
    "$WORK/ob_$name" --suite "$ROOT_DIR/source/tools/data/oracle_suite_v2.txt" --nodes 200000 --threads 12 --label "${name}_200k" | grep -E "OracleBench|Top1_All|Mean WPL|Blund|Score RMSE|Avg Depth"
    "$WORK/sp_$name" 48 120000 | grep -E "SearchProfiler|Move#1|EXACT only|All updates"
    rm -rf "$S"
}

PATCH_CORR1='
p = open(S + "/search_params.h").read()
p = p.replace("""SP_VAR corrPawnW       = 100;
SP_VAR corrOwnNpW      = 76;
SP_VAR corrEnemyNpW    = 64;
SP_VAR corrMinorW      = 112;
SP_VAR corrMajorW      = 80;
SP_VAR corrCont1W      = 44;
SP_VAR corrContPairW   = 160;""", """SP_VAR corrPawnW       = 124;
SP_VAR corrOwnNpW      = 98;
SP_VAR corrEnemyNpW    = 88;
SP_VAR corrMinorW      = 132;
SP_VAR corrMajorW      = 88;
SP_VAR corrCont1W      = 56;
SP_VAR corrContPairW   = 224;""")
open(S + "/search_params.h", "w").write(p)
c = open(S + "/search.cpp").read()
c = c.replace("int adj = std::clamp(corr / 16384, -260, 260);", "int adj = std::clamp(corr / 16384, -300, 300);", 1)
open(S + "/search.cpp", "w").write(c)
'

PATCH_CORR2='
p = open(S + "/search_params.h").read()
p = p.replace("""SP_VAR corrPawnW       = 100;
SP_VAR corrOwnNpW      = 76;
SP_VAR corrEnemyNpW    = 64;
SP_VAR corrMinorW      = 112;
SP_VAR corrMajorW      = 80;
SP_VAR corrCont1W      = 44;
SP_VAR corrContPairW   = 160;""", """SP_VAR corrPawnW       = 136;
SP_VAR corrOwnNpW      = 110;
SP_VAR corrEnemyNpW    = 98;
SP_VAR corrMinorW      = 140;
SP_VAR corrMajorW      = 96;
SP_VAR corrCont1W      = 64;
SP_VAR corrContPairW   = 264;""")
open(S + "/search_params.h", "w").write(p)
c = open(S + "/search.cpp").read()
c = c.replace("int adj = std::clamp(corr / 16384, -260, 260);", "int adj = std::clamp(corr / 16384, -340, 340);", 1)
open(S + "/search.cpp", "w").write(c)
'

PATCH_ORD='
c = open(S + "/search.cpp").read()
c = c.replace("if (pos.see(m, -ch / 32))", "if (pos.see(m, -ch / 96))", 1)
c = c.replace("stage = MP_KILLER_2;", "stage = MP_GEN_QUIET;", 1)
c = c.replace("if (m == ttMove || m == killer1 || m == killer2 || m == counterMove || m == excluded)",
              "if (m == ttMove || m == killer1 || m == counterMove || m == excluded)", 1)
c = c.replace("scores[i] = int(mainHist[pos.sideToMove][moveFrom(m)][moveTo(m)][0]);",
"""Piece mp = pos.board[moveFrom(m)];
                int ch1s = (mp != NO_PIECE && (ss - 1)->move != MOVE_NONE && (ss - 1)->movedPiece != NO_PIECE)
                         ? int(contHist[(ss - 1)->movedPiece][moveTo((ss - 1)->move)][mp][moveTo(m)]) : 0;
                scores[i] = int(mainHist[pos.sideToMove][moveFrom(m)][moveTo(m)][0]) + ch1s;""", 1)
old_tt = """            if (ttBound == BOUND_LOWER && ttScore >= beta && depth >= 3 &&
                ttMove != MOVE_NONE && !isTactical(ttMove) && pos.isPseudoLegal(ttMove)) {
                int bonus = std::min(16 * depth * depth + 32 * depth, 2100) / 2;
                Color them = ~pos.sideToMove;
                Bitboard enemyPawnAtt = Attacks::pawnAttacksBB(them, pos.pieces(them, PAWN));
                updateQuietHistories(pos, ss, ttMove, bonus, enemyPawnAtt);
            }"""
new_tt = """            if (ttBound == BOUND_LOWER && ttScore >= beta && depth >= 3 &&
                ttMove != MOVE_NONE && pos.isPseudoLegal(ttMove)) {
                int bonus = std::min(16 * depth * depth + 32 * depth, 2100) / 2;
                if (!isTactical(ttMove)) {
                    Color them = ~pos.sideToMove;
                    Bitboard enemyPawnAtt = Attacks::pawnAttacksBB(them, pos.pieces(them, PAWN));
                    updateQuietHistories(pos, ss, ttMove, bonus, enemyPawnAtt);
                } else {
                    updateCapHistory(pos, ttMove, bonus);
                }
            }"""
assert old_tt in c
c = c.replace(old_tt, new_tt, 1)
open(S + "/search.cpp", "w").write(c)
'

run_cand "base_hce8"       ""
run_cand "e3_corr_recal"   "import sys
S = sys.argv[1]
$PATCH_CORR1"
run_cand "e3_corr_strong"  "import sys
S = sys.argv[1]
$PATCH_CORR2"
run_cand "e3_b2_ord"       "import sys
S = sys.argv[1]
$PATCH_ORD"
run_cand "e3_combo"        "import sys
S = sys.argv[1]
$PATCH_CORR1
$PATCH_ORD"
run_cand "e3_combo_strong" "import sys
S = sys.argv[1]
$PATCH_CORR2
$PATCH_ORD"
