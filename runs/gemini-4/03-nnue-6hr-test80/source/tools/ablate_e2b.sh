#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WORK="$ROOT_DIR/source/tools/bin/e2b_ablate"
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

run_cand "base_hce74" ""

PATCH_KP='
p = open(S + "/search_params.h").read()
p = p.replace("""SP_VAR corrPawnW       = 100;
SP_VAR corrOwnNpW      = 76;
SP_VAR corrEnemyNpW    = 64;
SP_VAR corrMinorW      = 112;
SP_VAR corrMajorW      = 80;
SP_VAR corrCont1W      = 44;
SP_VAR corrContPairW   = 160;""", """SP_VAR corrPawnW       = 76;
SP_VAR corrKingPawnW   = 88;
SP_VAR corrOwnNpW      = 92;
SP_VAR corrEnemyNpW    = 80;
SP_VAR corrMinorW      = 112;
SP_VAR corrMajorW      = 68;
SP_VAR corrCont1W      = 52;
SP_VAR corrContPairW   = 168;""")
open(S + "/search_params.h", "w").write(p)

h = open(S + "/search.h").read()
h = h.replace("int16_t pawnCorrHist[2][CORR_SIZE];", "int16_t pawnCorrHist[2][CORR_SIZE];\n    int16_t kingPawnCorrHist[2][CORR_SIZE];")
open(S + "/search.h", "w").write(h)

c = open(S + "/search.cpp").read()
c = c.replace("#include \"eval.h\"", "#include \"eval.h\"\n#include \"zobrist.h\"", 1)
c = c.replace("std::memset(pawnCorrHist, 0, sizeof(pawnCorrHist));",
              "std::memset(pawnCorrHist, 0, sizeof(pawnCorrHist));\n    std::memset(kingPawnCorrHist, 0, sizeof(kingPawnCorrHist));", 1)
c = c.replace("""    Color us = pos.sideToMove;
    int corr = 0;
    corr += int(pawnCorrHist[us][pos.pawnHash & CORR_MASK]) * SearchParams::corrPawnW;""",
"""    Color us = pos.sideToMove;
    Key kpKey = pos.pawnHash
              ^ Zobrist::PIECE_KEYS[WHITE][KING][pos.kingSq(WHITE)]
              ^ Zobrist::PIECE_KEYS[BLACK][KING][pos.kingSq(BLACK)];
    int corr = 0;
    corr += int(pawnCorrHist[us][pos.pawnHash & CORR_MASK]) * SearchParams::corrPawnW;
    corr += int(kingPawnCorrHist[us][kpKey & CORR_MASK]) * SearchParams::corrKingPawnW;""", 1)
c = c.replace("int adj = std::clamp(corr / 16384, -260, 260);", "int adj = std::clamp(corr / 16384, -280, 280);", 1)
c = c.replace("""    upd(pawnCorrHist[us][pos.pawnHash & CORR_MASK]);""",
"""    Key kpKey = pos.pawnHash
              ^ Zobrist::PIECE_KEYS[WHITE][KING][pos.kingSq(WHITE)]
              ^ Zobrist::PIECE_KEYS[BLACK][KING][pos.kingSq(BLACK)];
    upd(pawnCorrHist[us][pos.pawnHash & CORR_MASK]);
    upd(kingPawnCorrHist[us][kpKey & CORR_MASK]);""", 1)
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
open(S + "/search.cpp", "w").write(c)
'

PATCH_POSTLMR='
c = open(S + "/search.cpp").read()
c = c.replace("bool doFullDepth = true;\n        int reDepth = newDepth;",
              "bool doFullDepth = true;\n        int reDepth = newDepth;\n        int appliedRed = 0;", 1)
c = c.replace("if (red > 0) {\n                ss->reduction = red;",
              "if (red > 0) {\n                appliedRed = red;\n                ss->reduction = red;", 1)
c = c.replace("""score = -negamax(pos, ss + 1, reDepth, -alpha - 1, -alpha, !cutNode);
                if (score > alpha && score < beta) {""",
"""score = -negamax(pos, ss + 1, reDepth, -alpha - 1, -alpha, !cutNode);
                if (quiet && appliedRed >= 2 && !stopped()) {
                    int b = std::min(12 * depth * depth, 800);
                    int sgn = (score <= alpha) ? -1 : ((score < beta) ? 1 : 0);
                    if (sgn != 0) {
                        if ((ss - 1)->move != MOVE_NONE && (ss - 1)->movedPiece != NO_PIECE)
                            updateHistory(contHist[(ss - 1)->movedPiece][moveTo((ss - 1)->move)][mover][to], sgn * b);
                        if ((ss - 2)->move != MOVE_NONE && (ss - 2)->movedPiece != NO_PIECE)
                            updateHistory(contHist[(ss - 2)->movedPiece][moveTo((ss - 2)->move)][mover][to], sgn * b);
                    }
                }
                if (score > alpha && score < beta) {""", 1)
open(S + "/search.cpp", "w").write(c)
'

PATCH_CH3='
c = open(S + "/search.cpp").read()
old1 = """                const int16_t (*ch2)[64] = ((ss - 2)->move != MOVE_NONE && (ss - 2)->movedPiece != NO_PIECE)
                    ? s.contHist[(ss - 2)->movedPiece][moveTo((ss - 2)->move)] : EMPTY_CONT_HIST;"""
new1 = old1 + """
                const int16_t (*ch3)[64] = ((ss - 3)->move != MOVE_NONE && (ss - 3)->movedPiece != NO_PIECE)
                    ? s.contHist[(ss - 3)->movedPiece][moveTo((ss - 3)->move)] : EMPTY_CONT_HIST;"""
c = c.replace(old1, new1, 1)
c = c.replace("+ int(ch2[p][to])\n                           + int(ch4[p][to]) / 2",
              "+ int(ch2[p][to])\n                           + int(ch3[p][to]) / 2\n                           + int(ch4[p][to]) / 2", 1)
old2 = """        if ((ss - 2)->move != MOVE_NONE && (ss - 2)->movedPiece != NO_PIECE)
            score += int(contHist[(ss - 2)->movedPiece][moveTo((ss - 2)->move)][p][to]);"""
new2 = old2 + """
        if ((ss - 3)->move != MOVE_NONE && (ss - 3)->movedPiece != NO_PIECE)
            score += int(contHist[(ss - 3)->movedPiece][moveTo((ss - 3)->move)][p][to]) / 2;"""
c = c.replace(old2, new2, 1)
old3 = """        if ((ss - 2)->move != MOVE_NONE && (ss - 2)->movedPiece != NO_PIECE)
            updateHistory(contHist[(ss - 2)->movedPiece][moveTo((ss - 2)->move)][p][to], bonus);"""
new3 = old3 + """
        if ((ss - 3)->move != MOVE_NONE && (ss - 3)->movedPiece != NO_PIECE)
            updateHistory(contHist[(ss - 3)->movedPiece][moveTo((ss - 3)->move)][p][to], (bonus * 2) / 3);"""
c = c.replace(old3, new3, 1)
open(S + "/search.cpp", "w").write(c)
'

PATCH_LPH='
h = open(S + "/search.h").read()
h = h.replace("int16_t mainHist[2][64][64][4];", "int16_t mainHist[2][64][64][4];\n    int16_t lowPlyHist[2][4][64][64];")
open(S + "/search.h", "w").write(h)
c = open(S + "/search.cpp").read()
c = c.replace("std::memset(mainHist, 0, sizeof(mainHist));",
              "std::memset(mainHist, 0, sizeof(mainHist));\n    std::memset(lowPlyHist, 0, sizeof(lowPlyHist));", 1)
c = c.replace("tt.newSearch();",
              "tt.newSearch();\n    std::memmove(lowPlyHist[0][0], lowPlyHist[0][2], sizeof(lowPlyHist[0][0]) * 2);\n    std::memset(lowPlyHist[0][2], 0, sizeof(lowPlyHist[0][0]) * 2);\n    std::memmove(lowPlyHist[1][0], lowPlyHist[1][2], sizeof(lowPlyHist[1][0]) * 2);\n    std::memset(lowPlyHist[1][2], 0, sizeof(lowPlyHist[1][0]) * 2);", 1)
c = c.replace("int sc = int(mh[from][to][thIdx])\n                           + int(ph[p][to])",
              "int sc = int(mh[from][to][thIdx])\n                           + (ss->ply < 4 ? int(s.lowPlyHist[us][ss->ply][from][to]) : 0)\n                           + int(ph[p][to])", 1)
c = c.replace("int score = int(mainHist[us][from][to][thIdx]);",
              "int score = int(mainHist[us][from][to][thIdx]) + (ss->ply < 4 ? int(lowPlyHist[us][ss->ply][from][to]) : 0);", 1)
c = c.replace("updateHistory(mainHist[us][from][to][thIdx], bonus);",
              "updateHistory(mainHist[us][from][to][thIdx], bonus);\n    if (ss->ply < 4) updateHistory(lowPlyHist[us][ss->ply][from][to], bonus);", 1)
open(S + "/search.cpp", "w").write(c)
'

run_cand "b1_kp_corr"  "import sys; S = sys.argv[1]; $PATCH_KP"
run_cand "b2_ordering" "import sys; S = sys.argv[1]; $PATCH_ORD"
run_cand "b3_postlmr"  "import sys; S = sys.argv[1]; $PATCH_POSTLMR"
run_cand "b4_ch3"      "import sys; S = sys.argv[1]; $PATCH_CH3"
run_cand "b5_lph_clean" "import sys; S = sys.argv[1]; $PATCH_LPH"
run_cand "b6_combo"    "import sys; S = sys.argv[1]; $PATCH_KP; $PATCH_ORD; $PATCH_POSTLMR; $PATCH_CH3"
