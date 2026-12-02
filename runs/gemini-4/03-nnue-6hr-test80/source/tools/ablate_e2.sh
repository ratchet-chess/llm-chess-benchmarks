#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WORK="$ROOT_DIR/source/tools/bin/e2_ablate"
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

# 0. Base (E2A_kp_mid)
run_cand "base_kp" ""

# 1. Low-Ply History lowPlyHist[4][64][64]
run_cand "c1_lph" '
import sys
S = sys.argv[1]
h = open(S + "/search.h").read()
assert "int16_t mainHist[2][64][64][4];" in h
h = h.replace("int16_t mainHist[2][64][64][4];", "int16_t mainHist[2][64][64][4];\n    int16_t lowPlyHist[4][64][64];")
open(S + "/search.h", "w").write(h)

c = open(S + "/search.cpp").read()
c = c.replace("std::memset(mainHist, 0, sizeof(mainHist));",
              "std::memset(mainHist, 0, sizeof(mainHist));\n    std::memset(lowPlyHist, 0, sizeof(lowPlyHist));")
old_mp = """                    int sc = int(mh[from][to][thIdx])
                           + int(ph[p][to])"""
new_mp = """                    int sc = int(mh[from][to][thIdx])
                           + (ss->ply < 4 ? 2 * int(s.lowPlyHist[ss->ply][from][to]) : 0)
                           + int(ph[p][to])"""
assert old_mp in c
c = c.replace(old_mp, new_mp, 1)

old_gh = "    int score = int(mainHist[us][from][to][thIdx]);"
new_gh = "    int score = int(mainHist[us][from][to][thIdx]) + (ss->ply < 4 ? 2 * int(lowPlyHist[ss->ply][from][to]) : 0);"
assert old_gh in c
c = c.replace(old_gh, new_gh, 1)

old_uh = "    updateHistory(mainHist[us][from][to][thIdx], bonus);"
new_uh = "    updateHistory(mainHist[us][from][to][thIdx], bonus);\n    if (ss->ply < 4) updateHistory(lowPlyHist[ss->ply][from][to], bonus);"
assert old_uh in c
c = c.replace(old_uh, new_uh, 1)
open(S + "/search.cpp", "w").write(c)
'

# 2. Linear fast-learning history bonus/malus
run_cand "c2_linhist" '
import sys
S = sys.argv[1]
c = open(S + "/search.cpp").read()
old1 = """                    int bonus = std::min(16 * bonusDepth * bonusDepth + 32 * bonusDepth, 2100);
                    int malus = std::min(14 * bonusDepth * bonusDepth + 28 * bonusDepth, 1800);"""
new1 = """                    int bonus = std::clamp(170 * bonusDepth - 110, 48, 2100);
                    int malus = std::clamp(150 * bonusDepth - 90, 40, 1800);"""
assert old1 in c
c = c.replace(old1, new1, 1)
old2 = "int bonus = std::min(16 * depth * depth + 32 * depth, 2100) / 2;"
new2 = "int bonus = std::clamp(170 * depth - 110, 48, 2100) / 2;"
assert old2 in c
c = c.replace(old2, new2, 1)
open(S + "/search.cpp", "w").write(c)
'

# 3. Prior-move fail-low full refutation bonus (contHist + capHist) + TT beta-cutoff capHist bonus
run_cand "c3_failref" '
import sys
S = sys.argv[1]
c = open(S + "/search.cpp").read()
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

old_fl = """        if (bound == BOUND_UPPER && depth >= 3 && ply >= 1 &&
            (ss - 1)->move != MOVE_NONE && !isTactical((ss - 1)->move) && (ss - 1)->movedPiece != NO_PIECE) {
            Move pm = (ss - 1)->move;
            Bitboard ourPawnAtt = Attacks::pawnAttacksBB(pos.sideToMove, pos.pieces(pos.sideToMove, PAWN));
            int pTh = (((ourPawnAtt & sqBB(moveFrom(pm))) ? 1 : 0) << 1) | ((ourPawnAtt & sqBB(moveTo(pm))) ? 1 : 0);
            updateHistory(mainHist[~pos.sideToMove][moveFrom(pm)][moveTo(pm)][pTh], std::min(16 * depth * depth, 600));
        }"""
new_fl = """        if (bound == BOUND_UPPER && depth >= 3 && ply >= 1 &&
            (ss - 1)->move != MOVE_NONE && !isTactical((ss - 1)->move) && (ss - 1)->movedPiece != NO_PIECE) {
            Move pm = (ss - 1)->move;
            Piece pp = (ss - 1)->movedPiece;
            int pto = moveTo(pm);
            int fBonus = std::min(16 * depth * depth, 600);
            Bitboard ourPawnAtt = Attacks::pawnAttacksBB(pos.sideToMove, pos.pieces(pos.sideToMove, PAWN));
            int pTh = (((ourPawnAtt & sqBB(moveFrom(pm))) ? 1 : 0) << 1) | ((ourPawnAtt & sqBB(pto)) ? 1 : 0);
            updateHistory(mainHist[~pos.sideToMove][moveFrom(pm)][pto][pTh], fBonus);
            if ((ss - 2)->move != MOVE_NONE && (ss - 2)->movedPiece != NO_PIECE)
                updateHistory(contHist[(ss - 2)->movedPiece][moveTo((ss - 2)->move)][pp][pto], fBonus);
            if ((ss - 3)->move != MOVE_NONE && (ss - 3)->movedPiece != NO_PIECE)
                updateHistory(contHist[(ss - 3)->movedPiece][moveTo((ss - 3)->move)][pp][pto], fBonus);
            if ((ss - 5)->move != MOVE_NONE && (ss - 5)->movedPiece != NO_PIECE)
                updateHistory(contHist[(ss - 5)->movedPiece][moveTo((ss - 5)->move)][pp][pto], fBonus / 2);
        }"""
assert old_fl in c
c = c.replace(old_fl, new_fl, 1)
open(S + "/search.cpp", "w").write(c)
'

# 4. Drop KILLER_2 + tighten MP_GOOD_CAP SEE margin (-ch/96) + QSearch evasion contHist[1]
run_cand "c4_nok2_see" '
import sys
S = sys.argv[1]
c = open(S + "/search.cpp").read()
assert "if (pos.see(m, -ch / 32))" in c
c = c.replace("if (pos.see(m, -ch / 32))", "if (pos.see(m, -ch / 96))", 1)
assert "stage = MP_KILLER_2;" in c
c = c.replace("stage = MP_KILLER_2;", "stage = MP_GEN_QUIET;", 1)
old_q = "                scores[i] = int(mainHist[pos.sideToMove][moveFrom(m)][moveTo(m)][0]);"
new_q = """                Piece mp = pos.board[moveFrom(m)];
                int ch1s = (mp != NO_PIECE && (ss - 1)->move != MOVE_NONE && (ss - 1)->movedPiece != NO_PIECE)
                         ? int(contHist[(ss - 1)->movedPiece][moveTo((ss - 1)->move)][mp][moveTo(m)]) : 0;
                scores[i] = int(mainHist[pos.sideToMove][moveFrom(m)][moveTo(m)][0]) + ch1s;"""
assert old_q in c
c = c.replace(old_q, new_q, 1)
open(S + "/search.cpp", "w").write(c)
'

# 5. Post-LMR contHist[1/2] adjustment after re-search on red >= 2
run_cand "c5_postlmr_ch" '
import sys
S = sys.argv[1]
c = open(S + "/search.cpp").read()
old_lmr = """        if (doFullDepth) {
            if (legalCount == 1) {
                score = -negamax(pos, ss + 1, newDepth, -beta, -alpha, pvNode ? false : !cutNode);
            } else {
                score = -negamax(pos, ss + 1, reDepth, -alpha - 1, -alpha, !cutNode);
                if (score > alpha && score < beta) {
                    score = -negamax(pos, ss + 1, newDepth, -beta, -alpha, false);
                }
            }
        }"""
new_lmr = """        int appliedRed = 0;
        if (doFullDepth) {
            if (legalCount == 1) {
                score = -negamax(pos, ss + 1, newDepth, -beta, -alpha, pvNode ? false : !cutNode);
            } else {
                score = -negamax(pos, ss + 1, reDepth, -alpha - 1, -alpha, !cutNode);
                if (quiet && score <= alpha && reDepth < depth && !stopped()) {
                    int b = std::min(12 * depth * depth, 900);
                    if ((ss - 1)->move != MOVE_NONE && (ss - 1)->movedPiece != NO_PIECE)
                        updateHistory(contHist[(ss - 1)->movedPiece][moveTo((ss - 1)->move)][mover][to], -b);
                    if ((ss - 2)->move != MOVE_NONE && (ss - 2)->movedPiece != NO_PIECE)
                        updateHistory(contHist[(ss - 2)->movedPiece][moveTo((ss - 2)->move)][mover][to], -b);
                } else if (quiet && score > alpha && score < beta && !stopped()) {
                    int b = std::min(12 * depth * depth, 900);
                    if ((ss - 1)->move != MOVE_NONE && (ss - 1)->movedPiece != NO_PIECE)
                        updateHistory(contHist[(ss - 1)->movedPiece][moveTo((ss - 1)->move)][mover][to], b);
                    if ((ss - 2)->move != MOVE_NONE && (ss - 2)->movedPiece != NO_PIECE)
                        updateHistory(contHist[(ss - 2)->movedPiece][moveTo((ss - 2)->move)][mover][to], b);
                }
                if (score > alpha && score < beta) {
                    score = -negamax(pos, ss + 1, newDepth, -beta, -alpha, false);
                }
            }
        }
        (void)appliedRed;"""
assert old_lmr in c
c = c.replace(old_lmr, new_lmr, 1)
open(S + "/search.cpp", "w").write(c)
'

# 6. Add contHist[3]
run_cand "c6_ch3" '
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

# 7. History + improving adjusted lmrDepth in FP/HLP/SEE
run_cand "c7_lmrd_hist" '
import sys
S = sys.argv[1]
c = open(S + "/search.cpp").read()
old = "        int lmrDepth = std::max(0, depth - baseLmr);"
new = "        int lmrDepth = std::max(0, depth - baseLmr - (!improving ? 1 : 0) + std::clamp(histScore / 8192, -2, 2));"
assert old in c
c = c.replace(old, new, 1)
open(S + "/search.cpp", "w").write(c)
'

# 8. LMR v2 (capture LMR 2/3 + !improving; quiet ttPV failing-low +512; quiet cut+!impr +256)
run_cand "c8_lmr_v2" '
import sys
S = sys.argv[1]
c = open(S + "/search.cpp").read()
old = """                if (ss->ttPV) r -= 1024;
                if (pvNode)   r -= 512;
                if (!improving) r += 768;
                if (cutNode)    r += 1024;"""
new = """                if (ss->ttPV) {
                    r -= 1024;
                    if (ttHit && ttScore <= alpha) r += 512;
                }
                if (pvNode)   r -= 512;
                if (!improving) r += 768;
                if (cutNode)    r += 1024 + (!improving ? 256 : 0);"""
assert old in c
c = c.replace(old, new, 1)
old2 = """            } else {
                r = r / 2;
                if (ss->ttPV) r -= 768;
                if (cutNode)  r += 512;"""
new2 = """            } else {
                r = (r * 2) / 3;
                if (ss->ttPV) r -= 768;
                if (!improving) r += 512;
                if (cutNode)  r += 512;"""
assert old2 in c
c = c.replace(old2, new2, 1)
open(S + "/search.cpp", "w").write(c)
'

# 9. SE depth>=6 (doubleExt<8) + ProbCut ttMove-first + RFP corrplexity safety
run_cand "c9_se6_pc" '
import sys
S = sys.argv[1]
c = open(S + "/search.cpp").read()
assert "if (!rootNode && depth >= 7 && m == ttMove" in c
c = c.replace("if (!rootNode && depth >= 7 && m == ttMove", "if (!rootNode && depth >= 6 && m == ttMove", 1)
c = c.replace("ss->doubleExtensions < 6", "ss->doubleExtensions < 8", 1)
old_rfp = """            int rfpMargin = SearchParams::rfpMult * depth
                          - (improving ? SearchParams::rfpImpr : 0)
                          - (oppWorsening ? SearchParams::rfpOpp : 0);"""
new_rfp = """            int corrpx = (rawEval != SCORE_NONE) ? std::abs(ss->staticEval - rawEval) : 0;
            int rfpMargin = SearchParams::rfpMult * depth
                          - (improving ? SearchParams::rfpImpr : 0)
                          - (oppWorsening ? SearchParams::rfpOpp : 0)
                          + corrpx / 6;"""
assert old_rfp in c
c = c.replace(old_rfp, new_rfp, 1)
open(S + "/search.cpp", "w").write(c)
'

# 10. Sharper IIR (depth>=3 !pvNode ttMove==NONE, or cutNode && ttDepth+3<depth)
run_cand "c10_iir3" '
import sys
S = sys.argv[1]
c = open(S + "/search.cpp").read()
old = """    if (depth >= 4 && ss->excluded == MOVE_NONE &&
        (ttMove == MOVE_NONE || (cutNode && ttDepth + 4 < depth))) {"""
new = """    if (ss->excluded == MOVE_NONE &&
        ((ttMove == MOVE_NONE && depth >= (pvNode ? 4 : 3)) ||
         (cutNode && depth >= 4 && ttDepth + 3 < depth))) {"""
assert old in c
c = c.replace(old, new, 1)
open(S + "/search.cpp", "w").write(c)
'
