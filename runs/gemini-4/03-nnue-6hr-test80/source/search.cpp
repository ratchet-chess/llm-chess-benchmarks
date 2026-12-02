#include "search.h"
#include "movegen.h"
#include "eval.h"
#ifdef SEARCH_PROFILE
#include "tools/search_profile_data.h"
#endif
#include <cmath>
#include <cstring>
#include <iostream>
#include <sstream>
#include <thread>
#include <algorithm>

namespace {

constexpr int MVV_VALUE[7] = {100, 320, 330, 500, 950, 10000, 0};
alignas(64) constexpr int16_t EMPTY_CONT_HIST[12][64] = {};

inline Move pickBestMove(Move* moves, int* scores, int count, int startIdx) {
    int bestIdx = startIdx;
    int bestScore = scores[startIdx];
    for (int i = startIdx + 1; i < count; ++i) {
        if (scores[i] > bestScore) {
            bestScore = scores[i];
            bestIdx = i;
        }
    }
    if (bestIdx != startIdx) {
        std::swap(moves[startIdx], moves[bestIdx]);
        std::swap(scores[startIdx], scores[bestIdx]);
    }
    return moves[startIdx];
}

} // namespace

struct Searcher::MovePicker {
    enum Stage : int {
        MP_TT = 0,
        MP_GEN_CAP,
        MP_GOOD_CAP,
        MP_KILLER_1,
        MP_COUNTER,
        MP_KILLER_2,
        MP_GEN_QUIET,
        MP_QUIET,
        MP_BAD_CAP,
        MP_DONE
    };

    const Searcher& s;
    const Position& pos;
    const Stack* ss;
    Move ttMove;
    Move killer1;
    Move killer2;
    Move counterMove;
    Move excluded;

    int stage = MP_TT;
    MoveList list;
    int scores[MAX_MOVES];
    int capCount = 0;
    int capIdx = 0;
    int badCapCount = 0;
    int badCapIdx = 0;
    int quietIdx = 0;

    int lastQuietHist = 0;
    bool hasLastQuietHist = false;
    bool skipQuiets = false;
#ifdef SEARCH_PROFILE
    int lastStage = 0; // 0=TT, 1=GOOD_CAP, 2=KILLER1, 3=KILLER2, 4=COUNTER, 5=QUIET, 6=BAD_CAP
#endif

    MovePicker(const Searcher& sr, const Position& p, const Stack* st, Move ttM, Move cm)
        : s(sr), pos(p), ss(st), ttMove(ttM),
          killer1(st->killers[0]), killer2(st->killers[1]),
          counterMove(cm), excluded(st->excluded) {
        if (ttMove == MOVE_NONE || ttMove == excluded || !pos.isPseudoLegal(ttMove)) {
            stage = MP_GEN_CAP;
        }
    }

    inline Move next() {
        hasLastQuietHist = false;
        switch (stage) {
            case MP_TT:
                stage = MP_GEN_CAP;
#ifdef SEARCH_PROFILE
                lastStage = 0;
#endif
                return ttMove;

            case MP_GEN_CAP:
                list.count = 0;
                MoveGen::generateCaptures(pos, list);
                capCount = list.count;
                for (int i = 0; i < capCount; ++i) {
                    scores[i] = s.scoreCapture(pos, list.moves[i]);
                }
                capIdx = 0;
                stage = MP_GOOD_CAP;
                [[fallthrough]];

            case MP_GOOD_CAP:
                while (capIdx < capCount) {
                    Move m = pickBestMove(list.moves, scores, capCount, capIdx);
                    capIdx++;
                    if (m == ttMove || m == excluded) continue;
                    Piece mover = pos.board[moveFrom(m)];
                    PieceType cap = isEnPassant(m) ? PAWN : (pos.board[moveTo(m)] != NO_PIECE ? pieceType(pos.board[moveTo(m)]) : PAWN);
                    int ch = (mover != NO_PIECE && cap < 6) ? int(s.capHist[mover][moveTo(m)][cap]) : 0;
                    if (pos.see(m, -ch / 32)) {
#ifdef SEARCH_PROFILE
                        lastStage = 1;
#endif
                        return m;
                    }
                    list.moves[badCapCount++] = m;
                }
                stage = MP_KILLER_1;
                [[fallthrough]];

            case MP_KILLER_1:
                stage = MP_COUNTER;
                if (!skipQuiets && killer1 != MOVE_NONE && killer1 != ttMove && killer1 != excluded &&
                    !isTactical(killer1) && pos.isPseudoLegal(killer1)) {
#ifdef SEARCH_PROFILE
                    lastStage = 2;
#endif
                    return killer1;
                }
                [[fallthrough]];

            case MP_COUNTER:
                stage = MP_KILLER_2;
                if (!skipQuiets && counterMove != MOVE_NONE && counterMove != ttMove &&
                    counterMove != killer1 && counterMove != excluded &&
                    !isTactical(counterMove) && pos.isPseudoLegal(counterMove)) {
#ifdef SEARCH_PROFILE
                    lastStage = 4;
#endif
                    return counterMove;
                }
                [[fallthrough]];

            case MP_KILLER_2:
                stage = MP_GEN_QUIET;
                if (!skipQuiets && killer2 != MOVE_NONE && killer2 != ttMove && killer2 != killer1 &&
                    killer2 != counterMove && killer2 != excluded &&
                    !isTactical(killer2) && pos.isPseudoLegal(killer2)) {
#ifdef SEARCH_PROFILE
                    lastStage = 3;
#endif
                    return killer2;
                }
                [[fallthrough]];

            case MP_GEN_QUIET: {
                if (skipQuiets) {
                    stage = MP_BAD_CAP;
                    goto do_bad_cap;
                }
                list.count = badCapCount;
                MoveGen::generateQuiets(pos, list);
                quietIdx = badCapCount;

                Color us = pos.sideToMove;
                Color them = ~us;
                Bitboard enemyPawnAtt = Attacks::pawnAttacksBB(them, pos.pieces(them, PAWN));
                const auto& mh = s.mainHist[us];
                const auto& ph = s.pawnHist[pos.pawnHash & PAWN_HIST_MASK];
                const int16_t (*ch1)[64] = ((ss - 1)->move != MOVE_NONE && (ss - 1)->movedPiece != NO_PIECE)
                    ? s.contHist[(ss - 1)->movedPiece][moveTo((ss - 1)->move)] : EMPTY_CONT_HIST;
                const int16_t (*ch2)[64] = ((ss - 2)->move != MOVE_NONE && (ss - 2)->movedPiece != NO_PIECE)
                    ? s.contHist[(ss - 2)->movedPiece][moveTo((ss - 2)->move)] : EMPTY_CONT_HIST;
                const int16_t (*ch4)[64] = ((ss - 4)->move != MOVE_NONE && (ss - 4)->movedPiece != NO_PIECE)
                    ? s.contHist[(ss - 4)->movedPiece][moveTo((ss - 4)->move)] : EMPTY_CONT_HIST;
                const int16_t (*ch6)[64] = ((ss - 6)->move != MOVE_NONE && (ss - 6)->movedPiece != NO_PIECE)
                    ? s.contHist[(ss - 6)->movedPiece][moveTo((ss - 6)->move)] : EMPTY_CONT_HIST;

                for (int i = badCapCount; i < list.count; ++i) {
                    Move m = list.moves[i];
                    int from = moveFrom(m);
                    int to = moveTo(m);
                    Piece p = pos.board[from];
                    int fromAtt = (enemyPawnAtt & sqBB(from)) ? 1 : 0;
                    int toAtt   = (enemyPawnAtt & sqBB(to)) ? 1 : 0;
                    int thIdx = (fromAtt << 1) | toAtt;
                    int sc = int(mh[from][to][thIdx])
                           + int(ph[p][to])
                           + int(ch1[p][to])
                           + int(ch2[p][to])
                           + int(ch4[p][to]) / 2
                           + int(ch6[p][to]) / 3;
                    PieceType pt = pieceType(p);
                    if (pt >= KNIGHT && pt <= QUEEN) {
                        if (fromAtt && !toAtt) sc += 1600;
                        else if (!fromAtt && toAtt) sc -= 1200;
                    }
                    scores[i] = sc;
                }
                stage = MP_QUIET;
                [[fallthrough]];
            }

            case MP_QUIET:
                if (!skipQuiets) {
                    while (quietIdx < list.count) {
                        Move m = pickBestMove(list.moves, scores, list.count, quietIdx);
                        int sc = scores[quietIdx];
                        quietIdx++;
                        if (m == ttMove || m == killer1 || m == killer2 || m == counterMove || m == excluded)
                            continue;
                        lastQuietHist = sc;
                        hasLastQuietHist = true;
#ifdef SEARCH_PROFILE
                        lastStage = 5;
#endif
                        return m;
                    }
                }
                stage = MP_BAD_CAP;
                [[fallthrough]];

            case MP_BAD_CAP:
            do_bad_cap:
                if (badCapIdx < badCapCount) {
#ifdef SEARCH_PROFILE
                    lastStage = 6;
#endif
                    return list.moves[badCapIdx++];
                }
                stage = MP_DONE;
                [[fallthrough]];

            default:
                return MOVE_NONE;
        }
    }
};

Searcher::Searcher() {
    initLmr();
    clearHistory();
}

void Searcher::initLmr() {
    double base = double(SearchParams::lmrBase) / 1000.0;
    double div  = std::max(0.5, double(SearchParams::lmrDiv) / 1000.0);
    for (int d = 0; d < MAX_PLY; ++d) {
        for (int m = 0; m < 64; ++m) {
            if (d == 0 || m == 0) {
                lmrTable[d][m] = 0;
            } else {
                lmrTable[d][m] = int(1024.0 * (base + std::log(double(d)) * std::log(double(m)) / div));
            }
        }
    }
}

void Searcher::clearHistory() {
    std::memset(mainHist, 0, sizeof(mainHist));
    std::memset(capHist, 0, sizeof(capHist));
    std::memset(counterMoves, 0, sizeof(counterMoves));
    std::memset(contHist, 0, sizeof(contHist));
    std::memset(pawnHist, 0, sizeof(pawnHist));
    std::memset(pawnCorrHist, 0, sizeof(pawnCorrHist));
    std::memset(nonPawnCorrHist, 0, sizeof(nonPawnCorrHist));
    std::memset(minorCorrHist, 0, sizeof(minorCorrHist));
    std::memset(majorCorrHist, 0, sizeof(majorCorrHist));
    std::memset(cont1CorrHist, 0, sizeof(cont1CorrHist));
    std::memset(contPairCorrHist, 0, sizeof(contPairCorrHist));
    prevMoveScore = SCORE_NONE;
    Eval::clearPawnTable();
    nnue.finnyReady = false;
}

int64_t Searcher::elapsedMs() const {
    auto now = std::chrono::steady_clock::now();
    return std::chrono::duration_cast<std::chrono::milliseconds>(now - startTime).count();
}

inline void Searcher::checkLimits() {
    if (nodeLimit && nodes >= nodeLimit) {
        stopFlag.store(true, std::memory_order_release);
        return;
    }
    if (checkTime && (nodes & 1023) == 0) {
        if (elapsedMs() >= hardLimitMs) {
            stopFlag.store(true, std::memory_order_release);
        }
    }
}

inline int Searcher::correctEval(const Position& pos, const Stack* ss, int rawEval) const {
    Color us = pos.sideToMove;
    int corr = 0;
    corr += int(pawnCorrHist[us][pos.pawnHash & CORR_MASK]) * SearchParams::corrPawnW;
    corr += int(nonPawnCorrHist[us][us][pos.nonPawnHash[us] & CORR_MASK]) * SearchParams::corrOwnNpW;
    corr += int(nonPawnCorrHist[us][~us][pos.nonPawnHash[~us] & CORR_MASK]) * SearchParams::corrEnemyNpW;
    corr += int(minorCorrHist[us][pos.minorHash & CORR_MASK]) * SearchParams::corrMinorW;
    corr += int(majorCorrHist[us][pos.majorHash & CORR_MASK]) * SearchParams::corrMajorW;
    if ((ss - 1)->move != MOVE_NONE && (ss - 1)->movedPiece != NO_PIECE) {
        corr += int(cont1CorrHist[(ss - 1)->movedPiece][moveTo((ss - 1)->move)]) * SearchParams::corrCont1W;
        if ((ss - 2)->move != MOVE_NONE && (ss - 2)->movedPiece != NO_PIECE) {
            corr += int(contPairCorrHist[us][pieceType((ss - 2)->movedPiece)][moveTo((ss - 2)->move)]
                                            [pieceType((ss - 1)->movedPiece)][moveTo((ss - 1)->move)])
                  * SearchParams::corrContPairW;
        }
    }
    int adj = std::clamp(corr / 16384, -260, 260);
    return std::clamp(rawEval + adj, -SCORE_TB_WIN + 1, SCORE_TB_WIN - 1);
}

inline void Searcher::updateCorrHist(const Position& pos, const Stack* ss, int depth, int diff) {
    Color us = pos.sideToMove;
    int bonus = std::clamp(diff * std::min(depth + 1, 16), -CORR_MAX / 8, CORR_MAX / 8);

    auto upd = [&](int16_t& entry) {
        int val = int(entry) + bonus - (int(entry) * std::abs(bonus)) / CORR_MAX;
        entry = int16_t(std::clamp(val, -CORR_MAX, CORR_MAX));
    };

    upd(pawnCorrHist[us][pos.pawnHash & CORR_MASK]);
    upd(nonPawnCorrHist[us][us][pos.nonPawnHash[us] & CORR_MASK]);
    upd(nonPawnCorrHist[us][~us][pos.nonPawnHash[~us] & CORR_MASK]);
    upd(minorCorrHist[us][pos.minorHash & CORR_MASK]);
    upd(majorCorrHist[us][pos.majorHash & CORR_MASK]);
    if ((ss - 1)->move != MOVE_NONE && (ss - 1)->movedPiece != NO_PIECE) {
        upd(cont1CorrHist[(ss - 1)->movedPiece][moveTo((ss - 1)->move)]);
        if ((ss - 2)->move != MOVE_NONE && (ss - 2)->movedPiece != NO_PIECE) {
            upd(contPairCorrHist[us][pieceType((ss - 2)->movedPiece)][moveTo((ss - 2)->move)]
                                    [pieceType((ss - 1)->movedPiece)][moveTo((ss - 1)->move)]);
        }
    }
}

inline void Searcher::updateHistory(int16_t& entry, int bonus) {
    int clamped = std::clamp(bonus, -MAX_HIST, MAX_HIST);
    entry = int16_t(entry + clamped - (int(entry) * std::abs(clamped)) / MAX_HIST);
}

inline int Searcher::getQuietHistory(const Position& pos, const Stack* ss, Move m) const {
    Color us = pos.sideToMove;
    Color them = ~us;
    int from = moveFrom(m);
    int to = moveTo(m);
    Piece p = pos.board[from];
    Bitboard enemyPawnAtt = Attacks::pawnAttacksBB(them, pos.pieces(them, PAWN));
    int thIdx = (((enemyPawnAtt & sqBB(from)) ? 1 : 0) << 1) | ((enemyPawnAtt & sqBB(to)) ? 1 : 0);
    int score = int(mainHist[us][from][to][thIdx]);
    if (p != NO_PIECE) {
        score += int(pawnHist[pos.pawnHash & PAWN_HIST_MASK][p][to]);
        if ((ss - 1)->move != MOVE_NONE && (ss - 1)->movedPiece != NO_PIECE)
            score += int(contHist[(ss - 1)->movedPiece][moveTo((ss - 1)->move)][p][to]);
        if ((ss - 2)->move != MOVE_NONE && (ss - 2)->movedPiece != NO_PIECE)
            score += int(contHist[(ss - 2)->movedPiece][moveTo((ss - 2)->move)][p][to]);
        if ((ss - 4)->move != MOVE_NONE && (ss - 4)->movedPiece != NO_PIECE)
            score += int(contHist[(ss - 4)->movedPiece][moveTo((ss - 4)->move)][p][to]) / 2;
        if ((ss - 6)->move != MOVE_NONE && (ss - 6)->movedPiece != NO_PIECE)
            score += int(contHist[(ss - 6)->movedPiece][moveTo((ss - 6)->move)][p][to]) / 3;
    }
    return score;
}

inline void Searcher::updateQuietHistories(const Position& pos, const Stack* ss, Move m, int bonus, Bitboard enemyPawnAtt) {
    Color us = pos.sideToMove;
    int from = moveFrom(m);
    int to = moveTo(m);
    Piece p = pos.board[from];
    int thIdx = (((enemyPawnAtt & sqBB(from)) ? 1 : 0) << 1) | ((enemyPawnAtt & sqBB(to)) ? 1 : 0);
    updateHistory(mainHist[us][from][to][thIdx], bonus);
    if (p != NO_PIECE) {
        updateHistory(pawnHist[pos.pawnHash & PAWN_HIST_MASK][p][to], bonus);
        if ((ss - 1)->move != MOVE_NONE && (ss - 1)->movedPiece != NO_PIECE)
            updateHistory(contHist[(ss - 1)->movedPiece][moveTo((ss - 1)->move)][p][to], bonus);
        if ((ss - 2)->move != MOVE_NONE && (ss - 2)->movedPiece != NO_PIECE)
            updateHistory(contHist[(ss - 2)->movedPiece][moveTo((ss - 2)->move)][p][to], bonus);
        if ((ss - 4)->move != MOVE_NONE && (ss - 4)->movedPiece != NO_PIECE)
            updateHistory(contHist[(ss - 4)->movedPiece][moveTo((ss - 4)->move)][p][to], bonus);
        if ((ss - 6)->move != MOVE_NONE && (ss - 6)->movedPiece != NO_PIECE)
            updateHistory(contHist[(ss - 6)->movedPiece][moveTo((ss - 6)->move)][p][to], (bonus * 2) / 3);
    }
}

inline int Searcher::scoreCapture(const Position& pos, Move m) const {
    int to = moveTo(m);
    Piece mover = pos.board[moveFrom(m)];
    PieceType cap = isEnPassant(m) ? PAWN : (pos.board[to] != NO_PIECE ? pieceType(pos.board[to]) : PAWN);
    int mvv = (pos.board[to] != NO_PIECE || isEnPassant(m)) ? MVV_VALUE[cap] * 8 : 0;
    int promo = isPromotion(m) ? MVV_VALUE[promoPiece(m)] * 8 : 0;
    int ch = (mover != NO_PIECE && cap < 6) ? int(capHist[mover][to][cap]) : 0;
    return mvv + promo + ch;
}

inline void Searcher::updateCapHistory(const Position& pos, Move m, int bonus) {
    Piece p = pos.board[moveFrom(m)];
    int to = moveTo(m);
    PieceType cap = isEnPassant(m) ? PAWN : (pos.board[to] != NO_PIECE ? pieceType(pos.board[to]) : PAWN);
    if (p != NO_PIECE && cap < 6) {
        updateHistory(capHist[p][to][cap], bonus);
    }
}

int Searcher::qsearch(Position& pos, Stack* ss, int alpha, int beta) {
    int ply = ss->ply;
    pvLength[ply] = ply;
    if (ply > selDepth) selDepth = ply;
    nodes++;
#ifdef SEARCH_PROFILE
    g_searchProf.qNodes++;
#endif
    checkLimits();
    if (stopped()) return 0;

    if (ply >= MAX_PLY - 1) return nnue.evaluate(pos, ss->acc);
    if (pos.isDraw(ply)) return SCORE_DRAW;

    bool inCheck = pos.inCheck();
    bool pvNode = (beta - alpha > 1);

    TTEntry tte{};
    bool ttHit = tt.probe(pos.hash, tte);
#ifdef SEARCH_PROFILE
    g_searchProf.ttProbes++;
    if (ttHit) g_searchProf.ttHits++;
#endif
    Move ttMove = ttHit ? Move(tte.move) : MOVE_NONE;
    int ttScore = ttHit ? TranspositionTable::scoreFromTT(tte.score, ply) : SCORE_NONE;

    if (!pvNode && ttHit && pos.halfmove < 90) {
        Bound b = tte.bound();
        if (b == BOUND_EXACT ||
            (b == BOUND_LOWER && ttScore >= beta) ||
            (b == BOUND_UPPER && ttScore <= alpha)) {
#ifdef SEARCH_PROFILE
            g_searchProf.ttCutoffs++;
#endif
            return ttScore;
        }
    }

    int standPat = -SCORE_INFINITE;
    int rawEval = SCORE_NONE;
    if (!inCheck) {
        if (ttHit && tte.eval != SCORE_NONE) {
            rawEval = int(tte.eval);
#ifdef SEARCH_PROFILE
            g_searchProf.ttEvalHits++;
#endif
        } else {
            // Ultra-fast 2ns Lazy Stand-Pat / No-Hope cutoff when incremental Material+PSQT is far outside window
            if (!pvNode && Position::psqtInited && pos.phase >= 4 && pos.halfmove <= 20) {
                Color us = pos.sideToMove;
                Color them = ~us;
                int lazy = pos.fastEval();
                if (lazy >= beta + 460 && moreThanOne(pos.pieces(us, PAWN))) {
#ifdef SEARCH_PROFILE
                    g_searchProf.lazyQCut++;
#endif
                    return lazy - 460;
                }
                if (lazy <= alpha - 460 && moreThanOne(pos.pieces(them, PAWN))) {
                    Bitboard promoPawns = pos.pieces(us, PAWN) & (us == WHITE ? RANK_7 : RANK_2);
                    if (!promoPawns) {
                        int maxGain = pos.pieces(them, QUEEN) ? 950
                                    : pos.pieces(them, ROOK)  ? 500
                                    : pos.pieces(them, KNIGHT, BISHOP) ? 330 : 100;
                        if (lazy + 460 + maxGain + SearchParams::qDeltaMargin < alpha) {
#ifdef SEARCH_PROFILE
                            g_searchProf.lazyQCut++;
#endif
                            return lazy + 460;
                        }
                    }
                }
            }
            rawEval = nnue.evaluate(pos, ss->acc);
        }
        standPat = correctEval(pos, ss, rawEval);
        if (ttHit && ttScore != SCORE_NONE) {
            Bound b = tte.bound();
            if ((b == BOUND_EXACT) ||
                (b == BOUND_LOWER && ttScore > standPat) ||
                (b == BOUND_UPPER && ttScore < standPat)) {
                standPat = ttScore;
            }
        }
        if (standPat >= beta) return standPat;
        if (standPat > alpha) alpha = standPat;
    }

    return qsearchLoop(pos, ss, alpha, beta, inCheck, pvNode, standPat, rawEval, ttMove);
}

[[gnu::noinline]] int Searcher::qsearchLoop(Position& pos, Stack* ss, int alpha, int beta,
                                            bool inCheck, bool pvNode, int standPat, int rawEval, Move ttMove) {
    int ply = ss->ply;
    MoveList list;
    if (inCheck) {
        MoveGen::generateAll(pos, list);
    } else {
        MoveGen::generateCaptures(pos, list);
    }

    int scores[MAX_MOVES];
    if (list.count > 1) {
        for (int i = 0; i < list.count; ++i) {
            Move m = list.moves[i];
            if (m == ttMove) {
                scores[i] = 20000000;
            } else if (isCapture(m) || isPromotion(m)) {
                scores[i] = 1000000 + scoreCapture(pos, m);
            } else {
                scores[i] = int(mainHist[pos.sideToMove][moveFrom(m)][moveTo(m)][0]);
            }
        }
    } else if (list.count == 1) {
        scores[0] = 0;
    }

    int bestScore = inCheck ? -SCORE_INFINITE : standPat;
    Move bestMove = MOVE_NONE;
    int origAlpha = alpha;
    int legalCount = 0;

    UndoInfo u;
    for (int i = 0; i < list.count; ++i) {
        Move m = (list.count > 1) ? pickBestMove(list.moves, scores, list.count, i) : list.moves[0];

        if (!inCheck) {
            PieceType cap = isEnPassant(m) ? PAWN : (pos.board[moveTo(m)] != NO_PIECE ? pieceType(pos.board[moveTo(m)]) : NO_PIECE_TYPE);
            int delta = (cap != NO_PIECE_TYPE ? MVV_VALUE[cap] : 0) + (isPromotion(m) ? 850 : 0) + SearchParams::qDeltaMargin;
            if (standPat + delta < alpha && !isPromotion(m)) continue;

            if (!pos.see(m, 0)) continue;
            if (!pos.isLegal(m)) continue;
            legalCount++;
        } else {
            if (!pos.isLegal(m)) continue;
            legalCount++;
            if (bestScore > -SCORE_MATE_IN_MAX_PLY && !isTactical(m) && legalCount >= 3 && !pos.see(m, 0)) {
                continue;
            }
        }

        tt.prefetch(pos.keyAfter(m));
        ss->move = m;
        ss->movedPiece = pos.board[moveFrom(m)];
        (ss + 1)->acc = ss->acc + 1;
        NNUE::recordDirtyMove(pos, m, (ss + 1)->acc);
        pos.makeMove(m, u);
        int score = -qsearch(pos, ss + 1, -beta, -alpha);
        pos.unmakeMove(m, u);

        if (stopped()) return 0;

        if (score > bestScore) {
            bestScore = score;
            if (score > alpha) {
                bestMove = m;
                alpha = score;
                if (alpha >= beta) break;
            }
        }
    }

    if (inCheck && legalCount == 0) {
        return matedIn(ply);
    }

    Bound bound = (bestScore >= beta) ? BOUND_LOWER : (bestScore > origAlpha ? BOUND_EXACT : BOUND_UPPER);
    tt.store(pos.hash, bestMove, TranspositionTable::scoreToTT(bestScore, ply),
             rawEval, 0, bound, pvNode);
    return bestScore;
}

[[gnu::noinline]] int Searcher::doProbCut(Position& pos, Stack* ss, int depth, int pcBeta,
                                          int rawEval, bool cutNode) {
    int ply = ss->ply;
    int pcDepth = depth - 4;
    MoveList pcCaps;
    MoveGen::generateCaptures(pos, pcCaps);
    int pcScores[MAX_MOVES];
    for (int i = 0; i < pcCaps.count; ++i) {
        pcScores[i] = scoreCapture(pos, pcCaps.moves[i]);
    }
    UndoInfo u;
    for (int i = 0; i < pcCaps.count; ++i) {
        Move m = pickBestMove(pcCaps.moves, pcScores, pcCaps.count, i);
        if (!pos.isLegal(m)) continue;
        if (!pos.see(m, pcBeta - ss->staticEval)) continue;

        tt.prefetch(pos.keyAfter(m));
        ss->move = m;
        ss->movedPiece = pos.board[moveFrom(m)];
        (ss + 1)->acc = ss->acc + 1;
        NNUE::recordDirtyMove(pos, m, (ss + 1)->acc);
        pos.makeMove(m, u);
        int score = -qsearch(pos, ss + 1, -pcBeta, -pcBeta + 1);
        if (score >= pcBeta && !stopped()) {
            score = -negamax(pos, ss + 1, pcDepth, -pcBeta, -pcBeta + 1, !cutNode);
        }
        pos.unmakeMove(m, u);

        if (stopped()) return SCORE_NONE;
        if (score >= pcBeta) {
            tt.store(pos.hash, m, TranspositionTable::scoreToTT(score, ply),
                     rawEval, pcDepth + 1, BOUND_LOWER, ss->ttPV);
            return score;
        }
    }
    return SCORE_NONE;
}

int Searcher::negamax(Position& pos, Stack* ss, int depth, int alpha, int beta, bool cutNode) {
    int ply = ss->ply;
    pvLength[ply] = ply;
    if (ply > selDepth) selDepth = ply;

    bool rootNode = (ply == 0);
    bool pvNode = (beta - alpha > 1);
    bool inCheck = pos.inCheck();

    if (!rootNode) {
        if (pos.isDraw(ply)) return SCORE_DRAW;
        if (ply >= MAX_PLY - 1) return inCheck ? 0 : correctEval(pos, ss, nnue.evaluate(pos, ss->acc));

        alpha = std::max(alpha, matedIn(ply));
        beta  = std::min(beta, mateIn(ply + 1));
        if (alpha >= beta) return alpha;
    }

    if (depth <= 0) {
        return qsearch(pos, ss, alpha, beta);
    }

    nodes++;
#ifdef SEARCH_PROFILE
    g_searchProf.mainNodes++;
#endif
    checkLimits();
    if (stopped()) return 0;

    (ss + 1)->killers[0] = MOVE_NONE;
    (ss + 1)->killers[1] = MOVE_NONE;
    (ss + 1)->doubleExtensions = ss->doubleExtensions;
    ss->reduction = 0;

    // TT Probe
    TTEntry tte{};
    bool ttHit = (ss->excluded == MOVE_NONE) && tt.probe(pos.hash, tte);
#ifdef SEARCH_PROFILE
    if (ss->excluded == MOVE_NONE) {
        g_searchProf.ttProbes++;
        if (ttHit) g_searchProf.ttHits++;
    }
#endif
    Move ttMove = ttHit ? Move(tte.move) : MOVE_NONE;
    int ttScore = ttHit ? TranspositionTable::scoreFromTT(tte.score, ply) : SCORE_NONE;
    int ttDepth = ttHit ? int(tte.depth) : 0;
    Bound ttBound = ttHit ? tte.bound() : BOUND_NONE;
    ss->ttPV = pvNode || (ttHit && tte.ttPV());
    bool ttCapture = (ttMove != MOVE_NONE && isTactical(ttMove));

    if (!pvNode && ttHit && ttDepth >= depth && ttScore != SCORE_NONE && pos.halfmove < 90) {
        if (ttBound == BOUND_EXACT ||
            (ttBound == BOUND_LOWER && ttScore >= beta) ||
            (ttBound == BOUND_UPPER && ttScore <= alpha)) {
            if (ttBound == BOUND_LOWER && ttScore >= beta && depth >= 3 &&
                ttMove != MOVE_NONE && !isTactical(ttMove) && pos.isPseudoLegal(ttMove)) {
                int bonus = std::min(16 * depth * depth + 32 * depth, 2100) / 2;
                Color them = ~pos.sideToMove;
                Bitboard enemyPawnAtt = Attacks::pawnAttacksBB(them, pos.pieces(them, PAWN));
                updateQuietHistories(pos, ss, ttMove, bonus, enemyPawnAtt);
            }
#ifdef SEARCH_PROFILE
            g_searchProf.ttCutoffs++;
#endif
            return ttScore;
        }
    }

    // Static eval
    int rawEval = SCORE_NONE;
    int eval = SCORE_NONE;
    if (inCheck) {
        ss->staticEval = SCORE_NONE;
    } else if (ss->excluded != MOVE_NONE) {
        eval = ss->staticEval;
    } else {
        if (ttHit && tte.eval != SCORE_NONE) {
            rawEval = int(tte.eval);
#ifdef SEARCH_PROFILE
            g_searchProf.ttEvalHits++;
#endif
        } else {
            // Lazy RFP fast-exit when incremental Material+PSQT is far above beta at low depth
            if (!pvNode && depth <= 5 && Position::psqtInited && pos.phase >= 4 && pos.halfmove <= 20 &&
                beta < SCORE_MATE_IN_MAX_PLY && moreThanOne(pos.pieces(pos.sideToMove, PAWN))) {
                int lazy = pos.fastEval();
                int margin = 480 + SearchParams::rfpMult * depth;
                if (lazy >= beta + margin) {
#ifdef SEARCH_PROFILE
                    g_searchProf.lazyRfpCut++;
#endif
                    return (lazy - 480 + beta) / 2;
                }
            }
            rawEval = nnue.evaluate(pos, ss->acc);
        }
        ss->staticEval = correctEval(pos, ss, rawEval);
        eval = ss->staticEval;
        if (ttHit && ttScore != SCORE_NONE) {
            if (ttBound == BOUND_EXACT ||
                (ttBound == BOUND_LOWER && ttScore > eval) ||
                (ttBound == BOUND_UPPER && ttScore < eval)) {
                eval = ttScore;
            }
        }
    }

    bool improving = false;
    bool oppWorsening = false;
    if (!inCheck) {
        if (ply >= 2 && (ss - 2)->staticEval != SCORE_NONE)
            improving = ss->staticEval > (ss - 2)->staticEval;
        else if (ply >= 4 && (ss - 4)->staticEval != SCORE_NONE)
            improving = ss->staticEval > (ss - 4)->staticEval;

        if (ply >= 1 && (ss - 1)->staticEval != SCORE_NONE)
            oppWorsening = (ss->staticEval + (ss - 1)->staticEval) > 1;
    }

    // Hindsight reduction adjustment based on parent's LMR reduction and static eval swing
    if (!inCheck && !pvNode && ss->excluded == MOVE_NONE && ply >= 1 && (ss - 1)->staticEval != SCORE_NONE) {
        int evalSum = ss->staticEval + (ss - 1)->staticEval;
        if ((ss - 1)->reduction >= 3 && evalSum < -80 && depth < 14) {
            depth++;
        } else if ((ss - 1)->reduction >= 2 && depth >= 2 && evalSum > 80) {
            depth--;
        }
    }

    bool mateThreat = false;

    // Whole-node pruning
    if (!pvNode && !inCheck && ss->excluded == MOVE_NONE) {
        // Reverse Futility Pruning (fail-soft dampened)
        if (depth <= 8 && eval < SCORE_MATE_IN_MAX_PLY) {
            int rfpMargin = SearchParams::rfpMult * depth
                          - (improving ? SearchParams::rfpImpr : 0)
                          - (oppWorsening ? SearchParams::rfpOpp : 0);
            if (eval - rfpMargin >= beta) {
#ifdef SEARCH_PROFILE
                g_searchProf.rfpCut++;
#endif
                return (eval + beta) / 2;
            }
        }

        // Razoring
        if (depth <= 3 && eval + SearchParams::razorBase + SearchParams::razorMult * depth <= alpha) {
            int qScore = qsearch(pos, ss, alpha, beta);
            if (qScore <= alpha) {
#ifdef SEARCH_PROFILE
                g_searchProf.razorCut++;
#endif
                return qScore;
            }
        }

        // Null Move Pruning with high-depth verification & mate-threat detection
        if (depth >= 3 && eval >= beta && ss->staticEval >= beta - SearchParams::nmpStaticMult * depth + 100 &&
            (ss - 1)->move != MOVE_NONE && ply >= nmpMinPly && pos.hasNonPawnMaterial(pos.sideToMove)) {
#ifdef SEARCH_PROFILE
            g_searchProf.nmpTry++;
#endif
            int R = 3 + depth / 3 + std::min((eval - beta) / std::max(50, SearchParams::nmpEvalDiv), 3);
            ss->move = MOVE_NONE;
            ss->movedPiece = NO_PIECE;
            (ss + 1)->acc = ss->acc;
            UndoInfo u;
            pos.makeNullMove(u);
            tt.prefetch(pos.hash);
            int nullScore = -negamax(pos, ss + 1, depth - R, -beta, -beta + 1, !cutNode);
            pos.unmakeNullMove(u);

            if (stopped()) return 0;
            if (nullScore >= beta) {
                if (nullScore >= SCORE_MATE_IN_MAX_PLY) nullScore = beta;
                if (depth < 14 || nmpMinPly > 0 || (depth < 16 && pos.phase > 8)) {
#ifdef SEARCH_PROFILE
                    g_searchProf.nmpCut++;
#endif
                    return nullScore;
                }
#ifdef SEARCH_PROFILE
                g_searchProf.nmpVerifTry++;
#endif
                nmpMinPly = ply + (3 * (depth - R)) / 4;
                int vScore = negamax(pos, ss, depth - R, beta - 1, beta, false);
                nmpMinPly = 0;
                if (stopped()) return 0;
                if (vScore >= beta) {
#ifdef SEARCH_PROFILE
                    g_searchProf.nmpCut++;
#endif
                    return nullScore;
                }
#ifdef SEARCH_PROFILE
                g_searchProf.nmpVerifFail++;
#endif
            } else if (nullScore <= -SCORE_MATE_IN_MAX_PLY) {
                mateThreat = true;
            }
        }

        // ProbCut
        if (depth >= 5 && !isMateScore(beta)) {
            int pcBeta = std::min(beta + SearchParams::pcMargin - SearchParams::pcImpr * improving, SCORE_MATE_IN_MAX_PLY - 1);
            int pcDepth = depth - 4;
            bool skipPc = ttHit && ttDepth >= pcDepth && ttScore != SCORE_NONE &&
                          ttScore < pcBeta && (ttBound == BOUND_UPPER || ttBound == BOUND_EXACT);
            if (!skipPc) {
#ifdef SEARCH_PROFILE
                g_searchProf.pcTry++;
#endif
                int pcScore = doProbCut(pos, ss, depth, pcBeta, rawEval, cutNode);
                if (stopped()) return 0;
                if (pcScore != SCORE_NONE) {
#ifdef SEARCH_PROFILE
                    g_searchProf.pcCut++;
#endif
                    return pcScore;
                }
            }
        }
    }

    // Internal Iterative Reductions (IIR) — including shallow-TT cutNode IIR
    if (depth >= 4 && ss->excluded == MOVE_NONE &&
        (ttMove == MOVE_NONE || (cutNode && ttDepth + 4 < depth))) {
#ifdef SEARCH_PROFILE
        g_searchProf.iirCnt++;
#endif
        depth--;
    }

    Move counterMove = MOVE_NONE;
    if (ply >= 1 && (ss - 1)->move != MOVE_NONE && (ss - 1)->movedPiece != NO_PIECE) {
        counterMove = counterMoves[(ss - 1)->movedPiece][moveTo((ss - 1)->move)];
    }

    MovePicker picker(*this, pos, ss, ttMove, counterMove);

    int origAlpha = alpha;
    int bestScore = -SCORE_INFINITE;
    Move bestMove = MOVE_NONE;
    int legalCount = 0;

    Move quietTried[64];
    int quietCount = 0;
    Move capTried[64];
    int capCount = 0;

    UndoInfo u;
    Move m;

    while ((m = picker.next()) != MOVE_NONE) {
        if (!pos.isLegal(m)) continue;

        bool tactical = isTactical(m);
        bool quiet = !tactical;
        bool givesCheck = pos.givesCheck(m);
        Piece mover = pos.board[moveFrom(m)];
        int from = moveFrom(m);
        int to = moveTo(m);

        int histScore = quiet ? (picker.hasLastQuietHist ? picker.lastQuietHist : getQuietHistory(pos, ss, m)) : 0;
        int baseLmr = lmrTable[std::min(depth, MAX_PLY - 1)][std::min(legalCount + 1, 63)] >> 10;
        int lmrDepth = std::max(0, depth - baseLmr);

        // Move-loop pruning
        if (!rootNode && bestScore > -SCORE_MATE_IN_MAX_PLY) {
            if (quiet) {
                int lmpThreshold = (3 + depth * depth) / (improving ? 1 : 2);
                if (!pvNode && !inCheck && !givesCheck && !mateThreat && depth <= 8 && legalCount >= lmpThreshold) {
#ifdef SEARCH_PROFILE
                    g_searchProf.lmpPrune++;
#endif
                    picker.skipQuiets = true;
                    continue;
                }

                if (!pvNode && !inCheck && !givesCheck && !mateThreat && lmrDepth <= 7) {
                    int fpMargin = SearchParams::fpBase + SearchParams::fpMult * lmrDepth + histScore / 128;
                    if (eval + fpMargin <= alpha) {
#ifdef SEARCH_PROFILE
                        g_searchProf.fpPrune++;
#endif
                        if (lmrDepth <= 5 && histScore <= 0) picker.skipQuiets = true;
                        continue;
                    }
                }

                if (!pvNode && !inCheck && !givesCheck && lmrDepth <= 4 && histScore < -SearchParams::hlpMult * lmrDepth) {
#ifdef SEARCH_PROFILE
                    g_searchProf.hlpPrune++;
#endif
                    continue;
                }

                if (lmrDepth <= 6 && !pos.see(m, -SearchParams::seeQuietMult * lmrDepth * lmrDepth)) {
#ifdef SEARCH_PROFILE
                    g_searchProf.seeQPrune++;
#endif
                    continue;
                }
            } else {
                if (!pvNode && !inCheck && !givesCheck && !mateThreat && !isPromotion(m) && lmrDepth <= 5) {
                    PieceType cap = isEnPassant(m) ? PAWN : (pos.board[to] != NO_PIECE ? pieceType(pos.board[to]) : NO_PIECE_TYPE);
                    int capVal = (cap != NO_PIECE_TYPE) ? MVV_VALUE[cap] : 0;
                    int ch = (mover != NO_PIECE && cap < 6) ? int(capHist[mover][to][cap]) : 0;
                    if (eval + capVal + SearchParams::capFpBase + SearchParams::capFpMult * lmrDepth + ch / 64 <= alpha) {
#ifdef SEARCH_PROFILE
                        g_searchProf.capFpPrune++;
#endif
                        continue;
                    }
                }
                if (depth <= 6 && !pos.see(m, -SearchParams::seeCapMult * depth)) {
#ifdef SEARCH_PROFILE
                    g_searchProf.seeCapPrune++;
#endif
                    continue;
                }
            }
        }

        // Extensions
        int extension = 0;
        if (givesCheck && pos.see(m, 0)) {
#ifdef SEARCH_PROFILE
            g_searchProf.checkExt++;
#endif
            extension = 1;
        } else if (pieceType(mover) == PAWN && relativeRank(pos.sideToMove, rankOf(to)) == 6 && pos.see(m, 0)) {
#ifdef SEARCH_PROFILE
            g_searchProf.pawn7Ext++;
#endif
            extension = 1;
        }

        // Singular Extensions (Single / Double / Triple / Multi-Cut / Negative)
        if (!rootNode && depth >= 7 && m == ttMove && ss->excluded == MOVE_NONE &&
            ttDepth >= depth - 3 && (ttBound == BOUND_LOWER || ttBound == BOUND_EXACT) &&
            !isMateScore(ttScore)) {
#ifdef SEARCH_PROFILE
            g_searchProf.seTry++;
#endif
            int sBeta = std::max(-SCORE_MATE + 1, ttScore - (depth * SearchParams::seMargin) / 10);
            int sDepth = (depth - 1) / 2;
            ss->excluded = m;
            int sScore = negamax(pos, ss, sDepth, sBeta - 1, sBeta, cutNode);
            ss->excluded = MOVE_NONE;
            if (stopped()) return 0;

            if (sScore < sBeta) {
                extension = 1;
#ifdef SEARCH_PROFILE
                g_searchProf.seExt1++;
#endif
                if (!pvNode && sScore < sBeta - SearchParams::seDoubleMargin && ss->doubleExtensions < 6) {
                    extension = 2;
                    if (!tactical && sScore < sBeta - 180) extension = 3;
                    (ss + 1)->doubleExtensions = ss->doubleExtensions + 1;
#ifdef SEARCH_PROFILE
                    g_searchProf.seExt2++;
#endif
                }
            } else if (sBeta >= beta) {
#ifdef SEARCH_PROFILE
                g_searchProf.seMultiCut++;
#endif
                return sBeta;
            } else if (ttScore >= beta) {
#ifdef SEARCH_PROFILE
                g_searchProf.seNegExt++;
#endif
                extension = -2 + int(pvNode);
            } else if (cutNode) {
#ifdef SEARCH_PROFILE
                g_searchProf.seNegExt++;
#endif
                extension = -1;
            }
        }

        int newDepth = depth - 1 + extension;

        legalCount++;
        uint64_t nodesBefore = nodes;

        tt.prefetch(pos.keyAfter(m));
        ss->move = m;
        ss->movedPiece = mover;
        (ss + 1)->acc = ss->acc + 1;
        NNUE::recordDirtyMove(pos, m, (ss + 1)->acc);
        pos.makeMove(m, u);

        int score;
        bool doFullDepth = true;
        int reDepth = newDepth;

        // Fine-grained 1024-scaled LMR
        if (depth >= 2 && newDepth > 1 && legalCount >= (pvNode ? 3 : 2) && (quiet || !pvNode)) {
            int r = lmrTable[std::min(depth, MAX_PLY - 1)][std::min(legalCount, 63)];
            if (quiet) {
                if (ss->ttPV) r -= 1024;
                if (pvNode)   r -= 512;
                if (!improving) r += 768;
                if (cutNode)    r += 1024;
                if (ttCapture)  r += 768;
                if (givesCheck || inCheck || mateThreat) r -= 1024;
                if (m == ss->killers[0] || m == ss->killers[1] || m == counterMove) r -= 768;
                if (!inCheck && rawEval != SCORE_NONE) {
                    int corrplexity = std::abs(ss->staticEval - rawEval);
                    r -= std::min(corrplexity * 3, 512);
                }
                r -= (histScore * 1024) / std::max(1000, SearchParams::lmrHistDiv);
            } else {
                r = r / 2;
                if (ss->ttPV) r -= 768;
                if (cutNode)  r += 512;
                if (givesCheck || inCheck || mateThreat) r -= 1024;
                PieceType cap = isEnPassant(m) ? PAWN : (u.captured != NO_PIECE_TYPE ? u.captured : PAWN);
                int ch = (mover != NO_PIECE && cap < 6) ? int(capHist[mover][to][cap]) : 0;
                r -= (ch * 1024) / std::max(1000, SearchParams::lmrCapHistDiv);
            }

            int red = std::clamp(r >> 10, 0, newDepth - 1);
            if (red > 0) {
                ss->reduction = red;
                score = -negamax(pos, ss + 1, newDepth - red, -alpha - 1, -alpha, true);
                ss->reduction = 0;
                doFullDepth = (score > alpha);
#ifdef SEARCH_PROFILE
                g_searchProf.lmrTry[quiet ? 1 : 0][cutNode ? 1 : 0]++;
                g_searchProf.lmrByRed[std::min(red, 7)]++;
                if (doFullDepth) {
                    g_searchProf.lmrRes[quiet ? 1 : 0][cutNode ? 1 : 0]++;
                    g_searchProf.lmrResByRed[std::min(red, 7)]++;
                }
#endif
                if (doFullDepth) {
                    bool doDeeper    = (score > bestScore + 50 + 2 * newDepth);
                    bool doShallower = (score < bestScore + newDepth);
#ifdef SEARCH_PROFILE
                    if (doDeeper) g_searchProf.lmrDeeper++;
                    if (doShallower) g_searchProf.lmrShallower++;
#endif
                    reDepth = std::max(1, newDepth + doDeeper - doShallower);
                }
            }
        }

        if (doFullDepth) {
            if (legalCount == 1) {
                score = -negamax(pos, ss + 1, newDepth, -beta, -alpha, pvNode ? false : !cutNode);
            } else {
                score = -negamax(pos, ss + 1, reDepth, -alpha - 1, -alpha, !cutNode);
                if (score > alpha && score < beta) {
                    score = -negamax(pos, ss + 1, newDepth, -beta, -alpha, false);
                }
            }
        }

        pos.unmakeMove(m, u);

        if (stopped()) return 0;

        if (rootNode) {
            rootMoveNodes[from][to] += (nodes - nodesBefore);
        }

        if (score > bestScore) {
            bestScore = score;
            if (score > alpha) {
                bestMove = m;
                alpha = score;

                pvTable[ply][ply] = m;
                int childLen = pvLength[ply + 1];
                for (int k = ply + 1; k < childLen; ++k) {
                    pvTable[ply][k] = pvTable[ply + 1][k];
                }
                pvLength[ply] = childLen;

                if (alpha >= beta) {
#ifdef SEARCH_PROFILE
                    if (!rootNode) {
                        g_searchProf.cutStage[picker.lastStage]++;
                        g_searchProf.cutLegalIdx[std::min(legalCount - 1, 15)]++;
                    }
#endif
                    int bonusDepth = depth + (!inCheck && eval <= alpha ? 1 : 0);
                    int bonus = std::min(16 * bonusDepth * bonusDepth + 32 * bonusDepth, 2100);
                    int malus = std::min(14 * bonusDepth * bonusDepth + 28 * bonusDepth, 1800);
                    if (quiet) {
                        if (m != ss->killers[0]) {
                            ss->killers[1] = ss->killers[0];
                            ss->killers[0] = m;
                        }
                        if (ply >= 1 && (ss - 1)->move != MOVE_NONE && (ss - 1)->movedPiece != NO_PIECE) {
                            counterMoves[(ss - 1)->movedPiece][moveTo((ss - 1)->move)] = m;
                        }
                        Color them = ~pos.sideToMove;
                        Bitboard enemyPawnAtt = Attacks::pawnAttacksBB(them, pos.pieces(them, PAWN));
                        updateQuietHistories(pos, ss, m, bonus, enemyPawnAtt);
                        for (int q = 0; q < quietCount; ++q) {
                            updateQuietHistories(pos, ss, quietTried[q], -malus, enemyPawnAtt);
                        }
                    } else {
                        updateCapHistory(pos, m, bonus);
                    }
                    for (int c = 0; c < capCount; ++c) {
                        updateCapHistory(pos, capTried[c], -malus);
                    }
                    break;
                }
            }
        }

        if (quiet && quietCount < 64) quietTried[quietCount++] = m;
        else if (!quiet && capCount < 64) capTried[capCount++] = m;
    }

    if (legalCount == 0) {
        if (ss->excluded != MOVE_NONE) return alpha;
        return inCheck ? matedIn(ply) : SCORE_DRAW;
    }

    if (ss->excluded == MOVE_NONE) {
        Bound bound = (bestScore >= beta) ? BOUND_LOWER : (bestScore > origAlpha ? BOUND_EXACT : BOUND_UPPER);
        tt.store(pos.hash, bestMove, TranspositionTable::scoreToTT(bestScore, ply),
                 rawEval, depth, bound, ss->ttPV);

        // Prior-move fail-low history bonus: opponent's quiet move refuted all our replies
        if (bound == BOUND_UPPER && depth >= 3 && ply >= 1 &&
            (ss - 1)->move != MOVE_NONE && !isTactical((ss - 1)->move) && (ss - 1)->movedPiece != NO_PIECE) {
            Move pm = (ss - 1)->move;
            Bitboard ourPawnAtt = Attacks::pawnAttacksBB(pos.sideToMove, pos.pieces(pos.sideToMove, PAWN));
            int pTh = (((ourPawnAtt & sqBB(moveFrom(pm))) ? 1 : 0) << 1) | ((ourPawnAtt & sqBB(moveTo(pm))) ? 1 : 0);
            updateHistory(mainHist[~pos.sideToMove][moveFrom(pm)][moveTo(pm)][pTh], std::min(16 * depth * depth, 600));
        }

        if (!inCheck && (bestMove == MOVE_NONE || !isTactical(bestMove)) &&
            !isMateScore(bestScore) && ss->staticEval != SCORE_NONE) {
            int diff = bestScore - ss->staticEval;
            if (bound == BOUND_EXACT ||
                (bound == BOUND_LOWER && diff > 0) ||
                (bound == BOUND_UPPER && diff < 0)) {
#ifdef SEARCH_PROFILE
                if (rawEval != SCORE_NONE && depth >= 2) {
                    Color us = pos.sideToMove;
                    double feats[SearchProfileData::MAX_CORR_FEATS] = {};
                    feats[0] = double(pawnCorrHist[us][pos.pawnHash & CORR_MASK]) / 16384.0;
                    feats[1] = double(nonPawnCorrHist[us][us][pos.nonPawnHash[us] & CORR_MASK]) / 16384.0;
                    feats[2] = double(nonPawnCorrHist[us][~us][pos.nonPawnHash[~us] & CORR_MASK]) / 16384.0;
                    feats[3] = double(minorCorrHist[us][pos.minorHash & CORR_MASK]) / 16384.0;
                    feats[4] = double(majorCorrHist[us][pos.majorHash & CORR_MASK]) / 16384.0;
                    if ((ss - 1)->move != MOVE_NONE && (ss - 1)->movedPiece != NO_PIECE) {
                        feats[5] = double(cont1CorrHist[(ss - 1)->movedPiece][moveTo((ss - 1)->move)]) / 16384.0;
                        if ((ss - 2)->move != MOVE_NONE && (ss - 2)->movedPiece != NO_PIECE)
                            feats[7] = double(contPairCorrHist[us][pieceType((ss - 2)->movedPiece)][moveTo((ss - 2)->move)]
                                                                  [pieceType((ss - 1)->movedPiece)][moveTo((ss - 1)->move)]) / 16384.0;
                    }
                    double rawE = std::clamp(double(bestScore - rawEval), -800.0, 800.0);
                    double curE = std::clamp(double(bestScore - ss->staticEval), -800.0, 800.0);
                    g_searchProf.recordCorr(feats, rawE, curE, bound == BOUND_EXACT);
                }
#endif
                updateCorrHist(pos, ss, depth, diff);
            }
        }
    }

    return bestScore;
}

void Searcher::printInfo(int depth, int score, const char* boundStr) {
    int64_t ms = std::max<int64_t>(1, elapsedMs());
    uint64_t nps = (nodes * 1000ULL) / uint64_t(ms);
    std::ostringstream out;
    out << "info depth " << depth << " seldepth " << selDepth << " score ";
    if (score >= SCORE_MATE_IN_MAX_PLY) {
        int plies = SCORE_MATE - score;
        out << "mate " << ((plies + 1) / 2);
    } else if (score <= -SCORE_MATE_IN_MAX_PLY) {
        int plies = SCORE_MATE + score;
        out << "mate " << -((plies + 1) / 2);
    } else {
        out << "cp " << score;
    }
    if (boundStr) out << " " << boundStr;
    out << " nodes " << nodes << " nps " << nps
        << " hashfull " << tt.hashfull()
        << " time " << ms << " pv";
    for (int i = 0; i < pvLength[0]; ++i) {
        out << " " << moveToUci(pvTable[0][i]);
    }
    uciWriteLine(out.str());
}

SearchStats Searcher::search(Position& pos, const SearchLimits& limits, bool printUci, bool resetStop) {
    if (resetStop) {
        stopFlag.store(false, std::memory_order_release);
    }
    startTime = std::chrono::steady_clock::now();
    nodes = 0;
    selDepth = 0;
    nmpMinPly = 0;
    nodeLimit = limits.maxNodes;
    std::memset(rootMoveNodes, 0, sizeof(rootMoveNodes));
    std::memset(pvTable, 0, sizeof(pvTable));
    std::memset(pvLength, 0, sizeof(pvLength));

    tt.newSearch();

    for (int i = 0; i < MAX_PLY + STACK_PAD + 4; ++i) {
        stack[i] = Stack{};
        stack[i].ply = i - STACK_PAD;
    }
    Stack* rootSS = &stack[STACK_PAD];
    nnue.resetRoot(pos);
    rootSS->acc = nnue.root();

    MoveList rootMoves;
    MoveGen::generateAll(pos, rootMoves);
    Move firstLegal = MOVE_NONE;
    int legalRootCount = 0;
    for (Move m : rootMoves) {
        if (pos.isLegal(m)) {
            if (firstLegal == MOVE_NONE) firstLegal = m;
            legalRootCount++;
        }
    }

    SearchStats stats;
    stats.bestMove = firstLegal;
    if (legalRootCount == 0) {
        if (limits.infinite) {
            while (!stopped()) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }
        return stats;
    }

    checkTime = false;
    softLimitMs = 0;
    hardLimitMs = 0;
    Color us = pos.sideToMove;
    if (!limits.infinite) {
        if (limits.movetimeMs > 0) {
            checkTime = true;
            hardLimitMs = std::max<int64_t>(1, limits.movetimeMs - MOVE_OVERHEAD_MS);
            softLimitMs = hardLimitMs;
        } else if (limits.useTime) {
            checkTime = true;
            int64_t t = std::max<int64_t>(1, limits.timeMs[us]);
            int64_t inc = std::max<int64_t>(0, limits.incMs[us]);
            int64_t safeMax = std::max<int64_t>(1, t - MOVE_OVERHEAD_MS);

            double opt = 0.0;
            if (limits.movestogo > 0) {
                double mtg = double(limits.movestogo) + 0.5;
                opt = (double(t) + double(inc) * (mtg - 1.0)) / mtg * 0.85;
            } else {
                int mv = std::clamp(pos.fullmove, 1, 60);
                double mtg = std::max(20.0, 34.0 - 0.35 * double(std::min(mv, 40)));
                double timeLeft = double(t) + double(inc) * (mtg - 1.0);
                double peak = 1.0 + 0.12 * std::max(0.0, 1.0 - std::abs(double(mv) - 24.0) / 14.0);
                opt = (timeLeft / mtg) * 0.82 * peak;
                opt = std::min(opt, double(t) * 0.14 + double(inc) * 0.85);
            }

            int64_t maxSoft = std::max<int64_t>(1, (safeMax * 65) / 100);
            int64_t maxHard = std::max<int64_t>(maxSoft, (safeMax * 75) / 100);
            softLimitMs = std::clamp<int64_t>(int64_t(opt), 1, maxSoft);
            hardLimitMs = std::clamp<int64_t>(int64_t(opt * 4.2), softLimitMs, maxHard);

            if (legalRootCount == 1) {
                softLimitMs = std::min<int64_t>(softLimitMs, 15);
                hardLimitMs = std::min<int64_t>(hardLimitMs, 40);
            }
        }
    }

    int maxDepth = std::clamp(limits.maxDepth, 1, MAX_PLY - 4);
    Move bestMove = firstLegal;
    int bestScore = 0;
    int prevScore = 0;
    int avgScore = SCORE_NONE;
    Move prevBestMove = MOVE_NONE;
    int stability = 0;

    for (int depth = 1; depth <= maxDepth; ++depth) {
        if (stopped()) break;
        int alpha = -SCORE_INFINITE;
        int beta  =  SCORE_INFINITE;
        int clampedPrev = std::clamp(prevScore, -2000, 2000);
        int delta = SearchParams::aspDelta + (clampedPrev * clampedPrev) / 14000;

        if (depth >= 5) {
            alpha = std::max(-SCORE_INFINITE, prevScore - delta);
            beta  = std::min( SCORE_INFINITE, prevScore + delta);
        }

        int score = 0;
        while (true) {
            score = negamax(pos, rootSS, depth, alpha, beta, false);
            if (stopped()) break;

            if (alpha <= -SCORE_INFINITE && beta >= SCORE_INFINITE) {
                break;
            }
            if (score <= alpha) {
                beta = (alpha + beta) / 2;
                alpha = std::max(-SCORE_INFINITE, score - delta);
                delta += delta / 2;
            } else if (score >= beta) {
                if (pvLength[0] > 0 && pvTable[0][0] != MOVE_NONE) {
                    bestMove = pvTable[0][0];
                    bestScore = score;
                    if (printUci) printInfo(depth, bestScore, "lowerbound");
                }
                beta = std::min(SCORE_INFINITE, score + delta);
                delta += delta / 2;
            } else {
                break;
            }
            if (delta > 500) {
                alpha = -SCORE_INFINITE;
                beta  =  SCORE_INFINITE;
            }
        }

        if (stopped()) {
            if (depth == 1) {
                if (pvLength[0] > 0 && pvTable[0][0] != MOVE_NONE) {
                    bestMove = pvTable[0][0];
                    bestScore = score;
                } else {
                    pvTable[0][0] = bestMove;
                    pvLength[0] = 1;
                }
                if (printUci) printInfo(1, bestScore);
            }
            break;
        }

        if (pvLength[0] > 0 && pvTable[0][0] != MOVE_NONE) {
            bestMove = pvTable[0][0];
            bestScore = score;
        }
        stats.completedDepth = depth;
        stats.bestMove = bestMove;
        stats.bestScore = bestScore;
        stats.nodes = nodes;
        stats.selDepth = selDepth;

        if (printUci) {
            printInfo(depth, bestScore);
        }

        if (bestMove == prevBestMove) stability++;
        else stability = 0;

        if (avgScore == SCORE_NONE) avgScore = bestScore;
        else avgScore = (avgScore * 3 + bestScore) / 4;

        if (checkTime && elapsedMs() >= hardLimitMs) break;

        if (checkTime && limits.movetimeMs == 0 && depth >= 4) {
            static constexpr double STAB_MULT[8] = {1.30, 1.15, 1.04, 0.96, 0.90, 0.85, 0.81, 0.78};
            double scale = STAB_MULT[std::min(stability, 7)];

            if (depth >= 5 && nodes > 0 && bestMove != MOVE_NONE) {
                double frac = double(rootMoveNodes[moveFrom(bestMove)][moveTo(bestMove)]) / double(nodes);
                scale *= (1.50 - frac) * 1.25;
            }

            if (depth >= 5) {
                int iterDrop = avgScore - bestScore;
                int moveDrop = (prevMoveScore != SCORE_NONE && !isMateScore(prevMoveScore) && !isMateScore(bestScore))
                             ? (prevMoveScore - bestScore) : 0;
                double falling = std::clamp(1.0 + 0.008 * double(iterDrop) + 0.0035 * double(moveDrop), 0.78, 1.85);
                scale *= falling;
            }

            scale = std::clamp(scale, 0.35, 3.20);
            int64_t adjSoft = std::clamp<int64_t>(int64_t(double(softLimitMs) * scale), 1, hardLimitMs);
            if (elapsedMs() >= adjSoft) break;
        }

        prevScore = bestScore;
        prevBestMove = bestMove;

        if (legalRootCount == 1 && depth >= 5 && checkTime) break;
        if (isMateScore(bestScore) && depth >= 10 && checkTime) break;
    }

    if (limits.infinite) {
        while (!stopped()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }

    if (checkTime && limits.useTime && stats.completedDepth >= 4 && !isMateScore(bestScore)) {
        prevMoveScore = bestScore;
    }

    stats.nodes = nodes;
    stats.selDepth = selDepth;
    stats.bestMove = bestMove;
    stats.bestScore = bestScore;
    return stats;
}
