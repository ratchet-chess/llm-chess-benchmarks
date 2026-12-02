#include "movegen.h"

namespace MoveGen {

namespace {

enum GenType {
    GEN_ALL,
    GEN_CAPTURES,
    GEN_QUIETS
};

template<Color Us, GenType Type>
void generatePawns(const Position& pos, MoveList& list, Bitboard targetMask) {
    constexpr Color Them = ~Us;
    constexpr int Push = (Us == WHITE) ? 8 : -8;
    constexpr Bitboard PromoRank = (Us == WHITE) ? RANK_7 : RANK_2;
    constexpr Bitboard Rank3 = (Us == WHITE) ? RANK_3 : RANK_6;

    Bitboard pawns = pos.pieces(Us, PAWN);
    Bitboard enemies = pos.pieces(Them);
    Bitboard empty = ~pos.occupied();

    Bitboard promoPawns = pawns & PromoRank;
    Bitboard normalPawns = pawns & ~PromoRank;

    // Quiet pushes (non-promotion)
    if constexpr (Type == GEN_ALL || Type == GEN_QUIETS) {
        Bitboard singlePush = (Us == WHITE ? (normalPawns << 8) : (normalPawns >> 8)) & empty;
        Bitboard doublePush = (Us == WHITE ? ((singlePush & Rank3) << 8) : ((singlePush & Rank3) >> 8)) & empty & targetMask;
        singlePush &= targetMask;

        while (singlePush) {
            int to = popLsb(singlePush);
            list.push(makeMove(to - Push, to, MF_QUIET));
        }
        while (doublePush) {
            int to = popLsb(doublePush);
            list.push(makeMove(to - 2 * Push, to, MF_DOUBLE_PUSH));
        }
    }

    // Promotions
    if (promoPawns) {
        Bitboard pushPromo = (Us == WHITE ? (promoPawns << 8) : (promoPawns >> 8)) & empty & targetMask;
        while (pushPromo) {
            int to = popLsb(pushPromo);
            int from = to - Push;
            if constexpr (Type == GEN_ALL || Type == GEN_CAPTURES) {
                list.push(makeMove(from, to, MF_PROMO_Q));
            }
            if constexpr (Type == GEN_ALL || Type == GEN_QUIETS) {
                list.push(makeMove(from, to, MF_PROMO_R));
                list.push(makeMove(from, to, MF_PROMO_B));
                list.push(makeMove(from, to, MF_PROMO_N));
            }
        }

        if constexpr (Type == GEN_ALL || Type == GEN_CAPTURES) {
            Bitboard leftCap = (Us == WHITE ? ((promoPawns & ~FILE_A) << 7) : ((promoPawns & ~FILE_H) >> 7)) & enemies & targetMask;
            Bitboard rightCap = (Us == WHITE ? ((promoPawns & ~FILE_H) << 9) : ((promoPawns & ~FILE_A) >> 9)) & enemies & targetMask;
            constexpr int LeftShift  = (Us == WHITE) ? 7 : -7;
            constexpr int RightShift = (Us == WHITE) ? 9 : -9;

            while (leftCap) {
                int to = popLsb(leftCap);
                int from = to - LeftShift;
                list.push(makeMove(from, to, MF_CAP_PROMO_Q));
                list.push(makeMove(from, to, MF_CAP_PROMO_R));
                list.push(makeMove(from, to, MF_CAP_PROMO_B));
                list.push(makeMove(from, to, MF_CAP_PROMO_N));
            }
            while (rightCap) {
                int to = popLsb(rightCap);
                int from = to - RightShift;
                list.push(makeMove(from, to, MF_CAP_PROMO_Q));
                list.push(makeMove(from, to, MF_CAP_PROMO_R));
                list.push(makeMove(from, to, MF_CAP_PROMO_B));
                list.push(makeMove(from, to, MF_CAP_PROMO_N));
            }
        }
    }

    // Normal captures and En Passant
    if constexpr (Type == GEN_ALL || Type == GEN_CAPTURES) {
        Bitboard leftCap = (Us == WHITE ? ((normalPawns & ~FILE_A) << 7) : ((normalPawns & ~FILE_H) >> 7)) & enemies & targetMask;
        Bitboard rightCap = (Us == WHITE ? ((normalPawns & ~FILE_H) << 9) : ((normalPawns & ~FILE_A) >> 9)) & enemies & targetMask;
        constexpr int LeftShift  = (Us == WHITE) ? 7 : -7;
        constexpr int RightShift = (Us == WHITE) ? 9 : -9;

        while (leftCap) {
            int to = popLsb(leftCap);
            list.push(makeMove(to - LeftShift, to, MF_CAPTURE));
        }
        while (rightCap) {
            int to = popLsb(rightCap);
            list.push(makeMove(to - RightShift, to, MF_CAPTURE));
        }

        if (pos.epSquare != SQ_NONE) {
            Bitboard epAttackers = Attacks::pawnAttacks(Them, pos.epSquare) & normalPawns;
            while (epAttackers) {
                int from = popLsb(epAttackers);
                list.push(makeMove(from, pos.epSquare, MF_EP));
            }
        }
    }
}

template<PieceType Pt, GenType Type>
void generatePieceMoves(const Position& pos, MoveList& list, Color us, Bitboard targets) {
    Bitboard occ = pos.occupied();
    Bitboard enemies = pos.pieces(~us);
    Bitboard bb = pos.pieces(us, Pt);

    if constexpr (Type == GEN_CAPTURES) {
        Bitboard capTargets = targets & enemies;
        if (!capTargets) return;
        while (bb) {
            int from = popLsb(bb);
            if constexpr (Pt == BISHOP) {
                if (!(Attacks::BISHOP_RAYS[from] & capTargets)) continue;
            } else if constexpr (Pt == ROOK) {
                if (!(Attacks::ROOK_RAYS[from] & capTargets)) continue;
            } else if constexpr (Pt == QUEEN) {
                if (!((Attacks::ROOK_RAYS[from] | Attacks::BISHOP_RAYS[from]) & capTargets)) continue;
            }
            Bitboard att = Attacks::pieceAttacks(Pt, from, occ) & capTargets;
            while (att) list.push(makeMove(from, popLsb(att), MF_CAPTURE));
        }
    } else if constexpr (Type == GEN_QUIETS) {
        Bitboard quietTargets = targets & ~enemies;
        while (bb) {
            int from = popLsb(bb);
            Bitboard att = Attacks::pieceAttacks(Pt, from, occ) & quietTargets;
            while (att) list.push(makeMove(from, popLsb(att), MF_QUIET));
        }
    } else {
        while (bb) {
            int from = popLsb(bb);
            Bitboard att = Attacks::pieceAttacks(Pt, from, occ) & targets;
            Bitboard caps = att & enemies;
            Bitboard quiets = att & ~enemies;
            while (caps)   list.push(makeMove(from, popLsb(caps), MF_CAPTURE));
            while (quiets) list.push(makeMove(from, popLsb(quiets), MF_QUIET));
        }
    }
}

template<GenType Type>
void generateImpl(const Position& pos, MoveList& list) {
    Color us = pos.sideToMove;
    Color them = ~us;
    Bitboard occ = pos.occupied();
    Bitboard enemies = pos.pieces(them);
    int ksq = pos.kingSq(us);

    // King moves
    {
        Bitboard kAtt = Attacks::kingAttacks(ksq) & ~pos.pieces(us);
        if constexpr (Type == GEN_CAPTURES) {
            kAtt &= enemies;
            while (kAtt) list.push(makeMove(ksq, popLsb(kAtt), MF_CAPTURE));
        } else if constexpr (Type == GEN_QUIETS) {
            kAtt &= ~enemies;
            while (kAtt) list.push(makeMove(ksq, popLsb(kAtt), MF_QUIET));
        } else {
            Bitboard caps = kAtt & enemies;
            Bitboard quiets = kAtt & ~enemies;
            while (caps)   list.push(makeMove(ksq, popLsb(caps), MF_CAPTURE));
            while (quiets) list.push(makeMove(ksq, popLsb(quiets), MF_QUIET));
        }
    }

    // If double check, only king moves are legal
    if (moreThanOne(pos.checkers)) return;

    Bitboard targetMask = ~pos.pieces(us);
    if (pos.checkers) {
        int csq = lsb(pos.checkers);
        targetMask = Attacks::BETWEEN_BB[ksq][csq] | sqBB(csq);
    }

    if (us == WHITE) generatePawns<WHITE, Type>(pos, list, targetMask);
    else             generatePawns<BLACK, Type>(pos, list, targetMask);

    generatePieceMoves<KNIGHT, Type>(pos, list, us, targetMask);
    generatePieceMoves<BISHOP, Type>(pos, list, us, targetMask);
    generatePieceMoves<ROOK, Type>(pos, list, us, targetMask);
    generatePieceMoves<QUEEN, Type>(pos, list, us, targetMask);

    // Castling (only when not in check)
    if constexpr (Type == GEN_ALL || Type == GEN_QUIETS) {
        if (!pos.checkers) {
            if (us == WHITE) {
                if ((pos.castling & CASTLE_WK) && !(occ & (sqBB(SQ_F1) | sqBB(SQ_G1)))) {
                    list.push(makeMove(SQ_E1, SQ_G1, MF_KCASTLE));
                }
                if ((pos.castling & CASTLE_WQ) && !(occ & (sqBB(SQ_B1) | sqBB(SQ_C1) | sqBB(SQ_D1)))) {
                    list.push(makeMove(SQ_E1, SQ_C1, MF_QCASTLE));
                }
            } else {
                if ((pos.castling & CASTLE_BK) && !(occ & (sqBB(SQ_F8) | sqBB(SQ_G8)))) {
                    list.push(makeMove(SQ_E8, SQ_G8, MF_KCASTLE));
                }
                if ((pos.castling & CASTLE_BQ) && !(occ & (sqBB(SQ_B8) | sqBB(SQ_C8) | sqBB(SQ_D8)))) {
                    list.push(makeMove(SQ_E8, SQ_C8, MF_QCASTLE));
                }
            }
        }
    }
}

} // namespace

void generateAll(const Position& pos, MoveList& list) {
    generateImpl<GEN_ALL>(pos, list);
}

void generateCaptures(const Position& pos, MoveList& list) {
    generateImpl<GEN_CAPTURES>(pos, list);
}

void generateQuiets(const Position& pos, MoveList& list) {
    generateImpl<GEN_QUIETS>(pos, list);
}

} // namespace MoveGen
