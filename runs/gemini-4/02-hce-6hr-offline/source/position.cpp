#include "position.h"
#include "movegen.h"
#include <sstream>
#include <cstring>

namespace {

constexpr uint8_t CASTLE_MASK[64] = {
    13, 15, 15, 15, 12, 15, 15, 14,
    15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 15,
     7, 15, 15, 15,  3, 15, 15, 11
};

constexpr int SEE_VALUES[7] = {100, 320, 330, 500, 950, 20000, 0};

} // namespace

Score Position::psqtTable[2][6][64] = {};
bool  Position::psqtInited = false;

void Position::clear() {
    colorBB[0] = colorBB[1] = 0;
    for (int i = 0; i < 6; ++i) pieceBB[i] = 0;
    for (int i = 0; i < 64; ++i) board[i] = NO_PIECE;
    sideToMove = WHITE;
    castling = 0;
    epSquare = SQ_NONE;
    halfmove = 0;
    fullmove = 1;
    phase = 0;
    psqt = 0;
    hash = 0;
    pawnHash = 0;
    nonPawnHash[0] = nonPawnHash[1] = 0;
    minorHash = 0;
    majorHash = 0;
    checkers = 0;
    blockersForKing[0] = blockersForKing[1] = 0;
    pinners[0] = pinners[1] = 0;
    historyPly = 0;
}

inline void Position::putPiece(Color c, PieceType pt, int sq) {
    Bitboard b = sqBB(sq);
    colorBB[c] |= b;
    pieceBB[pt] |= b;
    board[sq] = makePiece(c, pt);
    Key k = Zobrist::PIECE_KEYS[c][pt][sq];
    hash ^= k;
    if (pt == PAWN) {
        pawnHash ^= k;
    } else {
        nonPawnHash[c] ^= k;
        if (pt == KNIGHT || pt == BISHOP || pt == KING) minorHash ^= k;
        if (pt == ROOK   || pt == QUEEN  || pt == KING) majorHash ^= k;
    }
    phase += PHASE_WEIGHT[pt];
    psqt += psqtTable[c][pt][sq];
}

inline void Position::removePiece(Color c, PieceType pt, int sq) {
    Bitboard b = sqBB(sq);
    colorBB[c] ^= b;
    pieceBB[pt] ^= b;
    board[sq] = NO_PIECE;
    Key k = Zobrist::PIECE_KEYS[c][pt][sq];
    hash ^= k;
    if (pt == PAWN) {
        pawnHash ^= k;
    } else {
        nonPawnHash[c] ^= k;
        if (pt == KNIGHT || pt == BISHOP || pt == KING) minorHash ^= k;
        if (pt == ROOK   || pt == QUEEN  || pt == KING) majorHash ^= k;
    }
    phase -= PHASE_WEIGHT[pt];
    psqt -= psqtTable[c][pt][sq];
}

inline void Position::movePiece(Color c, PieceType pt, int from, int to) {
    Bitboard ft = sqBB(from) | sqBB(to);
    colorBB[c] ^= ft;
    pieceBB[pt] ^= ft;
    board[from] = NO_PIECE;
    board[to] = makePiece(c, pt);
    Key k = Zobrist::PIECE_KEYS[c][pt][from] ^ Zobrist::PIECE_KEYS[c][pt][to];
    hash ^= k;
    if (pt == PAWN) {
        pawnHash ^= k;
    } else {
        nonPawnHash[c] ^= k;
        if (pt == KNIGHT || pt == BISHOP || pt == KING) minorHash ^= k;
        if (pt == ROOK   || pt == QUEEN  || pt == KING) majorHash ^= k;
    }
    psqt += psqtTable[c][pt][to] - psqtTable[c][pt][from];
}

bool Position::setFen(const std::string& fen) {
    clear();
    std::istringstream ss(fen);
    std::string placement, stm, castle, ep;
    if (!(ss >> placement >> stm >> castle >> ep)) return false;

    int r = 7, f = 0;
    for (char ch : placement) {
        if (ch == '/') {
            r--;
            f = 0;
        } else if (ch >= '1' && ch <= '8') {
            f += ch - '0';
        } else {
            Color c = (ch >= 'a') ? BLACK : WHITE;
            PieceType pt = NO_PIECE_TYPE;
            char lc = (ch >= 'a') ? ch : char(ch - 'A' + 'a');
            switch (lc) {
                case 'p': pt = PAWN; break;
                case 'n': pt = KNIGHT; break;
                case 'b': pt = BISHOP; break;
                case 'r': pt = ROOK; break;
                case 'q': pt = QUEEN; break;
                case 'k': pt = KING; break;
                default: return false;
            }
            if (r < 0 || r > 7 || f < 0 || f > 7) return false;
            putPiece(c, pt, makeSquare(f, r));
            f++;
        }
    }

    sideToMove = (stm == "b") ? BLACK : WHITE;
    if (sideToMove == BLACK) hash ^= Zobrist::SIDE_KEY;

    castling = 0;
    for (char ch : castle) {
        if (ch == 'K') castling |= CASTLE_WK;
        else if (ch == 'Q') castling |= CASTLE_WQ;
        else if (ch == 'k') castling |= CASTLE_BK;
        else if (ch == 'q') castling |= CASTLE_BQ;
    }
    hash ^= Zobrist::CASTLE_KEYS[castling];

    if (ep != "-" && ep.size() >= 2 && ep[0] >= 'a' && ep[0] <= 'h' && ep[1] >= '1' && ep[1] <= '8') {
        epSquare = uint8_t(makeSquare(ep[0] - 'a', ep[1] - '1'));
        hash ^= Zobrist::EP_KEYS[fileOf(epSquare)];
    } else {
        epSquare = SQ_NONE;
    }

    int hm = 0, fm = 1;
    if (ss >> hm) halfmove = uint8_t(std::clamp(hm, 0, 255));
    if (ss >> fm) fullmove = std::max(1, fm);

    if (!pieces(WHITE, KING) || !pieces(BLACK, KING)) return false;

    updateThreats();
    hashHistory[0] = hash;
    historyPly = 0;
    return true;
}

std::string Position::toFen() const {
    std::string fen;
    static constexpr char PCHARS[12] = {'P','N','B','R','Q','K','p','n','b','r','q','k'};
    for (int r = 7; r >= 0; --r) {
        int empty = 0;
        for (int f = 0; f < 8; ++f) {
            Piece p = board[makeSquare(f, r)];
            if (p == NO_PIECE) {
                empty++;
            } else {
                if (empty) { fen += char('0' + empty); empty = 0; }
                fen += PCHARS[p];
            }
        }
        if (empty) fen += char('0' + empty);
        if (r > 0) fen += '/';
    }
    fen += (sideToMove == WHITE) ? " w " : " b ";
    if (castling == 0) {
        fen += '-';
    } else {
        if (castling & CASTLE_WK) fen += 'K';
        if (castling & CASTLE_WQ) fen += 'Q';
        if (castling & CASTLE_BK) fen += 'k';
        if (castling & CASTLE_BQ) fen += 'q';
    }
    fen += ' ';
    if (epSquare == SQ_NONE) {
        fen += '-';
    } else {
        fen += char('a' + fileOf(epSquare));
        fen += char('1' + rankOf(epSquare));
    }
    fen += ' ' + std::to_string(halfmove) + ' ' + std::to_string(fullmove);
    return fen;
}

void Position::updateSliderBlockers(Color c) {
    int ksq = kingSq(c);
    Color them = ~c;
    Bitboard occ = occupied();
    Bitboard snipers = ((Attacks::ROOK_RAYS[ksq] & pieces(them, ROOK, QUEEN)) |
                        (Attacks::BISHOP_RAYS[ksq] & pieces(them, BISHOP, QUEEN)));
    Bitboard blockers = 0;
    Bitboard pins = 0;
    while (snipers) {
        int sq = popLsb(snipers);
        Bitboard b = Attacks::BETWEEN_BB[ksq][sq] & occ;
        if (b && !moreThanOne(b)) {
            blockers |= b;
            if (b & colorBB[c]) pins |= sqBB(sq);
        }
    }
    blockersForKing[c] = blockers;
    pinners[c] = pins;
}

void Position::updateThreats() {
    Color us = sideToMove;
    Color them = ~us;
    int ksq = kingSq(us);
    Bitboard occ = occupied();

    Bitboard chk = (Attacks::pawnAttacks(us, ksq) & pieces(them, PAWN))
                 | (Attacks::knightAttacks(ksq) & pieces(them, KNIGHT));
    Bitboard snipers = (Attacks::ROOK_RAYS[ksq] & pieces(them, ROOK, QUEEN))
                     | (Attacks::BISHOP_RAYS[ksq] & pieces(them, BISHOP, QUEEN));
    Bitboard blockers = 0;
    Bitboard pins = 0;
    while (snipers) {
        int sq = popLsb(snipers);
        Bitboard b = Attacks::BETWEEN_BB[ksq][sq] & occ;
        if (!b) {
            chk |= sqBB(sq);
        } else if (!moreThanOne(b)) {
            blockers |= b;
            if (b & colorBB[us]) pins |= sqBB(sq);
        }
    }
    checkers = chk;
    blockersForKing[us] = blockers;
    pinners[us] = pins;

    updateSliderBlockers(them);
}

Bitboard Position::attackersTo(int sq, Bitboard occ) const {
    return (Attacks::pawnAttacks(BLACK, sq) & pieces(WHITE, PAWN))
         | (Attacks::pawnAttacks(WHITE, sq) & pieces(BLACK, PAWN))
         | (Attacks::knightAttacks(sq) & pieceBB[KNIGHT])
         | (Attacks::kingAttacks(sq) & pieceBB[KING])
         | (Attacks::bishopAttacks(sq, occ) & (pieceBB[BISHOP] | pieceBB[QUEEN]))
         | (Attacks::rookAttacks(sq, occ) & (pieceBB[ROOK] | pieceBB[QUEEN]));
}

Bitboard Position::attackersTo(int sq, Bitboard occ, Color byColor) const {
    return ((Attacks::pawnAttacks(~byColor, sq) & pieceBB[PAWN])
          | (Attacks::knightAttacks(sq) & pieceBB[KNIGHT])
          | (Attacks::kingAttacks(sq) & pieceBB[KING])
          | (Attacks::bishopAttacks(sq, occ) & (pieceBB[BISHOP] | pieceBB[QUEEN]))
          | (Attacks::rookAttacks(sq, occ) & (pieceBB[ROOK] | pieceBB[QUEEN]))) & colorBB[byColor];
}

bool Position::isSquareAttacked(int sq, Color byColor) const {
    return isSquareAttacked(sq, byColor, occupied());
}

bool Position::isSquareAttacked(int sq, Color byColor, Bitboard occ) const {
    if (Attacks::pawnAttacks(~byColor, sq) & pieces(byColor, PAWN)) return true;
    if (Attacks::knightAttacks(sq) & pieces(byColor, KNIGHT)) return true;
    if (Attacks::kingAttacks(sq) & pieces(byColor, KING)) return true;
    Bitboard bq = pieces(byColor, BISHOP, QUEEN);
    if ((Attacks::BISHOP_RAYS[sq] & bq) && (Attacks::bishopAttacks(sq, occ) & bq)) return true;
    Bitboard rq = pieces(byColor, ROOK, QUEEN);
    if ((Attacks::ROOK_RAYS[sq] & rq) && (Attacks::rookAttacks(sq, occ) & rq)) return true;
    return false;
}

void Position::makeMove(Move m, UndoInfo& u) {
    u.hash = hash;
    u.pawnHash = pawnHash;
    u.nonPawnHash[0] = nonPawnHash[0];
    u.nonPawnHash[1] = nonPawnHash[1];
    u.minorHash = minorHash;
    u.majorHash = majorHash;
    u.checkers = checkers;
    u.blockersForKing[0] = blockersForKing[0];
    u.blockersForKing[1] = blockersForKing[1];
    u.pinners[0] = pinners[0];
    u.pinners[1] = pinners[1];
    u.castling = castling;
    u.epSquare = epSquare;
    u.halfmove = halfmove;
    u.phase = phase;
    u.psqt = psqt;
    u.captured = NO_PIECE_TYPE;

    Color us = sideToMove;
    Color them = ~us;
    int from = moveFrom(m);
    int to = moveTo(m);
    uint16_t flag = moveFlag(m);
    PieceType pt = pieceType(board[from]);

    if (epSquare != SQ_NONE) {
        hash ^= Zobrist::EP_KEYS[fileOf(epSquare)];
        epSquare = SQ_NONE;
    }

    halfmove++;

    if (flag == MF_EP) {
        int capSq = to - pawnPush(us);
        u.captured = PAWN;
        removePiece(them, PAWN, capSq);
        movePiece(us, PAWN, from, to);
        halfmove = 0;
    } else if (flag == MF_KCASTLE) {
        movePiece(us, KING, from, to);
        int rFrom = (us == WHITE) ? SQ_H1 : SQ_H8;
        int rTo   = (us == WHITE) ? SQ_F1 : SQ_F8;
        movePiece(us, ROOK, rFrom, rTo);
    } else if (flag == MF_QCASTLE) {
        movePiece(us, KING, from, to);
        int rFrom = (us == WHITE) ? SQ_A1 : SQ_A8;
        int rTo   = (us == WHITE) ? SQ_D1 : SQ_D8;
        movePiece(us, ROOK, rFrom, rTo);
    } else {
        if (isCapture(m)) {
            PieceType cap = pieceType(board[to]);
            u.captured = cap;
            removePiece(them, cap, to);
            halfmove = 0;
        }

        if (isPromotion(m)) {
            PieceType promo = promoPiece(m);
            removePiece(us, PAWN, from);
            putPiece(us, promo, to);
            halfmove = 0;
        } else {
            movePiece(us, pt, from, to);
            if (pt == PAWN) {
                halfmove = 0;
                if (flag == MF_DOUBLE_PUSH) {
                    epSquare = uint8_t((from + to) >> 1);
                    hash ^= Zobrist::EP_KEYS[fileOf(epSquare)];
                }
            }
        }
    }

    uint8_t newCastling = castling & CASTLE_MASK[from] & CASTLE_MASK[to];
    if (newCastling != castling) {
        hash ^= Zobrist::CASTLE_KEYS[castling] ^ Zobrist::CASTLE_KEYS[newCastling];
        castling = newCastling;
    }

    sideToMove = them;
    hash ^= Zobrist::SIDE_KEY;
    if (us == BLACK) fullmove++;

    updateThreats();

    if (++historyPly < MAX_HISTORY) {
        hashHistory[historyPly] = hash;
    }
}

void Position::unmakeMove(Move m, const UndoInfo& u) {
    historyPly--;
    sideToMove = ~sideToMove;
    Color us = sideToMove;
    Color them = ~us;
    if (us == BLACK) fullmove--;

    int from = moveFrom(m);
    int to = moveTo(m);
    uint16_t flag = moveFlag(m);

    if (flag == MF_EP) {
        int capSq = to - pawnPush(us);
        // Move pawn back
        Bitboard ft = sqBB(from) | sqBB(to);
        colorBB[us] ^= ft;
        pieceBB[PAWN] ^= ft;
        board[to] = NO_PIECE;
        board[from] = makePiece(us, PAWN);
        // Restore captured pawn
        Bitboard cb = sqBB(capSq);
        colorBB[them] |= cb;
        pieceBB[PAWN] |= cb;
        board[capSq] = makePiece(them, PAWN);
    } else if (flag == MF_KCASTLE) {
        Bitboard kt = sqBB(from) | sqBB(to);
        colorBB[us] ^= kt;
        pieceBB[KING] ^= kt;
        board[to] = NO_PIECE;
        board[from] = makePiece(us, KING);
        int rFrom = (us == WHITE) ? SQ_H1 : SQ_H8;
        int rTo   = (us == WHITE) ? SQ_F1 : SQ_F8;
        Bitboard rt = sqBB(rFrom) | sqBB(rTo);
        colorBB[us] ^= rt;
        pieceBB[ROOK] ^= rt;
        board[rTo] = NO_PIECE;
        board[rFrom] = makePiece(us, ROOK);
    } else if (flag == MF_QCASTLE) {
        Bitboard kt = sqBB(from) | sqBB(to);
        colorBB[us] ^= kt;
        pieceBB[KING] ^= kt;
        board[to] = NO_PIECE;
        board[from] = makePiece(us, KING);
        int rFrom = (us == WHITE) ? SQ_A1 : SQ_A8;
        int rTo   = (us == WHITE) ? SQ_D1 : SQ_D8;
        Bitboard rt = sqBB(rFrom) | sqBB(rTo);
        colorBB[us] ^= rt;
        pieceBB[ROOK] ^= rt;
        board[rTo] = NO_PIECE;
        board[rFrom] = makePiece(us, ROOK);
    } else {
        if (isPromotion(m)) {
            PieceType promo = promoPiece(m);
            Bitboard tb = sqBB(to);
            colorBB[us] ^= tb;
            pieceBB[promo] ^= tb;
            board[to] = NO_PIECE;
            Bitboard fb = sqBB(from);
            colorBB[us] |= fb;
            pieceBB[PAWN] |= fb;
            board[from] = makePiece(us, PAWN);
        } else {
            PieceType pt = pieceType(board[to]);
            Bitboard ft = sqBB(from) | sqBB(to);
            colorBB[us] ^= ft;
            pieceBB[pt] ^= ft;
            board[to] = NO_PIECE;
            board[from] = makePiece(us, pt);
        }

        if (u.captured != NO_PIECE_TYPE) {
            Bitboard tb = sqBB(to);
            colorBB[them] |= tb;
            pieceBB[u.captured] |= tb;
            board[to] = makePiece(them, u.captured);
        }
    }

    hash = u.hash;
    pawnHash = u.pawnHash;
    nonPawnHash[0] = u.nonPawnHash[0];
    nonPawnHash[1] = u.nonPawnHash[1];
    minorHash = u.minorHash;
    majorHash = u.majorHash;
    checkers = u.checkers;
    blockersForKing[0] = u.blockersForKing[0];
    blockersForKing[1] = u.blockersForKing[1];
    pinners[0] = u.pinners[0];
    pinners[1] = u.pinners[1];
    castling = u.castling;
    epSquare = u.epSquare;
    halfmove = u.halfmove;
    phase = u.phase;
    psqt = u.psqt;
}

void Position::makeNullMove(UndoInfo& u) {
    u.hash = hash;
    u.epSquare = epSquare;
    u.halfmove = halfmove;
    u.checkers = checkers;

    if (epSquare != SQ_NONE) {
        hash ^= Zobrist::EP_KEYS[fileOf(epSquare)];
        epSquare = SQ_NONE;
    }
    sideToMove = ~sideToMove;
    hash ^= Zobrist::SIDE_KEY;
    halfmove++;
    checkers = 0;

    if (++historyPly < MAX_HISTORY) {
        hashHistory[historyPly] = hash;
    }
}

void Position::unmakeNullMove(const UndoInfo& u) {
    historyPly--;
    sideToMove = ~sideToMove;
    hash = u.hash;
    epSquare = u.epSquare;
    halfmove = u.halfmove;
    checkers = u.checkers;
}

bool Position::isLegal(Move m) const {
    Color us = sideToMove;
    Color them = ~us;
    int from = moveFrom(m);
    int to = moveTo(m);
    int ksq = kingSq(us);
    uint16_t flag = moveFlag(m);

    if (flag == MF_EP) {
        int capSq = to - pawnPush(us);
        Bitboard occ = (occupied() ^ sqBB(from) ^ sqBB(capSq)) | sqBB(to);
        if (checkers) {
            Bitboard enemyPawns = pieces(them, PAWN) ^ sqBB(capSq);
            if (Attacks::pawnAttacks(us, ksq) & enemyPawns) return false;
            if (Attacks::knightAttacks(ksq) & pieces(them, KNIGHT)) return false;
        }
        return !(Attacks::rookAttacks(ksq, occ) & pieces(them, ROOK, QUEEN))
            && !(Attacks::bishopAttacks(ksq, occ) & pieces(them, BISHOP, QUEEN));
    }

    if (from == ksq) {
        if (flag == MF_KCASTLE) {
            if (checkers) return false;
            int mid = (us == WHITE) ? SQ_F1 : SQ_F8;
            return !isSquareAttacked(mid, them) && !isSquareAttacked(to, them);
        }
        if (flag == MF_QCASTLE) {
            if (checkers) return false;
            int mid = (us == WHITE) ? SQ_D1 : SQ_D8;
            return !isSquareAttacked(mid, them) && !isSquareAttacked(to, them);
        }
        return !isSquareAttacked(to, them, occupied() ^ sqBB(ksq));
    }

    if (checkers) {
        if (moreThanOne(checkers)) return false;
        int csq = lsb(checkers);
        if (!(sqBB(to) & (Attacks::BETWEEN_BB[ksq][csq] | sqBB(csq)))) return false;
        if (blockersForKing[us] & sqBB(from)) return false;
        return true;
    }

    if (blockersForKing[us] & sqBB(from)) {
        return (Attacks::LINE_BB[ksq][from] & sqBB(to)) != 0;
    }
    return true;
}

bool Position::isPseudoLegal(Move m) const {
    if (m == MOVE_NONE) return false;
    Color us = sideToMove;
    Color them = ~us;
    int from = moveFrom(m);
    int to = moveTo(m);
    if (from == to) return false;

    Piece p = board[from];
    if (p == NO_PIECE || pieceColor(p) != us) return false;

    PieceType pt = pieceType(p);
    Piece target = board[to];
    uint16_t flag = moveFlag(m);
    if (flag == 6 || flag == 7) return false;

    if (target != NO_PIECE && pieceColor(target) == us) return false;
    if (target != NO_PIECE && pieceType(target) == KING) return false;

    if (flag == MF_EP) {
        if (pt != PAWN || to != epSquare || target != NO_PIECE) return false;
        if (!(Attacks::pawnAttacks(us, from) & sqBB(to))) return false;
        int capSq = to - pawnPush(us);
        return board[capSq] == makePiece(them, PAWN);
    }

    if (flag == MF_KCASTLE) {
        if (pt != KING || checkers) return false;
        if (us == WHITE) {
            if (!(castling & CASTLE_WK) || from != SQ_E1 || to != SQ_G1) return false;
            return !(occupied() & (sqBB(SQ_F1) | sqBB(SQ_G1))) && board[SQ_H1] == W_ROOK;
        } else {
            if (!(castling & CASTLE_BK) || from != SQ_E8 || to != SQ_G8) return false;
            return !(occupied() & (sqBB(SQ_F8) | sqBB(SQ_G8))) && board[SQ_H8] == B_ROOK;
        }
    }

    if (flag == MF_QCASTLE) {
        if (pt != KING || checkers) return false;
        if (us == WHITE) {
            if (!(castling & CASTLE_WQ) || from != SQ_E1 || to != SQ_C1) return false;
            return !(occupied() & (sqBB(SQ_B1) | sqBB(SQ_C1) | sqBB(SQ_D1))) && board[SQ_A1] == W_ROOK;
        } else {
            if (!(castling & CASTLE_BQ) || from != SQ_E8 || to != SQ_C8) return false;
            return !(occupied() & (sqBB(SQ_B8) | sqBB(SQ_C8) | sqBB(SQ_D8))) && board[SQ_A8] == B_ROOK;
        }
    }

    bool capFlag = isCapture(m);
    if (capFlag != (target != NO_PIECE)) return false;

    if (isPromotion(m)) {
        if (pt != PAWN) return false;
        int promoRank = (us == WHITE) ? 7 : 0;
        if (rankOf(to) != promoRank) return false;
    } else if (pt == PAWN) {
        int promoRank = (us == WHITE) ? 7 : 0;
        if (rankOf(to) == promoRank) return false;
    }

    if (pt == PAWN) {
        int push = pawnPush(us);
        if (capFlag) {
            return (Attacks::pawnAttacks(us, from) & sqBB(to)) != 0;
        } else if (flag == MF_DOUBLE_PUSH) {
            int startRank = (us == WHITE) ? 1 : 6;
            return rankOf(from) == startRank && to == from + 2 * push && board[from + push] == NO_PIECE;
        } else {
            return to == from + push;
        }
    }

    if (flag != MF_QUIET && flag != MF_CAPTURE) return false;

    Bitboard att = Attacks::pieceAttacks(pt, from, occupied());
    return (att & sqBB(to)) != 0;
}

bool Position::givesCheck(Move m) const {
    Color us = sideToMove;
    Color them = ~us;
    int from = moveFrom(m);
    int to = moveTo(m);
    int eksq = kingSq(them);
    uint16_t flag = moveFlag(m);
    PieceType pt = pieceType(board[from]);

    // Direct check (zero-PEXT ray + between test)
    PieceType movedPt = isPromotion(m) ? promoPiece(m) : pt;
    Bitboard occ = (occupied() ^ sqBB(from)) | sqBB(to);

    if (movedPt == PAWN) {
        if (Attacks::pawnAttacks(us, to) & sqBB(eksq)) return true;
    } else if (movedPt == KNIGHT) {
        if (Attacks::knightAttacks(to) & sqBB(eksq)) return true;
    } else if (movedPt == BISHOP) {
        if ((Attacks::BISHOP_RAYS[eksq] & sqBB(to)) && !(Attacks::BETWEEN_BB[eksq][to] & occ)) return true;
    } else if (movedPt == ROOK) {
        if ((Attacks::ROOK_RAYS[eksq] & sqBB(to)) && !(Attacks::BETWEEN_BB[eksq][to] & occ)) return true;
    } else if (movedPt == QUEEN) {
        if (((Attacks::ROOK_RAYS[eksq] | Attacks::BISHOP_RAYS[eksq]) & sqBB(to)) && !(Attacks::BETWEEN_BB[eksq][to] & occ)) return true;
    }

    // Discovered check
    if ((blockersForKing[them] & sqBB(from)) && !(Attacks::LINE_BB[eksq][from] & sqBB(to))) {
        return true;
    }

    // Special moves
    if (flag == MF_EP) {
        int capSq = to - pawnPush(us);
        occ ^= sqBB(capSq);
        return (Attacks::rookAttacks(eksq, occ) & pieces(us, ROOK, QUEEN))
            || (Attacks::bishopAttacks(eksq, occ) & pieces(us, BISHOP, QUEEN));
    }
    if (flag == MF_KCASTLE) {
        int rFrom = (us == WHITE) ? SQ_H1 : SQ_H8;
        int rTo   = (us == WHITE) ? SQ_F1 : SQ_F8;
        occ = (occ ^ sqBB(rFrom)) | sqBB(rTo);
        return (Attacks::ROOK_RAYS[eksq] & sqBB(rTo)) && !(Attacks::BETWEEN_BB[eksq][rTo] & occ);
    }
    if (flag == MF_QCASTLE) {
        int rFrom = (us == WHITE) ? SQ_A1 : SQ_A8;
        int rTo   = (us == WHITE) ? SQ_D1 : SQ_D8;
        occ = (occ ^ sqBB(rFrom)) | sqBB(rTo);
        return (Attacks::ROOK_RAYS[eksq] & sqBB(rTo)) && !(Attacks::BETWEEN_BB[eksq][rTo] & occ);
    }

    return false;
}

bool Position::see(Move m, int threshold) const {
    int from = moveFrom(m);
    int to = moveTo(m);
    uint16_t flag = moveFlag(m);

    if (flag == MF_KCASTLE || flag == MF_QCASTLE) return 0 >= threshold;

    PieceType nextVictim = isPromotion(m) ? promoPiece(m) : pieceType(board[from]);
    int value = 0;
    if (flag == MF_EP) {
        value = SEE_VALUES[PAWN];
    } else if (board[to] != NO_PIECE) {
        value = SEE_VALUES[pieceType(board[to])];
    }
    if (isPromotion(m)) {
        value += SEE_VALUES[nextVictim] - SEE_VALUES[PAWN];
    }

    int balance = value - threshold;
    if (balance < 0) return false;

    balance -= SEE_VALUES[nextVictim];
    if (balance >= 0) return true;

    Bitboard occ = (occupied() ^ sqBB(from)) | sqBB(to);
    if (flag == MF_EP) occ ^= sqBB(to - pawnPush(sideToMove));

    Bitboard bishops = pieceBB[BISHOP] | pieceBB[QUEEN];
    Bitboard rooks   = pieceBB[ROOK]   | pieceBB[QUEEN];
    Bitboard attackers = (Attacks::pawnAttacks(BLACK, to) & pieces(WHITE, PAWN))
                       | (Attacks::pawnAttacks(WHITE, to) & pieces(BLACK, PAWN))
                       | (Attacks::knightAttacks(to) & pieceBB[KNIGHT])
                       | (Attacks::kingAttacks(to) & pieceBB[KING]);
    if (Attacks::BISHOP_RAYS[to] & bishops) attackers |= Attacks::bishopAttacks(to, occ) & bishops;
    if (Attacks::ROOK_RAYS[to]   & rooks)   attackers |= Attacks::rookAttacks(to, occ)   & rooks;
    attackers &= occ;

    Color stm = ~sideToMove;
    while (true) {
        Bitboard myAtt = attackers & colorBB[stm];
        if (!myAtt) break;

        // Find least valuable attacker
        PieceType pt = PAWN;
        Bitboard bb = 0;
        for (int p = PAWN; p <= KING; ++p) {
            bb = myAtt & pieceBB[p];
            if (bb) { pt = PieceType(p); break; }
        }

        stm = ~stm;
        balance = -balance - 1 - SEE_VALUES[pt];
        if (balance >= 0) {
            // If king captures and opponent still has attackers, capture is illegal
            if (pt == KING && (attackers & colorBB[stm])) {
                stm = ~stm;
            }
            break;
        }

        occ ^= sqBB(lsb(bb));
        if ((pt == PAWN || pt == BISHOP || pt == QUEEN) && (Attacks::BISHOP_RAYS[to] & bishops & occ))
            attackers |= Attacks::bishopAttacks(to, occ) & bishops;
        if ((pt == ROOK || pt == QUEEN) && (Attacks::ROOK_RAYS[to] & rooks & occ))
            attackers |= Attacks::rookAttacks(to, occ) & rooks;
        attackers &= occ;
    }

    return stm != sideToMove;
}

bool Position::isInsufficientMaterial() const {
    if (pieceBB[PAWN] | pieceBB[ROOK] | pieceBB[QUEEN]) return false;
    int minors = popcount(pieceBB[KNIGHT] | pieceBB[BISHOP]);
    if (minors <= 1) return true;
    // KB vs KB with same colored bishops
    if (minors == 2 && !pieceBB[KNIGHT]
        && popcount(pieces(WHITE, BISHOP)) == 1
        && popcount(pieces(BLACK, BISHOP)) == 1) {
        bool wLight = (pieces(WHITE, BISHOP) & LIGHT_SQUARES) != 0;
        bool bLight = (pieces(BLACK, BISHOP) & LIGHT_SQUARES) != 0;
        return wLight == bLight;
    }
    return false;
}

bool Position::isDraw(int ply) const {
    if (halfmove >= 100) {
        // Check if checkmate on 100th halfmove!
        if (!checkers) return true;
        MoveList list;
        MoveGen::generateAll(*this, list);
        for (Move m : list) {
            if (isLegal(m)) return true;
        }
        return false; // It's checkmate, not draw!
    }

    if (isInsufficientMaterial()) return true;

    int end = std::max(0, historyPly - int(halfmove));
    int reps = 0;
    for (int i = historyPly - 2; i >= end; i -= 2) {
        if (hashHistory[i] == hash) {
            // Two-fold inside search tree (including repeating root) counts as draw immediately
            if (historyPly - i <= ply) return true;
            if (++reps >= 2) return true;
        }
    }
    return false;
}

Move Position::parseUciMove(const std::string& str) const {
    if (str.size() < 4) return MOVE_NONE;
    int f1 = str[0] - 'a', r1 = str[1] - '1';
    int f2 = str[2] - 'a', r2 = str[3] - '1';
    if (f1 < 0 || f1 > 7 || r1 < 0 || r1 > 7 || f2 < 0 || f2 > 7 || r2 < 0 || r2 > 7)
        return MOVE_NONE;
    int from = makeSquare(f1, r1);
    int to = makeSquare(f2, r2);
    char promo = (str.size() >= 5) ? str[4] : 0;

    MoveList list;
    MoveGen::generateAll(*this, list);
    for (Move m : list) {
        if (moveFrom(m) == from && moveTo(m) == to && isLegal(m)) {
            if (isPromotion(m)) {
                static constexpr char PROMOS[4] = {'n', 'b', 'r', 'q'};
                if (promo == PROMOS[moveFlag(m) & 3]) return m;
            } else if (promo == 0) {
                return m;
            }
        }
    }
    return MOVE_NONE;
}
