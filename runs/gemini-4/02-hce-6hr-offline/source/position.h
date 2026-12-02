#pragma once

#include "types.h"
#include "attacks.h"
#include "zobrist.h"
#include <string>

struct UndoInfo {
    Key hash;
    Key pawnHash;
    Key nonPawnHash[2];
    Key minorHash;
    Key majorHash;
    Bitboard checkers;
    Bitboard blockersForKing[2];
    Bitboard pinners[2];
    uint8_t castling;
    uint8_t epSquare;
    uint8_t halfmove;
    PieceType captured;
    int phase;
    Score psqt;
};

struct MoveList {
    Move moves[MAX_MOVES];
    int count = 0;

    void push(Move m) { moves[count++] = m; }
    Move* begin() { return moves; }
    Move* end() { return moves + count; }
    const Move* begin() const { return moves; }
    const Move* end() const { return moves + count; }
};

constexpr int PHASE_WEIGHT[6] = {0, 1, 1, 2, 4, 0};

class Position {
public:
    Bitboard colorBB[2] = {};
    Bitboard pieceBB[6] = {};
    Piece board[64] = {};

    Color sideToMove = WHITE;
    uint8_t castling = 0;
    uint8_t epSquare = SQ_NONE;
    uint8_t halfmove = 0;
    int fullmove = 1;
    int phase = 0;
    Score psqt = 0;

    static Score psqtTable[2][6][64];
    static bool  psqtInited;

    inline int fastEval() const {
        int ph = std::min(phase, 24);
        int e = (mgScore(psqt) * ph + egScore(psqt) * (24 - ph)) / 24;
        return (sideToMove == WHITE) ? e : -e;
    }

    Key hash = 0;
    Key pawnHash = 0;
    Key nonPawnHash[2] = {0, 0};
    Key minorHash = 0;
    Key majorHash = 0;

    Bitboard checkers = 0;
    Bitboard blockersForKing[2] = {0, 0};
    Bitboard pinners[2] = {0, 0};

    // Repetition history
    static constexpr int MAX_HISTORY = 1024;
    Key hashHistory[MAX_HISTORY] = {};
    int historyPly = 0;

    Position() { clear(); }

    void clear();
    bool setFen(const std::string& fen);
    std::string toFen() const;

    Bitboard occupied() const { return colorBB[WHITE] | colorBB[BLACK]; }
    Bitboard pieces(Color c) const { return colorBB[c]; }
    Bitboard pieces(PieceType pt) const { return pieceBB[pt]; }
    Bitboard pieces(Color c, PieceType pt) const { return colorBB[c] & pieceBB[pt]; }
    Bitboard pieces(PieceType pt1, PieceType pt2) const { return pieceBB[pt1] | pieceBB[pt2]; }
    Bitboard pieces(Color c, PieceType pt1, PieceType pt2) const { return colorBB[c] & (pieceBB[pt1] | pieceBB[pt2]); }

    int kingSq(Color c) const { return lsb(pieces(c, KING)); }
    bool inCheck() const { return checkers != 0; }
    bool hasNonPawnMaterial(Color c) const {
        return (colorBB[c] & ~(pieceBB[PAWN] | pieceBB[KING])) != 0;
    }

    void updateSliderBlockers(Color c);
    void updateThreats();

    Bitboard attackersTo(int sq, Bitboard occ) const;
    Bitboard attackersTo(int sq, Bitboard occ, Color byColor) const;
    bool isSquareAttacked(int sq, Color byColor) const;
    bool isSquareAttacked(int sq, Color byColor, Bitboard occ) const;

    void makeMove(Move m, UndoInfo& u);
    void unmakeMove(Move m, const UndoInfo& u);
    void makeNullMove(UndoInfo& u);
    void unmakeNullMove(const UndoInfo& u);

    bool isPseudoLegal(Move m) const;
    bool isLegal(Move m) const;
    bool givesCheck(Move m) const;
    bool see(Move m, int threshold = 0) const;
    bool isDraw(int ply) const;
    bool isInsufficientMaterial() const;

    Move parseUciMove(const std::string& str) const;
    inline Key keyAfter(Move m) const {
        Key k = hash ^ Zobrist::SIDE_KEY;
        int from = moveFrom(m);
        int to = moveTo(m);
        PieceType pt = pieceType(board[from]);
        Color us = sideToMove;
        k ^= Zobrist::PIECE_KEYS[us][pt][from] ^ Zobrist::PIECE_KEYS[us][pt][to];
        if (board[to] != NO_PIECE) {
            k ^= Zobrist::PIECE_KEYS[~us][pieceType(board[to])][to];
        }
        return k;
    }

private:
    void putPiece(Color c, PieceType pt, int sq);
    void removePiece(Color c, PieceType pt, int sq);
    void movePiece(Color c, PieceType pt, int from, int to);
};
