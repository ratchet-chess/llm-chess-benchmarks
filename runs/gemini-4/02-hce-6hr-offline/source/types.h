#pragma once

#include <cstdint>
#include <cstddef>
#include <algorithm>
#include <string>

using Bitboard = uint64_t;
using Key = uint64_t;

enum Color : int {
    WHITE = 0,
    BLACK = 1,
    COLOR_NB = 2
};

constexpr Color operator~(Color c) { return Color(c ^ 1); }

enum PieceType : int {
    PAWN = 0,
    KNIGHT = 1,
    BISHOP = 2,
    ROOK = 3,
    QUEEN = 4,
    KING = 5,
    PIECE_TYPE_NB = 6,
    NO_PIECE_TYPE = 6
};

enum Piece : int {
    W_PAWN = 0, W_KNIGHT = 1, W_BISHOP = 2, W_ROOK = 3, W_QUEEN = 4, W_KING = 5,
    B_PAWN = 6, B_KNIGHT = 7, B_BISHOP = 8, B_ROOK = 9, B_QUEEN = 10, B_KING = 11,
    PIECE_NB = 12,
    NO_PIECE = 12
};

constexpr Piece makePiece(Color c, PieceType pt) { return Piece(c * 6 + pt); }
constexpr Color pieceColor(Piece p) { return Color(p >= 6); }
constexpr PieceType pieceType(Piece p) { return p == NO_PIECE ? NO_PIECE_TYPE : PieceType(p % 6); }

enum Square : int {
    SQ_A1 = 0, SQ_B1, SQ_C1, SQ_D1, SQ_E1, SQ_F1, SQ_G1, SQ_H1,
    SQ_A2, SQ_B2, SQ_C2, SQ_D2, SQ_E2, SQ_F2, SQ_G2, SQ_H2,
    SQ_A3, SQ_B3, SQ_C3, SQ_D3, SQ_E3, SQ_F3, SQ_G3, SQ_H3,
    SQ_A4, SQ_B4, SQ_C4, SQ_D4, SQ_E4, SQ_F4, SQ_G4, SQ_H4,
    SQ_A5, SQ_B5, SQ_C5, SQ_D5, SQ_E5, SQ_F5, SQ_G5, SQ_H5,
    SQ_A6, SQ_B6, SQ_C6, SQ_D6, SQ_E6, SQ_F6, SQ_G6, SQ_H6,
    SQ_A7, SQ_B7, SQ_C7, SQ_D7, SQ_E7, SQ_F7, SQ_G7, SQ_H7,
    SQ_A8, SQ_B8, SQ_C8, SQ_D8, SQ_E8, SQ_F8, SQ_G8, SQ_H8,
    SQ_NONE = 64,
    SQUARE_NB = 64
};

constexpr int fileOf(int sq) { return sq & 7; }
constexpr int rankOf(int sq) { return sq >> 3; }
constexpr int makeSquare(int f, int r) { return (r << 3) | f; }
constexpr int flipRank(int sq) { return sq ^ 56; }
constexpr int relativeRank(Color c, int r) { return c == WHITE ? r : (7 - r); }
constexpr int relativeSquare(Color c, int sq) { return c == WHITE ? sq : (sq ^ 56); }
constexpr int pawnPush(Color c) { return c == WHITE ? 8 : -8; }
constexpr Bitboard sqBB(int sq) { return Bitboard(1) << sq; }

// Castling rights bitmask
enum CastlingRight : uint8_t {
    CASTLE_NONE = 0,
    CASTLE_WK = 1,
    CASTLE_WQ = 2,
    CASTLE_BK = 4,
    CASTLE_BQ = 8,
    CASTLE_ALL = 15
};

// Move encoding (16-bit):
// bits 0..5   : from square (0..63)
// bits 6..11  : to square (0..63)
// bits 12..15 : flags
//   0  = quiet
//   1  = double pawn push
//   2  = king castle
//   3  = queen castle
//   4  = capture
//   5  = en passant capture
//   8  = knight promo (quiet)
//   9  = bishop promo (quiet)
//   10 = rook promo (quiet)
//   11 = queen promo (quiet)
//   12 = knight promo capture
//   13 = bishop promo capture
//   14 = rook promo capture
//   15 = queen promo capture
using Move = uint16_t;

constexpr Move MOVE_NONE = 0;

enum MoveFlag : uint16_t {
    MF_QUIET = 0,
    MF_DOUBLE_PUSH = 1,
    MF_KCASTLE = 2,
    MF_QCASTLE = 3,
    MF_CAPTURE = 4,
    MF_EP = 5,
    MF_PROMO_N = 8,
    MF_PROMO_B = 9,
    MF_PROMO_R = 10,
    MF_PROMO_Q = 11,
    MF_CAP_PROMO_N = 12,
    MF_CAP_PROMO_B = 13,
    MF_CAP_PROMO_R = 14,
    MF_CAP_PROMO_Q = 15
};

constexpr Move makeMove(int from, int to, uint16_t flag = MF_QUIET) {
    return Move((from & 63) | ((to & 63) << 6) | (flag << 12));
}

constexpr int moveFrom(Move m) { return m & 63; }
constexpr int moveTo(Move m) { return (m >> 6) & 63; }
constexpr uint16_t moveFlag(Move m) { return m >> 12; }
constexpr bool isCapture(Move m) { return (m & 0x4000) != 0; }
constexpr bool isPromotion(Move m) { return (m & 0x8000) != 0; }
constexpr bool isTactical(Move m) { return (m & 0xC000) != 0; }
constexpr bool isEnPassant(Move m) { return moveFlag(m) == MF_EP; }
constexpr bool isCastle(Move m) { uint16_t f = moveFlag(m); return f == MF_KCASTLE || f == MF_QCASTLE; }
constexpr PieceType promoPiece(Move m) { return PieceType((moveFlag(m) & 3) + KNIGHT); }

// Tapered evaluation score packing (MG in low 16 bits, EG in high 16 bits)
using Score = int32_t;

constexpr Score S(int mg, int eg) {
    return int32_t((uint32_t)eg << 16) + mg;
}

constexpr int mgScore(Score s) {
    return int16_t(uint16_t(s));
}

constexpr int egScore(Score s) {
    return int16_t(uint16_t((uint32_t(s) + 0x8000u) >> 16));
}

// Search score bounds
constexpr int MAX_PLY = 128;
constexpr int MAX_MOVES = 256;
constexpr int SCORE_NONE = 32001;
constexpr int SCORE_INFINITE = 32000;
constexpr int SCORE_MATE = 31000;
constexpr int SCORE_MATE_IN_MAX_PLY = SCORE_MATE - MAX_PLY;
constexpr int SCORE_TB_WIN = 29000;
constexpr int SCORE_DRAW = 0;

constexpr int mateIn(int ply) { return SCORE_MATE - ply; }
constexpr int matedIn(int ply) { return -SCORE_MATE + ply; }
constexpr bool isMateScore(int s) { return s >= SCORE_MATE_IN_MAX_PLY || s <= -SCORE_MATE_IN_MAX_PLY; }

// Bitboard helpers
inline int popcount(Bitboard b) { return __builtin_popcountll(b); }
inline int lsb(Bitboard b) { return __builtin_ctzll(b); }
inline int msb(Bitboard b) { return 63 - __builtin_clzll(b); }
inline int popLsb(Bitboard& b) {
    int sq = __builtin_ctzll(b);
    b &= b - 1;
    return sq;
}
inline bool moreThanOne(Bitboard b) { return (b & (b - 1)) != 0; }

constexpr Bitboard FILE_A = 0x0101010101010101ULL;
constexpr Bitboard FILE_B = FILE_A << 1;
constexpr Bitboard FILE_C = FILE_A << 2;
constexpr Bitboard FILE_D = FILE_A << 3;
constexpr Bitboard FILE_E = FILE_A << 4;
constexpr Bitboard FILE_F = FILE_A << 5;
constexpr Bitboard FILE_G = FILE_A << 6;
constexpr Bitboard FILE_H = FILE_A << 7;

constexpr Bitboard RANK_1 = 0x00000000000000FFULL;
constexpr Bitboard RANK_2 = RANK_1 << 8;
constexpr Bitboard RANK_3 = RANK_1 << 16;
constexpr Bitboard RANK_4 = RANK_1 << 24;
constexpr Bitboard RANK_5 = RANK_1 << 32;
constexpr Bitboard RANK_6 = RANK_1 << 40;
constexpr Bitboard RANK_7 = RANK_1 << 48;
constexpr Bitboard RANK_8 = RANK_1 << 56;

constexpr Bitboard DARK_SQUARES  = 0xAA55AA55AA55AA55ULL;
constexpr Bitboard LIGHT_SQUARES = 0x55AA55AA55AA55AAULL;

constexpr Bitboard FILE_BB[8] = {
    FILE_A, FILE_B, FILE_C, FILE_D, FILE_E, FILE_F, FILE_G, FILE_H
};

constexpr Bitboard RANK_BB[8] = {
    RANK_1, RANK_2, RANK_3, RANK_4, RANK_5, RANK_6, RANK_7, RANK_8
};

constexpr Bitboard ADJACENT_FILES[8] = {
    FILE_B,
    FILE_A | FILE_C,
    FILE_B | FILE_D,
    FILE_C | FILE_E,
    FILE_D | FILE_F,
    FILE_E | FILE_G,
    FILE_F | FILE_H,
    FILE_G
};

inline std::string moveToUci(Move m) {
    if (m == MOVE_NONE) return "0000";
    int f = moveFrom(m);
    int t = moveTo(m);
    std::string s;
    s += char('a' + fileOf(f));
    s += char('1' + rankOf(f));
    s += char('a' + fileOf(t));
    s += char('1' + rankOf(t));
    if (isPromotion(m)) {
        static constexpr char PROMOS[4] = {'n', 'b', 'r', 'q'};
        s += PROMOS[moveFlag(m) & 3];
    }
    return s;
}
