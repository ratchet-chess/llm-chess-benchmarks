#pragma once

#include "types.h"
#ifdef __BMI2__
#include <immintrin.h>
#endif

namespace Attacks {

inline uint64_t pext64(uint64_t src, uint64_t mask) {
#ifdef __BMI2__
    return _pext_u64(src, mask);
#else
    uint64_t res = 0, bit = 1;
    for (uint64_t m = mask; m; m &= m - 1, bit <<= 1) {
        if (src & (m & -m)) res |= bit;
    }
    return res;
#endif
}

inline uint64_t pdep64(uint64_t src, uint64_t mask) {
#ifdef __BMI2__
    return _pdep_u64(src, mask);
#else
    uint64_t res = 0, bit = 1;
    for (uint64_t m = mask; m; m &= m - 1, bit <<= 1) {
        if (src & bit) res |= (m & -m);
    }
    return res;
#endif
}


extern Bitboard PAWN_ATTACKS[2][64];
extern Bitboard KNIGHT_ATTACKS[64];
extern Bitboard KING_ATTACKS[64];
extern Bitboard BETWEEN_BB[64][64];
extern Bitboard LINE_BB[64][64];
extern Bitboard PASSED_MASK[2][64];
extern Bitboard FORWARD_FILE[2][64];
extern Bitboard FRONT_SPAN[2][64];
extern Bitboard ROOK_RAYS[64];
extern Bitboard BISHOP_RAYS[64];
extern uint8_t SQUARE_DIST[64][64];
extern uint8_t MANHATTAN_DIST[64][64];

extern Bitboard ROOK_MASKS[64];
extern uint32_t ROOK_OFFSETS[64];
extern Bitboard ROOK_TABLE[102400];

extern Bitboard BISHOP_MASKS[64];
extern uint32_t BISHOP_OFFSETS[64];
extern Bitboard BISHOP_TABLE[5248];

void init();

inline Bitboard pawnAttacks(Color c, int sq) {
    return PAWN_ATTACKS[c][sq];
}

inline Bitboard pawnAttacksBB(Color c, Bitboard pawns) {
    if (c == WHITE) {
        return ((pawns & ~FILE_A) << 7) | ((pawns & ~FILE_H) << 9);
    } else {
        return ((pawns & ~FILE_H) >> 7) | ((pawns & ~FILE_A) >> 9);
    }
}

inline Bitboard knightAttacks(int sq) {
    return KNIGHT_ATTACKS[sq];
}

inline Bitboard kingAttacks(int sq) {
    return KING_ATTACKS[sq];
}

inline Bitboard bishopAttacks(int sq, Bitboard occ) {
    return BISHOP_TABLE[BISHOP_OFFSETS[sq] + pext64(occ, BISHOP_MASKS[sq])];
}

inline Bitboard rookAttacks(int sq, Bitboard occ) {
    return ROOK_TABLE[ROOK_OFFSETS[sq] + pext64(occ, ROOK_MASKS[sq])];
}

inline Bitboard queenAttacks(int sq, Bitboard occ) {
    return bishopAttacks(sq, occ) | rookAttacks(sq, occ);
}

inline Bitboard pieceAttacks(PieceType pt, int sq, Bitboard occ) {
    switch (pt) {
        case KNIGHT: return knightAttacks(sq);
        case BISHOP: return bishopAttacks(sq, occ);
        case ROOK:   return rookAttacks(sq, occ);
        case QUEEN:  return queenAttacks(sq, occ);
        case KING:   return kingAttacks(sq);
        default:     return 0;
    }
}

} // namespace Attacks
