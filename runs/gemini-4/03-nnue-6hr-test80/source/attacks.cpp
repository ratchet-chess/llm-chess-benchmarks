#include "attacks.h"
#include <cstdlib>

namespace Attacks {

Bitboard PAWN_ATTACKS[2][64];
Bitboard KNIGHT_ATTACKS[64];
Bitboard KING_ATTACKS[64];
Bitboard BETWEEN_BB[64][64];
Bitboard LINE_BB[64][64];
Bitboard PASSED_MASK[2][64];
Bitboard FORWARD_FILE[2][64];
Bitboard FRONT_SPAN[2][64];
Bitboard ROOK_RAYS[64];
Bitboard BISHOP_RAYS[64];
uint8_t SQUARE_DIST[64][64];
uint8_t MANHATTAN_DIST[64][64];

Bitboard ROOK_MASKS[64];
uint32_t ROOK_OFFSETS[64];
Bitboard ROOK_TABLE[102400];

Bitboard BISHOP_MASKS[64];
uint32_t BISHOP_OFFSETS[64];
Bitboard BISHOP_TABLE[5248];

namespace {

Bitboard rookMask(int sq) {
    Bitboard mask = 0;
    int r = rankOf(sq), f = fileOf(sq);
    for (int rr = r + 1; rr <= 6; ++rr) mask |= sqBB(makeSquare(f, rr));
    for (int rr = r - 1; rr >= 1; --rr) mask |= sqBB(makeSquare(f, rr));
    for (int ff = f + 1; ff <= 6; ++ff) mask |= sqBB(makeSquare(ff, r));
    for (int ff = f - 1; ff >= 1; --ff) mask |= sqBB(makeSquare(ff, r));
    return mask;
}

Bitboard bishopMask(int sq) {
    Bitboard mask = 0;
    int r = rankOf(sq), f = fileOf(sq);
    for (int rr = r + 1, ff = f + 1; rr <= 6 && ff <= 6; ++rr, ++ff) mask |= sqBB(makeSquare(ff, rr));
    for (int rr = r + 1, ff = f - 1; rr <= 6 && ff >= 1; ++rr, --ff) mask |= sqBB(makeSquare(ff, rr));
    for (int rr = r - 1, ff = f + 1; rr >= 1 && ff <= 6; --rr, ++ff) mask |= sqBB(makeSquare(ff, rr));
    for (int rr = r - 1, ff = f - 1; rr >= 1 && ff >= 1; --rr, --ff) mask |= sqBB(makeSquare(ff, rr));
    return mask;
}

Bitboard rookAttacksSlow(int sq, Bitboard occ) {
    Bitboard att = 0;
    int r = rankOf(sq), f = fileOf(sq);
    for (int rr = r + 1; rr <= 7; ++rr) {
        Bitboard b = sqBB(makeSquare(f, rr));
        att |= b;
        if (occ & b) break;
    }
    for (int rr = r - 1; rr >= 0; --rr) {
        Bitboard b = sqBB(makeSquare(f, rr));
        att |= b;
        if (occ & b) break;
    }
    for (int ff = f + 1; ff <= 7; ++ff) {
        Bitboard b = sqBB(makeSquare(ff, r));
        att |= b;
        if (occ & b) break;
    }
    for (int ff = f - 1; ff >= 0; --ff) {
        Bitboard b = sqBB(makeSquare(ff, r));
        att |= b;
        if (occ & b) break;
    }
    return att;
}

Bitboard bishopAttacksSlow(int sq, Bitboard occ) {
    Bitboard att = 0;
    int r = rankOf(sq), f = fileOf(sq);
    for (int rr = r + 1, ff = f + 1; rr <= 7 && ff <= 7; ++rr, ++ff) {
        Bitboard b = sqBB(makeSquare(ff, rr));
        att |= b;
        if (occ & b) break;
    }
    for (int rr = r + 1, ff = f - 1; rr <= 7 && ff >= 0; ++rr, --ff) {
        Bitboard b = sqBB(makeSquare(ff, rr));
        att |= b;
        if (occ & b) break;
    }
    for (int rr = r - 1, ff = f + 1; rr >= 0 && ff <= 7; --rr, ++ff) {
        Bitboard b = sqBB(makeSquare(ff, rr));
        att |= b;
        if (occ & b) break;
    }
    for (int rr = r - 1, ff = f - 1; rr >= 0 && ff >= 0; --rr, --ff) {
        Bitboard b = sqBB(makeSquare(ff, rr));
        att |= b;
        if (occ & b) break;
    }
    return att;
}

} // namespace

void init() {
    for (int sq = 0; sq < 64; ++sq) {
        Bitboard b = sqBB(sq);
        PAWN_ATTACKS[WHITE][sq] = ((b & ~FILE_A) << 7) | ((b & ~FILE_H) << 9);
        PAWN_ATTACKS[BLACK][sq] = ((b & ~FILE_H) >> 7) | ((b & ~FILE_A) >> 9);

        Bitboard n = 0;
        int r = rankOf(sq), f = fileOf(sq);
        static constexpr int NDR[8] = {-2,-2,-1,-1, 1, 1, 2, 2};
        static constexpr int NDF[8] = {-1, 1,-2, 2,-2, 2,-1, 1};
        for (int i = 0; i < 8; ++i) {
            int rr = r + NDR[i], ff = f + NDF[i];
            if (rr >= 0 && rr < 8 && ff >= 0 && ff < 8)
                n |= sqBB(makeSquare(ff, rr));
        }
        KNIGHT_ATTACKS[sq] = n;

        Bitboard k = 0;
        for (int dr = -1; dr <= 1; ++dr) {
            for (int df = -1; df <= 1; ++df) {
                if (dr == 0 && df == 0) continue;
                int rr = r + dr, ff = f + df;
                if (rr >= 0 && rr < 8 && ff >= 0 && ff < 8)
                    k |= sqBB(makeSquare(ff, rr));
            }
        }
        KING_ATTACKS[sq] = k;

        // Forward files, passed pawn masks, front spans
        Bitboard wf = 0, bf = 0;
        for (int rr = r + 1; rr < 8; ++rr) wf |= sqBB(makeSquare(f, rr));
        for (int rr = r - 1; rr >= 0; --rr) bf |= sqBB(makeSquare(f, rr));
        FORWARD_FILE[WHITE][sq] = wf;
        FORWARD_FILE[BLACK][sq] = bf;

        Bitboard wp = wf, bp = bf;
        if (f > 0) {
            for (int rr = r + 1; rr < 8; ++rr) wp |= sqBB(makeSquare(f - 1, rr));
            for (int rr = r - 1; rr >= 0; --rr) bp |= sqBB(makeSquare(f - 1, rr));
        }
        if (f < 7) {
            for (int rr = r + 1; rr < 8; ++rr) wp |= sqBB(makeSquare(f + 1, rr));
            for (int rr = r - 1; rr >= 0; --rr) bp |= sqBB(makeSquare(f + 1, rr));
        }
        PASSED_MASK[WHITE][sq] = wp;
        PASSED_MASK[BLACK][sq] = bp;
        FRONT_SPAN[WHITE][sq] = wp;
        FRONT_SPAN[BLACK][sq] = bp;
    }

    // PEXT slider tables
    uint32_t rOff = 0, bOff = 0;
    for (int sq = 0; sq < 64; ++sq) {
        Bitboard rm = rookMask(sq);
        ROOK_MASKS[sq] = rm;
        ROOK_OFFSETS[sq] = rOff;
        uint32_t rSize = 1u << popcount(rm);
        for (uint32_t idx = 0; idx < rSize; ++idx) {
            Bitboard occ = _pdep_u64(idx, rm);
            ROOK_TABLE[rOff + idx] = rookAttacksSlow(sq, occ);
        }
        rOff += rSize;

        Bitboard bm = bishopMask(sq);
        BISHOP_MASKS[sq] = bm;
        BISHOP_OFFSETS[sq] = bOff;
        uint32_t bSize = 1u << popcount(bm);
        for (uint32_t idx = 0; idx < bSize; ++idx) {
            Bitboard occ = _pdep_u64(idx, bm);
            BISHOP_TABLE[bOff + idx] = bishopAttacksSlow(sq, occ);
        }
        bOff += bSize;
    }

    // Empty-board slider rays & distance tables
    for (int s1 = 0; s1 < 64; ++s1) {
        ROOK_RAYS[s1]   = rookAttacks(s1, 0);
        BISHOP_RAYS[s1] = bishopAttacks(s1, 0);
    }

    for (int s1 = 0; s1 < 64; ++s1) {
        for (int s2 = 0; s2 < 64; ++s2) {
            int df = std::abs(fileOf(s1) - fileOf(s2));
            int dr = std::abs(rankOf(s1) - rankOf(s2));
            SQUARE_DIST[s1][s2] = uint8_t(std::max(df, dr));
            MANHATTAN_DIST[s1][s2] = uint8_t(df + dr);
            BETWEEN_BB[s1][s2] = 0;
            LINE_BB[s1][s2] = 0;
            if (s1 == s2) continue;

            if (ROOK_RAYS[s1] & sqBB(s2)) {
                LINE_BB[s1][s2] = (ROOK_RAYS[s1] & ROOK_RAYS[s2]) | sqBB(s1) | sqBB(s2);
                BETWEEN_BB[s1][s2] = rookAttacks(s1, sqBB(s2)) & rookAttacks(s2, sqBB(s1));
            } else if (BISHOP_RAYS[s1] & sqBB(s2)) {
                LINE_BB[s1][s2] = (BISHOP_RAYS[s1] & BISHOP_RAYS[s2]) | sqBB(s1) | sqBB(s2);
                BETWEEN_BB[s1][s2] = bishopAttacks(s1, sqBB(s2)) & bishopAttacks(s2, sqBB(s1));
            }
        }
    }
}

} // namespace Attacks
