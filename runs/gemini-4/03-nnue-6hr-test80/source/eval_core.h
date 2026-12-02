#pragma once

#include "position.h"
#include "attacks.h"
#include "zobrist.h"
#include "eval_weights.h"
#include <algorithm>
#include <cstdlib>
#include <cstring>

#ifdef SEARCH_PROFILE
#include "tools/search_profile_data.h"
#endif

struct EvalTrace {
    int16_t linear[EvalIdx::LINEAR_COUNT] = {};
    int16_t ks[2][EvalIdx::KS_COUNT] = {};
    int16_t cx[EvalIdx::CX_COUNT] = {};
    int phase = 0;
    int scaleWhite = 128;
    int scaleBlack = 128;
    int mopUp = 0;
    int stm = WHITE;
};

namespace EvalCore {

struct PawnKingEntry {
    Bitboard passed[2];
    uint32_t key32;
    Score    score;
    Score    egDistScore;
    int16_t  ksPawn[2];
};
static_assert(sizeof(PawnKingEntry) == 32);

struct EvalCacheEntry {
    uint32_t key32;
    int16_t  eval;
    uint16_t valid;
};
static_assert(sizeof(EvalCacheEntry) == 8);

constexpr size_t PK_HASH_SIZE = 32768;
constexpr size_t PK_HASH_MASK = PK_HASH_SIZE - 1;
constexpr size_t EC_HASH_SIZE = 65536;
constexpr size_t EC_HASH_MASK = EC_HASH_SIZE - 1;

#ifdef TOOL_MULTITHREAD
inline thread_local PawnKingEntry  g_pkTable[PK_HASH_SIZE];
inline thread_local EvalCacheEntry g_evalCache[EC_HASH_SIZE];
#else
inline PawnKingEntry  g_pkTable[PK_HASH_SIZE];
inline EvalCacheEntry g_evalCache[EC_HASH_SIZE];
#endif

inline Score FOLDED_OKB[2 * EvalIdx::KING_BUCKETS][6][64];
inline Score FOLDED_EKB[2 * EvalIdx::KING_BUCKETS][6][64];
inline bool  g_tablesInited = false;

inline void initTables(const Score* L) {
    for (int f = 0; f < 2; ++f) {
        int flip = f ? 7 : 0;
        for (int kb = 0; kb < EvalIdx::KING_BUCKETS; ++kb) {
            int idx = f * EvalIdx::KING_BUCKETS + kb;
            for (int pt = 0; pt < 6; ++pt) {
                Score mat = (pt < KING) ? L[EvalIdx::MAT_BASE + pt] : Score(0);
                for (int sq = 0; sq < 64; ++sq) {
                    FOLDED_OKB[idx][pt][sq] = mat
                        + L[EvalIdx::PSQT_BASE + pt * 64 + sq]
                        + L[EvalIdx::PSQT_OKB_BASE + (kb * 6 + pt) * 64 + (sq ^ flip)];
                    FOLDED_EKB[idx][pt][sq] =
                        L[EvalIdx::PSQT_EKB_BASE + (kb * 6 + pt) * 64 + (sq ^ flip)];
                }
            }
        }
    }
    g_tablesInited = true;
}

inline void clearPawnTable() {
    std::memset(g_pkTable, 0, sizeof(g_pkTable));
    std::memset(g_evalCache, 0, sizeof(g_evalCache));
}

template<Color C>
inline Bitboard pawnFillFront(Bitboard b) {
    if constexpr (C == WHITE) {
        b |= b << 8;
        b |= b << 16;
        b |= b << 32;
        return b;
    } else {
        b |= b >> 8;
        b |= b >> 16;
        b |= b >> 32;
        return b;
    }
}

template<Color C>
inline Bitboard pawnAttacksInline(Bitboard pawns) {
    if constexpr (C == WHITE) {
        return ((pawns & ~FILE_A) << 7) | ((pawns & ~FILE_H) << 9);
    } else {
        return ((pawns & ~FILE_H) >> 7) | ((pawns & ~FILE_A) >> 9);
    }
}

inline int cornerDist(int sq, bool lightCorner) {
    int f = fileOf(sq), r = rankOf(sq);
    if (lightCorner) return std::min(f + (7 - r), (7 - f) + r);
    return std::min(f + r, (7 - f) + (7 - r));
}

inline int centerManhattan(int sq) {
    int f = fileOf(sq), r = rankOf(sq);
    return std::max(3 - f, f - 4) + std::max(3 - r, r - 4);
}

inline int kingBucket(Color us, int ksq) {
    int r = relativeRank(us, rankOf(ksq));
    int f = fileOf(ksq);
    int mf = (f < 4) ? (7 - f) : f; // 4..7
    if (r <= 1) {
        if (mf >= 6) return 0; // g/h ranks 1-2
        if (mf == 5) return 1; // f ranks 1-2
        return 2;              // d/e ranks 1-2
    }
    if (r <= 3) {
        return (mf >= 6) ? 3 : 4; // wing vs center ranks 3-4
    }
    return 5; // advanced king ranks 5-8
}

inline int computeScaleFast(const Position& pos, Color strong,
                            const int pawnCount[2], const int nCount[2],
                            const int bCount[2], const int rCount[2], const int qCount[2]) {
    Color weak = ~strong;
    int strongPawns = pawnCount[strong];
    int weakPawns   = pawnCount[weak];

    if (pos.phase > 10 && strongPawns >= 2) return 128;

    int scale = 128;

    if (bCount[WHITE] == 1 && bCount[BLACK] == 1) {
        bool wLight = (pos.pieces(WHITE, BISHOP) & LIGHT_SQUARES) != 0;
        bool bLight = (pos.pieces(BLACK, BISHOP) & LIGHT_SQUARES) != 0;
        if (wLight != bLight) {
            if (nCount[WHITE] == 0 && nCount[BLACK] == 0 &&
                rCount[WHITE] == 0 && rCount[BLACK] == 0 &&
                qCount[WHITE] == 0 && qCount[BLACK] == 0) {
                scale = (strongPawns == 1) ? 36 : (strongPawns - weakPawns <= 1 ? 54 : 76);
            } else if (pos.phase <= 10) {
                scale = 104;
            }
        }
    }

    int strongNpm = nCount[strong] * 320 + bCount[strong] * 330 + rCount[strong] * 500 + qCount[strong] * 950;
    int weakNpm   = nCount[weak]   * 320 + bCount[weak]   * 330 + rCount[weak]   * 500 + qCount[weak]   * 950;

    if (strongPawns == 0) {
        if (strongNpm <= 400) return 0;
        if (strongNpm == 640 && nCount[strong] == 2) {
            return (weakNpm == 0 && weakPawns == 0) ? 0 : 16;
        }
        if (strongNpm - weakNpm <= 350) {
            scale = std::min(scale, weakPawns == 0 ? 12 : 28);
        } else if (moreThanOne(pos.pieces(weak))) {
            scale = std::min(scale, 84);
        }
    } else {
        if (strongNpm == 330 && bCount[strong] == 1 && weakNpm == 0) {
            Bitboard sp = pos.pieces(strong, PAWN);
            bool allA = (sp & ~FILE_A) == 0;
            bool allH = (sp & ~FILE_H) == 0;
            if (allA || allH) {
                int promoSq = (strong == WHITE) ? (allA ? SQ_A8 : SQ_H8) : (allA ? SQ_A1 : SQ_H1);
                bool promoLight = (sqBB(promoSq) & LIGHT_SQUARES) != 0;
                bool bishLight  = (pos.pieces(strong, BISHOP) & LIGHT_SQUARES) != 0;
                if (promoLight != bishLight && Attacks::SQUARE_DIST[pos.kingSq(weak)][promoSq] <= 1) {
                    return 8;
                }
            }
        }
        if (strongPawns == 1) {
            if (nCount[WHITE] + bCount[WHITE] == 1 && nCount[BLACK] + bCount[BLACK] == 1 &&
                rCount[WHITE] + rCount[BLACK] + qCount[WHITE] + qCount[BLACK] == 0) {
                scale = std::min(scale, 56);
            } else if (rCount[WHITE] == 1 && rCount[BLACK] == 1 &&
                       nCount[WHITE] + nCount[BLACK] + bCount[WHITE] + bCount[BLACK] + qCount[WHITE] + qCount[BLACK] == 0) {
                scale = std::min(scale, weakPawns == 0 ? 110 : 62);
            } else if (strongNpm == weakNpm && strongNpm > 0) {
                scale = std::min(scale, 88);
            } else if (strongNpm > weakNpm && strongNpm - weakNpm <= 250) {
                scale = std::min(scale, 92);
            }
        }
    }

    if (rCount[WHITE] == 1 && rCount[BLACK] == 1 &&
        nCount[WHITE] + nCount[BLACK] + bCount[WHITE] + bCount[BLACK] + qCount[WHITE] + qCount[BLACK] == 0) {
        if (strongPawns == weakPawns && strongPawns >= 2) {
            scale = std::min(scale, 104);
        } else if (strongPawns == weakPawns + 1 && strongPawns >= 2) {
            Bitboard allP = pos.pieces(WHITE, PAWN) | pos.pieces(BLACK, PAWN);
            bool bothF = ((allP & (FILE_A | FILE_B | FILE_C)) != 0) && ((allP & (FILE_F | FILE_G | FILE_H)) != 0);
            if (!bothF) scale = std::min(scale, 104);
        }
    } else if (qCount[WHITE] == 1 && qCount[BLACK] == 1 &&
               nCount[WHITE] + nCount[BLACK] + bCount[WHITE] + bCount[BLACK] + rCount[WHITE] + rCount[BLACK] == 0) {
        scale = std::min(scale, 106);
    } else if (pos.phase <= 10 && strongPawns == weakPawns && strongPawns >= 1 && strongNpm == weakNpm) {
        Bitboard allP = pos.pieces(WHITE, PAWN) | pos.pieces(BLACK, PAWN);
        bool bothF = ((allP & (FILE_A | FILE_B | FILE_C)) != 0) && ((allP & (FILE_F | FILE_G | FILE_H)) != 0);
        if (!bothF) scale = std::min(scale, 108);
    }

    return scale;
}

inline int computeMopUp(const Position& pos,
                        const int pawnCount[2], const int nCount[2],
                        const int bCount[2], const int rCount[2], const int qCount[2]) {
    if (moreThanOne(pos.pieces(WHITE)) && moreThanOne(pos.pieces(BLACK))) return 0;
    auto sideMopUp = [&](Color strong) -> int {
        Color weak = ~strong;
        if (moreThanOne(pos.pieces(weak))) return 0;
        int sNpm = nCount[strong] * 320 + bCount[strong] * 330 + rCount[strong] * 500 + qCount[strong] * 950;
        if (pawnCount[strong] > 0 || sNpm < 500) return 0;
        if (nCount[strong] == 2 && bCount[strong] == 0 && rCount[strong] == 0 && qCount[strong] == 0) return 0;

        int wk = pos.kingSq(weak);
        int sk = pos.kingSq(strong);
        if (nCount[strong] == 1 && bCount[strong] == 1 && rCount[strong] == 0 && qCount[strong] == 0) {
            bool light = (pos.pieces(strong, BISHOP) & LIGHT_SQUARES) != 0;
            return (14 - cornerDist(wk, light)) * 20 + (14 - int(Attacks::MANHATTAN_DIST[sk][wk])) * 6;
        }
        return centerManhattan(wk) * 12 + (14 - int(Attacks::MANHATTAN_DIST[sk][wk])) * 6;
    };
    return sideMopUp(WHITE) - sideMopUp(BLACK);
}

struct RuntimeWeights {
    const Score* L;
    const int* KS;
    const int* CX;
    inline Score lin(int idx) const { return L[idx]; }
    inline int ks(int idx) const { return KS[idx]; }
    inline int cx(int idx) const { return CX[idx]; }
};

template<bool Trace, Color Us, typename W>
[[gnu::always_inline]] inline void evaluatePawnsAndKingsSide(
    const Position& pos, const W& wt,
    const Bitboard pawns[2], const Bitboard pawnAtt[2], bool oppCastled,
    const int ksq[2], const int kFlip[2], const int kBuck[2],
    Score& scoreOut, Score& egDistOut, Bitboard passedOut[2],
    int16_t ksPawnOut[2], EvalTrace* trace)
{
    constexpr Color Them = ~Us;
    constexpr int Sign = (Us == WHITE) ? 1 : -1;
    constexpr int Push = (Us == WHITE) ? 8 : -8;
    constexpr Bitboard CENTER_FILES = FILE_C | FILE_D | FILE_E | FILE_F;

    Bitboard ourPawns = pawns[Us];
    Bitboard theirPawns = pawns[Them];
    Bitboard ourPawnAtt = pawnAtt[Us];
    Bitboard theirPawnAtt = pawnAtt[Them];
    int ourK = ksq[Us];
    int ourFlip = kFlip[Us];
    int theirFlip = kFlip[Them];
    int ourOkbIdx = (ourFlip ? EvalIdx::KING_BUCKETS : 0) + kBuck[Us];
    int theirEkbIdx = (theirFlip ? EvalIdx::KING_BUCKETS : 0) + kBuck[Them];
    int ourKbOff = EvalIdx::PSQT_OKB_BASE + kBuck[Us] * 6 * 64;
    int theirKbOff = EvalIdx::PSQT_EKB_BASE + kBuck[Them] * 6 * 64;

    auto add1 = [&](int idx) {
        if constexpr (Trace) trace->linear[idx] += int16_t(Sign);
        else if constexpr (Us == WHITE) scoreOut += wt.lin(idx);
        else scoreOut -= wt.lin(idx);
    };
    auto addN = [&](int idx, int cnt) {
        if constexpr (Trace) trace->linear[idx] += int16_t(Sign * cnt);
        else if constexpr (Us == WHITE) scoreOut += wt.lin(idx) * cnt;
        else scoreOut -= wt.lin(idx) * cnt;
    };

    int rKsq = (Us == WHITE) ? ourK : (ourK ^ 56);
    if constexpr (Trace) {
        add1(int(EvalIdx::PSQT_BASE) + int(KING) * 64 + rKsq);
        add1(ourKbOff + int(KING) * 64 + (rKsq ^ ourFlip));
        add1(theirKbOff + int(KING) * 64 + (rKsq ^ theirFlip));
    } else {
        Score kv = FOLDED_OKB[ourOkbIdx][KING][rKsq] + FOLDED_EKB[theirEkbIdx][KING][rKsq];
        if constexpr (Us == WHITE) scoreOut += kv;
        else scoreOut -= kv;
    }

    Bitboard ffill = ourPawns;
    ffill |= ffill >> 32;
    ffill |= ffill >> 16;
    ffill |= ffill >> 8;
    uint8_t fileMask = uint8_t(ffill);
    int islands = popcount(uint64_t(fileMask & ~(fileMask << 1)));
    if (islands > 0) addN(EvalIdx::PAWN_ISLAND, islands);
    if (fileMask) {
        int span = msb(uint64_t(fileMask)) - lsb(uint64_t(fileMask));
        if (span > 0) addN(EvalIdx::PAWN_SPAN, span);
    } else {
        add1(EvalIdx::NO_PAWNS_PENALTY);
    }

    Bitboard tension = ourPawns & theirPawnAtt;
    if (tension) addN(EvalIdx::PAWN_TENSION, popcount(tension));
    Bitboard ram = ourPawns & ((Us == WHITE) ? (theirPawns >> 8) : (theirPawns << 8));
    if (ram) addN(EvalIdx::PAWN_RAM, popcount(ram));

    constexpr Bitboard QS_FILES = FILE_A | FILE_B | FILE_C;
    constexpr Bitboard KS_FILES = FILE_F | FILE_G | FILE_H;
    constexpr Bitboard CENTER_FOUR_PK = sqBB(SQ_D4) | sqBB(SQ_E4) | sqBB(SQ_D5) | sqBB(SQ_E5);
    int qsDiff = popcount(ourPawns & QS_FILES) - popcount(theirPawns & QS_FILES);
    int ksDiff = popcount(ourPawns & KS_FILES) - popcount(theirPawns & KS_FILES);
    if (qsDiff > 0) add1(EvalIdx::PAWN_MAJ_QS);
    if (ksDiff > 0) add1(EvalIdx::PAWN_MAJ_KS);
    Bitboard ctrDuo = ourPawns & CENTER_FOUR_PK & ((ourPawns & ~FILE_H) << 1);
    if (ctrDuo) addN(EvalIdx::PAWN_DUO_CENTER, popcount(ctrDuo));

    const Score* okbP = FOLDED_OKB[ourOkbIdx][PAWN];
    const Score* ekbP = FOLDED_EKB[theirEkbIdx][PAWN];

    int minOurPawnDist = 8;
    Bitboard bb = ourPawns;
    while (bb) {
        int sq = popLsb(bb);
        int rsq = (Us == WHITE) ? sq : (sq ^ 56);
        int f = fileOf(sq);
        int symF = (f < 4) ? f : (7 - f);
        int r = rankOf(rsq);
        Bitboard sqb = sqBB(sq);
        Bitboard fwdFile = Attacks::FORWARD_FILE[Us][sq];
        bool openFront = !(theirPawns & fwdFile);

        int d = Attacks::SQUARE_DIST[ourK][sq];
        if (d < minOurPawnDist) minOurPawnDist = d;

        if constexpr (Trace) {
            add1(int(EvalIdx::MAT_BASE) + int(PAWN));
            add1(int(EvalIdx::PSQT_BASE) + int(PAWN) * 64 + rsq);
            add1(ourKbOff + int(PAWN) * 64 + (rsq ^ ourFlip));
            add1(theirKbOff + int(PAWN) * 64 + (rsq ^ theirFlip));
        } else {
            Score pv = okbP[rsq] + ekbP[rsq];
            if constexpr (Us == WHITE) scoreOut += pv;
            else scoreOut -= pv;
        }

        bool isolated = (ourPawns & ADJACENT_FILES[f]) == 0;
        bool doubled  = (ourPawns & fwdFile) != 0;
        if (isolated) {
            add1(EvalIdx::ISOLATED_FILE_BASE + symF);
            if (openFront) add1(EvalIdx::ISOLATED_OPEN);
        }
        if (doubled) {
            add1(EvalIdx::DOUBLED_PAWN);
            if (openFront) add1(EvalIdx::DOUBLED_OPEN);
            if (isolated) add1(EvalIdx::DOUBLED_ISOLATED);
        }

        bool defended = (ourPawnAtt & sqb) != 0;
        bool phalanx  = (ourPawns & ADJACENT_FILES[f] & RANK_BB[rankOf(sq)]) != 0;
        if (phalanx)  add1(EvalIdx::PAWN_PHALANX_BASE + r);
        if (defended) add1(EvalIdx::PAWN_DEFENDED_BASE + r);
        if (defended && phalanx) add1(EvalIdx::PAWN_CONNECTED_BASE + r);
        if ((defended || phalanx) && openFront) add1(EvalIdx::PAWN_CONNECTED_UNOPPOSED);
        if ((r == 4 || r == 5) && (theirPawns & sqBB(sq + Push))) {
            add1(r == 4 ? EvalIdx::PAWN_BLOCKED_RANK5 : EvalIdx::PAWN_BLOCKED_RANK6);
        }

        if (!isolated && !defended && !phalanx) {
            Bitboard adjBehind = Attacks::PASSED_MASK[Them][sq] & ADJACENT_FILES[f];
            int stopSq = sq + Push;
            if (!(ourPawns & adjBehind) && (theirPawnAtt & sqBB(stopSq))) {
                add1(EvalIdx::BACKWARD_PAWN);
                if (openFront) add1(EvalIdx::BACKWARD_OPEN);
            }
        }

        Bitboard sentries = theirPawns & Attacks::PASSED_MASK[Us][sq];
        if (!sentries && !doubled) {
            passedOut[Us] |= sqb;
            add1(EvalIdx::PASSED_PAWN_BASE + r);
            add1(EvalIdx::PASSED_FILE_BASE + symF);
        } else if (openFront && !doubled) {
            Bitboard adjSupport = ourPawns & ADJACENT_FILES[f] & (Attacks::PASSED_MASK[Them][sq] | RANK_BB[rankOf(sq)]);
            if (popcount(adjSupport) >= popcount(sentries)) {
                add1(EvalIdx::CANDIDATE_PASSER_BASE + r);
            }
        }
    }

    Bitboard pp = passedOut[Us];
    if (pp) {
        if (moreThanOne(pp)) add1(EvalIdx::PASSED_MULTI);
        if (((pp & (FILE_A | FILE_B)) && theirPawns && !(theirPawns & (FILE_A | FILE_B | FILE_C))) ||
            ((pp & (FILE_G | FILE_H)) && theirPawns && !(theirPawns & (FILE_F | FILE_G | FILE_H)))) {
            add1(EvalIdx::OUTSIDE_PASSER);
        }
        while (pp) {
            int sq = popLsb(pp);
            int f = fileOf(sq);
            int r = (Us == WHITE) ? rankOf(sq) : (7 - rankOf(sq));
            Bitboard connMask = ADJACENT_FILES[f] & (RANK_BB[rankOf(sq)] | Attacks::pawnAttacks(Them, sq) | Attacks::pawnAttacks(Us, sq));
            if (passedOut[Us] & connMask) {
                add1(EvalIdx::PASSED_CONNECTED_BASE + r);
            }
        }
    }

    int minTheirPawnDist = 8;
    Bitboard tpb = theirPawns;
    while (tpb) {
        int d = Attacks::SQUARE_DIST[ourK][popLsb(tpb)];
        if (d < minTheirPawnDist) minTheirPawnDist = d;
    }
    if constexpr (Trace) {
        if (pos.phase <= 10) {
            if (ourPawns)   trace->linear[EvalIdx::KING_CLOSEST_OUR_PAWN]   += int16_t(Sign * minOurPawnDist);
            if (theirPawns) trace->linear[EvalIdx::KING_CLOSEST_THEIR_PAWN] += int16_t(Sign * minTheirPawnDist);
        }
    } else {
        if constexpr (Us == WHITE) {
            if (ourPawns)   egDistOut += wt.lin(EvalIdx::KING_CLOSEST_OUR_PAWN)   * minOurPawnDist;
            if (theirPawns) egDistOut += wt.lin(EvalIdx::KING_CLOSEST_THEIR_PAWN) * minTheirPawnDist;
        } else {
            if (ourPawns)   egDistOut -= wt.lin(EvalIdx::KING_CLOSEST_OUR_PAWN)   * minOurPawnDist;
            if (theirPawns) egDistOut -= wt.lin(EvalIdx::KING_CLOSEST_THEIR_PAWN) * minTheirPawnDist;
        }
    }

    int kf = std::clamp(fileOf(ourK), 1, 6);
    int openNearKing = 0;
    int missingShelter = 0;
    int closeStorm = 0;
    Bitboard flankMask = (fileOf(ourK) <= 2) ? (FILE_A | FILE_B | FILE_C)
                       : (fileOf(ourK) >= 5) ? (FILE_F | FILE_G | FILE_H)
                                             : CENTER_FILES;
    bool pawnlessFlank = !((ourPawns | theirPawns) & flankMask);
    if (pawnlessFlank) {
        add1(EvalIdx::KING_PAWNLESS_FLANK);
    }
    bool kingCenter = (fileOf(ourK) == 3 || fileOf(ourK) == 4);

    // Pawn lever attacking enemy pawns right in front of enemy king (87% cached!)
    Bitboard theirKAtt = Attacks::kingAttacks(ksq[Them]);
    Bitboard theirKShield = theirKAtt | ((Them == WHITE) ? (theirKAtt << 8) : (theirKAtt >> 8));
    Bitboard kingLevers = ourPawnAtt & theirPawns & theirKShield;
    if (kingLevers) addN(EvalIdx::PAWN_LEVER_KING, popcount(kingLevers));

    int ourKRelRank = (Us == WHITE) ? rankOf(ourK) : (7 - rankOf(ourK));
    for (int f = kf - 1; f <= kf + 1; ++f) {
        int symF = (f < 4) ? f : (7 - f); // 0..3 (a/h, b/g, c/f, d/e)
        Bitboard fbb = FILE_BB[f];

        Bitboard fp = ourPawns & fbb;
        int shelterRank = 0;
        if (fp) {
            int sq = (Us == WHITE) ? lsb(fp) : msb(fp);
            shelterRank = (Us == WHITE) ? rankOf(sq) : (7 - rankOf(sq));
            if (shelterRank < ourKRelRank) shelterRank = 0;
        }
        add1(EvalIdx::KING_SHELTER_BASE + symF * 8 + shelterRank);
        if (shelterRank == 0 || shelterRank >= 4) missingShelter++;

        Bitboard ep = theirPawns & fbb;
        int stormRank = 0;
        bool stormBlocked = false;
        if (ep) {
            int sq = (Us == WHITE) ? lsb(ep) : msb(ep);
            stormRank = (Us == WHITE) ? rankOf(sq) : (7 - rankOf(sq));
            int frontSq = sq - Push;
            if (frontSq >= 0 && frontSq < 64 && (ourPawns & sqBB(frontSq))) stormBlocked = true;
            if (stormRank <= 3) {
                closeStorm++;
                if (oppCastled) {
                    if constexpr (Trace) trace->linear[EvalIdx::OPP_CASTLE_STORM] += int16_t(-Sign * (4 - stormRank));
                    else if constexpr (Us == WHITE) scoreOut -= wt.lin(EvalIdx::OPP_CASTLE_STORM) * (4 - stormRank);
                    else scoreOut += wt.lin(EvalIdx::OPP_CASTLE_STORM) * (4 - stormRank);
                }
            }
        }
        add1((stormBlocked ? EvalIdx::KING_STORM_BLK_BASE : EvalIdx::KING_STORM_UNBLK_BASE) + symF * 8 + stormRank);

        if (!(ourPawns & fbb)) {
            openNearKing++;
            if (!(theirPawns & fbb)) add1(EvalIdx::KING_OPEN_FILE);
        }
    }

    if constexpr (Trace) {
        if (openNearKing > 0)   trace->ks[Them][EvalIdx::KS_OPEN_FILE]       += int16_t(openNearKing);
        if (missingShelter > 0) trace->ks[Them][EvalIdx::KS_SHELTER_MISSING] += int16_t(missingShelter);
        if (closeStorm > 0)     trace->ks[Them][EvalIdx::KS_STORM_CLOSE]     += int16_t(closeStorm);
        if (pawnlessFlank)      trace->ks[Them][EvalIdx::KS_PAWNLESS_FLANK]  += 1;
        if (kingCenter)         trace->ks[Them][EvalIdx::KS_KING_CENTER]     += 1;
    } else {
        ksPawnOut[Them] = int16_t(wt.ks(EvalIdx::KS_OPEN_FILE) * openNearKing
                                + wt.ks(EvalIdx::KS_SHELTER_MISSING) * missingShelter
                                + wt.ks(EvalIdx::KS_STORM_CLOSE) * closeStorm
                                + (pawnlessFlank ? wt.ks(EvalIdx::KS_PAWNLESS_FLANK) : 0)
                                + (kingCenter ? wt.ks(EvalIdx::KS_KING_CENTER) : 0));
    }
}

template<bool Trace, typename W>
inline void evaluatePawnsAndKings(const Position& pos, const W& wt,
                                  const int ksq[2], const int kFlip[2], const int kBuck[2],
                                  Score& scoreOut, Score& egDistOut, Bitboard passedOut[2],
                                  int16_t ksPawnOut[2], EvalTrace* trace) {
    scoreOut = 0;
    egDistOut = 0;
    passedOut[0] = passedOut[1] = 0;
    ksPawnOut[0] = ksPawnOut[1] = 0;

    Bitboard pawns[2] = { pos.pieces(WHITE, PAWN), pos.pieces(BLACK, PAWN) };
    Bitboard pawnAtt[2] = {
        pawnAttacksInline<WHITE>(pawns[WHITE]),
        pawnAttacksInline<BLACK>(pawns[BLACK])
    };
    bool oppCastled = (std::abs(fileOf(ksq[WHITE]) - fileOf(ksq[BLACK])) >= 3);

    evaluatePawnsAndKingsSide<Trace, WHITE, W>(pos, wt, pawns, pawnAtt, oppCastled, ksq, kFlip, kBuck, scoreOut, egDistOut, passedOut, ksPawnOut, trace);
    evaluatePawnsAndKingsSide<Trace, BLACK, W>(pos, wt, pawns, pawnAtt, oppCastled, ksq, kFlip, kBuck, scoreOut, egDistOut, passedOut, ksPawnOut, trace);
}

struct EvalState {
    Bitboard occ;
    Bitboard pawns[2];
    Bitboard pawnAtt[2];
    Bitboard kingAtt[2];
    Bitboard kingZone[2];
    Bitboard knightAtt[2] = {0, 0};
    Bitboard bishopAtt[2] = {0, 0};
    Bitboard rookAtt[2]   = {0, 0};
    Bitboard queenAtt[2]  = {0, 0};
    Bitboard allAtt[2];
    Bitboard attByTwo[2];
    Bitboard passed[2];
    int ksq[2];
    int kFlip[2];
    int kBuck[2];
    int pawnCount[2];
    int nCount[2];
    int bCount[2];
    int rCount[2];
    int qCount[2];
    int ksDanger[2];
    int ksAttackers[2] = {0, 0};
};

template<bool Trace, Color Us, typename W>
[[gnu::always_inline]] inline void evaluatePiecesSide(
    const Position& pos, const W& wt, EvalState& st, Score& score, EvalTrace* trace)
{
    constexpr Color Them = ~Us;
    constexpr int Sign = (Us == WHITE) ? 1 : -1;
    constexpr Bitboard CENTER_FOUR  = sqBB(SQ_D4) | sqBB(SQ_E4) | sqBB(SQ_D5) | sqBB(SQ_E5);
    constexpr Bitboard CENTER_FILES = FILE_C | FILE_D | FILE_E | FILE_F;
    constexpr Bitboard LONG_DIAG_1  = 0x8040201008040201ULL;
    constexpr Bitboard LONG_DIAG_2  = 0x0102040810204080ULL;
    constexpr Bitboard ENEMY_HALF   = (Us == WHITE) ? (RANK_5 | RANK_6 | RANK_7 | RANK_8)
                                                    : (RANK_1 | RANK_2 | RANK_3 | RANK_4);
    constexpr Bitboard OUTPOST_RANKS = (Us == WHITE) ? (RANK_4 | RANK_5 | RANK_6)
                                                     : (RANK_5 | RANK_4 | RANK_3);
    constexpr Bitboard SEVENTH_RANK  = (Us == WHITE) ? RANK_7 : RANK_2;
    constexpr uint8_t  KING_CASTLE_R = (Us == WHITE) ? (CASTLE_WK | CASTLE_WQ)
                                                     : (CASTLE_BK | CASTLE_BQ);
    constexpr Bitboard SPACE_MASK    = (Us == WHITE) ? (CENTER_FILES & (RANK_2 | RANK_3 | RANK_4))
                                                     : (CENTER_FILES & (RANK_7 | RANK_6 | RANK_5));

    auto add1 = [&](int idx) {
        if constexpr (Trace) trace->linear[idx] += int16_t(Sign);
        else if constexpr (Us == WHITE) score += wt.lin(idx);
        else score -= wt.lin(idx);
    };
    auto addN = [&](int idx, int cnt) {
        if constexpr (Trace) trace->linear[idx] += int16_t(Sign * cnt);
        else if constexpr (Us == WHITE) score += wt.lin(idx) * cnt;
        else score -= wt.lin(idx) * cnt;
    };
    auto addKS1 = [&](int kidx) {
        if constexpr (Trace) trace->ks[Us][kidx] += 1;
        else st.ksDanger[Us] += wt.ks(kidx);
    };
    auto addKSN = [&](int kidx, int cnt) {
        if constexpr (Trace) trace->ks[Us][kidx] += int16_t(cnt);
        else st.ksDanger[Us] += wt.ks(kidx) * cnt;
    };

    Bitboard occ = st.occ;
    Bitboard ourPawns = st.pawns[Us];
    Bitboard theirPawns = st.pawns[Them];
    Bitboard ourPawnAtt = st.pawnAtt[Us];
    Bitboard theirPawnAtt = st.pawnAtt[Them];
    int ourK = st.ksq[Us];
    int theirK = st.ksq[Them];
    Bitboard enemyKZ = st.kingZone[Them];
    int ourFlip = st.kFlip[Us];
    int theirFlip = st.kFlip[Them];
    int ourOkbIdx = (ourFlip ? EvalIdx::KING_BUCKETS : 0) + st.kBuck[Us];
    int theirEkbIdx = (theirFlip ? EvalIdx::KING_BUCKETS : 0) + st.kBuck[Them];
    int ourKbOff = EvalIdx::PSQT_OKB_BASE + st.kBuck[Us] * 6 * 64;
    int theirKbOff = EvalIdx::PSQT_EKB_BASE + st.kBuck[Them] * 6 * 64;

    // Safe, bounded material synergies
    int ourPawnDelta = st.pawnCount[Us] - 5;
    int theirPawnDelta = st.pawnCount[Them] - 5;
    int ourMinors = st.nCount[Us] + st.bCount[Us];
    int theirMinors = st.nCount[Them] + st.bCount[Them];
    if (st.bCount[Us] >= 2) {
        add1(EvalIdx::BISHOP_PAIR);
        if (st.bCount[Them] == 0) {
            add1(EvalIdx::BISHOP_PAIR_VS_NO_B);
            if (st.nCount[Them] >= 2) add1(EvalIdx::BISHOP_PAIR_VS_KNIGHTS);
        }
        if (popcount((ourPawns | theirPawns) & CENTER_FILES) <= 4) add1(EvalIdx::BISHOP_PAIR_OPEN_CTR);
    }
    if (st.nCount[Us] >= 2) add1(EvalIdx::KNIGHT_PAIR);
    if (st.rCount[Us] >= 2) add1(EvalIdx::ROOK_PAIR);
    if (st.qCount[Us] > 0 && st.nCount[Us] > 0) add1(EvalIdx::QUEEN_WITH_KNIGHT);
    if (st.qCount[Us] > 0 && st.bCount[Us] > 0) add1(EvalIdx::QUEEN_WITH_BISHOP);
    if (st.rCount[Us] > st.rCount[Them] && ourMinors < theirMinors) {
        add1(EvalIdx::EXCHANGE_ADV);
        addN(EvalIdx::IMB_EXCH_UP_PAWN_DIFF, st.pawnCount[Us] + st.pawnCount[Them] - 10);
    }
    if (ourMinors >= theirMinors + 2 && st.rCount[Us] < st.rCount[Them]) add1(EvalIdx::TWO_MINORS_VS_ROOK);
    if (st.rCount[Us] >= st.rCount[Them] + 2 && st.qCount[Us] < st.qCount[Them]) add1(EvalIdx::ROOKS_VS_QUEEN);
    if (st.qCount[Us] > 0 && st.qCount[Them] == 0) add1(EvalIdx::QUEEN_VS_NO_QUEEN);
    if (ourMinors > theirMinors && st.rCount[Us] == st.rCount[Them] && st.qCount[Us] == st.qCount[Them]) add1(EvalIdx::MINOR_ADVANTAGE);
    if (st.bCount[Us] == 1 && st.nCount[Us] == 0 && st.nCount[Them] == 1 && st.bCount[Them] == 0) {
        Bitboard allP = ourPawns | theirPawns;
        bool bothF = ((allP & (FILE_A | FILE_B | FILE_C)) != 0) && ((allP & (FILE_F | FILE_G | FILE_H)) != 0);
        add1(bothF ? EvalIdx::B_VS_N_BOTH_FLANKS : EvalIdx::B_VS_N_ONE_FLANK);
    }

    Bitboard mobilePawns = (Us == WHITE) ? (ourPawns & ~(occ >> 8)) : (ourPawns & ~(occ << 8));
    if (mobilePawns) addN(EvalIdx::PAWN_MOBILE, popcount(mobilePawns));

    if (st.nCount[Us]) {
        if constexpr (Trace) addN(int(EvalIdx::MAT_BASE) + int(KNIGHT), st.nCount[Us]);
        addN(EvalIdx::KNIGHT_PAWN_ADJ, st.nCount[Us] * ourPawnDelta);
        addN(EvalIdx::N_VS_THEIR_PAWNS, st.nCount[Us] * theirPawnDelta);
        Bitboard ndp = pos.pieces(Us, KNIGHT) & ourPawnAtt;
        if (ndp) addN(EvalIdx::KNIGHT_DEF_PAWN, popcount(ndp));
    }
    if (st.bCount[Us]) {
        if constexpr (Trace) addN(int(EvalIdx::MAT_BASE) + int(BISHOP), st.bCount[Us]);
        addN(EvalIdx::BISHOP_PAWN_ADJ, st.bCount[Us] * ourPawnDelta);
        addN(EvalIdx::B_VS_THEIR_PAWNS, st.bCount[Us] * theirPawnDelta);
        Bitboard bdp = pos.pieces(Us, BISHOP) & ourPawnAtt;
        if (bdp) addN(EvalIdx::BISHOP_DEF_PAWN, popcount(bdp));
    }
    if (st.rCount[Us]) {
        if constexpr (Trace) addN(int(EvalIdx::MAT_BASE) + int(ROOK), st.rCount[Us]);
        addN(EvalIdx::ROOK_PAWN_ADJ, st.rCount[Us] * ourPawnDelta);
        addN(EvalIdx::R_VS_THEIR_PAWNS, st.rCount[Us] * theirPawnDelta);
        Bitboard rdp = pos.pieces(Us, ROOK) & ourPawnAtt;
        if (rdp) addN(EvalIdx::ROOK_DEF_PAWN, popcount(rdp));
    }
    if constexpr (Trace) {
        if (st.qCount[Us]) addN(int(EvalIdx::MAT_BASE) + int(QUEEN), st.qCount[Us]);
    }

    // Castling rights & uncastled king in center
    constexpr uint8_t CK_RIGHT = (Us == WHITE) ? CASTLE_WK : CASTLE_BK;
    constexpr uint8_t CQ_RIGHT = (Us == WHITE) ? CASTLE_WQ : CASTLE_BQ;
    if (pos.castling & CK_RIGHT) add1(EvalIdx::CASTLING_RIGHT_K);
    if (pos.castling & CQ_RIGHT) add1(EvalIdx::CASTLING_RIGHT_Q);
    if (!(pos.castling & KING_CASTLE_R) &&
        (((Us == WHITE) ? rankOf(ourK) : (7 - rankOf(ourK))) == 0) &&
        fileOf(ourK) >= 2 && fileOf(ourK) <= 5) {
        add1(EvalIdx::UNCASTLED_CENTER);
        Bitboard r1Rooks = pos.pieces(Us, ROOK) & (Us == WHITE ? RANK_1 : RANK_8);
        if (moreThanOne(r1Rooks)) {
            int kf0 = fileOf(ourK);
            Bitboard leftMask = (kf0 > 0) ? ((sqBB(ourK) - 1) & (Us == WHITE ? RANK_1 : RANK_8)) : 0;
            Bitboard rightMask = (Us == WHITE ? RANK_1 : RANK_8) & ~(leftMask | sqBB(ourK));
            if ((r1Rooks & leftMask) && (r1Rooks & rightMask)) add1(EvalIdx::KING_BETWEEN_ROOKS);
        }
    }
    if ((((Us == WHITE) ? rankOf(ourK) : (7 - rankOf(ourK))) == 0) &&
        (fileOf(ourK) <= 2 || fileOf(ourK) >= 5) &&
        (((Them == WHITE) ? rankOf(theirK) : (7 - rankOf(theirK))) == 0) &&
        fileOf(theirK) >= 3 && fileOf(theirK) <= 4) {
        add1(EvalIdx::CASTLED_VS_UNCASTLED);
    }

    // Closed center pawn interaction with minors & center pawn control
    Bitboard lockedCenter = (Us == WHITE)
        ? (ourPawns & CENTER_FILES & (theirPawns >> 8))
        : (ourPawns & CENTER_FILES & (theirPawns << 8));
    if (lockedCenter) {
        int lc = popcount(lockedCenter);
        if (st.nCount[Us]) addN(EvalIdx::CLOSED_CENTER_N, st.nCount[Us] * lc);
        if (st.bCount[Us]) addN(EvalIdx::CLOSED_CENTER_B, st.bCount[Us] * lc);
    }
    Bitboard cpCtrl = ourPawnAtt & CENTER_FOUR;
    if (cpCtrl) addN(EvalIdx::CENTER_PAWN_CTRL, popcount(cpCtrl));

    Bitboard blockedPawns = (Us == WHITE)
        ? (ourPawns & ((occ >> 8) | RANK_2 | RANK_3))
        : (ourPawns & ((occ << 8) | RANK_7 | RANK_6));
    Bitboard mobArea = ~(theirPawnAtt | blockedPawns | sqBB(ourK) | pos.pieces(Us, QUEEN));

    Bitboard ourMinorsBB = pos.pieces(Us, KNIGHT, BISHOP);
    if (ourMinorsBB) {
        Bitboard undev = ourMinorsBB & (Us == WHITE ? RANK_1 : RANK_8);
        if (undev) addN(EvalIdx::MINOR_UNDEVELOPED, popcount(undev));
    }
    Bitboard enemyPawnSpan = ourMinorsBB ? pawnFillFront<Them>(theirPawnAtt) : 0;
    Bitboard reachableOutpost = OUTPOST_RANKS & ourPawnAtt & ~ourPawns & ~enemyPawnSpan;
    Bitboard behindPawns = (Us == WHITE) ? ((ourPawns | theirPawns) >> 8) : ((ourPawns | theirPawns) << 8);

    // Knights
    Bitboard bb = pos.pieces(Us, KNIGHT);
    if (bb) {
        const Score* okb = FOLDED_OKB[ourOkbIdx][KNIGHT];
        const Score* ekb = FOLDED_EKB[theirEkbIdx][KNIGHT];
        while (bb) {
            int sq = popLsb(bb);
            int rsq = (Us == WHITE) ? sq : (sq ^ 56);
            if constexpr (Trace) {
                add1(int(EvalIdx::PSQT_BASE) + int(KNIGHT) * 64 + rsq);
                add1(ourKbOff + int(KNIGHT) * 64 + (rsq ^ ourFlip));
                add1(theirKbOff + int(KNIGHT) * 64 + (rsq ^ theirFlip));
            } else {
                Score v = okb[rsq] + ekb[rsq];
                if constexpr (Us == WHITE) score += v;
                else score -= v;
            }

            Bitboard att = Attacks::knightAttacks(sq);
            st.attByTwo[Us] |= st.allAtt[Us] & att;
            st.allAtt[Us] |= att;
            st.knightAtt[Us] |= att;

            Bitboard mob = att & mobArea;
            add1(EvalIdx::MOB_KNIGHT_BASE + popcount(mob));
            addN(EvalIdx::MOB_FORWARD_N, popcount(mob & ENEMY_HALF));
            addN(EvalIdx::KING_TROPISM_N, 14 - int(Attacks::MANHATTAN_DIST[sq][theirK]));
            addN(EvalIdx::KING_PROTECTOR_N, int(Attacks::MANHATTAN_DIST[sq][ourK]));

            Bitboard sqb = sqBB(sq);
            if (behindPawns & sqb) add1(EvalIdx::MINOR_BEHIND_PAWN);
            if ((sqb & OUTPOST_RANKS) && !(enemyPawnSpan & sqb)) {
                add1(EvalIdx::KNIGHT_OUTPOST);
                if (ourPawnAtt & sqb) add1(EvalIdx::KNIGHT_OUTPOST_DEF);
                if (sqb & CENTER_FILES) add1(EvalIdx::KNIGHT_OUTPOST_CENTER);
            } else if (mob & reachableOutpost) {
                add1(EvalIdx::KNIGHT_REACHABLE_OUTPOST);
            }
            int kz = popcount(att & enemyKZ);
            if (kz) {
                st.ksAttackers[Us]++;
                addKSN(EvalIdx::KS_ATT_UNITS_N, kz);
                addKS1(EvalIdx::KS_ATTACKER_N);
            }
        }
    }

    // Bishops
    bb = pos.pieces(Us, BISHOP);
    if (bb) {
        const Score* okb = FOLDED_OKB[ourOkbIdx][BISHOP];
        const Score* ekb = FOLDED_EKB[theirEkbIdx][BISHOP];
        Bitboard blockedCenterPawns = (Us == WHITE)
            ? (ourPawns & CENTER_FILES & (occ >> 8))
            : (ourPawns & CENTER_FILES & (occ << 8));
        Bitboard enemyKingDiag = Attacks::BISHOP_RAYS[theirK];
        Bitboard occNoQ = occ ^ pos.pieces(Us, QUEEN);
        while (bb) {
            int sq = popLsb(bb);
            int rsq = (Us == WHITE) ? sq : (sq ^ 56);
            if constexpr (Trace) {
                add1(int(EvalIdx::PSQT_BASE) + int(BISHOP) * 64 + rsq);
                add1(ourKbOff + int(BISHOP) * 64 + (rsq ^ ourFlip));
                add1(theirKbOff + int(BISHOP) * 64 + (rsq ^ theirFlip));
            } else {
                Score v = okb[rsq] + ekb[rsq];
                if constexpr (Us == WHITE) score += v;
                else score -= v;
            }

            Bitboard att = Attacks::bishopAttacks(sq, occNoQ);
            st.attByTwo[Us] |= st.allAtt[Us] & att;
            st.allAtt[Us] |= att;
            st.bishopAtt[Us] |= att;

            Bitboard mob = att & mobArea;
            add1(EvalIdx::MOB_BISHOP_BASE + popcount(mob));
            addN(EvalIdx::MOB_FORWARD_B, popcount(mob & ENEMY_HALF));
            addN(EvalIdx::KING_TROPISM_B, 14 - int(Attacks::MANHATTAN_DIST[sq][theirK]));
            addN(EvalIdx::KING_PROTECTOR_B, int(Attacks::MANHATTAN_DIST[sq][ourK]));

            Bitboard sqb = sqBB(sq);
            Bitboard colorMask = (sqb & LIGHT_SQUARES) ? LIGHT_SQUARES : DARK_SQUARES;
            addN(EvalIdx::BISHOP_PAWNS_SAME_COLOR, popcount(ourPawns & colorMask));
            addN(EvalIdx::BISHOP_THEIR_PAWNS_SAME_COLOR, popcount(theirPawns & colorMask));
            addN(EvalIdx::BISHOP_BLOCKED_CENTRAL, popcount(blockedCenterPawns & colorMask));

            if ((sqb & (LONG_DIAG_1 | LONG_DIAG_2)) && popcount(att & CENTER_FOUR) >= 2) {
                add1(EvalIdx::BISHOP_LONG_DIAG);
            }
            if (rsq >= SQ_A6) {
                if (rsq == SQ_A7 && (theirPawns & sqBB(Us == WHITE ? SQ_B6 : SQ_B3)) && (theirPawns & sqBB(Us == WHITE ? SQ_C7 : SQ_C2)))
                    add1(EvalIdx::BISHOP_TRAPPED_A7);
                else if (rsq == SQ_H7 && (theirPawns & sqBB(Us == WHITE ? SQ_G6 : SQ_G3)) && (theirPawns & sqBB(Us == WHITE ? SQ_F7 : SQ_F2)))
                    add1(EvalIdx::BISHOP_TRAPPED_A7);
                else if (rsq == SQ_A6 && (theirPawns & sqBB(Us == WHITE ? SQ_B5 : SQ_B4)) && (theirPawns & sqBB(Us == WHITE ? SQ_C6 : SQ_C3)))
                    add1(EvalIdx::BISHOP_TRAPPED_A6);
                else if (rsq == SQ_H6 && (theirPawns & sqBB(Us == WHITE ? SQ_G5 : SQ_G4)) && (theirPawns & sqBB(Us == WHITE ? SQ_F6 : SQ_F3)))
                    add1(EvalIdx::BISHOP_TRAPPED_A6);
            }
            if (behindPawns & sqb) add1(EvalIdx::MINOR_BEHIND_PAWN);
            if ((sqb & OUTPOST_RANKS) && !(enemyPawnSpan & sqb)) {
                add1(EvalIdx::BISHOP_OUTPOST);
                if (ourPawnAtt & sqb) add1(EvalIdx::BISHOP_OUTPOST_DEF);
            } else if (mob & reachableOutpost) {
                add1(EvalIdx::BISHOP_REACHABLE_OUTPOST);
            }
            int kz = popcount(att & enemyKZ);
            if (kz) {
                st.ksAttackers[Us]++;
                addKSN(EvalIdx::KS_ATT_UNITS_B, kz);
                addKS1(EvalIdx::KS_ATTACKER_B);
            }
            if ((enemyKingDiag & sqb) && !(Attacks::BETWEEN_BB[theirK][sq] & ourPawns)) addKS1(EvalIdx::KS_BISHOP_XRAY);
        }
    }

    // Rooks
    bb = pos.pieces(Us, ROOK);
    if (bb) {
        const Score* okb = FOLDED_OKB[ourOkbIdx][ROOK];
        const Score* ekb = FOLDED_EKB[theirEkbIdx][ROOK];
        Bitboard ourRooks = bb;
        Bitboard theirQueens = pos.pieces(Them, QUEEN);
        Bitboard enemyKingFile = Attacks::ROOK_RAYS[theirK];
        Bitboard occNoRQ = occ ^ pos.pieces(Us, ROOK, QUEEN);
        bool enemy7thCond = (((Us == WHITE) ? rankOf(theirK) : (7 - rankOf(theirK))) == 7)
                         || ((theirPawns & SEVENTH_RANK) != 0);
        while (bb) {
            int sq = popLsb(bb);
            int rsq = (Us == WHITE) ? sq : (sq ^ 56);
            if constexpr (Trace) {
                add1(int(EvalIdx::PSQT_BASE) + int(ROOK) * 64 + rsq);
                add1(ourKbOff + int(ROOK) * 64 + (rsq ^ ourFlip));
                add1(theirKbOff + int(ROOK) * 64 + (rsq ^ theirFlip));
            } else {
                Score v = okb[rsq] + ekb[rsq];
                if constexpr (Us == WHITE) score += v;
                else score -= v;
            }

            Bitboard att = Attacks::rookAttacks(sq, occNoRQ);
            st.attByTwo[Us] |= st.allAtt[Us] & att;
            st.allAtt[Us] |= att;
            st.rookAtt[Us] |= att;

            Bitboard mob = att & mobArea;
            int mobCnt = popcount(mob);
            add1(EvalIdx::MOB_ROOK_BASE + mobCnt);
            addN(EvalIdx::MOB_FORWARD_R, popcount(mob & ENEMY_HALF));
            addN(EvalIdx::KING_TROPISM_R, 14 - int(Attacks::MANHATTAN_DIST[sq][theirK]));

            Bitboard fileMask = FILE_BB[fileOf(sq)];
            if (!(ourPawns & fileMask)) {
                if (!(theirPawns & fileMask)) add1(EvalIdx::ROOK_OPEN_FILE);
                else {
                    add1(EvalIdx::ROOK_SEMI_OPEN_FILE);
                    if ((theirPawns & fileMask) & ~theirPawnAtt) add1(EvalIdx::ROOK_SEMI_OPEN_WEAK_P);
                }
                if (std::abs(fileOf(sq) - fileOf(theirK)) <= 1) add1(EvalIdx::ROOK_KING_FILE_OPEN);
                if (moreThanOne(ourRooks & fileMask)) add1(EvalIdx::ROOK_DOUBLED_OPEN);
            }
            if (theirQueens & fileMask) add1(EvalIdx::ROOK_ON_QUEEN_FILE);
            if (att & ourRooks) add1(EvalIdx::ROOK_CONNECTED);

            int relR = rankOf(rsq);
            if (relR == 6 && enemy7thCond) {
                add1(EvalIdx::ROOK_ON_7TH);
            } else if (relR == 5) {
                add1(EvalIdx::ROOK_ON_6TH);
            } else if (relR == 4) {
                add1(EvalIdx::ROOK_ON_5TH);
            }
            if (pos.phase <= 10 && st.passed[Us]) {
                int pf = fileOf(lsb(st.passed[Us]));
                int rf = fileOf(sq), tkf = fileOf(theirK);
                if ((rf > pf && rf < tkf) || (rf < pf && rf > tkf)) {
                    add1(EvalIdx::ROOK_EG_CUTOFF_KING);
                }
            }
            if (mobCnt <= 3 && relR == 0 && (((Us == WHITE) ? rankOf(ourK) : (7 - rankOf(ourK))) == 0)) {
                int rf = fileOf(sq), kf0 = fileOf(ourK);
                if ((kf0 > 4 && rf > kf0) || (kf0 < 3 && rf < kf0)) {
                    if (!(pos.castling & KING_CASTLE_R)) add1(EvalIdx::ROOK_TRAPPED);
                }
            }
            int kz = popcount(att & enemyKZ);
            if (kz) {
                st.ksAttackers[Us]++;
                addKSN(EvalIdx::KS_ATT_UNITS_R, kz);
                addKS1(EvalIdx::KS_ATTACKER_R);
            }
            if ((enemyKingFile & sqBB(sq)) && !(Attacks::BETWEEN_BB[theirK][sq] & ourPawns)) addKS1(EvalIdx::KS_ROOK_XRAY);
        }
    }

    // Queens
    bb = pos.pieces(Us, QUEEN);
    if (bb) {
        const Score* okb = FOLDED_OKB[ourOkbIdx][QUEEN];
        const Score* ekb = FOLDED_EKB[theirEkbIdx][QUEEN];
        Bitboard enemyKingRays = Attacks::ROOK_RAYS[theirK] | Attacks::BISHOP_RAYS[theirK];
        while (bb) {
            int sq = popLsb(bb);
            int rsq = (Us == WHITE) ? sq : (sq ^ 56);
            if constexpr (Trace) {
                add1(int(EvalIdx::PSQT_BASE) + int(QUEEN) * 64 + rsq);
                add1(ourKbOff + int(QUEEN) * 64 + (rsq ^ ourFlip));
                add1(theirKbOff + int(QUEEN) * 64 + (rsq ^ theirFlip));
            } else {
                Score v = okb[rsq] + ekb[rsq];
                if constexpr (Us == WHITE) score += v;
                else score -= v;
            }

            Bitboard att = Attacks::queenAttacks(sq, occ);
            st.attByTwo[Us] |= st.allAtt[Us] & att;
            st.allAtt[Us] |= att;
            st.queenAtt[Us] |= att;

            Bitboard mob = att & mobArea;
            add1(EvalIdx::MOB_QUEEN_BASE + popcount(mob));
            addN(EvalIdx::MOB_FORWARD_Q, popcount(mob & ENEMY_HALF));
            addN(EvalIdx::KING_TROPISM_Q, 14 - int(Attacks::MANHATTAN_DIST[sq][theirK]));
            if ((sqBB(sq) & ENEMY_HALF) && !(theirPawnAtt & sqBB(sq))) add1(EvalIdx::QUEEN_INFILTRATION);

            int kz = popcount(att & enemyKZ);
            if (kz) {
                st.ksAttackers[Us]++;
                addKSN(EvalIdx::KS_ATT_UNITS_Q, kz);
                addKS1(EvalIdx::KS_ATTACKER_Q);
            }
            if ((enemyKingRays & sqBB(sq)) && !(Attacks::BETWEEN_BB[theirK][sq] & ourPawns)) addKS1(EvalIdx::KS_QUEEN_XRAY);
        }
    }

    Bitboard minorCenter = (st.knightAtt[Us] | st.bishopAtt[Us]) & CENTER_FOUR;
    if (minorCenter) addN(EvalIdx::CENTER_MINOR_CTRL, popcount(minorCenter));

    Bitboard pinned = pos.blockersForKing[Us] & pos.pieces(Us);
    if (pinned) addN(EvalIdx::PINNED_PIECE, popcount(pinned));

    if (pos.phase >= 12) {
        Bitboard safeSpace = SPACE_MASK & ~ourPawns & ~theirPawnAtt;
        Bitboard behindOur = (Us == WHITE)
            ? ((ourPawns >> 8) | (ourPawns >> 16) | (ourPawns >> 24))
            : ((ourPawns << 8) | (ourPawns << 16) | (ourPawns << 24));
        int sp = popcount(safeSpace) + popcount(safeSpace & behindOur);
        int weight = std::max(0, popcount(pos.pieces(Us)) - 3);
        addN(EvalIdx::SPACE_BONUS, (sp * weight) / 16);
    }
}

template<bool Trace, Color Us, typename W>
[[gnu::always_inline]] inline void evaluateThreatsAndKSSide(
    const Position& pos, const W& wt, EvalState& st, Score& score, EvalTrace* trace)
{
    constexpr Color Them = ~Us;
    constexpr int Sign = (Us == WHITE) ? 1 : -1;
    constexpr int Push = (Us == WHITE) ? 8 : -8;

    auto add1 = [&](int idx) {
        if constexpr (Trace) trace->linear[idx] += int16_t(Sign);
        else if constexpr (Us == WHITE) score += wt.lin(idx);
        else score -= wt.lin(idx);
    };
    auto addN = [&](int idx, int cnt) {
        if constexpr (Trace) trace->linear[idx] += int16_t(Sign * cnt);
        else if constexpr (Us == WHITE) score += wt.lin(idx) * cnt;
        else score -= wt.lin(idx) * cnt;
    };
    auto addKS1 = [&](int kidx) {
        if constexpr (Trace) trace->ks[Us][kidx] += 1;
        else st.ksDanger[Us] += wt.ks(kidx);
    };
    auto addKSN = [&](int kidx, int cnt) {
        if constexpr (Trace) trace->ks[Us][kidx] += int16_t(cnt);
        else st.ksDanger[Us] += wt.ks(kidx) * cnt;
    };

    Bitboard occ = st.occ;
    int ourK = st.ksq[Us];
    int theirK = st.ksq[Them];
    Bitboard ourPieces = pos.pieces(Us);
    Bitboard theirPieces = pos.pieces(Them);
    Bitboard minorAtt = st.knightAtt[Us] | st.bishopAtt[Us];
    Bitboard theirMinorAtt = st.knightAtt[Them] | st.bishopAtt[Them];

    // Safe Mobility (zero extra PEXTs — reuses Stage 2 attack bitboards!)
    Bitboard notOurs = ~ourPieces;
    if (st.knightAtt[Us]) addN(EvalIdx::SAFE_MOB_N, popcount(st.knightAtt[Us] & notOurs & ~st.allAtt[Them]));
    if (st.bishopAtt[Us]) addN(EvalIdx::SAFE_MOB_B, popcount(st.bishopAtt[Us] & notOurs & ~st.allAtt[Them]));
    if (st.rookAtt[Us])   addN(EvalIdx::SAFE_MOB_R, popcount(st.rookAtt[Us] & notOurs & ~(st.pawnAtt[Them] | theirMinorAtt)));
    if (st.queenAtt[Us])  addN(EvalIdx::SAFE_MOB_Q, popcount(st.queenAtt[Us] & notOurs & ~(st.pawnAtt[Them] | theirMinorAtt | st.rookAtt[Them])));

    // Undefended own pieces
    Bitboard undefMinors = pos.pieces(Us, KNIGHT, BISHOP) & ~st.allAtt[Us];
    if (undefMinors) addN(EvalIdx::MINOR_UNDEFENDED, popcount(undefMinors));
    Bitboard undefRooks = pos.pieces(Us, ROOK) & ~st.allAtt[Us];
    if (undefRooks) addN(EvalIdx::ROOK_UNDEFENDED, popcount(undefRooks));

    // King-Flank Attack & Defense
    Bitboard enemyFlank = (fileOf(theirK) <= 2) ? (FILE_A | FILE_B | FILE_C | FILE_D)
                        : (fileOf(theirK) >= 5) ? (FILE_E | FILE_F | FILE_G | FILE_H)
                                                : (FILE_C | FILE_D | FILE_E | FILE_F);
    Bitboard enemyFlankZone = enemyFlank & ((Us == WHITE) ? (RANK_5 | RANK_6 | RANK_7 | RANK_8)
                                                          : (RANK_1 | RANK_2 | RANK_3 | RANK_4));
    int flankAttCnt = popcount(st.allAtt[Us] & enemyFlankZone) + popcount(st.attByTwo[Us] & enemyFlankZone);
    int flankDefCnt = popcount(st.allAtt[Them] & enemyFlankZone);
    if (flankAttCnt) addN(EvalIdx::FLANK_ATTACK, flankAttCnt);
    if (flankDefCnt) addN(EvalIdx::FLANK_DEFENSE, flankDefCnt);

    Bitboard theirMinors = pos.pieces(Them, KNIGHT, BISHOP);
    Bitboard theirRooks  = pos.pieces(Them, ROOK);
    Bitboard theirQueens = pos.pieces(Them, QUEEN);
    Bitboard theirNonPawns = theirPieces & ~(st.pawns[Them] | sqBB(theirK));

    Bitboard pawnThreats = st.pawnAtt[Us] & theirNonPawns;
    if (pawnThreats) {
        addN(EvalIdx::THREAT_PAWN_MINOR, popcount(pawnThreats & theirMinors));
        addN(EvalIdx::THREAT_PAWN_ROOK,  popcount(pawnThreats & theirRooks));
        addN(EvalIdx::THREAT_PAWN_QUEEN, popcount(pawnThreats & theirQueens));
        if (moreThanOne(pawnThreats)) add1(EvalIdx::THREAT_PAWN_FORK);
        if (pos.sideToMove == Us) addN(EvalIdx::THREAT_STM_PAWN, popcount(pawnThreats));
        Bitboard safePawns = st.pawns[Us] & (st.allAtt[Us] | ~st.allAtt[Them]);
        Bitboard safePawnThreats = pawnAttacksInline<Us>(safePawns) & theirNonPawns;
        if (safePawnThreats) addN(EvalIdx::THREAT_SAFE_PAWN, popcount(safePawnThreats));
    }

    Bitboard contested = st.allAtt[Us] & st.allAtt[Them] & ~st.pawnAtt[Us] & ~st.pawnAtt[Them];
    if (contested) addN(EvalIdx::THREAT_CONTESTED_SQ, popcount(contested));

    Bitboard push1 = (Us == WHITE) ? ((st.pawns[WHITE] << 8) & ~occ) : ((st.pawns[BLACK] >> 8) & ~occ);
    Bitboard safePushes = push1 & ~st.pawnAtt[Them] & (st.allAtt[Us] | ~st.allAtt[Them]);
    Bitboard pushThreats = pawnAttacksInline<Us>(safePushes) & theirNonPawns;
    if (pushThreats) {
        addN(EvalIdx::THREAT_PAWN_PUSH, popcount(pushThreats));
        if (moreThanOne(pushThreats)) add1(EvalIdx::THREAT_PUSH_FORK);
    }

    Bitboard undefPawns = st.pawns[Them] & ~st.pawnAtt[Them];
    Bitboard mt = minorAtt & (undefPawns | theirNonPawns);
    if (mt) {
        addN(EvalIdx::THREAT_MINOR_PAWN,  popcount(mt & undefPawns));
        addN(EvalIdx::THREAT_MINOR_MINOR, popcount(mt & theirMinors));
        addN(EvalIdx::THREAT_MINOR_ROOK,  popcount(mt & theirRooks));
        addN(EvalIdx::THREAT_MINOR_QUEEN, popcount(mt & theirQueens));
    }
    Bitboard rt = st.rookAtt[Us] & (undefPawns | theirMinors | theirQueens);
    if (rt) {
        addN(EvalIdx::THREAT_ROOK_PAWN,  popcount(rt & undefPawns));
        addN(EvalIdx::THREAT_ROOK_MINOR, popcount(rt & theirMinors));
        addN(EvalIdx::THREAT_ROOK_QUEEN, popcount(rt & theirQueens));
    }

    Bitboard undefTheir = (theirPieces ^ sqBB(theirK)) & ~st.allAtt[Them];
    Bitboard kingUndef = st.kingAtt[Us] & undefTheir;
    if (kingUndef) addN(EvalIdx::THREAT_KING_UNDEF, popcount(kingUndef));
    if (minorAtt & undefTheir) addN(EvalIdx::THREAT_MINOR_UNDEF, popcount(minorAtt & undefTheir));
    if (st.rookAtt[Us] & undefTheir) addN(EvalIdx::THREAT_ROOK_ON_WEAK, popcount(st.rookAtt[Us] & undefTheir));
    if (st.queenAtt[Us] & undefTheir) addN(EvalIdx::THREAT_QUEEN_UNDEF, popcount(st.queenAtt[Us] & undefTheir));
    Bitboard discCheck = pos.blockersForKing[Them] & ourPieces;
    if (discCheck) addN(EvalIdx::THREAT_DISCOVERED_CHECK, popcount(discCheck));
    Bitboard restricted = st.allAtt[Us] & st.allAtt[Them] & ~st.attByTwo[Them] & ~st.pawnAtt[Them];
    if (restricted) addN(EvalIdx::THREAT_RESTRICTED, popcount(restricted));
    if (theirQueens) {
        int qsq = lsb(theirQueens);
        Bitboard bPin = Attacks::BISHOP_RAYS[qsq] & pos.pieces(Us, BISHOP);
        while (bPin) {
            if (!moreThanOne(Attacks::BETWEEN_BB[qsq][popLsb(bPin)] & occ)) add1(EvalIdx::THREAT_SLIDER_ON_QUEEN);
        }
        Bitboard rPin = Attacks::ROOK_RAYS[qsq] & pos.pieces(Us, ROOK);
        while (rPin) {
            if (!moreThanOne(Attacks::BETWEEN_BB[qsq][popLsb(rPin)] & occ)) add1(EvalIdx::THREAT_SLIDER_ON_QUEEN);
        }
    }

    Bitboard hanging = st.allAtt[Us] & theirNonPawns & ~st.allAtt[Them];
    if (hanging) {
        int hangCnt = popcount(hanging);
        addN(EvalIdx::THREAT_HANGING, hangCnt);
        if (hangCnt >= 2) add1(EvalIdx::THREAT_HANGING_MULTI);
        if (pos.sideToMove == Us) addN(EvalIdx::THREAT_STM_HANGING, hangCnt);
    }
    Bitboard overloaded = st.attByTwo[Us] & theirNonPawns & ~st.attByTwo[Them] & ~st.pawnAtt[Them];
    if (overloaded) addN(EvalIdx::THREAT_OVERLOADED, popcount(overloaded));

    Bitboard pp = st.passed[Us];
    if (pp) {
        bool pawnEndgame = (pos.phase == 0);
        bool isRvR = (st.rCount[WHITE] == 1 && st.rCount[BLACK] == 1 &&
                      st.nCount[WHITE] + st.nCount[BLACK] + st.bCount[WHITE] + st.bCount[BLACK] + st.qCount[WHITE] + st.qCount[BLACK] == 0);
        bool isQvQ = (st.qCount[WHITE] == 1 && st.qCount[BLACK] == 1 &&
                      st.nCount[WHITE] + st.nCount[BLACK] + st.bCount[WHITE] + st.bCount[BLACK] + st.rCount[WHITE] + st.rCount[BLACK] == 0);
        bool isOcb = (st.bCount[WHITE] == 1 && st.bCount[BLACK] == 1 &&
                      (((pos.pieces(WHITE, BISHOP) & LIGHT_SQUARES) != 0) != ((pos.pieces(BLACK, BISHOP) & LIGHT_SQUARES) != 0)));
        if (isRvR) add1(EvalIdx::PASSED_IN_RVR);
        if (isQvQ) add1(EvalIdx::PASSED_IN_QVQ);
        if (isOcb) add1(EvalIdx::PASSED_IN_OCB);
        if (pawnEndgame) {
            add1(EvalIdx::PASSED_IN_PAWN_EG);
            Bitboard theirPawns = st.pawns[Them];
            if (((pp & (FILE_A | FILE_B)) && theirPawns && !(theirPawns & (FILE_A | FILE_B | FILE_C))) ||
                ((pp & (FILE_G | FILE_H)) && theirPawns && !(theirPawns & (FILE_F | FILE_G | FILE_H)))) {
                add1(EvalIdx::PAWN_EG_OUTSIDE_PASSER);
            }
        }
        while (pp) {
            int sq = popLsb(pp);
            int r = (Us == WHITE) ? rankOf(sq) : (7 - rankOf(sq));
            int stopSq = sq + Push;
            int promoSq = makeSquare(fileOf(sq), Us == WHITE ? 7 : 0);
            Bitboard fwd = Attacks::FORWARD_FILE[Us][sq];

            if (pawnEndgame && (sqBB(ourK) & fwd)) add1(EvalIdx::PAWN_EG_KING_AHEAD);

            if (occ & sqBB(stopSq)) {
                add1(EvalIdx::PASSED_BLOCKED_BASE + r);
                if (stopSq == theirK) add1(EvalIdx::PASSED_BLOCKED_KING);
                else if (theirMinors & sqBB(stopSq)) add1(EvalIdx::PASSED_BLOCKED_MINOR);
                else if (theirRooks & sqBB(stopSq)) add1(EvalIdx::PASSED_BLOCKED_ROOK);
                else if (ourPieces & sqBB(stopSq)) add1(EvalIdx::PASSED_BLOCKED_OWN);
            } else if (!(st.allAtt[Them] & sqBB(stopSq))) {
                add1(EvalIdx::PASSED_SAFE_BASE + r);
                if (!(occ & fwd) && !(st.allAtt[Them] & fwd)) {
                    add1(EvalIdx::PASSED_FREE_BASE + r);
                }
            }
            if (st.allAtt[Us] & sqBB(stopSq)) {
                add1(EvalIdx::PASSED_SUPPORTED_STOP);
            }
            if (r >= 3) {
                Bitboard fwdOur = fwd & st.allAtt[Us];
                Bitboard fwdEnemy = fwd & st.allAtt[Them];
                if (fwdOur)   addN(EvalIdx::PASSED_PATH_OUR_ATT, popcount(fwdOur));
                if (fwdEnemy) addN(EvalIdx::PASSED_PATH_ENEMY_ATT, popcount(fwdEnemy));
            }
            if (st.pawnAtt[Us] & sqBB(sq)) {
                add1(EvalIdx::PASSED_DEFENDED_BASE + r);
                if (pawnEndgame) add1(EvalIdx::PAWN_EG_PROTECTED_PASSER);
            }
            if (r >= 2) {
                addN(EvalIdx::PASSED_KING_OUR_BASE + r,    int(Attacks::SQUARE_DIST[ourK][stopSq]));
                addN(EvalIdx::PASSED_KING_THEIR_BASE + r,  int(Attacks::SQUARE_DIST[theirK][stopSq]));
                addN(EvalIdx::PASSED_PROMO_OUR_BASE + r,   int(Attacks::SQUARE_DIST[ourK][promoSq]));
                addN(EvalIdx::PASSED_PROMO_THEIR_BASE + r, int(Attacks::SQUARE_DIST[theirK][promoSq]));
            }

            Bitboard behindFile = Attacks::FORWARD_FILE[Them][sq];
            if (behindFile & pos.pieces(Us, ROOK))   add1(EvalIdx::PASSED_ROOK_BEHIND_OUR);
            if (behindFile & pos.pieces(Them, ROOK)) add1(EvalIdx::PASSED_ROOK_BEHIND_THEIR);
            if (behindFile & pos.pieces(Us, QUEEN))  add1(EvalIdx::PASSED_QUEEN_BEHIND_OUR);
            if (behindFile & theirQueens)            add1(EvalIdx::PASSED_QUEEN_BEHIND_THEIR);

            if (pawnEndgame && !(fwd & occ)) {
                int stepsToPromo = (r == 1) ? 5 : (7 - r);
                int enemyDist = int(Attacks::SQUARE_DIST[theirK][promoSq]) - (pos.sideToMove == Them ? 1 : 0);
                if (stepsToPromo < enemyDist) {
                    add1(EvalIdx::PASSED_UNSTOPPABLE);
                }
            }
        }
    }

    if (st.ksAttackers[Us] >= 1) {
        Bitboard theirNonKQ = st.pawnAtt[Them] | st.knightAtt[Them] | st.bishopAtt[Them] | st.rookAtt[Them];
        Bitboard weakKingSq = st.kingAtt[Them] & st.allAtt[Us] & ~theirNonKQ;
        addKSN(EvalIdx::KS_WEAK_SQ, popcount(weakKingSq));
        if (weakKingSq & st.attByTwo[Us]) addKSN(EvalIdx::KS_WEAK_SQ_BY_TWO, popcount(weakKingSq & st.attByTwo[Us]));

        Bitboard safe = ~ourPieces & (~st.allAtt[Them] | (weakKingSq & st.attByTwo[Us]));
        Bitboard unsafeSq = (st.ksAttackers[Us] >= 2) ? (~ourPieces & ~safe & ~st.pawnAtt[Them]) : 0;
        Bitboard checkMask = safe | unsafeSq;
        Bitboard bCands = Attacks::BISHOP_RAYS[theirK] & (st.bishopAtt[Us] | st.queenAtt[Us]) & checkMask;
        Bitboard rCands = Attacks::ROOK_RAYS[theirK]   & (st.rookAtt[Us]   | st.queenAtt[Us]) & checkMask;
        Bitboard bRay = bCands ? Attacks::bishopAttacks(theirK, occ) : 0;
        Bitboard rRay = rCands ? Attacks::rookAttacks(theirK, occ)   : 0;

        Bitboard nChecksAll = Attacks::knightAttacks(theirK) & st.knightAtt[Us] & checkMask;
        Bitboard bChecksAll = bRay & st.bishopAtt[Us] & checkMask;
        Bitboard rChecksAll = rRay & st.rookAtt[Us] & checkMask;
        Bitboard qChecksAll = (bRay | rRay) & st.queenAtt[Us] & checkMask;

        Bitboard nChecks = nChecksAll & safe;
        Bitboard bChecks = bChecksAll & safe;
        Bitboard rChecks = rChecksAll & safe;
        Bitboard qSafe   = qChecksAll & safe;
        Bitboard qContact = qSafe & st.kingAtt[Them] & st.attByTwo[Us];
        Bitboard qDistant = qSafe ^ qContact;

        if (nChecks)  addKSN(EvalIdx::KS_SAFE_CHECK_N, popcount(nChecks));
        if (bChecks)  addKSN(EvalIdx::KS_SAFE_CHECK_B, popcount(bChecks));
        if (rChecks)  addKSN(EvalIdx::KS_SAFE_CHECK_R, popcount(rChecks));
        if (qDistant) addKSN(EvalIdx::KS_SAFE_CHECK_Q, popcount(qDistant));
        if (qContact) addKSN(EvalIdx::KS_CONTACT_Q_CHECK, popcount(qContact));

        if (nChecksAll & unsafeSq) addKSN(EvalIdx::KS_UNSAFE_CHECK_N, popcount(nChecksAll & unsafeSq));
        if (bChecksAll & unsafeSq) addKSN(EvalIdx::KS_UNSAFE_CHECK_B, popcount(bChecksAll & unsafeSq));
        if (rChecksAll & unsafeSq) addKSN(EvalIdx::KS_UNSAFE_CHECK_R, popcount(rChecksAll & unsafeSq));
        if (qChecksAll & unsafeSq) addKSN(EvalIdx::KS_UNSAFE_CHECK_Q, popcount(qChecksAll & unsafeSq));

        addKSN(EvalIdx::KS_KNIGHT_DEF, popcount(st.knightAtt[Them] & st.kingZone[Them]));
        addKSN(EvalIdx::KS_BISHOP_DEF, popcount(st.bishopAtt[Them] & st.kingZone[Them]));
        addKSN(EvalIdx::KS_ROOK_DEF,   popcount(st.rookAtt[Them]   & st.kingZone[Them]));
        addKSN(EvalIdx::KS_QUEEN_DEF,  popcount(st.queenAtt[Them]  & st.kingZone[Them]));
        addKSN(EvalIdx::KS_PINNED_DEF, popcount(pos.blockersForKing[Them] & theirPieces));
        addKSN(EvalIdx::KS_SLIDER_PIN, popcount(pos.pinners[Them]));
        addKSN(EvalIdx::KS_KING_RING_PAWN, popcount(st.pawnAtt[Us] & st.kingZone[Them]));
        if (flankAttCnt) addKSN(EvalIdx::KS_FLANK_ATTACK, flankAttCnt);
        if (std::abs(fileOf(ourK) - fileOf(theirK)) >= 3) addKS1(EvalIdx::KS_OPP_CASTLED);
        if (st.bCount[Us] >= 2) addKS1(EvalIdx::KS_BISHOP_PAIR);
        if (!(st.kingAtt[Them] & ~theirPieces & ~st.allAtt[Us])) addKS1(EvalIdx::KS_NO_ESCAPE_SQ);
        int innerAtt = popcount(st.allAtt[Us] & st.kingAtt[Them]) + popcount(st.attByTwo[Us] & st.kingAtt[Them]);
        if (innerAtt) addKSN(EvalIdx::KS_INNER_RING_ATT, innerAtt);

        if (!st.qCount[Us]) addKS1(EvalIdx::KS_NO_QUEEN);
        if (st.ksAttackers[Us] >= 2) addKSN(EvalIdx::KS_ATTACKERS_MULT, st.ksAttackers[Us] - 1);
        addKS1(EvalIdx::KS_OFFSET);
    } else {
        if constexpr (Trace) {
            for (int k = 0; k < EvalIdx::KS_COUNT; ++k) trace->ks[Us][k] = 0;
        } else {
            st.ksDanger[Us] = 0;
        }
    }
}

template<bool Trace, typename W>
inline int evaluateImplW(const Position& pos, const W& wt, EvalTrace* trace) {
    if constexpr (!Trace) {
        if (!g_tablesInited) initTables(wt.L);
#ifdef SEARCH_PROFILE
        g_searchProf.evalCalls++;
#endif
        uint32_t eKey32 = uint32_t(pos.hash >> 32);
        const EvalCacheEntry& ec = g_evalCache[pos.hash & EC_HASH_MASK];
        if (ec.valid && ec.key32 == eKey32) {
#ifdef SEARCH_PROFILE
            g_searchProf.ecHits++;
#endif
            int eval = int(ec.eval);
            if (pos.halfmove > 16) eval = (eval * (128 - int(pos.halfmove))) / 112;
            return eval;
        }
    }

    Score score = 0;
    EvalState st;
    st.ksq[WHITE]   = pos.kingSq(WHITE);
    st.ksq[BLACK]   = pos.kingSq(BLACK);
    st.kFlip[WHITE] = (fileOf(st.ksq[WHITE]) < 4) ? 7 : 0;
    st.kFlip[BLACK] = (fileOf(st.ksq[BLACK]) < 4) ? 7 : 0;
    st.kBuck[WHITE] = kingBucket(WHITE, st.ksq[WHITE]);
    st.kBuck[BLACK] = kingBucket(BLACK, st.ksq[BLACK]);

    if constexpr (Trace) {
        Score dummyS, dummyD;
        int16_t dummyKs[2];
        evaluatePawnsAndKings<true, W>(pos, wt, st.ksq, st.kFlip, st.kBuck, dummyS, dummyD, st.passed, dummyKs, trace);
        st.ksDanger[0] = st.ksDanger[1] = 0;
    } else {
        Key pkKey = pos.pawnHash
                  ^ Zobrist::PIECE_KEYS[WHITE][KING][st.ksq[WHITE]]
                  ^ Zobrist::PIECE_KEYS[BLACK][KING][st.ksq[BLACK]];
        uint32_t pkTag = uint32_t(pkKey >> 32);
        PawnKingEntry& pke = g_pkTable[pkKey & PK_HASH_MASK];
        if (pke.key32 != pkTag || (pke.key32 == 0 && pke.score == 0 && pke.passed[0] == 0 && pke.passed[1] == 0)) {
#ifdef SEARCH_PROFILE
            g_searchProf.pkMisses++;
#endif
            Score pkScore, pkEgDist;
            Bitboard pkPassed[2];
            int16_t pkKs[2];
            evaluatePawnsAndKings<false, W>(pos, wt, st.ksq, st.kFlip, st.kBuck, pkScore, pkEgDist, pkPassed, pkKs, nullptr);
            pke.key32 = pkTag;
            pke.score = pkScore;
            pke.egDistScore = pkEgDist;
            pke.passed[0] = pkPassed[0];
            pke.passed[1] = pkPassed[1];
            pke.ksPawn[0] = pkKs[0];
            pke.ksPawn[1] = pkKs[1];
        }
        score += pke.score;
        if (pos.phase <= 10) score += pke.egDistScore;
        st.passed[0] = pke.passed[0];
        st.passed[1] = pke.passed[1];
        st.ksDanger[0] = pke.ksPawn[0];
        st.ksDanger[1] = pke.ksPawn[1];
    }

    st.occ = pos.occupied();
    st.pawns[WHITE] = pos.pieces(WHITE, PAWN);
    st.pawns[BLACK] = pos.pieces(BLACK, PAWN);
    st.pawnAtt[WHITE] = pawnAttacksInline<WHITE>(st.pawns[WHITE]);
    st.pawnAtt[BLACK] = pawnAttacksInline<BLACK>(st.pawns[BLACK]);
    st.kingAtt[WHITE] = Attacks::kingAttacks(st.ksq[WHITE]);
    st.kingAtt[BLACK] = Attacks::kingAttacks(st.ksq[BLACK]);
    st.allAtt[WHITE] = st.pawnAtt[WHITE] | st.kingAtt[WHITE];
    st.allAtt[BLACK] = st.pawnAtt[BLACK] | st.kingAtt[BLACK];
    st.attByTwo[WHITE] = st.pawnAtt[WHITE] & st.kingAtt[WHITE];
    st.attByTwo[BLACK] = st.pawnAtt[BLACK] & st.kingAtt[BLACK];
    st.kingZone[WHITE] = st.kingAtt[WHITE] | sqBB(st.ksq[WHITE]) | (st.kingAtt[WHITE] << 8);
    st.kingZone[BLACK] = st.kingAtt[BLACK] | sqBB(st.ksq[BLACK]) | (st.kingAtt[BLACK] >> 8);

    st.pawnCount[WHITE] = popcount(st.pawns[WHITE]);
    st.pawnCount[BLACK] = popcount(st.pawns[BLACK]);
    st.nCount[WHITE] = popcount(pos.pieces(WHITE, KNIGHT));
    st.nCount[BLACK] = popcount(pos.pieces(BLACK, KNIGHT));
    st.bCount[WHITE] = popcount(pos.pieces(WHITE, BISHOP));
    st.bCount[BLACK] = popcount(pos.pieces(BLACK, BISHOP));
    st.rCount[WHITE] = popcount(pos.pieces(WHITE, ROOK));
    st.rCount[BLACK] = popcount(pos.pieces(BLACK, ROOK));
    st.qCount[WHITE] = popcount(pos.pieces(WHITE, QUEEN));
    st.qCount[BLACK] = popcount(pos.pieces(BLACK, QUEEN));

    evaluatePiecesSide<Trace, WHITE, W>(pos, wt, st, score, trace);
    evaluatePiecesSide<Trace, BLACK, W>(pos, wt, st, score, trace);

    evaluateThreatsAndKSSide<Trace, WHITE, W>(pos, wt, st, score, trace);
    evaluateThreatsAndKSSide<Trace, BLACK, W>(pos, wt, st, score, trace);

    if constexpr (Trace) {
        trace->linear[EvalIdx::TEMPO] += int16_t(pos.sideToMove == WHITE ? 1 : -1);
    } else {
        if (pos.sideToMove == WHITE) score += wt.lin(EvalIdx::TEMPO);
        else score -= wt.lin(EvalIdx::TEMPO);
    }

    Bitboard allPawns = st.pawns[WHITE] | st.pawns[BLACK];
    int totalPawns = st.pawnCount[WHITE] + st.pawnCount[BLACK];
    int bothFlanks = ((allPawns & (FILE_A | FILE_B | FILE_C)) && (allPawns & (FILE_F | FILE_G | FILE_H))) ? 1 : 0;
    int pawnEndgame = (pos.phase == 0 && totalPawns > 0) ? 1 : 0;

    // Pure Pawn Endgame specialized terms (0 cost in 98% of nodes!)
    if (pawnEndgame) {
        int bestSteps[2] = {99, 99};
        for (int c = 0; c < 2; ++c) {
            Color us = Color(c), them = ~us;
            Bitboard pp = st.passed[c];
            while (pp) {
                int sq = popLsb(pp);
                Bitboard fwd = Attacks::FORWARD_FILE[us][sq];
                if (fwd & st.occ) continue;
                int r = (us == WHITE) ? rankOf(sq) : (7 - rankOf(sq));
                int promoSq = makeSquare(fileOf(sq), us == WHITE ? 7 : 0);
                int steps = (r == 1) ? 5 : (7 - r);
                int enemyDist = int(Attacks::SQUARE_DIST[st.ksq[them]][promoSq]) - (pos.sideToMove == them ? 1 : 0);
                if (steps < enemyDist) {
                    int eff = steps * 2 - (pos.sideToMove == us ? 1 : 0);
                    if (eff < bestSteps[c]) bestSteps[c] = eff;
                }
            }
        }
        if (bestSteps[WHITE] < bestSteps[BLACK]) {
            if constexpr (Trace) trace->linear[EvalIdx::PAWN_EG_FASTER_PROMO] += 1;
            else score += wt.lin(EvalIdx::PAWN_EG_FASTER_PROMO);
        } else if (bestSteps[BLACK] < bestSteps[WHITE]) {
            if constexpr (Trace) trace->linear[EvalIdx::PAWN_EG_FASTER_PROMO] -= 1;
            else score -= wt.lin(EvalIdx::PAWN_EG_FASTER_PROMO);
        }
        if (fileOf(st.ksq[WHITE]) == fileOf(st.ksq[BLACK]) &&
            std::abs(rankOf(st.ksq[WHITE]) - rankOf(st.ksq[BLACK])) == 2) {
            int oppSign = (pos.sideToMove == BLACK) ? 1 : -1;
            if constexpr (Trace) trace->linear[EvalIdx::PAWN_EG_DIRECT_OPP] += int16_t(oppSign);
            else score += wt.lin(EvalIdx::PAWN_EG_DIRECT_OPP) * oppSign;
        }
    }

    int phase = std::min(pos.phase, 24);

    if constexpr (Trace) {
        int totalPassed = popcount(st.passed[WHITE] | st.passed[BLACK]);
        Bitboard wf = st.pawns[WHITE]; wf |= wf >> 32; wf |= wf >> 16; wf |= wf >> 8;
        Bitboard bf = st.pawns[BLACK]; bf |= bf >> 32; bf |= bf >> 16; bf |= bf >> 8;
        int asymmetry = popcount(uint64_t((wf ^ bf) & 0xFFULL));
        trace->cx[EvalIdx::CX_PAWNS] = int16_t(totalPawns);
        trace->cx[EvalIdx::CX_BOTH_FLANKS] = int16_t(bothFlanks);
        trace->cx[EvalIdx::CX_PAWN_ENDGAME] = int16_t(pawnEndgame);
        trace->cx[EvalIdx::CX_PASSED] = int16_t(totalPassed);
        trace->cx[EvalIdx::CX_ASYMMETRY] = int16_t(asymmetry);
        trace->cx[EvalIdx::CX_OFFSET] = 1;
        trace->phase = phase;
        trace->scaleWhite = computeScaleFast(pos, WHITE, st.pawnCount, st.nCount, st.bCount, st.rCount, st.qCount);
        trace->scaleBlack = computeScaleFast(pos, BLACK, st.pawnCount, st.nCount, st.bCount, st.rCount, st.qCount);
        trace->mopUp = computeMopUp(pos, st.pawnCount, st.nCount, st.bCount, st.rCount, st.qCount);
        trace->stm = pos.sideToMove;
        return 0;
    }

    int mg = mgScore(score);
    int eg = egScore(score);

    if (st.ksDanger[WHITE] > 0) {
        int d = std::min(st.ksDanger[WHITE], 1600);
        mg += (d * d) / 4096;
        eg += d / 16;
    }
    if (st.ksDanger[BLACK] > 0) {
        int d = std::min(st.ksDanger[BLACK], 1600);
        mg -= (d * d) / 4096;
        eg -= d / 16;
    }

    int scale = 128;
    if (phase < 24) {
        if (eg != 0) {
            int totalPassed = popcount(st.passed[WHITE] | st.passed[BLACK]);
            Bitboard wf = st.pawns[WHITE]; wf |= wf >> 32; wf |= wf >> 16; wf |= wf >> 8;
            Bitboard bf = st.pawns[BLACK]; bf |= bf >> 32; bf |= bf >> 16; bf |= bf >> 8;
            int asymmetry = popcount(uint64_t((wf ^ bf) & 0xFFULL));
            int cx = wt.cx(EvalIdx::CX_PAWNS) * totalPawns
                   + wt.cx(EvalIdx::CX_BOTH_FLANKS) * bothFlanks
                   + wt.cx(EvalIdx::CX_PAWN_ENDGAME) * pawnEndgame
                   + wt.cx(EvalIdx::CX_PASSED) * totalPassed
                   + wt.cx(EvalIdx::CX_ASYMMETRY) * asymmetry
                   + wt.cx(EvalIdx::CX_OFFSET);
            int egSign = (eg > 0) ? 1 : -1;
            int egAbs = std::max(0, std::abs(eg) + cx);
            eg = egSign * egAbs;
        }
        if (!moreThanOne(pos.pieces(WHITE)) || !moreThanOne(pos.pieces(BLACK))) {
            eg += computeMopUp(pos, st.pawnCount, st.nCount, st.bCount, st.rCount, st.qCount);
        }
        scale = computeScaleFast(pos, eg >= 0 ? WHITE : BLACK, st.pawnCount, st.nCount, st.bCount, st.rCount, st.qCount);
        eg = (eg * scale) / 128;
    }

    int eval = (mg * phase + eg * (24 - phase)) / 24;
    // Scale down MG component too in pawnless theoretical draw endings (e.g. KQN vs KQ, KRN vs KR, KN vs K)
    if (scale <= 32) {
        eval = (eval * scale) / 128;
    }
    int stmEval = (pos.sideToMove == WHITE) ? eval : -eval;

    EvalCacheEntry& ec = g_evalCache[pos.hash & EC_HASH_MASK];
    ec.key32 = uint32_t(pos.hash >> 32);
    ec.eval  = int16_t(stmEval);
    ec.valid = 1;

    if (pos.halfmove > 16) {
        stmEval = (stmEval * (128 - int(pos.halfmove))) / 112;
    }

    return stmEval;
}

template<bool Trace>
inline int evaluateImpl(const Position& pos, const Score* L, const int* KS, const int* CX, EvalTrace* trace) {
    RuntimeWeights wt{L, KS, CX};
    return evaluateImplW<Trace, RuntimeWeights>(pos, wt, trace);
}

} // namespace EvalCore
