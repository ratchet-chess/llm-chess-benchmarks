// Two-Stage Lazy Evaluation Error Percentile & Coverage Diagnostic (0 games!)
// Measures |fastEval - fullHCE| (Stage-0) and |stage1Eval - fullHCE| (Stage-1: after
// PawnKingHash + Folded OKB/EKB PSQT + Material Imbalances, BEFORE slider PEXTs/mobility/threats/KS)
// across held-out validation positions from resources/datasets/quiet-labeled.epd.

#include "../attacks.h"
#include "../zobrist.h"
#include "../position.h"
#include "../eval.h"
#include "../eval_core.h"
#include "../eval_params.h"

#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <chrono>

static int evalStage1(const Position& pos) {
    using namespace EvalCore;
    Score score = 0;
    int ksq[2]   = { pos.kingSq(WHITE), pos.kingSq(BLACK) };
    int kFlip[2] = { (fileOf(ksq[WHITE]) < 4) ? 7 : 0, (fileOf(ksq[BLACK]) < 4) ? 7 : 0 };
    int kBuck[2] = { kingBucket(WHITE, ksq[WHITE]), kingBucket(BLACK, ksq[BLACK]) };

    Key pkKey = pos.pawnHash
              ^ Zobrist::PIECE_KEYS[WHITE][KING][ksq[WHITE]]
              ^ Zobrist::PIECE_KEYS[BLACK][KING][ksq[BLACK]];
    uint32_t pkTag = uint32_t(pkKey >> 32);
    PawnKingEntry& pke = g_pkTable[pkKey & PK_HASH_MASK];
    if (pke.key32 != pkTag || (pke.key32 == 0 && pke.score == 0 && pke.passed[0] == 0 && pke.passed[1] == 0)) {
        Score pkScore, pkEgDist;
        Bitboard pkPassed[2];
        int16_t pkKs[2];
        RuntimeWeights wt{EvalParams::LINEAR, EvalParams::KS, EvalParams::CX};
        evaluatePawnsAndKings<false, RuntimeWeights>(pos, wt, ksq, kFlip, kBuck, pkScore, pkEgDist, pkPassed, pkKs, nullptr);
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

    for (int c = 0; c < 2; ++c) {
        Color us = Color(c), them = ~us;
        int okbIdx = (kFlip[us] ? EvalIdx::KING_BUCKETS : 0) + kBuck[us];
        int ekbIdx = (kFlip[them] ? EvalIdx::KING_BUCKETS : 0) + kBuck[them];
        Score sideScore = 0;
        for (int pt = KNIGHT; pt <= QUEEN; ++pt) {
            Bitboard bb = pos.pieces(us, PieceType(pt));
            const Score* okb = FOLDED_OKB[okbIdx][pt];
            const Score* ekb = FOLDED_EKB[ekbIdx][pt];
            while (bb) {
                int sq = popLsb(bb);
                int rsq = (us == WHITE) ? sq : (sq ^ 56);
                sideScore += okb[rsq] + ekb[rsq];
            }
        }
        if (moreThanOne(pos.pieces(us, BISHOP))) sideScore += EvalParams::LINEAR[EvalIdx::BISHOP_PAIR];
        if (us == WHITE) score += sideScore;
        else score -= sideScore;
    }

    int ph = std::min(pos.phase, 24);
    int e = (mgScore(score) * ph + egScore(score) * (24 - ph)) / 24;
    return (pos.sideToMove == WHITE) ? e : -e;
}

static void reportDist(const char* name, std::vector<int>& absErrs, std::vector<int>& signedOver) {
    if (absErrs.empty()) return;
    std::sort(absErrs.begin(), absErrs.end());
    std::sort(signedOver.begin(), signedOver.end());
    double meanAbs = 0.0;
    for (int v : absErrs) meanAbs += v;
    meanAbs /= double(absErrs.size());
    size_t n = absErrs.size();
    auto pct = [&](const std::vector<int>& v, double p) {
        return v[std::min(n - 1, size_t(p * double(n)))];
    };
    std::cout << std::left << std::setw(26) << name
              << " N=" << n
              << " mean|err|=" << std::fixed << std::setprecision(1) << meanAbs
              << " | p95=" << pct(absErrs, 0.95)
              << " p98=" << pct(absErrs, 0.98)
              << " p99=" << pct(absErrs, 0.99)
              << " p99.5=" << pct(absErrs, 0.995)
              << " max=" << absErrs.back() << "\n";
}

int main() {
    Attacks::init();
    Zobrist::init();
    Eval::init();

    std::ifstream in("resources/datasets/quiet-labeled.epd");
    std::string line;
    size_t idx = 0;
    Position pos;
    std::vector<int> abs0, over0, abs1, over1, abs1Mg, over1Mg, abs1Eg, over1Eg;

    while (std::getline(in, line)) {
        if (line.empty()) continue;
        if ((idx++ % 10) != 9) continue;
        size_t c9 = line.find("c9");
        if (!pos.setFen(line.substr(0, c9))) continue;
        if (pos.phase < 4) continue;
        if (!moreThanOne(pos.pieces(WHITE, PAWN)) || !moreThanOne(pos.pieces(BLACK, PAWN))) continue;

        Eval::clearPawnTable();
        int full = Eval::evaluate(pos);
        int s0 = pos.fastEval();
        int s1 = evalStage1(pos);

        int e0 = s0 - full;
        int e1 = s1 - full;
        abs0.push_back(std::abs(e0));
        over0.push_back(e0);
        abs1.push_back(std::abs(e1));
        over1.push_back(e1);
        if (pos.phase >= 14) { abs1Mg.push_back(std::abs(e1)); over1Mg.push_back(e1); }
        else { abs1Eg.push_back(std::abs(e1)); over1Eg.push_back(e1); }
    }

    std::cout << "=== Two-Stage Lazy Eval Error Distribution (phase>=4, >=2 pawns each) ===\n";
    reportDist("Stage0 fastEval (all)", abs0, over0);
    reportDist("Stage1 PK+OKB+BP (all)", abs1, over1);
    reportDist("Stage1 PK+OKB+BP (MG>=14)", abs1Mg, over1Mg);
    reportDist("Stage1 PK+OKB+BP (EG<14)", abs1Eg, over1Eg);
    return 0;
}
