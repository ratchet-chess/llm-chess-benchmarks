// Permanent Endgame Scale Factor Optimizer (0 games!)
// Measures optimal multiplicative endgame scales independently on train (90%) and val (10%)
// splits of resources/datasets/quiet-labeled.epd across fine-grained endgame categories.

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
#include <cmath>
#include <algorithm>
#include <iomanip>

struct Item {
    int mg, egRaw, mopUp, phase;
    int curScale;
    int cat;
    float res;
    bool isVal;
};

static int endgameCat(const Position& pos, Color strong) {
    Color weak = ~strong;
    int sp = popcount(pos.pieces(strong, PAWN)), wp = popcount(pos.pieces(weak, PAWN));
    int sn = popcount(pos.pieces(strong, KNIGHT)), wn = popcount(pos.pieces(weak, KNIGHT));
    int sb = popcount(pos.pieces(strong, BISHOP)), wb = popcount(pos.pieces(weak, BISHOP));
    int sr = popcount(pos.pieces(strong, ROOK)),   wr = popcount(pos.pieces(weak, ROOK));
    int sq = popcount(pos.pieces(strong, QUEEN)),  wq = popcount(pos.pieces(weak, QUEEN));
    int sNpm = sn * 320 + sb * 330 + sr * 500 + sq * 950;
    int wNpm = wn * 320 + wb * 330 + wr * 500 + wq * 950;

    Bitboard allP = pos.pieces(WHITE, PAWN) | pos.pieces(BLACK, PAWN);
    bool oneFlank = !((allP & (FILE_A | FILE_B | FILE_C)) && (allP & (FILE_F | FILE_G | FILE_H)));
    bool ocb = (sb == 1 && wb == 1) &&
        (((pos.pieces(WHITE, BISHOP) & LIGHT_SQUARES) != 0) != ((pos.pieces(BLACK, BISHOP) & LIGHT_SQUARES) != 0));

    if (pos.phase == 0) return 0; // PawnEG
    if (sp == 0) {
        if (sNpm - wNpm <= 350 && wp == 0) return 1; // 0p_MinorUp_NoWeakP
        if (sNpm - wNpm <= 350 && wp > 0)  return 2; // 0p_MinorUp_HasWeakP
        return 3;                                     // 0p_BigMatUp
    }
    if (ocb && sn + wn + sr + wr + sq + wq == 0) {
        if (sp == 1)           return 4; // PureOCB_1p
        if (sp - wp <= 1)      return 5; // PureOCB_Diff<=1
        return 6;                        // PureOCB_Diff>=2
    }
    if (ocb && pos.phase <= 10) return 7; // OCB_WithPieces
    if (sr == 1 && wr == 1 && sn + wn + sb + wb + sq + wq == 0) {
        if (sp == 1 && wp == 0) return 8;  // RvR_1v0
        if (sp == 1 && wp == 1) return 9;  // RvR_1v1
        if (sp == wp && oneFlank) return 10; // RvR_Eq_1Flank
        if (sp == wp)             return 11; // RvR_Eq_2Flanks
        if (sp - wp == 1 && oneFlank) return 12; // RvR_+1p_1Flank
        return 13;                               // RvR_Other
    }
    if (sq == 1 && wq == 1 && sn + wn + sb + wb + sr + wr == 0) {
        if (oneFlank) return 14; // QvQ_1Flank
        return 15;               // QvQ_2Flanks
    }
    if (sr + wr + sq + wq == 0 && (sn + sb) == 1 && (wn + wb) == 1) {
        if (sp == 1) return 16; // MvM_1p
        if (oneFlank && sp - wp <= 1) return 17; // MvM_1Flank_Close
        return 18; // MvM_Other
    }
    if (sp == 1 && sNpm > wNpm && sNpm - wNpm <= 250) return 19; // 1p_ExchUp
    if (pos.phase <= 8 && oneFlank && sp - wp <= 1 && sNpm == wNpm) return 20; // GenEG_EqMat_1Flank
    return 21; // Other
}

int main() {
    Attacks::init();
    Zobrist::init();
    Eval::init();

    static const char* CAT_NAMES[22] = {
        "00_PawnEG", "01_0p_MinUp_0w", "02_0p_MinUp_wP", "03_0p_BigMat",
        "04_PureOCB_1p", "05_PureOCB_d<=1", "06_PureOCB_d>=2", "07_OCB_Pieces",
        "08_RvR_1v0", "09_RvR_1v1", "10_RvR_Eq1Flank", "11_RvR_Eq2Flank",
        "12_RvR_+1_1Flk", "13_RvR_Other", "14_QvQ_1Flank", "15_QvQ_2Flank",
        "16_MvM_1p", "17_MvM_1FlkCls", "18_MvM_Other", "19_1p_ExchUp",
        "20_GenEG_Eq1Flk", "21_Other"
    };

    std::ifstream in("resources/datasets/quiet-labeled.epd");
    std::string line;
    size_t idx = 0;
    Position pos;
    std::vector<Item> items;
    items.reserve(250000);

    while (std::getline(in, line)) {
        if (line.empty()) continue;
        size_t cur = idx++;
        bool isVal = ((cur % 10) == 9);
        if (!isVal && (cur % 3) != 0) continue; // use 1/3 of train (~217k) + 100% of val (72k) -> fast!

        size_t q1 = line.find('"');
        if (q1 == std::string::npos) continue;
        size_t q2 = line.find('"', q1 + 1);
        if (q2 == std::string::npos) continue;
        float res = 0.5f;
        if (line.compare(q1 + 1, q2 - q1 - 1, "1-0") == 0) res = 1.0f;
        else if (line.compare(q1 + 1, q2 - q1 - 1, "0-1") == 0) res = 0.0f;
        else if (line.compare(q1 + 1, q2 - q1 - 1, "1/2-1/2") == 0) res = 0.5f;
        else continue;

        size_t c9 = line.find("c9");
        if (!pos.setFen(line.substr(0, c9))) continue;
        if (pos.phase > 12) continue;

        EvalTrace tr;
        EvalCore::evaluateImpl<true>(pos, EvalParams::LINEAR, EvalParams::KS, EvalParams::CX, &tr);

        int mg = 0, eg = 0;
        for (int k = 0; k < EvalIdx::LINEAR_COUNT; ++k) {
            if (tr.linear[k]) {
                mg += mgScore(EvalParams::LINEAR[k]) * tr.linear[k];
                eg += egScore(EvalParams::LINEAR[k]) * tr.linear[k];
            }
        }
        for (int side = 0; side < 2; ++side) {
            int d = 0;
            for (int k = 0; k < EvalIdx::KS_COUNT; ++k) d += EvalParams::KS[k] * tr.ks[side][k];
            if (d > 0) {
                d = std::min(d, 1600);
                int s = (side == WHITE) ? 1 : -1;
                mg += s * (d * d) / 4096;
                eg += s * (d / 16);
            }
        }
        if (eg != 0) {
            int cx = 0;
            for (int k = 0; k < EvalIdx::CX_COUNT; ++k) cx += EvalParams::CX[k] * tr.cx[k];
            int sg = (eg > 0) ? 1 : -1;
            eg = sg * std::max(0, std::abs(eg) + cx);
        }
        eg += tr.mopUp;
        Color strong = (eg >= 0) ? WHITE : BLACK;
        int curScale = (strong == WHITE) ? tr.scaleWhite : tr.scaleBlack;
        int cat = endgameCat(pos, strong);
        items.push_back({mg, eg, tr.mopUp, tr.phase, curScale, cat, res, isVal});
    }

    constexpr double K = 0.0080;
    std::cout << "Loaded " << items.size() << " phase<=12 positions for ScaleOpt.\n\n";
    std::cout << std::left << std::setw(18) << "Category"
              << std::right << std::setw(7) << "TrN" << std::setw(7) << "VaN"
              << std::setw(8) << "CurSc" << std::setw(8) << "OptTr" << std::setw(8) << "OptVa"
              << std::setw(10) << "VaBCE_Cur" << std::setw(10) << "VaBCE_Opt" << std::setw(9) << "Delta\n";

    for (int c = 0; c < 22; ++c) {
        int trN = 0, vaN = 0;
        double avgCur = 0.0;
        for (const auto& it : items) {
            if (it.cat != c) continue;
            if (it.isVal) { vaN++; avgCur += it.curScale; }
            else trN++;
        }
        if (vaN < 20) continue;

        auto evalScale = [&](int sc, bool valOnly) {
            double bce = 0.0;
            int cnt = 0;
            for (const auto& it : items) {
                if (it.cat != c || it.isVal != valOnly) continue;
                int egS = (it.egRaw * sc) / 128;
                int ev = (it.mg * it.phase + egS * (24 - it.phase)) / 24;
                if (sc <= 32) ev = (ev * sc) / 128;
                double p = std::clamp(1.0 / (1.0 + std::exp(-K * double(ev))), 1e-12, 1.0 - 1e-12);
                bce += -(double(it.res) * std::log(p) + (1.0 - double(it.res)) * std::log(1.0 - p));
                cnt++;
            }
            return bce / std::max(1, cnt);
        };

        int bestTr = 128, bestVa = 128;
        double bestTrBce = 1e9, bestVaBce = 1e9;
        for (int sc = 0; sc <= 160; sc += 4) {
            double tb = evalScale(sc, false);
            if (tb < bestTrBce) { bestTrBce = tb; bestTr = sc; }
            double vb = evalScale(sc, true);
            if (vb < bestVaBce) { bestVaBce = vb; bestVa = sc; }
        }
        // Compute current Val BCE
        double curVaBce = 0.0;
        for (const auto& it : items) {
            if (it.cat != c || !it.isVal) continue;
            int egS = (it.egRaw * it.curScale) / 128;
            int ev = (it.mg * it.phase + egS * (24 - it.phase)) / 24;
            if (it.curScale <= 32) ev = (ev * it.curScale) / 128;
            double p = std::clamp(1.0 / (1.0 + std::exp(-K * double(ev))), 1e-12, 1.0 - 1e-12);
            curVaBce += -(double(it.res) * std::log(p) + (1.0 - double(it.res)) * std::log(1.0 - p));
        }
        curVaBce /= vaN;
        double optTrOnVaBce = evalScale(bestTr, true);

        std::cout << std::left << std::setw(18) << CAT_NAMES[c]
                  << std::right << std::setw(7) << trN << std::setw(7) << vaN
                  << std::setw(8) << std::fixed << std::setprecision(1) << (avgCur / vaN)
                  << std::setw(8) << bestTr << std::setw(8) << bestVa
                  << std::setw(10) << std::setprecision(5) << curVaBce
                  << std::setw(10) << std::setprecision(5) << optTrOnVaBce
                  << std::setw(9) << std::showpos << std::setprecision(5) << (optTrOnVaBce - curVaBce) << std::noshowpos << "\n";
    }
    return 0;
}
