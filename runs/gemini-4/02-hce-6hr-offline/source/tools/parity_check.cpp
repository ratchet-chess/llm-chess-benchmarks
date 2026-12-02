#include "../attacks.h"
#include "../zobrist.h"
#include "../position.h"
#include "../eval.h"
#include "../eval_core.h"
#include "../eval_params.h"
#include <iostream>
#include <fstream>
#include <cmath>

int main() {
    Attacks::init();
    Zobrist::init();
    Eval::init();

    std::ifstream in("resources/datasets/quiet-labeled.epd");
    std::string line;
    Position pos;
    int checked = 0, diffs = 0;
    int maxDiff = 0;

    while (std::getline(in, line) && checked < 5000) {
        size_t c9 = line.find("c9");
        if (!pos.setFen(line.substr(0, c9))) continue;
        checked++;

        // keep pkTable warm
        int fast = Eval::evaluate(pos);

        EvalTrace tr;
        EvalCore::evaluateImpl<true>(pos, EvalParams::LINEAR, EvalParams::KS, EvalParams::CX, &tr);
        int mg = 0, eg = 0;
        for (int k = 0; k < EvalIdx::LINEAR_COUNT; ++k) {
            if (tr.linear[k]) {
                mg += mgScore(EvalParams::LINEAR[k]) * tr.linear[k];
                eg += egScore(EvalParams::LINEAR[k]) * tr.linear[k];
            }
        }
        int ksD[2] = {0, 0};
        for (int s = 0; s < 2; ++s) {
            int d = 0;
            for (int k = 0; k < EvalIdx::KS_COUNT; ++k) d += EvalParams::KS[k] * tr.ks[s][k];
            ksD[s] = d;
            if (d > 0) {
                d = std::min(d, 1600);
                int sg = (s == WHITE) ? 1 : -1;
                mg += sg * (d * d) / 4096;
                eg += sg * (d / 16);
            }
        }
        int scale = 128;
        if (tr.phase < 24) {
            if (eg != 0) {
                int cx = 0;
                for (int k = 0; k < EvalIdx::CX_COUNT; ++k) cx += EvalParams::CX[k] * tr.cx[k];
                int sg = (eg > 0) ? 1 : -1;
                eg = sg * std::max(0, std::abs(eg) + cx);
            }
            eg += tr.mopUp;
            scale = (eg >= 0) ? tr.scaleWhite : tr.scaleBlack;
            eg = (eg * scale) / 128;
        }
        int ev = (mg * tr.phase + eg * (24 - tr.phase)) / 24;
        if (scale <= 32) ev = (ev * scale) / 128;
        int stmTr = (tr.stm == WHITE) ? ev : -ev;

        if (std::abs(fast - stmTr) > 2) {
            if (diffs < 10) {
                std::cout << "MISMATCH #" << diffs << " fast=" << fast << " trace=" << stmTr
                          << " diff=" << (fast - stmTr) << " ksD=(" << ksD[0] << "," << ksD[1] << ") fen=" << pos.toFen() << "\n";
            }
            diffs++;
            maxDiff = std::max(maxDiff, std::abs(fast - stmTr));
        }
    }
    std::cout << "Checked " << checked << " positions: diffs(>2cp)=" << diffs << " maxDiff=" << maxDiff << "\n";
    return 0;
}
