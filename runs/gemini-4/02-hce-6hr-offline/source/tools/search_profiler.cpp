// Deep Search-Tree Profiler & Offline Correction-History Ridge Regression Tool (0 games!)
// Compile with -DSEARCH_PROFILE to measure move-ordering cutoff stages, LMR re-search rates,
// pruning trigger rates, QSearch/TT/lazy ratios, and exact Correction History MSE reduction +
// closed-form optimal Ridge regression weights across real search trees!

#include "../attacks.h"
#include "../zobrist.h"
#include "../position.h"
#include "../eval.h"
#include "../search.h"
#include "search_profile_data.h"
#include "san_helper.h"

#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <cmath>
#include <iomanip>
#include <algorithm>
#include <chrono>

static void solveLinearSystem(int n, std::vector<std::vector<double>> A, std::vector<double> b, std::vector<double>& x) {
    x.assign(n, 0.0);
    for (int i = 0; i < n; ++i) {
        int piv = i;
        for (int r = i + 1; r < n; ++r) {
            if (std::abs(A[r][i]) > std::abs(A[piv][i])) piv = r;
        }
        std::swap(A[i], A[piv]);
        std::swap(b[i], b[piv]);
        if (std::abs(A[i][i]) < 1e-12) continue;
        for (int r = i + 1; r < n; ++r) {
            double f = A[r][i] / A[i][i];
            for (int c = i; c < n; ++c) A[r][c] -= f * A[i][c];
            b[r] -= f * b[i];
        }
    }
    for (int i = n - 1; i >= 0; --i) {
        if (std::abs(A[i][i]) < 1e-12) continue;
        double s = b[i];
        for (int c = i + 1; c < n; ++c) s -= A[i][c] * x[c];
        x[i] = s / A[i][i];
    }
}

int main(int argc, char** argv) {
    Attacks::init();
    Zobrist::init();
    Eval::init();

    int numPos = (argc > 1) ? std::stoi(argv[1]) : 80;
    uint64_t nodesPerPos = (argc > 2) ? std::stoull(argv[2]) : 120000;
    bool keepHistAcross = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--keep-hist") keepHistAcross = true;
    }

    std::vector<std::string> fens;
    // Half from UHO.pgn (real game openings), half from quiet-labeled.epd (MG + EG)
    {
        std::ifstream in("resources/fastchess/UHO.pgn");
        std::string line, movesBuf;
        int gIdx = 0;
        auto flush = [&]() {
            if (movesBuf.empty()) return;
            int cur = gIdx++;
            if ((cur % 719) != 5) { movesBuf.clear(); return; }
            Position pos;
            pos.setFen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
            std::istringstream ss(movesBuf);
            std::string tok;
            UndoInfo u;
            bool ok = true;
            while (ss >> tok) {
                if (tok == "1-0" || tok == "0-1" || tok == "1/2-1/2" || tok == "*") break;
                size_t dot = tok.find('.');
                if (dot != std::string::npos) { tok = tok.substr(dot + 1); if (tok.empty()) continue; }
                Move m = parseSanMove(pos, tok);
                if (m == MOVE_NONE) { ok = false; break; }
                pos.makeMove(m, u);
            }
            if (ok && int(fens.size()) < numPos / 2) fens.push_back(pos.toFen());
            movesBuf.clear();
        };
        while (std::getline(in, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            if (line[0] == '[') { if (!movesBuf.empty()) flush(); if (int(fens.size()) >= numPos / 2) break; continue; }
            if (!movesBuf.empty()) movesBuf += ' ';
            movesBuf += line;
        }
        if (!movesBuf.empty() && int(fens.size()) < numPos / 2) flush();
    }
    {
        std::ifstream in("resources/datasets/quiet-labeled.epd");
        std::string line;
        size_t idx = 0;
        Position tmp;
        while (std::getline(in, line) && int(fens.size()) < numPos) {
            if (line.empty()) continue;
            if ((idx++ % 521) != 31) continue;
            size_t c9 = line.find("c9");
            std::string fen = line.substr(0, c9);
            if (tmp.setFen(fen)) fens.push_back(tmp.toFen());
        }
    }

    Searcher searcher;
    searcher.setHashMB(64);
    g_searchProf.reset();

    auto t0 = std::chrono::steady_clock::now();
    uint64_t totalNodes = 0;
    double depthSum = 0.0;
    for (const auto& fen : fens) {
        Position pos;
        pos.setFen(fen);
        if (!keepHistAcross) searcher.clearTT();
        SearchLimits lim;
        lim.maxNodes = nodesPerPos;
        SearchStats st = searcher.search(pos, lim, false);
        totalNodes += st.nodes;
        depthSum += st.completedDepth;
    }
    double secs = std::max(1e-6, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());

    const auto& P = g_searchProf;
    uint64_t totAll = P.mainNodes + P.qNodes;
    std::cout << "=== SearchProfiler (" << fens.size() << " pos x " << nodesPerPos << " nodes, "
              << std::fixed << std::setprecision(2) << secs << "s, "
              << uint64_t(double(totalNodes) / secs) << " nps, avgD=" << (depthSum / fens.size()) << ") ===\n";
    std::cout << "Nodes: main=" << P.mainNodes << " (" << (100.0 * P.mainNodes / std::max<uint64_t>(1, totAll))
              << "%) | qsearch=" << P.qNodes << " (" << (100.0 * P.qNodes / std::max<uint64_t>(1, totAll)) << "%)\n";
    std::cout << "TT:    probes=" << P.ttProbes
              << " | hit=" << (100.0 * P.ttHits / std::max<uint64_t>(1, P.ttProbes)) << "%"
              << " | cutoff=" << (100.0 * P.ttCutoffs / std::max<uint64_t>(1, P.ttProbes)) << "%"
              << " | evalHit=" << (100.0 * P.ttEvalHits / std::max<uint64_t>(1, P.ttProbes)) << "%\n";
    std::cout << "Lazy:  qCut=" << P.lazyQCut << " (" << (100.0 * P.lazyQCut / std::max<uint64_t>(1, P.qNodes))
              << "% of q) | rfpCut=" << P.lazyRfpCut << " (" << (100.0 * P.lazyRfpCut / std::max<uint64_t>(1, P.mainNodes)) << "% of main)\n";
    uint64_t pkProbes = P.evalCalls - P.ecHits;
    std::cout << "Eval:  calls=" << P.evalCalls
              << " | EvalCacheHit=" << (100.0 * P.ecHits / std::max<uint64_t>(1, P.evalCalls)) << "%"
              << " | PKHashHit=" << (100.0 * (pkProbes - P.pkMisses) / std::max<uint64_t>(1, pkProbes)) << "%\n";

    std::cout << "\nWhole-Node Pruning (% of mainNodes):\n"
              << "  RFP=" << P.rfpCut << " (" << (100.0 * P.rfpCut / std::max<uint64_t>(1, P.mainNodes)) << "%)"
              << " | Razor=" << P.razorCut << " (" << (100.0 * P.razorCut / std::max<uint64_t>(1, P.mainNodes)) << "%)"
              << " | NMP=" << P.nmpCut << "/" << P.nmpTry << " (" << (100.0 * P.nmpCut / std::max<uint64_t>(1, P.nmpTry)) << "% cut; verifFail=" << P.nmpVerifFail << "/" << P.nmpVerifTry << ")"
              << " | ProbCut=" << P.pcCut << "/" << P.pcTry << " (" << (100.0 * P.pcCut / std::max<uint64_t>(1, P.pcTry)) << "%)"
              << " | IIR=" << P.iirCnt << "\n";

    std::cout << "Move-Loop Pruning & Ext:\n"
              << "  LMP=" << P.lmpPrune << " FP=" << P.fpPrune << " HLP=" << P.hlpPrune
              << " seeQ=" << P.seeQPrune << " capFP=" << P.capFpPrune << " seeCap=" << P.seeCapPrune << "\n"
              << "  checkExt=" << P.checkExt << " pawn7Ext=" << P.pawn7Ext
              << " | SE try=" << P.seTry << " ext1=" << P.seExt1 << " ext2=" << P.seExt2
              << " multiCut=" << P.seMultiCut << " negExt=" << P.seNegExt << "\n";

    // Beta-cutoff move ordering breakdown
    uint64_t totCut = 0;
    for (int i = 0; i < 7; ++i) totCut += P.cutStage[i];
    static const char* STAGES[7] = {"TT", "GOOD_CAP", "KILLER1", "KILLER2", "COUNTER", "QUIET", "BAD_CAP"};
    std::cout << "\nBeta-Cutoff Stage Breakdown (total=" << totCut << "):\n  ";
    for (int i = 0; i < 7; ++i) {
        std::cout << STAGES[i] << "=" << std::setprecision(1) << (100.0 * P.cutStage[i] / std::max<uint64_t>(1, totCut)) << "% ";
    }
    std::cout << "\n  Move#1=" << (100.0 * P.cutLegalIdx[0] / std::max<uint64_t>(1, totCut)) << "%"
              << " | Top2=" << (100.0 * (P.cutLegalIdx[0] + P.cutLegalIdx[1]) / std::max<uint64_t>(1, totCut)) << "%"
              << " | Top3=" << (100.0 * (P.cutLegalIdx[0] + P.cutLegalIdx[1] + P.cutLegalIdx[2]) / std::max<uint64_t>(1, totCut)) << "%"
              << " | 4+=" << (100.0 * (totCut - P.cutLegalIdx[0] - P.cutLegalIdx[1] - P.cutLegalIdx[2]) / std::max<uint64_t>(1, totCut)) << "%\n";

    // LMR re-search rates
    std::cout << "\nLMR Re-Search Rates:\n";
    for (int q = 1; q >= 0; --q) {
        for (int c = 0; c <= 1; ++c) {
            uint64_t tr = P.lmrTry[q][c], rs = P.lmrRes[q][c];
            std::cout << "  " << (q ? "Quiet  " : "Capture") << " " << (c ? "Cut   " : "NonCut")
                      << ": " << rs << "/" << tr << " (" << std::setprecision(2) << (100.0 * rs / std::max<uint64_t>(1, tr)) << "%)\n";
        }
    }
    std::cout << "  By red(1..7): ";
    for (int r = 1; r <= 7; ++r) {
        if (P.lmrByRed[r]) {
            std::cout << "r" << r << "=" << std::setprecision(1) << (100.0 * P.lmrResByRed[r] / P.lmrByRed[r]) << "% ";
        }
    }
    std::cout << "\n  LMR deeper=" << P.lmrDeeper << " shallower=" << P.lmrShallower << "\n";

    // Correction history accuracy + Ridge Regression
    if (P.corrN > 100) {
        double rawRmse = std::sqrt(P.rawErrSq / P.corrN);
        double curRmse = std::sqrt(P.curErrSq / P.corrN);
        double varRed  = 100.0 * (1.0 - P.curErrSq / std::max(1.0, P.rawErrSq));
        std::cout << "\nCorrection History Accuracy (N=" << P.corrN << ", exact=" << P.corrExactN << "):\n"
                  << "  All updates: Raw RMSE=" << std::setprecision(2) << rawRmse
                  << " cp (MAE=" << (P.rawErrAbs / P.corrN) << ") -> Corrected RMSE=" << curRmse
                  << " cp (MAE=" << (P.curErrAbs / P.corrN) << ") | VarRed=" << std::showpos << varRed << "%" << std::noshowpos << "\n";
        if (P.corrExactN > 10) {
            double exRaw = std::sqrt(P.exactRawSq / P.corrExactN);
            double exCur = std::sqrt(P.exactCurSq / P.corrExactN);
            std::cout << "  EXACT only:  Raw RMSE=" << exRaw << " cp -> Corrected RMSE=" << exCur
                      << " cp | VarRed=" << std::showpos << (100.0 * (1.0 - P.exactCurSq / std::max(1.0, P.exactRawSq))) << "%" << std::noshowpos << "\n";
        }

        // Solve Ridge regression: (X^T X + lambda I) w = X^T y
        // Each feature f_i is raw table entry / 16384.0, so w_i directly equals optimal SearchParams::corr*W!
        constexpr int F = SearchProfileData::MAX_CORR_FEATS;
        std::vector<std::vector<double>> A(F, std::vector<double>(F, 0.0));
        std::vector<double> b(F, 0.0);
        for (int i = 0; i < F; ++i) {
            b[i] = P.xty[i];
            for (int j = 0; j < F; ++j) {
                A[i][j] = (i <= j) ? P.xtx[i][j] : P.xtx[j][i];
            }
            A[i][i] += 1e-2; // tiny ridge for numerical stability on unused features
        }
        std::vector<double> wOpt;
        solveLinearSystem(F, A, b, wOpt);

        // Compute predicted MSE under wOpt: y^T y - 2 w^T (X^T y) + w^T (X^T X) w
        double predSq = P.ySqSum;
        for (int i = 0; i < F; ++i) {
            predSq -= 2.0 * wOpt[i] * P.xty[i];
            for (int j = 0; j < F; ++j) {
                double xij = (i <= j) ? P.xtx[i][j] : P.xtx[j][i];
                predSq += wOpt[i] * xij * wOpt[j];
            }
        }
        double optRmse = std::sqrt(std::max(0.0, predSq) / P.corrN);
        static const char* FNAMES[F] = {"pawn", "ownNp", "enemyNp", "minor", "major", "cont1", "kingPawn", "contPair12", "contPair24", "contPair13"};
        std::cout << "  Offline Ridge Optimal Weights (16384-scale): ";
        for (int i = 0; i < F; ++i) {
            if (P.xtx[i][i] > 1e-6) std::cout << FNAMES[i] << "=" << int(std::llround(wOpt[i])) << " ";
        }
        std::cout << "\n  Predicted RMSE with Optimal Weights: " << optRmse
                  << " cp | VarRed=" << std::showpos << (100.0 * (1.0 - std::max(0.0, predSq) / std::max(1.0, P.rawErrSq))) << "%" << std::noshowpos << "\n";
    }
    return 0;
}
