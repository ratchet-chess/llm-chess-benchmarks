// Permanent Evaluation Diagnostic & Search-vs-Static Discrepancy Analyzer (0 games!)
// 1. Decomposes held-out Val BCE and Val MSE across 22 structural/endgame/tactical buckets
//    on resources/datasets/quiet-labeled.epd (index % 10 == 9).
// 2. Scans all HCE weights in eval_params.h for extreme outliers (|w| > 220 excluding material).
// 3. With --search-gap N D, runs our own engine to depth D on N validation positions and
//    reports per-bucket static-vs-search bias and RMSE to pinpoint dynamic HCE blind spots!

#include "../attacks.h"
#include "../zobrist.h"
#include "../position.h"
#include "../eval.h"
#include "../eval_weights.h"
#include "../eval_params.h"
#include "../search.h"

#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <cmath>
#include <algorithm>
#include <iomanip>
#include <thread>
#include <atomic>

struct Bucket {
    std::string name;
    int count = 0;
    double bceSum = 0.0;
    double mseSum = 0.0;
    double absEvalSum = 0.0;
    int searchCnt = 0;
    double diffSqSum = 0.0;
    double diffAbsSum = 0.0;
    double signedBiasSum = 0.0; // (searchScore - staticEval) * sign(staticEval)
};

static int classifyBucket(const Position& pos) {
    int wp = popcount(pos.pieces(WHITE, PAWN));
    int bp = popcount(pos.pieces(BLACK, PAWN));
    int wn = popcount(pos.pieces(WHITE, KNIGHT)), bn = popcount(pos.pieces(BLACK, KNIGHT));
    int wb = popcount(pos.pieces(WHITE, BISHOP)), bb = popcount(pos.pieces(BLACK, BISHOP));
    int wr = popcount(pos.pieces(WHITE, ROOK)),   br = popcount(pos.pieces(BLACK, ROOK));
    int wq = popcount(pos.pieces(WHITE, QUEEN)),  bq = popcount(pos.pieces(BLACK, QUEEN));
    int wMin = wn + wb, bMin = bn + bb;
    int totP = wp + bp;
    int wNpm = wn * 320 + wb * 330 + wr * 500 + wq * 950;
    int bNpm = bn * 320 + bb * 330 + br * 500 + bq * 950;

    bool ocb = (wb == 1 && bb == 1) &&
        (((pos.pieces(WHITE, BISHOP) & LIGHT_SQUARES) != 0) != ((pos.pieces(BLACK, BISHOP) & LIGHT_SQUARES) != 0));
    Bitboard allP = pos.pieces(WHITE, PAWN) | pos.pieces(BLACK, PAWN);
    bool oneFlank = !((allP & (FILE_A | FILE_B | FILE_C)) && (allP & (FILE_F | FILE_G | FILE_H)));

    if (pos.phase == 0) return 0; // 00_PawnEndgame
    if ((wNpm >= bNpm && wp == 0) || (bNpm > wNpm && bp == 0)) {
        if (std::abs(wNpm - bNpm) <= 350) return 1; // 01_0p_SmallMatUp
        return 2; // 02_0p_BigMatUp
    }
    if (ocb && wn + bn + wr + br + wq + bq == 0) {
        if (std::max(wp, bp) <= 2) return 3; // 03_PureOCB_LowPawns
        return 4; // 04_PureOCB_3PlusPawns
    }
    if (ocb && pos.phase <= 10) return 5; // 05_OCB_WithPieces
    if (wr == 1 && br == 1 && wMin + bMin + wq + bq == 0) {
        if (std::max(wp, bp) == 1) return 6; // 06_RvR_1Pawn
        if (wp == bp && oneFlank)  return 7; // 07_RvR_EqOneFlank
        if (wp == bp)              return 8; // 08_RvR_EqBothFlanks
        return 9;                            // 09_RvR_UnequalPawns
    }
    if (wq == 1 && bq == 1 && wMin + bMin + wr + br == 0) return 10; // 10_QvQ
    if (wr + br + wq + bq == 0 && wMin == 1 && bMin == 1) {
        if (std::max(wp, bp) <= 2) return 11; // 11_MvM_LowPawns
        return 12;                            // 12_MvM_3PlusPawns
    }
    if (wq + bq == 0 && pos.phase >= 10) return 13; // 13_Queenless_MG
    if (wq + bq == 0 && pos.phase < 10) {
        if (oneFlank && totP <= 5) return 14; // 14_OtherEG_OneFlank
        return 15;                            // 15_OtherEG_General
    }
    if (wq != bq) return 16; // 16_QueenImbalance
    if (wr != br && wMin != bMin) return 17; // 17_ExchangeImbalance
    int wkf = fileOf(pos.kingSq(WHITE)), bkf = fileOf(pos.kingSq(BLACK));
    if (std::abs(wkf - bkf) >= 3 && pos.phase >= 14) return 18; // 18_MG_OppCastled
    if (pos.phase >= 20) return 19; // 19_Opening_FullBoard
    if (pos.phase >= 14) return 20; // 20_MG_SameSide
    return 21; // 21_Transition_WithQueens
}

int main(int argc, char** argv) {
    Attacks::init();
    Zobrist::init();
    Eval::init();

    int searchGapN = 0;
    int searchGapD = 6;
    int threads = 12;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--search-gap" && i + 2 < argc) {
            searchGapN = std::stoi(argv[++i]);
            searchGapD = std::stoi(argv[++i]);
        } else if (a == "--threads" && i + 1 < argc) {
            threads = std::stoi(argv[++i]);
        }
    }

    static const char* NAMES[22] = {
        "00_PawnEndgame", "01_0p_SmallMatUp", "02_0p_BigMatUp",
        "03_PureOCB_LowP", "04_PureOCB_3+P", "05_OCB_WithPieces",
        "06_RvR_1Pawn", "07_RvR_Eq1Flank", "08_RvR_Eq2Flanks", "09_RvR_UneqP",
        "10_QvQ", "11_MvM_LowP", "12_MvM_3+P",
        "13_Queenless_MG", "14_OtherEG_1Flank", "15_OtherEG_Gen",
        "16_QueenImbal", "17_ExchImbal", "18_MG_OppCastled",
        "19_Opening_Full", "20_MG_SameSide", "21_Transition_Q"
    };
    std::vector<Bucket> buckets(22);
    for (int i = 0; i < 22; ++i) buckets[i].name = NAMES[i];

    std::ifstream in("resources/datasets/quiet-labeled.epd");
    if (!in) { std::cerr << "Cannot open quiet-labeled.epd\n"; return 1; }

    struct ValItem { std::string fen; float res; int b; int staticWhite; };
    std::vector<ValItem> valItems;
    valItems.reserve(75000);

    std::string line;
    size_t idx = 0;
    Position pos;
    constexpr double K = 0.0080;

    while (std::getline(in, line)) {
        if (line.empty()) continue;
        if ((idx++ % 10) != 9) continue;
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
        std::string fen = line.substr(0, c9);
        if (!pos.setFen(fen)) continue;

        int e = Eval::evaluate(pos);
        int wEval = (pos.sideToMove == WHITE) ? e : -e;
        int b = classifyBucket(pos);
        double sig = std::clamp(1.0 / (1.0 + std::exp(-K * double(wEval))), 1e-12, 1.0 - 1e-12);
        double bce = -(double(res) * std::log(sig) + (1.0 - double(res)) * std::log(1.0 - sig));
        double mse = (double(res) - sig) * (double(res) - sig);

        buckets[b].count++;
        buckets[b].bceSum += bce;
        buckets[b].mseSum += mse;
        buckets[b].absEvalSum += std::abs(wEval);

        valItems.push_back({fen, res, b, wEval});
    }

    if (searchGapN > 0) {
        size_t stride = std::max<size_t>(1, valItems.size() / size_t(searchGapN));
        std::vector<size_t> picks;
        for (size_t i = 0; i < valItems.size() && int(picks.size()) < searchGapN; i += stride) {
            picks.push_back(i);
        }
        std::vector<int> searchWhite(picks.size(), 0);
        std::atomic<size_t> next{0};
        std::vector<std::thread> workers;
        for (int t = 0; t < threads; ++t) {
            workers.emplace_back([&]() {
                Searcher s;
                s.setHashMB(16);
                Position p;
                while (true) {
                    size_t k = next.fetch_add(1);
                    if (k >= picks.size()) break;
                    const auto& vi = valItems[picks[k]];
                    p.setFen(vi.fen);
                    s.clearTT();
                    SearchLimits lim;
                    lim.maxDepth = searchGapD;
                    SearchStats st = s.search(p, lim, false);
                    int ws = (p.sideToMove == WHITE) ? st.bestScore : -st.bestScore;
                    searchWhite[k] = ws;
                }
            });
        }
        for (auto& th : workers) th.join();

        for (size_t k = 0; k < picks.size(); ++k) {
            const auto& vi = valItems[picks[k]];
            if (isMateScore(searchWhite[k])) continue;
            double diff = std::clamp(double(searchWhite[k] - vi.staticWhite), -1000.0, 1000.0);
            auto& bk = buckets[vi.b];
            bk.searchCnt++;
            bk.diffSqSum += diff * diff;
            bk.diffAbsSum += std::abs(diff);
            if (vi.staticWhite != 0) {
                double sgn = (vi.staticWhite > 0) ? 1.0 : -1.0;
                // Positive = static eval underestimated advantage; Negative = static eval overestimated advantage!
                bk.signedBiasSum += diff * sgn;
            }
        }
    }

    double totBce = 0.0, totMse = 0.0;
    int totCnt = 0;
    for (const auto& bk : buckets) { totBce += bk.bceSum; totMse += bk.mseSum; totCnt += bk.count; }

    std::cout << "=== EvalDiag (" << totCnt << " held-out val pos, K=" << K << ") ===\n";
    std::cout << "Overall Val BCE: " << std::fixed << std::setprecision(6) << (totBce / totCnt)
              << " | Val MSE: " << (totMse / totCnt) << "\n\n";
    std::cout << std::left << std::setw(20) << "Bucket"
              << std::right << std::setw(7) << "Count"
              << std::setw(10) << "ValBCE"
              << std::setw(10) << "ValMSE"
              << std::setw(9) << "Avg|E|";
    if (searchGapN > 0) {
        std::cout << std::setw(7) << "S_N" << std::setw(9) << "S-E_RMSE"
                  << std::setw(9) << "S-E_MAE" << std::setw(10) << "MagBias";
    }
    std::cout << "\n";

    for (const auto& bk : buckets) {
        if (bk.count == 0) continue;
        std::cout << std::left << std::setw(20) << bk.name
                  << std::right << std::setw(7) << bk.count
                  << std::setw(10) << std::setprecision(5) << (bk.bceSum / bk.count)
                  << std::setw(10) << std::setprecision(5) << (bk.mseSum / bk.count)
                  << std::setw(9) << std::setprecision(1) << (bk.absEvalSum / bk.count);
        if (searchGapN > 0) {
            if (bk.searchCnt > 0) {
                std::cout << std::setw(7) << bk.searchCnt
                          << std::setw(9) << std::setprecision(1) << std::sqrt(bk.diffSqSum / bk.searchCnt)
                          << std::setw(9) << std::setprecision(1) << (bk.diffAbsSum / bk.searchCnt)
                          << std::setw(10) << std::showpos << std::setprecision(1) << (bk.signedBiasSum / bk.searchCnt) << std::noshowpos;
            } else {
                std::cout << std::setw(7) << 0 << std::setw(9) << "-" << std::setw(9) << "-" << std::setw(10) << "-";
            }
        }
        std::cout << "\n";
    }

    // Weight outlier scan
    int extreme = 0;
    std::cout << "\nWeight Outlier Scan (|w| > 220 excl. MAT):\n";
    for (int i = EvalIdx::MAT_END; i < EvalIdx::LINEAR_COUNT; ++i) {
        int mg = mgScore(EvalParams::LINEAR[i]);
        int eg = egScore(EvalParams::LINEAR[i]);
        if (std::abs(mg) > 220 || std::abs(eg) > 220) {
            std::cout << "  LINEAR[" << i << "] = S(" << mg << ", " << eg << ")\n";
            extreme++;
        }
    }
    std::cout << "Total extreme linear weights: " << extreme << " / " << EvalIdx::LINEAR_COUNT << "\n";
    return 0;
}
