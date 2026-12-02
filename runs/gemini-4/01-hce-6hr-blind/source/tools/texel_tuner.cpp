// Multi-threaded Analytical Adam Texel Tuner for Gemini 4 HCE 6hr
// Trains all linear tapered (MG, EG) features + non-linear quadratic King Safety + Complexity
// directly on resources/datasets/quiet-labeled.epd with deterministic 90/10 train/val split
// (or 100% production fit with --full).

#include "../attacks.h"
#include "../zobrist.h"
#include "../position.h"
#include "../eval_weights.h"
#include "../eval_core.h"

#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <cmath>
#include <thread>
#include <chrono>
#include <algorithm>
#include <iomanip>
#include <cstring>

struct SparseTerm {
    uint16_t idx;
    int16_t coeff;
};

struct Entry {
    uint32_t linOffset;
    uint16_t linCount;
    uint32_t ksOffset[2];
    uint8_t  ksCount[2];
    int16_t  cx[EvalIdx::CX_COUNT];
    uint8_t  phase;
    uint8_t  scaleWhite;
    uint8_t  scaleBlack;
    int16_t  mopUp;
    float    result; // 1.0, 0.5, 0.0
    bool     isVal;
};

struct Dataset {
    std::vector<Entry> entries;
    std::vector<SparseTerm> linTerms;
    std::vector<SparseTerm> ksTerms;
};

struct ParamSet {
    // 0 .. LINEAR_COUNT-1         : MG linear
    // LINEAR_COUNT .. 2*LC-1      : EG linear
    // 2*LC .. 2*LC+KS_COUNT-1     : KS danger weights
    // 2*LC+KS_COUNT .. +CX_COUNT  : Complexity weights
    static constexpr int N_LIN = EvalIdx::LINEAR_COUNT;
    static constexpr int OFF_MG = 0;
    static constexpr int OFF_EG = N_LIN;
    static constexpr int OFF_KS = 2 * N_LIN;
    static constexpr int OFF_CX = OFF_KS + EvalIdx::KS_COUNT;
    static constexpr int TOTAL  = OFF_CX + EvalIdx::CX_COUNT;

    std::vector<double> w;

    ParamSet() : w(TOTAL, 0.0) {
        // Initialize sensible starting point so quadratic KS & complexity start in active region
        static constexpr double initMatMg[5] = { 90, 320, 340, 500, 980 };
        static constexpr double initMatEg[5] = { 100, 300, 320, 520, 960 };
        for (int i = 0; i < 5; ++i) {
            w[OFF_MG + EvalIdx::MAT_BASE + i] = initMatMg[i];
            w[OFF_EG + EvalIdx::MAT_BASE + i] = initMatEg[i];
        }
        w[OFF_MG + EvalIdx::BISHOP_PAIR] = 30.0;
        w[OFF_EG + EvalIdx::BISHOP_PAIR] = 50.0;
        w[OFF_MG + EvalIdx::TEMPO] = 14.0;
        w[OFF_EG + EvalIdx::TEMPO] = 8.0;

        // Initial positive KS weights so gradient through ReLU(danger > 0) is active immediately!
        w[OFF_KS + EvalIdx::KS_ATT_UNITS_N] = 18.0;
        w[OFF_KS + EvalIdx::KS_ATT_UNITS_B] = 18.0;
        w[OFF_KS + EvalIdx::KS_ATT_UNITS_R] = 28.0;
        w[OFF_KS + EvalIdx::KS_ATT_UNITS_Q] = 48.0;
        w[OFF_KS + EvalIdx::KS_ATTACKER_N]  = 30.0;
        w[OFF_KS + EvalIdx::KS_ATTACKER_B]  = 30.0;
        w[OFF_KS + EvalIdx::KS_ATTACKER_R]  = 45.0;
        w[OFF_KS + EvalIdx::KS_ATTACKER_Q]  = 80.0;
        w[OFF_KS + EvalIdx::KS_SAFE_CHECK_N] = 65.0;
        w[OFF_KS + EvalIdx::KS_SAFE_CHECK_B] = 45.0;
        w[OFF_KS + EvalIdx::KS_SAFE_CHECK_R] = 75.0;
        w[OFF_KS + EvalIdx::KS_SAFE_CHECK_Q] = 95.0;
        w[OFF_KS + EvalIdx::KS_CONTACT_Q_CHECK] = 130.0;
        w[OFF_KS + EvalIdx::KS_WEAK_SQ]      = 40.0;
        w[OFF_KS + EvalIdx::KS_NO_QUEEN]     = -120.0;
        w[OFF_KS + EvalIdx::KS_OPEN_FILE]    = 25.0;
        w[OFF_KS + EvalIdx::KS_SHELTER_MISSING] = 25.0;
        w[OFF_KS + EvalIdx::KS_STORM_CLOSE]  = 25.0;
        w[OFF_KS + EvalIdx::KS_KNIGHT_DEF]   = -15.0;
        w[OFF_KS + EvalIdx::KS_BISHOP_DEF]   = -15.0;
        w[OFF_KS + EvalIdx::KS_ROOK_DEF]     = -10.0;
        w[OFF_KS + EvalIdx::KS_QUEEN_DEF]    = -20.0;
        w[OFF_KS + EvalIdx::KS_PINNED_DEF]   = 25.0;
        w[OFF_KS + EvalIdx::KS_KING_RING_PAWN] = 20.0;
        w[OFF_KS + EvalIdx::KS_BISHOP_XRAY]  = 15.0;
        w[OFF_KS + EvalIdx::KS_ROOK_XRAY]    = 15.0;
        w[OFF_KS + EvalIdx::KS_QUEEN_XRAY]   = 20.0;
        w[OFF_KS + EvalIdx::KS_ATTACKERS_MULT] = 40.0;
        w[OFF_KS + EvalIdx::KS_OFFSET]       = -60.0;

        // Initial Complexity
        w[OFF_CX + EvalIdx::CX_PAWNS] = 4.0;
        w[OFF_CX + EvalIdx::CX_BOTH_FLANKS] = 16.0;
        w[OFF_CX + EvalIdx::CX_PAWN_ENDGAME] = 15.0;
        w[OFF_CX + EvalIdx::CX_OFFSET] = -15.0;
    }
};

static double evaluateEntry(const Dataset& ds, const Entry& e, const std::vector<double>& w,
                            double* grad, double K, double* outLossMse) {
    constexpr int OFF_MG = ParamSet::OFF_MG;
    constexpr int OFF_EG = ParamSet::OFF_EG;
    constexpr int OFF_KS = ParamSet::OFF_KS;
    constexpr int OFF_CX = ParamSet::OFF_CX;

    double mg = 0.0, eg = 0.0;
    const SparseTerm* lt = ds.linTerms.data() + e.linOffset;
    for (uint16_t i = 0; i < e.linCount; ++i) {
        int idx = lt[i].idx;
        double c = double(lt[i].coeff);
        mg += w[OFF_MG + idx] * c;
        eg += w[OFF_EG + idx] * c;
    }

    // Quadratic King Safety
    double danger[2] = {0.0, 0.0};
    for (int side = 0; side < 2; ++side) {
        if (e.ksCount[side] == 0) continue;
        const SparseTerm* kt = ds.ksTerms.data() + e.ksOffset[side];
        double d = 0.0;
        for (uint8_t i = 0; i < e.ksCount[side]; ++i) {
            d += w[OFF_KS + kt[i].idx] * double(kt[i].coeff);
        }
        danger[side] = d;
        if (d > 0.0) {
            double dc = std::min(d, 1600.0);
            double s = (side == WHITE) ? 1.0 : -1.0;
            mg += s * (dc * dc) / 4096.0;
            eg += s * (dc / 16.0);
        }
    }

    // Complexity adjustment on EG
    double egRaw = eg;
    double cxVal = 0.0;
    bool cxActive = false;
    double egSign = (egRaw > 0.0) ? 1.0 : (egRaw < 0.0 ? -1.0 : 0.0);
    if (egSign != 0.0) {
        for (int i = 0; i < EvalIdx::CX_COUNT; ++i) {
            cxVal += w[OFF_CX + i] * double(e.cx[i]);
        }
        double egAbs = std::abs(egRaw) + cxVal;
        if (egAbs > 0.0) {
            eg = egSign * egAbs;
            cxActive = true;
        } else {
            eg = 0.0;
        }
    }

    // Mop-up + Scale
    double egPlusMop = eg + double(e.mopUp);
    int scaleInt = (egPlusMop >= 0.0) ? e.scaleWhite : e.scaleBlack;
    double scale = double(scaleInt) / 128.0;
    double egScaled = egPlusMop * scale;

    double ph = double(e.phase) / 24.0;
    double eval = mg * ph + egScaled * (1.0 - ph);
    double totalScale = (scaleInt <= 32) ? scale : 1.0;
    eval *= totalScale;

    // Sigmoid & BCE loss
    double z = std::clamp(K * eval, -30.0, 30.0);
    double sig = 1.0 / (1.0 + std::exp(-z));
    double r = double(e.result);

    double sigClip = std::clamp(sig, 1e-12, 1.0 - 1e-12);
    double bce = -(r * std::log(sigClip) + (1.0 - r) * std::log(1.0 - sigClip));
    if (outLossMse) {
        double diff = r - sig;
        *outLossMse = diff * diff;
    }

    if (grad) {
        // d(BCE)/d(eval) = K * (sig - r)
        double dEval = K * (sig - r) * totalScale;
        double dMg = dEval * ph;
        double dEgScaled = dEval * (1.0 - ph);
        double dEg = dEgScaled * scale;

        double dEgRaw = 0.0;
        if (egSign != 0.0 && cxActive) {
            dEgRaw = dEg;
            double dCx = dEg * egSign;
            for (int i = 0; i < EvalIdx::CX_COUNT; ++i) {
                grad[OFF_CX + i] += dCx * double(e.cx[i]);
            }
        } else if (egSign == 0.0) {
            dEgRaw = dEg;
        }

        // Linear gradients
        for (uint16_t i = 0; i < e.linCount; ++i) {
            int idx = lt[i].idx;
            double c = double(lt[i].coeff);
            grad[OFF_MG + idx] += dMg * c;
            grad[OFF_EG + idx] += dEgRaw * c;
        }

        // Quadratic King Safety gradients
        for (int side = 0; side < 2; ++side) {
            if (e.ksCount[side] == 0) continue;
            double d = danger[side];
            if (d > 0.0 && d < 1600.0) {
                double s = (side == WHITE) ? 1.0 : -1.0;
                double dDanger = s * (dMg * (2.0 * d / 4096.0) + dEgRaw * (1.0 / 16.0));
                const SparseTerm* kt = ds.ksTerms.data() + e.ksOffset[side];
                for (uint8_t i = 0; i < e.ksCount[side]; ++i) {
                    grad[OFF_KS + kt[i].idx] += dDanger * double(kt[i].coeff);
                }
            }
        }
    }

    return bce;
}

static void writeEvalParamsHeader(const std::string& path, const std::vector<double>& w, double scaleFactor,
                                  const std::string& metaComment) {
    std::ofstream out(path);
    out << "#pragma once\n\n";
    out << "#include \"types.h\"\n";
    out << "#include \"eval_weights.h\"\n\n";
    out << "// Auto-generated by source/tools/texel_tuner.cpp\n";
    out << "// " << metaComment << "\n\n";
    out << "namespace EvalParams {\n\n";

    out << "constexpr Score LINEAR[EvalIdx::LINEAR_COUNT] = {\n";
    for (int i = 0; i < EvalIdx::LINEAR_COUNT; ++i) {
        int mg = int(std::llround(w[ParamSet::OFF_MG + i] * scaleFactor));
        int eg = int(std::llround(w[ParamSet::OFF_EG + i] * scaleFactor));
        if (i % 4 == 0) out << "    ";
        out << "S(" << std::setw(4) << mg << "," << std::setw(4) << eg << ")";
        if (i + 1 < EvalIdx::LINEAR_COUNT) out << ", ";
        if (i % 4 == 3 || i + 1 == EvalIdx::LINEAR_COUNT) out << "\n";
    }
    out << "};\n\n";

    // Notice KS danger scales as sqrt(scaleFactor) for quadratic MG! Keep K fixed so scaleFactor = 1.0!
    // Wait: if we keep K fixed at standard chess centipawn scale (e.g. K = ln(10)/400 = 0.00575646, or K = 0.0062),
    // then scaleFactor == 1.0 and quadratic KS stays 100% EXACT!
    out << "constexpr int KS[EvalIdx::KS_COUNT] = {\n    ";
    for (int i = 0; i < EvalIdx::KS_COUNT; ++i) {
        int v = int(std::llround(w[ParamSet::OFF_KS + i]));
        out << v << (i + 1 < EvalIdx::KS_COUNT ? ", " : "\n");
    }
    out << "};\n\n";

    out << "constexpr int CX[EvalIdx::CX_COUNT] = {\n    ";
    for (int i = 0; i < EvalIdx::CX_COUNT; ++i) {
        int v = int(std::llround(w[ParamSet::OFF_CX + i]));
        out << v << (i + 1 < EvalIdx::CX_COUNT ? ", " : "\n");
    }
    out << "};\n\n";
    out << "} // namespace EvalParams\n";
}

int main(int argc, char** argv) {
    Attacks::init();
    Zobrist::init();

    int epochs = 600;
    double lr = 2.5;
    double l2 = 0.0;
    double l2Psqt = 0.0;
    double K = 0.0080;
    bool fullTrain = false;
    std::string outPath = "source/eval_params.h";
    int numThreads = std::max(1u, std::thread::hardware_concurrency());

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--epochs" && i + 1 < argc) epochs = std::stoi(argv[++i]);
        else if (a == "--lr" && i + 1 < argc) lr = std::stod(argv[++i]);
        else if (a == "--l2" && i + 1 < argc) l2 = std::stod(argv[++i]);
        else if (a == "--l2-psqt" && i + 1 < argc) l2Psqt = std::stod(argv[++i]);
        else if (a == "--k" && i + 1 < argc) K = std::stod(argv[++i]);
        else if (a == "--out" && i + 1 < argc) outPath = argv[++i];
        else if (a == "--threads" && i + 1 < argc) numThreads = std::stoi(argv[++i]);
        else if (a == "--full") fullTrain = true;
    }

    auto tLoad0 = std::chrono::steady_clock::now();
    std::ifstream in("resources/datasets/quiet-labeled.epd");
    if (!in) {
        std::cerr << "Cannot open resources/datasets/quiet-labeled.epd\n";
        return 1;
    }

    std::vector<std::string> rawLines;
    rawLines.reserve(730000);
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty()) rawLines.push_back(std::move(line));
    }
    size_t N = rawLines.size();
    std::cout << "Loaded " << N << " lines. Extracting sparse features on " << numThreads << " threads...\n";

    // Parallel feature extraction
    std::vector<Dataset> threadDs(numThreads);
    std::vector<std::thread> workers;
    for (int t = 0; t < numThreads; ++t) {
        size_t start = (N * t) / numThreads;
        size_t end   = (N * (t + 1)) / numThreads;
        workers.emplace_back([&, t, start, end]() {
            Dataset& tds = threadDs[t];
            tds.entries.reserve(end - start);
            tds.linTerms.reserve((end - start) * 65);
            tds.ksTerms.reserve((end - start) * 16);
            Position pos;
            for (size_t i = start; i < end; ++i) {
                const std::string& l = rawLines[i];
                size_t q1 = l.find('"');
                if (q1 == std::string::npos) continue;
                size_t q2 = l.find('"', q1 + 1);
                if (q2 == std::string::npos) continue;

                float res = 0.5f;
                if (l.compare(q1 + 1, q2 - q1 - 1, "1-0") == 0) res = 1.0f;
                else if (l.compare(q1 + 1, q2 - q1 - 1, "0-1") == 0) res = 0.0f;
                else if (l.compare(q1 + 1, q2 - q1 - 1, "1/2-1/2") == 0) res = 0.5f;
                else continue;

                size_t c9 = l.find("c9");
                if (!pos.setFen(l.substr(0, c9))) continue;

                EvalTrace tr;
                EvalCore::evaluateImpl<true>(pos, nullptr, nullptr, nullptr, &tr);

                Entry e{};
                e.linOffset = uint32_t(tds.linTerms.size());
                uint16_t lc = 0;
                for (int k = 0; k < EvalIdx::LINEAR_COUNT; ++k) {
                    if (tr.linear[k] != 0) {
                        tds.linTerms.push_back({uint16_t(k), tr.linear[k]});
                        lc++;
                    }
                }
                e.linCount = lc;

                for (int side = 0; side < 2; ++side) {
                    e.ksOffset[side] = uint32_t(tds.ksTerms.size());
                    uint8_t kc = 0;
                    for (int k = 0; k < EvalIdx::KS_COUNT; ++k) {
                        if (tr.ks[side][k] != 0) {
                            tds.ksTerms.push_back({uint16_t(k), tr.ks[side][k]});
                            kc++;
                        }
                    }
                    e.ksCount[side] = kc;
                }
                for (int k = 0; k < EvalIdx::CX_COUNT; ++k) e.cx[k] = tr.cx[k];
                e.phase = uint8_t(tr.phase);
                e.scaleWhite = uint8_t(tr.scaleWhite);
                e.scaleBlack = uint8_t(tr.scaleBlack);
                e.mopUp = int16_t(tr.mopUp);
                e.result = res;
                e.isVal = ((i % 10) == 9);
                tds.entries.push_back(e);
            }
        });
    }
    for (auto& th : workers) th.join();
    rawLines.clear();
    rawLines.shrink_to_fit();

    // Merge datasets
    Dataset ds;
    size_t totalEntries = 0, totalLin = 0, totalKs = 0;
    for (int t = 0; t < numThreads; ++t) {
        totalEntries += threadDs[t].entries.size();
        totalLin += threadDs[t].linTerms.size();
        totalKs += threadDs[t].ksTerms.size();
    }
    ds.entries.reserve(totalEntries);
    ds.linTerms.reserve(totalLin);
    ds.ksTerms.reserve(totalKs);

    size_t trainCount = 0, valCount = 0;
    for (int t = 0; t < numThreads; ++t) {
        uint32_t linBase = uint32_t(ds.linTerms.size());
        uint32_t ksBase  = uint32_t(ds.ksTerms.size());
        ds.linTerms.insert(ds.linTerms.end(), threadDs[t].linTerms.begin(), threadDs[t].linTerms.end());
        ds.ksTerms.insert(ds.ksTerms.end(), threadDs[t].ksTerms.begin(), threadDs[t].ksTerms.end());
        for (Entry e : threadDs[t].entries) {
            e.linOffset += linBase;
            e.ksOffset[0] += ksBase;
            e.ksOffset[1] += ksBase;
            if (e.isVal) valCount++;
            else trainCount++;
            ds.entries.push_back(e);
        }
        threadDs[t] = Dataset{};
    }

    auto tLoad1 = std::chrono::steady_clock::now();
    std::cout << "Extracted " << ds.entries.size() << " positions ("
              << trainCount << " train, " << valCount << " val), "
              << ds.linTerms.size() << " linear terms, " << ds.ksTerms.size() << " KS terms in "
              << std::chrono::duration<double>(tLoad1 - tLoad0).count() << "s.\n";

    // Adam optimizer state
    ParamSet params;
    std::vector<double> m(ParamSet::TOTAL, 0.0);
    std::vector<double> v(ParamSet::TOTAL, 0.0);
    constexpr double beta1 = 0.9, beta2 = 0.999, eps = 1e-8;

    std::vector<std::vector<double>> tGrads(numThreads, std::vector<double>(ParamSet::TOTAL, 0.0));
    std::vector<double> tTrainBce(numThreads), tValBce(numThreads), tValMse(numThreads);
    std::vector<size_t> tTrainN(numThreads), tValN(numThreads);

    double bestValBce = 1e9;
    std::vector<double> bestW = params.w;
    int bestEpoch = 0;

    auto tOpt0 = std::chrono::steady_clock::now();
    for (int ep = 1; ep <= epochs; ++ep) {
        workers.clear();
        for (int t = 0; t < numThreads; ++t) {
            size_t start = (ds.entries.size() * t) / numThreads;
            size_t end   = (ds.entries.size() * (t + 1)) / numThreads;
            workers.emplace_back([&, t, start, end]() {
                auto& g = tGrads[t];
                std::fill(g.begin(), g.end(), 0.0);
                double trBce = 0.0, vaBce = 0.0, vaMse = 0.0;
                size_t trN = 0, vaN = 0;
                for (size_t i = start; i < end; ++i) {
                    const Entry& e = ds.entries[i];
                    if (e.isVal && !fullTrain) {
                        double mse = 0.0;
                        vaBce += evaluateEntry(ds, e, params.w, nullptr, K, &mse);
                        vaMse += mse;
                        vaN++;
                    } else {
                        trBce += evaluateEntry(ds, e, params.w, g.data(), K, nullptr);
                        trN++;
                    }
                }
                tTrainBce[t] = trBce;
                tValBce[t] = vaBce;
                tValMse[t] = vaMse;
                tTrainN[t] = trN;
                tValN[t] = vaN;
            });
        }
        for (auto& th : workers) th.join();

        double totalTrBce = 0.0, totalVaBce = 0.0, totalVaMse = 0.0;
        size_t trN = 0, vaN = 0;
        for (int t = 0; t < numThreads; ++t) {
            totalTrBce += tTrainBce[t];
            totalVaBce += tValBce[t];
            totalVaMse += tValMse[t];
            trN += tTrainN[t];
            vaN += tValN[t];
        }
        totalTrBce /= std::max<size_t>(1, trN);
        totalVaBce /= std::max<size_t>(1, vaN);
        totalVaMse /= std::max<size_t>(1, vaN);

        // Cosine learning rate decay
        double curLr = lr * (0.05 + 0.95 * 0.5 * (1.0 + std::cos(3.14159265358979 * double(ep - 1) / double(epochs))));
        double b1Corr = 1.0 - std::pow(beta1, ep);
        double b2Corr = 1.0 - std::pow(beta2, ep);

        // Adam step
        for (int p = 0; p < ParamSet::TOTAL; ++p) {
            double g = 0.0;
            for (int t = 0; t < numThreads; ++t) g += tGrads[t][p];
            g /= double(trN);

            // Optional L2 regularization (separate control for king-bucketed PSQT)
            int linIdx = (p < ParamSet::OFF_EG) ? p : ((p < ParamSet::OFF_KS) ? (p - ParamSet::OFF_EG) : -1);
            if (linIdx >= EvalIdx::PSQT_OKB_BASE && linIdx < EvalIdx::PSQT_EKB_END) {
                g += 2.0 * l2Psqt * params.w[p];
            } else if (l2 > 0.0 && linIdx >= EvalIdx::MAT_END) {
                g += 2.0 * l2 * params.w[p];
            }

            m[p] = beta1 * m[p] + (1.0 - beta1) * g;
            v[p] = beta2 * v[p] + (1.0 - beta2) * g * g;
            double mh = m[p] / b1Corr;
            double vh = v[p] / b2Corr;
            params.w[p] -= curLr * mh / (std::sqrt(vh) + eps);
        }

        // Keep PSQT zero-mean per piece type? Actually material + PSQT are jointly regularized so they self-center!
        // Still, clamp KS weights to reasonable range to avoid numerical explosion
        for (int k = 0; k < EvalIdx::KS_COUNT; ++k) {
            params.w[ParamSet::OFF_KS + k] = std::clamp(params.w[ParamSet::OFF_KS + k], -400.0, 400.0);
        }

        double trackLoss = fullTrain ? totalTrBce : totalVaBce;
        if (trackLoss < bestValBce) {
            bestValBce = trackLoss;
            bestW = params.w;
            bestEpoch = ep;
        }

        if (ep == 1 || ep % 50 == 0 || ep == epochs) {
            double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - tOpt0).count();
            std::cout << "Epoch " << std::setw(4) << ep
                      << " | trainBCE=" << std::fixed << std::setprecision(6) << totalTrBce;
            if (!fullTrain) {
                std::cout << " | valBCE=" << totalVaBce << " | valMSE=" << totalVaMse;
            }
            std::cout << " | matMG=("
                      << int(std::llround(params.w[0])) << ","
                      << int(std::llround(params.w[1])) << ","
                      << int(std::llround(params.w[2])) << ","
                      << int(std::llround(params.w[3])) << ","
                      << int(std::llround(params.w[4])) << ")"
                      << " | t=" << std::setprecision(1) << sec << "s\n";
        }
    }

    // Center PSQT per piece type by folding mean into Material for clean interpretability!
    for (int pt = 0; pt < 5; ++pt) {
        int rLo = (pt == PAWN) ? 1 : 0;
        int rHi = (pt == PAWN) ? 6 : 7;
        double sumMg = 0.0, sumEg = 0.0;
        int cnt = 0;
        for (int r = rLo; r <= rHi; ++r) {
            for (int f = 0; f < 8; ++f) {
                int idx = EvalIdx::PSQT_BASE + pt * 64 + makeSquare(f, r);
                sumMg += bestW[ParamSet::OFF_MG + idx];
                sumEg += bestW[ParamSet::OFF_EG + idx];
                cnt++;
            }
        }
        double avgMg = sumMg / cnt;
        double avgEg = sumEg / cnt;
        bestW[ParamSet::OFF_MG + EvalIdx::MAT_BASE + pt] += avgMg;
        bestW[ParamSet::OFF_EG + EvalIdx::MAT_BASE + pt] += avgEg;
        for (int r = rLo; r <= rHi; ++r) {
            for (int f = 0; f < 8; ++f) {
                int idx = EvalIdx::PSQT_BASE + pt * 64 + makeSquare(f, r);
                bestW[ParamSet::OFF_MG + idx] -= avgMg;
                bestW[ParamSet::OFF_EG + idx] -= avgEg;
            }
        }
    }

    std::ostringstream meta;
    meta << "epochs=" << epochs << " bestEpoch=" << bestEpoch
         << " K=" << K << " l2=" << l2
         << (fullTrain ? " fullTrainBCE=" : " bestValBCE=") << std::fixed << std::setprecision(6) << bestValBce;
    writeEvalParamsHeader(outPath, bestW, 1.0, meta.str());
    std::cout << "Wrote tuned parameters to " << outPath << " (" << meta.str() << ")\n";

    // Print summary of key learned weights
    std::cout << "Learned Material MG: ";
    for (int i = 0; i < 5; ++i) std::cout << int(std::llround(bestW[ParamSet::OFF_MG + i])) << " ";
    std::cout << "\nLearned Material EG: ";
    for (int i = 0; i < 5; ++i) std::cout << int(std::llround(bestW[ParamSet::OFF_EG + i])) << " ";
    std::cout << "\nLearned BishopPair: (" << int(std::llround(bestW[ParamSet::OFF_MG + EvalIdx::BISHOP_PAIR]))
              << ", " << int(std::llround(bestW[ParamSet::OFF_EG + EvalIdx::BISHOP_PAIR])) << ")\n";
    std::cout << "Learned Tempo: (" << int(std::llround(bestW[ParamSet::OFF_MG + EvalIdx::TEMPO]))
              << ", " << int(std::llround(bestW[ParamSet::OFF_EG + EvalIdx::TEMPO])) << ")\n";
    std::cout << "Learned KS weights: ";
    for (int i = 0; i < EvalIdx::KS_COUNT; ++i) std::cout << int(std::llround(bestW[ParamSet::OFF_KS + i])) << " ";
    std::cout << "\nLearned CX weights: ";
    for (int i = 0; i < EvalIdx::CX_COUNT; ++i) std::cout << int(std::llround(bestW[ParamSet::OFF_CX + i])) << " ";
    std::cout << "\n";
    return 0;
}
