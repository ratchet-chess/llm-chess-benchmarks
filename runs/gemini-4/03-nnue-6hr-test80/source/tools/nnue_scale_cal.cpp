// Offline NNUE vs Frozen HCE Scale & Accuracy Calibrator (0 games spent!)
// Measures:
//   1. Exact linear scale alignment between NNUE raw logit and frozen ext_hour06_final HCE cp
//      (overall, balanced |hce|<=400cp, and per piece-count bucket 0..7)
//   2. Held-out accuracy comparison (Val BCE & Val MSE) on quiet-labeled.epd (10% val split)
//      AND test80-val-500k.bullet vs frozen HCE
//   3. Recommended NNUE SCALE for ext_hour06_final's search margins

#include "../attacks.h"
#include "../zobrist.h"
#include "../position.h"
#include "../eval_core.h"
#include "../eval_params.h"
#include "../nnue.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

struct BulletEntry {
    uint64_t occ;
    uint8_t  pcs[16];
    int16_t  score;
    uint8_t  result;
    uint8_t  ksq;
    uint8_t  opp_ksq;
    uint8_t  extra[3];
};

struct HceConstWeights {
    static constexpr const Score* L = EvalParams::LINEAR;
    static constexpr const int* KS = EvalParams::KS;
    static constexpr const int* CX = EvalParams::CX;
    constexpr Score lin(int idx) const { return EvalParams::LINEAR[idx]; }
    constexpr int ks(int idx) const { return EvalParams::KS[idx]; }
    constexpr int cx(int idx) const { return EvalParams::CX[idx]; }
};

static double sigmoid(double x) {
    x = std::clamp(x, -20.0, 20.0);
    return 1.0 / (1.0 + std::exp(-x));
}

static bool bulletToPos(const BulletEntry& e, Position& pos) {
    pos.clear();
    uint64_t bb = e.occ;
    int idx = 0;
    while (bb) {
        int sq = __builtin_ctzll(bb);
        bb &= bb - 1;
        uint8_t nib = (e.pcs[idx >> 1] >> ((idx & 1) << 2)) & 0xF;
        int pt   = nib & 7;
        int side = (nib >> 3) & 1; // 0=STM(WHITE), 1=NSTM(BLACK)
        Color c = Color(side);
        Bitboard b = sqBB(sq);
        pos.colorBB[c] |= b;
        pos.pieceBB[pt] |= b;
        pos.board[sq] = makePiece(c, PieceType(pt));
        Key k = Zobrist::PIECE_KEYS[c][pt][sq];
        pos.hash ^= k;
        if (pt == PAWN) pos.pawnHash ^= k;
        pos.phase += PHASE_WEIGHT[pt];
        idx++;
    }
    pos.sideToMove = WHITE;
    pos.castling = 0;
    pos.epSquare = SQ_NONE;
    pos.halfmove = 0;
    pos.fullmove = 20;
    if (!pos.pieces(WHITE, KING) || !pos.pieces(BLACK, KING)) return false;
    pos.updateThreats();
    return true;
}

int main(int argc, char** argv) {
    Attacks::init();
    Zobrist::init();
    EvalCore::initTables(EvalParams::LINEAR);
    NNUE::init();

    if (argc >= 2) {
        if (!NNUE::loadFromFile(argv[1])) {
            std::cerr << "Failed to load weights: " << argv[1] << "\n";
            return 1;
        }
    }
    // Use reference scale=400 internally so raw logit = eval_400 / 400.0
    NNUE::setEvalScale(400);
    constexpr HceConstWeights hceW{};

    // 1. Evaluate quiet-labeled.epd 10% validation slice (idx % 10 == 9)
    std::vector<double> qlHce, qlNnue400, qlRes;
    std::vector<int> qlBucket;
    {
        std::ifstream in("resources/datasets/quiet-labeled.epd");
        std::string line;
        size_t idx = 0;
        Position pos;
        while (std::getline(in, line)) {
            if (line.empty()) continue;
            size_t cur = idx++;
            if ((cur % 10) != 9) continue;
            size_t q1 = line.find('"');
            if (q1 == std::string::npos) continue;
            size_t q2 = line.find('"', q1 + 1);
            if (q2 == std::string::npos) continue;
            double res = 0.5;
            if (line.compare(q1 + 1, q2 - q1 - 1, "1-0") == 0) res = 1.0;
            else if (line.compare(q1 + 1, q2 - q1 - 1, "0-1") == 0) res = 0.0;
            else if (line.compare(q1 + 1, q2 - q1 - 1, "1/2-1/2") == 0) res = 0.5;
            else continue;

            size_t c9 = line.find("c9");
            if (!pos.setFen(line.substr(0, c9))) continue;

            int h = EvalCore::evaluateImplW<false, HceConstWeights>(pos, hceW, nullptr);
            int n = NNUE::evaluateFreshRaw(pos);
            // Convert both to White perspective
            if (pos.sideToMove == BLACK) { h = -h; n = -n; }
            qlHce.push_back(double(h));
            qlNnue400.push_back(double(n));
            qlRes.push_back(res);
            qlBucket.push_back(NNUEFormat::outputBucket(8, popcount(pos.occupied())));
        }
    }

    // Compute quiet-labeled BCE/MSE for HCE (at K=0.0080) and optimal K for NNUE
    auto evalDataset = [&](const std::vector<double>& scores, const std::vector<double>& res, double K,
                           double& outBce, double& outMse) {
        double bce = 0.0, mse = 0.0;
        for (size_t i = 0; i < scores.size(); ++i) {
            double p = std::clamp(sigmoid(K * scores[i]), 1e-12, 1.0 - 1e-12);
            double y = res[i];
            bce += -(y * std::log(p) + (1.0 - y) * std::log(1.0 - p));
            double d = p - y;
            mse += d * d;
        }
        outBce = bce / double(scores.size());
        outMse = mse / double(scores.size());
    };

    double hceBce = 0, hceMse = 0;
    evalDataset(qlHce, qlRes, 0.0080, hceBce, hceMse);

    // Search best K on quiet-labeled for NNUE (at scale=400)
    double bestK = 0.0040, bestBce = 1e9, bestMse = 1e9;
    for (int s = 150; s <= 600; s += 5) {
        double k = 1.0 / double(s);
        double bce, mse;
        evalDataset(qlNnue400, qlRes, k, bce, mse);
        if (bce < bestBce) { bestBce = bce; bestMse = mse; bestK = k; }
    }
    // Refine around bestK
    double bestLogitScale = 1.0 / bestK;
    // If HCE uses K_hce = 0.0080 (logit = 125 cp), equivalent NNUE SCALE to match HCE WDL slope is:
    // K_hce * (eval_raw * SCALE) == bestK * (eval_raw * 400)  =>  SCALE_wdl = (bestK / 0.0080) * 400
    double scaleMatchWdl = (bestK / 0.0080) * 400.0;

    // Linear regression HCE_cp = alpha * (NNUE_raw_logit), where raw_logit = qlNnue400 / 400.0
    double sumXY_all = 0, sumXX_all = 0;
    double sumXY_bal = 0, sumXX_bal = 0;
    double sumAbsH_bal = 0, sumAbsN_bal = 0;
    double bXY[8] = {}, bXX[8] = {};
    int bCnt[8] = {};
    for (size_t i = 0; i < qlHce.size(); ++i) {
        double x = qlNnue400[i] / 400.0;
        double y = qlHce[i];
        sumXY_all += x * y;
        sumXX_all += x * x;
        if (std::abs(y) <= 400.0 && std::abs(qlNnue400[i]) <= 600.0) {
            sumXY_bal += x * y;
            sumXX_bal += x * x;
            sumAbsH_bal += std::abs(y);
            sumAbsN_bal += std::abs(x);
            int b = qlBucket[i];
            bXY[b] += x * y;
            bXX[b] += x * x;
            bCnt[b]++;
        }
    }

    std::cout << "=== NNUE Scale & Accuracy Calibrator (quiet-labeled.epd 10% val, N=" << qlHce.size() << ") ===\n"
              << std::fixed << std::setprecision(6)
              << "  Frozen HCE (K=0.0080):   Val BCE = " << hceBce << " | Val MSE = " << hceMse << "\n"
              << "  NNUE (best 1/K=" << std::setprecision(1) << bestLogitScale << "cp@400): "
              << std::setprecision(6) << "Val BCE = " << bestBce << " | Val MSE = " << bestMse
              << "  (delta BCE = " << (bestBce - hceBce) << ")\n"
              << std::setprecision(1)
              << "  Scale matching HCE WDL slope (K=0.0080):  SCALE = " << scaleMatchWdl << "\n"
              << "  OLS slope HCE/logit (all positions):      SCALE = " << (sumXY_all / std::max(1e-9, sumXX_all)) << "\n"
              << "  OLS slope HCE/logit (balanced <=400cp):   SCALE = " << (sumXY_bal / std::max(1e-9, sumXX_bal)) << "\n"
              << "  MAD ratio |HCE|/|logit| (balanced):       SCALE = " << (sumAbsH_bal / std::max(1e-9, sumAbsN_bal)) << "\n"
              << "  Per piece-count output bucket OLS slope (balanced):\n";
    for (int b = 0; b < 8; ++b) {
        std::cout << "    Bucket " << b << " (n=" << std::setw(5) << bCnt[b] << "): SCALE = "
                  << std::setw(5) << (bXX[b] > 1e-6 ? (bXY[b] / bXX[b]) : 0.0) << "\n";
    }

    // 2. Also compare HCE vs NNUE on test80-val-500k.bullet (first 50,000 positions)
    {
        std::ifstream tf("resources/datasets/test80-val-500k.bullet", std::ios::binary);
        std::vector<BulletEntry> buf(50000);
        tf.read(reinterpret_cast<char*>(buf.data()), buf.size() * sizeof(BulletEntry));
        size_t nRead = size_t(tf.gcount()) / sizeof(BulletEntry);

        double hceEvalMse = 0, nnueEvalMse = 0, hceWdlMse = 0, nnueWdlMse = 0;
        double t80XY = 0, t80XX = 0, t80HceAbs = 0, t80NnueAbs = 0;
        int valid = 0;
        Position pos;
        for (size_t i = 0; i < nRead; ++i) {
            if (!bulletToPos(buf[i], pos)) continue;
            int h = EvalCore::evaluateImplW<false, HceConstWeights>(pos, hceW, nullptr);
            int n = NNUE::evaluateFreshRaw(pos);
            double targetEval = sigmoid(double(buf[i].score) / 400.0);
            double targetWdl  = 0.5 * double(buf[i].result);

            double pH = sigmoid(double(h) * 0.0040); // best scale for HCE on test80? check 1/250 and 1/400
            double pN = sigmoid(double(n) / 400.0);
            hceEvalMse  += (pH - targetEval) * (pH - targetEval);
            nnueEvalMse += (pN - targetEval) * (pN - targetEval);
            hceWdlMse   += (pH - targetWdl)  * (pH - targetWdl);
            nnueWdlMse  += (pN - targetWdl)  * (pN - targetWdl);

            if (std::abs(buf[i].score) <= 400) {
                double x = double(n) / 400.0;
                t80XY += x * double(h);
                t80XX += x * x;
                t80HceAbs += std::abs(double(h));
                t80NnueAbs += std::abs(x);
            }
            valid++;
        }
        std::cout << "=== test80-val-500k slice (N=" << valid << ") ===\n"
                  << std::setprecision(6)
                  << "  Frozen HCE (1/250): evalMSE = " << (hceEvalMse / valid)
                  << " | wdlMSE = " << (hceWdlMse / valid) << "\n"
                  << "  NNUE (1/400):       evalMSE = " << (nnueEvalMse / valid)
                  << " | wdlMSE = " << (nnueWdlMse / valid) << "\n"
                  << std::setprecision(1)
                  << "  test80 balanced OLS HCE/logit: SCALE = " << (t80XY / std::max(1e-9, t80XX))
                  << " | MAD ratio: SCALE = " << (t80HceAbs / std::max(1e-9, t80NnueAbs)) << "\n";
    }

    return 0;
}
