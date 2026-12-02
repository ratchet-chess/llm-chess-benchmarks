#include "../attacks.h"
#include "../zobrist.h"
#include "../position.h"
#include "../eval.h"
#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <chrono>
#include <cmath>

struct Sample {
    Position pos;
    double result; // 1.0 = White win, 0.5 = draw, 0.0 = Black win
};

int main(int argc, char** argv) {
    Attacks::init();
    Zobrist::init();

    size_t maxPos = (argc > 1) ? std::stoul(argv[1]) : 100000;
    std::ifstream in("resources/datasets/quiet-labeled.epd");
    if (!in) {
        std::cerr << "Cannot open resources/datasets/quiet-labeled.epd\n";
        return 1;
    }

    std::vector<Sample> samples;
    samples.reserve(maxPos);
    std::string line;
    size_t lineIdx = 0;

    // Use deterministic validation split: every 10th line (index % 10 == 9) = 72,412 validation positions!
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        if ((lineIdx++ % 10) != 9) continue;
        size_t q1 = line.find('"');
        if (q1 == std::string::npos) continue;
        size_t q2 = line.find('"', q1 + 1);
        if (q2 == std::string::npos) continue;

        std::string resStr = line.substr(q1 + 1, q2 - q1 - 1);
        double res = 0.5;
        if (resStr == "1-0") res = 1.0;
        else if (resStr == "0-1") res = 0.0;
        else if (resStr == "1/2-1/2") res = 0.5;
        else continue;

        size_t c9 = line.find("c9");
        std::string fen = line.substr(0, c9);
        Sample s;
        if (s.pos.setFen(fen)) {
            s.result = res;
            samples.push_back(s);
            if (samples.size() >= maxPos) break;
        }
    }

    // Measure eval speed (clear pawn table before each pass so we see raw eval speed)
    Eval::clearPawnTable();
    auto t0 = std::chrono::steady_clock::now();
    std::vector<int> evals(samples.size());
    int64_t checksum = 0;
    for (size_t i = 0; i < samples.size(); ++i) {
        int e = Eval::evaluate(samples[i].pos);
        // Convert to White perspective
        int wEval = (samples[i].pos.sideToMove == WHITE) ? e : -e;
        evals[i] = wEval;
        checksum += wEval;
    }
    auto t1 = std::chrono::steady_clock::now();
    double secs = std::chrono::duration<double>(t1 - t0).count();

    // Find optimal K by golden section search on validation MSE & BCE
    auto computeLoss = [&](double K, bool useBce) {
        double sum = 0.0;
        for (size_t i = 0; i < samples.size(); ++i) {
            double p = 1.0 / (1.0 + std::exp(-K * double(evals[i])));
            double r = samples[i].result;
            if (useBce) {
                p = std::clamp(p, 1e-12, 1.0 - 1e-12);
                sum -= (r * std::log(p) + (1.0 - r) * std::log(1.0 - p));
            } else {
                double d = r - p;
                sum += d * d;
            }
        }
        return sum / double(samples.size());
    };

    double lo = 0.001, hi = 0.02;
    for (int it = 0; it < 40; ++it) {
        double m1 = lo + (hi - lo) / 3.0;
        double m2 = hi - (hi - lo) / 3.0;
        if (computeLoss(m1, true) < computeLoss(m2, true)) hi = m2;
        else lo = m1;
    }
    double bestK = 0.5 * (lo + hi);
    double valBce = computeLoss(bestK, true);
    double valMse = computeLoss(bestK, false);
    double fixedBce = computeLoss(1.0 / 400.0 * std::log(10.0), true); // standard K = ln(10)/400 = 0.005756

    std::cout << "Validation positions: " << samples.size() << "\n"
              << "Eval speed: " << (samples.size() / std::max(secs, 1e-9) / 1e6) << " MEvals/s (" << secs << "s, chk=" << checksum << ")\n"
              << "Val BCE (optimal K=" << bestK << ", scale=" << (std::log(10.0) / bestK) << "): " << valBce << "\n"
              << "Val MSE (optimal K): " << valMse << "\n"
              << "Val BCE (fixed scale=400): " << fixedBce << "\n";
    return 0;
}
