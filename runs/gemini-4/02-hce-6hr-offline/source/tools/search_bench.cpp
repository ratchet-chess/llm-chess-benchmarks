// Offline Search Benchmark Harness (0 games spent!)
// Measures fixed-depth node count, EBF, wall time, and NPS across 48 diverse middlegame & endgame
// positions sampled deterministically from quiet-labeled.epd (non-validation slice).

#include "../attacks.h"
#include "../zobrist.h"
#include "../position.h"
#include "../search.h"

#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <chrono>
#include <cmath>
#include <iomanip>

int main(int argc, char** argv) {
    Attacks::init();
    Zobrist::init();

    int depth = (argc > 1) ? std::stoi(argv[1]) : 11;
    int numPos = (argc > 2) ? std::stoi(argv[2]) : 48;

    std::ifstream in("resources/datasets/quiet-labeled.epd");
    if (!in) {
        std::cerr << "Cannot open resources/datasets/quiet-labeled.epd\n";
        return 1;
    }

    std::vector<std::string> mgFens, egFens;
    std::string line;
    size_t idx = 0;
    Position tmp;
    while (std::getline(in, line) && (int(mgFens.size()) < numPos / 2 || int(egFens.size()) < numPos / 2)) {
        if (line.empty()) continue;
        if ((idx++ % 997) != 13) continue; // deterministic stride
        size_t c9 = line.find("c9");
        std::string fen = line.substr(0, c9);
        if (!tmp.setFen(fen)) continue;
        if (tmp.phase >= 14 && int(mgFens.size()) < numPos / 2) {
            mgFens.push_back(fen);
        } else if (tmp.phase <= 8 && tmp.phase >= 2 && int(egFens.size()) < numPos / 2) {
            egFens.push_back(fen);
        }
    }

    std::vector<std::string> allFens;
    allFens.insert(allFens.end(), mgFens.begin(), mgFens.end());
    allFens.insert(allFens.end(), egFens.begin(), egFens.end());

    Searcher searcher;
    searcher.setHashMB(64);

    uint64_t mgNodes = 0, egNodes = 0;
    uint64_t totalNodesDPrev = 0, totalNodesD = 0;
    auto t0 = std::chrono::steady_clock::now();

    for (size_t i = 0; i < allFens.size(); ++i) {
        Position pos;
        pos.setFen(allFens[i]);
        searcher.clearTT();

        SearchLimits limPrev;
        limPrev.maxDepth = depth - 1;
        SearchStats stPrev = searcher.search(pos, limPrev, false);
        totalNodesDPrev += stPrev.nodes;

        searcher.clearTT();
        SearchLimits lim;
        lim.maxDepth = depth;
        SearchStats st = searcher.search(pos, lim, false);
        totalNodesD += st.nodes;
        if (i < mgFens.size()) mgNodes += st.nodes;
        else egNodes += st.nodes;
    }

    auto t1 = std::chrono::steady_clock::now();
    double secs = std::max(1e-6, std::chrono::duration<double>(t1 - t0).count());
    double totalAll = double(totalNodesDPrev + totalNodesD);
    double ebf = double(totalNodesD) / std::max(1.0, double(totalNodesDPrev));

    std::cout << "SearchBench (" << allFens.size() << " pos, depth=" << depth << "):\n"
              << "  D" << (depth - 1) << " nodes: " << totalNodesDPrev << "\n"
              << "  D" << depth << " nodes: " << totalNodesD
              << " (MG=" << mgNodes << ", EG=" << egNodes << ")\n"
              << "  Step EBF (D" << depth << "/D" << (depth - 1) << "): " << std::fixed << std::setprecision(3) << ebf << "\n"
              << "  Total NPS: " << uint64_t(totalAll / secs) << " (" << std::setprecision(2) << secs << "s)\n";
    return 0;
}
