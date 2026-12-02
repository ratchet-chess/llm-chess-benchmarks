// Self-Search PV-Leaf & Search-Score Dataset Generator (0 games spent, 100% own engine!)
// Runs our own engine at fixed depth (e.g. D6) on positions from quiet-labeled.epd (train split)
// and UHO.pgn openings, emitting:
//   FEN | wdl (-1 for UHO) | ownSearchScoreWhite | pvLeafFen
// Used for search-aware blended WDL+search evaluation fitting and static-vs-search error analysis.

#include "../attacks.h"
#include "../zobrist.h"
#include "../position.h"
#include "../movegen.h"
#include "../eval.h"
#include "../search.h"
#include "san_helper.h"

#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <thread>
#include <atomic>
#include <chrono>
#include <iomanip>
#include <cmath>

struct RawPos {
    std::string fen;
    float wdl; // 0.0, 0.5, 1.0, or -1.0 if UHO
};

static void loadUho(std::vector<RawPos>& out, int maxUho) {
    std::ifstream in("resources/fastchess/UHO.pgn");
    if (!in) return;
    std::string line, movesBuf;
    int gIdx = 0, added = 0;
    auto flush = [&]() {
        if (movesBuf.empty()) return;
        int cur = gIdx++;
        if ((cur % 3) != 0 || added >= maxUho) { movesBuf.clear(); return; }
        Position pos;
        pos.setFen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
        std::istringstream ss(movesBuf);
        std::string tok;
        UndoInfo u;
        bool ok = true;
        int plies = 0;
        while (ss >> tok) {
            if (tok == "1-0" || tok == "0-1" || tok == "1/2-1/2" || tok == "*") break;
            size_t dot = tok.find('.');
            if (dot != std::string::npos) { tok = tok.substr(dot + 1); if (tok.empty()) continue; }
            Move m = parseSanMove(pos, tok);
            if (m == MOVE_NONE) { ok = false; break; }
            pos.makeMove(m, u);
            plies++;
        }
        if (ok && plies >= 8) {
            out.push_back({pos.toFen(), -1.0f});
            added++;
        }
        movesBuf.clear();
    };
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        if (line[0] == '[') {
            if (!movesBuf.empty()) flush();
            if (added >= maxUho) break;
            continue;
        }
        if (!movesBuf.empty()) movesBuf += ' ';
        movesBuf += line;
    }
    if (!movesBuf.empty() && added < maxUho) flush();
}

int main(int argc, char** argv) {
    Attacks::init();
    Zobrist::init();
    Eval::init();

    int maxQl = 120000;
    int maxUho = 40000;
    int depth = 6;
    int threads = 12;
    std::string outPath = "source/tools/data/pv_dataset.txt";

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--ql" && i + 1 < argc) maxQl = std::stoi(argv[++i]);
        else if (a == "--uho" && i + 1 < argc) maxUho = std::stoi(argv[++i]);
        else if (a == "--depth" && i + 1 < argc) depth = std::stoi(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) threads = std::stoi(argv[++i]);
        else if (a == "--out" && i + 1 < argc) outPath = argv[++i];
    }

    std::vector<RawPos> raw;
    raw.reserve(size_t(maxQl + maxUho));

    // Load non-validation slice of quiet-labeled.epd
    {
        std::ifstream in("resources/datasets/quiet-labeled.epd");
        std::string line;
        size_t idx = 0;
        int stride = std::max(1, 650000 / std::max(1, maxQl));
        while (std::getline(in, line) && int(raw.size()) < maxQl) {
            if (line.empty()) continue;
            size_t cur = idx++;
            if ((cur % 10) == 9) continue; // strictly preserve held-out validation split!
            if ((cur % size_t(stride)) != 0) continue;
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
            raw.push_back({line.substr(0, c9), res});
        }
    }
    int qlCount = int(raw.size());
    if (maxUho > 0) loadUho(raw, maxUho);
    int uhoCount = int(raw.size()) - qlCount;

    std::cout << "Loaded " << raw.size() << " positions (ql=" << qlCount << ", uho=" << uhoCount
              << "). Running own-engine D" << depth << " self-analysis on " << threads << " threads...\n";

    std::vector<std::string> outLines(raw.size());
    std::atomic<size_t> next{0};
    auto t0 = std::chrono::steady_clock::now();

    std::vector<std::thread> workers;
    for (int t = 0; t < threads; ++t) {
        workers.emplace_back([&]() {
            Searcher searcher;
            searcher.setHashMB(16);
            Position pos;
            while (true) {
                size_t i = next.fetch_add(1);
                if (i >= raw.size()) break;
                if (!pos.setFen(raw[i].fen)) continue;
                searcher.clearTT();

                SearchLimits lim;
                lim.maxDepth = depth;
                lim.maxNodes = 40000;
                SearchStats st = searcher.search(pos, lim, false);
                if (isMateScore(st.bestScore) || std::abs(st.bestScore) > 2500) continue;
                int wScore = (pos.sideToMove == WHITE) ? st.bestScore : -st.bestScore;

                // Also walk 1-4 quiet/best plies via TT? Even cleaner: store original quiet pos + own D6 score!
                // (For UHO positions, step 2 plies via own bestMove so position is post-tactical & non-trivial)
                std::string targetFen = pos.toFen();
                if (raw[i].wdl < 0.0f && st.bestMove != MOVE_NONE && !isTactical(st.bestMove)) {
                    UndoInfo u;
                    pos.makeMove(st.bestMove, u);
                    if (!pos.inCheck()) {
                        SearchLimits lim2;
                        lim2.maxDepth = depth;
                        lim2.maxNodes = 40000;
                        SearchStats st2 = searcher.search(pos, lim2, false);
                        if (!isMateScore(st2.bestScore) && std::abs(st2.bestScore) <= 2500) {
                            wScore = (pos.sideToMove == WHITE) ? st2.bestScore : -st2.bestScore;
                            targetFen = pos.toFen();
                        }
                    }
                }

                std::ostringstream os;
                os << targetFen << "|" << raw[i].wdl << "|" << wScore;
                outLines[i] = os.str();
            }
        });
    }
    for (auto& th : workers) th.join();

    std::ofstream out(outPath);
    size_t written = 0;
    for (const auto& l : outLines) {
        if (!l.empty()) { out << l << "\n"; written++; }
    }
    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "Wrote " << written << " own-engine D" << depth << " search-scored positions in "
              << std::fixed << std::setprecision(1) << secs << "s -> " << outPath << "\n";
    return 0;
}
