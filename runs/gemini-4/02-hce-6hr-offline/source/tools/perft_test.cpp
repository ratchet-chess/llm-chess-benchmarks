#include "attacks.h"
#include "zobrist.h"
#include "position.h"
#include "movegen.h"
#include <iostream>
#include <fstream>
#include <sstream>
#include <chrono>
#include <vector>

static uint64_t perft(Position& pos, int depth) {
    if (depth == 0) return 1;
    MoveList list;
    MoveGen::generateAll(pos, list);
    if (depth == 1) {
        uint64_t cnt = 0;
        for (Move m : list) {
            if (pos.isLegal(m)) cnt++;
        }
        return cnt;
    }
    uint64_t nodes = 0;
    UndoInfo u;
    for (Move m : list) {
        if (!pos.isLegal(m)) continue;
        pos.makeMove(m, u);
        nodes += perft(pos, depth - 1);
        pos.unmakeMove(m, u);
    }
    return nodes;
}

// Verify capture + quiet split equals generateAll AND verify zobrist/givesCheck consistency
static bool verifySplit(Position& pos, int depth) {
    MoveList all, caps, quiets;
    MoveGen::generateAll(pos, all);
    MoveGen::generateCaptures(pos, caps);
    MoveGen::generateQuiets(pos, quiets);

    int legalAll = 0, legalSplit = 0;
    for (Move m : all) {
        if (!pos.isPseudoLegal(m)) {
            std::cerr << "FAIL isPseudoLegal on generated move " << moveToUci(m) << " in " << pos.toFen() << "\n";
            return false;
        }
        if (pos.isLegal(m)) legalAll++;
    }
    for (Move m : caps) if (pos.isLegal(m)) legalSplit++;
    for (Move m : quiets) if (pos.isLegal(m)) legalSplit++;
    if (legalAll != legalSplit || all.count != caps.count + quiets.count) {
        std::cerr << "FAIL split count: all=" << all.count << " caps+quiets=" << (caps.count + quiets.count)
                  << " legalAll=" << legalAll << " legalSplit=" << legalSplit << " in " << pos.toFen() << "\n";
        return false;
    }

    if (depth <= 1) return true;
    UndoInfo u;
    for (Move m : all) {
        if (!pos.isLegal(m)) continue;
        bool gc = pos.givesCheck(m);
        pos.makeMove(m, u);
        if (gc != pos.inCheck()) {
            std::cerr << "FAIL givesCheck mismatch for " << moveToUci(m) << " gc=" << gc
                      << " inCheck=" << pos.inCheck() << " fen=" << pos.toFen() << "\n";
            pos.unmakeMove(m, u);
            return false;
        }
        // Verify incremental Zobrist against fresh setFen
        Position fresh;
        fresh.setFen(pos.toFen());
        if (fresh.hash != pos.hash || fresh.pawnHash != pos.pawnHash ||
            fresh.nonPawnHash[0] != pos.nonPawnHash[0] || fresh.nonPawnHash[1] != pos.nonPawnHash[1] ||
            fresh.phase != pos.phase) {
            std::cerr << "FAIL incremental state mismatch after " << moveToUci(m) << " fen=" << pos.toFen() << "\n";
            pos.unmakeMove(m, u);
            return false;
        }
        if (!verifySplit(pos, depth - 1)) {
            pos.unmakeMove(m, u);
            return false;
        }
        pos.unmakeMove(m, u);
    }
    return true;
}

int main(int argc, char** argv) {
    Attacks::init();
    Zobrist::init();

    int maxDepth = (argc > 1) ? std::stoi(argv[1]) : 5;
    std::ifstream in("resources/perft/perft.epd");
    if (!in) {
        std::cerr << "Cannot open resources/perft/perft.epd\n";
        return 1;
    }

    std::string line;
    int idx = 0, passed = 0, failed = 0;
    uint64_t totalNodes = 0;
    auto t0 = std::chrono::steady_clock::now();

    while (std::getline(in, line)) {
        if (line.empty()) continue;
        idx++;
        size_t semi = line.find(';');
        std::string fen = line.substr(0, semi);
        Position pos;
        if (!pos.setFen(fen)) {
            std::cerr << "Failed to parse FEN #" << idx << ": " << fen << "\n";
            failed++;
            continue;
        }

        // Verify split/givesCheck/hash consistency to depth 2 on every single perft position!
        if (!verifySplit(pos, 2)) {
            std::cerr << "Consistency check failed on #" << idx << "\n";
            failed++;
            continue;
        }

        // Parse highest depth <= maxDepth
        int testDepth = 0;
        uint64_t expected = 0;
        std::istringstream ss(line.substr(semi));
        std::string tok;
        while (ss >> tok) {
            if (tok.size() >= 2 && tok[0] == ';' && tok[1] == 'D') {
                int d = std::stoi(tok.substr(2));
                uint64_t val = 0;
                ss >> val;
                if (d <= maxDepth) {
                    testDepth = d;
                    expected = val;
                }
            }
        }

        uint64_t got = perft(pos, testDepth);
        totalNodes += got;
        if (got == expected) {
            passed++;
        } else {
            failed++;
            std::cerr << "FAIL #" << idx << " D" << testDepth << " expected=" << expected
                      << " got=" << got << " FEN=" << fen << "\n";
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    double secs = std::chrono::duration<double>(t1 - t0).count();
    std::cout << "Perft D" << maxDepth << ": " << passed << "/" << idx << " passed (" << failed << " failed), "
              << totalNodes << " nodes in " << secs << "s (" << (totalNodes / secs / 1e6) << " MNPS)\n";
    return failed ? 1 : 0;
}
