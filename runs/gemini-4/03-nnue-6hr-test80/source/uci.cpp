#include "uci.h"
#include "position.h"
#include "movegen.h"
#include "search.h"
#include "eval.h"
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <chrono>

namespace UCI {

namespace {

constexpr const char* ENGINE_NAME   = "Gemini 4 NNUE 6hr";
constexpr const char* ENGINE_AUTHOR = "Gemini 4";
constexpr const char* STARTPOS_FEN  = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

uint64_t runPerft(Position& pos, int depth) {
    if (depth == 0) return 1;
    MoveList list;
    MoveGen::generateAll(pos, list);
    if (depth == 1) {
        uint64_t c = 0;
        for (Move m : list) if (pos.isLegal(m)) c++;
        return c;
    }
    uint64_t nodes = 0;
    UndoInfo u;
    for (Move m : list) {
        if (!pos.isLegal(m)) continue;
        pos.makeMove(m, u);
        nodes += runPerft(pos, depth - 1);
        pos.unmakeMove(m, u);
    }
    return nodes;
}

void runBench(Searcher& searcher, int depth) {
    static const char* BENCH_FENS[] = {
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
        "r2q1rk1/pp2ppbp/2np1np1/8/3NP3/2N1BP2/PPPQ2PP/R3KB1R w KQ - 0 9",
        "2r3k1/1p2qppp/p1n1pn2/3p4/3P4/P1N1PN2/1P2QPPP/2R2RK1 w - - 0 15",
        "r1bq1rk1/pp3ppp/2n1pn2/2pp4/1bPP4/2NBPN2/PP3PPP/R1BQK2R w KQ - 0 7",
        "3r2k1/pp3ppp/2p5/4b3/4P3/2P2N2/PP3PPP/3R2K1 w - - 0 22",
        "6k1/5ppp/4p3/3pP3/3P4/5P2/5KPP/8 w - - 0 35",
        "r1b2rk1/pp1nqppp/2p1pn2/3p4/2PP4/2NBPN2/PP3PPP/R2Q1RK1 w - - 0 9"
    };

    searcher.clearTT();
    uint64_t totalNodes = 0;
    auto t0 = std::chrono::steady_clock::now();

    for (const char* fen : BENCH_FENS) {
        Position pos;
        pos.setFen(fen);
        SearchLimits lim;
        lim.maxDepth = depth;
        SearchStats st = searcher.search(pos, lim, false);
        totalNodes += st.nodes;
    }

    auto t1 = std::chrono::steady_clock::now();
    double secs = std::max(1e-6, std::chrono::duration<double>(t1 - t0).count());
    std::cout << totalNodes << " nodes " << uint64_t(double(totalNodes) / secs) << " nps (" << secs << "s)" << std::endl;
}

} // namespace

void loop() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    Position pos;
    pos.setFen(STARTPOS_FEN);
    Searcher searcher;
    std::thread searchThread;

    auto joinSearch = [&]() {
        searcher.stop();
        if (searchThread.joinable()) {
            searchThread.join();
        }
    };

    std::string line;
    while (std::getline(std::cin, line)) {
        // Strip trailing CR if any
        if (!line.empty() && line.back() == '\r') line.pop_back();
        std::istringstream ss(line);
        std::string cmd;
        if (!(ss >> cmd)) continue;

        if (cmd == "uci") {
            std::ostringstream out;
            out << "id name " << ENGINE_NAME << "\n"
                << "id author " << ENGINE_AUTHOR << "\n"
                << "option name Hash type spin default 64 min 1 max 1024\n"
                << "option name Threads type spin default 1 min 1 max 1\n";
            {
                std::lock_guard<std::mutex> lock(uciStdoutMutex());
                std::cout << out.str();
#ifdef TUNING_OPTIONS
                SearchParams::printOptions();
#endif
                std::cout << "uciok\n" << std::flush;
            }
        } else if (cmd == "isready") {
            uciWriteLine("readyok");
        } else if (cmd == "ucinewgame") {
            joinSearch();
            searcher.clearTT();
            pos.setFen(STARTPOS_FEN);
        } else if (cmd == "setoption") {
            std::string tok, name, val;
            bool readingName = false, readingVal = false;
            while (ss >> tok) {
                if (tok == "name") { readingName = true; readingVal = false; }
                else if (tok == "value") { readingName = false; readingVal = true; }
                else if (readingName) {
                    if (!name.empty()) name += ' ';
                    name += tok;
                } else if (readingVal) {
                    if (!val.empty()) val += ' ';
                    val += tok;
                }
            }
            // Case-insensitive check for Hash
            std::string lname = name;
            for (char& ch : lname) if (ch >= 'A' && ch <= 'Z') ch = char(ch - 'A' + 'a');
            if (lname == "hash" && !val.empty()) {
                joinSearch();
                int mb = std::atoi(val.c_str());
                if (mb > 0) searcher.setHashMB(size_t(std::clamp(mb, 1, 1024)));
            }
#ifdef TUNING_OPTIONS
            else if (!val.empty()) {
                joinSearch();
                int iv = std::atoi(val.c_str());
                if (SearchParams::setParam(lname, iv)) {
                    if (lname == "lmrbase" || lname == "lmrdiv") searcher.initLmr();
                }
            }
#endif
        } else if (cmd == "position") {
            joinSearch();
            std::string tok;
            if (!(ss >> tok)) continue;
            if (tok == "startpos") {
                pos.setFen(STARTPOS_FEN);
                ss >> tok; // consume "moves" if present
            } else if (tok == "fen") {
                std::string fen;
                while (ss >> tok && tok != "moves") {
                    if (!fen.empty()) fen += ' ';
                    fen += tok;
                }
                pos.setFen(fen);
            }
            if (tok == "moves") {
                std::string mvStr;
                UndoInfo u;
                while (ss >> mvStr) {
                    Move m = pos.parseUciMove(mvStr);
                    if (m != MOVE_NONE) {
                        pos.makeMove(m, u);
                    }
                }
            }
        } else if (cmd == "go") {
            joinSearch();
            SearchLimits limits;
            std::string tok;
            while (ss >> tok) {
                if (tok == "wtime")      { ss >> limits.timeMs[WHITE]; limits.useTime = true; }
                else if (tok == "btime") { ss >> limits.timeMs[BLACK]; limits.useTime = true; }
                else if (tok == "winc")  { ss >> limits.incMs[WHITE]; }
                else if (tok == "binc")  { ss >> limits.incMs[BLACK]; }
                else if (tok == "movestogo") { ss >> limits.movestogo; }
                else if (tok == "movetime")  { ss >> limits.movetimeMs; }
                else if (tok == "depth")     { ss >> limits.maxDepth; }
                else if (tok == "nodes")     { ss >> limits.maxNodes; }
                else if (tok == "infinite")  { limits.infinite = true; }
            }

            Position searchPos = pos;
            searcher.clearStop();
            searchThread = std::thread([&searcher, searchPos, limits]() mutable {
                SearchStats st = searcher.search(searchPos, limits, true, false);
                uciWriteLine("bestmove " + moveToUci(st.bestMove));
            });
        } else if (cmd == "stop") {
            joinSearch();
        } else if (cmd == "quit") {
            joinSearch();
            break;
        } else if (cmd == "perft") {
            joinSearch();
            int d = 5;
            ss >> d;
            auto t0 = std::chrono::steady_clock::now();
            uint64_t n = runPerft(pos, d);
            auto t1 = std::chrono::steady_clock::now();
            double secs = std::chrono::duration<double>(t1 - t0).count();
            std::cout << "Nodes: " << n << " (" << secs << "s, " << (n / std::max(secs, 1e-6) / 1e6) << " MNPS)" << std::endl;
        } else if (cmd == "bench") {
            joinSearch();
            int d = 12;
            ss >> d;
            runBench(searcher, d);
        } else if (cmd == "eval") {
            joinSearch();
            std::cout << "eval: " << Eval::evaluate(pos) << " cp (stm)" << std::endl;
        }
    }

    joinSearch();
}

} // namespace UCI
