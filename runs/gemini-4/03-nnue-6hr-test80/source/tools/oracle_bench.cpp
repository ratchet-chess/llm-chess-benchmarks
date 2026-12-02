// Deep Self-Oracle Tactical & Strategic Search Evaluator (0 games spent!)
// Uses ONLY our own engine (never external engines) to build a multi-move-scored self-oracle
// suite from UHO.pgn + quiet-labeled.epd, then evaluates any candidate search/eval change at
// fixed node budgets or fixed wall time on:
//   - Top-1 Move Agreement (overall & tactical high-gap positions)
//   - Expected Win-Probability Loss (WPL, %) and Average Centipawn Loss (ACPL)
//   - Blunder Rate (WPL >= 5%, WPL >= 10%)
//   - Score RMSE vs deep self-oracle score & WDL BCE on quiet-labeled positions
//   - Average completed depth and NPS

#include "../attacks.h"
#include "../zobrist.h"
#include "../position.h"
#include "../movegen.h"
#include "../nnue.h"
#include "../eval.h"
#include "../search.h"
#include "san_helper.h"

#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <thread>
#include <mutex>
#include <atomic>
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <chrono>

struct ScoredMove {
    std::string uci;
    int score;
};

struct OraclePos {
    std::string fen;
    std::string source; // "uho", "ql_mg", "ql_tr", "ql_eg"
    float result;       // -1 if no WDL label, else 0.0 / 0.5 / 1.0 (White perspective)
    int phase;
    int oracleScore;    // STM perspective
    int top2Gap;
    std::vector<ScoredMove> moves; // sorted desc by score (up to 8 moves)
};

static double winProb(int cp) {
    constexpr double K = 0.0080; // matches Texel tuner scale
    double z = std::clamp(K * double(cp), -20.0, 20.0);
    return 1.0 / (1.0 + std::exp(-z));
}

static std::vector<std::pair<std::string, std::string>> sampleUhoPositions(int count) {
    std::vector<std::pair<std::string, std::string>> out;
    std::ifstream in("resources/fastchess/UHO.pgn");
    if (!in) return out;

    std::string line;
    std::string movesBuf;
    int gameIdx = 0;
    auto flushGame = [&]() {
        if (movesBuf.empty()) return;
        int cur = gameIdx++;
        if ((cur % 373) != 17) {
            movesBuf.clear();
            return;
        }
        Position pos;
        pos.setFen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
        std::istringstream ss(movesBuf);
        std::string tok;
        UndoInfo u;
        int plies = 0;
        bool ok = true;
        while (ss >> tok) {
            if (tok == "1-0" || tok == "0-1" || tok == "1/2-1/2" || tok == "*") break;
            // Strip leading move number like "1." or "8."
            size_t dot = tok.find('.');
            if (dot != std::string::npos) {
                tok = tok.substr(dot + 1);
                if (tok.empty()) continue;
            }
            Move m = parseSanMove(pos, tok);
            if (m == MOVE_NONE) { ok = false; break; }
            pos.makeMove(m, u);
            plies++;
        }
        if (ok && plies >= 8 && int(out.size()) < count) {
            out.push_back({pos.toFen(), "uho"});
        }
        movesBuf.clear();
    };

    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        if (line[0] == '[') {
            if (!movesBuf.empty()) flushGame();
            if (int(out.size()) >= count) break;
            continue;
        }
        if (!movesBuf.empty()) movesBuf += ' ';
        movesBuf += line;
    }
    if (!movesBuf.empty() && int(out.size()) < count) flushGame();
    return out;
}

struct RawCand {
    std::string fen;
    std::string source;
    float result;
    int phase;
};

static std::vector<RawCand> gatherCandidates(int nUho, int nMg, int nTr, int nEg) {
    std::vector<RawCand> cands;

    auto uho = sampleUhoPositions(nUho);
    Position tmp;
    for (auto& kv : uho) {
        if (tmp.setFen(kv.first)) {
            cands.push_back({kv.first, kv.second, -1.0f, tmp.phase});
        }
    }

    std::ifstream in("resources/datasets/quiet-labeled.epd");
    std::string line;
    size_t idx = 0;
    int cMg = 0, cTr = 0, cEg = 0;
    while (std::getline(in, line) && (cMg < nMg || cTr < nTr || cEg < nEg)) {
        if (line.empty()) continue;
        size_t cur = idx++;
        // Strictly disjoint from Texel validation slice (cur % 10 == 9) and search_bench (cur % 997 == 13)
        if ((cur % 10) == 9 || (cur % 997) == 13) continue;
        if ((cur % 131) != 7) continue;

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
        if (!tmp.setFen(fen)) continue;

        MoveList ml;
        MoveGen::generateAll(tmp, ml);
        int leg = 0;
        for (Move m : ml) if (tmp.isLegal(m)) leg++;
        if (leg < 6) continue;

        if (tmp.phase >= 14 && cMg < nMg) {
            cands.push_back({tmp.toFen(), "ql_mg", res, tmp.phase});
            cMg++;
        } else if (tmp.phase >= 7 && tmp.phase < 14 && cTr < nTr) {
            cands.push_back({tmp.toFen(), "ql_tr", res, tmp.phase});
            cTr++;
        } else if (tmp.phase >= 0 && tmp.phase < 7 && cEg < nEg) {
            cands.push_back({tmp.toFen(), "ql_eg", res, tmp.phase});
            cEg++;
        }
    }
    return cands;
}

static int runGenerate(const std::string& outPath, int numPos, uint64_t rootNodes, uint64_t childNodes, int threads) {
    int nUho = numPos / 4;
    int nMg  = numPos / 3;
    int nTr  = numPos / 5;
    int nEg  = numPos - nUho - nMg - nTr;
    // Gather 1.6x candidates so we can filter out completely blown-out (>700 cp) or dead-flat (<10 cp) positions
    auto cands = gatherCandidates(int(nUho * 1.4), int(nMg * 1.8), int(nTr * 1.8), int(nEg * 1.8));
    std::cout << "Gathered " << cands.size() << " candidate positions. Running deep self-oracle ("
              << rootNodes << " root / " << childNodes << " child nodes) on " << threads << " threads...\n";

    std::atomic<size_t> nextIdx{0};
    std::vector<OraclePos> results(cands.size());
    std::vector<uint8_t> valid(cands.size(), 0);
    auto t0 = std::chrono::steady_clock::now();

    std::vector<std::thread> workers;
    for (int t = 0; t < threads; ++t) {
        workers.emplace_back([&]() {
            Searcher searcher;
            searcher.setHashMB(32);
            while (true) {
                size_t i = nextIdx.fetch_add(1);
                if (i >= cands.size()) break;

                Position pos;
                if (!pos.setFen(cands[i].fen)) continue;
                searcher.clearTT();

                // Step 1: Deep root search to find primary oracle move & score (also populates TT!)
                SearchLimits limRoot;
                limRoot.maxNodes = rootNodes;
                SearchStats rootSt = searcher.search(pos, limRoot, false);
                if (std::abs(rootSt.bestScore) > 900) continue; // skip dead blowouts / forced mates

                // Step 2: Quick pre-score all legal moves (8k nodes each, reusing warm TT!) to pick top 8
                MoveList ml;
                MoveGen::generateAll(pos, ml);
                struct CandM { Move m; int s; };
                std::vector<CandM> prelim;
                UndoInfo u;
                for (Move m : ml) {
                    if (!pos.isLegal(m)) continue;
                    if (m == rootSt.bestMove) {
                        prelim.push_back({m, rootSt.bestScore + 10000});
                        continue;
                    }
                    pos.makeMove(m, u);
                    SearchLimits limP;
                    limP.maxNodes = std::min<uint64_t>(8000, childNodes / 10);
                    SearchStats stP = searcher.search(pos, limP, false);
                    pos.unmakeMove(m, u);
                    prelim.push_back({m, -stP.bestScore});
                }
                if (prelim.size() < 4) continue;
                std::sort(prelim.begin(), prelim.end(), [](const CandM& a, const CandM& b) { return a.s > b.s; });

                int topK = std::min<int>(8, int(prelim.size()));
                std::vector<ScoredMove> scored;
                scored.reserve(topK);

                // Step 3: Deep uniform verification of top-K moves (reusing warm TT so scores are mutually consistent!)
                for (int k = 0; k < topK; ++k) {
                    Move m = prelim[k].m;
                    pos.makeMove(m, u);
                    SearchLimits limC;
                    limC.maxNodes = childNodes;
                    SearchStats stC = searcher.search(pos, limC, false);
                    pos.unmakeMove(m, u);
                    scored.push_back({moveToUci(m), -stC.bestScore});
                }
                std::sort(scored.begin(), scored.end(), [](const ScoredMove& a, const ScoredMove& b) {
                    return a.score > b.score;
                });

                // Skip blowouts after deep scoring
                if (std::abs(scored[0].score) > 850) continue;

                OraclePos op;
                op.fen = cands[i].fen;
                op.source = cands[i].source;
                op.result = cands[i].result;
                op.phase = cands[i].phase;
                op.oracleScore = scored[0].score;
                op.top2Gap = scored[0].score - scored[1].score;
                op.moves = std::move(scored);
                results[i] = std::move(op);
                valid[i] = 1;
            }
        });
    }
    for (auto& th : workers) th.join();

    // Select balanced subset up to numPos, keeping both sharp (high gap) and strategic positions
    std::vector<OraclePos> kept;
    int kUho = 0, kMg = 0, kTr = 0, kEg = 0;
    for (size_t i = 0; i < cands.size(); ++i) {
        if (!valid[i]) continue;
        const auto& op = results[i];
        if (op.source == "uho"   && kUho < nUho) { kept.push_back(op); kUho++; }
        else if (op.source == "ql_mg" && kMg < nMg) { kept.push_back(op); kMg++; }
        else if (op.source == "ql_tr" && kTr < nTr) { kept.push_back(op); kTr++; }
        else if (op.source == "ql_eg" && kEg < nEg) { kept.push_back(op); kEg++; }
    }

    std::ofstream out(outPath);
    int tacCnt = 0;
    for (const auto& op : kept) {
        if (op.top2Gap >= 40) tacCnt++;
        out << op.fen << "|" << op.source << "|" << op.result << "|" << op.phase
            << "|" << op.oracleScore << "|" << op.top2Gap << "|";
        for (size_t k = 0; k < op.moves.size(); ++k) {
            if (k) out << " ";
            out << op.moves[k].uci << ":" << op.moves[k].score;
        }
        out << "\n";
    }
    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "Generated " << kept.size() << " self-oracle positions (uho=" << kUho
              << ", mg=" << kMg << ", tr=" << kTr << ", eg=" << kEg
              << "; tactical gap>=40cp: " << tacCnt << ") in "
              << std::fixed << std::setprecision(1) << secs << "s -> " << outPath << "\n";
    return 0;
}

static std::vector<OraclePos> loadSuite(const std::string& path) {
    std::vector<OraclePos> suite;
    std::ifstream in(path);
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        std::vector<std::string> parts;
        std::stringstream ss(line);
        std::string item;
        while (std::getline(ss, item, '|')) parts.push_back(item);
        if (parts.size() < 7) continue;
        OraclePos op;
        op.fen = parts[0];
        op.source = parts[1];
        op.result = std::stof(parts[2]);
        op.phase = std::stoi(parts[3]);
        op.oracleScore = std::stoi(parts[4]);
        op.top2Gap = std::stoi(parts[5]);
        std::istringstream ms(parts[6]);
        std::string tok;
        while (ms >> tok) {
            size_t col = tok.find(':');
            if (col == std::string::npos) continue;
            op.moves.push_back({tok.substr(0, col), std::stoi(tok.substr(col + 1))});
        }
        if (!op.moves.empty()) suite.push_back(std::move(op));
    }
    return suite;
}

static int runEval(const std::string& suitePath, uint64_t budgetNodes, int budgetMs, int threads, const std::string& label) {
    auto suite = loadSuite(suitePath);
    if (suite.empty()) {
        std::cerr << "Failed to load oracle suite: " << suitePath << "\n";
        return 1;
    }

    struct Res {
        std::string chosenUci;
        int chosenScore = 0;
        int depth = 0;
        uint64_t nodes = 0;
        double moveCpLoss = 0.0;
        double moveWpl = 0.0;
        bool top1 = false;
        bool inTopK = false;
    };
    std::vector<Res> out(suite.size());
    std::atomic<size_t> nextIdx{0};
    auto t0 = std::chrono::steady_clock::now();

    std::vector<std::thread> workers;
    for (int t = 0; t < threads; ++t) {
        workers.emplace_back([&]() {
            Searcher searcher;
            searcher.setHashMB(32);
            while (true) {
                size_t i = nextIdx.fetch_add(1);
                if (i >= suite.size()) break;
                const auto& op = suite[i];
                Position pos;
                pos.setFen(op.fen);
                searcher.clearTT();

                SearchLimits lim;
                if (budgetMs > 0) lim.movetimeMs = budgetMs;
                else lim.maxNodes = budgetNodes;

                SearchStats st = searcher.search(pos, lim, false);
                Res r;
                r.chosenUci = moveToUci(st.bestMove);
                r.chosenScore = st.bestScore;
                r.depth = st.completedDepth;
                r.nodes = st.nodes;

                int bestS = op.moves[0].score;
                int chosenOracleS = op.moves.back().score - 35;
                for (size_t k = 0; k < op.moves.size(); ++k) {
                    if (op.moves[k].uci == r.chosenUci) {
                        chosenOracleS = op.moves[k].score;
                        r.inTopK = true;
                        if (k == 0 || bestS - chosenOracleS <= 5) r.top1 = true;
                        break;
                    }
                }
                // Live-verify any move outside precomputed top-8 so candidate isn't artificially penalized
                if (!r.inTopK && st.bestMove != MOVE_NONE) {
                    UndoInfo u;
                    pos.makeMove(st.bestMove, u);
                    SearchLimits limV;
                    limV.maxNodes = 150000;
                    SearchStats stV = searcher.search(pos, limV, false);
                    pos.unmakeMove(st.bestMove, u);
                    chosenOracleS = -stV.bestScore;
                    if (bestS - chosenOracleS <= 5) r.top1 = true;
                }
                r.moveCpLoss = std::max(0.0, double(bestS - chosenOracleS));
                r.moveWpl    = std::max(0.0, winProb(bestS) - winProb(chosenOracleS));
                out[i] = std::move(r);
            }
        });
    }
    for (auto& th : workers) th.join();
    double secs = std::max(1e-6, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());

    int nAll = int(suite.size());
    int nTac = 0, top1All = 0, top1Tac = 0, blund5 = 0, blund10 = 0, outTopK = 0;
    double sumWpl = 0.0, sumWplTac = 0.0, sumAcpl = 0.0, sumSqErr = 0.0, sumDepth = 0.0;
    double sumBce = 0.0;
    int nWdl = 0;
    uint64_t totalNodes = 0;

    for (size_t i = 0; i < suite.size(); ++i) {
        const auto& op = suite[i];
        const auto& r = out[i];
        if (r.top1) top1All++;
        if (!r.inTopK) outTopK++;
        sumWpl += r.moveWpl;
        sumAcpl += r.moveCpLoss;
        if (r.moveWpl >= 0.05) blund5++;
        if (r.moveWpl >= 0.10) blund10++;
        double err = std::clamp(double(r.chosenScore - op.oracleScore), -1000.0, 1000.0);
        sumSqErr += err * err;
        sumDepth += r.depth;
        totalNodes += r.nodes;

        if (op.top2Gap >= 40) {
            nTac++;
            if (r.top1) top1Tac++;
            sumWplTac += r.moveWpl;
        }
        if (op.result >= 0.0f) {
            Position tmp;
            tmp.setFen(op.fen);
            int wScore = (tmp.sideToMove == WHITE) ? r.chosenScore : -r.chosenScore;
            double p = std::clamp(winProb(wScore), 1e-12, 1.0 - 1e-12);
            double y = double(op.result);
            sumBce += -(y * std::log(p) + (1.0 - y) * std::log(1.0 - p));
            nWdl++;
        }
    }

    std::cout << "=== OracleBench [" << label << "] (" << nAll << " pos, tac=" << nTac
              << ", " << (budgetMs > 0 ? (std::to_string(budgetMs) + "ms") : (std::to_string(budgetNodes) + "n"))
              << ", th=" << threads << ") ===\n"
              << std::fixed << std::setprecision(3)
              << "  Top1_All:   " << std::setw(6) << (100.0 * top1All / nAll) << "% | Top1_Tac(gap>=40): "
              << std::setw(6) << (100.0 * top1Tac / std::max(1, nTac)) << "% | OutTop8: " << outTopK << "\n"
              << "  Mean WPL:   " << std::setw(6) << (100.0 * sumWpl / nAll) << "% | Tac WPL: "
              << std::setw(6) << (100.0 * sumWplTac / std::max(1, nTac)) << "% | ACPL: "
              << std::setprecision(2) << (sumAcpl / nAll) << " cp\n"
              << "  Blund>=5%:  " << std::setw(3) << blund5 << " (" << std::setprecision(2) << (100.0 * blund5 / nAll)
              << "%) | Blund>=10%: " << std::setw(3) << blund10 << " (" << (100.0 * blund10 / nAll) << "%)\n"
              << "  Score RMSE: " << std::setprecision(2) << std::sqrt(sumSqErr / nAll) << " cp | WDL BCE: "
              << std::setprecision(5) << (nWdl ? sumBce / nWdl : 0.0) << "\n"
              << "  Avg Depth:  " << std::setprecision(2) << (sumDepth / nAll)
              << " | Nodes: " << totalNodes << " | Agg NPS: " << uint64_t(double(totalNodes) / secs)
              << " (" << std::setprecision(2) << secs << "s)\n";
    return 0;
}

int main(int argc, char** argv) {
    Attacks::init();
    Zobrist::init();
    Eval::init();

    bool doGen = false;
    std::string suitePath = "source/tools/data/oracle_suite.txt";
    std::string label = "current";
    int numPos = 360;
    uint64_t rootNodes = 500000;
    uint64_t childNodes = 180000;
    uint64_t evalNodes = 80000;
    int evalMs = 0;
    int threads = 12;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--generate") doGen = true;
        else if (a == "--suite" && i + 1 < argc) suitePath = argv[++i];
        else if (a == "--label" && i + 1 < argc) label = argv[++i];
        else if (a == "--positions" && i + 1 < argc) numPos = std::stoi(argv[++i]);
        else if (a == "--root-nodes" && i + 1 < argc) rootNodes = std::stoull(argv[++i]);
        else if (a == "--child-nodes" && i + 1 < argc) childNodes = std::stoull(argv[++i]);
        else if (a == "--nodes" && i + 1 < argc) evalNodes = std::stoull(argv[++i]);
        else if (a == "--ms" && i + 1 < argc) evalMs = std::stoi(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) threads = std::stoi(argv[++i]);
        else if (a == "--scale" && i + 1 < argc) NNUE::setEvalScale(std::stoi(argv[++i]));
        else if (a == "--weights" && i + 1 < argc) {
            if (!NNUE::loadFromFile(argv[++i])) {
                std::cerr << "Failed to load NNUE weights!\n";
                return 1;
            }
        }
    }

    if (doGen) return runGenerate(suitePath, numPos, rootNodes, childNodes, threads);
    return runEval(suitePath, evalNodes, evalMs, threads, label);
}
