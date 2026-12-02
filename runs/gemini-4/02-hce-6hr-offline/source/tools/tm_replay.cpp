// Real-Search Time-Management Replay & Equal-Clock Expected-WPL Optimizer (0 games!)
// Mode 1 (--record): Runs our actual engine depth-by-depth on oracle_suite_v2.txt,
//   recording per-iteration (depth, cumNodes, iterNodes, score, avgScore, stability, bestMoveFrac, wpl).
// Mode 2 (--sim): Evaluates TM allocation policies at STRICTLY EQUAL average time/move
//   (binary-searching baseMult so every policy spends exact targetMs, e.g. 240ms for 10+0.1
//   and 120ms for 5+0.05!), directly measuring Expected WPL, Tac WPL, Blund>=5%, and Wasted-Abort%!

#include "../attacks.h"
#include "../zobrist.h"
#include "../position.h"
#include "../eval.h"
#include "../search.h"

#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <cmath>
#include <algorithm>
#include <iomanip>
#include <chrono>
#include <thread>
#include <atomic>

struct ScoredMove { std::string uci; int score; };

struct OracleRow {
    std::string fen;
    std::string source;
    int phase;
    int oracleScore;
    int top2Gap;
    std::vector<ScoredMove> moves;
};

static double winProb(int cp) {
    constexpr double K = 0.0080;
    double z = std::clamp(K * double(cp), -20.0, 20.0);
    return 1.0 / (1.0 + std::exp(-z));
}

static std::vector<OracleRow> loadOracle(const std::string& path) {
    std::vector<OracleRow> rows;
    std::ifstream in(path);
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        std::vector<std::string> parts;
        std::stringstream ss(line);
        std::string item;
        while (std::getline(ss, item, '|')) parts.push_back(item);
        if (parts.size() < 7) continue;
        OracleRow r;
        r.fen = parts[0];
        r.source = parts[1];
        r.phase = std::stoi(parts[3]);
        r.oracleScore = std::stoi(parts[4]);
        r.top2Gap = std::stoi(parts[5]);
        std::istringstream ms(parts[6]);
        std::string tok;
        while (ms >> tok) {
            size_t col = tok.find(':');
            if (col == std::string::npos) continue;
            r.moves.push_back({tok.substr(0, col), std::stoi(tok.substr(col + 1))});
        }
        if (!r.moves.empty()) rows.push_back(std::move(r));
    }
    return rows;
}

static double moveWpl(const OracleRow& r, const std::string& uci) {
    int bestS = r.moves[0].score;
    int chosenS = r.moves.back().score - 35;
    for (const auto& m : r.moves) {
        if (m.uci == uci) { chosenS = m.score; break; }
    }
    return std::max(0.0, winProb(bestS) - winProb(chosenS));
}

static int runRecord(const std::string& suitePath, const std::string& outPath, int maxPos, uint64_t capNodes, int threads) {
    auto rows = loadOracle(suitePath);
    if (rows.empty()) { std::cerr << "Cannot load " << suitePath << "\n"; return 1; }
    if (int(rows.size()) > maxPos) rows.resize(maxPos);

    std::vector<std::string> lines(rows.size());
    std::atomic<size_t> next{0};
    auto t0 = std::chrono::steady_clock::now();

    std::vector<std::thread> workers;
    for (int t = 0; t < threads; ++t) {
        workers.emplace_back([&]() {
            Searcher s;
            s.setHashMB(64);
            while (true) {
                size_t i = next.fetch_add(1);
                if (i >= rows.size()) break;
                const auto& r = rows[i];
                Position pos;
                pos.setFen(r.fen);
                s.clearTT();

                std::ostringstream os;
                os << r.phase << "|" << r.top2Gap << "|";
                uint64_t cumNodes = 0;
                Move prevMove = MOVE_NONE;
                int stability = 0;
                int avgScore = SCORE_NONE;
                for (int d = 1; d <= 20; ++d) {
                    SearchLimits lim;
                    lim.maxDepth = d;
                    lim.maxNodes = capNodes;
                    SearchStats st = s.search(pos, lim, false);
                    uint64_t iterNodes = st.nodes;
                    cumNodes += iterNodes;
                    if (st.completedDepth < d) break;
                    if (st.bestMove == prevMove) stability++;
                    else stability = 0;
                    prevMove = st.bestMove;
                    if (avgScore == SCORE_NONE) avgScore = st.bestScore;
                    else avgScore = (avgScore * 3 + st.bestScore) / 4;
                    double wpl = moveWpl(r, moveToUci(st.bestMove));
                    os << d << "," << cumNodes << "," << iterNodes << "," << st.bestScore << "," << avgScore
                       << "," << stability << "," << std::fixed << std::setprecision(4) << st.bestMoveFrac
                       << "," << std::setprecision(5) << wpl << ";";
                    if (cumNodes >= capNodes) break;
                }
                lines[i] = os.str();
            }
        });
    }
    for (auto& th : workers) th.join();

    std::ofstream out(outPath);
    for (const auto& l : lines) if (!l.empty()) out << l << "\n";
    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "Recorded " << rows.size() << " TM depth traces in " << std::fixed << std::setprecision(1)
              << secs << "s -> " << outPath << "\n";
    return 0;
}

struct DepthPt {
    int depth;
    uint64_t cumNodes;
    uint64_t iterNodes;
    int score;
    int avgScore;
    int stability;
    double bmFrac;
    double wpl;
};

struct Trace {
    int phase;
    int gap;
    std::vector<DepthPt> pts;
};

static std::vector<Trace> loadTraces(const std::string& path) {
    std::vector<Trace> out;
    std::ifstream in(path);
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        size_t p1 = line.find('|');
        size_t p2 = line.find('|', p1 + 1);
        if (p1 == std::string::npos || p2 == std::string::npos) continue;
        Trace tr;
        tr.phase = std::stoi(line.substr(0, p1));
        tr.gap = std::stoi(line.substr(p1 + 1, p2 - p1 - 1));
        std::stringstream ss(line.substr(p2 + 1));
        std::string tok;
        while (std::getline(ss, tok, ';')) {
            if (tok.empty()) continue;
            DepthPt pt{};
            if (std::sscanf(tok.c_str(), "%d,%lu,%lu,%d,%d,%d,%lf,%lf",
                            &pt.depth, &pt.cumNodes, &pt.iterNodes, &pt.score, &pt.avgScore,
                            &pt.stability, &pt.bmFrac, &pt.wpl) == 8) {
                tr.pts.push_back(pt);
            }
        }
        if (!tr.pts.empty()) out.push_back(std::move(tr));
    }
    return out;
}

struct Policy {
    std::string name;
    double stabStart = 1.30;
    double stabFloor = 0.78;
    double nodeBase  = 1.50;
    double nodeGain  = 1.25;
    double fallCoef  = 0.008;
    double egWeight  = 1.00;
    double nextPred  = 0.0;  // if > 0: stop if elMs + nextPred * iterMs >= adjSoft * 1.15
    double hardMult  = 4.2;
};

struct SimRes {
    double avgMs, wpl, tacWpl, blund5, wastedPct, avgDepth;
};

static SimRes simOnce(const std::vector<Trace>& traces, const Policy& pol, double baseSoftMs, double nps) {
    double totMs = 0.0, totWpl = 0.0, tacWpl = 0.0, wastedMs = 0.0, sumD = 0.0;
    int tacN = 0, blund5 = 0;

    for (const auto& tr : traces) {
        double phaseMult = (tr.phase >= 14) ? 1.0 : (tr.phase <= 6 ? pol.egWeight : (pol.egWeight + (1.0 - pol.egWeight) * (tr.phase - 6) / 8.0));
        double softMs = baseSoftMs * phaseMult;
        double hardMs = softMs * pol.hardMult;

        const DepthPt* chosen = &tr.pts[0];
        double spentMs = 1.0;
        double completedMs = 1.0;
        for (size_t i = 0; i < tr.pts.size(); ++i) {
            const auto& pt = tr.pts[i];
            double elMs = double(pt.cumNodes) * 1000.0 / nps;
            double itMs = double(pt.iterNodes) * 1000.0 / nps;
            if (elMs > hardMs) {
                spentMs = hardMs;
                wastedMs += std::max(0.0, hardMs - completedMs);
                break;
            }
            chosen = &pt;
            spentMs = elMs;
            completedMs = elMs;
            if (pt.depth >= 4) {
                double fracStab = std::min(pt.stability, 7) / 7.0;
                double stab = pol.stabStart - (pol.stabStart - pol.stabFloor) * fracStab;
                double scale = stab;
                if (pt.depth >= 5) {
                    scale *= (pol.nodeBase - pt.bmFrac) * pol.nodeGain;
                    int iterDrop = pt.avgScore - pt.score;
                    double falling = std::clamp(1.0 + pol.fallCoef * double(iterDrop), 0.78, 1.95);
                    scale *= falling;
                }
                scale = std::clamp(scale, 0.25, 3.40);
                double adjSoft = std::clamp(softMs * scale, 1.0, hardMs);
                if (elMs >= adjSoft) break;
                if (pol.nextPred > 0.0 && pt.depth >= 6 && elMs + pol.nextPred * itMs >= adjSoft * 1.25) break;
            }
        }
        totMs += spentMs;
        totWpl += chosen->wpl;
        sumD += chosen->depth;
        if (chosen->wpl >= 0.05) blund5++;
        if (tr.gap >= 40) { tacWpl += chosen->wpl; tacN++; }
    }
    return {
        totMs / traces.size(),
        100.0 * totWpl / traces.size(),
        100.0 * tacWpl / std::max(1, tacN),
        100.0 * blund5 / traces.size(),
        100.0 * wastedMs / std::max(1.0, totMs),
        sumD / traces.size()
    };
}

static void evalEqualClock(const std::vector<Trace>& traces, const Policy& pol, double targetMs, double nps = 2.0e6) {
    // Binary search baseSoftMs so avgMs == targetMs!
    double lo = targetMs * 0.15, hi = targetMs * 2.50;
    for (int it = 0; it < 28; ++it) {
        double mid = 0.5 * (lo + hi);
        SimRes r = simOnce(traces, pol, mid, nps);
        if (r.avgMs < targetMs) lo = mid;
        else hi = mid;
    }
    double bestBase = 0.5 * (lo + hi);
    SimRes r = simOnce(traces, pol, bestBase, nps);
    std::cout << std::left << std::setw(24) << pol.name
              << std::right << " base=" << std::fixed << std::setprecision(1) << std::setw(5) << bestBase
              << " avg=" << std::setw(5) << r.avgMs << "ms"
              << " | WPL=" << std::setprecision(3) << std::setw(6) << r.wpl << "%"
              << " Tac=" << std::setw(6) << r.tacWpl << "%"
              << " Bl5=" << std::setprecision(2) << std::setw(5) << r.blund5 << "%"
              << " Wst=" << std::setprecision(1) << std::setw(4) << r.wastedPct << "%"
              << " D=" << std::setprecision(2) << r.avgDepth << "\n";
}

int main(int argc, char** argv) {
    Attacks::init();
    Zobrist::init();
    Eval::init();

    bool doRec = false;
    std::string suitePath = "source/tools/data/oracle_suite_v2.txt";
    std::string tracePath = "source/tools/data/tm_traces_hce8.txt";
    int maxPos = 320;
    uint64_t capNodes = 2200000;
    int threads = 12;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--record") doRec = true;
        else if (a == "--suite" && i + 1 < argc) suitePath = argv[++i];
        else if (a == "--traces" && i + 1 < argc) tracePath = argv[++i];
        else if (a == "--positions" && i + 1 < argc) maxPos = std::stoi(argv[++i]);
        else if (a == "--cap" && i + 1 < argc) capNodes = std::stoull(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) threads = std::stoi(argv[++i]);
    }

    if (doRec) return runRecord(suitePath, tracePath, maxPos, capNodes, threads);

    auto traces = loadTraces(tracePath);
    if (traces.empty()) { std::cerr << "Cannot load " << tracePath << "\n"; return 1; }
    std::cout << "Loaded " << traces.size() << " real search traces from " << tracePath << "\n";

    std::vector<Policy> pols = {
        {"00_Current_Base",     1.30, 0.78, 1.50, 1.25, 0.008, 1.00, 0.00, 4.2},
        {"01_Flat_NoDynamic",   1.00, 1.00, 1.50, 0.00, 0.000, 1.00, 0.00, 4.2},
        {"02_SteeperStab",      1.45, 0.55, 1.50, 1.25, 0.008, 1.00, 0.00, 4.2},
        {"03_StrongerNodeTM",   1.30, 0.78, 1.40, 1.45, 0.008, 1.00, 0.00, 4.2},
        {"04_MaxNodeTM",        1.35, 0.65, 1.30, 1.65, 0.008, 1.00, 0.00, 4.2},
        {"05_StrongerFall",     1.30, 0.78, 1.50, 1.25, 0.015, 1.00, 0.00, 4.2},
        {"06_MG_Heavy_0.75",    1.30, 0.78, 1.50, 1.25, 0.008, 0.75, 0.00, 4.2},
        {"07_EG_Heavy_1.25",    1.30, 0.78, 1.50, 1.25, 0.008, 1.25, 0.00, 4.2},
        {"08_NextPred_0.6",     1.30, 0.78, 1.50, 1.25, 0.008, 1.00, 0.60, 4.2},
        {"09_NextPred_1.0",     1.30, 0.78, 1.50, 1.25, 0.008, 1.00, 1.00, 4.2},
        {"10_Hard3.0",          1.30, 0.78, 1.50, 1.25, 0.008, 1.00, 0.00, 3.0},
        {"11_Hard6.0",          1.30, 0.78, 1.50, 1.25, 0.008, 1.00, 0.00, 6.0},
        {"12_Combo_A",          1.45, 0.58, 1.35, 1.55, 0.012, 0.85, 0.70, 4.5},
        {"13_Combo_B",          1.50, 0.52, 1.30, 1.65, 0.014, 0.85, 0.00, 5.0},
        {"14_Combo_C",          1.40, 0.60, 1.35, 1.55, 0.012, 1.00, 0.60, 4.5},
        {"15_Combo_D",          1.45, 0.55, 1.32, 1.60, 0.012, 0.90, 0.80, 5.0},
    };
    // Fix 01_Flat_NoDynamic so nodeTM is bypassed cleanly when nodeGain==0
    for (double target : {120.0, 240.0}) {
        std::cout << "\n=== Equal-Clock TM Replay Simulation (target = " << target << " ms/move @ 2.0 MNPS) ===\n";
        for (const auto& p : pols) {
            if (p.nodeGain == 0.0) {
                Policy p2 = p;
                p2.nodeBase = 2.0; p2.nodeGain = 1.0; // approx neutral
                evalEqualClock(traces, p2, target, 2.0e6);
            } else {
                evalEqualClock(traces, p, target, 2.0e6);
            }
        }
    }
    return 0;
}
