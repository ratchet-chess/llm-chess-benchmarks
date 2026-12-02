#pragma once

#include "position.h"
#include "tt.h"
#include "search_params.h"
#include "nnue.h"
#include <atomic>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <mutex>
#include <string>
#include <vector>

inline std::mutex& uciStdoutMutex() {
    static std::mutex mtx;
    return mtx;
}

inline void uciWriteLine(const std::string& line) {
    std::lock_guard<std::mutex> lock(uciStdoutMutex());
    std::cout << line << '\n' << std::flush;
}

struct SearchLimits {
    int64_t timeMs[2] = {0, 0};
    int64_t incMs[2] = {0, 0};
    int64_t movetimeMs = 0;
    int movestogo = 0;
    int maxDepth = MAX_PLY - 1;
    uint64_t maxNodes = 0;
    bool infinite = false;
    bool useTime = false;
};

struct SearchStats {
    uint64_t nodes = 0;
    uint64_t qnodes = 0;
    int selDepth = 0;
    Move bestMove = MOVE_NONE;
    int bestScore = 0;
    int completedDepth = 0;
};

class Searcher {
public:
    Searcher();

    void initLmr();
    void clearHistory();
    void setHashMB(size_t mb) { tt.resize(mb); }
    void clearTT() { tt.clear(); clearHistory(); }

    void clearStop() { stopFlag.store(false, std::memory_order_release); }
    void stop() { stopFlag.store(true, std::memory_order_release); }
    bool stopped() const { return stopFlag.load(std::memory_order_acquire); }

    SearchStats search(Position& pos, const SearchLimits& limits, bool printUci = true, bool resetStop = true);

private:
    static constexpr int MAX_HIST = 16384;
    static constexpr int CORR_SIZE = 16384;
    static constexpr int CORR_MASK = CORR_SIZE - 1;
    static constexpr int CORR_MAX  = 12288;
    static constexpr int PAWN_HIST_SIZE = 512;
    static constexpr int PAWN_HIST_MASK = PAWN_HIST_SIZE - 1;
    static constexpr int MOVE_OVERHEAD_MS = 25;
    static constexpr int STACK_PAD = 8;

    TranspositionTable tt;
    std::atomic<bool> stopFlag{false};

    // Timing
    std::chrono::steady_clock::time_point startTime;
    int64_t softLimitMs = 0;
    int64_t hardLimitMs = 0;
    bool checkTime = false;
    uint64_t nodeLimit = 0;

    // Stats
    uint64_t nodes = 0;
    int selDepth = 0;

    // PV table
    Move pvTable[MAX_PLY + 1][MAX_PLY + 1];
    int pvLength[MAX_PLY + 1];

    // Node counts per root move for Node-TM
    uint64_t rootMoveNodes[64][64];

    // Move-ordering history tables (threat-indexed butterfly history: [us][from][to][fromThreat][toThreat])
    int16_t mainHist[2][64][64][4];
    int16_t capHist[12][64][6];
    Move    counterMoves[12][64];
    int16_t contHist[12][64][12][64];
    int16_t pawnHist[PAWN_HIST_SIZE][12][64];

    // 8-Table Classical Correction History (pawn, own/enemy non-pawn, minor, major, cont1, cont2-pair)
    int16_t pawnCorrHist[2][CORR_SIZE];
    int16_t nonPawnCorrHist[2][2][CORR_SIZE];
    int16_t minorCorrHist[2][CORR_SIZE];
    int16_t majorCorrHist[2][CORR_SIZE];
    int16_t cont1CorrHist[12][64];
    int16_t contPairCorrHist[2][6][64][6][64];

    // LMR table (1024-scaled fractional reductions)
    int lmrTable[MAX_PLY][64];
    int nmpMinPly = 0;
    int prevMoveScore = SCORE_NONE;

    struct Stack {
        int ply = 0;
        int staticEval = SCORE_NONE;
        Move move = MOVE_NONE;
        Piece movedPiece = NO_PIECE;
        Move killers[2] = {MOVE_NONE, MOVE_NONE};
        Move excluded = MOVE_NONE;
        int doubleExtensions = 0;
        int reduction = 0;
        bool ttPV = false;
        NNUE::AccEntry* acc = nullptr;
    };

    Stack stack[MAX_PLY + STACK_PAD + 4];
    NNUE::Context nnue;

    int64_t elapsedMs() const;
    void checkLimits();

    int correctEval(const Position& pos, const Stack* ss, int rawEval) const;
    void updateCorrHist(const Position& pos, const Stack* ss, int depth, int diff);

    int negamax(Position& pos, Stack* ss, int depth, int alpha, int beta, bool cutNode);
    int qsearch(Position& pos, Stack* ss, int alpha, int beta);
    [[gnu::noinline]] int qsearchLoop(Position& pos, Stack* ss, int alpha, int beta,
                                      bool inCheck, bool pvNode, int standPat, int rawEval, Move ttMove);
    [[gnu::noinline]] int doProbCut(Position& pos, Stack* ss, int depth, int pcBeta,
                                    int rawEval, bool cutNode);

    int getQuietHistory(const Position& pos, const Stack* ss, Move m) const;
    int scoreCapture(const Position& pos, Move m) const;
    void updateHistory(int16_t& entry, int bonus);
    void updateQuietHistories(const Position& pos, const Stack* ss, Move m, int bonus, Bitboard enemyPawnAtt);
    void updateCapHistory(const Position& pos, Move m, int bonus);

    void printInfo(int depth, int score, const char* boundStr = nullptr);

    struct MovePicker;
};
