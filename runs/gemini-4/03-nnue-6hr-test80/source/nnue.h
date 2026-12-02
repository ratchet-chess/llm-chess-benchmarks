#pragma once

#include "types.h"
#include "position.h"
#include "nnue_format.h"
#include "nnue_arch.h"
#include <cstdint>
#include <cstring>
#include <string>

namespace NNUE {

struct DirtyPiece {
    uint8_t nSub = 0;
    uint8_t nAdd = 0;
    uint8_t kingMovedColor = 2; // 0=WHITE, 1=BLACK, 2=NONE
    uint8_t kingFrom = 0;
    uint8_t kingTo   = 0;
    uint8_t subColor[2] = {};
    uint8_t subPt[2]    = {};
    uint8_t subSq[2]    = {};
    uint8_t addColor[2] = {};
    uint8_t addPt[2]    = {};
    uint8_t addSq[2]    = {};

    inline bool needsRefresh(Color persp) const {
        if (kingMovedColor != uint8_t(persp)) return false;
        int kf = (persp == WHITE) ? int(kingFrom) : (int(kingFrom) ^ 56);
        int kt = (persp == WHITE) ? int(kingTo)   : (int(kingTo) ^ 56);
        return (NNUEFormat::kingMirrorMask(kf) != NNUEFormat::kingMirrorMask(kt))
            || (NNUEFormat::kingBucket(NNUEArch::K_BUCKETS, kf) != NNUEFormat::kingBucket(NNUEArch::K_BUCKETS, kt));
    }
};

struct alignas(64) AccEntry {
    int16_t acc[2][NNUEArch::HL];
    bool computed[2];
    DirtyPiece dp;
};

struct alignas(64) FinnyEntry {
    int16_t acc[NNUEArch::HL];
    Bitboard byColor[2];
    Bitboard byType[6];
};

struct NetworkView {
    const NNUEFormat::Header* header = nullptr;
    const int16_t* ftWeights = nullptr;
    const int16_t* ftBiases  = nullptr;
    const int16_t* l1Weights = nullptr; // shallow L1 OR deep SCReLU skip weights
    const int32_t* l1Biases  = nullptr; // shallow L1 OR deep SCReLU skip biases
    // Deep Residual head pointers (VERSION_DEEP == 2)
    const int8_t*  deepW1 = nullptr;
    const int32_t* deepB1 = nullptr;
    const int8_t*  deepW2 = nullptr;
    const int32_t* deepB2 = nullptr;
    const int16_t* deepW3 = nullptr;
    const int32_t* deepB3 = nullptr;
    int evalScale = NNUEArch::SCALE;
};

extern NetworkView g_net;

// Initialize network pointers from embedded .incbin weights (standalone, no external files)
void init();

// Optional helper for offline tools only (scale calibration, testing candidate .bin files)
bool loadFromFile(const std::string& path);

inline void setEvalScale(int scale) { g_net.evalScale = scale; }
inline int  getEvalScale() { return g_net.evalScale; }

// Populate DirtyPiece from (pos, move) BEFORE pos.makeMove(m, u) is executed
inline void recordDirtyMove(const Position& pos, Move m, AccEntry* childAcc) {
    DirtyPiece& dp = childAcc->dp;
    Color us = pos.sideToMove;
    Color them = ~us;
    int from = moveFrom(m);
    int to   = moveTo(m);
    uint16_t flag = moveFlag(m);
    PieceType pt = pieceType(pos.board[from]);

    childAcc->computed[WHITE] = false;
    childAcc->computed[BLACK] = false;

    if (pt == KING) {
        dp.kingMovedColor = uint8_t(us);
        dp.kingFrom = uint8_t(from);
        dp.kingTo   = uint8_t(to);
    } else {
        dp.kingMovedColor = 2;
    }

    if (flag == MF_EP) {
        int capSq = to - pawnPush(us);
        dp.nSub = 2;
        dp.subColor[0] = uint8_t(us);   dp.subPt[0] = uint8_t(PAWN); dp.subSq[0] = uint8_t(from);
        dp.subColor[1] = uint8_t(them); dp.subPt[1] = uint8_t(PAWN); dp.subSq[1] = uint8_t(capSq);
        dp.nAdd = 1;
        dp.addColor[0] = uint8_t(us);   dp.addPt[0] = uint8_t(PAWN); dp.addSq[0] = uint8_t(to);
    } else if (flag == MF_KCASTLE) {
        int rFrom = (us == WHITE) ? SQ_H1 : SQ_H8;
        int rTo   = (us == WHITE) ? SQ_F1 : SQ_F8;
        dp.nSub = 2;
        dp.subColor[0] = uint8_t(us); dp.subPt[0] = uint8_t(KING); dp.subSq[0] = uint8_t(from);
        dp.subColor[1] = uint8_t(us); dp.subPt[1] = uint8_t(ROOK); dp.subSq[1] = uint8_t(rFrom);
        dp.nAdd = 2;
        dp.addColor[0] = uint8_t(us); dp.addPt[0] = uint8_t(KING); dp.addSq[0] = uint8_t(to);
        dp.addColor[1] = uint8_t(us); dp.addPt[1] = uint8_t(ROOK); dp.addSq[1] = uint8_t(rTo);
    } else if (flag == MF_QCASTLE) {
        int rFrom = (us == WHITE) ? SQ_A1 : SQ_A8;
        int rTo   = (us == WHITE) ? SQ_D1 : SQ_D8;
        dp.nSub = 2;
        dp.subColor[0] = uint8_t(us); dp.subPt[0] = uint8_t(KING); dp.subSq[0] = uint8_t(from);
        dp.subColor[1] = uint8_t(us); dp.subPt[1] = uint8_t(ROOK); dp.subSq[1] = uint8_t(rFrom);
        dp.nAdd = 2;
        dp.addColor[0] = uint8_t(us); dp.addPt[0] = uint8_t(KING); dp.addSq[0] = uint8_t(to);
        dp.addColor[1] = uint8_t(us); dp.addPt[1] = uint8_t(ROOK); dp.addSq[1] = uint8_t(rTo);
    } else {
        dp.nSub = 1;
        dp.subColor[0] = uint8_t(us); dp.subPt[0] = uint8_t(pt); dp.subSq[0] = uint8_t(from);
        if (isCapture(m)) {
            dp.nSub = 2;
            dp.subColor[1] = uint8_t(them);
            dp.subPt[1] = uint8_t(pieceType(pos.board[to]));
            dp.subSq[1] = uint8_t(to);
        }
        PieceType dstPt = isPromotion(m) ? promoPiece(m) : pt;
        dp.nAdd = 1;
        dp.addColor[0] = uint8_t(us); dp.addPt[0] = uint8_t(dstPt); dp.addSq[0] = uint8_t(to);
    }
}

class Context {
public:
    alignas(64) AccEntry stack[MAX_PLY + 8];
    alignas(64) FinnyEntry finny[2][2][NNUEArch::K_BUCKETS];
    bool finnyReady = false;

    void resetFinny();
    void resetRoot(const Position& pos);
    AccEntry* root() { return &stack[0]; }

    [[gnu::noinline]] void refreshViaFinny(const Position& pos, AccEntry* entry, Color persp);
    void ensureUpdated(const Position& pos, AccEntry* cur, Color persp);

    // Evaluate using lazy incremental accumulators + Finny tables (returns STM centipawns)
    int evaluate(const Position& pos, AccEntry* cur);
};

// Fresh-from-board exact evaluation (for standalone `uci eval` and parity verification)
int evaluateFreshRaw(const Position& pos);
int evaluateFresh(const Position& pos);

// Raw NNUE head evaluation from two materialized accumulators
int evaluateAccRaw(const int16_t* accStm, const int16_t* accNstm, int pieceCount);

// Post-NNUE scaling (50-move dampening & score clamp)
inline int postScale(const Position& pos, int rawCp) {
    int eval = (rawCp * (200 - int(pos.halfmove))) / 200;
    return std::clamp(eval, -SCORE_TB_WIN + 1, SCORE_TB_WIN - 1);
}

} // namespace NNUE
