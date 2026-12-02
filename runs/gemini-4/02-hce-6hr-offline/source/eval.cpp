#include "eval.h"
#include "eval_core.h"
#include "eval_params.h"

namespace Eval {

namespace {
struct ConstWeights {
    static constexpr const Score* L = EvalParams::LINEAR;
    static constexpr const int* KS = EvalParams::KS;
    static constexpr const int* CX = EvalParams::CX;
    constexpr Score lin(int idx) const { return EvalParams::LINEAR[idx]; }
    constexpr int ks(int idx) const { return EvalParams::KS[idx]; }
    constexpr int cx(int idx) const { return EvalParams::CX[idx]; }
};
} // namespace

void init() {
    for (int pt = 0; pt < 6; ++pt) {
        Score mat = (pt < KING) ? EvalParams::LINEAR[EvalIdx::MAT_BASE + pt] : Score(0);
        for (int sq = 0; sq < 64; ++sq) {
            Score wVal = mat + EvalParams::LINEAR[EvalIdx::PSQT_BASE + pt * 64 + sq];
            Score bVal = mat + EvalParams::LINEAR[EvalIdx::PSQT_BASE + pt * 64 + (sq ^ 56)];
            Position::psqtTable[WHITE][pt][sq] = wVal;
            Position::psqtTable[BLACK][pt][sq] = -bVal;
        }
    }
    Position::psqtInited = true;
    EvalCore::initTables(EvalParams::LINEAR);
}

void clearPawnTable() {
    EvalCore::clearPawnTable();
}

int evaluate(const Position& pos) {
    constexpr ConstWeights wt{};
    return EvalCore::evaluateImplW<false, ConstWeights>(pos, wt, nullptr);
}

} // namespace Eval
