#include "eval.h"
#include "nnue.h"

namespace Eval {

void init() {
    Position::psqtInited = false;
    NNUE::init();
}

void clearPawnTable() {
    // No HCE pawn table in NNUE mode
}

int evaluate(const Position& pos) {
    return NNUE::evaluateFresh(pos);
}

} // namespace Eval
