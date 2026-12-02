#pragma once

#include "position.h"

namespace Eval {

void init();
void clearPawnTable();
int evaluate(const Position& pos);

} // namespace Eval
