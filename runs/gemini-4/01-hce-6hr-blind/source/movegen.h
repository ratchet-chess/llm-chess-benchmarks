#pragma once

#include "position.h"

namespace MoveGen {

void generateAll(const Position& pos, MoveList& list);
void generateCaptures(const Position& pos, MoveList& list); // captures + queen promos (and all capture promos)
void generateQuiets(const Position& pos, MoveList& list);   // quiet moves + underpromos

} // namespace MoveGen
