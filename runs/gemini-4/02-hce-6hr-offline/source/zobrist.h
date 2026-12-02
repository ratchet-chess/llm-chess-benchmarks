#pragma once

#include "types.h"

namespace Zobrist {

extern Key PIECE_KEYS[2][6][64];
extern Key CASTLE_KEYS[16];
extern Key EP_KEYS[8];
extern Key SIDE_KEY;

void init();

} // namespace Zobrist
