#include "zobrist.h"

namespace Zobrist {

Key PIECE_KEYS[2][6][64];
Key CASTLE_KEYS[16];
Key EP_KEYS[8];
Key SIDE_KEY;

namespace {
uint64_t splitmix64(uint64_t& state) {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
} // namespace

void init() {
    uint64_t seed = 0x47656D696E6934ULL; // "Gemini4"
    for (int c = 0; c < 2; ++c)
        for (int pt = 0; pt < 6; ++pt)
            for (int sq = 0; sq < 64; ++sq)
                PIECE_KEYS[c][pt][sq] = splitmix64(seed);
    for (int i = 0; i < 16; ++i)
        CASTLE_KEYS[i] = splitmix64(seed);
    for (int i = 0; i < 8; ++i)
        EP_KEYS[i] = splitmix64(seed);
    SIDE_KEY = splitmix64(seed);
}

} // namespace Zobrist
