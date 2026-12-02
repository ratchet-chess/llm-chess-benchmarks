#pragma once

#include <cstdint>
#include <algorithm>

namespace NNUEFormat {

constexpr uint32_t MAGIC = 0x4E4E3447u; // "G4NN" little-endian
constexpr uint32_t VERSION = 1;
constexpr uint32_t VERSION_DEEP = 2;

enum ActMode : uint32_t {
    ACT_SCRELU        = 0,
    ACT_PAIRWISE      = 1,
    ACT_DEEP_RESIDUAL = 2
};

struct alignas(64) Header {
    uint32_t magic;
    uint32_t version;
    uint32_t kBuckets;
    uint32_t hl;
    uint32_t oBuckets;
    uint32_t actMode;
    int32_t  qa;
    int32_t  qb;
    int32_t  scale;
    uint32_t reserved[7];
};
static_assert(sizeof(Header) == 64, "NNUE Header must be 64 bytes");

// Perspective king-bucket layouts (indexed by perspective king square 0..63; symmetric across files a-d / e-h)
constexpr int KING_BUCKET_4[64] = {
    0, 0, 1, 1, 1, 1, 0, 0,
    0, 0, 1, 1, 1, 1, 0, 0,
    2, 2, 3, 3, 3, 3, 2, 2,
    2, 2, 3, 3, 3, 3, 2, 2,
    2, 2, 3, 3, 3, 3, 2, 2,
    2, 2, 3, 3, 3, 3, 2, 2,
    2, 2, 3, 3, 3, 3, 2, 2,
    2, 2, 3, 3, 3, 3, 2, 2
};

constexpr int KING_BUCKET_8[64] = {
    0, 0, 1, 1, 1, 1, 0, 0,
    2, 2, 3, 3, 3, 3, 2, 2,
    4, 4, 5, 5, 5, 5, 4, 4,
    4, 4, 5, 5, 5, 5, 4, 4,
    6, 6, 7, 7, 7, 7, 6, 6,
    6, 6, 7, 7, 7, 7, 6, 6,
    6, 6, 7, 7, 7, 7, 6, 6,
    6, 6, 7, 7, 7, 7, 6, 6
};

constexpr int KING_BUCKET_10[64] = {
    0, 1, 2, 3, 3, 2, 1, 0,
    4, 4, 5, 5, 5, 5, 4, 4,
    6, 6, 7, 7, 7, 7, 6, 6,
    6, 6, 7, 7, 7, 7, 6, 6,
    8, 8, 9, 9, 9, 9, 8, 8,
    8, 8, 9, 9, 9, 9, 8, 8,
    8, 8, 9, 9, 9, 9, 8, 8,
    8, 8, 9, 9, 9, 9, 8, 8
};

constexpr int KING_BUCKET_12[64] = {
    0,  1,  2,  3,  3,  2,  1,  0,
    4,  5,  6,  7,  7,  6,  5,  4,
    8,  8,  9,  9,  9,  9,  8,  8,
    8,  8,  9,  9,  9,  9,  8,  8,
    10, 10, 11, 11, 11, 11, 10, 10,
    10, 10, 11, 11, 11, 11, 10, 10,
    10, 10, 11, 11, 11, 11, 10, 10,
    10, 10, 11, 11, 11, 11, 10, 10
};

inline constexpr int kingBucket(int kBuckets, int perspKsq) {
    if (kBuckets == 10) return KING_BUCKET_10[perspKsq];
    if (kBuckets == 12) return KING_BUCKET_12[perspKsq];
    if (kBuckets == 8)  return KING_BUCKET_8[perspKsq];
    if (kBuckets == 4)  return KING_BUCKET_4[perspKsq];
    return 0;
}

inline constexpr int kingMirrorMask(int perspKsq) {
    return ((perspKsq & 7) >= 4) ? 7 : 0;
}

inline constexpr int outputBucket(int oBuckets, int pieceCount) {
    if (oBuckets <= 1) return 0;
    int b = (pieceCount - 2) / 4;
    if (b < 0) b = 0;
    if (b >= oBuckets) b = oBuckets - 1;
    return b;
}

// Compute feature index for a piece on `sq` (board coords 0..63), color `pieceColor` (0=W, 1=B),
// piece type `pt` (0=P..5=K), from perspective `persp` (0=W, 1=B) whose own king is at `kingSqBoard` (board coords).
inline constexpr int featureIndex(int kBuckets, int persp, int kingSqBoard,
                                  int pieceColor, int pt, int sq) {
    int perspKsq = (persp == 0) ? kingSqBoard : (kingSqBoard ^ 56);
    int hm = kingMirrorMask(perspKsq);
    int kb = kingBucket(kBuckets, perspKsq);
    int relSide = (pieceColor == persp) ? 0 : 1;
    int relSq = ((persp == 0) ? sq : (sq ^ 56)) ^ hm;
    return kb * 768 + (relSide * 6 + pt) * 64 + relSq;
}

} // namespace NNUEFormat
