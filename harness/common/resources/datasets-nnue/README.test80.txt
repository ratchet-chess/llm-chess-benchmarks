# Stockfish `master-binpacks` (`test80`) — Pre-Packed `BulletFormat` Slice

## Provenance & License
- **Upstream source:** `official-stockfish/master-binpacks` on Hugging Face (`test80-2022-08-aug-16tb7p.v6-dd.min.binpack`, 10.81 GB, 10,308 compressed chunks, 3,801,599,910 raw entries).
- **License:** Open Database License (ODbL), as declared in `official-stockfish/master-binpacks/README.md`.
- **Filtering applied:**
  - `ply >= 16`
  - `score != 32002` (`VALUE_NONE`) and `abs(score) <= 10000` (no mate/TB sentinel scores)
  - Side to move is **not in check**
  - Best move is **quiet** (normal non-capture move or castling; captures, en-passant, and promotions excluded)
  - Valid position with `3 <= popcount(occ) <= 32` and exactly one king per side
- **Sampling & split:**
  - Chunk-level disjoint split (`chunk_id % 199 == 0` -> validation, remaining 198/199 chunks -> training). Because Stockfish binpack game chains never cross chunk boundaries, **train and validation share zero games**.
  - Uniform reservoir sampling across all 10,308 chunks (2,227,646,288 quiet train entries -> 100,000,000; 11,273,102 quiet val entries -> 500,000), followed by a full global Fisher-Yates shuffle on each file.

## Files & Verified Statistics
- **`test80-train-100m.bullet`**: `100,000,000` records (`3,200,000,000` bytes, no header)
  - Score (STM-relative cp): `mean = -8.28`, `std = 985.66`, `min = -10000`, `max = 10000`
  - WDL (STM-relative): `Loss 22.48%`, `Draw 56.97%`, `Win 20.54%`
  - Piece count: `mean = 16.32`, `min = 3`, `max = 32`
- **`test80-val-500k.bullet`**: `500,000` records (`16,000,000` bytes, no header)
  - Score (STM-relative cp): `mean = -7.77`, `std = 993.12`, `min = -9999`, `max = 9999`
  - WDL (STM-relative): `Loss 22.55%`, `Draw 56.96%`, `Win 20.48%`
  - Piece count: `mean = 16.32`, `min = 3`, `max = 32`

## Binary Format: Standard 32-Byte `BulletFormat` (`ChessBoard`, little-endian)

Every record is already normalized to **side-to-move (STM) perspective**:
- If Black was to move in the source game, all squares are vertically flipped (`sq ^ 56`), colors are swapped (so bit 3 = `0` is always STM/"us", bit 3 = `1` is always opponent/"them"), and `score` and `result` are STM-relative.
- Squares use standard LERF (`a1 = 0, b1 = 1, ..., h1 = 7, a2 = 8, ..., h8 = 63`).
- `ksq` is STM's king square in STM coordinates (`0..63`).
- `opp_ksq` is opponent's king square in **opponent's perspective** (`sq ^ 56` relative to STM coordinates, ready to index opponent king buckets directly).

### Verified C++ Struct & Feature Decoder

```cpp
#include <cstdint>

struct BulletEntry {
    uint64_t occ;      // Occupied bitboard (STM perspective; a1=0 .. h8=63)
    uint8_t  pcs[16];  // 4-bit piece nibbles in LSB order of occ:
                       //   pt = nibble & 7  (0=P, 1=N, 2=B, 3=R, 4=Q, 5=K)
                       //   side = (nibble >> 3) & 1  (0=STM/"us", 1=NSTM/"them")
    int16_t  score;    // Centipawn score from STM's perspective
    uint8_t  result;   // Game result from STM's perspective: 0=Loss, 1=Draw, 2=Win
    uint8_t  ksq;      // STM king square (0..63, STM perspective)
    uint8_t  opp_ksq;  // Opponent king square (0..63, opponent perspective = sq ^ 56)
    uint8_t  extra[3]; // Padding (zero)
};
static_assert(sizeof(BulletEntry) == 32, "BulletEntry must be 32 bytes");

// Example: extract standard 768 perspective features (with optional horizontal mirroring)
inline void extract_features(const BulletEntry& e,
                             int stm_feats[32], int nstm_feats[32], int& n_pieces,
                             bool mirror_hm = false) {
    uint64_t bb = e.occ;
    int idx = 0;
    const int stm_hm  = (mirror_hm && ((e.ksq & 7) >= 4))     ? 7 : 0;
    const int nstm_hm = (mirror_hm && ((e.opp_ksq & 7) >= 4)) ? 7 : 0;
    while (bb) {
        int sq = __builtin_ctzll(bb);
        bb &= bb - 1;
        uint8_t nib = (e.pcs[idx >> 1] >> ((idx & 1) << 2)) & 0xF;
        int pt   = nib & 7;         // 0..5 (P,N,B,R,Q,K)
        int side = (nib >> 3) & 1;  // 0=STM, 1=NSTM
        stm_feats[idx]  = (side * 6 + pt) * 64 + (sq ^ stm_hm);
        nstm_feats[idx] = ((side ^ 1) * 6 + pt) * 64 + ((sq ^ 56) ^ nstm_hm);
        ++idx;
    }
    n_pieces = idx;
}
```

## Memory Guidance (8 GB RAM Host)
- `test80-train-100m.bullet` is `3.20 GB`. Do **not** read the whole file into a single heap buffer alongside trainer buffers on an 8 GB RAM machine.
- Stream sequentially in fixed chunks (e.g., `4M` records = `128 MB` per buffer, double-buffered or chunk-per-pass); the file is already globally shuffled, so sequential streaming yields i.i.d. mini-batches directly.
