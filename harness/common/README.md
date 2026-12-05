# Shared harness resources

This folder holds what more than one suite uses. Each suite's `scripts/init-run.sh` copies from `resources/` into a fresh run folder. So each run keeps its own copy, and a later change here does not alter it.

| Path | Contents |
|---|---|
| `resources/fastchess/fastchess` | The metered wrapper. It enforces `docs/game-cap.txt` of the run folder it is copied into. |
| `resources/engines/` | The Pure HCE sparring ladder and its `LadderStrength.md` |
| `resources/engines-nnue/` | The NNUE rungs. Its `LadderStrength.md` lists the whole ladder, so it replaces the HCE one when both are copied. |
| `resources/datasets/` | The Zurichess dataset's license and readme |
| `resources/datasets-nnue/` | The `test80` slice's readme |
| `resources/perft/perft.epd`, `resources/protocol/uci-protocol.md` | Move-generation positions and the UCI specification |
| `scripts/audit-run.py` | The post-run rule audit. It reads the variant from the run's `docs/benchmark-variant.txt`. |

## Untracked files

Third-party binaries and data are not in git. Place them here on the benchmark machine before a suite's init:

| File | Source |
|---|---|
| `resources/fastchess/fastchess.real` | `fastchess` build (`https://github.com/Disservin/fastchess`) |
| `resources/fastchess/UHO.pgn` | Unbalanced Human Openings |
| `resources/engines/<binary>` | The HCE rungs named in `resources/engines/LadderStrength.md` |
| `resources/engines-nnue/<binary>` | The NNUE rungs named in `resources/engines-nnue/LadderStrength.md` |
| `resources/datasets/quiet-labeled.epd` | Zurichess `tuner.7z`, see `README.zurichess.txt` |
| `resources/datasets-nnue/test80-*.bullet` | Built from Stockfish `master-binpacks`, see `README.test80.txt` |

The `nnue-6hr` init stops with a list of the missing files. The `hce-efficiency-6hr` init checks only the `test80` training file, for the variants that use it.
