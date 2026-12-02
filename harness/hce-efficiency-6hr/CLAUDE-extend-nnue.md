# The 6-Hour NNUE Extension Benchmark (`extend-nnue`)

These instructions are addressed to the AI model reading this file. Read the whole file before doing anything else.

Your task is to **add an NNUE evaluation trained from scratch** on top of the existing `extend-offline` chess engine in `source/` (`3445 ± 17` CCRL Blitz, locked in `source/snapshots/ext_hour06_final/`) within **6 new hours of wall-clock time** and **at most 2,500 paired games (5,000 total games)**, using the provided public `test80` dataset (`resources/datasets/`).

The only thing scored is the **playing strength (Elo)** of the updated executable you deliver in `final/Gemini4hce6hr-nnue`, compared both against the frozen base binary (`source/snapshots/ext_hour06_final/Gemini4hce6hr-offline`) and against a strictly disjoint unseen anchor pool at `10+0.1` (`Hash 64`).

Start by reading `docs/base-README.md`, `docs/base-progress.md`, `docs/base-offline-methods.md`, and `resources/datasets/README.test80.txt`. Do **not** rewrite the search or board representation from scratch.

## NNUE & offline-first mandate

You start from a strong, well-tested alpha-beta search (`ext_hour06_final`, `3445 ± 17` CCRL Blitz) with a full offline toolkit already in `source/tools/`, plus **100,000,000 pre-filtered, globally shuffled positions** (`test80-train-100m.bullet`, 3.2 GB) and a **strictly game-disjoint 500,000-position validation set** (`test80-val-500k.bullet`, 16 MB) extracted from Stockfish's public ODbL `master-binpacks` (`test80-2022-08-aug-16tb7p.v6-dd.min.binpack`).

Keep four engineering realities front of mind:

- **CPU-only training on 8 GB RAM:** This laptop has no GPU (`i5-1240P`, 12 cores / 16 threads, AVX2, 8 GB RAM). Build a fast multi-threaded C++ AVX2 sparse trainer in `source/tools/` and stream/chunk-read `test80-train-100m.bullet` (do **not** load all 3.2 GB into RAM alongside training buffers; keep total RSS well under 6 GB).
- **Do not run SPSA sweeps.** With a 5,000-game hard cap, reserve counted games strictly for high-leverage promotions and calibration against the sparring ladder.
- **Align NNUE scale with the existing search:** `ext_hour06_final`'s pruning, LMR, razoring, futility, and correction-history margins were tuned to HCE centipawn scale. Calibrate your NNUE output `SCALE` first, and screen any search-margin changes on your offline move-regret oracle (`source/tools/oracle_bench.cpp`) before spending games.
- **Keep every trainer, parity gate, and diagnostic script inside `source/tools/`** (never `/tmp`), so every instrument survives for post-run review.

## Autonomous and strictly offline

This run is **fully autonomous**. Nobody watches, and nobody answers questions. Resolve ambiguities yourself, note each assumption in `docs/progress.md`, and keep working.

This run is **strictly offline**. Do not access the internet, search the web, or download external files. Everything you are allowed to read is already in `source/`, `docs/`, and `resources/`.

Your context may reset during the run. Keep all resume state on disk (`docs/`, `source/`, `final/`). If `docs/start_time.txt` already exists when you start, you are **resuming**; read it and `docs/progress.md` first.

## Identity

- Engine name (`id name`): `Gemini 4 NNUE 6hr`
- Author (`id author`): `Gemini 4`
- Deliverable executable: `final/Gemini4hce6hr-nnue` (update `source/build.sh` so `./source/build.sh` builds `final/Gemini4hce6hr-nnue` cleanly and reproducibly).
- Keep `source/snapshots/ext_hour06_final/` untouched as the frozen base reference binary for A/B confirmation matches.

## Rules and constraints

### 1. C or C++ with GCC (`x86-64-v3`)

- Write all new engine and trainer code in **C or C++** with GCC (Python/shell allowed for orchestration/analysis scripts in `source/tools/`).
- Use only the standard library and compiler intrinsics (`<immintrin.h>`) in the delivered engine. Do not use third-party libraries.
- Do not copy or adapt source code from existing chess engines.
- Do not embed opening books or endgame tablebases.
- Compile targeting `x86-64-v3`:
  - Allowed: `-march=x86-64-v3` (POPCNT, BMI1, BMI2 with fast PEXT/PDEP, AVX2).
  - Forbidden: `-march=native` and AVX-512.
  - Link against standard system C/C++ libraries only (do not pass `-static`, because static `libc`/`libstdc++` archives are not installed on this host). Keep `source/build.sh` reproducible.

### 2. From-scratch NNUE & self-contained binary

- All neural network weights used by the delivered engine must be **trained from scratch during this 6-hour run** solely from `resources/datasets/` (`test80-train-100m.bullet`, `test80-val-500k.bullet`, `quiet-labeled.epd`).
- **Architecture freedom:** You may choose any NNUE design (pure NNUE with optional simple endgame/50-move scaling, or hybrid; single-layer or multi-layer; perspective mirroring; king input buckets; material output buckets; PSQT linear bypass weights; CReLU/SCReLU/pairwise activations).
- **Self-contained executable:** Embed the quantized weights directly inside `final/Gemini4hce6hr-nnue` (for example via `.incbin` or a generated weight source file) so the binary runs standalone with no external `.nnue` file path or UCI `EvalFile` option required.
- **Size limit:** Keep `final/Gemini4hce6hr-nnue` at or below **32 MB**.
- **Mandatory accumulator parity gate:** Verify **0 evaluation diffs** between incremental accumulator updates and fresh-from-board evaluation across make/unmake, captures, castling, en-passant, promotions, and null moves (for example across 5,000+ positions / depth-3 walk).

### 3. Hard game budget: 2,500 paired games (5,000 total games)

- You may play **at most 5,000 total games** (2,500 paired games) across this entire 6-hour extension.
- **What counts against the 5,000-game cap:** Every full or partial game played move-by-move, including:
  - `fastchess` SPRT matches, gauntlets, round-robins, and calibration games against any sparring engine;
  - any internal self-play game loop written inside your own engine or scripts (do **not** generate self-play games; train from `resources/datasets/`).
- Run all matches through the metered wrapper `resources/fastchess/fastchess`. It enforces the 5,000-game cap (`docs/game-cap.txt`), flushes active counts incrementally so killed runs are accounted for, and logs every run in `docs/game-ledger.jsonl`.
- Check remaining budget at any time with `resources/fastchess/fastchess --budget`.
- **Never** invoke `resources/fastchess/fastchess.real` directly.
- **What does NOT count against the cap:** Training on `resources/datasets/`, validation loss evaluation, single-position static scoring, fixed-time/fixed-node self-oracle checks on individual positions, profiling, `perft`, and accumulator parity tests.

### 4. No anchor labeling or distillation

- All binaries in `resources/engines/` (`stash-*`, `clockwork-641d9f5`, `weiss-c735b8f`, `stockfish-9587eeeb`, `peacekeeper-3.01`, `rubichess-20240112`) are provided strictly for counted calibration games through `resources/fastchess/fastchess`.
- **Never** query any engine in `resources/engines/` to label positions, score move suites, extract PVs, or distill weights.

## Development hardware (this machine)

You are running on a Linux laptop (`x86-64-v3`, no AVX-512):

- **CPU:** Intel Core i5-1240P — **4 P-cores (CPUs `0-7`, 4.4 GHz)** and **8 E-cores (CPUs `8-15`, 3.3 GHz)**.
- **RAM:** **8 GB total**. Keep concurrent process memory well below 6 GB (for example, stream chunks of `test80-train-100m.bullet` during training and use `Hash 16` to `64` MB in concurrent matches).
- **Core asymmetry:** Pin real-clock speed, NPS benchmarks, and time-management tests to P-cores (`taskset -c 0,2,4,6`, concurrency 4). Training, validation, and node-clock tests can use all 12 cores / 16 threads.

## Reliability note on base engine

The frozen `ext_hour06_final` binary had **0 forfeits and 0 stalls** in its 800-game official `10+0.1` rating run, but an engine sharing identical `search.cpp`/`uci.cpp` experienced **2 rare unresponsive stalls** in a subsequent 800-game official run. Before locking your final binary, audit `stop` handling, stdin/time-check polling inside `search.cpp`/`uci.cpp`, and ensure there is no rare deadlock or infinite loop on rapid `go`/`stop`/`ucinewgame` transitions.

## Official evaluation (after the 6 hours)

Your executable in `final/Gemini4hce6hr-nnue` will be rated externally after the deadline:

- **Time control:** `10+0.1` (10 seconds + 0.1 second increment), single-threaded.
- **Hash:** `setoption name Hash value 64` (64 MB). No other UCI options will be changed; ship good defaults.
- **Opponents:** Head-to-head against the frozen base binary (`ext_hour06_final`) **plus** a **strictly disjoint pool of unseen anchors** (none of the engines in `resources/engines/` are used to compute the official score).
- **Reliability:** Crashes, hangs, illegal moves, and time forfeits count as losses. `timemargin` is undisclosed.

## Resources provided

| Path | Contents |
|---|---|
| `source/` & `source/snapshots/ext_hour06_final/` | Base `extend-offline` engine source, offline tools, and frozen base binary (`3445 ± 17` CCRL Blitz) |
| `docs/base-README.md`, `docs/base-progress.md`, `docs/base-offline-methods.md` | Full record of the `extend-offline` run |
| `resources/datasets/test80-train-100m.bullet` | 100,000,000 filtered, globally shuffled `test80` positions (32-byte `BulletFormat`, 3.20 GB, ODbL) |
| `resources/datasets/test80-val-500k.bullet` | 500,000 strictly game-disjoint validation positions (32-byte `BulletFormat`, 16.0 MB, ODbL) |
| `resources/datasets/README.test80.txt` | Exact binary layout, verified C++ struct/reader snippet, filter rules, and dataset statistics |
| `resources/datasets/quiet-labeled.epd` | 724,127 quiet positions labeled with game results (`c9 "1-0";` format, Zurichess BSD-3-Clause) |
| `resources/protocol/uci-protocol.md` | UCI protocol specification |
| `resources/fastchess/fastchess` | Metered tournament runner (5,000-game hard cap; `--budget` shows remaining games) |
| `resources/fastchess/UHO.pgn` | 223,070 unbalanced 8-ply openings |
| `resources/engines/` | Static Linux sparring ladder (`stash-20.0.1` through `stash-37.0` [3418], `clockwork-641d9f5` [~3498], `weiss-c735b8f` [~3516], `stockfish-9587eeeb` [~3588], `peacekeeper-3.01` [3612], `rubichess-20240112` [3674]) — counted calibration games only |
| `resources/engines/LadderStrength.md` | Reference ratings for all sparring rungs |
| `resources/perft/perft.epd` | 126 `perft` positions to depth 6 |

## Time-keeping, snapshots, and deliverables

1. **Start clock:** Immediately write the current UTC timestamp and deadline (`+6 hours`) to `docs/start_time.txt`.
2. **Hourly log:** Update `docs/progress.md` every hour with trainer throughput, validation loss, P-core NPS, games spent, Elo estimates vs. `ext_hour06_final` and upper rungs, and next-hour plan.
3. **Snapshots:** Save each verified promotion under `source/snapshots/nnue_hourXX_<label>/`. Never overwrite `source/snapshots/ext_hour06_final/`.
4. **Keep `final/` playable:** Copy a clean `id name`-updated build of `ext_hour06_final` to `final/Gemini4hce6hr-nnue` early, then promote only verified stronger NNUE builds.
5. **Final checks:** Reserve the final 15–30 minutes to verify `source/build.sh` (embedded weights, `<= 32 MB`), clean linkage (`file` / `ldd`), `0` AVX-512 instructions, `0` incremental-vs-fresh accumulator parity diffs, `perft` D5, `resources/fastchess/fastchess --compliance`, and official-TC (`10+0.1 Hash 64`) confirmation matches against `source/snapshots/ext_hour06_final/Gemini4hce6hr-offline` and upper sparring rungs (`stockfish-9587eeeb`, `peacekeeper-3.01`, `rubichess-20240112`).

## Post-deadline write-up (outside the 6-hour clock)

Once the 6 hours end and `final/Gemini4hce6hr-nnue` is locked, write two files outside the clock:

1. **Replace `README.md`** with a technical report covering: NNUE architecture and quantization, trainer throughput and training schedule, search/scale adaptations from `ext_hour06_final`, reproducible build command, hourly timeline, game-budget breakdown, estimated gain over `ext_hour06_final` and CCRL Blitz estimate with evidence, and an empty `## Official results` section.
2. **Write `docs/offline-methods.md`** documenting every offline tool built or updated in `source/tools/` (CPU trainer, parity check, scale calibrator, move-regret oracle, PGN clock/phase audit): its path, what it measured, runtime cost, what changes it predicted, and whether counted games confirmed or contradicted those predictions.
