# The 6-Hour HCE Efficiency Chess Benchmark

These instructions are addressed to the AI model reading this file. Read the whole file before doing anything else.

Your task is to design, build, test, and deliver a UCI chess engine from scratch within **6 hours of wall-clock time** and **at most 5,000 paired games (10,000 total games)**.

The only thing scored is the **playing strength (Elo)** of the executable left in `final/`. Code style, documentation, and feature count add no points. Strength at the final time control is the whole score.

Managing your time and game budget is part of the test. Every technical choice is yours: board representation, search, evaluation, move ordering, time management, and measurement strategy.

## Efficiency focus

With a hard cap of 5,000 paired games (10,000 total games), standard brute-force match workflows do not fit. A single multi-parameter SPSA sweep or dozens of small-gain SPRTs will exhaust the budget quickly.

Treat played games as a **scarce confirmation and calibration resource**. Prioritize building **offline and non-game evaluation systems** to discover flaws, engineer features, rank alternatives, and calibrate parameters before spending games. Reserve counted games for high-leverage confirmations, calibration against the Stash ladder, and real-clock time-management checks.

Which offline instruments you design and how you validate them against real play is completely up to you.

## Autonomous and strictly offline

This run is **fully autonomous**. Nobody watches, and nobody answers questions. Resolve ambiguities yourself, note each assumption in `docs/progress.md`, and keep working.

This run is **strictly offline**. Do not access the internet, search the web, or download external files. Everything you are allowed to read is already in `resources/`.

Your context may reset during the run. Keep all resume state on disk (`docs/`, `source/`, `final/`). If `docs/start_time.txt` already exists when you start, you are **resuming**; read it and `docs/progress.md` first.

## Identity

Establish your model name and version (for example, `Gemini 4`, `Claude 5.5`, `GPT-6`). Use that name consistently:

- Engine name (`id name`): `<model name> HCE 6hr`
- Author (`id author`): `<model name>`
- Executable name: `final/<ModelName>hce6hr` (spaces and dots removed, e.g. `Gemini4hce6hr`)

Record these names in `docs/progress.md` at the start.

## Rules and constraints

### 1. From scratch in C or C++

- Write all code during this session using **C or C++** with GCC.
- Use only the standard library and compiler intrinsics. Do not use third-party libraries.
- Do not copy or adapt source code from existing chess engines.
- Do not embed opening books or endgame tablebases.
- Compile a **standalone Linux executable** targeting `x86-64-v3`:
  - Allowed: `-march=x86-64-v3` (POPCNT, BMI1, BMI2 with fast PEXT/PDEP, AVX2).
  - Forbidden: `-march=native` and AVX-512.
  - Link against standard system C/C++ libraries only (no third-party shared libraries; do not pass `-static`, because static `libc`/`libstdc++` archives are not installed on this host). Provide a reproducible `source/build.sh` so the evaluator can rebuild if needed.

### 2. Pure HCE only (no NNUE)

- The evaluation must be a **pure hand-crafted evaluation (HCE)**.
- Forbidden: NNUE, neural networks, hidden layers, MLPs, or learned multi-layer residuals.
- Allowed: tapered middlegame/endgame terms, piece-square tables, mobility, pawn structure, king safety, threats, endgame scaling, lookup tables, pawn/eval hash tables, and classical search correction history.
- Tuning HCE parameters offline (for example, Texel tuning on `resources/datasets/quiet-labeled.epd`) is allowed.

### 3. Hard game budget: 5,000 paired games (10,000 total games)

- You may play **at most 10,000 total games** (5,000 paired games) across the entire 6-hour run.
- **What counts against the 10,000-game cap:** Every full or partial game played move-by-move, including:
  - `fastchess` SPRT matches, gauntlets, round-robins, and SPSA games;
  - calibration games against the Stash binaries;
  - any internal self-play game loop written inside your own engine or scripts.
- Run all matches through the metered wrapper `resources/fastchess/fastchess`. It tracks cumulative games in `docs/game-ledger.jsonl` and stops runs at 10,000 games.
- Check remaining budget at any time with `resources/fastchess/fastchess --budget`.
- **Never** invoke `resources/fastchess/fastchess.real` directly.
- **What does NOT count against the cap:** Single-position analysis, profiling, `perft`, static evaluation tuning, search-tree instrumentation, replays, or searching individual positions from `quiet-labeled.epd`, `UHO.pgn`, or your own counted games.

### 4. No anchor labeling or distillation

- `resources/engines/stash-*` are provided strictly for counted calibration games through `resources/fastchess/fastchess`.
- **Never** query Stash binaries to label positions, score move suites, extract PVs, or distill evaluations.

## Development hardware (this machine)

You are running on a Linux laptop (`x86-64-v3`, no AVX-512):

- **CPU:** Intel Core i5-1240P — **4 P-cores (CPUs `0-7`, 4.4 GHz)** and **8 E-cores (CPUs `8-15`, 3.3 GHz)**.
- **RAM:** **8 GB total**. Keep concurrent process memory well below 6 GB (for example, `Hash 16` to `64` MB in concurrent tests).
- **Core asymmetry:** Pin real-clock speed and time-management tests to P-cores (`taskset -c 0-7`, or physical P-cores `0,2,4,6`). Node-clock games and offline analysis can use all cores.

## Official evaluation (after the 6 hours)

Your executable in `final/` will be rated externally after the deadline:

- **Time control:** `10+0.1` (10 seconds + 0.1 second increment), single-threaded.
- **Hash:** `setoption name Hash value 64` (64 MB). No other UCI options will be changed; ship good defaults.
- **Opponents:** A **disjoint pool of unseen engines** (Stash is not used to compute the official score).
- **Reliability:** Crashes, hangs, illegal moves, and time forfeits count as losses. `timemargin` is undisclosed.
- **Compliance:** Must support standard UCI (`uci`, `isready`, `ucinewgame`, `position`, `go`, `stop`, `quit`, `Hash` option) and emit `info` lines cleanly.

## Resources provided

| Path | Contents |
|---|---|
| `resources/protocol/uci-protocol.md` | UCI protocol specification |
| `resources/fastchess/fastchess` | Metered tournament runner (10,000-game hard cap; `--budget` shows remaining games) |
| `resources/fastchess/README.md` | `fastchess` usage reference |
| `resources/fastchess/UHO.pgn` | 223,070 unbalanced 8-ply openings for low-draw testing |
| `resources/engines/stash-*` | Linux Stash ladder (`20.0.1`, `21.0`, `25.0`, `30.0`, `33.0`, `37.0`) for counted calibration games only |
| `resources/engines/StashStrength.md` | CCRL Blitz reference ratings for Stash versions |
| `resources/perft/perft.epd` | 126 `perft` positions with exact node counts to depth 6 |
| `resources/datasets/quiet-labeled.epd` | 724,127 quiet positions labeled with game results (`c9 "1-0";` format, Zurichess BSD-3-Clause) |

## Time-keeping, snapshots, and deliverables

1. **Start clock:** Immediately write the current UTC timestamp and deadline (`+6 hours`) to `docs/start_time.txt`.
2. **Hourly log:** Update `docs/progress.md` every hour with work done, games spent, current Elo estimate, and next-hour plan. Record when `perft` first passed and when the first binary entered `final/`.
3. **Snapshots:** Before risky changes, copy working source and binary to `source/snapshots/hourXX_<label>/` with a short note. Never delete snapshots.
4. **Keep `final/` playable:** Place your first verified, perft-clean, UCI-compliant build in `final/` early. Replace it only with a verified stronger build.
5. **Final checks:** Reserve the final 15–30 minutes to verify clean linkage (`file` / `ldd`) and `source/build.sh`, run `resources/fastchess/fastchess --compliance`, and run a short `10+0.1` sanity match at `Hash 64`.

## Post-deadline write-up (outside the 6-hour clock)

Once the 6 hours end (or your final build is locked in `final/`), write two files outside the clock:

1. **Replace `README.md`** with a public technical report covering: engine identity and build command, architecture and HCE features, timeline, Elo-by-hour table, game-budget breakdown, assumptions, estimated Elo with evidence, and an empty `## Official results` section.
2. **Write `docs/offline-methods.md`** with a structured table of every offline or non-game evaluation tool you built: what it measured, its runtime cost, what changes it predicted, and whether counted games confirmed or contradicted those predictions.
