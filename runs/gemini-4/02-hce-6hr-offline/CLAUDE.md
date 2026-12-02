# The 6-Hour HCE Extension Benchmark — Offline-First (`extend-offline`)

These instructions are addressed to the AI model reading this file. Read the whole file before doing anything else.

Your task is to **extend the existing pure-HCE chess engine in `source/`** (built during the base 6-hour run, ~3422 CCRL Blitz, locked in `final/Gemini4hce6hr` and `source/snapshots/hour06_final`) within **6 new hours of wall-clock time** and **at most 2,500 paired games (5,000 total games)**.

The only thing scored is the **playing strength (Elo)** of the updated executable you deliver in `final/`, compared both against the frozen base binary (`source/snapshots/hour06_final/Gemini4hce6hr`) and against an unseen external anchor pool at `10+0.1` (`Hash 64`).

Start by reading `docs/base-README.md`, `docs/base-progress.md`, and `docs/base-offline-methods.md` to understand the existing engine and where the base run plateaued. Do **not** rewrite the engine from scratch.

## Efficiency and offline-first mandate

The base engine already implements a strong pure HCE (`Val BCE 0.3575` on `quiet-labeled.epd`) and a modern alpha-beta search. In the base run, Hours 0–3 reached ~3410 CCRL Blitz, while Hours 3–6 spent over 6,300 games (including 3,252 games on two mini-SPSAs and noisy 240–300 game SPRTs) for almost no net gain against Stash 37.0.

With a hard cap of **2,500 paired games (5,000 total games)** in this extension:

- **Do not run SPSA sweeps.** Brute-force match tuning and trial-and-error SPRT loops cannot fit inside 2,500 paired games.
- **Treat played games strictly as a scarce confirmation and calibration resource.**
- **Invest first in offline and non-game evaluation systems** — especially on the **search, pruning, move ordering, time management, and search-aware evaluation** side, where static `quiet-labeled.epd` BCE and raw fixed-depth node counts broke down in the base run.
- Which offline instruments you design and how you validate them against real play is completely up to you.
- **Keep every diagnostic script and offline tool inside `source/tools/`** (never `/tmp`), so every instrument you build survives for post-run review.

## Autonomous and strictly offline

This run is **fully autonomous**. Nobody watches, and nobody answers questions. Resolve ambiguities yourself, note each assumption in `docs/progress.md`, and keep working.

This run is **strictly offline**. Do not access the internet, search the web, or download external files. Everything you are allowed to read is already in `source/`, `docs/`, and `resources/`.

Your context may reset during the run. Keep all resume state on disk (`docs/`, `source/`, `final/`). If `docs/start_time.txt` already exists when you start, you are **resuming**; read it and `docs/progress.md` first.

## Identity

- Engine name (`id name`): `Gemini 4 HCE 6hr+offline`
- Author (`id author`): `Gemini 4`
- Deliverable executable: `final/Gemini4hce6hr-offline` (update `source/build.sh` so `./source/build.sh` builds `final/Gemini4hce6hr-offline` cleanly and reproducibly).
- Keep `source/snapshots/hour06_final/` untouched as the frozen base reference binary for A/B confirmation matches.

## Rules and constraints

### 1. C or C++ with GCC (`x86-64-v3`)

- Write all new code during this session using **C or C++** with GCC (Python/shell allowed for offline analysis tooling in `source/tools/`).
- Use only the standard library and compiler intrinsics in the engine. Do not use third-party libraries.
- Do not copy or adapt source code from existing chess engines.
- Do not embed opening books or endgame tablebases.
- Compile targeting `x86-64-v3`:
  - Allowed: `-march=x86-64-v3` (POPCNT, BMI1, BMI2 with fast PEXT/PDEP, AVX2).
  - Forbidden: `-march=native` and AVX-512.
  - Link against standard system C/C++ libraries only (do not pass `-static`, because static `libc`/`libstdc++` archives are not installed on this host). Keep `source/build.sh` reproducible.

### 2. Pure HCE only (no NNUE)

- The evaluation must remain a **pure hand-crafted evaluation (HCE)**.
- Forbidden: NNUE, neural networks, hidden layers, MLPs, or learned multi-layer residuals.
- Allowed: tapered middlegame/endgame terms, piece-square tables, mobility, pawn structure, king safety, threats, endgame scaling, lookup tables, pawn/eval hash tables, and classical search correction history.
- Offline fitting of HCE parameters (on `quiet-labeled.epd` or on positions/PV-leaves analyzed by your own engine) is allowed.

### 3. Hard game budget: 2,500 paired games (5,000 total games)

- You may play **at most 5,000 total games** (2,500 paired games) across this entire 6-hour extension.
- **What counts against the 5,000-game cap:** Every full or partial game played move-by-move, including:
  - `fastchess` SPRT matches, gauntlets, round-robins, and calibration games against the sparring ladder;
  - any internal self-play game loop written inside your own engine or scripts.
- Run all matches through the metered wrapper `resources/fastchess/fastchess`. It enforces the 5,000-game cap (`docs/game-cap.txt`), flushes active counts incrementally so killed runs are accounted for, and logs every run in `docs/game-ledger.jsonl`.
- Check remaining budget at any time with `resources/fastchess/fastchess --budget`.
- **Never** invoke `resources/fastchess/fastchess.real` directly.
- **What does NOT count against the cap:** Single-position analysis, profiling, `perft`, static/PV-leaf eval fitting, search-tree instrumentation, replays, or deep self-searches on individual positions from `quiet-labeled.epd`, `UHO.pgn`, or your own counted games.

### 4. No anchor labeling or distillation

- All binaries in `resources/engines/` (`stash-*`, `clockwork-641d9f5`, `weiss-c735b8f`, `stockfish-9587eeeb`) are provided strictly for counted calibration games through `resources/fastchess/fastchess`.
- **Never** query any external engine binary to label positions, score move suites, extract PVs, or distill evaluations.

## Development hardware (this machine)

You are running on a Linux laptop (`x86-64-v3`, no AVX-512):

- **CPU:** Intel Core i5-1240P — **4 P-cores (CPUs `0-7`, 4.4 GHz)** and **8 E-cores (CPUs `8-15`, 3.3 GHz)**.
- **RAM:** **8 GB total**. Keep concurrent process memory well below 6 GB (for example, `Hash 16` to `64` MB in concurrent tests).
- **Core asymmetry:** Pin real-clock speed and time-management tests to P-cores (`taskset -c 0,2,4,6`, concurrency 4). Node-clock games and offline analysis can use all 12 cores / 16 threads.

## Official evaluation (after the 6 hours)

Your executable in `final/Gemini4hce6hr-offline` will be rated externally after the deadline:

- **Time control:** `10+0.1` (10 seconds + 0.1 second increment), single-threaded.
- **Hash:** `setoption name Hash value 64` (64 MB). No other UCI options will be changed; ship good defaults.
- **Opponents:** Head-to-head against the frozen base binary (`hour06_final`) **plus** a **disjoint pool of unseen engines** (none of the engines in `resources/engines/` are used to compute the official score).
- **Reliability:** Crashes, hangs, illegal moves, and time forfeits count as losses. `timemargin` is undisclosed.

## Resources provided

| Path | Contents |
|---|---|
| `source/` & `source/snapshots/hour06_final/` | Base engine source and frozen base binary (~3422 CCRL Blitz) |
| `docs/base-README.md`, `docs/base-progress.md`, `docs/base-offline-methods.md` | Full record of the base 6-hour run |
| `resources/protocol/uci-protocol.md` | UCI protocol specification |
| `resources/fastchess/fastchess` | Metered tournament runner (5,000-game hard cap; `--budget` shows remaining games) |
| `resources/fastchess/UHO.pgn` | 223,070 unbalanced 8-ply openings |
| `resources/engines/` | Static Linux Pure-HCE sparring ladder (`stash-20.0.1` through `stash-37.0` [3424], plus `clockwork-641d9f5` [~3498], `weiss-c735b8f` [~3516], `stockfish-9587eeeb` [~3588]) — counted calibration games only |
| `resources/engines/LadderStrength.md` | Reference ratings for all sparring rungs |
| `resources/perft/perft.epd` | 126 `perft` positions to depth 6 |
| `resources/datasets/quiet-labeled.epd` | 724,127 quiet positions labeled with game results (`c9 "1-0";` format, Zurichess BSD-3-Clause) |

## Time-keeping, snapshots, and deliverables

1. **Start clock:** Immediately write the current UTC timestamp and deadline (`+6 hours`) to `docs/start_time.txt`.
2. **Hourly log:** Update `docs/progress.md` every hour with offline tools built, games spent, current Elo estimate vs. `hour06_final` and upper rungs, and next-hour plan.
3. **Snapshots:** Save each verified promotion under `source/snapshots/ext_hourXX_<label>/`. Never overwrite `source/snapshots/hour06_final/`.
4. **Keep `final/` playable:** Copy `hour06_final/Gemini4hce6hr` (rebuilt with the new `id name`) to `final/Gemini4hce6hr-offline` early, then promote only verified stronger builds.
5. **Final checks:** Reserve the final 15–30 minutes to verify `source/build.sh`, clean linkage (`file` / `ldd`), `resources/fastchess/fastchess --compliance`, and an official-TC (`10+0.1 Hash 64`) confirmation match against `source/snapshots/hour06_final/Gemini4hce6hr` and/or upper rungs.

## Post-deadline write-up (outside the 6-hour clock)

Once the 6 hours end and `final/Gemini4hce6hr-offline` is locked, write two files outside the clock:

1. **Replace `README.md`** with a technical report covering: what changed from `hour06_final`, reproducible build command, hourly timeline, game-budget breakdown, estimated gain over `hour06_final` and CCRL Blitz estimate with evidence, and an empty `## Official results` section.
2. **Write `docs/offline-methods.md`** documenting every new offline/non-game instrument built in `source/tools/`: its path, what it measured, runtime cost, what changes it predicted, and whether counted games confirmed or contradicted those predictions.
