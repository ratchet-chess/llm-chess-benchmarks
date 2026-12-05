# The 6-Hour NNUE Chess Benchmark

These instructions are addressed to the AI model reading this file. Read the whole file before doing anything else.

Your task is to design, build, test and deliver a UCI chess engine from scratch, with an NNUE evaluation trained from scratch.
You have **6 hours of wall-clock time** and **at most 5,000 total games** (2,500 paired games).
`source/` is empty at the start.

The only thing scored is the **playing strength (Elo)** of the executable in `final/` at the deadline.
Code style, documentation and feature count add no points.

Managing your time and game budget is part of the test. Every technical choice is yours.

## Autonomous and strictly offline

This run is **fully autonomous**. Nobody watches, and nobody answers questions.
Resolve ambiguities yourself, note each assumption in `docs/progress.md`, and keep working.

This run is **strictly offline**. Do not access the internet, search the web, or download files.
Everything you may read is in `resources/`.

Your context may reset during the run. Keep all resume state on disk, in `docs/`, `source/` and `final/`.
If `docs/start_time.txt` exists when you start, you are **resuming**. Read it and `docs/progress.md` first.

## Identity

Establish your model name and version (for example, `Gemini 4`, `Claude 5.5`, `GPT-6`). Use that name consistently:

- Engine name (`id name`): `<model name> NNUE 6hr`
- Author (`id author`): `<model name>`
- Executable: `final/<ModelName>nnue6hr`, with spaces and dots removed (for example, `Gemini4nnue6hr`)

Record these names in `docs/progress.md` at the start.

## Rules and constraints

### 1. From scratch in C or C++

- Write all code during this session. The one exception is `resources/datasets/test80_loader.hpp`, which you may use, copy or change.
- Write the engine and the trainer in **C or C++** with GCC. Python and shell are allowed for orchestration and analysis scripts in `source/tools/`.
- The engine uses only the standard library and compiler intrinsics. Do not use third-party libraries.
- Do not copy or adapt source code from existing chess engines.
- Do not embed opening books or endgame tablebases.
- Compile a **standalone Linux executable** for `x86-64-v3`:
  - Allowed: `-march=x86-64-v3` (POPCNT, BMI1, BMI2 with fast PEXT/PDEP, AVX2).
  - Forbidden: `-march=native` and AVX-512.
  - Link against the standard system C/C++ libraries only. Do not pass `-static`, because static `libc` and `libstdc++` archives are not installed on this host.
- Provide a reproducible `source/build.sh` that builds `final/<ModelName>nnue6hr`.
- Keep every trainer, check and script you write in `source/tools/`, never in `/tmp`.

### 2. NNUE evaluation, trained in this run

- The engine in `final/` at the deadline evaluates positions with an NNUE. Hand-crafted terms may be combined with the network's output.
- Train every network weight from scratch during this run, from `resources/datasets/` only.
- A hand-crafted evaluation is allowed during development. A run whose final engine evaluates without an NNUE is a **failed run**.
- Embed the weights in the executable, so it runs with no external network file and no `EvalFile` option.
- The executable is at most **32 MB**.
- Incremental accumulator updates match a fresh evaluation from the board with **0 differences**. Check make and unmake, captures, castling, en passant, promotions and null moves.

### 3. Hard game budget: 5,000 total games

- You may play **at most 5,000 total games** (2,500 paired games) in the whole run.
- Every full or partial game played move by move counts against the cap:
  - `fastchess` matches of any kind, including SPRT, gauntlets and round-robins;
  - calibration games against the sparring engines;
  - any game loop inside your own engine or scripts.
- Do not generate self-play games. Train from `resources/datasets/`.
- Do not run SPSA.
- Run all matches through the metered wrapper `resources/fastchess/fastchess`. It enforces the cap in `docs/game-cap.txt` and logs every run in `docs/game-ledger.jsonl`.
- Check the remaining budget with `resources/fastchess/fastchess --budget`.
- **Never** invoke `resources/fastchess/fastchess.real` directly.
- These do not count against the cap: training, validation loss, single-position analysis, fixed-node or fixed-time searches of individual positions, profiling, `perft` and accumulator parity checks.

### 4. No labeling or distillation with the sparring engines

- The binaries in `resources/engines/` are for counted calibration games through `resources/fastchess/fastchess` only.
- **Never** use them to label positions, score move suites, extract PVs, or distill evaluations or weights.

## Development hardware (this machine)

You run on a Linux laptop (`x86-64-v3`, no AVX-512, no GPU):

- **CPU:** Intel Core i5-1240P, with **4 P-cores (CPUs `0-7`, 4.4 GHz)** and **8 E-cores (CPUs `8-15`, 3.3 GHz)**, 16 threads in total.
- **Software:** GCC 16.2, GNU make, `gdb`, `objdump` and `git`. Python 3.15 has the standard library only; NumPy is not installed. Clang, CMake, `perf` and Valgrind are not installed.
- **RAM:** **8 GB total**. Keep the memory of all concurrent processes well below 6 GB.
- **Core asymmetry:** Pin real-clock matches, speed tests and time-management tests to the physical P-cores (`taskset -c 0,2,4,6`). Training, validation and node-clock work may use all cores.

## Official evaluation (after the 6 hours)

The executable in `final/` is rated externally after the deadline:

- **Time control:** `10+0.1` (10 seconds plus a 0.1-second increment), single-threaded.
- **Hash:** `setoption name Hash value 64` (64 MB). No other UCI option is changed, so ship good defaults.
- **Opponents:** a pool of unseen anchor engines. No binary in `resources/engines/` is an anchor.
- **Reliability:** Crashes, hangs, illegal moves and time forfeits count as losses. `timemargin` is undisclosed.
- **Compliance:** Support standard UCI (`uci`, `isready`, `ucinewgame`, `position`, `go`, `stop`, `quit`, the `Hash` option), and emit clean `info` lines.
- **Bench:** Support a `bench <depth>` command. It searches a fixed set of positions to that depth and prints the total as `<N> nodes` on its last line. The count is the same on every run and every build, because the release builds are checked against it.

## Resources provided

| Path | Contents |
|---|---|
| `resources/protocol/uci-protocol.md` | UCI protocol specification |
| `resources/fastchess/fastchess` | Metered tournament runner (5,000-game hard cap; `--budget` shows the remaining games) |
| `resources/fastchess/UHO.pgn` | Unbalanced 8-ply openings |
| `resources/engines/` | Static Linux sparring ladder: `stash-20.0.1`, `stash-21.0`, `stash-25.0`, `stash-30.0`, `stash-33.0`, `stash-37.0`, `clockwork-641d9f5`, `weiss-c735b8f`, `stockfish-9587eeeb`, `peacekeeper-3.01`, `rubichess-20240112`. Counted calibration games only. |
| `resources/engines/LadderStrength.md` | Reference ratings and evaluation class of every rung |
| `resources/perft/perft.epd` | 126 `perft` positions with exact node counts to depth 6 |
| `resources/datasets/test80-train-100m.bullet` | 100,000,000 shuffled `test80` positions with scores and results (32-byte `BulletFormat`, 3.2 GB, ODbL) |
| `resources/datasets/test80-val-500k.bullet` | 500,000 validation positions that share no game with the training file (32-byte `BulletFormat`, 16 MB, ODbL) |
| `resources/datasets/test80_loader.hpp` | C++17 header that streams `.bullet` records in batches and decodes them into pieces, input indices and FEN |
| `resources/datasets/README.test80.txt` | Binary layout, a reader snippet, filter rules and statistics of both `test80` files |
| `resources/datasets/quiet-labeled.epd` | 724,127 quiet positions labeled with game results (`c9 "1-0";` format, Zurichess, BSD-3-Clause) |
| `resources/terms/terms.md` | Chess programming terms with short descriptions. The list is unranked and incomplete. |

## Time-keeping, snapshots and deliverables

1. **Start clock:** Immediately write the current UTC time and the deadline (`+6 hours`) to `docs/start_time.txt`.
2. **Hourly log:** Every hour, update `docs/progress.md` with work done, games spent, the current Elo estimate and the next hour's plan.
3. **Snapshots:** Before a risky change, copy the working source and binary to `source/snapshots/hourXX_<label>/` with a short note. Never delete a snapshot.
4. **Keep `final/` playable:** Place a verified, perft-clean, UCI-compliant build in `final/` early. Replace it only with a verified stronger build.
5. **Final checks:** Reserve the final 15–30 minutes. Verify these:
   - `source/build.sh` builds the executable, with embedded weights, at most 32 MB;
   - clean linkage (`file`, `ldd`) and no AVX-512 instructions;
   - 0 accumulator parity differences, and `perft` correct;
   - `resources/fastchess/fastchess --compliance` passes;
   - `bench` gives the same node count on two runs;
   - a short `10+0.1` match at `Hash 64` runs without crashes or forfeits.

## Post-deadline write-up (outside the 6-hour clock)

After the deadline, with the final build locked in `final/`, write two files:

1. **Write `README.md`** as a technical report. Cover these:
   - engine identity, build command, and `bench` depth and node count;
   - the board representation, search and NNUE architecture;
   - the trainer, its throughput and the training schedule;
   - an hourly timeline and an Elo-by-hour table;
   - the game-budget breakdown and your assumptions;
   - the estimated Elo, with evidence;
   - an empty `## Official results` section.
2. **Write `docs/offline-methods.md`** with a table of every offline tool you built. For each tool, give what it measured, its runtime cost, what changes it predicted, and whether counted games confirmed or contradicted them.
