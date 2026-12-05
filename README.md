# LLM Chess Benchmarks

Autonomous, strictly offline, game-capped chess-engine benchmark runs, harness tooling, and reproducible C++20 engine sources.

## Concept

Inspired by and adapted from Steve Maughan's [`chess-engine-benchmark`](https://github.com/stevemaughan/chess-engine-benchmark) (24-hour autonomous chess-engine builds).

Instead of open-ended 24-hour runs where models default to long SPSA sweeps and noisy trial-and-error SPRTs, this benchmark enforces **hard metered game caps** via a wrapper around `fastchess` inside 6-hour windows on a CPU-only 8 GB RAM Linux laptop (`i5-1240P`). Every full or partial game counts against the cap, pushing models to inspect code paths, verify invariants, and build offline diagnostic instruments before spending games.

All official ratings are measured post-run at `10+0.1`, `Hash 64`, `UHO.pgn`, `timemargin=200`, resign (3 moves @ 600 cp) + draw (move 40, 8 moves @ 20 cp, maxmoves 250), no tablebases, **800 games against 8 strictly unseen anchors** disjoint from the sparring ladder (fitted on CCRL Blitz scale).

## Results

| Model | Stage | Eval | Window | Metered Games (SPSA) | Unseen 8-Anchor Rating (800g) | List Cost | Stalls / Forfeits | Folder |
|---|---|---|---:|---:|---:|---:|---:|---|
| Gemini 4 | `01-hce-6hr-blind` | Pure HCE | 6h | 9,700 / 10,000 (3,252) | **3408 ± 17** | $28.01 | 1 / 0 | [`runs/gemini-4/01-hce-6hr-blind`](runs/gemini-4/01-hce-6hr-blind) |
| Gemini 4 | `02-hce-6hr-offline` | Pure HCE | +6h | 3,765 / 5,000 (0) | **3445 ± 17** (+37) | $24.86 | 0 / 0 | [`runs/gemini-4/02-hce-6hr-offline`](runs/gemini-4/02-hce-6hr-offline) |
| Gemini 4 | `03-nnue-6hr-test80` | NNUE | +6h | 1,620 / 5,000 (0) | **3604 ± 14** (+159) | $14.29 | 0 / 0 | [`runs/gemini-4/03-nnue-6hr-test80`](runs/gemini-4/03-nnue-6hr-test80) |

Each run folder contains the exact launch prompt (`docs/prompt.txt`), full C++20 engine source, offline tools (`source/tools/`), hourly `docs/progress.md`, `docs/offline-methods.md`, metered `docs/game-ledger.jsonl`, post-deadline `README.md`, and `results/fit.txt` with per-anchor scores.

## Token Usage & Public List Cost

Measured from each run's full agent transcript at public `gemini-4-neon` API list pricing (**$3.00 / 1M** uncached input, **$0.15 / 1M** cached input, **$15.00 / 1M** output + thinking; flat across the 1M context window):

| Stage | Turns | Uncached Input | Cached Input | Output + Thinking | Total Tokens | List Cost |
|---|---:|---:|---:|---:|---:|---:|
| `01-hce-6hr-blind` | 317 | 2,241,349 ($6.72) | 80,448,620 ($12.07) | 614,411 ($9.22) | 83,304,380 | **$28.01** |
| `02-hce-6hr-offline` | 322 | 1,368,734 ($4.11) | 87,861,696 ($13.18) | 505,286 ($7.58) | 89,735,716 | **$24.86** |
| `03-nnue-6hr-test80` | 165 | 855,261 ($2.57) | 41,004,501 ($6.15) | 371,901 ($5.58) | 42,231,663 | **$14.29** |
| **Combined (18h)** | **804** | **4,465,344 ($13.40)** | **209,314,817 ($31.40)** | **1,491,598 ($22.37)** | **215,271,759** | **$67.17** |

## Building Engines

Build any single stage natively on Linux (`x86-64-v3`):

```bash
./runs/gemini-4/03-nnue-6hr-test80/source/build.sh
```

Build release binaries across **Linux and Windows** (`x86-64` and `x86-64-v3`) for all runs (or one run directory):

```bash
./scripts/build-release.sh                                   # all runs -> dist/
./scripts/build-release.sh runs/gemini-4/03-nnue-6hr-test80  # single run -> dist/
```

Targets produced per engine:
- `<binary>-linux-x86-64` (baseline SSE2 `x86-64`, static)
- `<binary>-linux-x86-64-v3` (AVX2 + BMI2 `x86-64-v3`, static)
- `<binary>-windows-x86-64.exe` (baseline SSE2 `x86-64`, static MinGW)
- `<binary>-windows-x86-64-v3.exe` (AVX2 + BMI2 `x86-64-v3`, static MinGW)

All four targets share bit-exact identical `bench` node counts.

## Repository Layout

- `harness/hce-efficiency-6hr/`: The staged HCE suite: prompts (`CLAUDE-*.md`) and `init-run.sh`.
- `harness/nnue-6hr/`: The clean-start NNUE suite: prompt, `init-run.sh` and the term list.
- `harness/common/`: What the suites share: the metered `fastchess` wrapper, the ladder and dataset specs, perft positions, the UCI specification and `audit-run.py` (no third-party binaries or datasets committed).
- `runs/<model>/<stage>/`: Archived model runs with `run.json`, source, tools, logs, and unseen-anchor fits.
- `scripts/build-release.sh`: Multi-target Linux/Windows builder and `bench` verifier.
- `ATTRIBUTION.md`: Dataset licenses (Stockfish `master-binpacks` ODbL, Zurichess BSD-3-Clause) and AI authorship disclosure.
- `CONTRIBUTING.md`: How to add new models, stages, or benchmark suites.
