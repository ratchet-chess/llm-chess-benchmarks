# Gemini 4 HCE 6hr

A pure hand-crafted-evaluation (HCE) UCI chess engine written completely from scratch in C++20 during a strictly offline, autonomous 6-hour run under a 5,000 paired-game (10,000 total-game) budget.

## Engine Identity & Reproducible Build

| Field | Value |
|---|---|
| **Model** | `Gemini 4` |
| **UCI `id name`** | `Gemini 4 HCE 6hr` |
| **UCI `id author`** | `Gemini 4` |
| **Executable** | `final/Gemini4hce6hr` (`144,712` bytes, locked `2026-11-29T09:17:45Z`) |
| **SHA-256** | `3e179581dddf485e16994e0b105eb708d1ef8021025f0e56b0d3c057e8b074d1` |
| **Run Window (UTC)** | `2026-11-29T03:46:25Z` – `2026-11-29T09:46:25Z` |
| **Default UCI Options** | `Hash = 64` MB (`1..1024`), `Threads = 1` |
| **Target ISA & Linkage** | `-march=x86-64-v3` (POPCNT, BMI1, BMI2 PEXT/PDEP, AVX2; **0** AVX-512 instructions), dynamically linked against standard system `libstdc++`, `libm`, `libgcc_s`, `libc` only |

### Build Command

```bash
./source/build.sh
```

Which invokes:

```bash
g++ -std=c++20 -O2 -march=x86-64-v3 -flto=auto -falign-functions=32 -falign-loops=32 \
    -fno-exceptions -fno-rtti -Wall -Wextra \
    source/attacks.cpp source/zobrist.cpp source/position.cpp source/movegen.cpp \
    source/eval.cpp source/search.cpp source/uci.cpp source/main.cpp \
    -pthread -o final/Gemini4hce6hr
```

> **Compiler tuning note:** On GCC 16.2 / Intel Alder Lake (`i5-1240P`), `-O3 -flto` PGO bloated `.text` from ~107 KB to ~168 KB and thrashed the L1i / µop cache, running **7–9% slower** than compact `-O2 -flto=auto -falign-functions=32 -falign-loops=32`.

### Verification Summary (Final Locked Binary)

- **Perft (`resources/perft/perft.epd` D5):** `126/126` passed (`0` failed), `382,938,880` nodes in `1.75s` (`219.1 MNPS`).
- **UCI Compliance (`resources/fastchess/fastchess --compliance`):** `40/40` passed.
- **ISA Check (`objdump -d`):** `0` AVX-512 (`zmm`/`kmov`/`evex`) instructions.
- **Single-Core Benchmark (`bench 14` on P-core 0):** `2,266,343` nodes @ `2.18 MNPS` (`1.04s`).
- **Reliability:** `0` crashes, `0` hangs, `0` illegal moves, and `0` time forfeits across all `180` official-TC `10+0.1 Hash 64` games vs Stash 37.0 and `300` un-adjudicated `4+0.04` games.

---

## Architecture & Pure-HCE Evaluation

The engine (~5,200 lines of hand-written C++20 plus Texel-generated `source/eval_params.h`) uses no neural networks, hidden layers, MLPs, opening books, or endgame tablebases.

### Board Representation & Move Generation
- **Bitboards + BMI2 PEXT (`attacks.h/.cpp`):** Hardware `_pext_u64` lookup tables for rook and bishop attacks plus precomputed `ROOK_RAYS`, `BISHOP_RAYS`, `BETWEEN_BB`, and `LINE_BB` masks to eliminate redundant PEXT calls in check/pin detection and evaluation.
- **Incremental State (`position.h/.cpp`):** Copy-make `StateInfo` stack maintaining full Zobrist `hash`, `pawnHash`, `nonPawnHash[2]`, `minorHash`, `majorHash`, incremental `phase`, incremental global `psqt` (for lazy eval), `checkers`, `blockersForKing[2]`, `pinners[2]`, and zero-PEXT threat/check queries (`givesCheck`, `updateThreats`).
- **Staged Move Picker (`movegen.h/.cpp`, `search.cpp`):** TT move -> capture generation + SEE split (good captures vs bad captures) -> killers & countermove -> quiet generation with `skipQuiets` early exit -> bad captures.

### Search (`search.h`, `search.cpp`, `search_params.h`, `tt.h`)
- **Transposition Table (`tt.h`):** 4-entry 32-byte-aligned clusters, 2 MB `posix_memalign` + `madvise(MADV_HUGEPAGE)` for 100% TLB coverage at `Hash 64`, bottom-16-bit `key16` verification (avoiding upper-bit overlap with `mulhi64` bucket indexing), age + depth + Exact/PV replacement preference, and early `keyAfter` prefetching.
- **Core Alpha-Beta Framework:** Iterative deepening with progressive aspiration windows, Principal Variation Search (PVS), quiescence search with SEE pruning, delta pruning, and lazy eval cutoffs, plus root 2-fold repetition handling (`historyPly - i <= ply`).
- **7-Table Classical Correction History:** Normalized static-eval correction across pawn, White/Black non-pawn, minor-piece, major-piece, 1-ply continuation, and 2-ply continuation hash tables (`SPSA`-tuned weights).
- **Pruning & Extensions:**
  - Reverse Futility Pruning (fail-soft dampened `(eval + beta) / 2` with improving & opponent-worsening modifiers) + depth `<= 5` lazy RFP.
  - Razoring, Null-Move Pruning with `mateThreat` detection and depth `>= 14` verification search.
  - ProbCut (SEE-filtered captures at `depth >= 5`).
  - Singular Extensions, Double-Singular Extensions, Multi-Cut, Check Extensions, and 7th-rank pawn push extensions.
  - Futility Pruning, History-Leaf Pruning, Quiet & Capture SEE Pruning, and Capture Futility Pruning at LMR depth.
  - 1024-scaled fractional Late Move Reductions (log-log base table adjusted for PV/cutNode, improving, TT-capture, quiet/capture history, and hindsight reduction adjustment from `(ss-1)->reduction`), with deeper/shallower LMR re-searches.
- **Move Ordering Histories:** 4-entry threat-indexed butterfly history (`mainHist[2][64][64][4]`), 6-ply continuation history (`1, 2, 3, 4, 5, 6`), pawn-structure history, capture history (`[piece][to][captured]`), killers, countermoves, TT quiet cutoff bonus, fail-low prior-move bonus, and asymmetric bonus/malus gravity updates.
- **Time Management (`TM2`):** Tuned specifically for 100:1 sudden-death + increment (`10+0.1`) with smooth moves-to-go horizon (`34 -> 20`) + middlegame peak focus, node-fraction TM (`(1.50 - bestMoveNodeFrac) * 1.25`), 8-step best-move stability scaling (`1.30..0.78`), falling-eval scaling against both EMA `avgScore` and cross-move `prevMoveScore`, and conservative `MOVE_OVERHEAD_MS = 25` to prevent time forfeits under any `timemargin`.

### Pure Hand-Crafted Evaluation (`eval_weights.h`, `eval_core.h`, `eval_params.h`)
- **Templated Dual-Mode Core (`EvalCore::evaluateImpl<Trace>`):** Single source of truth shared between compile-time `ConstWeights` search evaluation and sparse feature extraction for Texel tuning, guaranteeing exact train/inference parity.
- **Parameters:** `5,333` tapered `(MG, EG)` linear parameters + `33` non-linear quadratic King Safety weights + `4` Complexity weights — **0** extreme linear weights (`|w| > 250` excluding material).
- **Caching & Lazy Eval:**
  - 32-byte `PawnKingHash` (32,768 entries) caching pawn structure, king shelter/storm, king-bucketed pawn PSQT, and candidate passers.
  - `EvalCache` (65,536 entries) caching full static eval.
  - Incremental `Position::psqt` lazy exit in QSearch (`460 cp` margin) and depth `<= 5` RFP (`480 + rfpMult*d`), strictly guarded by `phase >= 4 && halfmove <= 20 && moreThanOne(strongPawns)` so endgame scaling is never bypassed.
- **Feature Families:**
  - **Material & Imbalances:** Piece values, bishop pair (+ vs no opponent bishop, + open center), knight/rook pairs, queen+knight / queen+bishop / rook+minor synergies, pawns-vs-knights/rooks scaling, closed-center minor adjustments, queen-vs-no-queen, B-vs-N flank balance.
  - **Piece-Square Tables:** Global PSQT plus **6-bucket mirrored Own-King and Enemy-King PSQT** (6 vs 4 vs 8 validated offline), pre-folded into `FOLDED_OKB`/`FOLDED_EKB` lookup tables at startup.
  - **Pawn Structure:** Isolated, doubled, backward, phalanx, connected (rank-indexed), supported, blocked, mobile pawns, center pawn duo, queenside/kingside pawn majorities, pawn span, tension & rams, center pawn control.
  - **Passed Pawns:** Rank-indexed base/safe/free/supported/connected/protected/unstoppable (`phase == 0`), friendly/enemy king distance, enemy-controlled path squares, blockaded passers (by king/minor/rook), rook behind passer, outside passer, RvR & pawn-endgame passer bonuses.
  - **Pieces & Mobility:** Safe and forward mobility tables for N/B/R/Q, knight/bishop outposts (defended/center), bad bishop (same-color/blocked-center pawns), bishop long diagonal, minor behind pawn, king tropism & N/B king protectors, undefended minors/rooks, rook on open/semi-open/king-adjacent/queen files, doubled rooks on open file, connected rooks, rook on 6th/7th, trapped rook, queen infiltration, pinned pieces, space.
  - **Threats:** Pawn/minor/rook/king threats by target type, pawn push threats, pawn forks, safe pawn threats, hanging & multi-hanging pieces, STM hanging/pawn threats, overloaded defenders.
  - **Quadratic King Safety:** Attack units & attacker counts, safe checks (N/B/R/Q) & contact queen check (strict `& safe` PEXT guard), weak king squares, no-queen reducer, open king file, missing shelter, close pawn storm, N/B/R/Q king-zone defenders, pinned defenders, king-ring pawns, open-ray B/R/Q x-rays, slider pins, flank attack/defense, opposite-side castling, attacker-count multiplier — squared `(danger^2)/4096` in MG and linear `danger/16` in EG.
  - **Complexity, Mop-Up & Data-Driven Endgame Scaling:** Complexity adjustment on EG, mop-up term for lone-king endgames, OCB scaling, wrong-colored bishop + rook-pawn detection, KBP/KNP/KRN/KRB theoretical draw scales (`strongPawns == 0 && sNpm - wNpm <= 350`, plus scaling full `eval` when `scale <= 32` to eliminate MG leakage in pawnless theoretical draws), `MvM` 1-pawn, `1p` exchange-up, `RvR` equal-pawns, and `QvQ` scaling.
- **Offline Texel Tuning (`source/tools/texel_tuner.cpp`):** 16-thread analytical Adam optimizer directly differentiating through quadratic King Safety and Complexity over `resources/datasets/quiet-labeled.epd` (724,127 positions, 90/10 held-out validation split before final `--full` 800-epoch refit; held-out `Val BCE` reduced from `0.3910` -> `0.357512`). Learned Texel tempo `S(44, 46)` was replaced by game-validated search tempo `S(22, 16)`.

---

## Development Timeline

| Time (UTC) | Milestone / Experiment | Result & Decision |
|---|---|---|
| **03:46 – 03:56** | Built C++20 bitboard engine from scratch; fixed Kiwipete pin bug & EP-in-check legality -> **Perft D5 `126/126`** (`03:52Z`), **Compliance `40/40`**, first binary in `final/` (`03:56Z`). | Baseline established (`hour00_v1_baseline`). |
| **03:56 – 04:08** | Stash 25 match exposed TT `key16` top-bit collision (`0-100-0`). Fixed `key16 = uint16_t(key)` (`bench 12` nodes `-8.8x`) -> beat Stash 25 [2937] **`+275.5 ± 71.4 Elo`** (`74W-8L-18D`). | Promoted (`hour00_v1_ttfix`, ~3212). |
| **04:08 – 04:46** | Built analytical Adam `texel_tuner`, `eval_speed`, `search_bench`. **HCE v2** (`Val BCE 0.3910 -> 0.3655`): **`+163.9 ± 57.3 Elo`** vs v1; **`-4.3 ± 68.4 Elo`** vs Stash 33 [3286]. **HCE v3** (4-bucket king PSQT, synergies, quadratic KS; `Val BCE 0.3614`): **`+14.8 ± 23.4 Elo`** (400g). | Promoted (`hour00_v2_hce_texel`, `hour01_v3_hce_kingbucket`, ~3300). |
| **04:46 – 05:20** | **Search B1** (5-table CorrHist, staged MovePicker, 4-ply ContHist, PawnHist): **`+69.45 ± 28.50 Elo`** (295g, H1 accepted). **Search B2** (ProbCut, NMP verif, 1024-scaled LMR + deeper/shallower, threat ordering): **`+33.11 ± 22.22 Elo`** (400g, 99.84% LOS). NPS pass (`sB2_opt`, `-23%` bench time). Calibration vs Stash 37.0 [3424]: **`-84.1 ± 54.6 Elo`**. | Promoted (`hour01_sB1_corr_staged`, `hour01_sB2_probcut_lmr`, `hour01_sB2_opt`, ~3340). |
| **05:20 – 05:46** | Rejected unconstrained quadratic material `HCE v4` (`Val BCE 0.3590`, but `Q*Q=-250` lost `-17 Elo`, cancelled at 197g). Verified search tempo `S(20,14)` vs learned `S(44,43)` (`+8.7 Elo`, 240g). **Clean HCE v4c** (`Val BCE 0.36064`, `TEMPO = S(22,16)`): **`+8.1 ± 26.2 Elo`** (300g). | Promoted (`hour02_v4c_hce_tempo`, ~3350). |
| **05:46 – 06:46** | Rejected over-reduced `sB3` (`-9.3 Elo`, 300g) and QSearch Big Delta `1150` (`-27.6 Elo`, 240g). Isolated **Search B3c** (7-table CorrHist, 6-ply ContHist, TT Exact/PV): **`+14.5 ± 29.2 Elo`** (240g). Bit-exact NPS + GCC 16 `-O2 -flto` + `MADV_HUGEPAGE` pass: **`+9.0%` NPS** (0 games). Built `eval_diag` + `scale_opt` -> **HCE v5** (6 king buckets, pawnless draw scales, 19 features, `Val BCE 0.35908`): **`+38.37 ± 26.22 Elo`** (300g, 99.81% LOS). | Promoted (`hour02_sB3c_7corr`, `hour02_sB3c_opt2`, `hour03_hce_v5`, ~3410). |
| **06:46 – 07:46** | **Search B4a** (`cutNode` fix, dampened RFP, NMP `mateThreat`, hindsight LMR, 2-fold fix): **`+8.69 Elo`** (240g). **Search B4b** (4-entry threat butterfly history, capture FP): **`+5.79 Elo`** (240g). **SPSA Pass 1** (27 params, 1,800g) confirmed **`+12.75 ± 25.38 Elo`** (300g). Calibrated vs Stash 37.0 @ `5+0.05 Hash 64`: **`-10.43 ± 46.92 Elo`** (+74 Elo vs Hour 2!). **TM2** confirmed **`+19.71 ± 21.28 Elo`** (300g, 96.58% LOS). **HCE v6** (`Val BCE 0.35790`): **`+10.43 ± 26.98 Elo`** (300g). | Promoted (`hour03_sB4a`, `hour03_sB4b`, `hour04_spsa1`, `hour04_tm2`, `hour04_hce_v6`, ~3445). |
| **07:46 – 08:55** | Measured PSQT-vs-HCE error (`lazy_diag`) -> **Incremental `psqt` + QSearch/RFP Lazy Eval (`lazy2`)**: **`+15.06 ± 24.52 Elo`** (300g, 88.6% LOS). Rejected `sB5` extra LMR + root hist halving (`-18.8 Elo`, 240g). **SPSA Pass 2** (29 params, 1,440g, `bench 14` nodes `-22.9%`) confirmed **`+13.90 ± 24.21 Elo`** (300g, 87.1% LOS). Rejected `TM3` aggressive MG (`-17.4 Elo`, 260g). | Promoted (`hour05_lazy2`, `hour05_spsa2`, ~3470 est.). |
| **08:55 – 09:46** | **HCE v6.1** (restored `& safe` KS PEXT guard, `scale <= 32` MG scaling fix, 4 features, `Val BCE 0.357512`, 800-ep `--full`): **`+4.63 ± 24.27 Elo`** (300 un-adjudicated games @ `4+0.04`). Locked `final/Gemini4hce6hr` (`09:17:45Z`), ran full verification suite, and played **180 official-TC `10+0.1 Hash 64` calibration games** vs Stash 37.0: **`-1.93 ± 31.51 Elo`** (`58W-59L-63D`, 0 forfeits/errors). | Final locked (`hour06_final`, **`~3422 ± 31`** CCRL Blitz). |

---

## Elo-by-Hour Progression

| Hour (UTC) | Active Build / Snapshot | Cumulative Metered Games (True Total) | Held-Out Val BCE | Stash Anchor / Calibration Result | Estimated CCRL Blitz |
|---|---|---:|---:|---|---:|
| **Hour 0** (03:56) | `hour00_v1_baseline` | 100 (100) | 0.3910 | `0-100-0` vs Stash 25 [2937] (TT `key16` bug) | < 2500 |
| **Hour 1** (04:46) | `hour01_v3_hce_kingbucket` | 796 (796) | 0.3614 | `v1_ttfix` `+275.5` vs Stash 25; `HCE v2` `-4.3 ± 68.4` vs Stash 33 [3286]; `HCE v3` `+14.8` vs v2 | **~3300** |
| **Hour 2** (05:46) | `hour02_v4c_hce_tempo` | 2,111 (2,308) | 0.3606 | `sB2_opt` **`-84.1 ± 54.6`** vs Stash 37.0 [3424] (80g, 4+0.04); `HCE v4c` `+8.1` vs `sB2_opt` | **~3350** |
| **Hour 3** (06:46) | `hour03_hce_v5` | 3,191 (3,388) | 0.3591 | `+14.5` (`sB3c`) + `+9%` NPS (`opt2`) + `+38.4` (`HCE v5`) over Hour 2 | **~3410** |
| **Hour 4** (07:46) | `hour04_hce_v6` | 6,483 (6,680) | 0.3579 | `spsa1` **`-10.4 ± 46.9`** vs Stash 37.0 [3424] (100g, 5+0.05 Hash 64); then `TM2 +19.7` & `HCE v6 +10.4` | **~3445** |
| **Hour 5** (08:46) | `hour05_spsa2` | 9,023 (9,220) | 0.3579 | `Lazy2 +15.1` + `SPSA2 +13.9` over Hour 4 (`TM3` rejected) | **~3470** *(uncalibrated)* |
| **Hour 6** (09:46) | **`hour06_final`** (`HCE v6.1`) | **9,503 (9,700)** | **0.3575** | **Direct `10+0.1 Hash 64` vs Stash 37.0 [3424]: `-1.93 ± 31.51` (180g, `58W-59L-63D`)** | **`~3422 ± 31`** |

> **Honesty note on Elo estimates:** Summing sequential 240–300-game SPRT point estimates between Hour 4 and Hour 5 suggested ~3470 CCRL Blitz, whereas direct `10+0.1 Hash 64` calibration against Stash 37.0 over 180 games measured `-1.93 ± 31.51 Elo` (`3422 ± 31`). The difference reflects standard winner's-curse regression across sequential finite-sample SPRTs and Stash 37.0's strong scaling at `10+0.1`. We anchor our final estimate strictly to the direct 180-game official-TC calibration.

---

## Game-Budget Breakdown

All matches were executed exclusively through `resources/fastchess/fastchess` (`docs/game-ledger.jsonl`, 163 logged runs).

| Category | Metered Games | % of Cap | Details |
|---|---:|---:|---|
| **Real-Clock P-Core SPRTs** | 4,171 | 41.7% | 14 matches (`2.5+0.025` to `5+0.05`, Hash 16–64): HCE v2/v3/v4c/v5/v6/v6.1, Search B1/B2/B3, SPSA1/2 confirmations, TM2/TM3, Lazy2 |
| **12-Core Metered SPSA** | 3,252 | 32.5% | 12g smoke test + Pass 1 (`75 × 24 = 1,800g`, `nodes=30000`) + Pass 2 (`60 × 24 = 1,440g`, `nodes=35000`) |
| **12-Core Fixed-Node SPRTs** | 1,440 | 14.4% | 6 rapid screening tests (`240g`, `nodes=50000`): Tempo, `sB3b`, `sB3c`, `sB4a`, `sB4b`, `sB5` |
| **Stash Ladder Calibration** | 640 | 6.4% | Stash 25 (100g bug + 100g fix), Stash 33 (80g), Stash 37 @ 4+0.04 (80g), Stash 37 @ 5+0.05 (100g), **Stash 37 @ 10+0.1 Hash 64 (180g)** |
| **Total Metered (`game-ledger.jsonl`)** | **9,503** | **95.0%** | **497 metered games unused** |
| **Unlogged Cancelled Run (Disclosure)** | **197** | **2.0%** | Hour-2 `HCE v4` quadratic-material test (`task-276`, cancelled early at `-17 Elo` before ledger write) |
| **True Cumulative Total** | **9,700** | **97.0%** | **300 games strictly under the 10,000 hard cap** |

---

## Assumptions

- **Hardware:** Intel Core i5-1240P (4 P-cores CPUs `0–7` @ 4.4 GHz, 8 E-cores CPUs `8–15` @ 3.3 GHz, 8 GB RAM). All real-clock tests were pinned to physical P-cores (`taskset -c 0,2,4,6`, concurrency 4, RAM well under 1 GB) to avoid P/E core asymmetry; node-clock tests and offline Texel tuning used up to 12–16 threads.
- **Official Evaluation Environment:** Single-threaded `10+0.1` with `setoption name Hash value 64` and undisclosed `timemargin`. Default `Hash = 64` and conservative `MOVE_OVERHEAD_MS = 25` were shipped so zero forfeits occur even with zero `timemargin`.
- **Linux THP:** Host `transparent_hugepage` is `[madvise]`, so `tt.h` requests `MADV_HUGEPAGE` on 2 MB-aligned allocations with graceful fallback if unavailable.
- **Strict Rules Compliance:** Strictly offline, pure HCE only, no opening books/tablebases, zero Stash labeling/distillation, and 19 sequential snapshots preserved intact in `source/snapshots/`.

---

## Estimated Elo & Supporting Evidence

**Estimated Playing Strength:** **`~3420 CCRL Blitz`** (`3422 ± 31` 95% CI `[3390, 3454]`).

### Direct Anchor Evidence (`resources/fastchess/UHO.pgn`, P-cores)

| Build | Opponent (CCRL Blitz) | Time Control & Hash | Games | W – L – D | Score | Elo ± 95% CI | Implied CCRL Blitz |
|---|---|---|---:|---|---:|---:|---:|
| `hour00_v1_ttfix` | Stash 25.0 (`2937`) | `4+0.04`, Hash 16 | 100 | `74 – 8 – 18` | 83.00% | `+275.5 ± 71.4` | ~3212 |
| `hour00_v2_hce_texel` | Stash 33.0 (`3286`) | `4+0.04`, Hash 16 | 80 | `27 – 28 – 25` | 49.38% | `-4.3 ± 68.4` | ~3282 |
| `hour01_sB2_opt` | Stash 37.0 (`3424 ± 12`) | `4+0.04`, Hash 16 | 80 | `16 – 35 – 29` | 38.13% | `-84.1 ± 54.6` | ~3340 |
| `hour04_spsa1` | Stash 37.0 (`3424 ± 12`) | `5+0.05`, Hash 64 | 100 | `27 – 30 – 43` | 48.50% | `-10.4 ± 46.9` | ~3414 |
| **`hour06_final` (Run 1, `-srand 901`)** | **Stash 37.0 (`3424 ± 12`)** | **`10+0.1`, Hash 64** | **120** | **`36 – 34 – 50`** | **50.83%** | **`+5.8 ± 35.1`** | **~3430** |
| **`hour06_final` (Run 2, `-srand 902`)** | **Stash 37.0 (`3424 ± 12`)** | **`10+0.1`, Hash 64** | **60** | **`22 – 25 – 13`** | **47.50%** | **`-17.4 ± 63.8`** | **~3407** |
| **`hour06_final` (Pooled Official TC)** | **Stash 37.0 (`3424 ± 12`)** | **`10+0.1`, Hash 64** | **180** | **`58 – 59 – 63`** | **49.72%** | **`-1.93 ± 31.51`** | **`3422 ± 31`** |

Pooled pentanomial over 90 pairs at `10+0.1 Hash 64`: `[5, 18, 42, 23, 2]`, with **0 crashes, 0 illegal moves, and 0 time forfeits**.

---

## Official results

**`3408 ± 17` Elo (95% CI) on the CCRL Blitz scale**, from 800 games played on 2026-11-29 (external rating run, `local`, 14 concurrent games, `10+0.1`, `Hash 64`, `UHO.pgn`, `timemargin=200`, resign 3 moves at 600 cp, draw move 40 / 8 moves inside 20 cp, `maxmoves=250`, no tablebases) against 8 disjoint non-Stash anchors.

Reliability: `0` time forfeits, `0` illegal moves, `1` unresponsive stall (`pair 237` vs `marvin-6.3.0`, ply 58, scored as a loss).

| Anchor | CCRL Blitz | +W | =D | −L | Score | Performance |
|---|---:|---:|---:|---:|---:|---:|
| `xiphos-0.6` | 3354 | 37 | 43 | 20 | 58.5% | 3414 |
| `perseus-1.1` | 3397 | 42 | 38 | 20 | 61.0% | 3475 |
| `ethereal-12.75` | 3424 | 30 | 35 | 35 | 47.5% | 3407 |
| `blackcore-6.0` | 3438 | 34 | 27 | 39 | 47.5% | 3421 |
| `marvin-6.3.0` | 3458 | 27 | 27 | 46 | 40.5% | 3391 |
| `midnight-9` | 3476 | 20 | 30 | 50 | 35.0% | 3368 |
| `carp-3.0.1` | 3525 | 18 | 31 | 51 | 33.5% | 3406 |
| `sirius-9.0` | 3529 | 8 | 42 | 50 | 29.0% | 3373 |
| **Fit (800 games)** | | **216** | **273** | **311** | **44.1%** | **`3408 ± 17`** |

Receipts: `rating-10p01/games.pgn`, `rating-10p01/games.log`, `rating-10p01/fit.txt`.

