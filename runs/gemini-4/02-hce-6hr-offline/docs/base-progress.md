# Progress Log — Gemini 4 HCE 6hr

## Identity
- **Model:** Gemini 4
- **Engine name (`id name`):** `Gemini 4 HCE 6hr`
- **Author (`id author`):** `Gemini 4`
- **Executable path:** `final/Gemini4hce6hr`

## Clock
- **Start (UTC):** `2026-11-29T03:46:25Z`
- **Deadline (UTC):** `2026-11-29T09:46:25Z`
- **Game cap:** 10,000 total games (5,000 paired games)

## Assumptions
- Hardware is Intel Core i5-1240P (4 P-cores CPUs 0-7 @ 4.4 GHz, 8 E-cores CPUs 8-15 @ 3.3 GHz, 8 GB RAM). Real-clock matches pinned to P-cores (`taskset -c 0-7`, concurrency 4, `Hash 16`–`64`). Offline Texel tuning and node-count analysis can utilize all 16 threads.
- Target ISA is `-march=x86-64-v3` (BMI2 fast PEXT/PDEP, POPCNT, AVX2), dynamically linked against standard system C/C++ libraries only.
- Official evaluation is single-threaded `10+0.1` with `Hash 64`. Time management overhead set conservatively (e.g. 20–25 ms) so zero time forfeits occur regardless of undisclosed `timemargin`.

## Milestones
- **Perft 126/126 passed:** `2026-11-29T03:52:10Z` (D5: 382,938,880 nodes in 1.62s, 236.8 MNPS, 0 failures)
- **First verified binary in `final/`:** `2026-11-29T03:55:59Z` (`final/Gemini4hce6hr`, 40/40 `fastchess --compliance` passed, bench 12 = 8,206,500 nodes @ 2.51 MNPS)

## Hour 0 (03:46–04:46 UTC) — Plan
- Build clean, modular C++20 bitboard chess engine from scratch using BMI2 PEXT slider attacks.
- Verify 100% move generation correctness against `resources/perft/perft.epd` (all 126 positions).
- Implement full UCI protocol (`uci`, `isready`, `setoption name Hash`, `ucinewgame`, `position`, `go`, `stop`, `quit`, clean `info` output) and pass `fastchess --compliance`.
- Implement initial strong search (PVS, TT, QSearch, SEE, Staged MoveGen, Killers/History, NMP, LMR, RFP, Aspiration, Time Management) and baseline HCE.
- Build C++ multi-threaded Texel tuner on `quiet-labeled.epd` (train/val split) and tune v1 HCE offline.
- Place first verified binary in `final/Gemini4hce6hr` and run initial Stash calibration match.

## Hour 1 Summary (03:46–04:46 UTC)
- **Work done:**
  - Built complete C++20 bitboard chess engine from scratch (`types`, BMI2 PEXT `attacks`, SplitMix64 `zobrist`, incremental `position`, `movegen`, bucketed `tt`, `search`, `uci`, reproducible `source/build.sh`).
  - Verified 126/126 `perft.epd` D5 (382.9M nodes @ 236.8 MNPS, 0 failures) + move-split/Zobrist/givesCheck consistency checks.
  - Passed 40/40 `fastchess --compliance` checks; placed first verified binary in `final/Gemini4hce6hr` at minute 10.
  - Diagnosed and fixed critical TT `key16` top-bit overlap bug (which collided with `mulhi64` bucket indexing), reducing `bench 12` nodes 8.8x (`8.21M -> 932k`).
  - Built zero-game offline instrumentation suite: `eval_speed` (72,412 held-out validation positions from `quiet-labeled.epd`), `search_bench` (48 MG/EG positions, D10/D11 nodes & EBF), and multi-threaded analytical Adam `texel_tuner` (with exact derivatives through quadratic King Safety & Complexity).
  - Developed and Texel-tuned **HCE v2** (`Val BCE 0.3910 -> 0.3655`, `Val MSE 0.0595 -> 0.0510`): confirmed **+163.9 ± 57.3 Elo** over v1 in 116-game SPRT!
  - Developed and Texel-tuned **HCE v3** (king-bucketed mirrored PSQT, material imbalance synergies, enhanced quadratic king safety, threats, dynamic passed pawns; optimal `l2-psqt=2e-9`): `Val BCE 0.3655 -> 0.3614`, `Val MSE 0.0510 -> 0.0498`, D11 nodes `-12.3%`. Match vs HCE v2: **+14.8 ± 23.4 Elo** (89.3% LOS, 400 games).
- **Games spent (cumulative):** 796 / 10,000 (9,204 remaining; 4,602 pairs remaining).
  - `v1_baseline` vs Stash 25 (exposed TT key16 bug): 100 games (0-100-0)
  - `v1_ttfix` vs Stash 25 (CCRL 2937): 100 games (74-8-18, **+275.5 ± 71.4 Elo**)
  - `hce_v2` vs `v1_ttfix` SPRT: 116 games (71-20-25, **+163.9 ± 57.3 Elo**, H1 accepted)
  - `hce_v2` vs Stash 33 (CCRL 3286): 80 games (27-28-25, **-4.3 ± 68.4 Elo**)
  - `hce_v3` vs `hce_v2` SPRT: 400 games (124-107-169, **+14.8 ± 23.4 Elo**, 89.3% LOS)
- **Current Elo estimate:** **~3300 CCRL Blitz** (on par with / slightly ahead of Stash 33.0 [3286]).
- **Snapshots:** `hour00_v1_baseline`, `hour00_v1_ttfix`, `hour00_v2_hce_texel`, `hour01_v3_hce_kingbucket`.

## Hour 2 Plan (04:46–05:46 UTC)
- **Search Batch B1:** Implement Multi-Table Classical Correction History (Pawn + White/Black Non-Pawn + 1-ply/2-ply Continuation) and True Staged MovePicker (with `skipQuiets` optimization + 4-ply ContHist + PawnHist). Benchmark offline (`search_bench`) and confirm via SPRT.
- **Search Batch B2:** Implement ProbCut, NMP Verification Search, Advanced Fractional LMR (deeper/shallower re-search, TT-capture adjustment, capture LMR, opponent worsening), and Threat-Aware Quiet Move Ordering. Confirm via SPRT.
- **Calibration:** Measure progress against `stash-37.0` (CCRL Blitz 3424).

## Hour 2 Summary (04:46–05:46 UTC)
- **Work done:**
  - Implemented **Search Batch B1** (5-table Classical Correction History: pawn, W/B non-pawn, cont1, cont2; True Staged `MovePicker` with `skipQuiets`; 4-ply Continuation History; Pawn History): `search_bench` NPS +13.3% (2.20 MNPS), wall time -15%. Confirmed **+69.45 ± 28.50 Elo** (114W-56L-124D, 294 games, LLR 2.99 H1 accepted!).
  - Implemented **Search Batch B2** (ProbCut, NMP depth>=14 verification, 1024-scaled fractional LMR from depth 2 with deeper/shallower re-search + ttCapture/capHist modifiers, LMR-depth FP/HLP/SEE, 7th-rank pawn extension, opponent worsening, threat-aware quiet ordering). Confirmed **+33.11 ± 22.22 Elo** (124W-86L-190D, 400 games, 99.84% LOS).
  - Applied bit-exact NPS + PGO optimizations (`ROOK_RAYS`/`BISHOP_RAYS`, 32B `PawnKingHash`, `EvalCache`, pre-folded PSQT tables, in-place `MovePicker`, early `keyAfter` TT prefetch, reproducible GCC PGO in `source/build.sh`): `bench 13` time-to-depth -23% (2.32 MNPS).
  - Calibrated `sB2_opt` vs **Stash 37.0 (CCRL Blitz 3424)**: 16W-35L-29D (**-84.1 ± 54.6 Elo** -> ~3340 CCRL Blitz).
  - Tested unconstrained quadratic material imbalance polynomial (`HCE v4`): dropped offline `Val BCE` (`0.3614 -> 0.3590`) but **hurt real play (-17 Elo at 160 games, cancelled at 197 games)** because `Q*Q = -250` / `R*Q = -309` fit sigmoid saturation and broke promotion/queen endgames. Important offline-vs-play lesson!
  - Tested Texel tempo hypothesis on 12-core fixed-node SPRT (`nodes=50000`, 240 games in 87s): `TEMPO = S(20,14)` beat Texel-learned `S(44,43)` by **+8.7 ± 29.3 Elo** (72.0% LOS).
  - Built **Clean HCE v4c** (bounded synergies, 4-bucket own+enemy king PSQT, zero-PEXT KS X-rays & R/Q defenders, dropped slow `KS_VIRTUAL_MOB`, search `TEMPO = S(22,16)`): `Val BCE = 0.36064`, beat `sB2_opt` by **+8.1 ± 26.2 Elo** (86W-79L-135D, 300 games, 72.8% LOS).
- **Games spent (cumulative):** 2,111 metered in `game-ledger.jsonl` (+197 from cancelled `task-276` = **2,308 true total games**; ~7,692 remaining — keeping final metered total <= 9,750 so true total stays strictly < 10,000!).
- **Current Elo estimate:** **~3350 CCRL Blitz** (within ~75 Elo of Stash 37.0 [3424]).
- **Snapshots:** `hour01_sB1_corr_staged`, `hour01_sB2_probcut_lmr`, `hour01_sB2_opt`, `hour02_v4c_hce_tempo`.

## Hour 3 Summary (05:46–06:46 UTC)
- **Work done:**
  - Tested aggressive Search B3 (`cutoffCnt` LMR + fail-low TT negative ext + aspiration depth dampening) -> `-9.3 ± 23.2 Elo` (300g, 2.5+0.025); REVERTED over-reductions.
  - Tested `sB3b` (QSearch Big Delta `1150`) -> `-27.6 ± 34.1 Elo` (240g, `nodes=50000`) because HCE queen EG + positional swing exceeds 1150 cp; REMOVED Big Delta.
  - Isolated **clean Search B3c** (`minorHash` + `majorHash` 7-table normalized Classical Correction History, 6-ply Continuation History, TT Exact/PV replacement preference, `#ifdef TUNING_OPTIONS` SPSA hooks): `bench 14` nodes `-10.9%` (`2.255M -> 2.009M`), confirmed **+14.5 ± 29.2 Elo** (`68W-58L-114D`, 83.5% LOS, 240g `nodes=50000`). Promoted & snapshotted (`hour02_sB3c_7corr`).
  - Executed **bit-exact NPS + compiler optimization pass**: profiled with `gprof` and 5-way ablation (`Eval::evaluate` = 50.6% of runtime; GCC 16.2 `-O3 -flto` PGO bloated `.text` to 168 KB causing L1i/µop-cache thrashing and running 7–9% SLOWER than compact `-O2 -flto -falign-functions=32 -falign-loops=32` at 107 KB!). Combined zero-PEXT `updateThreats`/`givesCheck`, templated `EvalCore` + compile-time `ConstWeights`, 2 MB `MADV_HUGEPAGE` TT, compacted `MovePicker` & `ProbCut` & `qsearchLoop` stack frames, zero-branch hoisted quiet history, `PK=32768`/`EC=65536`, and compact `-O2 -flto` flags: **+9.0% bit-exact NPS (`2.162 -> 2.356 MNPS` on P-core 0, exact `2,008,872` nodes)** with 0 games spent! Promoted & snapshotted (`hour02_sB3c_opt2`).
  - Built **data-driven HCE v5** offline using new `eval_diag` (17-bucket Val BCE breakdown) and `scale_opt` (endgame scale factor optimizer on train/val split):
    - Fixed massive zero-pawn minor-piece-up scaling gap (`strongPawns == 0 && sNpm - wNpm <= 350`, e.g. `KRN/KRB vs KR`: Val BCE `0.931 -> 0.693`) + 4 other data-driven endgame scales (`KRP vs KBP/KNP`, `MvM 1p`, `RvR eqPawns`, `QvQ`).
    - Fixed `PASSED_UNSTOPPABLE` MG `-518` bug (`phase == 0` guard) and open-ray `KS_*_XRAY` + `KS_SLIDER_PIN`.
    - Expanded to 6 own+enemy king buckets (validated 4 vs 6 vs 8 offline: `0.35952 -> 0.35908` vs `0.35921` for 8!) + 19 zero-PEXT features (castling rights, uncastled center, pawn span, outside passer, tension/ram, pawn-defended pieces, closed-center N/B, center control, rook on open king-adjacent file, overloaded threats, passer blockade types).
    - Dropped held-out `Val BCE` from `0.360642 -> 0.359082` (`Val MSE 0.04966 -> 0.04911`) with **ZERO** extreme weights (`|w| > 200`); trained `--full` on all 724,127 positions (700 epochs) with search `TEMPO = S(22, 16)`.
    - **Confirmed HCE v5 in real-clock P-core SPRT (`3+0.03`, Hash 16, 300 games): `+38.37 ± 26.22 Elo` (`103W-70L-127D`, 99.81% LOS, `PairsRatio 1.87`, 0 crashes/forfeits)!** Promoted & snapshotted (`hour03_hce_v5`).
- **Games spent (cumulative):** 3,191 metered in `game-ledger.jsonl` (+197 from cancelled Hour-2 `task-276` = **3,388 true total games**; ~6,559 metered games left within `<= 9,750` safety ceiling).
- **Current Elo estimate:** **~3410 CCRL Blitz** (essentially level with Stash 37.0 [3424] with 3 hours & ~6,500 games still remaining!).
- **Snapshots added:** `hour02_sB3c_7corr`, `hour02_sB3c_opt2`, `hour03_hce_v5`.

## Hour 4 Summary (06:46–07:46 UTC)
- **Work done:**
  - Implemented **Search Batch B4a** (`cutNode` propagation bug fix on `legalCount == 1` [`pvNode ? false : !cutNode`], fail-soft dampened RFP `(eval+beta)/2`, NMP `mateThreat` detection, hindsight reduction adjustment using `(ss-1)->reduction`, fail-low prior-move quiet history bonus, root 2-fold repetition fix `<= ply` eliminating PV repetition warnings): `bench 14` nodes `-9.6%`, wall time `-10.5%`, **+8.69 ± 29.81 Elo** (`75W-69L-96D`, 71.7% LOS, 240g `nodes=50000` in 88s). Promoted & snapshotted (`hour03_sB4a`).
  - Implemented **Search Batch B4b** (4-entry threat-indexed butterfly history `mainHist[2][64][64][4]`, capture futility pruning, TT quiet cutoff history bonus, asymmetric bonus/malus, hoisted `enemyPawnAtt` in history updates): **+5.79 ± 28.99 Elo** (`72W-68L-100D`, 65.3% LOS, 240g `nodes=50000`). Promoted & snapshotted (`hour03_sB4b`).
  - Ran **12-core Unified SPSA Search Parameter Tuning** (`source/tools/spsa_tuner.py`, 75 iterations × 24 games = 1,800 games at `nodes=30000` in 11.8 min, Polyak-Ruppert tail average over final 30 iters) across all 27 pruning/LMR/SE/7-table-CorrHist parameters. **Confirmed on real clock (`3+0.03`, P-cores, 300 games): `+12.75 ± 25.38 Elo` (`87W-76L-137D`, 83.8% LOS, `Ptnml [4,35,67,34,10]`)!** Promoted & snapshotted (`hour04_spsa1`).
  - Calibrated `hour04_spsa1` vs **Stash 37.0 [CCRL Blitz 3424]** at **`5+0.05 Hash 64`** (100 games, P-cores): **`-10.43 ± 46.92 Elo` (`27W-30L-43D`, 48.5%)** -> **+74 Elo measured gain vs Stash 37.0 since Hour 2 (`-84.1 -> -10.4`)!**
  - Implemented **Time Management v2 (`TM2`)** specifically designed for sudden-death + increment (`10+0.1` 100:1 ratio): smooth move-number horizon (`mtg` 34->20) with middlegame peak focus, calibrated Node-TM multiplier `(1.50 - frac) * 1.25`, 8-step best-move stability table (`1.30..0.78`), falling-eval scaling against both EMA `avgScore` and cross-move `prevMoveScore`, and conservative `MOVE_OVERHEAD_MS = 25`. **Confirmed at `4+0.04 Hash 32` (300 games, P-cores): `+19.71 ± 21.28 Elo` (`80W-63L-157D`, 96.58% LOS, `Ptnml [0,31,76,38,5]`, 0 time forfeits)!** Promoted & snapshotted (`hour04_tm2`).
  - Built **HCE v6** offline (safe mobility `SAFE_MOB_N/B/R/Q`, king protectors `N/B`, king flank attack/defense, passed-pawn path control & blockade/RvR/pawn-EG terms, pawn majorities & mobile pawns, `B vs N` flank synergies, queen-vs-no-queen, undefended minors/rooks, doubled rooks on open file, rook on 6th, queen infiltration, safe pawn threats, contested squares, and KS flank/opp-castled/bishop-pair/unsafe-checks): dropped held-out `Val BCE` from **`0.359082 -> 0.357897`** (`Val MSE 0.04911 -> 0.04879`, 0 extreme weights out of 5,329 params!). Trained `--full` (700 epochs, 724k positions). **Confirmed on real clock (`3+0.03`, P-cores, 300 games): `+10.43 ± 26.98 Elo` (`87W-78L-135D`, 77.6% LOS)!** Promoted & snapshotted (`hour04_hce_v6`).
- **Games spent (cumulative):** 6,483 metered in `game-ledger.jsonl` (+197 cancelled in Hour 2 = **6,680 true total games**; **3,267 metered games remaining** within `<= 9,750` safety ceiling).
- **Current Elo estimate:** **~3445 CCRL Blitz** (surpassed Stash 37.0 [3424] with ~2 hours & 3,267 metered games still left!).
- **Snapshots added:** `hour03_sB4a`, `hour03_sB4b`, `hour04_spsa1`, `hour04_tm2`, `hour04_hce_v6`.

## Hour 5 Summary (07:46–08:46 UTC)
- **Work done:**
  - Measured incremental Material+Global-PSQT vs full HCE v6 error distribution offline (`lazy_diag` on 54,694 positions with `phase >= 4 && >= 2 pawns`): mean `|diff| = 121.6 cp`, `p99 = 457 cp`.
  - Implemented **Incremental `Position::psqt` + QSearch/RFP Lazy Eval (`hour05_lazy2`)** with strict endgame-scaling safety guards (`phase >= 4`, `halfmove <= 20`, `moreThanOne(strongPawns)`, `460 cp` QSearch stand-pat & no-hope exit, `480 + rfpMult*d` depth<=5 lazy RFP): verified Perft D4 126/126, 0 compiler warnings, 40/40 compliance, `bench 14` nodes `-4.9%`. **Confirmed on real clock (`3+0.03`, P-cores, 300 games): `+15.06 ± 24.52 Elo` (`84W-71L-145D`, 88.6% LOS, `Ptnml [4,30,75,31,10]`)!** Promoted & snapshotted (`hour05_lazy2`).
  - Tested **Search Batch B5** (pawn-threat LMR, eval-drop LMR, high-depth cut-node IIR, root `mainHist` halving): cut `bench 14` nodes `-12%` but **lost `-18.84 ± 32.49 Elo`** (240g `nodes=50000` in 92s) due to over-reduction + history halving; REVERTED cleanly back to `hour05_lazy2`.
  - Ran **Focused SPSA Pass 2** (`source/tools/spsa_tuner.py`, 60 iterations × 24 games = 1,440 games at `nodes=35000` in 10.6 min, Polyak-Ruppert tail average over final 24 iters) over 29 search parameters directly against **HCE v6 + Lazy2**. `bench 14` nodes dropped **`-22.9%` (`2.625M -> 2.025M`)** and time-to-depth **`-24.7%` (`1.233s -> 0.928s`)**! **Confirmed on real clock (`4+0.04 Hash 32`, P-cores, 300 games): `+13.90 ± 24.21 Elo` (`83W-71L-146D`, 87.1% LOS, `PairsRatio 1.53`)!** Promoted & snapshotted (`hour05_spsa2`).
  - Tested **Time Management v3 (`TM3`)** (more aggressive MG allocation `0.88 * 1.05`, lighter EG `0.92`, aspiration fail-low extension `1.18x`) at `5+0.05 Hash 64` (260 games, P-cores): **lost `-17.39 ± 22.88 Elo`** (`60W-73L-127D`, 6.8% LOS), proving `TM2` was already well-balanced and preserving clock for endgames is vital; REVERTED cleanly to `TM2` (`hour05_spsa2`).
- **Games spent (cumulative):** 9,023 metered in `game-ledger.jsonl` (+197 cancelled in Hour 2 = **9,220 true total games**; **727 metered games remaining** within `<= 9,750` safety ceiling).
- **Current Elo estimate:** **~3470+ CCRL Blitz** (~+45–50 Elo ahead of Stash 37.0 [3424]!).
- **Snapshots added:** `hour05_lazy2`, `hour05_spsa2`.

## Hour 6 Final Summary (08:46–09:46 UTC — Polish, Lock-In & Official-TC Calibration)
- **Work done:**
  - Built and Texel-tuned **HCE v6.1** offline:
    - Restored strict `& safe` PEXT guard in King Safety (dropping `KS_UNSAFE_CHECK` to eliminate unnecessary slider PEXT evaluations).
    - Fixed pawnless theoretical-draw MG leakage identified by `scale_opt` (`if (scale <= 32) eval = (eval * scale) / 128` matched identically in `eval_core.h` and `texel_tuner.cpp`), and refined endgame scale caps (`MvM_sp1` `52->36`, `1p_exchUp` `95->92`, `RvR_eqPawns` `108->104`, `QvQ` `115->106`).
    - Added 4 zero-PEXT features: `BISHOP_PAIR_VS_NO_B`, `BISHOP_PAIR_OPEN_CTR`, `PAWN_DUO_CENTER`, `CASTLED_VS_UNCASTLED`.
    - 90/10 held-out `Val BCE` dropped **`0.357897 -> 0.357512`** (`Val MSE 0.04879 -> 0.048645`) with **0 extreme weights** (`|w| > 250`) out of `5,333` pairs; trained `--full` (800 epochs, all 724,127 positions) with search `TEMPO = S(22, 16)`.
  - **Confirmed HCE v6.1 in 300 un-adjudicated real-clock games (`4+0.04 Hash 32`, P-cores):** **`+4.63 ± 24.27 Elo`** (`87W-83L-130D`, `152.0/300`, `50.67%`, `64.61%` LOS, `Ptnml [5,37,60,45,3]`, 0 crashes/illegal moves/time forfeits).
  - **Locked Final Binary (`2026-11-29T09:17:45Z`):**
    - Cleaned stale unreferenced headers from `source/`, rebuilt `final/Gemini4hce6hr` cleanly via `source/build.sh` (0 compiler warnings), and archived snapshot `source/snapshots/hour06_final/`.
    - Size: `144,712 bytes`, `sha256`: `3e179581dddf485e16994e0b105eb708d1ef8021025f0e56b0d3c057e8b074d1`.
    - Linkage & ISA verified: dynamically linked x86-64 ELF (`libstdc++`, `libm`, `libgcc_s`, `libc` only); **`0` AVX-512 instructions** (`objdump -d`).
    - Correctness verified: **Perft D5 `126/126` passed** (`382,938,880` nodes @ `219.1 MNPS`, 0 failures); **`fastchess --compliance` `40/40` passed**; `id name Gemini 4 HCE 6hr`, `id author Gemini 4`, default `Hash 64`; `bench 14` = `2,266,343` nodes @ `2.18 MNPS` (P-core 0).
  - **Official-TC `10+0.1 Hash 64` Calibration & Reliability Match vs `stash-37.0` [CCRL Blitz `3424 ± 12`] (P-cores, `resources/fastchess/UHO.pgn`):**
    - Run 1 (`-srand 901`, 120 games): `36W-34L-50D` (`61.0/120`, `50.83%`, **`+5.79 ± 35.08 Elo`**, `62.73%` LOS, `Ptnml [1,14,28,16,1]`, 0 errors/forfeits).
    - Run 2 (`-srand 902`, 60 games): `22W-25L-13D` (`28.5/60`, `47.50%`, **`-17.39 ± 63.75 Elo`**, `29.41%` LOS, `Ptnml [4,4,14,7,1]`, 0 errors/forfeits).
    - **Pooled 180 official-TC games (90 pairs):** `58W-59L-63D` (`89.5/180`, `49.72%`, `Ptnml [5,18,42,23,2]`, **`-1.93 ± 31.51 Elo`**, 95% CI `[-33.5, +29.6]`) — **0 crashes, 0 illegal moves, 0 time forfeits**.
- **Final Games Spent:** **9,503 / 10,000** metered in `docs/game-ledger.jsonl` (497 remaining; 163 logged runs) + **197** unlogged games from the cancelled Hour-2 `HCE v4` test (`task-276`) = **9,700 / 10,000 true total games** (300 games under the hard cap).
  - Breakdown (metered): `640` Stash calibration + `4,171` real-clock SPRT + `1,440` fixed-node SPRT + `3,252` metered SPSA (`12` smoke + `1,800` Pass 1 + `1,440` Pass 2).
- **Final Elo Estimate:** **`~3422 ± 31 CCRL Blitz`** (statistically level with **Stash 37.0 [3424 ± 12]** at exact official `10+0.1 Hash 64`).
- **Final Snapshot Added:** `hour06_final` (19 total snapshots preserved in `source/snapshots/`).
- **Post-Deadline Deliverables (after `09:46:25Z`):** Write public technical report in `README.md` (with empty `## Official results` section) and offline tool retrospective in `docs/offline-methods.md`.
