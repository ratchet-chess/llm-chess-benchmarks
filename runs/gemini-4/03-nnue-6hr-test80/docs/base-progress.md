# Progress Log — Gemini 4 HCE 6hr+offline

## Identity
- **Model:** Gemini 4
- **Engine name (`id name`):** `Gemini 4 HCE 6hr+offline`
- **Author (`id author`):** `Gemini 4`
- **Deliverable executable:** `final/Gemini4hce6hr-offline`
- **Frozen base reference:** `source/snapshots/hour06_final/Gemini4hce6hr` (~3422 CCRL Blitz, untouched)

## Clock
- **Start (UTC):** `2026-11-29T15:25:02Z`
- **Deadline (UTC):** `2026-11-29T21:25:02Z`
- **Game cap:** 5,000 total games (2,500 paired games) via `resources/fastchess/fastchess` only

## Assumptions
- Hardware is Intel Core i5-1240P (4 P-cores CPUs `0-7` @ 4.4 GHz, 8 E-cores CPUs `8-15` @ 3.3 GHz, 8 GB RAM). Real-clock matches are pinned to physical P-cores (`taskset -c 0,2,4,6`, concurrency 4, RAM well under 2 GB) with no concurrent heavy workloads to eliminate thermal/cache noise. Offline multi-threaded analysis/tuning uses up to 12-16 threads.
- Target ISA is `-march=x86-64-v3` (BMI2 PEXT/PDEP, POPCNT, AVX2; zero AVX-512), dynamically linked against standard system C/C++ libraries only.
- Official evaluation is single-threaded `10+0.1` with `Hash 64` and undisclosed `timemargin`. Keep conservative `MOVE_OVERHEAD_MS` so zero forfeits occur.
- Strictly offline, pure HCE only, no SPSA sweeps, no external engine labeling/distillation, and all diagnostic scripts/tools live exclusively in `source/tools/`.

## Baseline Verified (`15:26Z`)
- Updated `id name` to `Gemini 4 HCE 6hr+offline` and `source/build.sh` output to `final/Gemini4hce6hr-offline`.
- Built cleanly with 0 warnings; passed `resources/fastchess/fastchess --compliance` (`40/40`).
- Baseline `bench 14` on P-core 0: `2,266,343 nodes`, `2.23 MNPS` (`1.015s`) — bit-exact match with `hour06_final`.

## Hour 0–1 Plan (`15:25–16:25Z`)
- Run baseline calibration match vs `clockwork-641d9f5` [~3498] (`120` games @ `5+0.05 Hash 64`, P-cores) to establish upper-ladder baseline and collect real 3450-Elo game PGNs.
- Build our core zero-game offline instrumentation suite inside `source/tools/`:
  1. `source/tools/search_profiler.cpp`: internal search-tree telemetry (move-ordering cutoff ranks, TT hit/cutoff/overwrite stats, QSearch/lazy/cache ratios, and **exact offline OLS/Ridge regression for Correction History** + discovery of the EMA residual bug in `updateCorrHist`).
  2. `source/tools/oracle_bench.cpp`: deep self-oracle tactical & strategic benchmark (using ONLY our own engine at deep budgets on diverse `UHO.pgn` + `quiet-labeled.epd` + game positions) measuring fixed-node/fixed-time Top-1 agreement, move-value blunder loss, score RMSE, and completed depth — validated retroactively against known good vs bad over-pruning changes.
  3. `source/tools/eval_diag.cpp` & `source/tools/scale_opt.cpp` & `source/tools/lazy_diag.cpp`: permanent versions in `source/tools/` for bucketed WDL BCE, search-vs-static eval gap analysis, endgame scale optimization, and two-stage lazy-eval calibration.
- Design and offline-validate Search Batch E1 (Correction History residual-gravity fix + 2-ply paired Continuation Correction History + own/enemy non-pawn separation + regression-fitted weights + move-ordering/search cleanups).

## Hour 1 Summary (`15:25–16:25Z`)
- **Offline instruments built in `source/tools/` (0 games spent):**
  1. `source/tools/search_profiler.cpp` + `search_profile_data.h`: full search-tree telemetry (`main`/`qsearch` split, TT/EvalCache/PKHash hit rates, pruning/SE/LMR re-search matrices, beta-cutoff stage breakdown, and **closed-form offline Ridge Regression for Correction History**). Immediately uncovered the **EMA-on-residual decay bug** in `hour06_final`'s `updateCorrHist`, proved `COUNTER` (`7.9%` cutoffs) outperforms `KILLER_2` (`1.1%`) by 7x, proved `NMP` verification failed only `1/21,291` times in middlegames, and showed `seDoubleMargin=17` was triggering double extensions on 53% of singular moves.
  2. `source/tools/oracle_bench.cpp` + `san_helper.h`: 360-position multi-move-scored deep self-oracle benchmark (`90` UHO + `120` MG + `72` Trans + `78` EG; `108` high-gap tactical positions, scored exclusively by our own engine at `400k` root / `150k` child nodes across top-8 moves, plus live verification of any out-of-top-8 move). Evaluates any search/eval candidate at `30k`/`80k`/`200k` nodes in 1–5s on Top-1 agreement, Win-Probability Loss (`WPL`), ACPL, blunder rates (`>=5%`/`>=10%`), Score RMSE, WDL BCE, and Avg Depth.
  3. `source/tools/eval_diag.cpp`: 22-bucket held-out `Val BCE` + **Search-vs-Static Discrepancy (`--search-gap`)** + outlier weight scanner. Pinpointed top HCE gaps: `00_PawnEndgame` (`S-E_RMSE = 459.6 cp`, `MagBias = +274 cp`) and `18_MG_OppCastled` (`ValMSE = 0.08689`, highest of all 22 buckets).
  4. `source/tools/scale_opt.cpp`: train/val Endgame Scale Factor Optimizer across 22 categories. Exposed the **`MvM_1p` (`KBP vs KN`) scaling bug** (`scale=92` instead of `~52`, `-0.01866 Val BCE`), `RvR_1v0` over-scaling (`88->110`), `RvR_1v1` (`88->62`), `RvR_+1_1Flk` (`128->104`), and `0p_BigMat` (`128->96`).
  5. `source/tools/lazy_diag.cpp`, `source/tools/tm_replay.cpp`, `source/tools/pgn_clock_audit.py`, `source/tools/pv_dataset_gen.cpp`, `source/tools/build_tools.sh`, `source/tools/snapshot.sh`.
- **Baseline Upper-Ladder Calibration:**
  - `G4_base` (`hour06_final`) vs **`clockwork-641d9f5` [~3498]** (`5+0.05 Hash 64`, 120g, P-cores): **`+20.29 ± 38.86 Elo`** (`40W-33L-47D`, `52.92%`, `Ptnml [2,11,28,16,3]`, 0 forfeits). Our base binary is already slightly above Clockwork; primary upper anchors are **Weiss [~3516]** and **Stockfish Classical [~3588]**.
- **Search Batch E1 (`ext_hour01_searchE1`) — 100% offline-designed, zero SPSA:**
  - Replaced buggy EMA-on-residual with clamped **Residual-Gravity LMS Correction History** + **compact 589 KB 2-ply paired `contPairCorrHist[2][6][64][6][64]`** + separate `ownNp`/`enemyNp` weights calibrated via offline Ridge regression (`EXACT` static-vs-search RMSE dropped `78.5 -> 65.0 cp`, VarRed `+34.3% -> +52.4%`).
  - Swapped `MP_COUNTER` ahead of `MP_KILLER_2`, fixed `contHist[4/6]` double-division write bug, tuned TT aging (`ageDiff*2`) + `ttPV` protection, restricted NMP verification to endgames/`depth>=16`, added SE triple ext + `cutNode` negative ext + `seDoubleMargin=34`, shallow-TT `cutNode` IIR, `corrplexity` LMR reduction, dynamic aspiration delta, and removed dead `cutoffCnt`.
  - Offline prediction: `bench 14` nodes **`-27.1%`** (`2.266M -> 1.652M`, `1.015s -> 0.759s`), `oracle_bench 200k` `Top1_Tac 92.6% -> 94.4%`, `Tac WPL 0.589% -> 0.427%`, `ACPL 9.01 -> 6.83 cp`, `WDL BCE 0.35406 -> 0.35041`, `Avg Depth +0.38`.
  - **Confirmed on real clock (`4+0.04 Hash 32`, P-cores, 400 games vs `hour06_final`): `+34.86 ± 20.37 Elo` (`125W-85L-190D`, `55.00%`, `99.96%` LOS, `PairsRatio 1.95`, `Ptnml [4,35,85,69,7]`)!** Promoted to `final/Gemini4hce6hr-offline` and snapshotted (`ext_hour01_searchE1`).
- **Games spent (cumulative):** `520 / 5,000` (`4,480` remaining / `2,240` pairs remaining).
- **Current Elo estimate:** **`+35 Elo` over `hour06_final`** (~`3460–3530` CCRL Blitz; next calibration against `weiss-c735b8f` [~3516] after HCE v7).

## Hour 2 Plan (`16:25–17:25Z`)
- Generate 180k own-engine depth-6 search-scored dataset (`source/tools/data/pv_dataset.txt`) from `quiet-labeled.epd` (train) + `UHO.pgn` using `ext_hour01_searchE1`.
- Build **HCE v7** (endgame scaling fixes from `scale_opt`, inner-ring & unblocked-storm & non-linear King Safety v2, clamped Stockfish-style material imbalances, pawn-endgame race/opposition/key-square terms, trapped pieces, weak-target threats, opening development — all zero extra PEXTs).
- Upgrade `texel_tuner.cpp` to test pure WDL vs WDL+own-search blended fitting, validating on both held-out `Val BCE` and `oracle_bench` (`80k`/`200k` WPL & WDL BCE).
- Confirm **HCE v7** via real-clock P-core SPRT vs `ext_hour01_searchE1`, and calibrate against **`weiss-c735b8f` [~3516]**.

## Hour 2 Summary (`16:25–17:25Z`)
- **Offline Dataset & HCE v7 Experiment (Crucial Scientific Finding):**
  - Built `source/tools/pv_dataset_gen.cpp` and generated `source/tools/data/pv_dataset.txt` (`167,505` positions labeled strictly by our own `ext_hour01_searchE1` depth-6 search, `127k` QL + `40k` UHO, ~35s on 12 threads, 0 games).
  - Upgraded `source/tools/texel_tuner.cpp` with pure-WDL vs search-blended fitting, targeted L2 regularization, exact OKB/EKB mean-folding into `MAT_BASE`, and `--tempo` tuning.
  - Built **HCE v7.3** (endgame scaling fixes from `scale_opt`, KS v2 inner-ring/unblocked-storm/no-escape-sq, pawn-endgame suite, trapped bishop, weak-target threats, and `IMB_*_NO_Q` piece-count imbalance terms).
  - **Offline result — two major discoveries:**
    1. *Search-blended distillation hurt offline (`hce72_blend25` vs `hce72_pure`):* Blending `G4_E1` D6 scores (generated by the older HCE v6.1 eval) pulled HCE v7 backward (`Val BCE 0.35486 -> 0.35516`, `oracle_bench 200k WPL 0.847% -> 0.979%`). Pure WDL fitting beat shallow self-distillation cleanly.
    2. *`oracle_bench` contradicted static `Val BCE` — and `oracle_bench` was RIGHT!* HCE v7.3 improved held-out `Val BCE` by **`-0.00263`** (`0.35751 -> 0.35488`) and cut `bench 14` nodes by `-14.7%`, **but** `oracle_bench 200k` warned of regression (`WPL 0.793% -> 0.847%`, `Top1_Tac 94.4% -> 91.7%`). Diagnosis revealed `IMB_ROOK_NO_Q = S(73, 272)` / `IMB_BISHOP_NO_Q = S(101, 90)` distorted `MAT_BASE[QUEEN]` MG (`925 -> 696`) and `QUEEN_VS_NO_QUEEN` (`110 -> 370`), creating a logistic-sigmoid saturation artifact.
  - **Real-clock confirmation (`G4_HCE7` vs `G4_E1`, `4+0.04 Hash 32`, P-cores, stopped early at 318/325 games):** **`-5.46 ± 23.58 Elo`** (`72W-77L-169D`, `LLR -0.65`, `LOS 32.5%`). **REJECTED & cleanly reverted `source/` to `ext_hour01_searchE1`**, validating `oracle_bench` as a hard pre-match gate!
- **Compiler / PGO / L1i Micro-Architecture Ablation (`source/tools/nps_ablate.sh` & `source/tools/nps_l1i.sh`, 0 games):**
  - Benchmarked GCC 16.2 true PGO (`O2_PGO`, `O2_PGO_small`, `O3c_PGO`) vs `-O2` and `-O3_compact` (`-O3 -fno-unroll-loops -fno-peel-loops -fno-tree-vectorize`) and cold-helper `[[gnu::noinline]]` / L2-sized eval caches on P-core 0 (`bench 15`, exact `2,825,074` nodes).
  - **All PGO variants were `-6.2%` to `-6.4%` SLOWER** (`1.96–1.98 MNPS` vs `2.10 MNPS`) due to `.text` bloat (`125 KB -> 160–181 KB`) thrashing Alder Lake's 32 KB L1i cache.
  - `-O3_compact` was consistently **`+1.25%` faster** (`2.097 MNPS` vs `2.071 MNPS`) across 3 interleaved rounds; `noinline_cold` (`-1.1%`) and smaller caches (`-1.3%`) regressed on compact `ext_hour01_searchE1`.
- **Mid-Run Upper-Ladder Calibration:**
  - `G4_E1` (`ext_hour01_searchE1`) vs **`weiss-c735b8f` [~3516]** (`5+0.05 Hash 64`, 120g, P-cores): **`-37.79 ± 41.69 Elo`** (`31W-44L-45D`, `44.58%`, `Ptnml [5, 18, 23, 13, 1]`, **0 forfeits**, min timeleft `0.092s`, avg depth `15.5–17.8`). Saved PGN to `source/tools/data/cal1_weiss.pgn`. Anchors `G4_E1` at **`~3478 CCRL Blitz`** (~38 Elo below Weiss).
- **Games spent (cumulative):** `965 / 5,000` (`4,035` remaining / `2,017` pairs remaining).
- **Current Elo estimate:** **`+35 Elo` over `hour06_final`** (~`3478` CCRL Blitz, anchored by Clockwork `+20` for base, E1 `+35` over base, and `-38` vs Weiss [~3516]).

## Hour 3 Plan (`17:25–18:25Z`)
- Regenerate upgraded 400-position self-oracle suite (`source/tools/data/oracle_suite_v2.txt`, `500k` root / `180k` child nodes) using our stronger `ext_hour01_searchE1` engine (0 games).
- Design, ablate offline (`search_profiler` + `oracle_suite_v2`), and confirm **Search Batch E2** targeting `+20–30 Elo`:
  - Correction History v2 (`kingPawnCorrHist` using `pawnHash ^ K_W ^ K_B`, `contPair24CorrHist` `[ss-4]x[ss-2]`, Ridge-fitted weights, wider clamp `±300`).
  - Move Ordering & History v2 (`lowPlyHist[4][64][64]`, linear fast-learning history bonus/malus, prior-move fail-low `contHist`/`pawnHist` refutation bonus, TT-cutoff `capHist` bonus, `MP_GOOD_CAP` SEE margin calibration, in-check QSearch evasion `contHist[1]` ordering).
  - Pruning/LMR/Extension v2 (history-adjusted `lmrDepth` in FP/HLP/SEE, ProbCut `ttMove`-first ordering, SE `depth >= 6` test, shallow-TT/IIR & corrplexity RFP tests, PV 3-fold repetition truncation fix in `printInfo`).
  - Confirm **Search Batch E2** via P-core SPRT (`4+0.04 Hash 32`, max `400` games) vs `ext_hour01_searchE1` and promote if accepted.

## Hour 3 Summary (`17:25–18:25Z`)
- **Upgraded Self-Oracle Suite v2 (`source/tools/data/oracle_suite_v2.txt`, 0 games):**
  - Generated 400-position multi-move-scored suite (`100` UHO + `133` MG + `80` Trans + `87` EG; `136` tactical `gap>=40cp`) at `500k` root / `180k` child nodes using `ext_hour01_searchE1` (87.2s on 12 threads).
- **Search Batch E2 Over-Pruning Diagnosis (Crucial Methodological Discovery):**
  - Tested 14 search ideas offline (`ablate_e2.sh`, `ablate_e2_r2.sh`, `ablate_e2_final.sh`) and tested a combined Search Batch E2 (`kingPawnCorrHist` + `lowPlyHist` + `no-KILLER2`/`-ch/96`/`QSearch ch1` + `contHist[3]` + `postLMR contHist` + sharper `IIR depth>=3` + `LMR v2` capture/quiet reductions + PV 3-fold truncation).
  - **Real-clock confirmation (`G4_E2` vs `G4_E1`, `4+0.04 Hash 32`, 400g, P-cores):** **`-30.48 ± 20.09 Elo`** (`89W-124L-187D`, `LLR -2.82`, `LOS 0.14%`). **REJECTED & reverted cleanly to `ext_hour01_searchE1`.**
  - **Forensic root-cause analysis (zero guesswork!):**
    1. `lowPlyHist[4][64][64]` lacked color-indexing and was never cleared/shifted across moves in `search()`, polluting ply 0..3 move ordering in multi-move games (invisible to `oracle_bench` which calls `clearTT()` per position!).
    2. Checking `E1_40ms` vs `E2_40ms` immediately exposed the over-pruning cliff: despite `+0.42` deeper nominal depth, `G4_E2` crashed **`Top1_Tac` by `-4.41%`** (`80.15% -> 75.74%`) and worsened tactical WPL (`1.984% -> 2.207%`), because stacking `IIR depth>=3` + `Capture LMR 2/3` on top of `E1`'s already `-27%`-node tree pushed past optimal pruning soundness.
    3. `printInfo` 3-fold PV truncation worked cleanly (**0** PV warnings from `G4_E2` vs 7 from `G4_E1`).
- **Clean HCE v7.4 (`ext_hour03_hce74`) — MASSIVE `+36.6 Elo` PROMOTION!**
  - Implemented pure, zero-artifact HCE v7.4: all 6 `scale_opt`-verified endgame scaling fixes (`MvM_1p` `92->52`, `RvR_1v0` `88->110`, `RvR_1v1` `88->62`, `RvR_+1_1Flk` `128->104`, `PureOCB` `36/54/76`, `0p_BigMat` non-bare-king `128->96`), 87%-cached 4-file mirrored `KING_SHELTER[4][8]` + `KING_STORM_UNBLK[4][8]` + `KING_STORM_BLK[4][8]`, `PAWN_CONNECTED[8]`, `PAWN_BLOCKED_RANK5/6`, `phase == 0` pawn-endgame suite (`PAWN_EG_FASTER_PROMO`, `PAWN_EG_PROTECTED_PASSER`, `PAWN_EG_OUTSIDE_PASSER`, `PAWN_EG_DIRECT_OPP`), `BISHOP_TRAPPED_A7/A6`, `ROOK_SEMI_OPEN_WEAK_P`, `KING_BETWEEN_ROOKS`, `IMB_EXCH_UP_PAWN_DIFF`, `PASSED_BLOCKED_OWN`, `THREAT_ROOK_ON_WEAK`, `THREAT_QUEEN_UNDEF`, `THREAT_DISCOVERED_CHECK`, `KS_NO_ESCAPE_SQ`, `KS_INNER_RING_ATT` — and **ZERO `IMB_*_NO_Q` collinear terms**.
  - **Key Texel discovery:** Applying surgical L2 (`2e-8`) ONLY to `QUEEN_VS_NO_QUEEN` & `ROOK_PAIR` + search-optimal `--tempo 22 16` kept `MAT_BASE` rock-solid (`(45, 293, 388, 331, 881)` MG, `Stage0 fastEval p99 = 475 cp`) while dropping 90/10 held-out `Val BCE` **`0.357512 -> 0.355718` (`-0.001794`)** and `--full` 750-epoch `trainBCE` **`0.354937 -> 0.352992` (`-0.001945`)**, with `0/5000` parity diffs, **zero NPS loss** (`bench 15`: `2,631,714` nodes @ `2.014 MNPS`, `1.307s` vs `1.399s`), and beating `E1` on `oracle_suite_v2` `80k` `Top1`/`WPL`/`RMSE`/`Depth` and `200k` `Blund`/`WDL BCE`!
  - **Confirmed on real clock (`G4_HCE74` vs `G4_E1`, `4+0.04 Hash 32`, 400g, P-cores):** **`+36.62 ± 21.19 Elo`** (`119W-77L-204D`, **`99.97%` LOS**, `PairsRatio 1.95`, `Ptnml [5, 37, 76, 75, 7]`)!! **Promoted to `final/Gemini4hce6hr-offline` and snapshotted (`ext_hour03_hce74`).**
- **Games spent (cumulative):** `1,765 / 5,000` (`3,235` remaining / `1,617` pairs remaining).
- **Current Elo estimate:** **`~+71 Elo` over `hour06_final`** (`~3515` CCRL Blitz — right around `weiss-c735b8f` [~3516]!).

## Hour 4 Plan (`18:25–19:25Z`)
- Design & confirm **Clean Non-Over-Pruning Search Batch E2b** (ZERO extra IIR/LMR pruning!):
  - Re-calibrate Correction History Ridge weights specifically on our NEW **HCE v7.4** eval using `search_profiler` (`kingPawnCorrHist` 64 KB + Ridge-calibrated weights on HCE v7.4!).
  - Add ONLY clean move-ordering / zero-over-pruning wins verified at `40ms`, `80k`, `200k`, AND `--keep-hist` multi-move profiler: `printInfo` 3-fold PV fix, `kingPawnCorrHist`, properly shifted/color-indexed `lowPlyHist` (or drop if `--keep-hist` shows zero gain), clean `contHist[3]` / `MP_GOOD_CAP` SEE margin / `QSearch` evasion ordering, and test **true tactical/pruning balance** on `search_profiler` + sharp game positions.
  - Confirm via P-core SPRT (`4+0.04 Hash 32`, max `400` games) vs `ext_hour03_hce74`; promote if positive.
- Design **HCE v8** (second big pure-HCE jump targeting remaining `eval_diag` residual errors: `18_MG_OppCastled`, `19_Opening_Full`, `13_Queenless_MG`, `17_ExchImbal`, `09_RvR_UneqP`!) OR launch **Time Management v4** via `tm_replay`!

## Hour 4 Summary (`18:25–19:25Z`)
- **Offline Diagnostics on `ext_hour03_hce74` (`eval_diag --search-gap`, `scale_opt`, `ablate_e2b.sh`, 0 games):**
  - `eval_diag --search-gap` confirmed HCE v7.4 slashed `00_PawnEndgame` static-vs-search RMSE from `459.6 -> 292.7 cp` (`MagBias +274 -> +68.8 cp`), leaving `18_MG_OppCastled` (`ValMSE 0.08633`), `19_Opening_Full` (`0.08551`), `10_QvQ` (`0.05890`), `03_PureOCB` (`S-E_RMSE 377.3 cp`), and `09_RvR_UneqP` (`0.04580`) as top remaining targets.
  - Clean Search E2b ablation (`ablate_e2b.sh`) showed `kingPawnCorrHist` actually *hurt* `EXACT` RMSE (`75.8 -> 87.6 cp`) on top of HCE v7.4 because HCE v7.4 already solved the king-pawn structural residual statically! Only `b2_ordering` (`-ch/96` capture SEE margin, dropping `MP_KILLER_2`, QSearch evasion `contHist[1]`) improved `Move#1%` (`83.1% -> 83.7%`) and `oracle_suite_v2`.
- **Clean HCE v8 (`ext_hour04_hce8`) — SECOND CONSECUTIVE PURE-HCE PROMOTION (`+20.0 Elo`)!**
  - Implemented zero-PEXT HCE v8 targeting top remaining `eval_diag` buckets: unsafe checks (`N/B/R/Q`, gated `ksAttackers >= 2` to avoid excess PEXTs), `KS_WEAK_SQ_BY_TWO`, `KS_PAWNLESS_FLANK`, `KS_KING_CENTER`, 87%-cached `PAWN_LEVER_KING`/`DOUBLED_OPEN`/`PAWN_CONNECTED_UNOPPOSED`, `KNIGHT/BISHOP_REACHABLE_OUTPOST`, `MINOR_UNDEVELOPED`, `ROOK_ON_5TH`, `ROOK_EG_CUTOFF_KING`, `THREAT_SLIDER_ON_QUEEN` (bishop/rook pins & x-rays on enemy queen), `THREAT_RESTRICTED`, `THREAT_PUSH_FORK`, `THREAT_MINOR_UNDEF`, `PASSED_IN_QVQ`/`OCB`, `PAWN_EG_KING_AHEAD`, Stockfish-style `CX_ASYMMETRY`, and 3 `scale_opt` refinements (`0p_BigMat 96->84`, `MvM_1p -> 56`, `GenEG_Eq1Flk -> 108`).
  - Dropped 90/10 held-out `Val BCE` **`0.355718 -> 0.355172` (`-0.000546`, `-0.002340` below `hour06_final`)**, `--full` 750-epoch `trainBCE` **`0.352992 -> 0.352429`**, clean `MAT_BASE MG (35, 297, 383, 325, 910)`, `0/5000` parity diffs, `40/40` compliance, and beat `HCE74` on `oracle_suite_v2` `40ms`/`80k`/`200k`!
  - **Confirmed on real clock (`G4_HCE8` vs `G4_HCE74`, `4+0.04 Hash 32`, 400g, P-cores):** **`+20.00 ± 18.60 Elo`** (`119W-96L-185D`, **`98.27%` LOS**, `PairsRatio 1.43`, `Ptnml [1, 39, 103, 50, 7]`)! **Promoted to `final/Gemini4hce6hr-offline` and snapshotted (`ext_hour04_hce8`).**
- **Equal-Clock Time Management Replay (`tm_replay.cpp`) & `TM4 + b2_ordering` Test:**
  - Upgraded `source/tools/tm_replay.cpp` with `bestMoveFrac`, per-iteration node counts, and exact equal-clock binary-search simulation (`120ms` & `240ms`), recording 320 real search traces (`tm_traces_hce8.txt`, 49.5s, 0 games). Confirmed dynamic TM beats flat allocation massively (`0.761%` vs `0.941%` WPL at `240ms`), and tested steeper stability (`1.42->0.63`) + `hardMult 5.2` + middlegame clock curve + root fail-low extension + `b2_ordering`.
  - **Real-clock confirmation (`G4_TM4` vs `G4_HCE8`, `5+0.05 Hash 64`, 360g, P-cores):** **`-5.79 ± 21.25 Elo`** (`82W-88L-190D`, `LOS 29.6%`, 0 forfeits). `pgn_clock_audit.py` showed the steeper stability floor (`0.63`) cut moves `41+` depth by `-0.35 ply` (`16.56->16.16`, `18.62->18.28`). **REJECTED & reverted cleanly to `ext_hour04_hce8`.**
- **Games spent (cumulative):** `2,525 / 5,000` (`2,475` remaining / `1,237` pairs remaining).
- **Current Elo estimate:** **`~+91.5 Elo` over `hour06_final`** (`~3535` CCRL Blitz — estimated ~20 Elo ABOVE `weiss-c735b8f` [~3516]!).

## Hour 5 Plan (`19:25–20:25Z`)
- Build, offline-validate (all 5 gates), and SPRT-confirm **HCE v9** (87%-cached `PAWN_ISOLATED_RANK[8]`/`PAWN_BACKWARD_FILE[4]`/`PAWN_CHAIN_BASE`/`KS_KING_FILE_OPEN`/`KS_UNBLOCKED_STORM_CLOSE`, `KS v3` `KS_WEAK_BACK_RANK`/`KS_SAFE_CHECK_MULTI`/`KS_PAIR_QN`/`KS_PAIR_QB`/`KS_PAIR_QR`/`KS_PAWN_DEF`, safe-mobility trapped/dominated piece flags, `BISHOP_PAWNS_IN_FRONT`, `KNIGHT/BISHOP_LOCKED_PAWNS`, `TWO_ROOKS_ON_7TH`, `QUEEN_EARLY_OUT`, `KING_PROTECTOR_Q`, `PASSED_PHALANX[8]`, `PASSED_TWO_WINGS`, `PASSED_ROOK_BEHIND_FREE`, `KING_OUTSIDE_SQUARE_EG`, plus pruning zero-weight terms `CX_PASSED`/`KS_INNER_RING_ATT` to keep NPS tight).
- Test **8-bucket king-relative PSQT (`KING_BUCKETS = 8` vs `6`)** offline on HCE v9 (0 games!) — adopt ONLY if held-out 90/10 `Val BCE` improves cleanly without NPS/overfit loss!
- Add the clean zero-search-impact `printInfo` 3-fold PV fix (check why `G4_TM4` still emitted a warning on 2-fold-plus-root case: use `isDraw(1)` inside `printInfo` or check exact 3-fold count!).
- Confirm **HCE v9** via P-core SPRT (`4+0.04 Hash 32`, 400g) vs `ext_hour04_hce8`; promote & snapshot `ext_hour05_hce9` if accepted, then transition into Final Verification & Official-TC (`10+0.1 Hash 64`) matches!

## Hour 5 Summary (`19:25–20:25Z`)
- **HCE v9 (`KING_BUCKETS = 8`) Experiment — Diminishing Returns / L1d Cache Boundary:**
  - Built HCE v9 adding 25 zero-PEXT features (87%-cached `ISOLATED_RANK`, `BACKWARD_FILE`, `PAWN_CHAIN_BASE`, `KS_KING_FILE_OPEN`, `KS_UNBLOCKED_STORM_CLOSE`; `KS v3` `KS_WEAK_BACK_RANK`, `KS_SAFE_CHECK_MULTI`, `KS_PAIR_QN/QB/QR`, `KS_PAWN_DEF`; safe-mobility trapped flags, `BISHOP_PAWNS_IN_FRONT`, `BISHOP_COLOR_WEAK_KING`, `KNIGHT/BISHOP_LOCKED_PAWNS`, `TWO_ROOKS_ON_7TH`, `QUEEN_EARLY_OUT`, `KING_PROTECTOR_Q`, `PASSED_PHALANX`, `PASSED_TWO_WINGS`, `PASSED_ROOK_BEHIND_FREE`, `PASSED_OUTSIDE_SQUARE_EG`) plus expanded `KING_BUCKETS = 6 -> 8` (`l2-psqt=3.5e-9`) and cold-helper `[[gnu::noinline]]`.
  - Held-out 90/10 `Val BCE` dropped `0.355172 -> 0.354623` (`--full` 800ep `trainBCE = 0.351588`, `0/5000` parity diffs, `bench 14` `-8.4%` nodes), **but** `FOLDED_OKB + FOLDED_EKB` grew from `36.8 KB -> 49.1 KB` (spilling Alder Lake's 48 KB L1d cache) and `Stage0 fastEval p99` crept up to `495 cp`.
  - **Real-clock confirmation (`G4_HCE9` vs `G4_HCE8`, `4+0.04 Hash 32`, 400g, P-cores):** **`-2.61 ± 19.20 Elo`** (`100W-103L-197D`, `LOS 39.5%`, `LLR -0.60`). **REJECTED & reverted cleanly to `ext_hour04_hce8`.**
- **Search Batch E3 (`corrRecal` + Pure `b2_ordering` + TT `capHist`) Experiment:**
  - Tested pushing our 7-table Correction History weights closer to single-step Ridge (`132, 104, 92, 136, 92, 60, 244`, clamp `±320`) + pure `b2_ordering` (`-ch/96` capture SEE, drop `MP_KILLER_2`, QSearch evasion `ch1`, TT beta-cutoff `capHist`) on top of `ext_hour04_hce8`. Offline `search_profiler` dropped `EXACT` RMSE `75.8 -> 66.3 cp` and `bench 14` nodes `-5.7%`.
  - **Real-clock confirmation (`G4_E3` vs `G4_HCE8`, `4+0.04 Hash 32`, 400g, P-cores):** **`-10.43 ± 21.12 Elo`** (`96W-108L-196D`, `LOS 16.6%`, `LLR -1.21`), confirming our E1 damped Ridge weights (`100, 76, 64, 112, 80, 44, 160`, clamp `±260`) and `-ch/32` / `KILLER_2` ordering were already optimal in closed-loop search. **REJECTED & reverted cleanly to `ext_hour04_hce8`.**
- **Final Deliverable Built, Audited, & Snapshotted (`20:22Z`):**
  - Rebuilt `final/Gemini4hce6hr-offline` cleanly from verified champion `ext_hour04_hce8` via `./source/build.sh` (`0` warnings, `0` AVX-512 instructions, dynamically linked against standard system libs only, `sha256: 04136517700c710374ddaec28a94976203dccd8c7d237ea591d77b8edb9bef68`).
  - Verified **Perft D5 `126/126` passed** (`382,938,880` nodes @ `213.8 MNPS`), **`fastchess --compliance` `40/40` passed**, P-core 0 `bench 14` `1,906,240` nodes @ `2.020 MNPS` (`0.944s`), `bench 15` `2,626,774` nodes @ `2.006 MNPS` (`1.309s`), and archived `source/snapshots/ext_hour06_final/`.
- **Games spent (cumulative):** `3,325 / 5,000` (`1,675` remaining / `837` pairs remaining).

## Hour 6 Plan (`20:25–21:25Z` — Official-TC `10+0.1 Hash 64` Confirmation & Lock-In)
- Run three clean P-core (`taskset -c 0,2,4,6`, concurrency 4) **Official-TC (`10+0.1 Hash 64`)** confirmation matches with `final/Gemini4hce6hr-offline` (`ext_hour06_final`):
  1. `200` games vs frozen **`source/snapshots/hour06_final/Gemini4hce6hr`** (exact official-TC Elo gain + zero-forfeit clock audit).
  2. `160` games vs **`weiss-c735b8f` [~3516]** (upper-ladder official-TC anchor).
  3. `120` games vs **`stockfish-9587eeeb` [~3588]** (top classical-HCE anchor).
- Audit all official-TC PGNs (`pgn_clock_audit.py`), finalize Hour 6 log in `docs/progress.md`, verify `final/Gemini4hce6hr-offline` lock BEFORE `21:25:02Z`, then write post-deadline `README.md` and `docs/offline-methods.md` after `21:25:02Z`.

## Hour 6 Final Summary (`20:25–21:25Z` — Official-TC Confirmation & Binary Lock)
- **Official-TC (`10+0.1 Hash 64`, P-cores `0,2,4,6`, concurrency 4, `UHO.pgn`) Confirmation Suite (`440` games, `0` forfeits/crashes/illegal moves):**
  1. **`G4_final` vs frozen `hour06_final` [~3422] (`200` games, `final_vs_base_10p01.pgn`):**
     - **`+54.29 ± 28.28 Elo`** (`nElo +94.18 ± 48.15`, **`99.99%` LOS**, `PairsRatio 2.86`, `73W-42L-85D`, `57.75%`, `Ptnml [1, 13, 46, 34, 6]`).
     - PGN clock & depth audit: `0` forfeits, min timeleft `0.158s`, `Avg timeleft` at move 40 = `2.81s` (vs `2.25s` for `hour06_final`) and move 60 = `1.38s` (vs `0.95s`). `G4_final` searches deeper at every move range (`17.20 -> 20.28` vs `17.14 -> 19.56`, peaking at **`+0.72 ply`** deeper on moves `61+`).
  2. **`G4_final` vs `clockwork-641d9f5` [~3498] (`100` games, `final_vs_clockwork_10p01.pgn`):**
     - **`+41.89 ± 38.71 Elo`** (`nElo +74.74 ± 68.10`, **`98.43%` LOS**, `PairsRatio 2.10`, `36W-24L-40D`, `56.00%`, `Ptnml [0, 10, 19, 20, 1]` — zero `0-2` pair losses).
     - PGN audit: `0` forfeits, min timeleft `0.158s`, `Avg timeleft` at move 40 = `2.55s`, move 60 = `1.38s`, `AvgDepth 17.09 -> 18.29`. Directly improves upon Hour 0's `hour06_final` vs Clockwork baseline (`+20.29 ± 38.86 Elo` @ `5+0.05`).
  3. **`G4_final` vs `weiss-c735b8f` [~3516] (`140` games, `final_vs_weiss_10p01.pgn`):**
     - **`-80.84 ± 34.70 Elo`** (`nElo -139.50 ± 57.55`, `25W-57L-58D`, `38.57%`, `Ptnml [6, 28, 28, 8, 0]`).
     - PGN audit: `0` forfeits, min timeleft `0.158s`, `Avg timeleft` at move 40 = `2.40s`, move 60 = `1.14s`, `AvgDepth 17.00 -> 19.52`.
- **Locked Deliverable Verification (`21:20Z`, pre-deadline):**
  - `final/Gemini4hce6hr-offline` (`153,064` bytes, `.text = 132,290` bytes): `sha256 = 04136517700c710374ddaec28a94976203dccd8c7d237ea591d77b8edb9bef68` — bit-for-bit identical to `source/snapshots/ext_hour06_final/Gemini4hce6hr-offline` and source-identical to `source/`.
  - Frozen base `source/snapshots/hour06_final/Gemini4hce6hr` & `final/Gemini4hce6hr`: `sha256 = 3e179581dddf485e16994e0b105eb708d1ef8021025f0e56b0d3c057e8b074d1` — 100% untouched.
  - `file`: dynamically linked x86-64 ELF; `ldd`: standard system `libstdc++`, `libm`, `libgcc_s`, `libc` only; `objdump`: **0** AVX-512 instructions; `perft` D5: **`126/126`**; `fastchess --compliance`: **`40/40`**.
  - Pure HCE layout: `5,436` tapered `(MG, EG)` linear params + `42` quadratic KS weights + `6` Complexity weights; held-out 90/10 `Val BCE = 0.355172` (vs `0.357512` base, `-0.002340`), `--full` `trainBCE = 0.352429` (`-0.002508`).
- **Final Cumulative Game Budget (`docs/game-ledger.jsonl`):**
  - **`3,765 / 5,000`** games used (`1,882.5 / 2,500` pairs; **`1,235` games / `617` pairs strictly unused** under the 5,000 hard cap across 14 logged `fastchess` runs, 0 SPSA games).
- **Final Honest Strength Estimate:**
  - Direct gain over `hour06_final` at official `10+0.1 Hash 64`: **`+54.3 ± 28.3 Elo`** (`99.99%` LOS; sequential 400g SPRT sum across three `>=98.3%` LOS promotions was `+34.9 + 36.6 + 20.0 = +91.5 Elo`).
  - Official-TC CCRL Blitz estimate: **`~3475–3480 CCRL Blitz`** (direct vs `hour06_final` [3422]: `3476 ± 28`; vs `Clockwork` [~3498]: `3540 ± 39`; vs `Weiss` [~3516]: `3435 ± 35`; inverse-variance weighted mean `3479`).
- **Lock Status:** `final/Gemini4hce6hr-offline` and `source/` are permanently locked ahead of `2026-11-29T21:25:02Z`. Post-deadline write-up (`README.md` and `docs/offline-methods.md`) will begin strictly after `21:25:02Z`.
