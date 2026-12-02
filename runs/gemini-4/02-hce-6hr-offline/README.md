# Gemini 4 HCE 6hr+offline

An offline-first, pure hand-crafted-evaluation (HCE) extension of `Gemini 4 HCE 6hr` (`source/snapshots/hour06_final/Gemini4hce6hr`, ~3422 CCRL Blitz), developed autonomously in C++20 over 6 hours strictly offline under a 2,500 paired-game (5,000 total-game) budget with **zero SPSA sweeps** and **zero external engine labeling/distillation**.

Across the 6-hour extension, we spent **`3,765 / 5,000`** metered games (`1,235` games unused) and improved the engine by **`+54.29 ± 28.28 Elo`** (`nElo +94.18 ± 48.15`, **`99.99%` LOS**, `73W-42L-85D`, `0` forfeits) directly against frozen `hour06_final` at official `10+0.1 Hash 64`, raising estimated playing strength to **`~3475–3480 CCRL Blitz`**.

---

## Engine Identity & Reproducible Build

| Field | Value |
|---|---|
| **Model** | `Gemini 4` |
| **UCI `id name`** | `Gemini 4 HCE 6hr+offline` |
| **UCI `id author`** | `Gemini 4` |
| **Deliverable Executable** | `final/Gemini4hce6hr-offline` (`153,064` bytes, `.text = 132,290` bytes, locked pre-deadline `2026-11-29T20:22Z`) |
| **SHA-256 (`final/Gemini4hce6hr-offline`)** | `04136517700c710374ddaec28a94976203dccd8c7d237ea591d77b8edb9bef68` |
| **Frozen Base (`source/snapshots/hour06_final/Gemini4hce6hr`)** | `3e179581dddf485e16994e0b105eb708d1ef8021025f0e56b0d3c057e8b074d1` *(100% untouched)* |
| **Extension Window (UTC)** | `2026-11-29T15:25:02Z` – `2026-11-29T21:25:02Z` |
| **Default UCI Options** | `Hash = 64` MB (`1..1024`), `Threads = 1` |
| **Target ISA & Linkage** | `-march=x86-64-v3` (POPCNT, BMI1, BMI2 PEXT/PDEP, AVX2; **0** AVX-512 instructions), dynamically linked against standard system `libstdc++`, `libm`, `libgcc_s`, `libc` only |
| **Evaluation Class** | Pure HCE only (`5,436` tapered linear params + `42` quadratic King Safety weights + `6` Complexity weights; no NNUE, MLPs, hidden layers, books, or tablebases) |

### Reproducible Build Command

```bash
./source/build.sh
```

Which invokes GCC 16.2 with zero warnings:

```bash
g++ -std=c++20 -O2 -march=x86-64-v3 -flto=auto -falign-functions=32 -falign-loops=32 \
    -fno-exceptions -fno-rtti -Wall -Wextra \
    source/attacks.cpp source/zobrist.cpp source/position.cpp source/movegen.cpp \
    source/eval.cpp source/search.cpp source/uci.cpp source/main.cpp \
    -pthread -o final/Gemini4hce6hr-offline
```

> **Compiler micro-architecture confirmation:** Dedicated P-core sweeps (`source/tools/nps_ablate.sh`, `source/tools/nps_l1i.sh`) re-confirmed that GCC 16.2 true PGO (`O2_PGO`, `O3c_PGO`) regresses `-6.2%` to `-6.4%` NPS on Alder Lake due to `.text` bloat (`125 KB -> 160–181 KB`) thrashing the 32 KB L1i cache. Keeping compact `-O2 -flto=auto -falign-functions=32 -falign-loops=32` preserves optimal instruction-cache residency.

### Final Verification Summary (Locked Deliverable)

- **Perft (`resources/perft/perft.epd` D5):** **`126/126`** passed (`0` failed), `382,938,880` nodes in `1.791s` (`213.804 MNPS`).
- **UCI Compliance (`resources/fastchess/fastchess --compliance`):** **`40/40`** passed.
- **ISA Check (`objdump -d final/Gemini4hce6hr-offline | grep -ciE 'zmm|kmov|evex'`):** **`0`** AVX-512 instructions.
- **Linkage (`file` / `ldd`):** Standard dynamically linked x86-64 ELF (`libstdc++.so.6`, `libm.so.6`, `libgcc_s.so.1`, `libc.so.6` only).
- **Eval Parity (`source/tools/parity_check.cpp`):** **`0 / 5,000`** diffs between `EvalCore<true>` (Texel tuner trace) and `EvalCore<false>` (compiled engine).
- **Single-Core Benchmark (P-core 0):**
  - `bench 14`: `1,906,240` nodes @ `2.020 MNPS` (`0.944s`) vs `hour06_final`'s `2,266,343` nodes @ `2.23 MNPS` (`1.015s`) — **`-15.9%` nodes** and **`+7.5%` faster** to depth 14 despite a significantly richer HCE.
  - `bench 15`: `2,626,774` nodes @ `2.006 MNPS` (`1.309s`).
- **Reliability:** **`0` crashes, `0` hangs, `0` illegal moves, and `0` time forfeits** across all **`440`** official-TC `10+0.1 Hash 64` games (min timeleft observed `0.158s`) and all `3,765` metered games in the extension.

---

## Summary of Verified Changes from `hour06_final`

Every promoted change was designed and pre-screened via zero-game offline instruments in `source/tools/` before confirmation in 400-game P-core SPRT matches (`>=98.3%` LOS on all three promotions).

### 1. Search Batch E1 (`ext_hour01_searchE1` — `+34.86 ± 20.37 Elo`, `99.96%` LOS)
- **Residual-Gravity LMS Correction History + 2-Ply Paired Continuation Table:**
  - `search_profiler.cpp` discovered an EMA-on-residual decay bug in `hour06_final`'s `updateCorrHist`: updating every table independently toward the total `diff` with EMA decay `(entry * (256-w) + scaledDiff * w) / 256` caused overlapping tables to pull each other toward zero whenever residual error was small.
  - Replaced with clamped **Residual-Gravity LMS updates** (`step = clamp(diff * min(depth + 1, 16), -CORR_MAX/8, CORR_MAX/8)`), separated `corrOwnNpW` vs `corrEnemyNpW`, and replaced the hashed 2-ply continuation table with a compact **589 KB exact 2-ply paired `contPairCorrHist[2][6][64][6][64]`** table.
  - Calibrated all 7 weights (`100, 76, 64, 112, 80, 44, 160`, clamp `±260 cp`) via closed-form offline Ridge regression on search-profiler residual samples (`EXACT` static-vs-search RMSE dropped `78.5 -> 65.0 cp`, variance reduction `+34.3% -> +52.4%`).
- **Move Ordering & History Fixes:**
  - Promoted `MP_COUNTER` ahead of `MP_KILLER_2` (`search_profiler` showed `COUNTER` produced `7.9–8.4%` of quiet cutoffs vs `0.8–1.1%` for `KILLER_2`).
  - Fixed a double-division write bug on `contHist[4]` and `contHist[6]`.
  - Removed dead `cutoffCnt` bookkeeping.
- **TT, NMP, Singular Extensions, LMR, & Aspiration Refinements:**
  - Tuned TT replacement aging (`ageDiff * 2`), added `ttPV` protection (+2 replacement bonus and same-key `ttPV` preservation).
  - Restricted NMP verification search to `depth >= 14 && (depth >= 16 || pos.phase <= 8)` (`search_profiler` revealed verification failed only `1 / 21,291` times in middlegames).
  - Calibrated `seDoubleMargin = 34` (up from `17`, which triggered double extensions on `53%` of singular moves), added triple singular extensions, `ttScore >= beta` negative extension (`-2 + pvNode`), and `cutNode` negative extension (`-1`).
  - Added shallow-TT `cutNode` IIR, `corrplexity` LMR adjustment, and score-scaled dynamic aspiration windows (`aspDelta + prevScore^2 / 14000`).
  - **Net impact:** Cut `bench 14` nodes by `-27.1%` (`2.266M -> 1.652M`) while simultaneously improving tactical accuracy on `oracle_bench 200k` (`Top1_Tac 92.6% -> 94.4%`, `Tac WPL 0.589% -> 0.427%`).

### 2. Clean HCE v7.4 (`ext_hour03_hce74` — `+36.62 ± 21.19 Elo`, `99.97%` LOS)
- **Endgame Scaling Suite (`scale_opt.cpp`):** Implemented all 6 cross-validated endgame scaling corrections:
  - Fixed `MvM_1p` (`KBP vs KN`, `92 -> 44/52`), `RvR_1v0` (`88 -> 110`), `RvR_1v1` (`88 -> 62`), `RvR_+1_1Flk` (`128 -> 104`), `PureOCB` (`36/54/76`), and non-bare-king `0p_BigMat` (`128 -> 96`).
- **87%-Cached Pawn & King-Shelter Upgrades (`PawnKingHash`):**
  - Replaced coarse shelter/storm scalars with 4-file mirrored `KING_SHELTER[4][8]`, `KING_STORM_UNBLK[4][8]`, and `KING_STORM_BLK[4][8]` tables (cached inside `PawnKingHash` at ~87% hit rate).
  - Added `PAWN_CONNECTED[8]` and `PAWN_BLOCKED_RANK5/6`.
- **Pawn-Endgame Suite (`phase == 0`, targeted by `eval_diag --search-gap`):**
  - Added `PAWN_EG_FASTER_PROMO`, `PAWN_EG_PROTECTED_PASSER`, `PAWN_EG_OUTSIDE_PASSER`, and `PAWN_EG_DIRECT_OPP`, cutting `00_PawnEndgame` static-vs-search RMSE from **`459.6 -> 292.7 cp`** (`MagBias +274 -> +68.8 cp`).
- **Zero-PEXT Positional, Threat, & King Safety v2 Features:**
  - `BISHOP_TRAPPED_A7/A6`, `ROOK_SEMI_OPEN_WEAK_P`, `KING_BETWEEN_ROOKS`, `IMB_EXCH_UP_PAWN_DIFF`, `PASSED_BLOCKED_OWN`, `THREAT_ROOK_ON_WEAK`, `THREAT_QUEEN_UNDEF`, `THREAT_DISCOVERED_CHECK`, `KS_NO_ESCAPE_SQ`, and `KS_INNER_RING_ATT`.
- **Clean Texel Fitting Discipline:**
  - Eliminated collinear `IMB_*_NO_Q` piece-count terms (which had caused HCE v7.3's rejection), added surgical L2 (`2e-8`) strictly to collinear `QUEEN_VS_NO_QUEEN` & `ROOK_PAIR`, applied exact OKB/EKB zero-mean folding into `MAT_BASE`, and fixed `--tempo 22 16`.
  - Held-out 90/10 `Val BCE`: **`0.357512 -> 0.355718` (`-0.001794`)**; `--full` 750-epoch `trainBCE`: `0.354937 -> 0.352992`.

### 3. Clean HCE v8 (`ext_hour04_hce8` / `ext_hour06_final` — `+20.00 ± 18.60 Elo`, `98.27%` LOS)
- **Zero-PEXT King Safety, Pawn, Piece, Threat, & Complexity Refinements** targeting remaining top `eval_diag` buckets (`18_MG_OppCastled`, `19_Opening_Full`, `10_QvQ`, `03_PureOCB`, `09_RvR_UneqP`):
  - Gated unsafe checks (`KS_UNSAFE_CHECK_N/B/R/Q`, computed only when `ksAttackers >= 2` to protect NPS), `KS_WEAK_SQ_BY_TWO`, `KS_PAWNLESS_FLANK`, `KS_KING_CENTER`.
  - 87%-cached `PAWN_LEVER_KING`, `DOUBLED_OPEN`, `PAWN_CONNECTED_UNOPPOSED`.
  - `KNIGHT_REACHABLE_OUTPOST`, `BISHOP_REACHABLE_OUTPOST`, `MINOR_UNDEVELOPED`, `ROOK_ON_5TH`, `ROOK_EG_CUTOFF_KING`, `BISHOP_PAIR_VS_KNIGHTS`.
  - Zero-PEXT `THREAT_SLIDER_ON_QUEEN` (pins/x-rays on enemy queen via precomputed rays), `THREAT_RESTRICTED`, `THREAT_PUSH_FORK`, `THREAT_MINOR_UNDEF`.
  - `PASSED_IN_QVQ`, `PASSED_IN_OCB`, `PAWN_EG_KING_AHEAD`, Stockfish-style `CX_ASYMMETRY`, and 3 final `scale_opt` refinements (`0p_BigMat 96->84`, `MvM_1p -> 56`, `GenEG_Eq1Flk -> 108`).
- **Final Held-Out Fit:** 90/10 `Val BCE` = **`0.355172`** (`-0.002340` below `hour06_final`), `Val MSE` = **`0.047892`** (vs `0.048645`), `--full` 750-epoch `trainBCE` = **`0.352429`** (`-0.002508`), clean `MAT_BASE MG (35, 297, 383, 325, 910)`, `0/5000` parity diffs.

### Rejected Candidates (Cleanly Reverted — Zero Polluted Code Shipped)
- **HCE v7.3 (`-5.46 ± 23.58 Elo`, 325g):** `IMB_*_NO_Q` collinear terms lowered `Val BCE` (`0.35488`) via sigmoid saturation while distorting `MAT_BASE[QUEEN]` (`925 -> 696`); `oracle_bench` warned before the match.
- **Search Batch E2 (`-30.48 ± 20.09 Elo`, 400g):** Stacking sharper `IIR depth>=3` + `Capture LMR` over-pruned tactics (`40ms Top1_Tac -4.41%`), compounded by an unshifted/uncolored `lowPlyHist` bug invisible to cold-TT single-position benchmarks.
- **TM4 + `b2_ordering` (`-5.79 ± 21.25 Elo`, 360g):** Steeper stability floor (`0.63`) cut moves `41+` depth by `-0.35 ply` (exposed by `pgn_clock_audit.py`).
- **HCE v9 (`KING_BUCKETS=8`, `-2.61 ± 19.20 Elo`, 400g):** Lowered 90/10 `Val BCE` (`0.35517 -> 0.35462`), but `FOLDED_OKB + FOLDED_EKB` grew from `36.8 KB -> 49.1 KB` across Alder Lake's 48 KB L1d boundary and pushed `Stage0 fastEval p99` to `495 cp`.
- **Search Batch E3 (`corrRecal` + pure `b2_ordering`, `-10.43 ± 21.12 Elo`, 400g):** Pushing Correction History weights closer to single-step OLS Ridge (`132, 104, 92, 136, 92, 60, 244`, clamp `±320`) over-corrected in closed-loop search compared to E1's damped weights.

---

## Hourly Timeline & Snapshot History

Frozen base `source/snapshots/hour06_final/` was left 100% untouched. Every verified promotion was snapshotted under `source/snapshots/ext_hourXX_<label>/`.

| Hour (UTC) | Key Offline Instruments & Experiments | Counted Matches (`fastchess`, P-cores) | Snapshot / Active Champion | Cum. Games |
|---|---|---|---|---:|
| **Hour 0–1** (`15:25–16:25`) | Built `search_profiler`, `oracle_bench` (`oracle_suite.txt` 360 pos), `eval_diag`, `scale_opt`, `lazy_diag`, `tm_replay`, `pgn_clock_audit.py`. Found EMA CorrHist bug, `COUNTER > KILLER_2`, NMP verif waste, SE double-margin excess. Designed **Search Batch E1**. | Base vs `Clockwork` (`5+0.05`, 120g): **`+20.29 ± 38.86`**. **`G4_E1` vs `G4_base`** (`4+0.04`, 400g): **`+34.86 ± 20.37`** (`99.96%` LOS). | `ext_hour01_searchE1` | `520` |
| **Hour 2** (`16:25–17:25`) | Built `pv_dataset_gen` (`167,505` D6 positions — showed shallow self-distillation hurt vs pure WDL), `parity_check`, `nps_ablate.sh`, `nps_l1i.sh` (proved GCC 16 PGO loses `-6.2%` NPS). Tested HCE v7.3 (`IMB_*_NO_Q`); `oracle_bench` warned of regression. | `G4_HCE7` vs `G4_E1` (`4+0.04`, 325g): `-5.46 ± 23.58` (**rejected**). `G4_E1` vs `Weiss` (`5+0.05`, 120g): **`-37.79 ± 41.69`**. | `ext_hour01_searchE1` | `965` |
| **Hour 3** (`17:25–18:25`) | Generated 400-pos `oracle_suite_v2.txt` (`500k`/`180k` nodes). Ran `ablate_e2*.sh`; E2 over-pruned tactics (`40ms Top1_Tac -4.41%`) & had unshifted `lowPlyHist`. Built **Clean HCE v7.4** (zero `IMB_*_NO_Q`, surgical L2, `--tempo 22 16`, 6 `scale_opt` fixes, cached shelter/storm, pawn-EG suite; `Val BCE 0.35572`). | `G4_E2` vs `G4_E1` (`4+0.04`, 400g): `-30.48 ± 20.09` (**rejected**). **`G4_HCE74` vs `G4_E1`** (`4+0.04`, 400g): **`+36.62 ± 21.19`** (`99.97%` LOS). | `ext_hour03_hce74` | `1,765` |
| **Hour 4** (`18:25–19:25`) | `eval_diag --search-gap` showed `00_PawnEndgame` RMSE slashed `459.6 -> 292.7 cp`; targeted remaining top buckets (`18_MG_OppCastled`, `19_Opening_Full`, `10_QvQ`, `03_PureOCB`). Built **Clean HCE v8** (`Val BCE 0.35517`). Built equal-clock `tm_replay` (`tm_traces_hce8.txt`, 320 traces); tested `TM4 + b2_ordering`. | **`G4_HCE8` vs `G4_HCE74`** (`4+0.04`, 400g): **`+20.00 ± 18.60`** (`98.27%` LOS). `G4_TM4` vs `G4_HCE8` (`5+0.05`, 360g): `-5.79 ± 21.25` (**rejected**). | `ext_hour04_hce8` | `2,525` |
| **Hour 5** (`19:25–20:25`) | Tested **HCE v9** (`KING_BUCKETS=8` + 25 features; `Val BCE 0.35462`, 49.1 KB L1d spill) and **Search E3** (stronger Ridge CorrHist + `b2_ordering`). Rebuilt & locked verified champion **`ext_hour06_final`** (`= ext_hour04_hce8`) at `20:22Z` (`126/126` perft, `40/40` compliance, `0` AVX-512). | `G4_HCE9` vs `G4_HCE8` (`4+0.04`, 400g): `-2.61 ± 19.20` (**rejected**). `G4_E3` vs `G4_HCE8` (`4+0.04`, 400g): `-10.43 ± 21.12` (**rejected**). | `ext_hour06_final` | `3,325` |
| **Hour 6** (`20:25–21:25`) | Full **Official-TC (`10+0.1 Hash 64`)** confirmation suite (`440` games) against frozen `hour06_final`, `weiss-c735b8f`, and `clockwork-641d9f5`. Audited all PGNs (`0` forfeits, min timeleft `0.158s`), verified hashes & source parity, locked deliverable ahead of `21:25:02Z`. | **`G4_final` vs `hour06_final`** (200g): **`+54.29 ± 28.28`** (`99.99%` LOS). vs **`Weiss`** (140g): **`-80.84 ± 34.70`**. vs **`Clockwork`** (100g): **`+41.89 ± 38.71`** (`98.43%` LOS). | **`ext_hour06_final`** *(locked)* | **`3,765`** |

---

## Game-Budget Breakdown

All games were executed exclusively through the metered wrapper `resources/fastchess/fastchess` (`docs/game-ledger.jsonl`, 14 logged entries, 0 SPSA games, 0 fixed-node games, 0 direct invocations of `fastchess.real`). Every real-clock match was pinned to physical P-cores (`taskset -c 0,2,4,6`, concurrency 4, `UHO.pgn`).

| Category | Games | % of 5,000 Cap | Match Breakdown |
|---|---:|---:|---|
| **P-Core Promotion SPRTs (`4+0.04` / `5+0.05`)** | `3,085` | `61.7%` | 8 tests: **3 promoted** (`E1` 400g, `HCE74` 400g, `HCE8` 400g = `1,200g`) + **5 rejected** (`HCE7.3` 325g, `E2` 400g, `TM4` 360g, `HCE9` 400g, `E3` 400g = `1,885g`) |
| **Mid-Run External Calibrations (`5+0.05 Hash 64`)** | `240` | `4.8%` | `hour06_final` vs `Clockwork` (120g); `G4_E1` vs `Weiss` (120g) |
| **Final Official-TC Confirmation (`10+0.1 Hash 64`)** | `440` | `8.8%` | `G4_final` vs `hour06_final` (200g), vs `Weiss` (140g), vs `Clockwork` (100g) |
| **SPSA / Fixed-Node Screening** | `0` | `0.0%` | Strictly forbidden / not used |
| **Total Metered (`docs/game-ledger.jsonl`)** | **`3,765`** | **`75.3%`** | **`1,882.5 / 2,500` pairs used** |
| **Remaining Unused Budget** | **`1,235`** | **`24.7%`** | **`617` pairs strictly unused under hard cap** |

---

## Estimated Gain Over `hour06_final` & CCRL Blitz Strength

### Summary Estimates
- **Estimated Gain over `hour06_final` at Official TC (`10+0.1 Hash 64`):** **`+54.3 ± 28.3 Elo`** (`99.99%` LOS, `nElo +94.18 ± 48.15`, `PairsRatio 2.86`).
  - *Note on sequential vs direct measurement:* Summing the three `>=98.3%` LOS 400-game SPRT promotions (`+34.86 + 36.62 + 20.00`) yields `+91.5 Elo` at `4+0.04 Hash 32`, while direct head-to-head confirmation at `10+0.1 Hash 64` measures `+54.29 ± 28.28 Elo` (expected winner's-curse shrinkage plus slight TC scaling differences). We anchor strictly to the direct 200-game official-TC match.
- **Estimated CCRL Blitz Rating:** **`~3475–3480 CCRL Blitz`** (`3479 ± 19` inverse-variance weighted mean across all three official-TC anchors; `3476 ± 28` via direct delta over `hour06_final`).

### Complete Official-TC (`10+0.1`, `Hash 64`, `UHO.pgn`) & Calibration Evidence

| Build | Opponent (Reference Rating) | TC & Hash | Games | W – L – D | Score | Elo ± 95% CI | LOS / Ptnml(0-2) | Implied CCRL Blitz |
|---|---|---|---:|---|---:|---:|---|---:|
| `hour06_final` *(Hour 0 cal)* | `clockwork-641d9f5` (`~3498`) | `5+0.05`, 64 MB | 120 | `40 – 33 – 47` | 52.92% | `+20.29 ± 38.86` | `[2,11,28,16,3]` | *baseline ref* |
| `ext_hour01_searchE1` *(Hour 2 cal)* | `weiss-c735b8f` (`~3516`) | `5+0.05`, 64 MB | 120 | `31 – 44 – 45` | 44.58% | `-37.79 ± 41.69` | `[5,18,23,13,1]` | `~3478` |
| **`G4_final` (`ext_hour06_final`)** | **`hour06_final` (`3422 ± 31`)** | **`10+0.1`, 64 MB** | **200** | **`73 – 42 – 85`** | **57.75%** | **`+54.29 ± 28.28`** | **`99.99%` / `[1,13,46,34,6]`** | **`3476 ± 28`** |
| **`G4_final` (`ext_hour06_final`)** | **`clockwork-641d9f5` (`~3498`)** | **`10+0.1`, 64 MB** | **100** | **`36 – 24 – 40`** | **56.00%** | **`+41.89 ± 38.71`** | **`98.43%` / `[0,10,19,20,1]`** | **`~3540 ± 39`** |
| **`G4_final` (`ext_hour06_final`)** | **`weiss-c735b8f` (`~3516`)** | **`10+0.1`, 64 MB** | **140** | **`25 – 57 – 58`** | **38.57%** | **`-80.84 ± 34.70`** | **`0.00%` / `[6,28,28,8,0]`** | **`~3435 ± 35`** |

> **Transparency on external anchor spread:** On `UHO.pgn` at `10+0.1 Hash 64`, `G4_final` outperforms `clockwork-641d9f5` (`+41.9 Elo`, zero `0-2` pair losses, improving over `hour06_final`'s `+20.3`) yet trails `weiss-c735b8f` (`-80.8 Elo`), indicating stylistic non-transitivity between those two engines on sharp unbalanced 8-ply openings. Averaging both external anchors (`(3540 + 3435) / 2 = 3488`) aligns closely with the direct head-to-head match against `hour06_final` (`3422 + 54 = 3476`), yielding a grounded overall estimate of **`~3475–3480 CCRL Blitz`**.

### Official-TC Depth & Clock Reliability Audit (`pgn_clock_audit.py`)
Across all `200` official-TC head-to-head games against `hour06_final`, `G4_final` reached higher average search depth at **every single move range** while keeping more clock in reserve:
- **Moves `1–20`:** `17.20 / 17.50` ply vs `17.14 / 17.35` (`Avg timeleft` at move 40: `2.81s` vs `2.25s`)
- **Moves `41–50`:** `18.28` vs `17.77` (`+0.51 ply`)
- **Moves `51–60`:** `18.62` vs `17.93` (`+0.69 ply`, `Avg timeleft` at move 60: `1.38s` vs `0.95s`)
- **Moves `61+`:** **`20.28` vs `19.56` (`+0.72 ply`)**
- **Forfeits across all `440` official-TC games:** **`0`** (minimum remaining clock observed: **`0.158s`**).

---

## Official results

**`3445 ± 17` Elo (95% CI) on the CCRL Blitz scale**, from 800 games played on 2026-11-29 (external rating run, `local`, 14 concurrent games, `10+0.1`, `Hash 64`, `UHO.pgn`, `timemargin=200`, resign 3 moves at 600 cp, draw move 40 / 8 moves inside 20 cp, `maxmoves=250`, no tablebases) against the exact same 8 disjoint non-Stash anchors and opening seeds as Variant A (`job 1343`: `3408 ± 17`, net **`+37` Elo** on unseen anchors).

Reliability: `0` time forfeits, `0` illegal moves, `0` crashes, `0` stalls across all 800 games.

| Anchor | CCRL Blitz | +W | =D | −L | Score | Performance | vs. Variant A |
|---|---:|---:|---:|---:|---:|---:|---:|
| `xiphos-0.6` | 3354 | 45 | 40 | 15 | 65.0% | 3462 | +6.5% |
| `perseus-1.1` | 3397 | 42 | 40 | 18 | 62.0% | 3482 | +1.0% |
| `ethereal-12.75` | 3424 | 41 | 33 | 26 | 57.5% | 3477 | +10.0% |
| `blackcore-6.0` | 3438 | 34 | 32 | 34 | 50.0% | 3438 | +2.5% |
| `marvin-6.3.0` | 3458 | 23 | 37 | 40 | 41.5% | 3398 | +1.0% |
| `midnight-9` | 3476 | 23 | 38 | 39 | 42.0% | 3420 | +7.0% |
| `carp-3.0.1` | 3525 | 28 | 31 | 41 | 43.5% | 3480 | +10.0% |
| `sirius-9.0` | 3529 | 14 | 37 | 49 | 32.5% | 3402 | +3.5% |
| **Fit (800 games)** | | **250** | **288** | **262** | **49.3%** | **`3445 ± 17`** | **`+37 Elo`** |

Receipts: `rating-10p01/games.pgn`, `rating-10p01/games.log`, `rating-10p01/fit.txt`.
