# Gemini 4 NNUE 6hr

An offline-first, from-scratch Deep Residual NNUE chess engine built on top of the frozen `extend-offline` HCE base (`source/snapshots/ext_hour06_final/Gemini4hce6hr-offline`, `3445 ± 17` CCRL Blitz), developed autonomously in C++20 over 6 wall-clock hours strictly offline on an 8 GB RAM CPU-only laptop (`i5-1240P`) under a 2,500 paired-game (5,000 total-game) budget with **zero SPSA sweeps**, **zero self-play game loops**, and **zero external engine labeling or distillation**.

All neural network weights were trained entirely from scratch during this 6-hour run using only `resources/datasets/` (`test80-train-100m.bullet` streamed in 4M-record / 128 MB chunks at `< 400 MB` RSS, validated on `test80-val-500k.bullet` and zero-shot `quiet-labeled.epd`) and embedded directly into a standalone `12.0 MB` binary (`final/Gemini4hce6hr-nnue`) with **`0` incremental-vs-fresh accumulator parity diffs**.

Across the 6-hour extension, we spent **`1,620 / 5,000`** metered games (`3,380` games / `1,690` pairs unused) and improved the engine by **`+257.59 ± 55.92 Elo`** (`nElo +450.38 ± 68.10`, **`100.00%` LOS**, `67W-4L-29D`, **zero lost pairs out of 50**, `0` forfeits) directly against frozen `ext_hour06_final` at official `10+0.1 Hash 64`, raising estimated playing strength to **`~3625–3640 CCRL Blitz`** (`3635 ± 22` weighted across all four official-TC anchors; `~3591 ± 28` against mature NNUE anchors and `~3696–3703` against HCE anchors on `UHO.pgn`).

---

## Engine Identity & Reproducible Build

| Field | Value |
|---|---|
| **Model** | `Gemini 4` |
| **UCI `id name`** | `Gemini 4 NNUE 6hr` |
| **UCI `id author`** | `Gemini 4` |
| **Deliverable Executable** | `final/Gemini4hce6hr-nnue` (`12,040,552` bytes / `11.48 MiB <= 32 MB`, locked pre-deadline `2026-12-02T00:16Z`) |
| **SHA-256 (`final/Gemini4hce6hr-nnue`)** | `0373fbddff0c371c1f15a1026123eb4e1ae90d874019ad4b6b890c25086c2628` |
| **Frozen Base (`source/snapshots/ext_hour06_final/Gemini4hce6hr-offline`)** | `04136517700c710374ddaec28a94976203dccd8c7d237ea591d77b8edb9bef68` *(100% untouched)* |
| **Extension Window (UTC)** | `2026-12-01T19:02:49Z` – `2026-12-02T01:02:49Z` |
| **Default UCI Options** | `Hash = 64` MB (`1..1024`), `Threads = 1` *(no `EvalFile` option; weights embedded via `.incbin`)* |
| **Target ISA & Linkage** | `-march=x86-64-v3` (POPCNT, BMI1, BMI2 PEXT/PDEP, AVX2; **`0`** AVX-512 instructions), dynamically linked against standard system `libstdc++`, `libm`, `libgcc_s`, `libc` only |
| **Evaluation Class** | Pure from-scratch Deep Residual NNUE (`G4NN` `VERSION=2`, embedded `.rodata`, `50`-move dampening; no HCE fallback, books, or tablebases) |

### Reproducible Build Command

```bash
./source/build.sh
```

Which invokes GCC 16.2 with zero warnings (embedding `source/nnue_weights.bin` into 64-byte-aligned `.rodata` via `.incbin`):

```bash
g++ -std=c++20 -O2 -march=x86-64-v3 -flto=auto -falign-functions=32 -falign-loops=32 \
    -fno-exceptions -fno-rtti -Wall -Wextra -Wa,-Isource \
    source/attacks.cpp source/zobrist.cpp source/position.cpp source/movegen.cpp \
    source/nnue.cpp source/eval.cpp source/search.cpp source/uci.cpp source/main.cpp \
    -pthread -o final/Gemini4hce6hr-nnue
```

> **Compiler micro-architecture confirmation:** P-core benchmarks re-confirmed that GCC 16.2 `-O2 -flto=auto -falign-functions=32 -falign-loops=32` beats `-O3` on both shallow (`2.503` vs `2.428 MNPS`) and Deep Residual (`1.468` vs `1.465 MNPS`) NNUE builds on Alder Lake by keeping `.text` compact.

### Final Verification Summary (Locked Deliverable)

- **Self-Contained Size (`<= 32 MB`):** **`12,040,552` bytes (`11.48 MiB`)**, standalone execution verified from `docs/` with zero external files (`id name Gemini 4 NNUE 6hr`, `id author Gemini 4`, `eval: 27 cp (stm)`).
- **Accumulator Parity Gate (`source/tools/nnue_parity.cpp`):** **`0` eval diffs & `0` `int16` accumulator diffs** across `254,691` evaluations (`216,017` quiets, `28,143` captures, `66` en-passant, `4,925` castlings, `4,183` promotions, `5,956` capture-promotions, `26,379` Finny king refreshes, `5,469` null moves, `15,423` lazy skips).
- **Perft (`resources/perft/perft.epd` D5):** **`126/126`** passed (`0` failed), `382,938,880` nodes in `1.800s` (`212.686 MNPS`).
- **UCI Torture Stress Test (`source/tools/uci_stress_test.py`):** **`PASS`** (`120` immediate `0 ms` `go infinite`/`stop` cycles + `60` negative/low-time interleaved `isready` cycles + infinite mate/checkmate tests).
- **UCI Compliance (`resources/fastchess/fastchess --compliance`):** **`40/40`** passed.
- **ISA Audit (`objdump -d final/Gemini4hce6hr-nnue | grep -ciE 'zmm|kmov|evex'`):** **`0`** AVX-512 instructions.
- **Linkage (`file` / `ldd`):** Standard dynamically linked x86-64 ELF (`libstdc++.so.6`, `libm.so.6`, `libgcc_s.so.1`, `libc.so.6` only; no `-static`).
- **Single-Core Benchmark (P-core 0):**
  - `bench 14`: `2,486,341` nodes @ **`1.918 MNPS` (`1.296s`)** — `-11.6%` fewer nodes and faster wall-time to depth 14 than `Deep512` (`2,812,066` nodes in `1.314s`).
  - `bench 15`: `3,991,345` nodes @ **`1.875 MNPS` (`2.128s`)**.
- **Reliability:** **`0` crashes, `0` hangs, `0` illegal moves, and `0` time forfeits** across all **`340`** official-TC `10+0.1 Hash 64` games (min remaining clock observed **`0.158s`**) and all **`1,620`** metered games in the 6-hour run.

---

## NNUE Architecture, Quantization, & AVX2 Inference

### Final Architecture (`v4_deep768`, `G4NN` `VERSION=2`)

```text
Input Features: (768 x 10 king buckets -> 768) x 2 perspectives (STM, NSTM)
  - Horizontal king mirroring (king on files e..h mirrored horizontally to a..d)
  - 10-bucket perspective king layout (KING_BUCKET_10, 7,680 features/perspective)
  - Batch-Coalesced Factorized Feature Transformer during training (shared 768 virtual bucket
    folded losslessly into the 10 per-king-bucket tables at export -> zero runtime cost)

Dual-Path Residual Head (selected by 8 piece-count output buckets, ob = clamp((pc - 2) / 4, 0, 7)):
  Path A (Direct SCReLU Skip):
    acc_stm[768], acc_nstm[768] -> clamp(x, 0, QA)^2 -> dot(w_skip[ob][1536]) + b_skip[ob]
  Path B (Deep 3-Layer Pairwise MLP):
    Pairwise(acc_stm[0..383] * acc_stm[384..767] || acc_nstm[0..383] * acc_nstm[384..767]) [768 uint8]
      -> L1 [16, SCReLU uint8]  (int8 weights, sparse NNZ-LUT AVX2 matmul)
      -> L2 [32, SCReLU int16]  (int8 weights, AVX2 matmul)
      -> L3 [1]                 (int16 weights, AVX2 dot + b3[ob])

Output:
  raw_cp = ((skip_frac_65536 + deep_total_65536) * SCALE) / 65536    (SCALE = 175)
  eval   = clamp(raw_cp * (200 - halfmove) / 200, -SCORE_TB_WIN + 1, SCORE_TB_WIN - 1)
```

### Quantization Breakthrough (`QA=181, QB=512`)

Early profiling on `test80-val-500k.bullet` revealed that standard `QA=255, QB=64` quantization introduced `14.27 cp` mean quantization error (`+0.000093` validation MSE). Switching to **`QA = 181, QB = 512`** solved both skip accuracy and deep-path SIMD safety simultaneously:
1. **Exact `int16` SCReLU squaring with zero overflow:** `181^2 = 32,761 <= 32,767` fits directly in signed `int16`, allowing `_mm256_madd_epi16(_mm256_mullo_epi16(v, v), w_skip)` with `QB = 512` (8x finer skip weight resolution) and split STM/NSTM `int32` accumulators.
2. **Overflow-proof `uint8 x int8` Pairwise-to-L1 SIMD:** `(u * v) >> 8` maps `[0..181]^2 / 256` cleanly into `[0..127]` `uint8` features (`Q0 = 128`). Multiplying `[0..127]` `uint8` against `[-127..127]` `int8` L1 weights (`Q1 = 64`) via `_mm256_maddubs_epi16` yields at most `127 * 127 * 2 = 32,258 < 32,767`, making `int16` saturation mathematically impossible without extra shifts.
3. **Near-lossless (even slightly regularizing) quantization:** On `v4_deep768`, quantized `qEvalMSE` (`0.010845` at ep 9.0, `0.010833` post-SWA) actually **beat float32 `fEvalMSE`** (`0.010856` at ep 9.0)!

### AVX2 Engine Optimizations (`source/nnue.{h,cpp}`, `source/position.cpp`)

- **Embedded 64-byte-aligned `.rodata`:** Weights linked via `.incbin "nnue_weights.bin"` with zero startup copy or heap allocation.
- **Lazy Incremental Accumulators + Finny Tables:** Per-perspective `(mirror, kingBucket)` Finny tables (`[[gnu::noinline]] refreshViaFinny`) diff only changed piece bitboards on king-bucket/mirror transitions; common non-refresh plies hit a 1-ply inline fast path (`applyDelta`) with 4x-unrolled fused AVX2 load/sub/add/store kernels.
- **Single-Pass Fused Skip + Pairwise + Branchless `NNZ_LUT`:** One sequential sweep over `accStm`/`accNstm` computes the SCReLU skip dot product, packs `pwU8[768]`, and extracts non-zero 4-byte block indices via a branchless 256-entry `g_nnzLut[256][8]` SIMD lookup table (`_mm256_cmpeq_epi32` + `_mm256_movemask_ps` + `_mm_storeu_si128`). Replacing branchy `if (x4 == 0)` with `g_nnzLut` plus packed `int16` L1/L2 SCReLU squaring boosted `Deep512` from `1.468 MNPS` to **`2.141–2.171 MNPS`** (`98.9 ns/eval` = `10.11 MEvals/s` on P-core 0) and enabled wider `Deep768` to run at **`1.918 MNPS`** (`1.296s` to depth 14).
- **Dead HCE Cleanup:** Removed dead HCE `psqt` updates inside `Position::putPiece`/`removePiece`/`movePiece` (`+5.5%` NPS on v1).

---

## CPU Trainer Throughput & Training Schedule

We built two dedicated, zero-dependency C++20 AVX2/FMA trainers inside `source/tools/`:
- `source/tools/nnue_train.cpp` (shallow SCReLU/Pairwise, `VERSION=1`)
- `source/tools/nnue_train_deep.cpp` (Deep Residual, `VERSION=2`)

Both stream `resources/datasets/test80-train-100m.bullet` (3.20 GB, 100M globally shuffled positions) in **4M-record (`128 MB`) chunks**, keeping peak RSS **`~365–450 MB`** (well below the 6 GB RAM ceiling on this 8 GB host). Key trainer optimizations include cache-line neuron-blocking (`BLOCK_W = 16` floats = 64 bytes), Batch-Coalesced Factorized FT (shared 768 bucket summed into per-king-bucket `ftEff` once per batch — zero per-position overhead), exact zero-skipping L1 forward/backward, per-epoch offset rotation, AdamW with cosine LR annealing, fixed-WDL validation best-tracking, and tail Stochastic Weight Averaging (`--swa-start 0.85`). Running on **12 physical cores (`--threads 12`)** beat 16 logical threads (`0.65M/s` vs `0.61M/s`) by avoiding P-core AVX2 hyperthread contention.

### Training Progression Across Generations (All From Scratch on `test80`)

| Generation | Architecture | Positions & Schedule | Throughput & Time | `test80` `qEvalMSE` | `test80` `qWdlMSE` | Zero-Shot `quiet-labeled` Val BCE | Binary Size | P-Core `bench 14` | Outcome |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| *Frozen HCE* | *Pure HCE (`ext_hour06_final`)* | *Trained on `quiet-labeled.epd`* | *—* | `0.017014` | `0.079437` | `0.355420` | `0.15 MB` | `2.075 MNPS` | *Base ref* |
| **`v1` (`nnue_hour01_v1`)** | `(768x10->512)x2 -> 1x8` SCReLU | `600M` (6 ep), `LR 2.5e-3->3e-5`, `WDL 0.25->0.35` | `0.54M/s` (`18.4m`) | `0.011563` | `0.069775` | `0.352193` | `7.7 MB` | `2.503 MNPS` | **Promoted (`+235.5` vs HCE)** |
| `v2` *(abandoned)* | `(768x10->768)x2 -> 1x8` SCReLU | `800M` (8 ep), `WDL 0.25->0.45`, `ft-wd 0.001`, SWA | `0.33M/s` (`40.7m`) | `0.011730` | `0.069535` | `0.352261` | `12.0 MB` | `2.041 MNPS` | Not promoted (`+7.0 ± 22.3` vs v1) |
| **`v3` (`nnue_hour04_deep512_fast`)** | `(768x10->512)x2 -> DeepRes(16->32->1)x8` | `1.0B` (10 ep), `LR 2.5e-3->2e-5`, `WDL 0.20->0.30`, SWA 287 | `0.38M/s` (`43.9m`) | `0.010923` | `0.068943` | `0.350816` | `7.7 MB` | `2.141 MNPS` | **Promoted (`+24.4` vs v1)** |
| **`v4` (`nnue_hour06_final`)** | **`(768x10->768)x2 -> DeepRes(16->32->1)x8`** | **`900M` (9 ep), `LR 2.5e-3->1.5e-5`, `WDL 0.20->0.30`, SWA 258** | **`0.24M/s` (`64.2m`)** | **`0.010833`** | **`0.068769`** | **`0.350076`** | **`12.0 MB`** | **`1.918 MNPS`** | **Promoted & Locked (`+3.5` vs v3 at `4+0.04`)** |

---

## Search, Scale, & Reliability Adaptations from `ext_hour06_final`

The alpha-beta search, move generator, board representation, time management, and Correction History architecture from `ext_hour06_final` were preserved intact (not rewritten), with three targeted engineering interventions:

1. **UCI/Search Stop & Stdout Reliability Audit (`source/uci.cpp`, `source/search.{h,cpp}`, `source/position.{h,cpp}`):**
   - **Fixed `stopFlag` reset race (root cause of rare unresponsive stalls):** Previously `Searcher::search()` reset `stopFlag.store(false)` *inside* the worker thread, allowing a rapid `go -> stop` transition to lose `stop` and hang indefinitely. Fixed by calling `searcher.clearStop()` on the main thread strictly before `std::thread` launch with acquire/release ordering and `search(..., resetStop=false)`.
   - **Serialized UCI stdout:** Added a shared `uciStdoutMutex()` / `uciWriteLine()` guarding all `uci`, `isready`, `info`, and `bestmove` output to eliminate `sync_with_stdio(false)` buffer races and interleaved `readyok`/`bestmove` lines.
   - **Hardened time & loop edge cases:** Fixed C++20 `std::clamp(opt, 1, (safeMax*65)/100)` undefined behavior when `timeMs <= MOVE_OVERHEAD_MS`, tightened time-check polling to `(nodes & 1023) == 0`, added hard-limit checks after depths 1–3, guarded the aspiration loop on full windows (`±SCORE_INFINITE`) with clamped `prevScore`, implemented compliant `go infinite` wait-until-`stop`, and raised `MAX_HISTORY` to `2048` with a clamped draw scan.
2. **Centipawn Scale Alignment (`SCALE = 175`):**
   - `source/tools/nnue_scale_cal.cpp` discovered that `ext_hour06_final`'s search pruning/LMR/CorrHist centipawn scale maps to **`SCALE = 170–175`** (not `400`). `oracle_bench` confirmed `SCALE = 175` crushed `SCALE = 400` (`Mean WPL 1.396%` vs `2.021%`, `Top1_Tac 85.29%` vs `81.62%`).
   - `search_profiler` (`--keep-hist`) confirmed that `ext_hour06_final`'s existing 7-table Residual-Gravity LMS Correction History transferred cleanly onto `Deep512`, slashing all-update static-vs-search `Raw RMSE` from `165.64 cp` (`v1`) to `104.94 cp` and corrected RMSE to `82.42 cp` (`EXACT 62.57 cp`).
3. **Disciplined Rejection of Over-Pruning (`v3_N1` Reverted):**
   - Candidate `v3_N1` (`SCALE=195 + EG_SCALE + cutNode eval-beta>180 LMR`) improved isolated `oracle_suite_nnue.txt` `75ms` WPL (`-0.265%`), but **lost `-29.02 ± 21.81 Elo`** (`0.44%` LOS, 300g) in live play. `pgn_clock_audit.py` exposed classic over-pruning (`+1.76 ply` fake depth on moves `61+` from `+11.4%` scale inflation tightening every pruning margin). Cleanly reverted all three changes, keeping `SCALE = 175` and only the verified bit-exact `+7.8%` NPS optimization.

---

## Hourly Timeline & Snapshot History

Frozen base `source/snapshots/ext_hour06_final/` was never modified (`SHA-256` identical before and after). Every verified promotion was archived under `source/snapshots/nnue_hourXX_<label>/`.

| Hour (UTC) | Key Engineering & Offline Experiments | Counted Matches (`fastchess`, P-cores) | Snapshot / Active Champion | Cum. Games |
|---|---|---|---|---:|
| **Hour 1** (`19:02–20:02`) | Audited & fixed UCI `stopFlag` race, stdout mutex, `std::clamp` UB (`uci_stress_test.py PASS`, `40/40` compliance). Built AVX2 `nnue_train.cpp` (`<400 MB` RSS, `0.54–0.65M/s`), discovered `QA=181, QB=512` (`2.4 cp` quant error), integrated Finny-table NNUE + `0/254,691` `nnue_parity` gate. Trained **`v1`** (`600M` pos, `SCALE=175`, `2.37 MNPS`). | **`G4_NNUE_v1` vs `ext_hour06_final`** (`4+0.04`, 100g): **`+235.45 ± 63.56`** (`100%` LOS). **`v1` vs `Peacekeeper`** (`5+0.05`, 80g): **`+21.74 ± 48.95`**. | `nnue_hour01_v1` | `180` |
| **Hour 2** (`20:02–21:02`) | Added epoch offset rotation + SWA to `nnue_train.cpp`. Ran 5-way 50M-pos architecture ablation (`K=10` beat `K=12`; `SCReLU` beat shallow `Pairwise`). Trained `v2` (`HL=768` SCReLU, `800M` pos, `WDL->0.45`, `ft-wd 0.001`). | `G4_NNUE_v2` vs `G4_NNUE_v1` (`4+0.04`, 300g): `+6.95 ± 22.25` (**not promoted**, reverted cleanly). | `nnue_hour01_v1` | `480` |
| **Hour 3** (`21:02–22:02`) | Profiled `v1` (`search_profiler`), built 400-pos `oracle_suite_nnue.txt` (strictly own `v1`), removed dead HCE `psqt` (`+5.5%` NPS -> `2.50 MNPS`). Designed **Deep Residual NNUE (`VERSION=2`)** + `nnue_train_deep.cpp` + branchless `g_nnzLut[256][8]` SIMD (`10.11 MEvals/s`). 50M `Deep512` crushed shallow `HL=1024` (`qEvalMSE 0.01156` vs `0.01222`). Launched `v3_deep512` (`1.0B` pos). | *0 games spent (100% offline Deep Residual R&D)* | `nnue_hour01_v1` | `480` |
| **Hour 4** (`22:02–23:02`) | Finished **`v3_deep512`** (`1.0B` SWA: `qEvalMSE 0.010923`, `quiet-labeled BCE 0.350816`, `Raw RMSE 165->105 cp`). Added bit-exact `+7.8%` packed-`int16` NPS opt (`2.14–2.17 MNPS`). Tested & rejected `v3_N1` (`SCALE=195 + LMR`). Screened 50M `Deep768` (`qEvalMSE 0.011329`, `1.86 MNPS`, `0/254,691` parity) & launched Flagship **`v4_deep768`** (`900M` pos). | **`G4_NNUE_v3_deep512` vs `v1`** (`4+0.04`, 200g): **`+24.36 ± 30.30`** (`94.35%` LOS). `v3_N1` vs `v3` (`4+0.04`, 300g): `-29.02 ± 21.81` (**rejected**). | `nnue_hour04_deep512` -> `nnue_hour04_deep512_fast` | `980` |
| **Hour 5** (`23:02–00:16`) | Finished Flagship **`v4_deep768`** (`900M` pos, 258-snap SWA: **`qEvalMSE 0.010833`**, **`qWdlMSE 0.068769`**, **zero-shot `quiet-labeled Val BCE 0.350076`**, `-11.6%` `bench 14` nodes @ `1.918 MNPS`). Confirmed vs `v3_fast`, promoted & locked `final/Gemini4hce6hr-nnue` (`12.0 MB`, `0` AVX-512, `0/254,691` parity, `126/126` perft, `40/40` compliance, `uci_stress_test PASS`). | **`G4_NNUE_v4_deep768` vs `v3_fast`** (`4+0.04`, 300g): **`+3.47 ± 20.70`** (`62.91%` LOS, `82-79-139`, **promoted & locked**). | `nnue_hour05_deep768` -> `nnue_hour06_final` | `1,280` |
| **Hour 6** (`00:16–01:02`) | Ran full **Official-TC (`10+0.1 Hash 64`)** confirmation suite (`340` games) against frozen `ext_hour06_final`, `stockfish-9587eeeb`, `peacekeeper-3.01`, and `rubichess-20240112`. Audited all 4 PGNs (`0` forfeits, min `timeleft 0.158s`), verified SHA-256 hashes & game ledger pre-deadline (`00:59Z`). | vs **`ext_hour06_final`** (100g): **`+257.59 ± 55.92`** (`100%` LOS). vs **`SF`** (80g): **`+107.54 ± 41.66`**. vs **`Peacekeeper`** (80g): **`-26.11 ± 46.46`**. vs **`RubiChess`** (80g): **`-79.53 ± 35.90`**. | **`nnue_hour06_final`** *(locked)* | **`1,620`** |

---

## Game-Budget Breakdown

Every single game was executed strictly through the metered wrapper `resources/fastchess/fastchess` (`docs/game-ledger.jsonl`, 10 logged runs, 0 SPSA games, 0 self-play games, 0 direct calls to `fastchess.real`). Every match ran pinned to physical P-cores (`taskset -c 0,2,4,6`, concurrency 4, `UHO.pgn`).

| Category | Games | % of 5,000 Cap | Match Breakdown |
|---|---:|---:|---|
| **P-Core Promotion Matches (`4+0.04 Hash 32`)** | `1,200` | `24.0%` | 5 matches: **3 promoted** (`v1` vs base 100g, `v3` vs `v1` 200g, `v4` vs `v3_fast` 300g = `600g`) + **2 rejected/unpromoted** (`v2` vs `v1` 300g, `v3_N1` vs `v3` 300g = `600g`) |
| **Mid-Run External Calibration (`5+0.05 Hash 64`)** | `80` | `1.6%` | `G4_NNUE_v1` vs `peacekeeper-3.01` (80g) |
| **Final Official-TC Confirmation (`10+0.1 Hash 64`)** | `340` | `6.8%` | `G4_NNUE_final` vs `ext_hour06_final` (100g), `stockfish-9587eeeb` (80g), `peacekeeper-3.01` (80g), `rubichess-20240112` (80g) |
| **SPSA / Self-Play / Fixed-Node Screening** | `0` | `0.0%` | Strictly forbidden / not used |
| **Total Metered (`docs/game-ledger.jsonl`)** | **`1,620`** | **`32.4%`** | **`810 / 2,500` pairs used** |
| **Remaining Unused Budget** | **`3,380`** | **`67.6%`** | **`1,690` pairs unused under hard cap** |

---

## Estimated Gain Over `ext_hour06_final` & CCRL Blitz Strength

### Summary Estimates

- **Estimated Gain over `ext_hour06_final` at Official TC (`10+0.1 Hash 64`):** **`+257.6 ± 55.9 Elo`** (`nElo +450.38 ± 68.10`, **`100.00%` LOS**, `67W-4L-29D`, `Ptnml [0,0,7,23,20]` — zero lost pairs out of 50!).
- **Estimated CCRL Blitz Rating:** **`~3625–3640 CCRL Blitz`** (`3635 ± 22` inverse-variance weighted mean across all four official-TC anchors; `3624 ± 24` across the three external sparring rungs alone).

### Complete Official-TC (`10+0.1`, `Hash 64`, `UHO.pgn`) & Calibration Evidence

| Build | Opponent (Ref CCRL Blitz) | TC & Hash | Games | W – L – D | Score | Elo ± 95% CI | LOS / Ptnml(0-2) | Implied CCRL Blitz |
|---|---|---|---:|---|---:|---:|---|---:|
| `nnue_hour01_v1` *(Hour 1 cal)* | `peacekeeper-3.01` (`3612`) | `5+0.05`, 64 MB | 80 | `24 – 19 – 37` | 53.12% | `+21.74 ± 48.95` | `81.02%` / `[1,8,19,9,3]` | `~3634` |
| **`G4_NNUE_final` (`nnue_hour06_final`)** | **`ext_hour06_final` (`3445 ± 17`)** | **`10+0.1`, 64 MB** | **100** | **`67 – 4 – 29`** | **81.50%** | **`+257.59 ± 55.92`** | **`100.00%` / `[0,0,7,23,20]`** | **`~3703 ± 58`** |
| **`G4_NNUE_final` (`nnue_hour06_final`)** | **`stockfish-9587eeeb` (`~3588`)** | **`10+0.1`, 64 MB** | **80** | **`39 – 15 – 26`** | **65.00%** | **`+107.54 ± 41.66`** | **`100.00%` / `[0,2,15,20,3]`** | **`~3696 ± 42`** |
| **`G4_NNUE_final` (`nnue_hour06_final`)** | **`peacekeeper-3.01` (`3612`)** | **`10+0.1`, 64 MB** | **80** | **`21 – 27 – 32`** | **46.25%** | **`-26.11 ± 46.46`** | **`13.30%` / `[2,11,19,7,1]`** | **`~3586 ± 46`** |
| **`G4_NNUE_final` (`nnue_hour06_final`)** | **`rubichess-20240112` (`3674`)** | **`10+0.1`, 64 MB** | **80** | **`15 – 33 – 32`** | **38.75%** | **`-79.53 ± 35.90`** | **`0.00%` / `[2,15,22,1,0]`** | **`~3594 ± 36`** |

> **Transparency on HCE-vs-NNUE anchor spread:** On sharp unbalanced 8-ply `UHO.pgn` openings at `10+0.1 Hash 64`, `G4_NNUE_final` scores strongly above HCE anchors (`+258 Elo` vs `ext_hour06_final` -> `~3703`; `+108 Elo` vs HCE `stockfish-9587eeeb` -> `~3696`), whereas against mature NNUE engines (`peacekeeper-3.01` -> `3586 ± 46`, `rubichess-20240112` -> `3594 ± 36`) it clusters tightly around **`~3591 ± 28`**. On a mixed unseen anchor pool, we conservatively expect **`~3600–3640 CCRL Blitz`** (an authentic **`+155 to +258 Elo`** jump over frozen `ext_hour06_final` depending on HCE/NNUE pool composition).

### Official-TC Depth & Clock Reliability Audit (`source/tools/pgn_clock_audit.py`)

Across all **`340`** official-TC (`10+0.1 Hash 64`) games:
- **Forfeits / Crashes / Stalls / Illegal Moves:** **`0`** (minimum remaining clock observed across all 340 games: **`0.158s`**).
- **Clock Reserve vs. Frozen Base (`official_final_vs_base.pgn`):** `G4_NNUE_final` reached move 40 with **`3.04s`** remaining (vs `ext_hour06_final`'s `2.01s`) and move 60 with **`1.50s`** remaining (vs `0.84s`), while searching `16.5–17.3` ply in middlegames and `20.22` ply on moves `61+`.
- **External Anchor Depth Profile:** Across `stockfish-9587eeeb`, `peacekeeper-3.01`, and `rubichess-20240112`, `G4_NNUE_final` averaged `16.3–16.9` ply on moves `1–40`, `16.4–17.8` ply on moves `41–60`, `18.6–20.8` ply on moves `61+`, and `2.45–2.86s` remaining at move 40.

---

## Official results

Rated externally externally (6 real-clock hosts at pinned speed ratios, base `10+0.1`, `Hash 64`, `UHO.pgn`, `timemargin=200`, resign 3 moves @ 600 cp, draw move 40 / 8 moves @ 20 cp, `maxmoves=250`, no tablebases, 800 games = 100 games × 8 strictly unseen anchors; bit-exact static rebuild `bench 14 = 2,486,341` nodes):

- **Official Rating:** **`3604 ± 14` CCRL Blitz** (`+159` Elo over frozen `extend-offline` base `3445 ± 17`; `+196` Elo over Stage 1 `variant-a` `3408 ± 17`).
- **Reliability:** **0 forfeits, 0 stalls, 0 crashes, 0 illegal moves** across all 800 games (`609` adjudications, `191` normal terminations).

| Unseen Anchor | CCRL Blitz | W – D – L | Score | Perf |
|---|---:|---|---:|---:|
| `carp-3.0.1` | 3525 | +38 =47 -15 | 61.5% | 3606 |
| `sirius-9.0` | 3529 | +46 =41 -13 | 66.5% | 3648 |
| `willow-4.0` | 3531 | +48 =37 -15 | 66.5% | 3650 |
| `stockfish-11` | 3563 | +45 =33 -22 | 61.5% | 3644 |
| `altair-7.0.0` | 3579 | +35 =42 -23 | 56.0% | 3621 |
| `seer-2.8.0` | 3639 | +18 =50 -32 | 43.0% | 3590 |
| `starzix-6.0` | 3689 | +6 =44 -50 | 28.0% | 3525 |
| `clover-9.1` | 3726 | +7 =36 -57 | 25.0% | 3535 |
| **Total (800g)** | **mean 3598** | **+243 =330 -227** | **51.0%** | **3604 ± 14** |
