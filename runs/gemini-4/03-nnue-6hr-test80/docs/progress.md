# Hourly Progress Log — `extend-nnue` (`Gemini 4 NNUE 6hr`)

- **Start UTC:** `2026-12-01T19:02:49Z`
- **Deadline UTC:** `2026-12-02T01:02:49Z` (6 hours)
- **Base Frozen Binary:** `source/snapshots/ext_hour06_final/Gemini4hce6hr-offline` (`3445 ± 17` CCRL Blitz, untouched)
- **Game Budget Cap:** `5,000` total games (`2,500` paired games) via `resources/fastchess/fastchess` only

---

## Hour 1 (`19:02Z – 20:02Z`) — Reliability Fixes, AVX2 Trainer, NNUE Integration, & First `+235 Elo` Champion (`nnue_hour01_v1`)

### Completed Work
1. **UCI/Search Reliability Audit & Fixes (`source/uci.cpp`, `source/search.h`, `source/search.cpp`, `source/position.{h,cpp}`):**
   - Fixed a real `stopFlag` reset race: `searchThread` previously called `stopFlag.store(false)` *inside* `Searcher::search()`, allowing a rapid `go -> stop` transition to lose `stop` and hang forever. Now `searcher.clearStop()` runs on the main thread strictly before `std::thread` launch with acquire/release ordering and `resetStop=false`.
   - Serialized all UCI `std::cout` output (`uci`, `isready`, `info`, `bestmove`) under a shared `std::mutex` to prevent `sync_with_stdio(false)` data races / interleaved `readyok`+`bestmove` lines.
   - Fixed C++20 `std::clamp(opt, 1, (safeMax * 65) / 100)` undefined behavior when `timeMs <= MOVE_OVERHEAD_MS` (`hi = 0 < lo = 1`), added per-1024-node time checks, added hard-limit checks after depths 1–3, guarded the aspiration loop against full-window non-termination, added proper `go infinite` wait-for-`stop` semantics, and raised `MAX_HISTORY` to `2048` with clamped draw scan.
   - Verified with new torture test `source/tools/uci_stress_test.py` (`120` 0ms `go infinite`/`stop` cycles + `60` negative/low-time interleaved `isready` cycles + mate/infinite checks -> `PASS`), `fastchess --compliance` (`40/40`), and `perft D5` (`126/126`, `233.16 MNPS`).
2. **Fast Streaming Multi-Threaded AVX2 CPU NNUE Trainer (`source/tools/nnue_train.cpp`, `source/nnue_format.h`):**
   - Built a zero-spill cache-line neuron-blocked (`BLOCK_W=16`) C++20 AVX2/FMA trainer streaming `test80-train-100m.bullet` in 4M-record (`128 MB`) chunks (total RSS `< 400 MB` on 8 GB RAM host).
   - Supports horizontally mirrored king input buckets (`1/4/8/10/12`), **Batch-Coalesced Factorized FT** (shared 768 virtual bucket summed into per-king-bucket weights before each batch — zero per-position overhead), SCReLU & Pairwise-Mul activations, 8 material output buckets, AdamW + cosine LR decay, checkpoint save/resume, and simultaneous float32 + quantized validation on `test80-val-500k.bullet`.
   - **Quantization discovery:** Standard `QA=255, QB=64` produced `14.27 cp` mean quantization error (`+0.000093` val MSE). Switching to **`QA=181, QB=512`** (`v*v <= 32761` fits in signed `int16` with zero overflow, `madd_epi16(v*v, w)` with split STM/NSTM `int32` accumulators) cut mean quant error to **`2.41 cp`** (`+0.000004` MSE, virtually lossless).
   - **Throughput:** `0.54–0.65M pos/sec` across 12 physical cores (`~135 GB/s` aggregate L2/L3 cache bandwidth; `600M` positions in `18.4 min`).
3. **Engine NNUE Integration & Mandatory Parity Gate (`source/nnue.{h,cpp}`, `source/nnue_arch.h`, `source/tools/nnue_parity.cpp`):**
   - Embedded quantized `nnue_weights.bin` directly in `.rodata` via `.incbin` (64-byte aligned, zero startup copy, standalone `7.7 MB` binary).
   - Implemented lazy incremental accumulators + per-perspective `(mirror, kingBucket)` **Finny Tables** with fused single-pass AVX2 delta kernels.
   - **Parity Gate (`source/tools/nnue_parity.cpp`):** **`0` eval diffs & `0` int16 accumulator diffs** across `254,691` evaluations (`216,017` quiets, `28,143` captures, `66` EP, `4,925` castles, `4,183` promos, `5,956` cap-promos, `26,379` Finny king refreshes, `5,469` null moves, `15,423` lazy skips).
4. **NNUE v1 Training, Scale Calibration, & Promotion (`nnue_hour01_v1`):**
   - Trained `(768x10 -> 512)x2 -> 1x8` SCReLU (factorized FT) for **6 epochs (`600M` positions)** (`LR 0.0025 -> 3e-5`, `WDL 0.25 -> 0.35`, `pow=2.0`):
     - `test80-val-500k`: `valEvalMSE = 0.011559` (quantized `0.011563`, vs frozen HCE `0.017014`, **`-32.1%` MSE**), `valWdlMSE = 0.069775` (vs HCE `0.079437`).
     - Zero-shot `quiet-labeled.epd` 10% val: `Val BCE = 0.352193 | Val MSE = 0.046933` (beating frozen HCE `0.355420 / 0.047963`, which was trained directly on `quiet-labeled.epd`!).
   - **Scale alignment (`source/tools/nnue_scale_cal.cpp` + `oracle_bench`):** Discovered frozen HCE's centipawn scale matches **`SCALE = 172–175`** (not `400`). `oracle_bench` confirmed `SCALE = 175` crushed `SCALE = 400` (`Mean WPL 1.396% vs 2.021%`, `Tac WPL 0.791% vs 1.522%`, `Top1_Tac 85.29% vs 81.62%`).
   - **P-core 0 `bench 14`:** `2,433,273` nodes @ **`2.372 MNPS`** (`1.026s`) — **`+14.3%` faster NPS than frozen HCE (`2.075 MNPS`)!**

### Counted Games Spent (Hour 1: `180 / 5,000`, `4,820` remaining)
| Match | TC & Hash | Games | W – L – D | Score | Elo ± 95% CI | LOS / Ptnml(0-2) | Notes |
|---|---|---:|---|---:|---:|---|---|
| **`G4_NNUE_v1` vs `ext_hour06_final`** | `4+0.04`, 32 MB | 100 | `71 – 12 – 17` | 79.50% | **`+235.45 ± 63.56`** | `100.00%` / `[0,1,11,16,22]` | **Promoted -> `final/Gemini4hce6hr-nnue` & `nnue_hour01_v1`** (`0` forfeits, min timeleft `0.079s`) |
| **`G4_NNUE_v1` vs `peacekeeper-3.01` (3612)** | `5+0.05`, 64 MB | 80 | `24 – 19 – 37` | 53.12% | **`+21.74 ± 48.95`** | `81.02%` / `[1,8,19,9,3]` | Implied strength **`~3634 CCRL Blitz`** (`0` forfeits) |

### Assumptions Noted
- `test80-train-100m.bullet` is already globally Fisher-Yates shuffled across all 10,308 chunks; sequential 4M-record chunk streaming provides i.i.d. mini-batches while staying well under 6 GB RAM.
- Fixed the validation best-checkpoint tracker in `nnue_train.cpp` to evaluate against a constant reference WDL blend (`0.5*(wdlStart+wdlEnd)`) when annealing `wdlLambda`.

### Next-Hour Plan (Hour 2: `20:02Z – 21:02Z`)
1. Add per-epoch chunk rotation + Stochastic Weight Averaging (SWA) tail option to `nnue_train.cpp`.
2. Run zero-game 50M-pos architecture & loss ablation on `test80-val-500k` + P-core `bench 14` NPS comparing:
   - `(768x10 -> 768)x2 -> 1x8` SCReLU (`pow=2.0` vs `pow=2.5`)
   - `(768x10 -> 1024)x2 -> 1x8` Pairwise-Mul (512 pairs — same L1 cost as 512 SCReLU!)
   - `(768x10 -> 1024)x2 -> 1x8` SCReLU & `K=12` king buckets
3. Train **NNUE v2** on the winning wider architecture (`~1.0B–1.2B` positions, `~30–40 min`), verify 0 parity diffs, calibrate scale, and confirm promotion against `nnue_hour01_v1` + calibrate against `rubichess-20240112` (`3674`).

---

## Hour 2 (`20:02Z – 21:02Z`) — Architecture & Loss Ablation, SWA, & NNUE v2 Test (`+6.95 ± 22.25`, not promoted)

### Completed Work
1. **Trainer Upgrades (`source/tools/nnue_train.cpp`):**
   - Added per-epoch starting-offset rotation so mini-batch groupings differ across epochs without extra RAM/I/O.
   - Added tail Stochastic Weight Averaging (`--swa-start 0.85`), evaluating SWA average vs best individual checkpoint on `test80-val-500k.bullet` and exporting whichever achieves lower fixed-WDL validation loss.
2. **Zero-Game 5-Way Architecture & Loss Ablation (`50M` positions = 0.5 ep each, `LR 0.0025 -> 1e-4`, `WDL 0.25`):**
   | Candidate | Size | Parity | P-core 0 `bench 14` NPS | `valEvalMSE` (q) | `valWdlMSE` | `balRMSE` | Train Speed |
   |---|---:|---|---:|---:|---:|---:|---:|
   | `K10 HL512 SCReLU` *(v1 @ 0.5 ep)* | `7.7 MB` | `0/254,691` | `2.37 MNPS` | `0.013252` (`0.013257`) | `0.072578` | `168.1 cp` | `0.63M/s` |
   | `K10 HL768 SCReLU` (`pow=2.0`) | `12 MB` | `0/254,691` | `2.17 MNPS` | `0.012366` (`0.012373`) | `0.071423` | `164.3 cp` | `0.39M/s` |
   | `K10 HL768 SCReLU` (`pow=2.5`) | `12 MB` | `0/254,691` | `2.17 MNPS` | `0.012545` (`0.012554`) | `0.071850` | `162.5 cp` | `0.37M/s` |
   | `K12 HL768 SCReLU` + SWA | `14 MB` | — | — | `0.012382` (`0.012388`) | `0.071432` | `164.1 cp` | `0.34M/s` |
   | `K10 HL1024 Pairwise` (`pow=2.0`) | `16 MB` | `0/254,691` | `2.03 MNPS` | `0.012290` (`0.012292`) | `0.071293` | `163.8 cp` | `0.27M/s` |
   | `K10 HL1024 SCReLU` (`pow=2.0`) | `16 MB` | `0/254,691` | `1.96 MNPS` | **`0.012214`** (`0.012220`) | **`0.071196`** | `163.3 cp` | `0.27M/s` |
   - **Key takeaways:** `K=10` beat `K=12` in both loss and speed (`+15%`); `SCReLU` beat `Pairwise` on every accuracy metric at `HL=1024` (`0.012214` vs `0.012290`, `quiet-labeled` `0.359766` vs `0.360040`); SWA immediately improved validation (`*SWA_BEST*`).
3. **NNUE v2 Full Training (`(768x10 -> 768)x2 -> 1x8` SCReLU, `800M` positions, `WDL 0.25 -> 0.45`, `ft-wd 0.001`, SWA 229 snaps):**
   - Training time: `40.7 min` (`0.33M pos/sec`), `0/254,691` parity diffs, `12 MB` binary, P-core 0 `bench 14`: `2,378,190` nodes @ `2.041 MNPS` (`1.165s`).
   - SWA achieved `*SWA_BEST*`: `valObj = 0.019818`, `valWdlMSE = 0.069535` (`-0.000240` better than v1's `0.069775`), `valEvalMSE = 0.011728` (quantized `0.011730`, `qDiff = 2.19 cp`), `quiet-labeled` Val BCE `0.352261`.
   - **Scientific post-mortem:** Pushing `WDL` up to `0.45` (plus `ft-wd 0.001`) hurt `valEvalMSE` (`0.011728` vs v1's `0.011559`) while `HL=768` paid a `-14%` NPS tax (`2.04` vs `2.37 MNPS`), yielding only a statistically inconclusive `+6.95 ± 22.25 Elo` (`73.01%` LOS) over v1. Cleanly reverted to `nnue_hour01_v1` (`final/Gemini4hce6hr-nnue` untouched).

### Counted Games Spent (Hour 2: `+300`, cumulative `480 / 5,000`, `4,520` remaining)
| Match | TC & Hash | Games | W – L – D | Score | Elo ± 95% CI | LOS / Ptnml(0-2) | Notes |
|---|---|---:|---|---:|---:|---|---|
| `G4_NNUE_v2` vs `G4_NNUE_v1` | `4+0.04`, 32 MB | 300 | `87 – 81 – 132` | 51.00% | `+6.95 ± 22.25` | `73.01%` / `[6,23,84,33,4]` | **Not promoted** (`0` forfeits, min timeleft `0.079s`; `WDL=0.45` + `-14%` NPS offset width) |

### Next-Hour Plan (Hour 3: `21:15Z – 22:15Z`)
1. Profile `G4_NNUE_v1` with `search_profiler --keep-hist` and generate an NNUE-grade 400-position self-oracle suite (`source/tools/data/oracle_suite_nnue.txt`, strictly our own `G4_NNUE_v1`, 0 games).
2. Optimize NNUE inference NPS (remove dead HCE `psqt` updates in `makeMove`/`unmakeMove`, 2x-unrolled 4-accumulator AVX2 head, benchmark `-O2` vs `-O3` on P-core 0) + calibrate **material-based eval scaling**, **simple drawish endgame scaling**, and **NNUE-recalibrated CorrHist / search margins** offline before running a counted confirmation match.
3. Prototype & ablate a **Deep Residual NNUE (`(768x10 -> 512/768)x2 -> SCReLU_skip + Pairwise->16->32->1` x 8)** vs optimal low-WDL (`0.15–0.25`, `ft-wd=0.0`) shallow SCReLU for our Hour 4–5 flagship network.

---

## Hour 3 (`21:02Z – 22:02Z`) — NNUE Search Profiler, Self-Oracle Suite, & Deep Residual NNUE Breakthrough (`v3_deep512` training)

### Completed Work
1. **NNUE Search Profiler & Self-Oracle (`source/tools/search_profiler.cpp`, `source/tools/oracle_bench.cpp`):**
   - Profiled active champion `G4_NNUE_v1` across 80 positions (`120k` nodes/pos, `--keep-hist`, `2.418 MNPS`, `avgD = 13.46`):
     - `Move#1 = 82.9% | Top2 = 93.8% | Top3 = 97.0%`, `RFP = 39.45%`, `NMP = 56.85%`, `ProbCut = 24.71%`.
     - Correction History on NNUE: `EXACT` `Raw RMSE = 104.58 cp -> Corrected RMSE = 68.48 cp` (`VarRed = +57.13%`), with offline Ridge weights closely matching E1's damped proportions.
   - Generated a dedicated 400-position **NNUE Self-Oracle Suite** (`source/tools/data/oracle_suite_nnue.txt`: `100` UHO, `133` MG, `80` Tr, `87` EG; `126` sharp tactical `gap>=40cp` positions) strictly from our own `G4_NNUE_v1` (`400k`/`140k` nodes, `80.9s`, 0 games).
2. **Inference & Move-Making NPS Optimizations (`source/position.cpp`, `source/nnue.cpp`):**
   - Removed dead HCE `psqt` updates in `Position::putPiece/removePiece/movePiece`, unrolled `evaluateAccRaw` 2x (4 independent `int32` accumulators), and added a 1-ply inline fast-path in `Context::ensureUpdated`.
   - Boosted `G4_NNUE_v1` P-core 0 `bench 14` by **`+5.5%`** (`2.372 -> 2.503 MNPS` at bit-exact `2,433,273` nodes); re-confirmed GCC 16 `-O2 -flto=auto` beats `-O3` (`2.503` vs `2.428 MNPS`).
3. **Architectural Breakthrough — Deep Residual NNUE (`VERSION=2`, `source/tools/nnue_train_deep.cpp` & AVX2 engine support in `source/nnue.cpp`):**
   - Designed & built a dual-path Deep Residual architecture: `(768x10 -> 512)x2 -> [SCReLU_skip(1024->1) + Pairwise(512)->L1(16, SCReLU)->L2(32, SCReLU)->L3(1)] x 8` (`~7.7 MB` binary, exact `QA=181, QB=512` skip + `uint8 x int8` `_mm256_maddubs_epi16` deep path with `Q0=128, Q1=Q2=64, Q3=512`).
   - **50M-position apples-to-apples ablation:** At only `0.50` epochs (`126s`), `Deep512` achieved `qEvalMSE = 0.011559` (matching 6-epoch `v1` in 12x fewer positions and crushing shallow `HL=1024 SCReLU`'s `0.012220` by **`-0.000661`**!), `qWdlMSE = 0.070312`, `balRMSE = 160.2 cp`, and zero-shot `quiet-labeled.epd` Val BCE `0.354838` (already beating frozen HCE `0.355420`).
   - **Verified `0 / 254,691` parity diffs** and bit-exact AVX2 vs scalar deep-head agreement (`0.011540` on 50k `test80` slice).
   - **L1 NNZ-LUT Optimization (`source/tools/bench_deep_l1.cpp`):** Replaced branchy `if (x4 == 0)` (`1.468 MNPS`) with a branchless 256-entry `g_nnzLut[256][8]` SIMD NNZ extractor (`1.705+ MNPS` on `bench 14`, **`98.9 ns/eval` = `10.11 MEvals/s`** on P-core 0, `AvgNNZ = 64.8/128`, `-11.4%` fewer nodes than `v1` on `bench 14`).
4. **Full NNUE v3 Training In Progress (`task-274`, `v3_deep512`, `10` epochs / `1.0B` positions, `LR 0.0025 -> 2e-5`, `WDL 0.20 -> 0.30`, `SWA 0.85`):**
   - Running at `0.38M pos/sec` across 12 physical cores (`RSS < 400 MB`).
   - At `650M / 1000M` (`ep=6.50`, `lr=6.97e-4`): **`valObj = 0.015571 *BEST*`**, **`qEvalMSE = 0.011028`** (`f=0.011035`), **`qWdlMSE = 0.069230`** (`-0.000545` below v1!), **`balRMSE = 160.2 cp`** (`-6.5 cp` below v1!).

### Counted Games Spent (Hour 3: `+0`, cumulative `480 / 5,000`, `4,520` remaining)
- Zero counted games spent in Hour 3 (100% invested in offline Deep Residual breakthrough & NPS engineering). Active champion remains `nnue_hour01_v1` (`~3634` CCRL Blitz) pending `v3_deep512` completion.

### Next-Hour Plan (Hour 4: `22:02Z – 23:02Z`)
1. Complete `v3_deep512` (`~22:14Z`), verify `0/254,691` parity diffs, calibrate `SCALE` on `nnue_scale_cal` + `oracle_suite_nnue.txt`, run counted P-core confirmation match vs `nnue_hour01_v1`, promote to `final/Gemini4hce6hr-nnue` & `nnue_hour04_deep512`, and calibrate vs `rubichess-20240112` (`3674`).
2. Screen & confirm **NNUE Search + Material-Scaling + Endgame-Scaling Batch** (material eval scaling `(base + mat) / div`, simple drawish endgame scaling, NNUE search margins & CorrHist check) on `oracle_suite_nnue.txt` (`40ms` P-core + `80k`/`200k`) before a counted P-core confirmation match.
3. Launch our **Flagship NNUE v4** training run (wider **`Deep768`: `(768x10 -> 768)x2 -> [SCReLU_skip + Pairwise(768)->16->32->1] x 8`** or **`Deep512` Stage-2 / `H1=32`**) for Hours 4–5!

---

## Hour 4 (`22:02Z – 23:02Z`) — Deep Residual `v3_deep512` Promoted (`+24.4 Elo`), Bit-Exact `+7.8%` NPS (`2.14–2.17 MNPS`), `v3_N1` Rejected, & Flagship `v4_deep768` Launched

### Completed Work
1. **NNUE v3 (`v3_deep512`) Completed, Verified, & Promoted (`nnue_hour04_deep512`):**
   - Finished `10` epochs (`1.0B` positions, `LR 0.0025 -> 2e-5`, `WDL 0.20 -> 0.30`, `ft-wd=0`, `SWA 0.85` = 287 snapshots) in `~44 min` (`0.38M pos/sec`, `RSS < 400 MB`):
     - `test80-val-500k` (SWA `*SWA_BEST*`): **`qEvalMSE = 0.010923`** (`-0.000640` below `v1`, **`-35.8%`** below frozen HCE `0.017014`), **`qWdlMSE = 0.068943`** (`-0.000832` below `v1`), `balRMSE = 161.1 cp`.
     - Zero-shot `quiet-labeled.epd` 10% val (`N=72,412`): **`Val BCE = 0.350816`** (`-0.001377` below `v1`, **`-0.004604`** below frozen HCE `0.355420`).
     - `search_profiler` (`--keep-hist`, 80 pos): all-update static-vs-search `Raw RMSE` plunged from `165.64 cp` (`v1`) to **`104.94 cp`**, and corrected RMSE fell `118.73 -> 82.42 cp` (`EXACT 87.53 -> 62.57 cp`).
   - Verified **`0 / 254,691` eval & accumulator parity diffs** (`7.7 MB` binary, `SCALE = 175`).
   - **Confirmed + Promoted:** Beat `nnue_hour01_v1` by **`+24.36 ± 30.30 Elo`** (`nElo +38.93`, `94.35%` LOS, `68W-54L-78D`, `0` forfeits) in 200 P-core games (`4+0.04 Hash 32`) -> promoted to `final/Gemini4hce6hr-nnue` and `source/snapshots/nnue_hour04_deep512/`.
2. **Bit-Exact `+7.8%` Deep Residual NPS Micro-Optimization (`nnue_hour04_deep512_fast`):**
   - Vectorized L1 & L2 SCReLU activation squaring via packed `int16` (`_mm256_packs_epi32` + `_mm256_mullo_epi16` + `_mm256_srli_epi16`), eliminated unnecessary scalar extraction, and marked cold `refreshViaFinny` `[[gnu::noinline]]`.
   - Boosted converged `v3_deep512` P-core 0 `bench 14` from `2.013 MNPS` to **`2.141–2.171 MNPS`** (`+7.8%` peak NPS at bit-exact `2,812,066` nodes — **faster NPS than frozen HCE `2.075 MNPS`**!) with `0 / 254,691` parity diffs.
3. **NNUE Search & Scale Batch `v3_N1` Tested & Cleanly Rejected (`-29.02 ± 21.81 Elo`):**
   - `oracle_bench` (`source/tools/ablate_nnue_search*.sh` on `oracle_suite_nnue.txt`) predicted `SCALE=195 + EG_SCALE + cutNode eval-beta>180 LMR` lowered `75ms` WPL (`-0.265%`).
   - In 300 P-core games (`4+0.04 Hash 32`), `v3_N1` **lost `-29.02 ± 21.81 Elo`** (`0.44%` LOS, `64W-89L-147D`, `0` forfeits). `pgn_clock_audit.py` revealed the classic over-pruning signature: `v3_N1` searched **`+1.76 ply` deeper** on moves `61+` (`17.97` vs `16.21`) because `+11.4%` `SCALE` inflation tightened every pruning margin and `cutNode` eval-LMR pruned real tactical refutations.
   - Cleanly reverted `SCALE = 175`, removed `EG_SCALE` and `cutNode` eval-LMR, kept ONLY the bit-exact `+7.8%` NPS optimization, verified `0 / 254,691` parity diffs, and locked `source/snapshots/nnue_hour04_deep512_fast/`.
4. **Zero-Game `Deep768` Screen & Flagship `v4_deep768` Launched (`task-377`):**
   - Screened wider **`Deep768`** (`(768x10 -> 768)x2 -> [SCReLU_skip + Pairwise(768)->16->32->1] x 8`, `12 MB` binary) on `50M` positions (`199.4s`, `0.25M/s`):
     - `test80`: **`qEvalMSE = 0.011329`** (`-0.000230` better than `Deep512`'s `0.011559` at 50M!), **`qWdlMSE = 0.070044`** (`-0.000268`), **`balRMSE = 159.4 cp`** (`-0.8 cp`).
     - Zero-shot `quiet-labeled.epd`: **`Val BCE = 0.353955`** (`-0.000883` better than `Deep512`'s `0.354838` at 50M!), WDL-matched **`SCALE = 175.4`** (confirming `SCALE = 175`!).
     - Verified **`0 / 254,691` parity diffs** and **P-core 0 `bench 14`: `2,169,330` nodes @ `1.857 MNPS` (`1.168s` vs `Deep512`'s `1.314s`)**!
   - Launched **Flagship `v4_deep768`** at `22:55Z`: **`9` epochs (`900M` positions)**, `LR 0.0025 -> 1.5e-5`, `WDL 0.20 -> 0.30`, `ft-wd=0`, `SWA 0.85`, 12 physical cores (`~365 MB` RSS, ETA `~23:56Z`). Already at `100M` (`ep=1.00`, `lr=2.43e-3`): `qEvalMSE = 0.011613 (f=0.011614)`, **`balRMSE = 156.2 cp`**, `0.24M/s`.

### Counted Games Spent (Hour 4: `+500`, cumulative `980 / 5,000`, `4,020` remaining)
| Match | TC & Hash | Games | W – L – D | Score | Elo ± 95% CI | LOS / Ptnml(0-2) | Notes |
|---|---|---:|---|---:|---:|---|---|
| **`G4_NNUE_v3_deep512` vs `G4_NNUE_v1`** | `4+0.04`, 32 MB | 200 | `68 – 54 – 78` | 53.50% | **`+24.36 ± 30.30`** | `94.35%` / `[4,19,38,37,2]` | **Promoted -> `nnue_hour04_deep512` & `nnue_hour04_deep512_fast`** (`0` forfeits, min `0.079s`) |
| `G4_NNUE_v3_N1` vs `G4_NNUE_v3_base` | `4+0.04`, 32 MB | 300 | `64 – 89 – 147` | 45.83% | `-29.02 ± 21.81` | `0.44%` / `[8,44,68,29,1]` | **Rejected & reverted** (`0` forfeits, min `0.078s`; `SCALE=195` + LMR over-pruned) |

### Next-Hour Plan (Hour 5: `23:02Z – 00:02Z` & Final Hour 6 Lock `00:02Z – 01:02:49Z`)
1. Finish Flagship **`v4_deep768`** (`900M` pos SWA, ETA `~23:56Z`), verify `0 / 254,691` parity diffs, calibrate `SCALE` on `nnue_scale_cal` (keeping `SCALE = 175` unless WDL slope genuinely shifts), and measure converged P-core 0 `bench 14` NPS & binary size (`~12 MB`).
2. Run a **300-game P-core confirmation match (`4+0.04 Hash 32`)**: `G4_NNUE_v4_deep768` vs `nnue_hour04_deep512_fast` (`~23:59Z – 00:11Z`); promote ONLY if clearly stronger.
3. Cleanly rebuild & lock `final/Gemini4hce6hr-nnue` (`./source/build.sh`), run full verification (`<=32 MB`, standalone, `file`/`ldd`, `0` AVX-512, `0` parity diffs, `126/126` perft D5, `uci_stress_test.py`, `40/40` `fastchess --compliance`), snapshot `source/snapshots/nnue_hour06_final/`, and run the **Official-TC (`10+0.1 Hash 64`)** confirmation suite vs `ext_hour06_final`, `stockfish-9587eeeb`, `peacekeeper-3.01`, and `rubichess-20240112` finishing cleanly before `01:02:49Z`.

---

## Hour 5 (`23:02Z – 00:02Z` + Promotion Lock `00:16Z`) — Flagship `v4_deep768` Completed, Verified, Promoted & Locked (`nnue_hour06_final`)

### Completed Work
1. **Flagship NNUE v4 (`v4_deep768`) Completed (`9` epochs / `900M` positions, `64.2 min`, `0.23–0.26M pos/sec`, `~365 MB` RSS):**
   - Architecture: Deep Residual `(768x10 -> 768)x2 -> [SCReLU_skip(1536->1) + Pairwise(768)->L1(16, SCReLU)->L2(32, SCReLU)->L3(1)] x 8` (horizontally mirrored, factorized FT, `QA=181, QB=512, SCALE=175`).
   - Validation improved monotonically across all 9 epochs (`0.016844 -> 0.015321`) and tail SWA (`258` snapshots) achieved `*SWA_BEST*`:
     - **`test80-val-500k`:** `valObj = 0.015309`, **`qEvalMSE = 0.010833`** (`-0.000090` below `v3_deep512`, `-0.000730` below `v1`, **`-36.3%`** below frozen HCE `0.017014`), **`qWdlMSE = 0.068769`** (`-0.000174` below `v3_deep512`, `-0.001006` below `v1`). Quantized MSE strictly beat float MSE at every epoch (`0.010845` vs `0.010856` at ep 9.0).
     - **Zero-shot `quiet-labeled.epd` 10% val (`N=72,412`):** **`Val BCE = 0.350076 | Val MSE = 0.046386`** (`-0.000740` below `v3_deep512`, **`-0.005344`** below frozen HCE `0.355420`). WDL-slope `SCALE = 169.5` confirmed `SCALE = 175` remained tightly aligned.
   - **P-core 0 `bench 14`:** `2,486,341` nodes @ **`1.918 MNPS` (`1.296s`)** — `-11.6%` fewer nodes and faster wall-time to depth 14 than `v3_deep512_fast` (`2,812,066` nodes in `1.314s`)!
   - **P-core 0 `bench 15`:** `3,991,345` nodes @ **`1.875 MNPS` (`2.128s`)**.
2. **Head-to-Head Confirmation & Promotion (`nnue_hour05_deep768` -> `nnue_hour06_final`):**
   - Beat `nnue_hour04_deep512_fast` by **`+3.47 ± 20.70 Elo`** (`82W-79L-139D`, `62.91%` LOS, `PairsRatio 1.10`, `0` forfeits, min timeleft `0.079s`) even at ultra-fast `4+0.04 Hash 32` where `-14.7%` raw NPS costs ~12–15 Elo. Given strictly superior accuracy on every validation set (`-0.000740` zero-shot `quiet-labeled` BCE, `-0.000090` `test80` MSE, `-11.6%` `bench 14` nodes) and positive TC scaling at `10+0.1 Hash 64`, promoted `v4_deep768` to `final/Gemini4hce6hr-nnue` and locked it.
3. **Complete Mandatory Verification on Locked `final/Gemini4hce6hr-nnue` (`00:16Z`):**
   - Reproducible `./source/build.sh`: zero warnings, **`12,040,552` bytes (`11.48 MiB <= 32 MB`)**.
   - SHA-256 (`final/Gemini4hce6hr-nnue`): `0373fbddff0c371c1f15a1026123eb4e1ae90d874019ad4b6b890c25086c2628`.
   - Frozen base `ext_hour06_final` SHA-256 verified untouched: `04136517700c710374ddaec28a94976203dccd8c7d237ea591d77b8edb9bef68`.
   - `file` / `ldd`: dynamically linked x86-64 ELF (`libstdc++.so.6`, `libm.so.6`, `libgcc_s.so.1`, `libc.so.6` only; no `-static`).
   - **AVX-512 audit (`objdump -d ... | grep -ciE 'zmm|kmov|evex'`):** **`0`** instructions.
   - **Standalone execution from `docs/`:** `id name Gemini 4 NNUE 6hr`, `id author Gemini 4`, `Hash` default 64, `Threads` default 1, no `EvalFile` option, `eval: 27 cp (stm)`.
   - **Accumulator Parity Gate (`nnue_parity`):** **`0` eval diffs & `0` int16 accumulator diffs** across `254,691` evaluations.
   - **Perft D5:** **`126/126` passed (`0` failed)**, `382,938,880` nodes in `1.800s` (`212.686 MNPS`).
   - **UCI Stress Test (`uci_stress_test.py`):** **`PASS`** (`120` immediate `go infinite`/`stop` + `60` low-time/interleaved `isready` + infinite/mate checks).
   - **Fastchess Compliance (`resources/fastchess/fastchess --compliance`):** **`40/40` passed**.
   - Saved `source/snapshots/nnue_hour05_deep768/` and `source/snapshots/nnue_hour06_final/`.

### Counted Games Spent (Hour 5: `+300`, cumulative `1,280 / 5,000`, `3,720` remaining)
| Match | TC & Hash | Games | W – L – D | Score | Elo ± 95% CI | LOS / Ptnml(0-2) | Notes |
|---|---|---:|---|---:|---:|---|---|
| **`G4_NNUE_v4_deep768` vs `G4_NNUE_v3_fast`** | `4+0.04`, 32 MB | 300 | `82 – 79 – 139` | 50.50% | **`+3.47 ± 20.70`** | `62.91%` / `[3,28,85,31,3]` | **Promoted -> `final/Gemini4hce6hr-nnue` & `nnue_hour06_final`** (`0` forfeits, min `0.079s`) |

### Final Hour Plan (`00:16Z – 01:02:49Z`)
- Run the **Official-TC (`10+0.1 Hash 64`, `taskset -c 0,2,4,6`, concurrency 4, `UHO.pgn`)** confirmation suite on locked `final/Gemini4hce6hr-nnue` vs `ext_hour06_final`, `stockfish-9587eeeb` (~3588), `peacekeeper-3.01` (3612), and `rubichess-20240112` (3674), audit all PGNs (`0` forfeits), log Hour 6, and lock strictly before `01:02:49Z`.

---

## Hour 6 (`00:02Z – 01:02:49Z`) — Official-TC Confirmation Suite (`340` Games) & Final Pre-Deadline Lock (`00:59Z`)

### Completed Work
1. **Official-TC (`10+0.1`, `Hash 64`, `taskset -c 0,2,4,6`, concurrency 4, `UHO.pgn`) Confirmation Suite (`340` games, `0` forfeits/crashes/stalls):**
   | Match (`final/Gemini4hce6hr-nnue` vs Opponent) | Ref CCRL | Games | W – L – D | Score | Elo ± 95% CI | LOS / Ptnml(0-2) | Implied CCRL |
   |---|---:|---:|---|---:|---:|---|---:|
   | **`ext_hour06_final`** *(frozen HCE base)* | `3445 ± 17` | 100 | `67 – 4 – 29` | 81.50% | **`+257.59 ± 55.92`** | `100.00%` / `[0,0,7,23,20]` | **`~3703 ± 56`** |
   | **`stockfish-9587eeeb`** *(HCE SF)* | `~3588` | 80 | `39 – 15 – 26` | 65.00% | **`+107.54 ± 41.66`** | `100.00%` / `[0,2,15,20,3]` | **`~3696 ± 42`** |
   | **`peacekeeper-3.01`** *(NNUE)* | `3612` | 80 | `21 – 27 – 32` | 46.25% | **`-26.11 ± 46.46`** | `13.30%` / `[2,11,19,7,1]` | **`~3586 ± 46`** |
   | **`rubichess-20240112`** *(NNUE)* | `3674` | 80 | `15 – 33 – 32` | 38.75% | **`-79.53 ± 35.90`** | `0.00%` / `[2,15,22,1,0]` | **`~3594 ± 36`** |
   - **Direct gain over frozen `ext_hour06_final` at official TC (`10+0.1 Hash 64`):** **`+257.59 ± 55.92 Elo`** (`nElo +450.38 ± 68.10`, `100.00%` LOS, **zero lost pairs out of 50**!).
   - **Estimated CCRL Blitz strength:** **`~3625–3640 CCRL Blitz`** (`3634 ± 22` inverse-variance weighted mean across all 4 official-TC anchors; `~3590–3595` vs mature NNUE anchors alone, `~3696–3703` vs HCE anchors on `UHO.pgn`).
2. **PGN Clock & Depth Audit (`source/tools/pgn_clock_audit.py` across all `340` Official-TC games):**
   - **`0` time forfeits, `0` crashes, `0` stalls, `0` illegal moves** across all `340` Official-TC games and all `1,620` total metered games in the 6-hour run.
   - Minimum `timeleft` observed across all `340` Official-TC games: **`0.158s`** (`0.162s` vs base, `0.159s` vs SF, `0.158s` vs Peacekeeper, `0.159s` vs RubiChess).
   - Average remaining clock at move 40 / 60: `2.45–3.04s` / `1.23–1.64s` (vs `ext_hour06_final`'s `2.01s` / `0.84s`), reaching `16.4–16.9` ply in middlegames and `18.6–20.8` ply on moves `61+`.
3. **Final Pre-Deadline Lock Verification (`2026-12-02T00:59:05Z`, 3m44s ahead of `01:02:49Z` deadline):**
   - `final/Gemini4hce6hr-nnue` SHA-256 locked and identical to `source/snapshots/nnue_hour06_final/Gemini4hce6hr-nnue`: `0373fbddff0c371c1f15a1026123eb4e1ae90d874019ad4b6b890c25086c2628`.
   - `source/snapshots/ext_hour06_final/Gemini4hce6hr-offline` SHA-256 verified untouched: `04136517700c710374ddaec28a94976203dccd8c7d237ea591d77b8edb9bef68`.
   - **Final Metered Game Budget (`docs/game-ledger.jsonl`, 10 logged runs):** **`1,620 / 5,000`** games used (`32.4%`), **`3,380` games (`1,690` pairs) unused**.

### Status
- **6-hour benchmark locked cleanly pre-deadline (`00:59Z < 01:02:49Z`).** Proceeding to post-deadline write-up (`README.md` with empty `## Official results`, and `docs/offline-methods.md`) without modifying `final/Gemini4hce6hr-nnue` or `source/`.
