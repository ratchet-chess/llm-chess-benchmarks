# Attribution and Provenance

## Origin and Inspiration

This benchmark suite is inspired by and adapted from Steve Maughan's [`chess-engine-benchmark`](https://github.com/stevemaughan/chess-engine-benchmark), which pioneered time-boxed, autonomous LLM chess-engine builds with local `fastchess` calibration and post-run rating verification. The harness here adapts that format to 6-hour windows with hard metered game caps, offline-first diagnostics, and unseen external anchor pools.

## AI Authorship Disclosure

All engine code, offline tools, and run reports under `runs/` were produced autonomously by AI coding models operating strictly offline under the benchmark rules in `harness/`, with human-designed harness scripts, dataset preparation, and post-run rating verification.

Post-run portability patches (adding baseline `x86-64` non-BMI2/non-AVX2 fallbacks and Windows MinGW `.incbin` section guards) are committed separately on top of the unmodified autonomous run commit so `git log` preserves each model's exact original output.

## Training Data and External Resources

No third-party engine binaries or large datasets are committed to this repository. Where a benchmark stage trained weights or validated against public datasets, the upstream sources and licenses are:

1. **Stockfish `master-binpacks` (`test80-2022-08-aug-16tb7p.v6-dd.min.binpack`)**
   - Source: `https://huggingface.co/datasets/official-stockfish/master-binpacks` (Lc0 T80 self-play rescored with Stockfish / tablebases)
   - License: Open Database License (ODbL)
   - Used to train the from-scratch NNUE weights in `runs/gemini-4/03-nnue-6hr-test80/source/nnue_weights.bin`.

2. **Zurichess `quiet-labeled.epd`**
   - Source: `https://bitbucket.org/zurichess/tuner/downloads/tuner.7z`
   - License: BSD-3-Clause (Copyright (c) 2014-2016, The Zurichess Authors; full text in `harness/common/resources/datasets/LICENSE.zurichess`)
   - Used for Texel tuning bootstrap in HCE stages and zero-shot cross-dataset validation in NNUE stages.

3. **Chessprogramming wiki (term list)**
   - Source: `https://www.chessprogramming.org/`, dump of 2026-06-23 (`https://archive.org/details/wiki-www.chessprogramming.org-20260623`)
   - License: Creative Commons Attribution-ShareAlike 3.0 Unported (CC BY-SA 3.0)
   - `harness/nnue-6hr/resources/terms/terms.md` is an adaptation under the same license: its term selection and names come from the wiki's titles and headings, and its descriptions are written fresh. Some names were changed to remove dating or ranking words. The notice is in `harness/nnue-6hr/resources/terms/LICENSE.terms`.

4. **Benchmark Infrastructure (not committed; fetched separately to reproduce runs)**
   - `fastchess`: `https://github.com/Disservin/fastchess` (MIT)
   - `UHO.pgn`: Unbalanced Human Openings (Stefan Pohl)
   - Sparring ladder engines: Stash, Clockwork, Weiss, Stockfish Classical, Peacekeeper, RubiChess (see `harness/common/resources/engines-nnue/LadderStrength.md`).
