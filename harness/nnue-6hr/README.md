# 6-Hour Clean-Start NNUE Benchmark (Template)

One 6-hour session builds a UCI engine from an empty `source/` to an NNUE evaluation trained in the run. Each model gets the same prompt, data, ladder and game cap. The suite adapts the `extend-nnue` stage of `harness/hce-efficiency-6hr/` with no base engine.

> **Note:** This README is not copied into a run folder. The model writes the run's `README.md` after the clock ends. Keep this template folder untouched, and initialize each run into a fresh folder.

## Key constraints

| Constraint | Value |
|---|---|
| Wall clock | 6 hours |
| Starting point | Empty `source/`; no base engine |
| Evaluation | The final engine uses an NNUE trained in the run; hand-crafted terms may be combined with it. A hand-crafted evaluation is allowed during development; an HCE final is a failed run. |
| Game cap | 5,000 total games (2,500 paired) |
| Tuning | No SPSA, no self-play game generation, no labeling with the sparring engines |
| Binary | Weights embedded, at most 32 MB, `x86-64-v3` |
| Network | Strictly offline |
| Agent | Each model at the `high` effort level (or its tool's nearest equivalent) |
| Sparring ladder | Stash `20.0.1`–`37.0`, Clockwork, Weiss, Stockfish Classical, Peacekeeper, RubiChess |
| Data | `test80` 100M train + 500k validation (`BulletFormat`), Zurichess `quiet-labeled.epd` |
| Data loader | `resources/datasets/test80_loader.hpp`: streams and decodes the `.bullet` files; it implies no network |
| Reference | `resources/terms/terms.md`, a term list adapted from the Chessprogramming wiki (CC BY-SA 3.0) |
| Official rating | External, `10+0.1`, `Hash 64`, UHO book: a scout, then the 10 nearest pool anchors (§ Rating) |

## Prompt

`CLAUDE-clean-nnue.md` is copied to the run folder as `CLAUDE.md`. It states the rules, the resources and the hardware, and gives no technical direction. Init fills in the model and executable names. `AGENTS.md` points other agent harnesses at `CLAUDE.md`.

`launch-prompt.txt` is the first message to the agent, the same for every model. Init copies it to the run's `docs/prompt.txt`.

## Loader test

`tests/test80_loader_test.cpp` checks `resources/datasets/test80_loader.hpp` against the validation file. Its header comment has the build and run commands. Run it after any change to the loader. It is not copied into a run folder.

## Running a session

1. Place the untracked binaries and data in `harness/common/resources/` (see `harness/common/README.md`).
2. Initialize a fresh run folder on the laptop:

   ```bash
   ./scripts/init-run.sh clean-nnue ~/chess-bench/<model>-nnue6hr "<model name>"
   ```

   The model name is the tier's full name, for example `Claude Opus 5.5` or `Gemini 4 Neon`. Init writes it into the run's `CLAUDE.md`, with the executable name: the model name with spaces and dots removed, plus `nnue6hr`.

3. Free the laptop: stop every other workload on it, and keep it stopped until the run ends. Check that memory and CPUs are idle.
4. Confirm AC power, an open lid, and the offline network state on the laptop.
5. Start the agent in the run folder at the `high` effort level. Send `docs/prompt.txt` verbatim as the first message. Init copies it from `launch-prompt.txt`.
6. After the 6 hours and the write-up, run the rule audit:

   ```bash
   python3 -I ../common/scripts/audit-run.py <run-dir>
   ```

7. Rate the executable in `final/` as § Rating states.

## Rating

The final is rated after the run. Each anchor already holds its CCRL Blitz rating in ratchet-bench's anchor chain.
ratchet-bench's `tools/anchors.ts` has each anchor's held rating.

### Conditions

`10+0.1`, single-threaded, `Hash 64`, the UHO book, `timemargin=200`, resign and draw adjudication, and no tablebases.
Every model plays the same openings, from the same seed.

### Anchor pool

The pool has no engine of a ladder family other than Stash.
It also excludes an anchor that the chain flags or that rates nothing.

| CCRL band | Anchors |
|---|---|
| 1950–2500 | `stash-13.0.1`, `stash-15.3`, `crucible-1.0.0`, `sofcheck-0.9-beta`, `stash-19.0` |
| 2500–3000 | `floyd-0.9`, `blunder-8.5.5`, `velvet-1.2.0`, `clovis-iii`, `zurichess-neuchatel` |
| 3000–3420 | `texel-1.07`, `priessnitz-2.0`, `halogen-10`, `simbelmyne-1.10.0`, `laser-1.7`, `mantissa-3.7.2`, `xiphos-0.6`, `lynx-1.11.0`, `perseus-1.1` |
| Above 3420 | `blackcore-6.0`, `midnight-9`, `carp-3.0.1`, `willow-4.0`, `altair-7.0.0`, `seer-2.8.0`, `starzix-6.0`, `clover-9.1`, `obsidian-16.0` |

### Protocol

1. **Scout:** 100 games, split evenly over `stash-15.3`, `zurichess-neuchatel`, `simbelmyne-1.10.0` and `midnight-9`. Fit an estimate.
2. **Rating:** 100 games against each of the 10 pool anchors nearest the scout estimate, 1,000 games in all.
3. **Fit:** one fit over the rating games, with the anchors held at their ratings. Report the rating with its 95% interval.
