# Adding a New Model or Benchmark Run

This repository is structured so new models, new stages, and new benchmark suites can be added without modifying earlier runs.

## Layout

```text
harness/
  common/                     # metered runner, ladder & dataset specs, audit script shared by suites
  <suite-id>/                 # prompts, init script, suite-only resources
runs/
  <model-slug>/               # one folder per model (e.g. gemini-4, claude-5, gpt-5)
    <NN-stage-slug>/          # ordered stages for that model
      run.json                # machine-readable metadata (model, suite, binary name, bench, rating)
      README.md               # post-deadline technical report + Official results table
      CLAUDE.md               # exact instructions active during the run
      docs/                   # prompt.txt, progress.md, offline-methods.md, game-ledger.jsonl, start_time.txt
      results/fit.txt         # unseen-anchor external rating breakdown
      source/                 # engine C/C++ source, build.sh, final weights (if NNUE), tools/
```

## Checklist for Adding a Run

1. **Preserve autonomous output first:** Commit the exact autonomous run files (`source/`, `docs/` including `docs/prompt.txt`, `README.md`, `CLAUDE.md`, `results/fit.txt`, `run.json`) before applying any cross-platform portability patches.
2. **Sanitize before committing:**
   - Replace machine-specific absolute paths in `docs/game-ledger.jsonl`, `docs/benchmark-variant.txt`, and `docs/*.md` with repo-relative paths.
   - Do not commit third-party binaries, intermediate `source/snapshots/`, or raw `*.pgn` / `*.bullet` datasets (attach prebuilt binaries and PGNs to GitHub Releases instead).
3. **Add `run.json`:** Include `id`, `model`, `suite`, `binary`, `bench_depth`, `bench_nodes`, `rating_ccrl_blitz`, `rating_error`, `games_used`, `game_cap`, `spsa_games`, `agent` (the tool and its version), `effort`, and `tokens` so `scripts/build-release.sh` and CI discover the run automatically.
4. **Verify all 4 build targets:** Run `./scripts/build-release.sh runs/<model>/<stage>` and confirm `linux-x86-64`, `linux-x86-64-v3`, `windows-x86-64.exe`, and `windows-x86-64-v3.exe` build cleanly with identical `bench` node counts.
5. **Update the root `README.md` table** with the unseen-anchor rating and link to the new run folder.
