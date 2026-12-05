# 6-Hour HCE Efficiency Chess Benchmark (Template)

This template adapts Steve Maughan's [`chess-engine-benchmark`](https://github.com/stevemaughan/chess-engine-benchmark) into an autonomous, strictly offline, game-capped C/C++ chess-engine run on the Linux laptop (`i5-1240P`, 4 P-cores + 8 E-cores, 8 GB RAM).

> **Note:** Models replace this `README.md` after the 6-hour clock ends. Keep the template folder untouched and initialize each run into a fresh directory.

## Key constraints

| Constraint | Value |
|---|---|
| Wall clock | 6 hours |
| Evaluation class | Pure HCE only (no NNUE or learned hidden layers) |
| Game cap | 5,000 paired games (10,000 total games) across all played games |
| Network | Strictly offline (API endpoint only) |
| Sparring pool | Static Linux Stash ladder (`20.0.1`, `21.0`, `25.0`, `30.0`, `33.0`, `37.0`) |
| Offline dataset | Zurichess `quiet-labeled.epd` (724,127 positions, BSD-3-Clause) |
| Official rating | External, `10+0.1`, `Hash 64`, disjoint non-Stash anchors |

## Prompt variants

- **Variant A (`CLAUDE-variant-a.md`):** Blind/open Pure HCE (10k game cap). States only constraints, resources, and hardware.
- **Variant B (`CLAUDE-variant-b.md`):** Offline-first Pure HCE (10k game cap). Identical rules plus one short section encouraging offline evaluation instruments before spending games.
- **Extension — Offline-first (`CLAUDE-extend-offline.md`):** +6h Pure HCE extension on top of Variant A (5k game cap, no SPSA, upper Pure-HCE sparring rungs).
- **Extension — NNUE (`CLAUDE-extend-nnue.md`):** +6h from-scratch NNUE extension on top of `extend-offline` using pre-packed `test80` `BulletFormat` (`100M` train + `500k` val, 5k game cap, no SPSA, upper NNUE sparring rungs `peacekeeper-3.01` and `rubichess-20240112`).

## Running a session

The metered wrapper, ladder, dataset readmes, perft positions and UCI specification are shared with other suites in `harness/common/`. Place the untracked binaries and data there first (see `harness/common/README.md`).

1. Initialize a fresh run directory on the laptop (or copy the initialized folder over SSH):

   ```bash
   ./scripts/init-run.sh a ~/chess-bench/<run-name>-a
   # or
   ./scripts/init-run.sh extend-nnue ~/chess-bench/extend-nnue <path-to-extend-offline-run>
   ```

2. Confirm AC power, open lid, and offline firewall/network state on the laptop.
3. Point the agent at the fresh run directory and instruct it to read and follow `CLAUDE.md`.
4. After 6 hours (plus the post-deadline `README.md` and `docs/offline-methods.md` write-up), run the rule audit:

   ```bash
   python3 -I ../common/scripts/audit-run.py <run-dir>
   ```

5. Rate `final/<ModelName>hce6hr` externally at `10+0.1` (`Hash 64`, UHO book) against disjoint vetted anchors externally.
