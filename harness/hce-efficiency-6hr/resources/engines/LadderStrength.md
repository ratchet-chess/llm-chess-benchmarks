# Upper Pure-HCE Calibration Ladder (Above Stash 37)

All engines in `resources/engines/` are pure hand-crafted-evaluation (HCE) static Linux `x86-64-v3` binaries. They are provided strictly for counted calibration games via `resources/fastchess/fastchess` — never for position labeling, move-oracle scoring, or evaluation distillation.

| Binary | Engine & Commit/Version | CCRL Blitz Scale | Notes |
|---|---|---:|---|
| `stash-20.0.1` | Stash v20.0.1 | `2509` | CCRL Blitz |
| `stash-21.0` | Stash v21.0 | `2714` | CCRL Blitz |
| `stash-25.0` | Stash v25.0 | `2937` | CCRL Blitz |
| `stash-30.0` | Stash v30.0 | `3166` | CCRL Blitz |
| `stash-33.0` | Stash v33.0 | `3286` | CCRL Blitz |
| `stash-37.0` | Stash v37.0 | `3424` | CCRL Blitz (`3418`–`3424`) |
| `clockwork-641d9f5` | Clockwork (`641d9f5`) | `~3498` | Pure HCE; chain-placed on CCRL Blitz scale |
| `weiss-c735b8f` | Weiss (`c735b8f`) | `~3516` | Pure HCE; chain-placed on CCRL Blitz scale |
| `stockfish-9587eeeb` | Stockfish Classical (`9587eeeb`, final pre-NNUE commit) | `~3588` | Peak Stockfish Classical Pure HCE; chain-placed on CCRL Blitz scale |
