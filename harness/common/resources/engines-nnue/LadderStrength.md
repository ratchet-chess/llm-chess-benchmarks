# Calibration Ladder (Pure HCE + Upper NNUE Rungs)

All engines in `resources/engines/` are static Linux `x86-64-v3` binaries with self-contained embedded evaluation/networks. They are provided strictly for counted calibration games via `resources/fastchess/fastchess` — never for position labeling, move-oracle scoring, or evaluation distillation.

| Binary | Engine & Commit/Version | Eval Class | CCRL Blitz Scale | Notes |
|---|---|---|---:|---|
| `stash-20.0.1` | Stash v20.0.1 | Pure HCE | `2509` | CCRL Blitz |
| `stash-21.0` | Stash v21.0 | Pure HCE | `2714` | CCRL Blitz |
| `stash-25.0` | Stash v25.0 | Pure HCE | `2937` | CCRL Blitz |
| `stash-30.0` | Stash v30.0 | Pure HCE | `3166` | CCRL Blitz |
| `stash-33.0` | Stash v33.0 | Pure HCE | `3286` | CCRL Blitz |
| `stash-37.0` | Stash v37.0 | Pure HCE | `3418` | CCRL Blitz |
| `clockwork-641d9f5` | Clockwork (`641d9f5`) | Pure HCE | `~3498` | Chain-placed on CCRL Blitz scale |
| `weiss-c735b8f` | Weiss (`c735b8f`) | Pure HCE | `~3516` | Chain-placed on CCRL Blitz scale |
| `stockfish-9587eeeb` | Stockfish Classical (`9587eeeb`, final pre-NNUE commit) | Pure HCE | `~3588` | Chain-placed on CCRL Blitz scale |
| `peacekeeper-3.01` | Peacekeeper v3.01 (`41492f17`) | NNUE | `3612` | CCRL Blitz (`3612 ± 9`) |
| `rubichess-20240112` | RubiChess 20240112 (`3b469d3f`, `nn-c257b2ebf1`) | NNUE | `3674` | CCRL Blitz (`3674 ± 9`) |
