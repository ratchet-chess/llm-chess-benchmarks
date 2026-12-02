#!/usr/bin/env python3
"""12-core SPSA Search Parameter Tuner using metered resources/fastchess/fastchess.

Tunes all 27 search, pruning, LMR, Singular Extension, and 7-table Correction History
parameters jointly using fixed-node games (nodes=35000-40000) across 12 physical cores,
with Polyak-Ruppert tail averaging over the final 40% of iterations.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path

# (name, init_val, min_val, max_val, c_step) — initialized from SPSA1 converged basin for HCE v6 + Lazy2
PARAMS = [
    ("rfpMult",        76.0,   45.0,  125.0,   8.0),
    ("rfpImpr",        52.0,   10.0,  105.0,   8.0),
    ("rfpOpp",         18.0,    0.0,   55.0,   5.5),
    ("razorBase",     158.0,   50.0,  380.0,  24.0),
    ("razorMult",     195.0,   50.0,  380.0,  24.0),
    ("nmpEvalDiv",    203.0,   80.0,  380.0,  24.0),
    ("nmpStaticMult",  23.0,    4.0,   55.0,   4.0),
    ("pcMargin",      190.0,   90.0,  360.0,  20.0),
    ("pcImpr",         46.0,    0.0,  120.0,  10.0),
    ("fpBase",        117.0,   20.0,  260.0,  16.0),
    ("fpMult",         89.0,   35.0,  165.0,  12.0),
    ("hlpMult",      2131.0,  700.0, 5200.0, 320.0),
    ("seeQuietMult",   21.0,    8.0,   48.0,   4.0),
    ("seeCapMult",     95.0,   30.0,  175.0,  12.0),
    ("lmrBase",       676.0,  250.0, 1300.0,  75.0),
    ("lmrDiv",       2201.0, 1300.0, 3600.0, 160.0),
    ("lmrHistDiv",   7533.0, 2500.0,15000.0, 850.0),
    ("lmrCapHistDiv",5917.0, 2000.0,15000.0, 850.0),
    ("seMargin",       21.0,   10.0,   42.0,   3.0),
    ("seDoubleMargin", 17.0,    5.0,   65.0,   5.0),
    ("corrPawnW",     103.0,   15.0,  220.0,  15.0),
    ("corrNpW",        55.0,   10.0,  160.0,  12.0),
    ("corrMinorW",     53.0,    5.0,  160.0,  12.0),
    ("corrMajorW",     39.0,    5.0,  160.0,  12.0),
    ("corrCont1W",     37.0,    0.0,  140.0,  10.0),
    ("corrCont2W",     38.0,    0.0,  140.0,  10.0),
    ("qDeltaMargin",  220.0,   60.0,  400.0,  25.0),
    ("capFpBase",     200.0,   60.0,  400.0,  28.0),
    ("capFpMult",     110.0,   40.0,  220.0,  18.0),
]

RE_GAMES = re.compile(r"Games:\s*(\d+),\s*Wins:\s*(\d+),\s*Losses:\s*(\d+),\s*Draws:\s*(\d+)")


def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def write_header(path: Path, values: dict[str, float], meta: str) -> None:
    lines = [
        "#pragma once",
        "",
        "#include <string>",
        "#include <iostream>",
        "",
        f"// SPSA-tuned search parameters ({meta})",
        "",
        "namespace SearchParams {",
        "",
        "#ifdef TUNING_OPTIONS",
        "#define SP_VAR inline int",
        "#else",
        "#define SP_VAR constexpr int",
        "#endif",
        "",
    ]
    for name, _, _, _, _ in PARAMS:
        iv = int(round(values[name]))
        lines.append(f"SP_VAR {name:<15} = {iv};")
    lines.append("SP_VAR aspDelta        = 16;")
    lines += [
        "",
        "#undef SP_VAR",
        "",
        "#ifdef TUNING_OPTIONS",
        "inline void printOptions() {",
        '    auto p = [](const char* n, int v) {',
        '        std::cout << "option name " << n << " type spin default " << v << " min -100000 max 100000\\n";',
        "    };",
    ]
    for name, _, _, _, _ in PARAMS:
        lines.append(f'    p("{name}", {name});')
    lines.append('    p("aspDelta", aspDelta);')
    lines += [
        "}",
        "",
        "inline bool setParam(const std::string& lname, int val) {",
    ]
    for name, _, _, _, _ in PARAMS:
        lines.append(f'    if (lname == "{name.lower()}") {{ {name} = val; return true; }}')
    lines.append('    if (lname == "aspdelta") { aspDelta = val; return true; }')
    lines += [
        "    return false;",
        "}",
        "#endif",
        "",
        "} // namespace SearchParams",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default="build_tools/g4_tune")
    ap.add_argument("--book", default="/tmp/uho_spsa.pgn")
    ap.add_argument("--iters", type=int, default=150)
    ap.add_argument("--rounds", type=int, default=6)  # 6 rounds * 2 = 12 games/iter
    ap.add_argument("--nodes", type=int, default=35000)
    ap.add_argument("--concurrency", type=int, default=12)
    ap.add_argument("--step-mult", type=float, default=0.45)
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--out", default="source/search_params_spsa.h")
    ap.add_argument("--log", default="build_tools/spsa_log.jsonl")
    args = ap.parse_args()

    book = args.book if Path(args.book).exists() else "resources/fastchess/UHO.pgn"
    rng = random.Random(args.seed)
    theta = {p[0]: p[1] for p in PARAMS}
    avg_start = int(args.iters * 0.6)
    avg_sum = {p[0]: 0.0 for p in PARAMS}
    avg_cnt = 0

    A = 0.1 * args.iters
    alpha = 0.602
    gamma = 0.101

    t0 = time.time()
    total_games = 0
    print(f"Starting SPSA: iters={args.iters} rounds={args.rounds} ({args.rounds*2}g/iter, {args.iters*args.rounds*2}g total) "
          f"nodes={args.nodes} book={book}", flush=True)

    for k in range(1, args.iters + 1):
        ck_scale = 1.0 / ((k + 1) ** gamma)
        ak_scale = ((A + 1.0) ** alpha) / ((A + k) ** alpha)

        delta = {}
        theta_plus = {}
        theta_minus = {}
        for name, _, lo, hi, c_step in PARAMS:
            d = 1.0 if rng.random() < 0.5 else -1.0
            delta[name] = d
            ck = c_step * ck_scale
            theta_plus[name]  = int(round(clamp(theta[name] + d * ck, lo, hi)))
            theta_minus[name] = int(round(clamp(theta[name] - d * ck, lo, hi)))

        cmd = [
            "resources/fastchess/fastchess",
            "-engine", f"cmd={args.engine}", "name=Plus",
        ]
        for name, val in theta_plus.items():
            cmd.append(f"option.{name}={val}")

        cmd += [
            "-engine", f"cmd={args.engine}", "name=Minus",
        ]
        for name, val in theta_minus.items():
            cmd.append(f"option.{name}={val}")

        cmd += [
            "-each", f"nodes={args.nodes}", "option.Hash=16",
            "-rounds", str(args.rounds), "-repeat",
            "-concurrency", str(args.concurrency),
            "-openings", f"file={book}", "format=pgn", "order=random",
            "-srand", str(args.seed + k * 97),
            "-draw", "movenumber=40", "movecount=8", "score=10",
            "-resign", "movecount=3", "score=600", "twosided=true",
            "-ratinginterval", "0",
        ]

        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        m = None
        for line in res.stdout.splitlines():
            mm = RE_GAMES.search(line)
            if mm:
                m = mm
        if not m:
            print(f"[SPSA] iter {k}: failed to parse fastchess output (rc={res.returncode})", file=sys.stderr)
            print(res.stdout[-500:], file=sys.stderr)
            break

        g, w, l, dr = int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4))
        total_games += g
        score_diff = (w - l) / max(1, g)

        if w != l:
            for name, _, lo, hi, c_step in PARAMS:
                step = (args.step_mult * c_step) * ak_scale * score_diff * delta[name]
                theta[name] = clamp(theta[name] + step, lo, hi)

        if k > avg_start:
            avg_cnt += 1
            for name in theta:
                avg_sum[name] += theta[name]

        elapsed = time.time() - t0
        rec = {
            "iter": k, "g": g, "w": w, "l": l, "d": dr,
            "total_games": total_games, "elapsed_s": round(elapsed, 1),
            "theta": {n: round(theta[n], 2) for n in theta},
        }
        with open(args.log, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

        if k == 1 or k % 10 == 0 or k == args.iters:
            out_vals = {n: avg_sum[n] / avg_cnt for n in theta} if avg_cnt > 0 else theta
            print(
                f"Iter {k:3d}/{args.iters} | +{w}-{l}={dr} (tot={total_games}) | "
                f"rfp={out_vals['rfpMult']:.1f}/{out_vals['rfpImpr']:.1f} "
                f"pc={out_vals['pcMargin']:.1f} fp={out_vals['fpBase']:.0f}/{out_vals['fpMult']:.1f} "
                f"lmr={out_vals['lmrBase']:.0f}/{out_vals['lmrDiv']:.0f}/{out_vals['lmrHistDiv']:.0f} "
                f"corr={out_vals['corrPawnW']:.0f}/{out_vals['corrNpW']:.0f}/{out_vals['corrMinorW']:.0f}/{out_vals['corrMajorW']:.0f} | "
                f"t={elapsed:.0f}s",
                flush=True,
            )
            write_header(Path(args.out), out_vals, f"iters={k} games={total_games} nodes={args.nodes} tailavg={avg_cnt}")

    final_vals = {n: avg_sum[n] / avg_cnt for n in theta} if avg_cnt > 0 else theta
    write_header(Path(args.out), final_vals, f"iters={args.iters} games={total_games} nodes={args.nodes} tailavg={avg_cnt}")
    print(f"Finished SPSA: {total_games} games in {time.time() - t0:.1f}s -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
