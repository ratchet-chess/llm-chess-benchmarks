#!/usr/bin/env python3
"""Audit our own engine's clock usage, depth profile, game lengths, and reliability from PGNs."""

import re
import sys
from pathlib import Path


def main() -> int:
    if len(sys.argv) < 3:
        print("Usage: pgn_clock_audit.py <pgn_path> <our_engine_name>")
        return 1
    pgn_path = Path(sys.argv[1])
    our_name = sys.argv[2]

    text = pgn_path.read_text(encoding="utf-8", errors="ignore")
    games = re.split(r'\n\n(?=\[Event )', text.strip())

    # Match comment like {+0.42/14 0.25s, tl=4.85s, n=421000, sd=21} or fastchess format
    re_comment = re.compile(r'\{([^}]*)\}')
    re_depth = re.compile(r'/(\d+)\s+([\d.]+)s')
    re_tl = re.compile(r'tl=([\d.]+)s')
    re_nodes = re.compile(r'n=(\d+)')

    w_cnt = l_cnt = d_cnt = 0
    forfeits = 0
    move_times = {}   # bucket -> list of seconds
    move_depths = {}  # bucket -> list of depths
    min_tl = 1e9
    tl_move40 = []
    tl_move60 = []
    game_plies = []

    for g in games:
        mw = re.search(r'\[White "([^"]+)"\]', g)
        mb = re.search(r'\[Black "([^"]+)"\]', g)
        mr = re.search(r'\[Result "([^"]+)"\]', g)
        mt = re.search(r'\[Termination "([^"]+)"\]', g)
        if not (mw and mb and mr):
            continue
        white, black, res = mw.group(1), mb.group(1), mr.group(1)
        if our_name == white:
            our_color = 0
        elif our_name == black:
            our_color = 1
        else:
            continue

        if res == "1-0":
            if our_color == 0: w_cnt += 1
            else: l_cnt += 1
        elif res == "0-1":
            if our_color == 1: w_cnt += 1
            else: l_cnt += 1
        elif res == "1/2-1/2":
            d_cnt += 1

        if mt and "time" in mt.group(1).lower():
            if (our_color == 0 and res == "0-1") or (our_color == 1 and res == "1-0"):
                forfeits += 1

        # Strip headers
        body = re.sub(r'^\[.*\]\s*$', '', g, flags=re.MULTILINE)
        comments = re_comment.findall(body)
        # Note: book moves may have {book}
        ply = 0
        for c in comments:
            if c.strip() == "book":
                ply += 1
                continue
            side = ply % 2
            fullmove = (ply // 2) + 1
            ply += 1
            if side != our_color:
                continue
            md = re_depth.search(c)
            mtl = re_tl.search(c)
            if md:
                dp = int(md.group(1))
                tm = float(md.group(2))
                b = min(6, (fullmove - 1) // 10)
                move_times.setdefault(b, []).append(tm)
                move_depths.setdefault(b, []).append(dp)
            if mtl:
                tl = float(mtl.group(1))
                if tl < min_tl:
                    min_tl = tl
                if fullmove == 40:
                    tl_move40.append(tl)
                elif fullmove == 60:
                    tl_move60.append(tl)
        game_plies.append(ply)

    tot = w_cnt + l_cnt + d_cnt
    print(f"=== Clock & Depth Audit for {our_name} in {pgn_path.name} ({tot} games: {w_cnt}W-{l_cnt}L-{d_cnt}D, forfeits={forfeits}) ===")
    if game_plies:
        print(f"  Avg game length: {sum(game_plies)/len(game_plies)/2:.1f} moves | Min timeleft observed: {min_tl:.3f}s")
    if tl_move40:
        print(f"  Avg timeleft at move 40: {sum(tl_move40)/len(tl_move40):.2f}s (N={len(tl_move40)})")
    if tl_move60:
        print(f"  Avg timeleft at move 60: {sum(tl_move60)/len(tl_move60):.2f}s (N={len(tl_move60)})")
    print("  Move-range   Count   AvgTime(ms)   AvgDepth")
    for b in sorted(move_times.keys()):
        ts = move_times[b]
        ds = move_depths[b]
        lo, hi = b * 10 + 1, (b + 1) * 10
        lbl = f"{lo:2d}-{hi:2d}" if b < 6 else "61+  "
        print(f"    {lbl}     {len(ts):5d}      {1000.0*sum(ts)/len(ts):7.1f}       {sum(ds)/len(ds):5.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
