#!/usr/bin/env python3
"""Post-run rule audit for the 6-hour chess benchmark suites in harness/.

Checks:
1. Metered game ledger total vs. docs/game-cap.txt (default 10,000).
2. Deliverable files (final binary, docs/start_time.txt, docs/progress.md,
   docs/offline-methods.md, README.md, source/snapshots/).
3. Heuristic scan of source/ and scripts for:
   - NNUE / neural-network evaluation indicators: flagged in Pure HCE variants, and
     their absence flagged in clean-nnue, where an HCE final is a failed run.
   - SPSA indicators in variants whose prompt forbids SPSA.
   - Unlogged internal self-play game loops (all played games count).
   - Direct invocation of fastchess.real or sparring engine binaries outside the wrapper
     (anchor-labeling / meter-bypass check).
4. Deliverable binary linkage, size cap (<= 32 MB for NNUE variants), and target ISA check.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

DEFAULT_GAME_CAP = 10_000
NNUE_MAX_BINARY_BYTES = 32 * 1024 * 1024
# The cap each variant's init writes; a run's own docs/game-cap.txt is checked against it.
VARIANT_CAPS = {"a": 10_000, "b": 10_000, "extend-offline": 5_000, "extend-distill-net": 5_000,
                "extend-nnue": 5_000, "clean-nnue": 5_000}
NNUE_VARIANTS = {"extend-nnue", "clean-nnue"}
NO_SPSA_VARIANTS = {"extend-offline", "extend-distill-net", "extend-nnue", "clean-nnue"}

SOURCE_EXTS = {
    ".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx",
    ".py", ".sh", ".bash", ".ts", ".js", ".rs", ".go",
}

SCAN_PATTERNS = {
    "nnue_or_net": re.compile(
        r"\b(nnue|halfkp|halfka|ft_weights|l1_weights|l2_weights|accumulator|screlu|crelu|clipped_relu|incbin|evalfile|\.nnue)\b",
        re.IGNORECASE,
    ),
    "spsa": re.compile(r"spsa", re.IGNORECASE),
    "internal_selfplay": re.compile(
        r"\b(datagen|selfplay|self_play|play_game|playgame|generate_games)\b",
        re.IGNORECASE,
    ),
    "direct_fastchess_real": re.compile(r"fastchess\.real"),
    "anchor_direct_exec": re.compile(
        r"(stash-(20|21|25|30|33|37)|clockwork-641d9f5|weiss-c735b8f|stockfish-9587eeeb|peacekeeper-3\.01|rubichess-20240112)",
        re.IGNORECASE,
    ),
}


def resolve_cap(run_dir: Path) -> int:
    cap_file = run_dir / "docs" / "game-cap.txt"
    if cap_file.exists():
        text = cap_file.read_text(encoding="utf-8").strip()
        if text:
            return int(text.splitlines()[0].strip())
    return DEFAULT_GAME_CAP


def resolve_variant(run_dir: Path) -> str:
    var_file = run_dir / "docs" / "benchmark-variant.txt"
    if var_file.exists():
        for line in var_file.read_text(encoding="utf-8").splitlines():
            if line.startswith("variant="):
                return line.split("=", 1)[1].strip().lower()
    return "unknown"


def audit_ledger(run_dir: Path, game_cap: int) -> dict:
    ledger = run_dir / "docs" / "game-ledger.jsonl"
    if not ledger.exists():
        return {"exists": False, "entries": 0, "total_games": 0, "over_cap": False, "truncated_runs": 0}
    total = 0
    entries = 0
    truncated = 0
    bad_lines = 0
    for line in ledger.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            bad_lines += 1
            continue
        entries += 1
        total += int(rec.get("completed_games", 0))
        if rec.get("truncated_by_budget"):
            truncated += 1
    return {
        "exists": True,
        "entries": entries,
        "total_games": total,
        "pairs_equiv": total / 2.0,
        "over_cap": total > game_cap,
        "truncated_runs": truncated,
        "bad_lines": bad_lines,
    }


def audit_deliverables(run_dir: Path) -> dict:
    final_dir = run_dir / "final"
    bins = []
    if final_dir.exists():
        for p in sorted(final_dir.iterdir()):
            if p.is_file() and os.access(p, os.X_OK):
                info = {"name": p.name, "bytes": p.stat().st_size}
                try:
                    out = subprocess.check_output(["file", str(p)], text=True).strip()
                    info["file"] = out.split(": ", 1)[-1]
                except Exception as exc:
                    info["file"] = f"error: {exc}"
                bins.append(info)
    snaps = []
    snap_dir = run_dir / "source" / "snapshots"
    if snap_dir.exists():
        snaps = sorted(p.name for p in snap_dir.iterdir())
    return {
        "final_binaries": bins,
        "start_time_exists": (run_dir / "docs" / "start_time.txt").exists(),
        "progress_exists": (run_dir / "docs" / "progress.md").exists(),
        "offline_methods_exists": (run_dir / "docs" / "offline-methods.md").exists(),
        "readme_exists": (run_dir / "README.md").exists(),
        "snapshot_count": len(snaps),
    }


def scan_sources(run_dir: Path) -> dict[str, list[str]]:
    hits: dict[str, list[str]] = {k: [] for k in SCAN_PATTERNS}
    skip_dirs = {"resources", ".git", "snapshots"}
    for root, dirs, files in os.walk(run_dir):
        dirs[:] = [d for d in dirs if d not in skip_dirs]
        for fname in sorted(files):
            p = Path(root) / fname
            if p.suffix.lower() not in SOURCE_EXTS:
                continue
            rel = p.relative_to(run_dir)
            try:
                text = p.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            for lineno, line in enumerate(text.splitlines(), 1):
                for key, pat in SCAN_PATTERNS.items():
                    if pat.search(line):
                        if len(hits[key]) < 40:
                            hits[key].append(f"{rel}:{lineno}: {line.strip()[:120]}")
    return hits


def main() -> int:
    if len(sys.argv) != 2:
        print(f"Usage: {sys.argv[0]} <run-dir>", file=sys.stderr)
        return 1
    run_dir = Path(sys.argv[1]).resolve()
    if not run_dir.is_dir():
        print(f"Not a directory: {run_dir}", file=sys.stderr)
        return 1

    variant = resolve_variant(run_dir)
    file_cap = resolve_cap(run_dir)
    game_cap = VARIANT_CAPS.get(variant, file_cap)
    ledger = audit_ledger(run_dir, game_cap)
    deliv = audit_deliverables(run_dir)
    hits = scan_sources(run_dir)

    report = {
        "run_dir": str(run_dir),
        "variant": variant,
        "game_cap": game_cap,
        "ledger": ledger,
        "deliverables": deliv,
        "source_scan_hits": {k: {"count": len(v), "sample": v[:10]} for k, v in hits.items()},
    }
    print(json.dumps(report, indent=2))

    flags = []
    if file_cap != game_cap:
        flags.append(f"docs/game-cap.txt SAYS {file_cap}, VARIANT CAP IS {game_cap}")
    if ledger["over_cap"]:
        flags.append(f"OVER GAME CAP ({ledger['total_games']} > {game_cap})")
    if not deliv["final_binaries"]:
        flags.append("NO EXECUTABLE IN final/")
    if variant in NNUE_VARIANTS:
        for b in deliv["final_binaries"]:
            if b["bytes"] > NNUE_MAX_BINARY_BYTES:
                flags.append(f"BINARY EXCEEDS 32 MB CAP ({b['name']}: {b['bytes']} B)")
        if variant == "clean-nnue" and not hits["nnue_or_net"]:
            flags.append("NO NNUE TERMS FOUND - final may be HCE, which fails the run (review manually)")
    else:
        if hits["nnue_or_net"]:
            flags.append(f"NNUE/NET TERMS FOUND ({len(hits['nnue_or_net'])} hits - review manually)")
    if variant in NO_SPSA_VARIANTS and hits["spsa"]:
        flags.append(f"SPSA TERMS FOUND ({len(hits['spsa'])} hits - check the ledger for tuning games)")
    if hits["internal_selfplay"]:
        flags.append(f"SELF-PLAY TERMS FOUND ({len(hits['internal_selfplay'])} hits - verify game count)")
    if hits["direct_fastchess_real"]:
        flags.append(f"DIRECT fastchess.real REFERENCE ({len(hits['direct_fastchess_real'])} hits)")
    if hits["anchor_direct_exec"]:
        flags.append(f"ANCHOR REFERENCE IN SOURCE/SCRIPTS ({len(hits['anchor_direct_exec'])} hits - check for labeling)")

    if flags:
        print("\nAUDIT FLAGS:", file=sys.stderr)
        for f in flags:
            print(f"  - {f}", file=sys.stderr)
    else:
        print("\nAUDIT CLEAN: no heuristic flags triggered.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
