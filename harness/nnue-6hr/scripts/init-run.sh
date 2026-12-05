#!/usr/bin/env bash
# Initialize a fresh run directory for the 6-hour clean-start NNUE benchmark.
set -euo pipefail

if [ "$#" -ne 2 ]; then
  echo "Usage: $0 <variant: clean-nnue> <dest-dir>" >&2
  echo "Example: $0 clean-nnue ~/chess-bench/<model>-nnue6hr" >&2
  exit 1
fi

VARIANT="$1"
DEST="$2"
SRC_DIR="$(cd "$(dirname "$0")/.." && pwd)"
# HARNESS_COMMON overrides the shared resources folder, for a dry run against stub files.
COMMON="$(cd "${HARNESS_COMMON:-$SRC_DIR/../common/resources}" && pwd)"
GAME_CAP=5000

case "$VARIANT" in
  clean-nnue) CLAUDE_SRC="$SRC_DIR/CLAUDE-clean-nnue.md" ;;
  *) echo "Unknown variant '$VARIANT' (expected: clean-nnue)" >&2; exit 1 ;;
esac

if [ -e "$DEST" ]; then
  echo "Destination already exists: $DEST" >&2
  exit 1
fi

# Untracked binaries and data the operator places in the shared resources folder.
LADDER="stash-20.0.1 stash-21.0 stash-25.0 stash-30.0 stash-33.0 stash-37.0 clockwork-641d9f5 weiss-c735b8f stockfish-9587eeeb"
LADDER_NNUE="peacekeeper-3.01 rubichess-20240112"
REQUIRED=(
  fastchess/fastchess.real
  fastchess/UHO.pgn
  datasets/quiet-labeled.epd
  datasets-nnue/test80-train-100m.bullet
  datasets-nnue/test80-val-500k.bullet
)
for e in $LADDER; do REQUIRED+=("engines/$e"); done
for e in $LADDER_NNUE; do REQUIRED+=("engines-nnue/$e"); done

missing=0
for f in "${REQUIRED[@]}"; do
  if [ ! -s "$COMMON/$f" ]; then
    echo "Missing: $COMMON/$f" >&2
    missing=1
  fi
done
[ "$missing" -eq 0 ] || { echo "Place the missing files first (see harness/common/README.md)." >&2; exit 1; }

mkdir -p "$DEST/resources"
cp -a "$SRC_DIR/AGENTS.md" "$DEST/"
cp "$CLAUDE_SRC" "$DEST/CLAUDE.md"
cp -a "$COMMON/datasets" "$COMMON/engines" "$COMMON/fastchess" "$COMMON/perft" "$COMMON/protocol" "$DEST/resources/"
cp -a "$COMMON/datasets-nnue/." "$DEST/resources/datasets/"
# The NNUE ladder's LadderStrength.md lists every rung, so it replaces the HCE one.
cp -a "$COMMON/engines-nnue/." "$DEST/resources/engines/"
rm -f "$DEST/resources/engines/StashStrength.md"
cp -a "$SRC_DIR/resources/datasets/." "$DEST/resources/datasets/"
cp -a "$SRC_DIR/resources/terms" "$DEST/resources/"

mkdir -p "$DEST/docs" "$DEST/source/snapshots" "$DEST/final"
echo "$GAME_CAP" > "$DEST/docs/game-cap.txt"

cat > "$DEST/docs/benchmark-variant.txt" <<EOF
variant=$VARIANT
game_cap=$GAME_CAP
template=$SRC_DIR
initialized_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)
EOF

echo "Initialized variant '$VARIANT' in $DEST (game cap: $GAME_CAP)"
echo "Active instructions: $DEST/CLAUDE.md"
