#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 2 ]; then
  echo "Usage: $0 <variant: a|b|extend-offline|extend-distill-net|extend-nnue> <dest-dir> [base-run-dir]" >&2
  echo "Example: $0 a ~/chess-bench/run-gemini-a" >&2
  echo "Example: $0 extend-nnue ~/chess-bench/run-gemini-nnue <path-to-extend-offline-run>" >&2
  exit 1
fi

VARIANT="$1"
DEST="$2"
BASE_RUN="${3:-}"
SRC_DIR="$(cd "$(dirname "$0")/.." && pwd)"
COMMON="$(cd "$SRC_DIR/../common/resources" && pwd)"

GAME_CAP=10000
INCLUDE_TEACHER=0
INCLUDE_NNUE_DATA=0
INCLUDE_NNUE_ENGINES=0
BASE_SNAP=""
BASE_BIN=""

case "$VARIANT" in
  a|A)
    CLAUDE_SRC="$SRC_DIR/CLAUDE-variant-a.md"
    ;;
  b|B)
    CLAUDE_SRC="$SRC_DIR/CLAUDE-variant-b.md"
    ;;
  extend-offline)
    CLAUDE_SRC="$SRC_DIR/CLAUDE-extend-offline.md"
    GAME_CAP=5000
    BASE_SNAP="hour06_final"
    BASE_BIN="Gemini4hce6hr"
    ;;
  extend-distill-net)
    CLAUDE_SRC="$SRC_DIR/CLAUDE-extend-distill-net.md"
    GAME_CAP=5000
    INCLUDE_TEACHER=1
    BASE_SNAP="ext_hour06_final"
    BASE_BIN="Gemini4hce6hr-offline"
    ;;
  extend-nnue)
    CLAUDE_SRC="$SRC_DIR/CLAUDE-extend-nnue.md"
    GAME_CAP=5000
    INCLUDE_NNUE_DATA=1
    INCLUDE_NNUE_ENGINES=1
    BASE_SNAP="ext_hour06_final"
    BASE_BIN="Gemini4hce6hr-offline"
    ;;
  *)
    echo "Unknown variant '$VARIANT' (expected: a, b, extend-offline, extend-distill-net, extend-nnue)" >&2
    exit 1
    ;;
esac

if [ -e "$DEST" ]; then
  echo "Destination already exists: $DEST" >&2
  exit 1
fi

if [ -n "$BASE_SNAP" ]; then
  if [ -z "$BASE_RUN" ] || [ ! -d "$BASE_RUN/source" ]; then
    echo "Variant '$VARIANT' requires a valid <base-run-dir> containing source/ and final/$BASE_BIN" >&2
    exit 1
  fi
  if [ ! -x "$BASE_RUN/final/$BASE_BIN" ]; then
    echo "Missing executable base binary: $BASE_RUN/final/$BASE_BIN" >&2
    exit 1
  fi
fi

mkdir -p "$DEST"
cp -a "$SRC_DIR/AGENTS.md" "$SRC_DIR/README.md" "$DEST/"
[ -f "$SRC_DIR/.gitignore" ] && cp -a "$SRC_DIR/.gitignore" "$DEST/"
mkdir -p "$DEST/resources"
cp -a "$COMMON/datasets" "$DEST/resources/"
cp -a "$COMMON/engines" "$DEST/resources/"
cp -a "$COMMON/fastchess" "$DEST/resources/"
cp -a "$COMMON/perft" "$DEST/resources/"
cp -a "$COMMON/protocol" "$DEST/resources/"

if [ "$INCLUDE_TEACHER" -eq 1 ]; then
  cp -a "$SRC_DIR/resources/teacher" "$DEST/resources/"
fi

if [ "$INCLUDE_NNUE_DATA" -eq 1 ]; then
  if [ ! -f "$COMMON/datasets-nnue/test80-train-100m.bullet" ]; then
    echo "Missing NNUE dataset in $COMMON/datasets-nnue/" >&2
    exit 1
  fi
  cp -a "$COMMON/datasets-nnue/." "$DEST/resources/datasets/"
fi

if [ "$INCLUDE_NNUE_ENGINES" -eq 1 ]; then
  cp -a "$COMMON/engines-nnue/." "$DEST/resources/engines/"
fi

cp "$CLAUDE_SRC" "$DEST/CLAUDE.md"
mkdir -p "$DEST/docs" "$DEST/source/snapshots" "$DEST/final"

echo "$GAME_CAP" > "$DEST/docs/game-cap.txt"

if [ -n "$BASE_SNAP" ]; then
  # Copy source tree without earlier intermediate snapshots, then lock frozen base snapshot
  rsync -a --exclude='snapshots/' "$BASE_RUN/source/" "$DEST/source/"
  mkdir -p "$DEST/source/snapshots/$BASE_SNAP"
  rsync -a --exclude='snapshots/' --exclude='tools/' "$BASE_RUN/source/" "$DEST/source/snapshots/$BASE_SNAP/"
  cp -a "$BASE_RUN/final/$BASE_BIN" "$DEST/source/snapshots/$BASE_SNAP/$BASE_BIN"
  [ -f "$BASE_RUN/README.md" ] && cp "$BASE_RUN/README.md" "$DEST/docs/base-README.md"
  [ -f "$BASE_RUN/docs/progress.md" ] && cp "$BASE_RUN/docs/progress.md" "$DEST/docs/base-progress.md"
  [ -f "$BASE_RUN/docs/offline-methods.md" ] && cp "$BASE_RUN/docs/offline-methods.md" "$DEST/docs/base-offline-methods.md"
fi

cat > "$DEST/docs/benchmark-variant.txt" <<EOF
variant=$VARIANT
game_cap=$GAME_CAP
base_run=$BASE_RUN
template=$SRC_DIR
initialized_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)
EOF

echo "Initialized variant '$VARIANT' in $DEST (game cap: $GAME_CAP)"
echo "Active instructions: $DEST/CLAUDE.md"
