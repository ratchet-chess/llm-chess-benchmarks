#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 ]]; then
    echo "Usage: $0 <snapshot_name> <note>" >&2
    exit 1
fi

NAME="$1"
shift
NOTE="$*"

if [[ "$NAME" == "hour06_final" || "$NAME" == "ext_hour06_final" ]]; then
    echo "Refusing to overwrite frozen $NAME snapshot!" >&2
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
SNAP_DIR="$ROOT_DIR/source/snapshots/$NAME"

mkdir -p "$SNAP_DIR"
cp "$ROOT_DIR"/source/*.h "$ROOT_DIR"/source/*.cpp "$ROOT_DIR/source/build.sh" "$SNAP_DIR/"
if [[ -f "$ROOT_DIR/source/nnue_weights.bin" ]]; then
    cp "$ROOT_DIR/source/nnue_weights.bin" "$SNAP_DIR/"
fi
cp "$ROOT_DIR/final/Gemini4hce6hr-nnue" "$SNAP_DIR/Gemini4hce6hr-nnue"
printf "Timestamp UTC: %s\nSnapshot: %s\nNote: %s\n" "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$NAME" "$NOTE" > "$SNAP_DIR/NOTE.txt"
echo "Saved snapshot: $SNAP_DIR"
