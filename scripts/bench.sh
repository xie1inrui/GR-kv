#!/usr/bin/env bash
# Invoke from another terminal in the SAME container as scripts/gr.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
phase=${1:-help}
case "$phase" in
  prepare)
    python3 scripts/assets.py games
    python3 -m grbench --scenario games --out "${2:-runs/trace}"
    exit 0 ;;
  smoke|pilot|full|profile) ;;
  *) echo 'Usage: bash scripts/bench.sh prepare [NEW_TRACE_DIR] | smoke|pilot|full|profile SERVER_DIR [--aligned]'; exit 2 ;;
esac
: "${2:?Pass the running server directory}"
server=$2
shift 2
[[ -f "$server/server-settings.txt" ]] || { echo 'Check the server directory.' >&2; exit 1; }
if [[ "$phase" == profile && $(tail -n 1 "$server/server-settings.txt") != profile ]]; then
  echo 'This short run needs a profile-mode server.' >&2
  exit 1
fi
if [[ "$phase" == full && $(tail -n 1 "$server/server-settings.txt") == profile ]]; then
  echo 'Use a plain or observe server for the long run.' >&2
  exit 1
fi
out="$server/$phase-$(date -u +%Y%m%dT%H%M%SZ)-$$"
echo "Client results: $out"
python3 -m grbench.load "$phase" --server-dir "$server" --out "$out" \
  --trace "${TRACE:-runs/trace/games.csv}" --port "${PORT:-8000}" "$@"
python3 -m grbench.bundle "$out"
