#!/usr/bin/env bash
# Host terminal B. The loopback client runs inside the existing server container.
set -euo pipefail
cd "$(dirname "$0")/.."
phase=${1:-first}
case "$phase" in first|smoke|aligned|pilot|full|profile) ;; *) echo 'Use first, smoke, aligned, pilot, full or profile' >&2; exit 2;; esac
if [[ "${2:-}" != inside ]]; then
  name=${GR_CONTAINER:-gr4-$(id -u)}
  exec docker exec "$name" bash scripts/test.sh "$phase" inside
fi
: "${GR4_SERVER_DIR:?Use the container started by scripts/start.sh}"
server=$GR4_SERVER_DIR
python3 - <<'PY'
import time, http.client
from grbench.load import LocalServer
client = LocalServer(8000, 5)
for i in range(180):
    try:
        client.check()
        break
    except (OSError, ValueError, http.client.HTTPException):
        if i % 15 == 0:
            print("Waiting for gr17 on loopback...", flush=True)
        time.sleep(5)
else:
    raise SystemExit("Server not ready. Inspect terminal A.")
PY
export TRACE="$server/trace/games.csv"
if [[ "$phase" == first || "$phase" == smoke ]]; then
  bash scripts/bench.sh smoke "$server"
  [[ "$phase" == first ]] || exit 0
  phase=pilot
elif [[ "$phase" == aligned ]]; then
  exec bash scripts/bench.sh smoke "$server" --aligned
fi
if [[ ! -f "$TRACE" ]]; then
  python3 -m grbench --scenario games --out "$server/trace"
fi
exec bash scripts/bench.sh "$phase" "$server"
