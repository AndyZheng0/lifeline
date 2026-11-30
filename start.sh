#!/usr/bin/env bash
# macOS / Linux / WSL convenience entry point; forwards options to start.py.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ -x "$ROOT/.venv/bin/python" ]]; then
  exec "$ROOT/.venv/bin/python" "$ROOT/start.py" "$@"
fi
exec python3 "$ROOT/start.py" "$@"
