#!/usr/bin/env bash
# Linux/macOS wrapper so you can type "./hibiki.sh check". Uses the same Python
# as Start Hibiki (a Mac's own python3 is 3.9, too old); falls back to python3.
here="$(dirname "$0")"
export PATH="$HOME/.local/bin:$PATH"
if command -v uv >/dev/null 2>&1; then
  exec uv run --no-project --python 3.12 "$here/hibiki.py" "$@"
fi
exec python3 "$here/hibiki.py" "$@"
