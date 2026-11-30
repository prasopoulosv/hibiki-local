#!/bin/bash
# Compatibility entry point: use the same explicit per-persona model choices
# as the setup wizard, never an unconditional IndexTTS installation.
set -e
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR/.."
exec uv run --no-project --python 3.12 hibiki.py models
