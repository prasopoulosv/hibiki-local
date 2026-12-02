#!/usr/bin/env python3
"""Hibiki entry point. Works the same on Windows and Linux.

    python hibiki.py           start both dashboards or open guided setup if needed
    python hibiki.py go        open guided setup in the browser
    python hibiki.py check     what's missing, and how to fix it
    python hibiki.py setup     install dependencies, download models
    python hibiki.py run       start with the terminal dashboard only
    python hibiki.py run --dashboard  start both dashboards explicitly
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

if sys.version_info < (3, 10):
    sys.exit(f"Python 3.10 or newer is required (this is {sys.version.split()[0]}).")

from hibiki.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
