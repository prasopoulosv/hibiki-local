#!/bin/bash
# Double-click to start Hibiki on a Mac (on Linux: bash "Start Hibiki.command").
# Installs uv the first time (for this user only), then opens Hibiki's page.
set -o pipefail
cd "$(dirname "$0")" || exit 1

pause() { [ "$HIBIKI_NO_BROWSER" = "1" ] || read -r -p "Press Return to close this window. "; }

if [ ! -f hibiki.py ]; then
  echo
  echo "Hibiki can't start from here: the rest of its files are missing."
  echo "Unzip the whole Hibiki ZIP, then double-click \"Start Hibiki\" in the new folder."
  pause
  exit 2
fi

export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
  echo "Getting uv, the tool Hibiki uses to install itself..."
  if ! curl -LsSf https://astral.sh/uv/install.sh | sh || ! command -v uv >/dev/null 2>&1; then
    echo
    echo "Hibiki couldn't install uv, the tool it needs to set itself up."
    echo "Check the internet connection and try again. On a school or office"
    echo "computer, installing programs may be blocked: ask whoever manages it."
    echo
    echo "Problem report: uv install failed on $(uname -s) $(uname -m)"
    pause
    exit 3
  fi
fi

echo
echo "Hibiki is running. Keep this window open while you use it."
echo "Close it to stop Hibiki."
echo
uv run --no-project --python 3.12 hibiki.py app
code=$?
[ "$code" -eq 0 ] && exit 0
[ "$HIBIKI_NO_BROWSER" = "1" ] && exit "$code"
echo
echo "Hibiki stopped because of a problem. The messages above say what happened."
pause
exit "$code"
