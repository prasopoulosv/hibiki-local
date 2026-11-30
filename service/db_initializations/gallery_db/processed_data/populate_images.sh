#!/bin/bash
set -u

# Run from the directory containing this launcher, regardless of where it was opened from.
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR" || exit 1

echo "Image populator"
echo "Directory: $SCRIPT_DIR"
echo

if ! command -v uv >/dev/null 2>&1; then
    echo "ERROR: uv is not installed or not on PATH."
    echo "Nothing was installed and your project environment was not modified."
    exit 1
fi

if [ ! -f "images.json" ]; then
    echo 'ERROR: images.json was not found in this directory.'
    echo 'Rename "images (1).json" to "images.json" and try again.'
    exit 1
fi

echo "Using an isolated uv environment."
echo "The project venv, pyproject.toml, lockfiles, and installed packages will not be modified."
echo

uv run \
    --isolated \
    --no-project \
    --with requests \
    --with beautifulsoup4 \
    "$SCRIPT_DIR/download_images.py"

STATUS=$?

echo
if [ "$STATUS" -eq 0 ]; then
    echo "Done. Images are in:"
    echo "$SCRIPT_DIR/images"
elif [ "$STATUS" -eq 2 ]; then
    echo "Finished with one or more download failures."
    echo "See image_download_failures.json for details."
else
    echo "Downloader stopped with exit code $STATUS."
fi

exit "$STATUS"
