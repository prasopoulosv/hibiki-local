"""Builds the download: a ZIP of this repo plus the pre-built chat page.

    python tools/build_release.py OUT.zip [--version 1.1.0]

The ZIP holds one folder, Hibiki-<version>/, so unzipping makes one folder.
It has every tracked file except .github/, plus client/dist/ (build it first:
cd client && npm ci && npm run build). Launchers keep their executable bit
so a Mac can double-click them. Standard library only.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
EXECUTABLE = {"Start Hibiki.command", "hibiki.sh", "hibiki.py", "tools/hooks/pre-push"}
LEFT_OUT = (".github/",)


def tracked_files(repo: Path) -> list[str]:
    result = subprocess.run(["git", "ls-files", "-z"], cwd=repo, capture_output=True, check=True)
    names = [n for n in result.stdout.decode("utf-8").split("\0") if n]
    return [n for n in names if not n.startswith(LEFT_OUT) and (repo / n).is_file()]


def version_of(repo: Path) -> str:
    result = subprocess.run(["git", "describe", "--tags", "--always"], cwd=repo, capture_output=True, text=True)
    return result.stdout.strip().lstrip("v") or "dev"


def build(repo: Path, out: Path, version: str) -> int:
    dist = repo / "client" / "dist"
    if not (dist / "index.html").is_file():
        raise SystemExit("client/dist is missing. Build it first: cd client && npm ci && npm run build")
    names = tracked_files(repo) + sorted(p.relative_to(repo).as_posix() for p in dist.rglob("*") if p.is_file())
    top = f"Hibiki-{version}"
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        for name in names:
            info = zipfile.ZipInfo.from_file(repo / name, f"{top}/{name}")
            info.create_system = 3  # Unix, so unzip and the Finder honour the mode bits.
            info.external_attr = (0o100000 | (0o755 if name in EXECUTABLE else 0o644)) << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(info, (repo / name).read_bytes())
    return len(names)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("--version", default=None)
    args = parser.parse_args()
    count = build(REPO, args.out, args.version or version_of(REPO))
    print(f"Wrote {args.out} ({count} files)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
