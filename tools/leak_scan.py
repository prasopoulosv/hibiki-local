"""Refuses secrets, a withdrawn persona's material, personal paths, .env files and huge files.

    python tools/leak_scan.py                    scan what `git add -A` would commit
    python tools/leak_scan.py PATH               scan PATH instead of this repo
    python tools/leak_scan.py --history          scan every file in every commit of HEAD
    python tools/leak_scan.py --history A..B     scan every file in the commits A..B

In a git checkout the default scan covers tracked files plus untracked ones that
aren't ignored; elsewhere it walks every file. Each file is checked by name, by
content (bytes, UTF-16, and inside zip/gzip/PDF streams), and against the hashes
of files known to be the withdrawn persona's. Exits 1 and lists every finding,
0 when clean. Standard library only.

An exception goes in tools/leak_scan_allow.txt as "path rule", with a comment
saying why. tools/hooks/pre-push runs --history on what you push.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import re
import subprocess
import sys
import zipfile
import zlib
from dataclasses import dataclass
from pathlib import Path

MAX_BYTES = 10 * 1024 * 1024
# Most bytes taken out of one compressed member or stream, so a zip bomb can't hang the scan.
MAX_INNER = 50 * 1024 * 1024
SKIP_DIRS = {".git", ".venv", "node_modules", "__pycache__"}
ALLOW_FILE = Path(__file__).with_name("leak_scan_allow.txt")
WITHDRAWN_FILE = Path(__file__).with_name("withdrawn_blobs.txt")

# withdrawn-persona: the first persona's family withdrew consent, so their name
# must not appear anywhere. Every name pattern is split so this file doesn't
# match itself.
_NAMES = ["sab" + "uro", "mas" + "ada"]
NAME = re.compile(rb"sab(?:u|\xc5\xab)r(?:o|\xc5\x8d)|mas" rb"ada", re.IGNORECASE)


def _utf16(*texts: str) -> re.Pattern[bytes]:
    parts = [re.escape(t.encode(enc)) for t in texts for enc in ("utf-16-le", "utf-16-be")]
    return re.compile(b"|".join(parts), re.IGNORECASE)


# Matched against raw bytes and against what's inside compressed containers.
PATTERNS: list[tuple[str, re.Pattern[bytes]]] = [
    ("api-key", re.compile(rb"sk-(?:proj-)?[A-Za-z0-9_-]{20,}")),
    ("api-key", re.compile(rb"hf_[A-Za-z0-9]{30,}")),
    ("api-key", re.compile(rb"gh[pousr]_[A-Za-z0-9]{36,}")),
    ("api-key", re.compile(rb"github_pat_[A-Za-z0-9_]{22,}")),
    ("api-key", re.compile(rb"AKIA[0-9A-Z]{16}")),
    ("api-key", re.compile(rb"AIza[0-9A-Za-z_-]{35}")),
    # Authorization keys include a dot after AQ; AQ alone also occurs in
    # ordinary base64 data such as images, certificates and package hashes.
    ("api-key", re.compile(rb"\bAQ\.[0-9A-Za-z_.=-]{30,}")),
    ("api-key", re.compile(rb"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("withdrawn-persona", NAME),
    ("withdrawn-persona", _utf16(*_NAMES)),
    ("home-path", re.compile(rb"/home/[A-Za-z0-9_.-]+")),
    ("home-path", re.compile(rb"/Users/[A-Za-z0-9_.-]+/")),
    ("home-path", re.compile(rb"[A-Za-z]:[\\/]{1,2}Users[\\/]{1,2}", re.IGNORECASE)),
    ("home-path", re.compile(rb"/mnt/[a-z]/Users/", re.IGNORECASE)),
    ("home-path", _utf16("/home/", ":\\Users\\", ":/Users/")),
]


@dataclass(frozen=True)
class Finding:
    path: str
    rule: str
    detail: str

    def __str__(self) -> str:
        return f"{self.path}: {self.rule} ({self.detail})"


# --- What to scan ------------------------------------------------------------


def candidate_files(root: Path) -> list[Path]:
    try:
        out = subprocess.run(
            ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
            cwd=root, capture_output=True, check=True,
        ).stdout
        return sorted({root / name for name in out.decode("utf-8").split("\0") if name})
    except (OSError, subprocess.CalledProcessError):
        return sorted(
            path for path in root.rglob("*")
            if path.is_file() and not SKIP_DIRS.intersection(path.relative_to(root).parts)
        )


def history_blobs(root: Path, revisions: list[str]):
    """Yields (path, bytes) for every file in every commit of `revisions`."""
    listing = subprocess.run(
        ["git", "rev-list", "--objects", *revisions], cwd=root, capture_output=True, check=True
    ).stdout.decode("utf-8", "replace")
    named = [line.split(" ", 1) for line in listing.splitlines() if " " in line]
    if not named:
        return
    batch = subprocess.run(
        ["git", "cat-file", "--batch"], cwd=root, check=True, capture_output=True,
        input="".join(f"{sha}\n" for sha, _ in named).encode(),
    ).stdout
    position = 0
    for _, path in named:
        end = batch.index(b"\n", position)
        _, kind, size = batch[position:end].decode().split()
        start = end + 1
        data = batch[start:start + int(size)]
        position = start + int(size) + 1
        if kind == "blob":
            yield path, data


# --- Checks --------------------------------------------------------------------


def is_env_file(name: str) -> bool:
    if name == ".env.example":
        return False
    return name == ".env" or name.startswith(".env.") or name.endswith(".env")


def blob_sha(data: bytes) -> str:
    """The id git gives this content, so a file is recognized whatever it's called."""
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def payloads(data: bytes) -> list[bytes]:
    """The bytes, plus what's inside a zip (docx, xlsx…), gzip, or PDF's compressed streams."""
    found = [data]
    if data[:4] == b"PK\x03\x04":
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as archive:
                found += [archive.read(i) for i in archive.infolist() if i.file_size <= MAX_INNER]
        except (zipfile.BadZipFile, RuntimeError, NotImplementedError, OSError, EOFError):
            pass  # encrypted or damaged: the raw bytes were still scanned
    elif data[:2] == b"\x1f\x8b":
        found += _inflate(data, zlib.MAX_WBITS | 16)
    elif data[:5] == b"%PDF-":
        for stream in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", data, re.DOTALL):
            found += _inflate(stream.group(1), zlib.MAX_WBITS)
    return found


def _inflate(data: bytes, wbits: int) -> list[bytes]:
    try:
        return [zlib.decompressobj(wbits).decompress(data, MAX_INNER)]
    except zlib.error:
        return []


def redact(rule: str, matched: bytes) -> str:
    text = matched.decode("utf-8", "replace").replace("\0", "")
    return text[:6] + "…" if rule == "api-key" else text[:40]


def check(rel: str, data: bytes, withdrawn: set[str]) -> list[Finding]:
    found: dict[str, str] = {}  # one finding per rule per file

    def add(rule: str, detail: str) -> None:
        found.setdefault(rule, detail)

    if is_env_file(rel.rsplit("/", 1)[-1]):
        add("env-file", "environment files hold secrets")
    if NAME.search(rel.encode("utf-8")):
        add("withdrawn-persona", "in the file path")
    if len(data) > MAX_BYTES:
        add("large-file", f"{len(data) / 1048576:.1f} MB, limit is 10 MB")
    if blob_sha(data) in withdrawn:
        add("withdrawn-persona", "a known withdrawn file")
    for payload in payloads(data):
        for rule, pattern in PATTERNS:
            if rule not in found and (match := pattern.search(payload)):
                add(rule, redact(rule, match.group()))
    return [Finding(rel, rule, detail) for rule, detail in found.items()]


# --- Lists ---------------------------------------------------------------------


def load_allowed(path: Path = ALLOW_FILE) -> set[tuple[str, str]]:
    if not path.exists():
        return set()
    allowed = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            file, rule = line.rsplit(None, 1)
            allowed.add((file.strip(), rule))
    return allowed


def load_withdrawn(path: Path = WITHDRAWN_FILE) -> set[str]:
    if not path.exists():
        return set()
    lines = (line.split("#", 1)[0].strip() for line in path.read_text(encoding="utf-8").splitlines())
    return {line for line in lines if line}


# --- Scans -----------------------------------------------------------------------


def scan(root: Path, allowed: set[tuple[str, str]] | None = None,
         withdrawn: set[str] | None = None) -> list[Finding]:
    root = root.resolve()
    allowed = load_allowed() if allowed is None else allowed
    withdrawn = load_withdrawn() if withdrawn is None else withdrawn
    findings = []
    for path in candidate_files(root):
        if not path.is_file():
            continue  # deleted but still in the index
        rel = path.relative_to(root).as_posix()
        findings += [f for f in check(rel, path.read_bytes(), withdrawn) if (f.path, f.rule) not in allowed]
    return findings


def scan_history(root: Path, revisions: list[str], allowed: set[tuple[str, str]] | None = None,
                 withdrawn: set[str] | None = None) -> list[Finding]:
    allowed = load_allowed() if allowed is None else allowed
    withdrawn = load_withdrawn() if withdrawn is None else withdrawn
    findings = []
    for rel, data in history_blobs(root.resolve(), revisions):
        findings += [f for f in check(rel, data, withdrawn) if (f.path, f.rule) not in allowed]
    return findings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Refuse secrets and withdrawn material before they're pushed.")
    parser.add_argument("--history", nargs="?", const="HEAD", metavar="RANGE",
                        help="scan every file in every commit of RANGE (default: HEAD)")
    parser.add_argument("root", nargs="?", default=str(Path(__file__).resolve().parent.parent))
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    root = Path(args.root)
    findings = scan_history(root, [args.history]) if args.history else scan(root)
    for finding in findings:
        print(finding)
    if findings:
        print(f"\n{len(findings)} finding(s). Remove each one, or add 'path rule' to "
              "tools/leak_scan_allow.txt with a comment saying why.")
        return 1
    print("Leak scan clean.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
