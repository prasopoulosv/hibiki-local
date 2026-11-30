"""Pack a closed Qdrant SQLite file into Git-sized parts and restore it on demand."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

PART_BYTES = 90 * 1024 * 1024
BLOCK_BYTES = 1024 * 1024


def split_index(index: Path, part_bytes: int = PART_BYTES) -> Path:
    if not 0 < part_bytes <= PART_BYTES:
        raise ValueError("Part size must be between 1 byte and 90 MiB")
    if any(Path(f"{index}{suffix}").exists() for suffix in ("-wal", "-journal")):
        raise ValueError("Close Qdrant and checkpoint the SQLite index before splitting it")
    manifest = Path(f"{index}.parts.json")
    if manifest.exists():
        raise FileExistsError(manifest)
    digest = hashlib.sha256()
    size = 0
    count = 0
    with index.open("rb") as source:
        while block := source.read(min(part_bytes, BLOCK_BYTES)):
            count += 1
            remaining = part_bytes
            with Path(f"{index}.part{count:04}").open("xb") as part:
                while block:
                    part.write(block)
                    digest.update(block)
                    size += len(block)
                    remaining -= len(block)
                    block = source.read(min(remaining, BLOCK_BYTES)) if remaining else b""
    if not count:
        raise ValueError("Cannot split an empty index")
    with manifest.open("x", encoding="utf-8") as output:
        json.dump({"size": size, "part_bytes": part_bytes, "sha256": digest.hexdigest()}, output)
        output.write("\n")
    return manifest


def restore_index(manifest: Path) -> Path:
    index = manifest.with_name(manifest.name.removesuffix(".parts.json"))
    if index.exists():
        return index
    try:
        metadata = json.loads(manifest.read_text(encoding="utf-8"))
        size, part_bytes = metadata["size"], metadata["part_bytes"]
        if type(size) is not int or size <= 0 or type(part_bytes) is not int or not 0 < part_bytes <= PART_BYTES:
            raise ValueError("Invalid index size or part size")
        digest = hashlib.sha256()
        with tempfile.NamedTemporaryFile(dir=index.parent, prefix=f".{index.name}.", delete=False) as output:
            temp = Path(output.name)
            try:
                remaining = size
                for number in range(1, (size + part_bytes - 1) // part_bytes + 1):
                    part = Path(f"{index}.part{number:04}")
                    expected = min(remaining, part_bytes)
                    with part.open("rb") as source:
                        actual = 0
                        while block := source.read(BLOCK_BYTES):
                            actual += len(block)
                            if actual > expected:
                                raise ValueError(f"Wrong size for {part.name}")
                            output.write(block)
                            digest.update(block)
                    if actual != expected:
                        raise ValueError(f"Wrong size for {part.name}")
                    remaining -= expected
                if digest.hexdigest() != metadata["sha256"]:
                    raise ValueError("Index checksum does not match")
                output.close()
                try:
                    os.link(temp, index)
                except FileExistsError:
                    pass  # Another process restored the index first.
            finally:
                output.close()
                temp.unlink()
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ValueError(f"Cannot restore index from {manifest}: {exc}") from exc
    return index


def restore_collection_indexes(database: str | Path) -> None:
    for manifest in Path(database).glob("collection/*/storage.sqlite.parts.json"):
        restore_index(manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("split", "restore"))
    parser.add_argument("file", type=Path, help="SQLite file to split or manifest to restore")
    args = parser.parse_args()
    print((split_index if args.action == "split" else restore_index)(args.file))
