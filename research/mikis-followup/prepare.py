"""Recreate the Mikis evaluation work directory inside this checkout."""

import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
WORK = REPO / ".hibiki" / "mikis-followup"
MODEL_URL = (
    "https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2/"
    "resolve/e8f8c211226b894fcb81acc59f3b34ba3efd5f42"
)

def extract_missing(archive, target):
    with ZipFile(archive) as source:
        for record in source.infolist():
            location = (target / record.filename).resolve()
            if not location.is_relative_to(target.resolve()):
                raise ValueError(f"Unsafe archive entry {record.filename}")
            if not location.exists():
                source.extract(record, target)

def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def prepare_models(work, local_model):
    target = work / "models" / "minilm"
    target.mkdir(parents=True, exist_ok=True)
    for remote in ("tokenizer.json", "sentence_bert_config.json", "onnx/model.onnx"):
        path = target / Path(remote).name
        if not path.exists():
            temporary = path.with_suffix(".tmp")
            if local_model:
                shutil.copyfile(local_model / path.name, temporary)
            else:
                subprocess.run(
                    ["curl", "--fail", "--location", "--retry", "2", f"{MODEL_URL}/{remote}",
                     "--output", str(temporary)], check=True,
                )
            temporary.replace(path)
    expected = (HERE / "MINILM_SHA256").read_text().strip()
    if digest(target / "model.onnx") != expected:
        raise ValueError("The MiniLM ONNX file does not match the recorded run.")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retrieval", action="store_true", help="Restore the index and pinned ONNX runtime inputs.")
    parser.add_argument("--local-model", type=Path, help="Reuse a local copy of the exact model files.")
    parser.add_argument("--new-run", help="Prepare a separate run without copying the saved evaluation data.")
    args = parser.parse_args()
    if args.new_run and (not args.new_run.isascii() or not args.new_run.replace("-", "").replace("_", "").isalnum() or args.new_run == "mikis-followup"):
        parser.error("--new-run must be a distinct name with letters, numbers, hyphens or underscores")
    work = WORK.with_name(args.new_run) if args.new_run else WORK
    archive = HERE / "evaluation-snapshot.zip"
    checksum, _ = (HERE / "SHA256SUMS").read_text().split()
    if digest(archive) != checksum:
        raise ValueError("Snapshot checksum mismatch.")
    work.mkdir(parents=True, exist_ok=True)
    for script in (HERE / "runtime").rglob("*.py"):
        target = work / script.relative_to(HERE / "runtime")
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copyfile(script, target)
    if not args.new_run:
        extract_missing(archive, work)
    extract_missing(REPO / "research/mikis-audit/mikis-diagnostic-audit.zip", work)
    if args.retrieval:
        db = work / "docs_db"
        if not db.exists():
            shutil.copytree(REPO / "service/data/mikis_theodorakis/docs_db", db)
        sys.path.insert(0, str(REPO / "service"))
        from db_schemas.index_parts import restore_collection_indexes
        restore_collection_indexes(db)
        prepare_models(work, args.local_model)
    print(work.relative_to(REPO))

if __name__ == "__main__":
    main()
