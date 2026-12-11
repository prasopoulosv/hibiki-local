"""Pack a completed Greek MiniLM answer file with the local NVFP4 judge."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
RESULTS_SHA256 = "c2e6ae4e58fd00c87870c6421a9fd919349438d5cb0203d4b9769ccb8c67773d"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("zip", type=Path)
    args = parser.parse_args()
    results = args.results.read_bytes()
    if hashlib.sha256(results).hexdigest() != RESULTS_SHA256:
        parser.error("Expected the frozen 70-question Luna/MiniLM results.json")
    files = {"results.json": results}
    for name in ("run_qwen.py", "METHODS.md", "README.md", "requirements.txt"):
        files[name] = (HERE / name).read_bytes()
    for path in ["LICENSE", "service/core/speakers.py", *[
        "service/eval/" + name for name in ("__init__.py", "judge_absolute.py", "judge_results.py",
        "attribution.py", "persona_grading.py", "ollama_judge.py", "path_utils.py",
        "judge_prompt.md", "judge_prompt_absolute.md", "judge_rubric.md", "judge_rubric_absolute.md")
    ]]:
        files[path] = (REPO / path).read_bytes()
    files["service/core/__init__.py"] = b""
    files["checksums.json"] = json.dumps({k: hashlib.sha256(v).hexdigest() for k,v in files.items()}, indent=2).encode()
    with tempfile.NamedTemporaryFile(dir=args.zip.parent, delete=False) as tmp:
        staged = Path(tmp.name)
    try:
        with ZipFile(staged, "w", ZIP_DEFLATED) as archive:
            for name, data in files.items():
                archive.writestr(name, data)
        staged.replace(args.zip)
    finally:
        staged.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
