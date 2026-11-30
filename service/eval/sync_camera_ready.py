#!/usr/bin/env python3
"""Sync canonical evaluation TeX into the local CameraReady manuscript."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent


def replace_once(text: str, pattern: str, replacement: str, label: str) -> str:
    updated, count = re.subn(
        pattern, lambda _match: replacement, text, count=1, flags=re.DOTALL
    )
    if count != 1:
        raise ValueError(f"Could not identify exactly one {label} block")
    return updated


def replace_or_verify(
    text: str, marker: str, pattern: str, replacement: str, label: str
) -> str:
    marker_count = text.count(marker)
    if marker_count == 1:
        return text
    if marker_count > 1:
        raise ValueError(f"Found multiple {label} input markers")
    return replace_once(text, pattern, replacement, label)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("camera_tex", type=Path)
    args = parser.parse_args()

    camera_path = args.camera_tex.resolve()
    camera_dir = camera_path.parent
    section_name = "hibiki_evaluation.tex"
    supplement_name = "hibiki_evaluation_supplement.tex"
    section = (EVAL_DIR / "paper_evaluation_section.tex").read_text(encoding="utf-8")
    supplement = (EVAL_DIR / "paper_evaluation_supplement.tex").read_text(encoding="utf-8")
    (camera_dir / section_name).write_text(section, encoding="utf-8")
    (camera_dir / supplement_name).write_text(supplement, encoding="utf-8")

    manuscript = camera_path.read_text(encoding="utf-8")
    manuscript = replace_or_verify(
        manuscript,
        "\\input{hibiki_evaluation.tex}",
        r"\\section\{\\rev\{Evaluation\}\}.*?(?=\\section\{Ethics and Representation\})",
        "{\\color{red}\\input{hibiki_evaluation.tex}}\n\n",
        "evaluation",
    )
    manuscript = replace_or_verify(
        manuscript,
        "\\input{hibiki_evaluation_supplement.tex}",
        r"\\appendix\s+\\section\{\\rev\{Supplementary Evaluation Detail\}\}.*?(?=% Mark references added with the evaluation revision in red\.)",
        "\\appendix\n{\\color{red}\\input{hibiki_evaluation_supplement.tex}}\n\n",
        "evaluation appendix",
    )
    camera_path.write_text(manuscript, encoding="utf-8")


if __name__ == "__main__":
    main()
