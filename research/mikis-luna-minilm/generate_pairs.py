"""Generate the MiniLM active/bare pairs for the frozen December fixed-controls run."""
import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "service")]
from core.persona_prompt_renderer import render_style_guidance
from models.schemas import StyleGuidance
import run_mikis_paper as paper


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("findings", "bundle", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if paper.digest(args.findings.read_bytes()) != "71351b782f3c8d217d3091cc0b98f1b6d16554368a0a84cd60c81f9a3da19449":
        parser.error("This fixed-controls run requires the frozen no-passing-phrase findings")
    rows, docs, ranks, templates, voice, manifest = paper.load_inputs(args.bundle, "dense")
    block = render_style_guidance("Μίκης Θεοδωράκης", StyleGuidance()) + "\n\n"
    templates["active"] = templates["baseline"].replace("<BEHAVIORAL_GUIDELINES>", block + "<BEHAVIORAL_GUIDELINES>")
    manifest.update(style_block_sha256=paper.digest(block.encode()), findings_sha256=paper.digest(args.findings.read_bytes()),
                    notes="New Luna / MiniLM initialization. Fred always-on controls only. Shared evidence for both conditions.")
    args.out.mkdir(parents=True, exist_ok=True)
    with paper.run_lock(args.out / ".paper-run.lock"):
        data = paper.generate(args.out, paper.api_key(os.environ), (rows, docs, ranks, templates, voice, manifest))
        paper.save(args.out / "greek-voice.json", paper.greek_voice_report(data, voice))


if __name__ == "__main__":
    main()
