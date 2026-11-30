"""Tests for writing the persona prompt's style block from findings (no API)."""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from core.persona_generator import generate_persona_prompt
from core.persona_prompt_renderer import CERTAINTY_LIMIT
from core.style_writer import StyleWriterError
from models.schemas import PersonaMeta

CHUNKS = [
    {"source": "s1", "tokens": 100, "text": "IT: What was it like? FH: I don't remember exactly where I was. "
                                             "Well, I think it was hard for all of us back then."},
    {"source": "s2", "tokens": 100, "text": "IT: And after? FH: I don't think it was ever easy for us back then. "
                                             "We went back to Fresno in the fall of that year."},
]
FINDINGS = {
    "schema_version": 2,
    "findings": [
        {"id": "f_59_contractions", "kind": "register", "category": "wording", "label": "contractions",
         "direction": "more", "persona_forms": ["don't"], "reference_forms": [], "persona_rate": 17.5,
         "reference_rate": 2.1, "unit": "per 1k tokens", "effect": 0.78, "effect_measure": "rank_biserial", "q": 1e-12},
        {"id": "phrase:i think", "kind": "phrase", "category": "certainty", "label": '"I think"',
         "direction": "more", "persona_forms": ["I think"], "reference_forms": [], "persona_rate": 4.7,
         "reference_rate": 0.4, "unit": "per 1k words", "effect": 3.7, "effect_measure": "log_ratio", "q": 1e-9},
    ],
    "contrast_phrases": [{"phrase": "did not", "reference_rate": 3.0, "persona_rate": 0.1, "unit": "per 1k words",
                          "effect": 5.0, "effect_measure": "log_ratio", "q": 1e-6}],
    "contrast_excluded": [],
    "reference_samples": ["I did not return until later."],
    "sources": {},
}
REPLY = {
    "wording": [{"do": "Use contractions.",
                 "instead_of": ["did not"], "measured": ["f_59_contractions"]}],
    "sentences": [],
    "certainty": [{"do": 'Say "I think" before an opinion.', "measured": ["phrase:i think"],
                   "instead_of": []}],
    "flow": [],
}


class GenerateWithGuidanceTests(unittest.TestCase):
    def _generate(self, tmp: Path, replies, findings=FINDINGS):
        findings_path = tmp / "style_findings.json"
        findings_path.write_text(json.dumps(findings), encoding="utf-8")
        out = tmp / "persona_prompt.auto.txt"
        with patch("core.persona_generator.get_persona_data_dir", return_value=tmp), \
                patch("core.persona_generator.load_persona_meta", return_value=PersonaMeta(name="Fred Hirasuna")), \
                patch("core.persona_generator.load_docs_chunks", return_value=CHUNKS * 2), \
                patch("core.persona_generator.run_meta_prompter", side_effect=AssertionError("meta-prompter called")), \
                patch("core.persona_generator.complete_json", side_effect=[json.dumps(r) for r in replies]):
            response = generate_persona_prompt("fred_hirasuna", "1", output_path=out, findings_path=findings_path)
        return response, out.read_text(encoding="utf-8"), \
            json.loads((tmp / "persona_prompt.auto.record.json").read_text(encoding="utf-8"))

    def test_evidence_comes_only_from_the_build_half(self):
        # With hold-out on, the writer's quotes are limited to the persona's build half; the
        # held-out half is kept for the voice evaluation and never shapes the prompt.
        findings = {**FINDINGS, "split": {"holdout": True}}
        build = {"fred": ["I don't remember exactly where I was. Well, I think it was hard for all of us back then."]}
        held = ["I don't think it was ever easy for us back then."]
        with tempfile.TemporaryDirectory() as tmp, \
                patch("core.style_pipeline.transcript_split", return_value=(build, held)) as split:
            _, _, record = self._generate(Path(tmp), [REPLY], findings)
        self.assertEqual(split.call_args.kwargs, {"holdout": True})
        self.assertEqual(record["packs"]["categories"]["wording"]["findings"][0]["quotes"],
                         ["I don't remember exactly where I was."])

    def test_writes_prompt_record_and_targets(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            response, prompt, record = self._generate(tmp, [REPLY])
            targets = json.loads((tmp / "persona_prompt.auto.style_targets.json").read_text(encoding="utf-8"))
            self.assertFalse((tmp / "persona_prompt.auto.verification.json").exists())
        self.assertIsNone(response.spec)
        self.assertEqual(response.style_guidance.wording[0].do, "Use contractions.")
        self.assertIn('Wording\n- Do: Use contractions.\n  Instead of: "did not"', prompt)
        self.assertNotIn("I don't remember exactly where I was.", prompt)
        self.assertEqual(record["guidance"]["wording"][0]["measured"], ["f_59_contractions"])
        self.assertEqual(record["contract_version"], 2)
        self.assertIn(f"Certainty\n- {CERTAINTY_LIMIT}", prompt)
        self.assertNotIn("f_59_contractions", prompt)
        self.assertEqual(record["packs"]["categories"]["wording"]["findings"][0]["id"], "f_59_contractions")
        self.assertEqual(len(record["writer"]["attempts"]), 1)
        self.assertEqual(record["inputs"]["settings"]["max_per_category"], 3)
        self.assertEqual(record["prompt_sha256"], hashlib.sha256(prompt.encode("utf-8")).hexdigest())
        self.assertEqual(targets["targets"]["phrase:i think"]["persona_rate"], 4.7)

    def test_everything_dropped_still_renders_the_always_on_rules(self):
        bad = {"wording": [{"do": "Use 17 contractions.", "measured": ["f_59_contractions"]}],
               "sentences": [], "certainty": [], "flow": []}
        with tempfile.TemporaryDirectory() as tmp:
            _, prompt, record = self._generate(Path(tmp), [bad, bad])
        self.assertIn("Do not invent dialect, accents, or speech quirks that are not shown here.\n</STYLE_GUIDANCE>",
                      prompt)
        self.assertEqual(len(record["writer"]["attempts"]), 2)
        self.assertEqual(record["writer"]["dropped"][0]["instruction"]["do"], "Use 17 contractions.")
        self.assertEqual(sorted(record["writer"]["unused_findings"]), ["f_59_contractions", "phrase:i think"])

    def test_stats_mode_removes_a_stale_verification_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            out = tmp / "persona_prompt.auto.txt"
            stale = tmp / "persona_prompt.auto.verification.json"
            stale.write_text("{}", encoding="utf-8")
            self._generate(tmp, [REPLY])
            self.assertFalse(stale.exists())

    def test_writer_error_writes_a_failure_record_and_no_prompt(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            findings_path = tmp / "style_findings.json"
            findings_path.write_text(json.dumps(FINDINGS), encoding="utf-8")
            out = tmp / "persona_prompt.auto.txt"
            with patch("core.persona_generator.get_persona_data_dir", return_value=tmp), \
                    patch("core.persona_generator.load_persona_meta", return_value=PersonaMeta(name="Fred Hirasuna")), \
                    patch("core.persona_generator.load_docs_chunks", return_value=CHUNKS * 2), \
                    patch("core.persona_generator.run_meta_prompter", side_effect=AssertionError("meta-prompter called")), \
                    patch("core.persona_generator.complete_json", side_effect=["not json", "still not json"]), \
                    self.assertRaises(StyleWriterError):
                generate_persona_prompt("fred_hirasuna", "1", output_path=out, findings_path=findings_path)
            self.assertFalse(out.exists())
            failure = json.loads((tmp / "persona_prompt.auto.record.json").read_text(encoding="utf-8"))
            self.assertEqual(failure["contract_version"], 2)
            self.assertIn("even after a retry", failure["error"])
            self.assertEqual(len(failure["writer"]["attempts"]), 2)
            self.assertIn("categories", failure["packs"])


if __name__ == "__main__":
    unittest.main()
