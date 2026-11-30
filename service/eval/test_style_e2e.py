"""End to end on a synthetic persona: findings -> packs -> writer (fake) -> checks -> prompt.

Shows nothing in the style pipeline depends on the Fred corpus (no API)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from core.persona_generator import generate_persona_prompt
from core.style_findings import build_findings
from models.schemas import PersonaMeta

META = PersonaMeta(name="Ana Lopez", hard_constraints=["Only speak as Ana Lopez"],
                   speakers={"persona": ["ANA LOPEZ"], "interviewer": ["INTERVIEWER"]})
CHUNKS = [
    {"source": "a1", "tokens": 120, "text": "INTERVIEWER: Why did you stay? ANA LOPEZ: Oh, the work was there, "
                                            "you know. You know, we stayed right there with them."},
    {"source": "a2", "tokens": 120, "text": "INTERVIEWER: And then what happened? ANA LOPEZ: Oh, we just kept on "
                                            "working the land, you know. I guess we got by all right in the end."},
    {"source": "a3", "tokens": 120, "text": "INTERVIEWER: Did you ever go back? ANA LOPEZ: Well, we stayed there, "
                                            "you know, and then we moved on."},
]
REGISTER = {"features": [{"feature": "f_50_discourse_particles", "fred_mean": 9.0, "ai_mean": 0.5,
                          "rank_biserial": 0.7, "q": 1e-6, "direction": "higher", "significant": True,
                          "prompt_target": True}]}
EXAMPLES = {"examples": {"f_50_discourse_particles": {"source": "fred", "forms": ["Well", "Oh"]}}}
PHRASES = {"confirmatory": [{"phrase": "you know", "fred_per_1k": 30.0, "ai_per_1k": 0.2, "log_ratio_vs_ai": 7.2,
                             "q_freq": 1e-9, "q_disp": 1e-8, "passes": True}]}
CONTRAST = {"phrases": [{"phrase": "additionally", "reference_count": 30, "persona_count": 0,
                         "reference_per_1k": 2.0, "persona_per_1k": 0.0, "log_ratio_vs_persona": 6.0,
                         "q_freq": 1e-6, "q_disp": 1e-5, "occurrences": 30, "noun_share": 0.0, "fact_share": 0.0}]}
OPEN = {"do": 'Open answers with "Oh" or "Well".', "instead_of": ["additionally"],
        "measured": ["f_50_discourse_particles"]}
TAG = {"do": 'Tag statements with "you know".', "instead_of": [],
       "measured": ["phrase:you knows"]}  # not a finding id: rejected, then fixed on the retry
FIXED_TAG = {**TAG, "measured": ["phrase:you know"]}
EMPTY = {"wording": [], "sentences": [], "certainty": []}


class SyntheticPersonaTests(unittest.TestCase):
    def test_nothing_depends_on_fred(self):
        findings = build_findings(REGISTER, PHRASES, EXAMPLES, {"you know": "flow"}, CONTRAST)
        replies = [json.dumps({**EMPTY, "flow": [OPEN, TAG]}), json.dumps({**EMPTY, "flow": [OPEN, FIXED_TAG]})]
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            findings_path = tmp / "style_findings.json"
            findings_path.write_text(json.dumps(findings), encoding="utf-8")
            out = tmp / "persona_prompt.auto.txt"
            with patch("core.persona_generator.get_persona_data_dir", return_value=tmp), \
                    patch("core.persona_generator.load_persona_meta", return_value=META), \
                    patch("core.persona_generator.load_docs_chunks", return_value=CHUNKS), \
                    patch("core.persona_generator.complete_json", side_effect=replies) as writer:
                generate_persona_prompt("ana_lopez", "1", output_path=out, findings_path=findings_path)
            prompt = out.read_text(encoding="utf-8")
            record = json.loads((tmp / "persona_prompt.auto.record.json").read_text(encoding="utf-8"))
            targets = (tmp / "persona_prompt.auto.style_targets.json").read_text(encoding="utf-8")

        self.assertTrue(prompt.startswith("You are Ana Lopez."))
        self.assertIn('Flow\n- Do: Open answers with "Oh" or "Well".\n'
                      '  Instead of: "additionally"\n'
                      '- Do: Tag statements with "you know".', prompt)
        self.assertNotIn("Oh, the work was there, you know.", prompt)
        self.assertEqual(record["guidance"]["flow"][1]["measured"], ["phrase:you know"])
        self.assertNotIn("And then what happened?", prompt)
        self.assertEqual(len(record["writer"]["attempts"]), 2)
        self.assertTrue(any("not a finding" in v["problem"] for v in record["writer"]["attempts"][0]["violations"]))
        self.assertEqual(record["writer"]["dropped"], [])
        self.assertEqual(record["writer"]["unused_findings"], [])
        # The writer sees the persona's quotes as evidence; the prompt never does.
        self.assertIn("Oh, the work was there, you know.", writer.call_args_list[0].args[0][0]["content"])
        for text in (prompt, json.dumps(record), targets, writer.call_args_list[0].args[0][0]["content"]):
            self.assertNotIn("Fred", text)
            self.assertNotIn("Hirasuna", text)


if __name__ == "__main__":
    unittest.main()
