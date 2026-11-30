"""Tests for the cached, persona-configured style-statistics pipeline (no API, no pybiber)."""

from __future__ import annotations

import json
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import MagicMock, patch

import globals
from core import style_pipeline
from core.persona_generator import generate_persona_prompt
from core.style_pipeline import StyleSetupError, ensure_findings, generate_questions
from eval.style_keyness import transcript_turns
from models.schemas import PersonaMeta, PersonaSpec

from eval.test_style_findings import CHUNKS, CONTRAST, EXAMPLES, PHRASES, PROPOSAL, REGISTER

STEP_ORDER = ["reference", "proposal", "keyness", "contrast", "export", "register", "examples"]
TRANSCRIPT = ("ANA LOPEZ: Well, I think we moved in the spring. INTERVIEWER: Why then? "
              "ANA LOPEZ: Oh, the work was there, you know. INTERVIEWER: I see. "
              "ANA LOPEZ: That's right. INTERVIEWER: And after? ANA LOPEZ: We stayed.")
SPEAKERS = {"persona": ["ANA LOPEZ"], "interviewer": ["INTERVIEWER"]}


class FakeSteps:
    """Stand-ins for the stats scripts that write fixture outputs and log the call order."""

    def __init__(self, root: Path, fail_at: str | None = None, proposal=None, phrases=None):
        self.root, self.fail_at, self.calls, self.turns, self.proposed = root, fail_at, [], None, None
        self.proposal = proposal if proposal is not None else PROPOSAL
        self.phrases = phrases if phrases is not None else PHRASES

    def _run(self, name: str, path: Path, payload) -> Path:
        self.calls.append(name)
        if name == self.fail_at:
            raise RuntimeError(f"interrupted at {name}")
        path.write_text(payload if isinstance(payload, str) else json.dumps(payload), encoding="utf-8")
        return path

    def _proposal(self, meta, turns, out):
        self.proposal_turns = turns
        return self._run("proposal", out, self.proposal)

    def _keyness(self, results, confirm, out_stem=None, turns=None, proposed=None):
        self.turns, self.proposed = turns, proposed
        return self._run("keyness", out_stem.with_suffix(".json"), self.phrases), []

    def patches(self):
        return [
            patch("eval.generate_reference.generate",
                  lambda persona, q, per_topic, seed, out, checkpoint=None: self._run("reference", out, [])),
            patch("core.style_pipeline._proposal", self._proposal),
            patch("core.style_pipeline.generate_questions",
                  lambda meta, chunks, count, out, speakers: self._run(
                      "questions", out, '{"id": "gen0001", "topic_name": "Work", "question": "Why?"}\n')),
            patch("eval.style_keyness.analyze", self._keyness),
            patch("eval.style_keyness.contrast",
                  lambda results, out_stem=None, turns=None: self._run(
                      "contrast", out_stem.with_suffix(".json"), CONTRAST)),
            patch("eval.register_biber.export", lambda ref, windows, turns=None: self._run("export", windows, {})),
            patch("eval.register_biber.analyze",
                  lambda windows, out_stem=None: self._run("register", out_stem.with_suffix(".json"), REGISTER)),
            patch("eval.register_examples.extract",
                  lambda reg, windows, out: self._run("examples", out, EXAMPLES)),
        ]


class PersonaSetup(unittest.TestCase):
    """A temporary 'repos root' holding a transcripts folder and a question file."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.repos = Path(self.tmp.name)
        (self.repos / "transcripts").mkdir()
        (self.repos / "transcripts" / "ana.txt").write_text(TRANSCRIPT, encoding="utf-8")
        (self.repos / "questions.jsonl").write_text(
            "\n".join(json.dumps({"id": str(i), "topic_name": f"T{i % 4}", "question": f"Q{i}?"})
                      for i in range(400)) + "\n", encoding="utf-8")
        self.root = self.repos / "data" / "ana_lopez" / "style"
        self.meta = {"name": "Ana Lopez", "transcripts": "transcripts", "speakers": SPEAKERS,
                     "style_questions": {"source": "file", "path": "questions.jsonl", "count": 200}}
        self.chunks = CHUNKS

    def tearDown(self):
        self.tmp.cleanup()

    def patches(self):
        return [
            # The held-out version caches in style/, the all-turns version in style_all/.
            patch("core.style_pipeline.style_dir",
                  side_effect=lambda persona, holdout=True: self.root if holdout else self.root.with_name("style_all")),
            patch("core.style_pipeline._DATA_ROOT", self.repos / "data"),
            patch("core.style_pipeline._REPOS_ROOT", self.repos),
            patch("core.persona_generator.load_persona_meta", side_effect=lambda p: PersonaMeta(**self.meta)),
            patch("core.persona_generator.load_docs_chunks", side_effect=lambda persona, collection: self.chunks),
        ]

    def run_pipeline(self, fake: FakeSteps | None = None, force: bool = False, holdout: bool | None = None):
        fake = fake or FakeSteps(self.root)
        with ExitStack() as stack:
            for p in fake.patches() + self.patches():
                stack.enter_context(p)
            return ensure_findings("ana_lopez", force=force, holdout=holdout)


class EnsureFindingsTests(PersonaSetup):
    def test_first_run_computes_every_step_in_order(self):
        fake = FakeSteps(self.root)
        path, warnings = self.run_pipeline(fake)
        self.assertEqual(fake.calls, STEP_ORDER)
        self.assertEqual(warnings, [])
        findings = json.loads(path.read_text(encoding="utf-8"))
        by_id = {f["id"]: f for f in findings["findings"]}
        self.assertEqual(by_id["phrase:i think"]["category"], "certainty")
        self.assertEqual([c["phrase"] for c in findings["contrast_phrases"]], ["additionally", "did not"])
        self.assertNotIn("tone", findings)
        self.assertIn("completed", json.loads((self.root / "manifest.json").read_text()))

    def test_stats_see_only_the_build_half_of_the_persona_lines(self):
        # Ana has 4 turns, so the split alternates sentences: the build half is the 1st and
        # 3rd; the 2nd and 4th are held out for evaluation and never reach the statistics.
        fake = FakeSteps(self.root)
        path, _ = self.run_pipeline(fake)
        self.assertEqual(fake.turns["fred"], ["Well, I think we moved in the spring.", "That's right."])
        self.assertEqual(fake.proposal_turns, fake.turns["fred"])
        self.assertIn("Why then", " ".join(fake.turns["interviewer"]))
        split = json.loads(path.read_text(encoding="utf-8"))["split"]
        self.assertEqual((split["holdout"], split["build_units"], split["holdout_units"]), (True, 2, 2))

    def test_holdout_off_uses_every_persona_line(self):
        fake = FakeSteps(self.root)
        with patch("globals.PG_STYLE", {**globals.PG_STYLE, "holdout": False}):
            self.run_pipeline(fake)
        self.assertEqual(len(fake.turns["fred"]), 4)
        self.assertIn("work was there", " ".join(fake.turns["fred"]))

    def test_transcript_split_returns_the_held_out_half(self):
        with ExitStack() as stack:
            for p in self.patches():
                stack.enter_context(p)
            build, held = style_pipeline.transcript_split(PersonaMeta(**self.meta))
        self.assertEqual(held, ["Oh, the work was there, you know.", "We stayed."])
        self.assertEqual(build["fred"], ["Well, I think we moved in the spring.", "That's right."])

    def test_empty_proposal_warns_and_names_the_persona(self):
        empty_proposal = {"patterns": [], "rejected": [], "model": "test"}
        empty_phrases = {"confirmatory": []}
        fake = FakeSteps(self.root, proposal=empty_proposal, phrases=empty_phrases)
        path, warnings = self.run_pipeline(fake)
        self.assertEqual(len(warnings), 1)
        self.assertIn("no usable speech patterns", warnings[0])
        self.assertIn("core.style_pipeline ana_lopez --force", warnings[0])
        findings = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(findings["warnings"], warnings)

    def test_generated_questions_come_first(self):
        self.meta["style_questions"] = {"source": "generate", "count": 150}
        fake = FakeSteps(self.root)
        self.run_pipeline(fake)
        self.assertEqual(fake.calls, ["questions"] + STEP_ORDER)

    def test_second_run_reuses_the_cache(self):
        self.run_pipeline()
        fake = FakeSteps(self.root)
        self.run_pipeline(fake)
        self.assertEqual(fake.calls, [])

    def test_interrupted_run_resumes_where_it_stopped(self):
        with self.assertRaises(RuntimeError):
            self.run_pipeline(FakeSteps(self.root, fail_at="contrast"))
        fake = FakeSteps(self.root)
        self.run_pipeline(fake)
        self.assertEqual(fake.calls, ["contrast", "export", "register", "examples"])

    def test_changed_inputs_move_the_old_cache_aside(self):
        self.run_pipeline()
        (self.repos / "transcripts" / "ana.txt").write_text(TRANSCRIPT + " ANA LOPEZ: More.", encoding="utf-8")
        fake = FakeSteps(self.root)
        self.run_pipeline(fake)
        # The reference answers don't read the transcripts, so they are reused.
        self.assertEqual(fake.calls, STEP_ORDER[1:])
        self.meta["speakers"] = {"persona": ["ANA LOPEZ"], "other": ["INTERVIEWER"]}
        fake = FakeSteps(self.root)
        self.run_pipeline(fake)
        self.assertEqual(fake.calls, STEP_ORDER[1:])
        self.assertEqual(len(list(self.root.parent.glob("style.stale_*"))), 2)

    def test_changed_docs_db_recomputes(self):
        self.run_pipeline()
        self.chunks = CHUNKS + [{"source": "s3", "tokens": 5, "text": "IT: And then? FH: We moved again."}]
        fake = FakeSteps(self.root)
        self.run_pipeline(fake)
        self.assertEqual(fake.calls, STEP_ORDER)

    def test_changed_retrieval_settings_recompute(self):
        self.run_pipeline()
        fake = FakeSteps(self.root)
        with patch("globals.DOCS_DB_TOP_K", 7):
            self.run_pipeline(fake)
        self.assertEqual(fake.calls, STEP_ORDER)

    def test_changed_guardrails_recompute(self):
        # The reference answers come from the baseline prompt, which carries the hard constraints.
        self.run_pipeline()
        self.meta["hard_constraints"] = ["Only speak from the perspective of Ana Lopez"]
        fake = FakeSteps(self.root)
        self.run_pipeline(fake)
        self.assertEqual(fake.calls, STEP_ORDER)

    def test_force_recomputes(self):
        self.run_pipeline()
        fake = FakeSteps(self.root)
        self.run_pipeline(fake, force=True)
        self.assertEqual(fake.calls, STEP_ORDER)

    def test_keyness_tests_the_proposed_phrases(self):
        fake = FakeSteps(self.root)
        self.run_pipeline(fake)
        self.assertEqual(fake.proposed, [("i", "think"), ("reflective",)])

    def test_changed_ner_model_recomputes(self):
        self.run_pipeline()
        fake = FakeSteps(self.root)
        with patch("globals.PG_NER_MODEL", "en_core_web_md"):
            self.run_pipeline(fake)
        self.assertEqual(fake.calls, STEP_ORDER[1:])

    def test_all_turns_version_has_its_own_cache_and_reuses_the_reference_answers(self):
        self.run_pipeline()
        fake = FakeSteps(self.root)
        path, _ = self.run_pipeline(fake, holdout=False)
        self.assertEqual(fake.calls, STEP_ORDER[1:])  # the reference answers come from the held-out cache
        self.assertEqual(path.parent, self.root.with_name("style_all"))
        self.assertEqual(len(fake.turns["fred"]), 4)
        self.assertEqual(list(self.root.parent.glob("style.stale_*")), [])
        fake = FakeSteps(self.root)
        self.run_pipeline(fake)  # the held-out cache is untouched
        self.assertEqual(fake.calls, [])


class SetupErrorTests(PersonaSetup):
    def assertSetupError(self, *fragments):
        with self.assertRaises(StyleSetupError) as ctx:
            self.run_pipeline()
        for fragment in fragments:
            self.assertIn(fragment, str(ctx.exception))

    def test_missing_transcripts_folder(self):
        self.meta["transcripts"] = ""
        self.assertSetupError("No transcripts folder")

    def test_labels_found_but_not_assigned_lists_them(self):
        self.meta["speakers"] = {}
        self.assertSetupError("ANA LOPEZ: (4x)", "INTERVIEWER: (3x)", "which is the persona")

    def test_persona_label_not_in_transcripts(self):
        self.meta["speakers"] = {"persona": ["FH"], "interviewer": ["INTERVIEWER"]}
        self.assertSetupError("None of the persona's labels (FH)")

    def test_no_question_choice_and_no_default(self):
        del self.meta["style_questions"]
        self.assertSetupError("No style questions chosen")

    def test_question_file_missing(self):
        self.meta["style_questions"] = {"source": "file", "path": "gone.jsonl"}
        self.assertSetupError("doesn't exist")

    def test_skip_is_reported_as_setup_not_computed(self):
        self.meta["style_questions"] = {"source": "skip"}
        self.assertSetupError("Style statistics are turned off")


class ProposalStepTests(unittest.TestCase):
    def test_proposal_step_writes_typed_patterns(self):
        reply = json.dumps({"patterns": [{"category": "certainty", "pattern": "Hedges", "phrases": ["I think"]}]})
        with tempfile.TemporaryDirectory() as tmp, \
                patch("core.persona_generator.complete_json", return_value=reply) as complete:
            out = Path(tmp) / "proposal.json"
            style_pipeline._proposal(PersonaMeta(name="Fred Hirasuna"),
                                     ["I think we moved.", "Of course it was hard."], out)
            proposal = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(proposal["patterns"][0]["phrases"], ["I think"])
        self.assertIn("model", proposal)
        prompt = complete.call_args.args[0][0]["content"]
        self.assertIn("I think we moved.\n\nOf course it was hard.", prompt)
        self.assertNotIn("Lines tagged", prompt)  # only the persona's own turns are sent


class WarningTests(PersonaSetup):
    def test_unassigned_label_warns(self):
        (self.repos / "transcripts" / "ana.txt").write_text(
            TRANSCRIPT + " MR. LOPEZ: Yes. MR. LOPEZ: No. MR. LOPEZ: Maybe.", encoding="utf-8")
        _, warnings = self.run_pipeline()
        self.assertTrue(any("MR. LOPEZ" in w for w in warnings))

    def test_few_questions_warn(self):
        self.meta["style_questions"]["count"] = 40
        _, warnings = self.run_pipeline()
        self.assertTrue(any("Only 40 style questions" in w for w in warnings))

    def test_unlabeled_transcripts_are_all_persona(self):
        (self.repos / "transcripts" / "ana.txt").write_text("I think we moved. It was hard.", encoding="utf-8")
        self.meta["speakers"] = {}
        fake = FakeSteps(self.root)
        _, warnings = self.run_pipeline(fake)
        self.assertTrue(any("No speaker labels" in w for w in warnings))
        self.assertEqual(fake.turns["fred"], ["I think we moved."])  # the other sentence is held out


class GenerateQuestionsTests(unittest.TestCase):
    def test_batches_dedupe_and_cap(self):
        batches = [
            {"questions": [{"topic": "Work", "question": f"Q{i}?"} for i in range(50)]},
            {"questions": [{"topic": "Work", "question": "Q0?"}] +  # duplicate, dropped
                          [{"topic": "Family", "question": f"R{i}?"} for i in range(60)]},
        ]
        responses = []
        for b in batches:
            r = MagicMock()
            r.choices[0].message.content = json.dumps(b)
            responses.append(r)
        with tempfile.TemporaryDirectory() as tmp, \
                patch("core.persona_generator.get_openai_client", return_value=MagicMock()), \
                patch("utils.openai_utils.create_chat_completion", side_effect=responses) as create:
            out = generate_questions(PersonaMeta(name="Ana Lopez"), CHUNKS, 80, Path(tmp) / "q.jsonl")
            rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(rows), 80)
        self.assertEqual(len({r["question"] for r in rows}), 80)
        self.assertEqual(rows[0], {"id": "gen0001", "topic_name": "Work", "question": "Q0?"})
        self.assertIn("ALREADY_WRITTEN", create.call_args_list[1].kwargs["messages"][0]["content"])
        self.assertIn("- [Work] Q0?", create.call_args_list[1].kwargs["messages"][0]["content"])


class ReferenceSamplesTests(unittest.TestCase):
    def test_evenly_spread_mid_length_non_refusals(self):
        answers = ["I do not know the answer to that. " + "x " * 50] + [f"answer {i} " + "w " * 50 for i in range(20)] \
            + ["too short"]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "reference.json"
            path.write_text(json.dumps([{"answers": {"B": {"answer": a}}} for a in answers]), encoding="utf-8")
            samples = style_pipeline.reference_samples(path, n=4)
        self.assertEqual([s.split()[1] for s in samples], ["0", "5", "10", "15"])


class TranscriptTurnsTests(unittest.TestCase):
    def test_default_is_the_fred_corpus_unchanged(self):
        turns = transcript_turns()
        self.assertGreater(len(turns["fred"]), 100)
        self.assertGreater(len(turns["interviewer"]), 100)


class GenerateUsesCacheTests(unittest.TestCase):
    EMPTY_REPLY = json.dumps({"wording": [], "sentences": [], "certainty": [], "flow": []})

    def _generate(self, tmp: Path, meta: PersonaMeta, **kwargs):
        spec = PersonaSpec(tone=["reflective"], voice_notes="", hard_constraints=[], key_themes=[],
                           voice_guidance={"description": "", "do": [], "avoid": [], "speech_patterns": [],
                                           "examples": []})
        findings = tmp / "style_findings.json"
        findings.write_text(json.dumps({"findings": [], "contrast_phrases": [], "reference_samples": []}),
                            encoding="utf-8")
        with patch("core.persona_generator.get_persona_data_dir", return_value=tmp), \
                patch("core.persona_generator.load_persona_meta", return_value=meta), \
                patch("core.persona_generator.load_docs_chunks", return_value=CHUNKS * 2), \
                patch("core.persona_generator.run_meta_prompter", return_value=spec) as run_meta, \
                patch("core.persona_generator.complete_json", return_value=self.EMPTY_REPLY) as writer, \
                patch("core.style_pipeline.ensure_findings", return_value=(findings, ["a warning"])) as ensure:
            response = generate_persona_prompt("fred_hirasuna", "1", output_path=tmp / "p.txt", **kwargs)
        return run_meta, writer, ensure, response

    def test_default_generation_uses_the_style_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_meta, writer, ensure, response = self._generate(Path(tmp), PersonaMeta(name="Fred Hirasuna"))
        ensure.assert_called_once_with("fred_hirasuna", "1", holdout=None)
        writer.assert_called_once()
        run_meta.assert_not_called()
        self.assertEqual(response.warnings, ["a warning"])
        self.assertIsNotNone(response.style_guidance)

    def test_skip_warns_and_uses_the_meta_prompter(self):
        meta = PersonaMeta(name="Fred Hirasuna", style_questions={"source": "skip"})
        with tempfile.TemporaryDirectory() as tmp:
            run_meta, writer, ensure, response = self._generate(Path(tmp), meta)
        ensure.assert_not_called()
        writer.assert_not_called()
        run_meta.assert_called_once()
        self.assertIsNone(response.style_guidance)
        self.assertEqual(response.warnings, [style_pipeline.SKIP_WARNING])

    def test_persona_speaker_labels_reach_the_meta_prompter(self):
        meta = PersonaMeta(name="Ana Lopez", speakers=SPEAKERS, style_questions={"source": "skip"})
        with tempfile.TemporaryDirectory() as tmp:
            run_meta, _, _, _ = self._generate(Path(tmp), meta)
        speakers = run_meta.call_args.args[2]
        self.assertEqual(speakers.persona_display, "Ana")
        self.assertEqual(speakers.roles["ANA LOPEZ"], "fred")

    def test_all_turns_option_reaches_the_style_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, _, ensure, _ = self._generate(Path(tmp), PersonaMeta(name="Fred Hirasuna"), holdout=False)
        ensure.assert_called_once_with("fred_hirasuna", "1", holdout=False)

    def test_style_stats_off_skips_the_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_meta, writer, ensure, _ = self._generate(Path(tmp), PersonaMeta(name="Fred Hirasuna"), style_stats=False)
        ensure.assert_not_called()
        writer.assert_not_called()
        run_meta.assert_called_once()


if __name__ == "__main__":
    unittest.main()
