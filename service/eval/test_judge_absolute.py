"""Exercise absolute judge validation and resume without an API call."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from eval import judge_absolute


class AbsoluteJudgeRetryTests(unittest.TestCase):
    def test_invalid_scores_retry_and_resume_only_pending_answer(self):
        item = {
            "id": "direct-02",
            "retrieval_coverage": "full",
            "blind_mapping": {"A": "active", "B": "baseline"},
            "_run_metadata": {"persona": "mikis_theodorakis"},
        }
        scores = dict.fromkeys(judge_absolute.METRICS_ABS, 4)
        scores["refusal_behavior"] = None
        scores["notes"] = "Test judgment"
        valid_a = json.dumps({"item_id": "direct-02::A", "scores": scores})
        valid_b = json.dumps({"item_id": "direct-02::B", "reasoning": "Test reasoning", "scores": scores})
        invalid_b = json.dumps({"item_id": "direct-02::B", "scores": {"refusal_behavior": 4}})

        with tempfile.TemporaryDirectory() as folder:
            out_dir = Path(folder)
            results_path = out_dir / "results.json"
            results_path.write_text(json.dumps([item]), encoding="utf-8")
            argv = ["judge_absolute", str(results_path), "--out-dir", folder,
                    "--model", "gpt-5.6-luna", "--reasoning-model", "--api-key", "test-key"]
            with patch.object(sys, "argv", argv):
                args = judge_absolute.parse_args()
            checkpoint = judge_absolute.checkpoint_path(results_path, out_dir)

            with patch.object(judge_absolute.openai, "OpenAI"), patch.object(
                judge_absolute, "call_judge", side_effect=[valid_a, invalid_b, invalid_b, invalid_b]
            ) as judge:
                with self.assertRaisesRegex(judge_absolute.JudgeError, r"direct-02::B.*3 attempts"):
                    judge_absolute.run(args)
                self.assertEqual(judge.call_count, 4)
                self.assertEqual(judge.call_args_list[1:], [judge.call_args] * 3)
                saved = judge_absolute.load_checkpoint(checkpoint)
                self.assertEqual([(row["label"], row["raw"]) for row in saved], [("A", valid_a)])

            # Resume a checkpoint from before the per-answer format was recorded.
            saved[0].pop("response_format")
            checkpoint.write_text(json.dumps(saved[0]) + "\n", encoding="utf-8")
            args.schema_retry = True
            with patch.object(judge_absolute.openai, "OpenAI") as client:
                judge = client.return_value.chat.completions.create
                judge.side_effect = [
                    SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=raw))])
                    for raw in (invalid_b, valid_b)
                ]
                result_path, _ = judge_absolute.run(args)
                self.assertEqual(judge.call_count, 2)
                initial, retried = (call.kwargs.copy() for call in judge.call_args_list)
                self.assertEqual(initial.pop("response_format"), {"type": "json_object"})
                response_format = retried.pop("response_format")
                self.assertEqual(response_format["type"], "json_schema")
                self.assertEqual(response_format["json_schema"],
                                 judge_absolute.absolute_judgment_schema("direct-02::B", "full"))
                self.assertEqual(initial, retried)
                self.assertEqual(initial["model"], "gpt-5.6-luna")

            judged = json.loads(result_path.read_text(encoding="utf-8"))["items"][0]
            self.assertEqual(judged["raw_by_label"], {"A": valid_a, "B": valid_b})
            self.assertEqual(judged["response_format_by_label"], {"A": "json_object", "B": "json_schema"})
            self.assertFalse(checkpoint.exists())

    def test_strict_schema_requires_scores_according_to_coverage(self):
        for coverage in ("full", "partial", "zero"):
            with self.subTest(coverage=coverage):
                response = judge_absolute.absolute_judgment_schema("question::A", coverage)
                self.assertTrue(response["strict"])
                scores = response["schema"]["properties"]["scores"]
                self.assertFalse(scores["additionalProperties"])
                self.assertEqual(set(scores["required"]), set(judge_absolute.METRICS_ABS) | {"notes"})
                for metric in judge_absolute.METRICS_ABS:
                    definition = scores["properties"][metric]
                    if (coverage == "zero") == (metric == "refusal_behavior"):
                        self.assertEqual(definition, {"type": "integer", "enum": [1, 2, 3, 4, 5]})
                    else:
                        self.assertEqual(definition, {"type": "null"})

    def test_ollama_retries_malformed_and_truncated_json_with_same_settings(self):
        model = judge_absolute.ollama_judge.MODEL
        item = {"id": "direct-02", "retrieval_coverage": "full",
                "blind_mapping": {"A": "active", "B": "baseline"},
                "_run_metadata": {"persona": "mikis_theodorakis"}}
        scores = dict.fromkeys(judge_absolute.METRICS_ABS, 4)
        scores.update(refusal_behavior=None, notes="Test judgment")

        def response(label, scores):
            raw = json.dumps({"item_id": f"direct-02::{label}", "reasoning": "Test reasoning", "scores": scores})
            return {"model": model, "done": True, "done_reason": "stop", "message": {"content": raw}}

        with tempfile.TemporaryDirectory() as folder:
            results_path = Path(folder) / "results.json"
            results_path.write_text(json.dumps([item]), encoding="utf-8")
            argv = ["judge_absolute", str(results_path), "--out-dir", folder, "--model", model,
                    "--judge-backend", "ollama", "--no-reasoning-model", "--disable-thinking",
                    "--no-json-mode", "--schema-retry"]
            with patch.object(sys, "argv", argv):
                args = judge_absolute.parse_args()
            broken = response("B", scores)
            broken["message"]["content"] = broken["message"]["content"].replace("Test reasoning", "Test\nreasoning")
            truncated = {"model": model, "done": True, "done_reason": "length", "eval_count": 8000,
                         "message": {"content": '{"item_id":'}}
            api_responses = [{"models": [{"name": model, "digest": "test-digest"}]},
                             response("A", scores), broken, truncated, response("B", scores)]
            with patch.object(judge_absolute.ollama_judge, "_call", side_effect=api_responses) as api:
                result_path, _ = judge_absolute.run(args)

            self.assertEqual(api.call_count, 5)
            initial, retried, last = (call.args[3].copy() for call in api.call_args_list[2:])
            limits = judge_absolute.OLLAMA_RETRY_EXPLANATION_LIMITS
            schema = retried.pop("format")
            last_limits = {field: limit // 2 for field, limit in limits.items()}
            last_schema = last.pop("format")
            self.assertEqual(schema["properties"]["reasoning"]["maxLength"], limits["reasoning"])
            self.assertEqual(schema["properties"]["scores"]["properties"]["notes"]["maxLength"], limits["notes"])
            self.assertEqual(last_schema,
                             judge_absolute.absolute_judgment_schema("direct-02::B", "full",
                                                                    explanation_limits=last_limits)["schema"])
            self.assertEqual(initial, retried)
            self.assertEqual(initial, last)
            self.assertFalse(initial["think"])
            self.assertEqual(initial["options"]["temperature"], 0)
            self.assertEqual(initial["options"]["top_p"], 1)
            result = json.loads(result_path.read_text(encoding="utf-8"))
            self.assertEqual(result["metadata"]["response_format"], "prompt_only")
            self.assertEqual(result["items"][0]["response_format_by_label"],
                             {"A": "prompt_only", "B": "json_schema"})
            self.assertEqual(result["items"][0]["schema_explanation_limits_by_label"], {"B": last_limits})
