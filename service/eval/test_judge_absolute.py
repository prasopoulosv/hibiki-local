"""Exercise absolute judge validation and resume without an API call."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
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
        valid_a = json.dumps({"item_id": "direct-02::A", "scores": scores})
        valid_b = json.dumps({"item_id": "direct-02::B", "scores": scores})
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

            with patch.object(judge_absolute.openai, "OpenAI"), patch.object(
                judge_absolute, "call_judge", side_effect=[invalid_b, valid_b]
            ) as judge:
                result_path, _ = judge_absolute.run(args)
                self.assertEqual(judge.call_count, 2)
                self.assertEqual(judge.call_args_list, [judge.call_args] * 2)

            judged = json.loads(result_path.read_text(encoding="utf-8"))["items"][0]
            self.assertEqual(judged["raw_by_label"], {"A": valid_a, "B": valid_b})
            self.assertFalse(checkpoint.exists())
