"""Checkpoint/resume tests for judge_results.py.

Runs without any OpenAI access: the judge call is stubbed. Proves that a
quota/rate death mid-run preserves completed judgments and that a rerun
resumes instead of re-judging.

    .venv/bin/python eval/test_checkpoint.py
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import judge_results as jr
from eval.run_eval import build_blind_mappings

PASS_COUNTER = 0


def canned_judge(question_id: str) -> str:
    """A valid judge JSON response tagged with the current pass number."""
    answer = {
        "factual_accuracy": 4,
        "groundedness": 4,
        "voice_fidelity": 3,
        "source_phrasing": 3,
        "refusal_behavior": None,
        "notes": f"pass={PASS_COUNTER}",
    }
    return json.dumps(
        {
            "question_id": question_id,
            "scores": {"A": dict(answer), "B": dict(answer)},
            "preferred_answer": "A",
            "preference_reason": "stub",
        }
    )


def make_stub(fail_ids: set[str]):
    def stub(client, model, messages, temperature, top_p, max_tokens, reasoning_model=False):
        user = messages[-1]["content"]
        qid = re.search(r"Question ID: (\S+)", user).group(1)
        if qid in fail_ids:
            raise RuntimeError(f"simulated quota death on {qid}")
        return canned_judge(qid)

    return stub


def make_results(ids: list[str]) -> list[dict]:
    return [
        {
            "id": qid,
            "category": "direct",
            "question": f"question {qid}?",
            "retrieval_coverage": "full",
            "expected": "expected behavior",
            "evidence_notes": ["note"],
            "retrieved_sources": [],
            "blind_mapping": {"A": "active", "B": "baseline"},
            "answers": {
                "A": {"answer": f"answer A for {qid}"},
                "B": {"answer": f"answer B for {qid}"},
            },
        }
        for qid in ids
    ]


def make_args(results_path: Path, out_dir: Path, fresh: bool = False) -> argparse.Namespace:
    return argparse.Namespace(
        results_json=results_path,
        model="stub-model",
        temperature=0.0,
        top_p=1.0,
        max_tokens=2500,
        evidence_limit=5,
        limit=None,
        out_dir=out_dir,
        base_url=None,
        prompt=jr.DEFAULT_PROMPT_PATH,
        rubric=jr.DEFAULT_RUBRIC_PATH,
        api_key="test-key",
        fresh=fresh,
    )


def test_partial_run_then_resume() -> None:
    global PASS_COUNTER
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        results_path = tmp_dir / "results_test.json"
        results_path.write_text(json.dumps(make_results(["q1", "q2", "q3"])), encoding="utf-8")
        ckpt = jr.checkpoint_path(results_path.resolve(), tmp_dir)

        # Pass 1: q2 dies (simulated quota). q1 must already be checkpointed.
        PASS_COUNTER = 1
        jr.call_judge = make_stub({"q2"})
        raised = False
        try:
            jr.run(make_args(results_path, tmp_dir))
        except RuntimeError as exc:
            raised = True
            assert "simulated quota" in str(exc)
        assert raised, "expected the stubbed quota death to propagate"
        assert ckpt.exists(), "checkpoint must survive a mid-run failure"
        partial = jr.load_checkpoint(ckpt)
        assert [it["id"] for it in partial] == ["q1"], f"unexpected partial: {partial}"

        # Pass 2: everything succeeds. q1 must be resumed (not re-judged).
        PASS_COUNTER = 2
        jr.call_judge = make_stub(set())
        json_path, _summary_path = jr.run(make_args(results_path, tmp_dir))

        assert not ckpt.exists(), "checkpoint must be removed after a complete run"
        final = json.loads(json_path.read_text(encoding="utf-8"))
        ids = [it["id"] for it in final["items"]]
        assert ids == ["q1", "q2", "q3"], f"order/content wrong: {ids}"

        notes = {
            it["id"]: it["judge_output"]["scores"]["A"]["notes"] for it in final["items"]
        }
        assert notes["q1"] == "pass=1", f"q1 was re-judged, not resumed: {notes}"
        assert notes["q2"] == "pass=2" and notes["q3"] == "pass=2", notes
    print("ok: partial run persists progress and resume skips judged questions")


def test_compat_guard() -> None:
    judged = [{"id": "q1", "judge_metadata": {"judge_model": "gpt-4o", "judge_base_url": "openai-default", "reasoning_model": False, "judge_prompt_hash": "a", "judge_rubric_hash": "b"}}]
    # Same config: no error.
    jr.assert_checkpoint_compatible(judged, {"judge_model": "gpt-4o", "judge_base_url": "openai-default", "reasoning_model": False, "judge_prompt_hash": "a", "judge_rubric_hash": "b"})
    # Different model: must refuse.
    raised = False
    try:
        jr.assert_checkpoint_compatible(judged, {"judge_model": "gpt-4o-mini", "judge_base_url": "openai-default", "reasoning_model": False, "judge_prompt_hash": "a", "judge_rubric_hash": "b"})
    except jr.JudgeError:
        raised = True
    assert raised, "compat guard must reject a different judge config"
    print("ok: compat guard rejects mismatched judge config")


def test_truncated_final_line() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "c.jsonl"
        path.write_text(
            json.dumps({"id": "q1"}) + "\n" + '{"id": "q2", "broke',
            encoding="utf-8",
        )
        items = jr.load_checkpoint(path)
        assert [it["id"] for it in items] == ["q1"], items
    print("ok: truncated final checkpoint line is dropped safely")


def test_blind_mapping_is_reproducible_and_balanced() -> None:
    ids = [f"q{i}" for i in range(10)]
    first = build_blind_mappings(ids, seed=7)
    second = build_blind_mappings(ids, seed=7)
    assert first == second
    active_as_a = sum(mapping["A"] == "active" for mapping in first.values())
    assert active_as_a == 5, first
    assert all(set(mapping.values()) == {"active", "baseline"} for mapping in first.values())
    print("ok: blind assignment is reproducible and balanced")


def test_judge_prompt_does_not_include_gold_fields() -> None:
    messages = jr.build_judge_messages(
        {
            "id": "q1",
            "category": "direct",
            "question": "Question",
            "retrieval_coverage": "full",
            "expected": "GOLD SHOULD NOT BE SENT",
            "evidence_notes": ["GOLD NOTE SHOULD NOT BE SENT"],
            "retrieved_sources": [],
            "answers": {"A": {"answer": "A"}, "B": {"answer": "B"}},
        },
        "judge",
        "rubric",
        0,
    )
    user = messages[-1]["content"]
    assert "GOLD SHOULD NOT BE SENT" not in user
    assert "GOLD NOTE SHOULD NOT BE SENT" not in user
    assert "Retrieval coverage label" not in user
    print("ok: comparative judge prompt excludes gold fields")


if __name__ == "__main__":
    test_partial_run_then_resume()
    test_compat_guard()
    test_truncated_final_line()
    test_blind_mapping_is_reproducible_and_balanced()
    test_judge_prompt_does_not_include_gold_fields()
    print("\nALL CHECKPOINT TESTS PASSED")
