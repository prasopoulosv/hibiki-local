"""Tests for the stop hold in indextts2_inference.py. Run with the IndexTTS environment:

    cd generation
    PYTHONPATH=models/IndexTTS models/IndexTTS/.venv/bin/python pipeline/test_indextts2_inference.py
"""
import os
import sys
import unittest

import torch
from transformers import LogitsProcessorList

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from indextts2_inference import HoldStop, free_emotion_model, hold_stop  # noqa: E402

STOP = 3


def scores(p_stop):
    """One row of logits whose softmax gives the stop token probability p_stop."""
    others = (1 - p_stop) / 3
    probs = torch.tensor([[others, others, others, p_stop]])
    return torch.log(probs)


def stop_allowed(processor, p_stop):
    return torch.isfinite(processor(None, scores(p_stop))[0, STOP]).item()


class HoldStopTests(unittest.TestCase):
    def test_stop_is_banned_until_the_model_leans_toward_it(self):
        processor = HoldStop(STOP, hold=2, lean=0.05)
        self.assertFalse(stop_allowed(processor, 0.01))
        self.assertFalse(stop_allowed(processor, 0.04))

    def test_stop_is_held_for_hold_steps_after_leaning_then_allowed(self):
        processor = HoldStop(STOP, hold=2, lean=0.05)
        self.assertFalse(stop_allowed(processor, 0.01))
        self.assertFalse(stop_allowed(processor, 0.10))  # leans here: held 1
        self.assertFalse(stop_allowed(processor, 0.90))  # held 2
        self.assertTrue(stop_allowed(processor, 0.90))
        self.assertTrue(stop_allowed(processor, 0.02))  # stays allowed once the hold is over

    def test_other_tokens_are_untouched(self):
        processor = HoldStop(STOP, hold=2, lean=0.05)
        before = scores(0.01)
        after = processor(None, before.clone())
        self.assertTrue(torch.equal(after[0, :STOP], before[0, :STOP]))


class FakeModel:
    def __init__(self):
        self.calls = []

    def generate(self, *args, logits_processor=None, **kwargs):
        self.calls.append(list(logits_processor))
        return "codes"


class FakeEngine:
    stop_mel_token = STOP

    def __init__(self):
        self.gpt = type("Gpt", (), {})()
        self.gpt.inference_model = FakeModel()


class HoldStopPatchTests(unittest.TestCase):
    def test_each_generate_call_gets_a_fresh_hold_after_existing_processors(self):
        engine = FakeEngine()
        model = engine.gpt.inference_model
        hold_stop(engine, hold=12, lean=0.05)
        existing = object()
        self.assertEqual(engine.gpt.inference_model.generate("x", logits_processor=LogitsProcessorList([existing])), "codes")
        engine.gpt.inference_model.generate("y", logits_processor=LogitsProcessorList())
        first, second = model.calls
        self.assertIs(first[0], existing)
        self.assertIsInstance(first[-1], HoldStop)
        self.assertIsInstance(second[-1], HoldStop)
        self.assertIsNot(first[-1], second[-1])


class FreeEmotionModelTests(unittest.TestCase):
    def test_the_unused_emotion_model_is_dropped(self):
        engine = FakeEngine()
        engine.qwen_emo = object()
        free_emotion_model(engine)
        self.assertFalse(hasattr(engine, "qwen_emo"))


if __name__ == "__main__":
    unittest.main()
