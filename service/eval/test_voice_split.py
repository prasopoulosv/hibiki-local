"""Tests for freezing the voice reference from the persona's held-out half."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from eval import freeze_voice_reference as fvr
from models.schemas import PersonaMeta


class VoiceReferenceHalfTests(unittest.TestCase):
    def _text(self, half):
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(fvr, "load_persona_meta", return_value=PersonaMeta(name="Ana Lopez")), \
                patch.object(fvr, "transcripts_folder", return_value=Path(tmp)), \
                patch.object(fvr, "transcript_split",
                             return_value=({"fred": ["We moved."]}, ["It was hard.", "We stayed."])) as split, \
                patch.object(fvr, "all_persona_turns", return_value=["We moved.", "It was hard.", "We stayed."]):
            text, _ = fvr.persona_text("ana_lopez", half)
        return text, split

    def test_holdout_half_is_the_persona_turns_the_style_never_saw(self):
        text, split = self._text("holdout")
        self.assertEqual(text, "It was hard. We stayed.")
        self.assertEqual(split.call_args.kwargs, {"holdout": True})

    def test_all_uses_every_persona_turn(self):
        text, _ = self._text("all")
        self.assertEqual(text, "We moved. It was hard. We stayed.")


if __name__ == "__main__":
    unittest.main()
