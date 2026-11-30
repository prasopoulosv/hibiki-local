"""Tests for reading the persona's own words out of Document DB chunks."""

from __future__ import annotations

import unittest

from core.persona_text import (
    PersonaSentence,
    count_phrase,
    has_form,
    persona_sentences,
    persona_turns,
    restrict_to,
    split_turns,
)
from core.speakers import speaker_map

CHUNKS = [
    {"source": "s2", "text": "IT: And after? FH: Of course it was hard for all of us then. I don't remember that at all."},
    {"source": "s1", "text": "IT: Well, what happened then? FH: I think we moved out to the valley after that."},
    # The same persona turn again, as when chunks overlap: it counts once.
    {"source": "s3", "text": "IT: Say that again? FH: I think we moved out to the valley after that."},
]


class PersonaTurnsTests(unittest.TestCase):
    def test_persona_turns_only_in_source_order_each_once(self):
        self.assertEqual(persona_turns(CHUNKS), [
            "I think we moved out to the valley after that.",
            "Of course it was hard for all of us then. I don't remember that at all.",
        ])

    def test_sentences_carry_their_turn(self):
        self.assertEqual(persona_sentences(CHUNKS), [
            PersonaSentence(0, "I think we moved out to the valley after that."),
            PersonaSentence(1, "Of course it was hard for all of us then."),
            PersonaSentence(1, "I don't remember that at all."),
        ])

    def test_unlabeled_chunks_are_one_turn_each(self):
        chunks = [{"source": "a", "text": "We moved. It was hard."}, {"source": "b", "text": "Then we stayed."}]
        self.assertEqual([(s.turn, s.text) for s in persona_sentences(chunks)],
                         [(0, "We moved."), (0, "It was hard."), (1, "Then we stayed.")])

    def test_any_persona_labels_work(self):
        speakers = speaker_map({"persona": ["ANA LOPEZ"], "interviewer": ["INTERVIEWER"]}, "Ana Lopez")
        chunks = [{"source": "a", "text": "INTERVIEWER: Why then? ANA LOPEZ: Oh, the work was there, you know."}]
        self.assertEqual(persona_turns(chunks, speakers), ["Oh, the work was there, you know."])


class HoldOutSplitTests(unittest.TestCase):
    def test_every_other_turn_is_held_out(self):
        turns = [f"Turn number {i} has some words." for i in range(40)]
        build, held = split_turns(turns)
        self.assertEqual((build, held), (turns[0::2], turns[1::2]))

    def test_few_turns_are_split_by_sentence(self):
        # Transcripts without speaker labels arrive as one turn per file.
        self.assertEqual(split_turns(["Well, we moved. It was hard.", "Then we stayed. That was that."]),
                         (["Well, we moved.", "Then we stayed."], ["It was hard.", "That was that."]))

    def test_restrict_to_keeps_the_sentences_found_in_the_given_turns(self):
        kept = restrict_to(persona_sentences(CHUNKS), ["I think we moved out to the valley after that."])
        self.assertEqual([s.text for s in kept], ["I think we moved out to the valley after that."])

    def test_restrict_to_ignores_case_spacing_and_curly_apostrophes(self):
        sentences = [PersonaSentence(0, "I don\u2019t   remember that at all.")]
        self.assertEqual(restrict_to(sentences, ["i DON'T remember that at all."]), sentences)


class FormTests(unittest.TestCase):
    def test_capitalized_forms_count_only_at_sentence_start(self):
        self.assertTrue(has_form("Now, we used to have many more of them.", ["Now"]))
        self.assertFalse(has_form("There are only a few of them now.", ["Now"]))

    def test_i_forms_and_lowercase_forms_match_anywhere(self):
        self.assertTrue(has_form("Well, I think so.", ["I think"]))
        self.assertTrue(has_form("We stayed, you know.", ["you know"]))
        self.assertFalse(has_form("We stayed there.", ["you know"]))

    def test_curly_apostrophes_match_straight_forms(self):
        self.assertTrue(has_form("I don’t know.", ["don't"]))

    def test_clitic_forms_match_after_a_word(self):
        self.assertTrue(has_form("That's how it was.", ["'s"]))
        self.assertTrue(has_form("That’s how it was.", ["'s"]))
        self.assertTrue(has_form("I'm sure of it.", ["'m"]))
        self.assertFalse(has_form("It is his and hers.", ["'s"]))

    def test_count_phrase_respects_word_edges(self):
        self.assertEqual(count_phrase("oh", "oh, though oh"), 2)


if __name__ == "__main__":
    unittest.main()
