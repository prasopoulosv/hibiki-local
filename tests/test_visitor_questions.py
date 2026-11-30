"""What the chat page offers visitors who don't know what to ask: starter questions
before the first one, and suggestions as they type (client/src/suggestions.js)."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from hibiki import config, personas  # noqa: E402

FRED = REPO / "service" / "data" / "fred_hirasuna" / "visitor_questions.json"


class SettingsTests(unittest.TestCase):
    def test_the_page_gets_the_personas_starters_and_suggestions(self):
        with patch.object(personas, "active", lambda: ("fred_hirasuna", {"name": "Fred Hirasuna"})):
            settings = config.client_settings()
        shipped = json.loads(FRED.read_text(encoding="utf-8"))
        self.assertEqual(settings["STARTER_QUESTIONS"], shipped["starters"])
        self.assertEqual(settings["SUGGESTED_QUESTIONS"], shipped["suggestions"])

    def test_a_persona_without_them_gets_none(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(personas, "data_dir", lambda persona: Path(tmp)):
            self.assertEqual(personas.visitor_questions("someone"), {"starters": [], "suggestions": []})

    def test_a_broken_file_gets_none(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(personas, "data_dir", lambda persona: Path(tmp)):
            (Path(tmp) / "visitor_questions.json").write_text('{"starters": "not a list"')
            self.assertEqual(personas.visitor_questions("someone"), {"starters": [], "suggestions": []})

    def test_freds_questions_fit_the_question_box(self):
        shipped = json.loads(FRED.read_text(encoding="utf-8"))
        self.assertTrue(3 <= len(shipped["starters"]) <= 6)
        for question in shipped["starters"] + shipped["suggestions"]:
            self.assertLessEqual(len(question), 500, question)
        # Every starter can also be found by typing.
        self.assertLessEqual(set(shipped["starters"]), set(shipped["suggestions"]))


@unittest.skipUnless(shutil.which("node"), "needs Node.js to run the page's code")
class MatchingTests(unittest.TestCase):
    QUESTIONS = json.loads(FRED.read_text(encoding="utf-8"))["suggestions"]

    def match(self, text, limit=5):
        script = (f"import {{ matchSuggestions }} from {json.dumps((REPO / 'client/src/suggestions.js').as_uri())};"
                  f"console.log(JSON.stringify(matchSuggestions({json.dumps(text)}, {json.dumps(self.QUESTIONS)}, {limit})));")
        result = subprocess.run(["node", "--input-type=module", "-e", script], capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def test_a_word_finds_the_questions_about_it(self):
        self.assertEqual(self.match("pearl"), ["How did you feel when Pearl Harbor happened?"])
        found = self.match("chick")
        self.assertEqual(set(found), {"What exactly is chick sexing?", "How did the chick-sexing business make money?"})

    def test_the_word_being_typed_can_be_unfinished(self):
        self.assertIn("What made Minnesota different from California during the war?", self.match("minne"))

    def test_small_words_dont_have_to_match(self):
        self.assertIn("How did you feel when Pearl Harbor happened?", self.match("how did you feel about pearl"))

    def test_question_words_alone_match_how_questions_start(self):
        found = self.match("where")
        self.assertTrue(found)
        self.assertTrue(all(question.startswith("Where") for question in found), found)

    def test_nothing_until_there_is_something_to_go_on(self):
        self.assertEqual(self.match(""), [])
        self.assertEqual(self.match("w"), [])
        self.assertEqual(self.match("zzzz"), [])

    def test_a_question_typed_in_full_isnt_offered_again(self):
        self.assertNotIn("Who are you?", self.match("Who are you?"))

    def test_at_most_a_few_at_a_time(self):
        self.assertLessEqual(len(self.match("what", limit=5)), 5)


class AddPersonaTests(unittest.TestCase):
    def test_on_this_computer_the_voices_menu_can_add_a_persona(self):
        with patch.dict(os.environ, {"HIBIKI_HOSTED": ""}):
            self.assertEqual(config.client_settings()["ADD_PERSONA_URL"], f"{config.APP_URL}/#persona")

    def test_visitors_to_the_hosted_page_cant(self):
        with patch.dict(os.environ, {"HIBIKI_HOSTED": "1"}):
            self.assertEqual(config.client_settings()["ADD_PERSONA_URL"], "")


if __name__ == "__main__":
    unittest.main()
