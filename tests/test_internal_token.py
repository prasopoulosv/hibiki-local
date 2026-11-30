"""Hibiki's parts show each other a secret, so a web page or another program on this
computer can't use the ones only Hibiki calls (service/core/local_access.py). The
launcher makes it and hands it to every part it starts."""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from hibiki import config, env, procs  # noqa: E402

VARIABLE = "HIBIKI_INTERNAL_TOKEN"


class InternalTokenTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        patcher = patch.object(config, "ENV_FILE", Path(tmp.name) / ".env")
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_setup_saves_one_with_the_other_settings(self):
        env.ensure_defaults()
        token = env.read().get(VARIABLE, "")
        self.assertGreaterEqual(len(token), 32)
        env.ensure_defaults()
        self.assertEqual(env.read()[VARIABLE], token)  # kept, so parts left running still match

    def test_every_part_gets_the_saved_one(self):
        with patch.dict(os.environ, {VARIABLE: "saved-secret"}):
            self.assertEqual(procs.child_environment()[VARIABLE], "saved-secret")

    def test_an_install_from_before_still_gets_one(self):
        # No secret in .env yet: every part this launcher starts gets the same one.
        with patch.dict(os.environ, {VARIABLE: ""}):
            first, second = procs.child_environment()[VARIABLE], procs.child_environment()[VARIABLE]
        self.assertGreaterEqual(len(first), 32)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
