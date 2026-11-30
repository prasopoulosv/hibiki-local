"""The launcher's port choices (HIBIKI_<NAME>_PORT) override the config files, so
a port another program holds doesn't stop the Service or Generation.

    .venv/bin/python -m unittest eval.test_ports_config

Generation's loader is tested here too: it needs only PyYAML, which this
environment has, while Generation's own environment needs a GPU stack.
"""

from __future__ import annotations

import importlib.util
import os
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

from utils.config_loader import load_config, resolve_config

REPO = Path(__file__).resolve().parents[2]
PORTS = {"HIBIKI_SERVICE_PORT": "5012", "HIBIKI_SERVICE_GENERATION_PORT": "8010", "HIBIKI_GENERATION_PORT": "8012"}


def without_launcher():
    return patch.dict(os.environ, {name: "" for name in PORTS})


class ServicePortTests(unittest.TestCase):
    def test_the_launchers_ports_win(self):
        with patch.dict(os.environ, PORTS):
            cfg = resolve_config(load_config())
        self.assertEqual(cfg["API_CLIENT_PORT"], 5012)
        self.assertEqual(cfg["API_GENERATION_PORT"], 8010)
        self.assertEqual(cfg["GENERATION_PIPELINE_URL"], "http://127.0.0.1:8012")

    def test_without_the_launcher_the_file_decides(self):
        with without_launcher():
            cfg = resolve_config(load_config())
        self.assertEqual(cfg["API_CLIENT_PORT"], 5002)
        self.assertEqual(cfg["API_GENERATION_PORT"], 8000)
        self.assertEqual(cfg["GENERATION_PIPELINE_URL"], "http://127.0.0.1:8002")


class GenerationPortTests(unittest.TestCase):
    def setUp(self):
        spec = importlib.util.spec_from_file_location("generation_config_loader",
                                                      REPO / "generation" / "utils" / "config_loader.py")
        self.loader = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.loader)
        self.file = yaml.safe_load((REPO / "generation" / "config" / "config.yaml").read_text(encoding="utf-8"))

    def test_the_launchers_ports_win(self):
        with patch.dict(os.environ, PORTS):
            cfg = self.loader.resolve_config(self.file)
        self.assertEqual(cfg["API_PORT"], 8012)
        self.assertEqual(cfg["SERVICE_GENERATION_API_URL"], "http://127.0.0.1:8010/upload-service-entry/")
        self.assertEqual(cfg["SERVICE_GENERATION_API_URL_2"], "http://127.0.0.1:8010/exists-similar-entry/")

    def test_without_the_launcher_the_file_decides(self):
        with without_launcher():
            cfg = self.loader.resolve_config(self.file)
        self.assertEqual(cfg["API_PORT"], 8002)
        self.assertEqual(cfg["SERVICE_GENERATION_API_URL"], "http://127.0.0.1:8000/upload-service-entry/")


if __name__ == "__main__":
    unittest.main()
