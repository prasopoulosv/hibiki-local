"""Check that a preview cannot report DirectML success after falling back."""

import unittest
from pathlib import Path
from unittest.mock import patch

import preview


class DirectMLTests(unittest.TestCase):
    def test_the_session_disables_cpu_fallback_and_uses_the_requested_adapter(self):
        with patch.object(preview.ort, "get_available_providers", return_value=["DmlExecutionProvider"]), \
             patch.object(preview.ort, "SessionOptions") as options, \
             patch.object(preview.ort, "InferenceSession") as create:
            create.return_value.get_providers.return_value = ["DmlExecutionProvider"]
            preview._session(Path("model.onnx"), Path("."), "directml", 1)

        self.assertEqual(create.call_args.kwargs["providers"], [("DmlExecutionProvider", {"device_id": 1})])
        options.return_value.add_session_config_entry.assert_called_once_with("session.disable_cpu_ep_fallback", "1")
        create.return_value.disable_fallback.assert_called_once()

    def test_profile_requires_directml_work_and_rejects_cpu_work(self):
        gpu = {"args": {"provider": "DmlExecutionProvider"}}
        cpu = {"args": {"provider": "CPUExecutionProvider"}}
        self.assertEqual(preview._providers([{}, gpu], "directml"), {"DmlExecutionProvider": 1})
        for events in ([], [cpu], [cpu, gpu]):
            with self.subTest(events=events), self.assertRaisesRegex(RuntimeError, "did not verify DirectML"):
                preview._providers(events, "directml")
