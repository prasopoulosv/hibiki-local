"""The OpenRouter picker lists free models that can turn text into text."""

import io
import json
import unittest
from unittest.mock import patch

from hibiki import openrouter


class OpenRouterCatalogueTests(unittest.TestCase):
    def test_catalogue_keeps_only_named_free_text_models(self):
        text = {"input_modalities": ["text"], "output_modalities": ["text"]}
        audio = {**text, "output_modalities": ["audio"]}
        catalogue = {"data": [
            {"id": "openrouter/free", "architecture": text},
            {"id": "example/paid", "architecture": text},
            {"id": "example/audio:free", "architecture": audio},
            {"id": "example/z:free", "name": "Z model", "architecture": text},
            {"id": "example/a:free", "name": "A model", "architecture": text},
            {"id": "example/broken:free", "architecture": {"input_modalities": 1}},
        ]}
        with patch.object(openrouter.urllib.request, "urlopen", return_value=io.BytesIO(json.dumps(catalogue).encode())) as request:
            self.assertEqual(openrouter.free_models(), [
                {"id": "example/a:free", "name": "A model"},
                {"id": "example/z:free", "name": "Z model"},
            ])
        request.assert_called_once_with(openrouter.MODELS_URL, timeout=8)
