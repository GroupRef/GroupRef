import importlib.util
import io
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location(
    "transport", Path(__file__).resolve().parents[1] / "vlm/runner/client.py"
)
client = importlib.util.module_from_spec(spec)
spec.loader.exec_module(client)


class FakeOpener:
    def __init__(self, model):
        self.model = model
        self.payload = None

    def open(self, req, timeout):
        self.payload = json.loads(req.data)
        return io.BytesIO(
            json.dumps(
                {
                    "model": self.model,
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {"content": '{"ratings": []}'},
                        }
                    ],
                }
            ).encode()
        )


class Transport(unittest.TestCase):
    def test_request_and_wrong_model(self):
        client.configure({"reasoning_effort": "low"})
        with patch.dict(
            os.environ,
            EVAL_API_URL="https://example.invalid/v1/chat/completions",
            EVAL_API_KEY="test-only",
        ):
            mock = FakeOpener("gpt-5.5")
            with patch.object(client.urllib.request, "build_opener", return_value=mock):
                raw, _, _ = client.chat("gpt-5.5", [])
                self.assertEqual(json.loads(raw), {"ratings": []})
                self.assertEqual(mock.payload["reasoning_effort"], "low")
                self.assertNotIn("temperature", mock.payload)
            with patch.object(
                client.urllib.request,
                "build_opener",
                return_value=FakeOpener("other-model"),
            ):
                with self.assertRaises(client.APIError):
                    client.chat("gpt-5.5", [])
