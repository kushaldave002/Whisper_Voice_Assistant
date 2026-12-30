"""Run the real ASGI routes with model loading and inference replaced."""
import importlib
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch
from urllib.parse import unquote

from fastapi.testclient import TestClient

modules = {name: MagicMock() for name in
           ("numpy", "soundfile", "torch", "whisper", "kokoro", "transformers")}
modules["torch"].cuda.is_available.return_value = False
with patch.dict("sys.modules", modules):
    api = importlib.import_module("app")


class Routes(unittest.TestCase):
    def setUp(self):
        # Do not enter the lifespan, which downloads models.
        self.client = TestClient(api.app)
        self.addCleanup(self.client.close)
        self.decoder = MagicMock(return_value=[0.1])
        decoder = patch.object(api.whisper, "load_audio", self.decoder)
        decoder.start()
        self.addCleanup(decoder.stop)

    def upload(self, data, route="/transcribe"):
        return self.client.post(route, files={"audio": ("sample.wav", data)})

    def test_home(self):
        self.assertIn("Whisper Voice Assistant", self.client.get("/").text)

    def test_health_before_startup(self):
        self.assertFalse(self.client.get("/health").json()["ready"])

    def test_missing(self):
        self.assertEqual(self.client.post("/talk").status_code, 422)

    def test_empty(self):
        self.assertEqual(self.upload(b"").status_code, 400)
        self.decoder.assert_not_called()

    def test_limit(self):
        with patch.object(api, "MAX_UPLOAD_BYTES", 65536):
            self.assertEqual(self.upload(b"x" * 65537, "/talk").status_code, 413)
            self.decoder.assert_not_called()
            with patch.object(api, "transcribe", return_value="hello"):
                response = self.upload(b"x" * 65536)
            self.assertEqual(response.json()["text"], "hello")
            self.assertIsInstance(response.json()["stt_ms"], int)
            self.assertFalse(Path(self.decoder.call_args.args[0]).exists())

    def test_decode_failure(self):
        self.decoder.side_effect = RuntimeError("internal decoder details")
        response = self.upload(b"bad")
        self.assertEqual(response.status_code, 400)
        self.assertNotIn("internal", response.text)
        self.assertFalse(Path(self.decoder.call_args.args[0]).exists())

    def test_no_samples(self):
        self.decoder.return_value = []
        self.assertEqual(self.upload(b"x").status_code, 400)

    def test_talk(self):
        with patch.object(api, "transcribe", return_value="café?"), \
             patch.object(api, "reply", return_value="Yes!"), \
             patch.object(api, "speak", return_value=b"RIFF"):
            response = self.upload(b"x", "/talk")
        self.assertEqual(response.content, b"RIFF")
        self.assertEqual(response.headers["content-type"], "audio/wav")
        self.assertEqual(unquote(response.headers["x-transcript"]), "café?")
        self.assertEqual(unquote(response.headers["x-reply"]), "Yes!")
        self.assertIn("tts=", response.headers["x-latency-ms"])

    def test_silence_skips_llm(self):
        with patch.object(api, "transcribe", return_value=""), \
             patch.object(api, "reply") as reply, \
             patch.object(api, "speak", return_value=b"RIFF") as speak:
            self.assertEqual(self.upload(b"x", "/talk").status_code, 200)
        reply.assert_not_called()
        speak.assert_called_once_with("Sorry, I didn't catch that.")

    def test_transcription_only_lifecycle(self):
        with patch.object(api, "TRANSCRIBE_ONLY", True), patch.object(
            api.whisper, "load_model"
        ) as load, patch.object(api, "transcribe", return_value="hello"):
            with TestClient(api.app) as client:
                load.assert_called_once_with(api.WHISPER_MODEL, device=api.DEVICE)
                self.assertEqual(set(api.M), {"stt"})
                status = client.get("/health").json()
                self.assertTrue(status["transcribe_only"])
                self.assertTrue(status["ready"])
                self.assertIsNone(status["llm"])
                self.assertEqual(self.upload(b"x", "/talk").status_code, 503)
                self.decoder.assert_not_called()
                self.assertEqual(self.upload(b"x").json()["text"], "hello")
            self.assertEqual(api.M, {})
