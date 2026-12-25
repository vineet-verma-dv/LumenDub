"""Adapter interface tests with mocked backends — marked as mocked."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))

from app.models.base import ASREngine, LipSyncEngine, TranslationEngine, TTSEngine  # noqa: E402
from app.models.lipsync import AudioReplaceEngine  # noqa: E402


class MockASR(ASREngine):
    def load(self) -> None:
        return

    def unload(self) -> None:
        return

    def transcribe(self, audio_path: str, language: Optional[str] = None) -> Dict[str, Any]:
        return {
            "language": "hi",
            "segments": [{"id": "1", "start": 0.0, "end": 1.0, "text": "नमस्ते"}],
            "model": "mock-asr",
        }


class MockMT(TranslationEngine):
    def load(self) -> None:
        return

    def unload(self) -> None:
        return

    def translate(self, texts: List[str], source_lang: str, target_lang: str) -> List[str]:
        return ["Hello" for _ in texts]


class MockTTS(TTSEngine):
    def load(self) -> None:
        return

    def unload(self) -> None:
        return

    def synthesize(
        self, text: str, language: str, output_path: str, speaker_wav: Optional[str] = None
    ) -> Dict[str, Any]:
        Path(output_path).write_bytes(b"RIFF")
        return {"path": output_path, "duration": 1.0, "model": "mock-tts"}


@pytest.mark.mocked
def test_mock_asr_mt_tts_chain(tmp_path):
    asr = MockASR()
    mt = MockMT()
    tts = MockTTS()
    tr = asr.transcribe("x.wav")
    outs = mt.translate([s["text"] for s in tr["segments"]], "hi", "en")
    assert outs[0] == "Hello"
    out = tmp_path / "a.wav"
    meta = tts.synthesize(outs[0], "en", str(out))
    assert out.exists()
    assert meta["model"] == "mock-tts"


@pytest.mark.mocked
def test_audio_replace_engine_flags_no_lipsync(tmp_path, monkeypatch):
    engine = AudioReplaceEngine()

    def fake_mux(video_path, audio_path, output_path, **kwargs):
        Path(output_path).write_bytes(b"fake")
        return Path(output_path)

    monkeypatch.setattr("app.models.lipsync.mux_video_audio", fake_mux)
    result = engine.sync("v.mp4", "a.wav", str(tmp_path / "o.mp4"))
    assert result["lipsync_applied"] is False
    assert "warning" in result
