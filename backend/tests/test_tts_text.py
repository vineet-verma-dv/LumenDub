"""Unit tests for Silero text preparation (no GPU required)."""

from __future__ import annotations

import sys
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))

from app.models.tts import prepare_tts_text  # noqa: E402


def test_english_rejects_empty():
    cleaned, reason = prepare_tts_text("!!!", "en")
    assert cleaned == ""
    assert reason


def test_english_ok():
    cleaned, _ = prepare_tts_text("Hello world", "en")
    assert "Hello" in cleaned
    assert cleaned.endswith(".")


def test_hindi_devanagari_is_romanized():
    cleaned, warning = prepare_tts_text("नमस्ते", "hi")
    assert cleaned
    assert not any("\u0900" <= ch <= "\u097F" for ch in cleaned)
    assert warning
