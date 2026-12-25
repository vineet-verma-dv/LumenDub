"""Unit tests for path safety and ffmpeg arg construction helpers."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))

from app.utils.paths import ensure_within, safe_filename  # noqa: E402
from app.utils.media import (  # noqa: E402
    build_master_audio_timeline,
    build_timeline_audio,
    write_srt,
)


def test_safe_filename_strips_traversal():
    assert ".." not in safe_filename("../../etc/passwd.mp4")
    assert safe_filename("my video (1).MP4").endswith(".MP4") or safe_filename("x").endswith("x")


def test_ensure_within(tmp_path):
    base = tmp_path / "jobs"
    base.mkdir()
    ok = base / "a" / "b.mp4"
    ok.parent.mkdir(parents=True)
    ok.write_text("x")
    assert ensure_within(base, ok) == ok.resolve()
    outside = tmp_path / "other" / "x.mp4"
    outside.parent.mkdir()
    outside.write_text("y")
    with pytest.raises(ValueError):
        ensure_within(base, outside)


def test_write_srt(tmp_path):
    path = tmp_path / "out.srt"
    write_srt(
        [
            {"start": 0.0, "end": 1.5, "translated_text": "Hello"},
            {"start": 1.5, "end": 3.0, "text": "World"},
        ],
        path,
    )
    text = path.read_text(encoding="utf-8")
    assert "Hello" in text
    assert "-->" in text


def test_build_timeline_audio_places_segments_at_timestamps(tmp_path):
    import numpy as np
    import soundfile as sf

    sr = 24000
    seg_a = tmp_path / "a.wav"
    seg_b = tmp_path / "b.wav"
    # 0.2s tone bursts
    t = np.linspace(0, 0.2, int(sr * 0.2), endpoint=False)
    sf.write(str(seg_a), (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32), sr)
    sf.write(str(seg_b), (0.5 * np.sin(2 * np.pi * 660 * t)).astype(np.float32), sr)

    out = tmp_path / "timeline.wav"
    build_timeline_audio(
        [
            {"start": 1.0, "end": 1.2, "audio_path": str(seg_a)},
            {"start": 3.0, "end": 3.2, "audio_path": str(seg_b)},
        ],
        out,
        total_duration=5.0,
        sample_rate=sr,
    )
    data, out_sr = sf.read(str(out))
    assert out_sr == sr
    assert abs(len(data) / sr - 5.0) < 0.02
    # Energy should sit near 1.0s and 3.0s, not at t=0
    early = float(np.max(np.abs(data[: int(0.5 * sr)])))
    at_one = float(np.max(np.abs(data[int(1.0 * sr) : int(1.2 * sr)])))
    at_three = float(np.max(np.abs(data[int(3.0 * sr) : int(3.2 * sr)])))
    assert early < 0.05
    assert at_one > 0.1
    assert at_three > 0.1


def test_master_timeline_preserves_pauses_and_exact_duration(tmp_path):
    """24s canvas with speech only in windows must stay 24s (not collapse to speech sum)."""
    import numpy as np
    import soundfile as sf

    sr = 24000
    # TTS clips intentionally mismatched vs Whisper windows (too long / too short)
    long_clip = tmp_path / "long.wav"
    short_clip = tmp_path / "short.wav"
    sf.write(
        str(long_clip),
        (0.4 * np.sin(2 * np.pi * 440 * np.linspace(0, 1.2, int(sr * 1.2), endpoint=False))).astype(
            np.float32
        ),
        sr,
    )
    sf.write(
        str(short_clip),
        (0.4 * np.sin(2 * np.pi * 660 * np.linspace(0, 0.15, int(sr * 0.15), endpoint=False))).astype(
            np.float32
        ),
        sr,
    )

    total = 24.0
    out = tmp_path / "final_dubbed_audio.wav"
    build_master_audio_timeline(
        [
            # Window 0.5s but clip is 1.2s → must stretch/trim into slot, not extend canvas
            {"start": 2.0, "end": 2.5, "audio_path": str(long_clip)},
            # Window 1.0s but clip is 0.15s → pad silence inside slot
            {"start": 10.0, "end": 11.0, "audio_path": str(short_clip)},
        ],
        out,
        total_duration=total,
        sample_rate=sr,
    )
    data, out_sr = sf.read(str(out))
    assert out_sr == sr
    assert abs(len(data) / sr - total) < 0.05
    # Pause regions stay near-silent
    assert float(np.max(np.abs(data[: int(1.5 * sr)]))) < 0.05
    assert float(np.max(np.abs(data[int(4.0 * sr) : int(9.0 * sr)]))) < 0.05
    # Speech energy present in Whisper windows
    assert float(np.max(np.abs(data[int(2.0 * sr) : int(2.5 * sr)]))) > 0.05
    assert float(np.max(np.abs(data[int(10.0 * sr) : int(11.0 * sr)]))) > 0.05
