"""Generate a short sample MP4 with spoken English for pipeline smoke tests."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.models.tts import SileroTTSEngine  # noqa: E402


def main() -> None:
    sample_dir = ROOT / "storage" / "samples"
    sample_dir.mkdir(parents=True, exist_ok=True)
    wav = sample_dir / "sample_en.wav"
    mp4 = sample_dir / "sample_en.mp4"

    eng = SileroTTSEngine("en")
    eng.synthesize(
        "Hello, this is a short test for the dubbing studio pipeline.",
        "en",
        str(wav),
    )
    eng.unload()

    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "lavfi",
        "-i",
        "color=c=0x1a2332:s=640x360:d=6",
        "-i",
        str(wav),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-shortest",
        str(mp4),
    ]
    subprocess.run(cmd, check=True)
    print(f"Wrote {mp4} ({mp4.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
