# Environment diagnostics

Updated: 2026-10-15 (recovery pass)

## Hardware

| Item | Detected |
|------|----------|
| GPU | NVIDIA RTX A4000 |
| VRAM | ~16 GB (pipeline tuned for 6–8 GB safety) |
| System RAM | ~20 GB |

## Software

| Tool | Notes |
|------|-------|
| Python | 3.11 + backend `.venv` |
| PyTorch | CUDA build required for GPU path |
| Node.js | 20.x (portable under `major-project/.tools` if needed) |
| FFmpeg / FFprobe | Required on PATH or under `.tools/ffmpeg` |

## Default models (recovery)

| Stage | Model | Notes |
|-------|-------|-------|
| ASR | `faster-whisper-small` | Lighter VRAM; turbo optional on 16GB |
| Translation | Helsinki Opus-MT hi→en | Primary language pair |
| TTS | `silero-tts` | Default clarity; OpenVoice only if voice preserve |
| Lip-sync | Wav2Lip GAN | 640p, 3s chunks, batch 4 |

## Known limitations

- Coqui XTTS-v2 needs MSVC on Windows — not installed by default.
- Wav2Lip needs a visible face; otherwise the job fails (no silent audio-replace when lip-sync is selected).
- Silero English is intelligible but not studio-grade; OpenVoice preserve can reduce clarity.
- LatentSync / high-VRAM face models are not used (~18GB+).

## Run

See project root `README.md` and PowerShell scripts under `scripts/`.
