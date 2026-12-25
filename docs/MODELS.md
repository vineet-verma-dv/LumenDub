# Model licences and setup

Authoritative registry: `models/registry.json`.

## Defaults used in this build

| Stage | Model | Licence | Commercial? |
|-------|-------|---------|-------------|
| ASR | faster-whisper large-v3-turbo (`deepdml/faster-whisper-large-v3-turbo-ct2`) | MIT | Yes |
| Translation | Helsinki-NLP Opus-MT hi↔en | Apache-2.0 (verify model card) | Yes (typical) |
| Translation alt | facebook/nllb-200-distilled-600M | CC-BY-NC 4.0 | **No** (non-commercial) |
| TTS default | Silero TTS | Silero licence (permissive research/commercial-friendly; verify) | Check card |
| TTS optional | Coqui XTTS-v2 | Coqui Public Model License (CPML) | **Non-commercial** unless licensed |
| Lip-sync | Wav2Lip GAN | Research weights — verify before commercial use | Usually restricted |
| Not selected | LatentSync 1.6 | — | Published ~18 GB VRAM minimum; A4000 has 16 GB |

## Download behaviour

- Whisper / Opus-MT / Silero download on first use into `models/whisper`, `models/huggingface`, `models/torch`.
- Wav2Lip: run `scripts/setup_wav2lip.ps1`, then place `wav2lip_gan.pth` in `models/wav2lip/checkpoints/`.
- XTTS: `pip install TTS==0.22.0` inside the backend venv (heavy).

## Voice cloning consent

XTTS voice conditioning requires the UI consent checkbox. The app never claims a verified speaker identity.
