"""faster-whisper ASR adapter."""

from __future__ import annotations

import time
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

from app.core.config import get_settings
from app.core.logging import get_logger
from app.models.base import ASREngine, get_compute_device, peak_vram_mb, release_cuda

logger = get_logger(__name__)

MODEL_MAP = {
    "faster-whisper-large-v3-turbo": "deepdml/faster-whisper-large-v3-turbo-ct2",
    "faster-whisper-large-v3": "Systran/faster-whisper-large-v3",
    "faster-whisper-medium": "Systran/faster-whisper-medium",
    "faster-whisper-small": "Systran/faster-whisper-small",
}


class FasterWhisperASR(ASREngine):
    def __init__(self, model_id: Optional[str] = None):
        settings = get_settings()
        self.model_id = model_id or settings.asr_model
        self.hf_id = MODEL_MAP.get(self.model_id, self.model_id)
        self._model = None
        self.device = get_compute_device()
        self.compute_type = "float16" if (self.device == "cuda" and settings.use_fp16) else "int8"
        if self.device == "cpu":
            self.compute_type = "int8"

    def load(self) -> None:
        if self._model is not None:
            return
        from faster_whisper import WhisperModel

        settings = get_settings()
        download_root = str(settings.models_path / "whisper")
        Path(download_root).mkdir(parents=True, exist_ok=True)
        logger.info(
            "asr_loading",
            model=self.hf_id,
            device=self.device,
            compute_type=self.compute_type,
        )
        t0 = time.perf_counter()
        self._model = WhisperModel(
            self.hf_id,
            device=self.device,
            compute_type=self.compute_type,
            download_root=download_root,
        )
        logger.info("asr_loaded", seconds=round(time.perf_counter() - t0, 2))

    def unload(self) -> None:
        self._model = None
        from app.models.vram import offload_vram

        offload_vram(reason="asr_unload", rounds=2)

    def transcribe(self, audio_path: str, language: Optional[str] = None) -> Dict[str, Any]:
        self.load()
        assert self._model is not None
        lang = None if not language or language == "auto" else language
        t0 = time.perf_counter()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
        except Exception:  # noqa: BLE001
            pass

        # Hindi needs a stronger decode; English stays fast/accurate with lighter settings
        is_hi = (lang or "").lower().startswith("hi")
        transcribe_kwargs: Dict[str, Any] = {
            "language": lang,
            "beam_size": 8 if is_hi else 5,
            "vad_filter": True,
            "word_timestamps": False,
            "condition_on_previous_text": True,
            "patience": 1.2 if is_hi else 1.0,
            "temperature": 0.0 if is_hi else (0.0, 0.2, 0.4),
        }
        if is_hi:
            # Biases decoding toward Hindi orthography / conversational speech
            transcribe_kwargs["initial_prompt"] = (
                "यह एक हिंदी वार्तालाप है। स्पष्ट शब्दों में बातचीत।"
            )
        segments_iter, info = self._model.transcribe(audio_path, **transcribe_kwargs)
        segments = []
        for seg in segments_iter:
            text = (seg.text or "").strip()
            if not text:
                continue
            segments.append(
                {
                    "id": str(uuid.uuid4()),
                    "start": float(seg.start),
                    "end": float(seg.end),
                    "text": text,
                }
            )
        result = {
            "language": info.language,
            "language_probability": float(getattr(info, "language_probability", 0) or 0),
            "segments": segments,
            "model": self.model_id,
            "duration_ms": int((time.perf_counter() - t0) * 1000),
            "peak_vram_mb": peak_vram_mb(),
        }
        logger.info(
            "asr_done",
            language=result["language"],
            segments=len(segments),
            ms=result["duration_ms"],
            peak_vram_mb=result["peak_vram_mb"],
        )
        return result


def get_asr_engine(model_id: Optional[str] = None) -> ASREngine:
    return FasterWhisperASR(model_id)
