"""Shared model engine interfaces and GPU memory helpers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

from app.core.logging import get_logger
from app.core.system_info import resolve_device

logger = get_logger(__name__)


def release_cuda() -> None:
    """Light CUDA cache clear. Prefer offload_vram() between heavy pipeline stages."""
    try:
        from app.models.vram import offload_vram

        offload_vram(reason="release_cuda", rounds=2)
    except Exception as exc:  # noqa: BLE001
        logger.warning("cuda_release_failed", error=str(exc))
        try:
            import gc

            import torch

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass


def peak_vram_mb() -> Optional[float]:
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        return round(torch.cuda.max_memory_allocated() / (1024**2), 1)
    except Exception:  # noqa: BLE001
        return None


class ASREngine(ABC):
    @abstractmethod
    def load(self) -> None: ...

    @abstractmethod
    def unload(self) -> None: ...

    @abstractmethod
    def transcribe(self, audio_path: str, language: Optional[str] = None) -> Dict[str, Any]: ...


class TranslationEngine(ABC):
    @abstractmethod
    def load(self) -> None: ...

    @abstractmethod
    def unload(self) -> None: ...

    @abstractmethod
    def translate(
        self, texts: List[str], source_lang: str, target_lang: str
    ) -> List[str]: ...


class TTSEngine(ABC):
    @abstractmethod
    def load(self) -> None: ...

    @abstractmethod
    def unload(self) -> None: ...

    @abstractmethod
    def synthesize(
        self,
        text: str,
        language: str,
        output_path: str,
        speaker_wav: Optional[str] = None,
    ) -> Dict[str, Any]: ...


class LipSyncEngine(ABC):
    @abstractmethod
    def load(self) -> None: ...

    @abstractmethod
    def unload(self) -> None: ...

    @abstractmethod
    def sync(
        self, video_path: str, audio_path: str, output_path: str, **kwargs: Any
    ) -> Dict[str, Any]: ...


def get_compute_device() -> str:
    return resolve_device()
