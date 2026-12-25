"""VoxCPM TTS adapter — OpenBMB VoxCPM2 (2B) + VoxCPM1.5 (~0.6B)."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Dict, Optional

# Windows often lacks symlink privilege (WinError 1314). Force real file copies.
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from app.core.config import get_settings
from app.core.logging import get_logger
from app.models.base import TTSEngine, get_compute_device, peak_vram_mb

logger = get_logger(__name__)

# User-facing ids → Hugging Face repos
# VoxCPM1.5 is the current ~0.6B-class backbone (zh/en); VoxCPM2 is the 2B multilingual model.
MODEL_MAP = {
    "voxcpm": "openbmb/VoxCPM2",
    "voxcpm2": "openbmb/VoxCPM2",
    "voxcpm-2b": "openbmb/VoxCPM2",
    "voxcpm-2": "openbmb/VoxCPM2",
    "voxcpm1.5": "openbmb/VoxCPM1.5",
    "voxcpm-1.5": "openbmb/VoxCPM1.5",
    "voxcpm-0.6b": "openbmb/VoxCPM1.5",
    "voxcpm0.6b": "openbmb/VoxCPM1.5",
}

# VoxCPM2: 30 languages (no language tag required). VoxCPM1.5: zh/en only.
VOXCPM2_LANGS = {
    "ar",
    "my",
    "zh",
    "da",
    "nl",
    "en",
    "fi",
    "fr",
    "de",
    "el",
    "he",
    "hi",
    "id",
    "it",
    "ja",
    "km",
    "ko",
    "lo",
    "ms",
    "no",
    "pl",
    "pt",
    "ru",
    "es",
    "sw",
    "sv",
    "tl",
    "th",
    "tr",
    "vi",
}
VOXCPM15_LANGS = {"en", "zh"}


def _cache_root() -> Path:
    settings = get_settings()
    root = settings.models_path / "huggingface"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _local_model_dir(repo_id: str) -> Path:
    return _cache_root() / "local_models" / repo_id.replace("/", "__")


def _looks_ready(model_path: Path) -> bool:
    if not model_path.exists():
        return False
    if not (model_path / "config.json").exists() and not (model_path / "configuration.json").exists():
        # Some releases nest under a subfolder
        if not any(model_path.rglob("config.json")) and not any(model_path.rglob("configuration.json")):
            return False
    # At least one large weight shard
    weights = list(model_path.rglob("*.safetensors")) + list(model_path.rglob("*.bin")) + list(
        model_path.rglob("*.pt")
    )
    return any(p.stat().st_size > 10_000_000 for p in weights)


def ensure_voxcpm_model_local(repo_id: str) -> Path:
    """Download repo as real files (no Windows HF symlinks)."""
    from huggingface_hub import snapshot_download

    model_path = _local_model_dir(repo_id)
    model_path.mkdir(parents=True, exist_ok=True)
    if _looks_ready(model_path):
        return model_path

    logger.info("voxcpm_snapshot_download", repo=repo_id, local_dir=str(model_path))
    t0 = time.perf_counter()
    snapshot_download(
        repo_id=repo_id,
        local_dir=str(model_path),
        local_dir_use_symlinks=False,
        force_download=False,
    )
    if not _looks_ready(model_path):
        raise RuntimeError(
            f"VoxCPM download incomplete for {repo_id}. "
            f"Delete {model_path} and re-run scripts/setup_voxcpm.ps1"
        )
    logger.info(
        "voxcpm_snapshot_ready",
        path=str(model_path),
        seconds=round(time.perf_counter() - t0, 2),
    )
    return model_path


class VoxCPMTTSEngine(TTSEngine):
    """
    OpenBMB VoxCPM voice cloning for dubbing.

    - voxcpm-2b  → openbmb/VoxCPM2   (~8GB, 30 langs incl. Hindi, 48 kHz)
    - voxcpm-0.6b → openbmb/VoxCPM1.5 (~6GB, zh/en, 44.1 kHz)
    """

    def __init__(self, model_id: Optional[str] = None):
        settings = get_settings()
        mid = (model_id or settings.tts_model or "voxcpm-2b").lower().strip()
        self.model_id = mid
        self.hf_id = MODEL_MAP.get(mid, MODEL_MAP["voxcpm-2b"])
        self.is_v2 = "VoxCPM2" in self.hf_id or self.hf_id.endswith("VoxCPM2")
        self.device = get_compute_device()
        self._model = None
        self._local_path: Optional[Path] = None
        self._ref_audio: Optional[str] = None
        self._ref_text: Optional[str] = None

    def available(self) -> bool:
        try:
            import voxcpm  # noqa: F401
        except ImportError:
            return False
        return _looks_ready(_local_model_dir(self.hf_id))

    def status(self) -> Dict[str, Any]:
        path = _local_model_dir(self.hf_id)
        return {
            "engine": self.model_id,
            "hf_id": self.hf_id,
            "ready": self.available(),
            "weights_present": _looks_ready(path),
            "local_path": str(path) if path.exists() else None,
            "expected_vram_mb": 8000 if self.is_v2 else 6000,
            "supported_languages": sorted(VOXCPM2_LANGS if self.is_v2 else VOXCPM15_LANGS),
            "licence": "Apache-2.0",
            "setup": "scripts/setup_voxcpm.ps1",
        }

    def load(self, language: str = "en") -> None:
        if self._model is not None:
            return
        try:
            from voxcpm import VoxCPM
        except ImportError as exc:
            raise RuntimeError(
                "voxcpm is not installed. Run: scripts/setup_voxcpm.ps1 "
                "(or pip install voxcpm in backend/.venv)"
            ) from exc

        self._local_path = ensure_voxcpm_model_local(self.hf_id)
        # Point HF cache at project models for any lazy assets
        os.environ.setdefault("HF_HOME", str(_cache_root()))
        os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(_cache_root() / "hub"))

        device = "cuda" if self.device == "cuda" else "cpu"
        logger.info(
            "voxcpm_loading",
            model=self.hf_id,
            path=str(self._local_path),
            device=device,
            variant="2b" if self.is_v2 else "1.5",
        )
        t0 = time.perf_counter()
        # Denoiser is optional and pulls extra deps; disable for dubbing reliability.
        kwargs: Dict[str, Any] = {
            "load_denoiser": False,
            "local_files_only": True,
            "optimize": True,
        }
        if self.device == "cuda":
            kwargs["device"] = "cuda"
        else:
            kwargs["device"] = "cpu"
        try:
            self._model = VoxCPM.from_pretrained(str(self._local_path), **kwargs)
        except TypeError:
            self._model = VoxCPM.from_pretrained(
                str(self._local_path), load_denoiser=False
            )
        logger.info("voxcpm_loaded", seconds=round(time.perf_counter() - t0, 2))

    def unload(self) -> None:
        model = self._model
        self._model = None
        self._local_path = None
        if model is not None:
            try:
                inner = getattr(model, "tts_model", None) or getattr(model, "model", None)
                if inner is not None and hasattr(inner, "to"):
                    try:
                        inner.to("cpu")
                    except Exception:  # noqa: BLE001
                        pass
                del inner
            except Exception:  # noqa: BLE001
                pass
            del model
        from app.models.vram import offload_vram

        offload_vram(reason="voxcpm_tts_unload", rounds=3)

    def prepare_clone(self, ref_audio: str, ref_text: str, language: str = "en") -> None:
        """Cache reference clip + transcript for ultimate / continuation cloning."""
        self.load(language)
        self._ref_audio = ref_audio if ref_audio and Path(ref_audio).exists() else None
        self._ref_text = (ref_text or "").strip() or None
        if self._ref_audio:
            logger.info(
                "voxcpm_clone_ref_ready",
                ref=self._ref_audio,
                has_text=bool(self._ref_text),
            )

    def _check_language(self, language: str) -> Optional[str]:
        lang = (language or "en").lower().split("-")[0]
        allowed = VOXCPM2_LANGS if self.is_v2 else VOXCPM15_LANGS
        if lang not in allowed:
            return (
                f"VoxCPM {'2' if self.is_v2 else '1.5'} does not list '{language}'. "
                f"Supported: {', '.join(sorted(allowed))}. "
                "Prefer VoxCPM2 for Hindi/multilingual, or Qwen3-TTS."
            )
        return None

    def _generate(self, text: str, ref: Optional[str]) -> Any:
        assert self._model is not None
        kwargs: Dict[str, Any] = {
            "text": text,
            "cfg_value": 2.0,
            "inference_timesteps": 10,
            "normalize": True,
            "denoise": False,
            "retry_badcase": True,
        }
        # VoxCPM2: isolated reference_wav_path (+ optional continuation prompt).
        # VoxCPM1.5: continuation-only → prompt_wav_path + prompt_text required.
        if ref and Path(ref).exists():
            prompt_text = self._ref_text or text
            if self.is_v2:
                kwargs["reference_wav_path"] = ref
                kwargs["prompt_wav_path"] = ref
                kwargs["prompt_text"] = prompt_text
            else:
                kwargs["prompt_wav_path"] = ref
                kwargs["prompt_text"] = prompt_text
        return self._model.generate(**kwargs)

    def synthesize(
        self,
        text: str,
        language: str,
        output_path: str,
        speaker_wav: Optional[str] = None,
    ) -> Dict[str, Any]:
        cleaned = (text or "").strip()
        if not cleaned:
            raise ValueError("Empty text for VoxCPM")

        lang_err = self._check_language(language)
        warning = lang_err  # soft warn; VoxCPM2 often still works without tags
        if lang_err and not self.is_v2:
            raise ValueError(lang_err)

        self.load(language)
        assert self._model is not None
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()

        ref = speaker_wav or self._ref_audio
        if ref and not Path(str(ref)).exists():
            ref = None
        if not ref:
            warning = (warning + " " if warning else "") + (
                "No reference WAV - synthesizing with default VoxCPM voice."
            )

        wav = self._generate(cleaned, str(ref) if ref else None)

        import numpy as np
        import soundfile as sf

        audio = np.asarray(wav, dtype=np.float32).reshape(-1)
        peak = float(np.max(np.abs(audio))) if audio.size else 0.0
        if peak > 1e-6:
            audio = audio * (0.9 / peak)

        sr = 48000
        try:
            tts_model = getattr(self._model, "tts_model", None)
            if tts_model is not None and getattr(tts_model, "sample_rate", None):
                sr = int(tts_model.sample_rate)
            elif not self.is_v2:
                sr = 44100
        except Exception:  # noqa: BLE001
            sr = 48000 if self.is_v2 else 44100

        sf.write(output_path, audio, sr)
        result: Dict[str, Any] = {
            "path": output_path,
            "duration": float(len(audio) / float(sr)),
            "model": self.hf_id.split("/")[-1],
            "language": language,
            "ms": int((time.perf_counter() - t0) * 1000),
            "peak_vram_mb": peak_vram_mb(),
            "sample_rate": sr,
        }
        if warning:
            result["warning"] = warning.strip()
        return result


def get_voxcpm_engine(model_id: Optional[str] = None) -> VoxCPMTTSEngine:
    return VoxCPMTTSEngine(model_id)
