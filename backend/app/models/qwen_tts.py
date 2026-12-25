"""Qwen3-TTS adapter — Apache-2.0 voice cloning (+ Hindi via community LoRA)."""

from __future__ import annotations

import os
import shutil
import time
from pathlib import Path
from typing import Any, Dict, Optional

# Windows often lacks symlink privilege (WinError 1314). Force real file copies.
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from app.core.config import get_settings
from app.core.logging import get_logger
from app.models.base import TTSEngine, get_compute_device, peak_vram_mb, release_cuda

logger = get_logger(__name__)

MODEL_MAP = {
    "qwen3-tts": "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
    "qwen3-tts-0.6b": "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
    "qwen3-tts-0.6b-base": "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
    "qwen3-tts-1.7b": "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
    "qwen3-tts-1.7b-base": "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
    "qwen3-tts-0.6b-custom": "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
    "qwen3-tts-hi": "aguken-ai/Qwen-3-TTS-12Hz-0.6B-Base-hi-LoRA-Finetuned",
    "qwen3-tts-0.6b-hi": "aguken-ai/Qwen-3-TTS-12Hz-0.6B-Base-hi-LoRA-Finetuned",
}

HINDI_LORA_REPO = "aguken-ai/Qwen-3-TTS-12Hz-0.6B-Base-hi-LoRA-Finetuned"

# UI / pipeline language codes → Qwen API language names
LANG_MAP = {
    "en": "English",
    "zh": "Chinese",
    "ja": "Japanese",
    "ko": "Korean",
    "de": "German",
    "fr": "French",
    "ru": "Russian",
    "pt": "Portuguese",
    "es": "Spanish",
    "it": "Italian",
    "hi": "Hindi",
}


def _cache_root() -> Path:
    settings = get_settings()
    root = settings.models_path / "huggingface"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _ensure_speech_tokenizer_configs(model_path: Path) -> None:
    tok_dir = model_path / "speech_tokenizer"
    tok_dir.mkdir(parents=True, exist_ok=True)
    for name in ("preprocessor_config.json", "config.json"):
        src = model_path / name
        dst = tok_dir / name
        if src.exists() and not dst.exists():
            shutil.copy2(src, dst)
    if not (tok_dir / "preprocessor_config.json").exists():
        (tok_dir / "preprocessor_config.json").write_text(
            '{\n  "feature_extractor_type": "WhisperFeatureExtractor",\n'
            '  "sampling_rate": 24000\n}\n',
            encoding="utf-8",
        )


def _local_model_dir(repo_id: str) -> Path:
    return _cache_root() / "local_models" / repo_id.replace("/", "__")


def ensure_qwen_model_local(repo_id: str) -> Path:
    """Download repo as real files (no Windows HF symlinks)."""
    from huggingface_hub import snapshot_download

    model_path = _local_model_dir(repo_id)
    model_path.mkdir(parents=True, exist_ok=True)
    ready = (
        (model_path / "config.json").exists()
        and (model_path / "speech_tokenizer" / "preprocessor_config.json").exists()
        and (
            (model_path / "model.safetensors").exists()
            or any(model_path.glob("model-*.safetensors"))
        )
    )
    if ready:
        _ensure_speech_tokenizer_configs(model_path)
        return model_path

    logger.info("qwen_tts_snapshot_download", repo=repo_id, local_dir=str(model_path))
    t0 = time.perf_counter()
    snapshot_download(
        repo_id=repo_id,
        local_dir=str(model_path),
        local_dir_use_symlinks=False,
        force_download=False,
    )
    _ensure_speech_tokenizer_configs(model_path)
    needed = [
        model_path / "config.json",
        model_path / "speech_tokenizer" / "config.json",
        model_path / "speech_tokenizer" / "preprocessor_config.json",
    ]
    missing = [str(p) for p in needed if not p.exists()]
    if missing:
        raise RuntimeError(
            "Qwen3-TTS download incomplete. "
            f"Missing: {missing}. Delete {model_path} and retry."
        )
    logger.info("qwen_tts_snapshot_ready", path=str(model_path), seconds=round(time.perf_counter() - t0, 2))
    return model_path


def _patch_allow_hindi(model: Any) -> None:
    """
    Official Qwen3-TTS language list has no Hindi. Community LoRA still uses the
    same validator, which rejects language='Hindi'. Allow Hindi + disable strict check.
    """
    # Bypass wrapper validation entirely for Hindi LoRA sessions
    model._validate_languages = lambda languages: None  # type: ignore[method-assign]

    inner = getattr(model, "model", None)
    if inner is None or not hasattr(inner, "get_supported_languages"):
        return
    orig = inner.get_supported_languages

    def _langs():
        try:
            base = list(orig() or [])
        except Exception:  # noqa: BLE001
            base = []
        lower = {str(x).lower() for x in base}
        for name in ("Hindi", "Auto"):
            if name.lower() not in lower:
                base.append(name)
                lower.add(name.lower())
        return base

    inner.get_supported_languages = _langs  # type: ignore[method-assign]


class Qwen3TTSEngine(TTSEngine):
    """
    Qwen3-TTS 0.6B Base (≈4GB) with voice cloning.
    Target Hindi → loads community LoRA and synthesizes with language=Auto
    (base checkpoint rejects 'Hindi' as a language tag).
    """

    def __init__(self, model_id: Optional[str] = None):
        settings = get_settings()
        mid = (model_id or settings.tts_model or "qwen3-tts-0.6b").lower()
        self.model_id = mid
        self.hf_id = MODEL_MAP.get(mid, MODEL_MAP["qwen3-tts-0.6b"])
        self.device = get_compute_device()
        self._model = None
        self._clone_prompt = None
        self._ref_audio: Optional[str] = None
        self._ref_text: Optional[str] = None
        self._is_custom = "custom" in self.hf_id.lower()
        self._hindi_mode = False
        self._local_path: Optional[Path] = None
        self._loaded_for_hi = False

    def _want_hindi(self, language: str) -> bool:
        lang = (language or "").lower().split("-")[0]
        return lang == "hi" or "hi" in self.model_id or self.hf_id == HINDI_LORA_REPO

    def _resolve_repo(self, language: str) -> str:
        return HINDI_LORA_REPO if self._want_hindi(language) else self.hf_id

    def _api_language(self, lang_key: str) -> str:
        """
        Language string passed into qwen_tts generate_*.
        Hindi is NOT in the official supported list → use Auto with LoRA weights.
        """
        if lang_key == "hi" or self._hindi_mode:
            return "Auto"
        return LANG_MAP.get(lang_key, "English")

    def load(self, language: str = "en") -> None:
        want_hi = self._want_hindi(language)
        if self._model is not None and self._loaded_for_hi == want_hi:
            return
        if self._model is not None:
            self.unload()

        import torch
        from qwen_tts import Qwen3TTSModel

        repo = self._resolve_repo(language)
        self._hindi_mode = repo == HINDI_LORA_REPO
        self._local_path = ensure_qwen_model_local(repo)

        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        device_map = "cuda:0" if self.device == "cuda" else "cpu"
        logger.info("qwen_tts_loading", model=repo, path=str(self._local_path), device=device_map, hindi=self._hindi_mode)
        t0 = time.perf_counter()
        kwargs: Dict[str, Any] = {
            "device_map": device_map,
            "dtype": dtype,
            "local_files_only": True,
        }
        try:
            import flash_attn  # noqa: F401

            kwargs["attn_implementation"] = "flash_attention_2"
        except Exception:  # noqa: BLE001
            kwargs["attn_implementation"] = "sdpa"

        base = Qwen3TTSModel.from_pretrained(str(self._local_path), **kwargs)
        if self._hindi_mode:
            base = self._attach_hindi_lora(base, str(self._local_path))
            _patch_allow_hindi(base)

        self._model = base
        self._loaded_for_hi = want_hi
        logger.info("qwen_tts_loaded", seconds=round(time.perf_counter() - t0, 2), hindi=self._hindi_mode)

    def _attach_hindi_lora(self, model: Any, base_path: str) -> Any:
        try:
            from peft import PeftModel
        except ImportError as exc:
            raise RuntimeError("Hindi TTS needs peft. Run: pip install peft") from exc

        combo = "hindi_female"
        adapter = Path(base_path) / "adapters" / combo
        if not adapter.exists():
            raise RuntimeError(
                f"Hindi LoRA adapter missing at {adapter}. "
                "Re-download the Hindi model or pick target language English."
            )

        # Apply LoRA to the underlying torch module (talker), keep Qwen3TTSModel API
        target = getattr(model, "model", model)
        try:
            wrapped = PeftModel.from_pretrained(target, str(adapter))
            if hasattr(wrapped, "set_adapter_scale"):
                try:
                    wrapped.set_adapter_scale(0.35)
                except Exception:  # noqa: BLE001
                    pass
            if hasattr(model, "model"):
                model.model = wrapped
            else:
                model = wrapped
            logger.info("hindi_lora_attached", adapter=combo, scale=0.35)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"Failed to attach Hindi LoRA: {exc}") from exc
        return model

    def unload(self) -> None:
        """Drop TTS weights and reclaim VRAM for the next stage (lip-sync)."""
        model = self._model
        self._model = None
        self._clone_prompt = None
        self._loaded_for_hi = False
        self._hindi_mode = False
        self._local_path = None
        # Break Peft / nested module refs before cache clear
        if model is not None:
            try:
                inner = getattr(model, "model", None)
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

        offload_vram(reason="qwen_tts_unload", rounds=3)

    def prepare_clone(self, ref_audio: str, ref_text: str, language: str = "en") -> None:
        """Cache voice-clone prompt for the job (loads correct EN/HI checkpoint)."""
        self.load(language)
        assert self._model is not None
        self._ref_audio = ref_audio
        self._ref_text = (ref_text or "").strip() or "This is a short voice reference sample."
        self._clone_prompt = None
        if self._is_custom:
            return
        # For Hindi LoRA, skip prompt cache — per-call clone with ref wav is more reliable
        if self._hindi_mode:
            return
        try:
            self._clone_prompt = self._model.create_voice_clone_prompt(
                ref_audio=ref_audio,
                ref_text=self._ref_text,
            )
            logger.info("qwen_clone_prompt_ready")
        except Exception as exc:  # noqa: BLE001
            logger.warning("qwen_clone_prompt_failed", error=str(exc))
            self._clone_prompt = None

    def synthesize(
        self,
        text: str,
        language: str,
        output_path: str,
        speaker_wav: Optional[str] = None,
    ) -> Dict[str, Any]:
        cleaned = (text or "").strip()
        if not cleaned:
            raise ValueError("Empty text for Qwen3-TTS")
        lang_key = (language or "en").lower().split("-")[0]
        if lang_key not in LANG_MAP:
            raise ValueError(
                f"Unsupported language '{language}'. Supported: " + ", ".join(sorted(LANG_MAP))
            )

        self.load(lang_key)
        assert self._model is not None
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        warning = None
        api_lang = self._api_language(lang_key)

        # Prefer job speaker ref; Hindi LoRA ships a bundled ref as fallback
        ref = speaker_wav or self._ref_audio
        if self._hindi_mode and (not ref or not Path(str(ref)).exists()):
            bundled = (self._local_path or Path(".")) / "adapters" / "hindi_female"
            ref_wav = bundled / "ref.wav"
            ref_txt = bundled / "ref.txt"
            if ref_wav.exists():
                ref = str(ref_wav)
                if ref_txt.exists():
                    self._ref_text = ref_txt.read_text(encoding="utf-8").strip()
                warning = "Used bundled Hindi LoRA reference voice."

        if not ref or not Path(str(ref)).exists():
            if self._is_custom:
                speaker = "Ryan" if api_lang == "English" else "Vivian"
                wavs, sr = self._model.generate_custom_voice(
                    text=cleaned,
                    language=api_lang if api_lang != "Auto" else "English",
                    speaker=speaker,
                    instruct="Speak clearly and naturally for video dubbing.",
                )
                warning = f"Used CustomVoice speaker '{speaker}' (no clone reference)."
            else:
                raise RuntimeError(
                    "Qwen3-TTS needs a reference WAV. Enable voice preserve + consent, "
                    "or ensure Hindi LoRA adapters/hindi_female/ref.wav exists."
                )
        elif self._clone_prompt is not None and not self._hindi_mode:
            wavs, sr = self._model.generate_voice_clone(
                text=cleaned,
                language=api_lang,
                voice_clone_prompt=self._clone_prompt,
            )
        else:
            # Hindi path always uses explicit ref (language=Auto bypasses official list)
            wavs, sr = self._model.generate_voice_clone(
                text=cleaned,
                language=api_lang,
                ref_audio=str(ref),
                ref_text=self._ref_text or cleaned,
                x_vector_only_mode=bool(self._hindi_mode),
            )

        import numpy as np
        import soundfile as sf

        audio = wavs[0] if isinstance(wavs, (list, tuple)) else wavs
        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        peak = float(np.max(np.abs(audio))) if audio.size else 0.0
        if peak > 1e-6:
            audio = audio * (0.9 / peak)
        sf.write(output_path, audio, int(sr))
        result: Dict[str, Any] = {
            "path": output_path,
            "duration": float(len(audio) / float(sr)),
            "model": self._resolve_repo(lang_key).split("/")[-1],
            "language": "Hindi" if self._hindi_mode else api_lang,
            "ms": int((time.perf_counter() - t0) * 1000),
            "peak_vram_mb": peak_vram_mb(),
        }
        if warning:
            result["warning"] = warning
        return result


def get_qwen_tts_engine(model_id: Optional[str] = None) -> Qwen3TTSEngine:
    return Qwen3TTSEngine(model_id)
