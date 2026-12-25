"""TTS adapters: voice-preserving OpenVoice + Silero, optional XTTS-v2."""

from __future__ import annotations

import os
import re
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from app.core.config import get_settings
from app.core.logging import get_logger
from app.models.base import TTSEngine, get_compute_device, peak_vram_mb, release_cuda

logger = get_logger(__name__)

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_LATIN_WORD_RE = re.compile(r"[A-Za-z]")


def _configure_torch_hub() -> Path:
    """Force torch.hub / OpenVoice VAD downloads into the project models dir."""
    import torch

    settings = get_settings()
    hub = (settings.models_path / "torch").resolve()
    hub.mkdir(parents=True, exist_ok=True)
    os.environ["TORCH_HOME"] = str(hub)
    torch.hub.set_dir(str(hub))
    return hub


def prepare_tts_text(text: str, language: str) -> Tuple[str, Optional[str]]:
    """
    Normalize text for Silero.
    Silero Indic Hindi expects romanized Latin, not Devanagari — Devanagari raises bare ValueError.
    """
    raw = (text or "").strip()
    if not raw:
        return "", "empty"
    lang = (language or "en").lower()
    warning = None

    # Collapse whitespace / odd punctuation Silero chokes on
    cleaned = re.sub(r"\s+", " ", raw)
    cleaned = cleaned.replace("…", "...").replace("—", "-").replace("–", "-")

    if lang.startswith("en"):
        # English pack cannot speak Devanagari; strip or fail clearly
        if _DEVANAGARI_RE.search(cleaned):
            # Keep Latin portions if any; otherwise romanize whole string
            if _LATIN_WORD_RE.search(cleaned):
                cleaned = _DEVANAGARI_RE.sub(" ", cleaned)
                cleaned = re.sub(r"\s+", " ", cleaned).strip()
                warning = "Removed Devanagari characters incompatible with English TTS."
            else:
                cleaned = _romanize_devanagari(cleaned)
                warning = "Romanized Devanagari for English TTS fallback."
        # Drop leftover non-latin letters that break Silero EN
        cleaned = re.sub(r"[^\x00-\x7F]+", " ", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip(" \t\n\r.,;:!?-")
        if not cleaned or not _LATIN_WORD_RE.search(cleaned):
            return "", "no_speakable_english"
        # Ensure sentence-ish ending helps prosody
        if cleaned[-1] not in ".!?":
            cleaned += "."
        return cleaned, warning

    if lang in {"hi", "hin", "indic"}:
        if _DEVANAGARI_RE.search(cleaned):
            cleaned = _romanize_devanagari(cleaned)
            warning = "Romanized Hindi (Silero Indic requires Latin script, not Devanagari)."
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        if not cleaned:
            return "", "empty_after_romanize"
        if cleaned[-1] not in ".!?":
            cleaned += "."
        return cleaned, warning

    return cleaned, warning


def _romanize_devanagari(text: str) -> str:
    try:
        from indic_transliteration import sanscript
        from indic_transliteration.sanscript import transliterate

        return transliterate(text, sanscript.DEVANAGARI, sanscript.ITRANS)
    except Exception as exc:  # noqa: BLE001
        logger.warning("romanize_failed", error=str(exc))
        # Last resort: strip Devanagari so we don't crash with empty ValueError
        return _DEVANAGARI_RE.sub("", text).strip()

XTTS_LANGUAGES = {
    "en",
    "es",
    "fr",
    "de",
    "it",
    "pt",
    "pl",
    "tr",
    "ru",
    "nl",
    "cs",
    "ar",
    "zh-cn",
    "hu",
    "ko",
    "ja",
    "hi",
}


class XTTSEngine(TTSEngine):
    """Coqui XTTS-v2 — CPML (non-commercial by default). Requires MSVC on Windows to install."""

    def __init__(self):
        self._tts = None
        self.device = get_compute_device()

    def load(self) -> None:
        if self._tts is not None:
            return
        try:
            from TTS.api import TTS
        except ImportError as exc:
            raise RuntimeError(
                "Coqui TTS is not installed (needs Microsoft C++ Build Tools on Windows). "
                "Voice-preserving OpenVoice+Silero is used instead."
            ) from exc

        settings = get_settings()
        Path(settings.models_path / "tts").mkdir(parents=True, exist_ok=True)
        logger.info("xtts_loading", device=self.device)
        t0 = time.perf_counter()
        self._tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2")
        if self.device == "cuda":
            self._tts.to("cuda")
        logger.info("xtts_loaded", seconds=round(time.perf_counter() - t0, 2))

    def unload(self) -> None:
        self._tts = None
        release_cuda()

    def synthesize(
        self,
        text: str,
        language: str,
        output_path: str,
        speaker_wav: Optional[str] = None,
    ) -> Dict[str, Any]:
        lang = language.lower()
        if lang == "zh":
            lang = "zh-cn"
        if lang not in XTTS_LANGUAGES:
            raise ValueError(f"XTTS-v2 does not support language '{language}'")
        self.load()
        assert self._tts is not None
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        kwargs: Dict[str, Any] = {
            "text": text,
            "file_path": output_path,
            "language": lang,
        }
        if speaker_wav and Path(speaker_wav).exists():
            kwargs["speaker_wav"] = speaker_wav
        else:
            speakers = getattr(self._tts, "speakers", None)
            if speakers:
                kwargs["speaker"] = speakers[0]
            else:
                raise RuntimeError("XTTS requires a speaker reference WAV.")
        self._tts.tts_to_file(**kwargs)
        duration = None
        try:
            import soundfile as sf

            info = sf.info(output_path)
            duration = float(info.duration)
        except Exception:  # noqa: BLE001
            pass
        return {
            "path": output_path,
            "duration": duration,
            "model": "xtts-v2",
            "language": lang,
            "ms": int((time.perf_counter() - t0) * 1000),
            "peak_vram_mb": peak_vram_mb(),
        }


class SileroTTSEngine(TTSEngine):
    """Silero TTS via torch.hub — offline English / Indic base synthesis."""

    def __init__(self, language: str = "en"):
        self.language = language
        self._model = None
        self._speaker = None
        self._loaded_pack = None
        self._sample_rate = 48000
        self.device = get_compute_device()

    @staticmethod
    def _pack_for(language: str) -> tuple[str, str, str]:
        lang = (language or "en").lower()
        if lang.startswith("en"):
            return "en", "v3_en", "en_0"
        if lang in {"hi", "indic", "hin"}:
            return "indic", "v3_indic", "hindi_female"
        return "en", "v3_en", "en_0"

    def load(self) -> None:
        hub_lang, hub_pack, speaker = self._pack_for(self.language)
        if self._model is not None and self._loaded_pack == hub_pack:
            return
        self.unload()
        _configure_torch_hub()
        import torch

        logger.info("silero_loading", language=hub_lang, pack=hub_pack)
        t0 = time.perf_counter()
        model, example = torch.hub.load(
            repo_or_dir="snakers4/silero-models",
            model="silero_tts",
            language=hub_lang,
            speaker=hub_pack,
            trust_repo=True,
        )
        self._model = model
        self._model.to(self.device)
        self._sample_rate = 48000
        self._speaker = speaker
        self._loaded_pack = hub_pack
        logger.info(
            "silero_loaded",
            seconds=round(time.perf_counter() - t0, 2),
            speaker=speaker,
            example=bool(example),
        )

    def unload(self) -> None:
        self._model = None
        self._loaded_pack = None
        release_cuda()

    def synthesize(
        self,
        text: str,
        language: str,
        output_path: str,
        speaker_wav: Optional[str] = None,
    ) -> Dict[str, Any]:
        self.language = language
        cleaned, prep_warning = prepare_tts_text(text, language)
        if not cleaned:
            raise ValueError(
                f"TTS cannot speak this segment for language '{language}'. "
                f"Reason: {prep_warning or 'empty'}. Original: {(text or '')[:160]!r}"
            )

        self.load()
        assert self._model is not None
        import numpy as np
        import soundfile as sf
        import torch

        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        speaker = self._speaker or "en_0"
        if (language or "").lower().startswith("en") and speaker == "en_0":
            speaker = "en_2"
        try:
            with torch.no_grad():
                audio = self._model.apply_tts(
                    text=cleaned,
                    speaker=speaker,
                    sample_rate=self._sample_rate,
                )
        except ValueError as exc:
            raise ValueError(
                "Silero rejected the text after cleanup. "
                f"language={language!r} cleaned={cleaned[:160]!r} original={(text or '')[:160]!r}"
            ) from exc

        wav = audio.cpu().numpy() if hasattr(audio, "cpu") else np.asarray(audio)
        wav = wav.astype(np.float32).reshape(-1)
        fade = min(int(0.012 * self._sample_rate), max(1, len(wav) // 20))
        if fade > 1 and len(wav) > fade * 2:
            ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
            wav[:fade] *= ramp
            wav[-fade:] *= ramp[::-1]
        peak = float(np.max(np.abs(wav))) if wav.size else 0.0
        if peak > 1e-6:
            wav = wav * (0.9 / peak)
        sf.write(output_path, wav, self._sample_rate)
        duration = float(len(wav) / self._sample_rate)
        result = {
            "path": output_path,
            "duration": duration,
            "model": "silero-tts",
            "language": language,
            "ms": int((time.perf_counter() - t0) * 1000),
            "peak_vram_mb": peak_vram_mb(),
            "text_used": cleaned,
        }
        if prep_warning:
            result["warning"] = prep_warning
        return result


class VoicePreservingTTSEngine(TTSEngine):
    """
    Best Windows-friendly open stack without MSVC:
      1) Silero generates target-language speech
      2) OpenVoice tone-color conversion toward the original speaker reference
    """

    def __init__(self):
        self._base = SileroTTSEngine()
        self.device = get_compute_device()
        self._converter = None
        self._converter_device = None

    def load(self) -> None:
        self._base.load()

    def unload(self) -> None:
        self._base.unload()
        self._converter = None
        self._converter_device = None
        release_cuda()

    @staticmethod
    def _pad_wav(path: Path, min_seconds: float = 8.0) -> Path:
        """OpenVoice VAD rejects very short clips; loop-pad a temp copy."""
        import numpy as np
        import soundfile as sf

        data, sr = sf.read(str(path), always_2d=False)
        if data.ndim > 1:
            data = data.mean(axis=1)
        dur = len(data) / float(sr)
        if dur >= min_seconds:
            return path
        reps = int(np.ceil(min_seconds / max(dur, 0.1)))
        padded = np.tile(data.astype(np.float32), reps)
        out = path.with_name(path.stem + f"_pad{int(min_seconds)}.wav")
        sf.write(str(out), padded, sr)
        return out

    def _ensure_converter(self):
        if self._converter is not None:
            return self._converter
        _configure_torch_hub()
        from openvoice_cli.api import ToneColorConverter
        from openvoice_cli.downloader import download_checkpoint

        device = "cuda:0" if self.device == "cuda" else "cpu"
        pkg = Path(__import__("openvoice_cli").__file__).resolve().parent
        ckpt_converter = pkg / "checkpoints" / "converter"
        if not ckpt_converter.exists():
            ckpt_converter.mkdir(parents=True, exist_ok=True)
            download_checkpoint(str(ckpt_converter))
        conv = ToneColorConverter(str(ckpt_converter / "config.json"), device=device)
        conv.load_ckpt(str(ckpt_converter / "checkpoint.pth"))
        self._converter = conv
        self._converter_device = device
        return conv

    def _openvoice_convert(self, input_wav: Path, ref_wav: Path, output_wav: Path) -> None:
        _configure_torch_hub()
        import openvoice_cli.se_extractor as se_extractor

        output_wav.parent.mkdir(parents=True, exist_ok=True)
        conv = self._ensure_converter()
        padded_in = self._pad_wav(input_wav)
        padded_ref = self._pad_wav(ref_wav)
        try:
            # Prefer VAD; fall back without VAD if hub cache is incomplete
            try:
                source_se, _ = se_extractor.get_se(str(padded_in), conv, vad=True)
                target_se, _ = se_extractor.get_se(str(padded_ref), conv, vad=True)
            except Exception as vad_exc:  # noqa: BLE001
                logger.warning("openvoice_vad_fallback", error=str(vad_exc))
                source_se, _ = se_extractor.get_se(str(padded_in), conv, vad=False)
                target_se, _ = se_extractor.get_se(str(padded_ref), conv, vad=False)
            conv.convert(
                audio_src_path=str(input_wav),
                src_se=source_se,
                tgt_se=target_se,
                output_path=str(output_wav),
            )
        finally:
            for p in {padded_in, padded_ref}:
                if p != input_wav and p != ref_wav and p.exists():
                    try:
                        p.unlink()
                    except OSError:
                        pass
        if not output_wav.exists():
            raise RuntimeError("OpenVoice produced no output file")

    def synthesize(
        self,
        text: str,
        language: str,
        output_path: str,
        speaker_wav: Optional[str] = None,
    ) -> Dict[str, Any]:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()

        if speaker_wav and Path(speaker_wav).exists():
            tmp = out.with_name(out.stem + "_base.wav")
            base = self._base.synthesize(text, language, str(tmp), speaker_wav=None)
            warning = None
            try:
                self._openvoice_convert(tmp, Path(speaker_wav), out)
                model = "silero+openvoice"
            except Exception as exc:  # noqa: BLE001
                logger.warning("openvoice_failed_using_base_tts", error=str(exc))
                import shutil

                shutil.copy2(tmp, out)
                model = "silero-tts"
                warning = f"Voice conversion unavailable ({exc}); used base TTS voice."
            finally:
                if tmp.exists():
                    try:
                        tmp.unlink()
                    except OSError:
                        pass
            duration = None
            try:
                import soundfile as sf

                duration = float(sf.info(str(out)).duration)
            except Exception:  # noqa: BLE001
                duration = base.get("duration")
            result = {
                "path": str(out),
                "duration": duration,
                "model": model,
                "language": language,
                "ms": int((time.perf_counter() - t0) * 1000),
                "peak_vram_mb": peak_vram_mb(),
            }
            if warning:
                result["warning"] = warning
            return result

        return self._base.synthesize(text, language, output_path, speaker_wav=None)


def get_tts_engine(model_id: Optional[str] = None) -> TTSEngine:
    settings = get_settings()
    mid = (model_id or settings.tts_model or "voxcpm-2b").lower()
    if "voxcpm" in mid:
        from app.models.voxcpm_tts import VoxCPMTTSEngine

        return VoxCPMTTSEngine(mid)
    if "qwen" in mid:
        from app.models.qwen_tts import Qwen3TTSEngine

        return Qwen3TTSEngine(mid)
    if "xtts" in mid:
        try:
            import TTS  # noqa: F401

            return XTTSEngine()
        except ImportError as exc:
            raise RuntimeError(
                "XTTS requested but not installed. Default TTS is VoxCPM2 / Qwen3-TTS."
            ) from exc
    if "silero" in mid or "openvoice" in mid:
        raise RuntimeError(
            "Silero/OpenVoice TTS has been removed from the default stack. "
            "Set TTS_MODEL=voxcpm-2b (or qwen3-tts-0.6b)."
        )
    # Default: VoxCPM2 (2B) voice cloning
    from app.models.voxcpm_tts import VoxCPMTTSEngine

    return VoxCPMTTSEngine("voxcpm-2b")
