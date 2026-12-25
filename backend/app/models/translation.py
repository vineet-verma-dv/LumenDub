"""Translation adapters: Opus-MT (hi-en) and NLLB-200."""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple

from app.core.config import get_settings
from app.core.logging import get_logger
from app.models.base import TranslationEngine, get_compute_device, peak_vram_mb, release_cuda

logger = get_logger(__name__)

# ISO -> NLLB codes
NLLB_CODES: Dict[str, str] = {
    "en": "eng_Latn",
    "hi": "hin_Deva",
    "es": "spa_Latn",
    "fr": "fra_Latn",
    "de": "deu_Latn",
    "zh": "zho_Hans",
    "ar": "arb_Arab",
    "pt": "por_Latn",
    "ru": "rus_Cyrl",
    "ja": "jpn_Jpan",
    "ko": "kor_Hang",
}


class OpusMTTranslator(TranslationEngine):
    """Helsinki-NLP Opus-MT — Apache-2.0 friendly for Hindi→English."""

    PAIR_MODELS = {
        ("hi", "en"): "Helsinki-NLP/opus-mt-hi-en",
        ("en", "hi"): "Helsinki-NLP/opus-mt-en-hi",
    }

    def __init__(self, source: str = "hi", target: str = "en"):
        self.source = source
        self.target = target
        self.model_name = self.PAIR_MODELS.get((source, target))
        if not self.model_name:
            raise ValueError(f"Opus-MT does not support {source}->{target}")
        self._tokenizer = None
        self._model = None
        self.device = get_compute_device()

    def load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        settings = get_settings()
        cache = str(settings.models_path / "huggingface")
        logger.info("translation_loading", model=self.model_name, device=self.device)
        t0 = time.perf_counter()
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name, cache_dir=cache)
        self._model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name, cache_dir=cache)
        self._model.to(self.device)
        self._model.eval()
        if self.device == "cuda" and settings.use_fp16:
            self._model.half()
        logger.info("translation_loaded", seconds=round(time.perf_counter() - t0, 2))

    def unload(self) -> None:
        self._model = None
        self._tokenizer = None
        release_cuda()

    def translate(self, texts: List[str], source_lang: str, target_lang: str) -> List[str]:
        if (source_lang, target_lang) != (self.source, self.target):
            # Reload for a different pair if supported
            self.unload()
            self.source, self.target = source_lang, target_lang
            self.model_name = self.PAIR_MODELS.get((source_lang, target_lang))
            if not self.model_name:
                raise ValueError(f"Unsupported pair {source_lang}->{target_lang}")
        self.load()
        assert self._model is not None and self._tokenizer is not None
        import torch

        outputs: List[str] = []
        t0 = time.perf_counter()
        for text in texts:
            if not text.strip():
                outputs.append("")
                continue
            inputs = self._tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with torch.no_grad():
                generated = self._model.generate(**inputs, max_length=512, num_beams=4)
            out = self._tokenizer.decode(generated[0], skip_special_tokens=True)
            outputs.append(out.strip())
        logger.info(
            "translation_done",
            count=len(texts),
            ms=int((time.perf_counter() - t0) * 1000),
            peak_vram_mb=peak_vram_mb(),
            engine="opus-mt",
        )
        return outputs


class NLLBTranslator(TranslationEngine):
    """facebook/nllb-200-distilled-600M — CC-BY-NC-4.0 (non-commercial)."""

    def __init__(self, model_id: str = "facebook/nllb-200-distilled-600M"):
        self.model_id = model_id
        self._tokenizer = None
        self._model = None
        self.device = get_compute_device()

    def load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        settings = get_settings()
        cache = str(settings.models_path / "huggingface")
        logger.info("nllb_loading", model=self.model_id)
        t0 = time.perf_counter()
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_id, cache_dir=cache)
        self._model = AutoModelForSeq2SeqLM.from_pretrained(self.model_id, cache_dir=cache)
        self._model.to(self.device)
        self._model.eval()
        if self.device == "cuda" and settings.use_fp16:
            self._model.half()
        logger.info("nllb_loaded", seconds=round(time.perf_counter() - t0, 2))

    def unload(self) -> None:
        self._model = None
        self._tokenizer = None
        release_cuda()

    def _codes(self, source: str, target: str) -> Tuple[str, str]:
        if source not in NLLB_CODES or target not in NLLB_CODES:
            raise ValueError(f"NLLB unsupported languages: {source}->{target}")
        return NLLB_CODES[source], NLLB_CODES[target]

    def translate(self, texts: List[str], source_lang: str, target_lang: str) -> List[str]:
        self.load()
        assert self._model is not None and self._tokenizer is not None
        import torch

        src, tgt = self._codes(source_lang, target_lang)
        self._tokenizer.src_lang = src
        outputs: List[str] = []
        forced_bos = self._tokenizer.convert_tokens_to_ids(tgt)
        for text in texts:
            if not text.strip():
                outputs.append("")
                continue
            inputs = self._tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with torch.no_grad():
                generated = self._model.generate(
                    **inputs, forced_bos_token_id=forced_bos, max_length=512
                )
            outputs.append(self._tokenizer.decode(generated[0], skip_special_tokens=True).strip())
        return outputs


def get_translation_engine(
    model_id: Optional[str] = None, source: str = "hi", target: str = "en"
) -> TranslationEngine:
    settings = get_settings()
    mid = (model_id or settings.translation_model or "").lower()

    # Default / preferred: Gemini API (natural dubbing translation)
    if (not mid) or "gemini" in mid or mid in {"google-gemini", "gemini-api"}:
        from app.models.gemini_translate import GeminiTranslator

        if (settings.gemini_api_key or "").strip():
            return GeminiTranslator(model_id=settings.gemini_model)
        logger.warning("gemini_api_key_missing_falling_back_to_nllb")

    if "helsinki" in mid or "opus" in mid:
        raise RuntimeError(
            "Helsinki Opus-MT has been removed. Set TRANSLATION_MODEL=gemini "
            "(requires GEMINI_API_KEY) or TRANSLATION_MODEL=nllb-200-distilled-600M."
        )
    if mid.startswith("nllb") or "nllb" in mid:
        return NLLBTranslator()
    return NLLBTranslator()
