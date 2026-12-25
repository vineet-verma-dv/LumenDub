"""Gemini API translation — natural dubbing-oriented segment translation."""

from __future__ import annotations

import json
import re
import time
from typing import List, Optional, Tuple

from app.core.config import get_settings
from app.core.logging import get_logger
from app.models.base import TranslationEngine

logger = get_logger(__name__)

LANG_NAMES = {
    "en": "English",
    "hi": "Hindi",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "zh": "Chinese",
    "ja": "Japanese",
    "ko": "Korean",
    "pt": "Portuguese",
    "ru": "Russian",
    "it": "Italian",
    "ar": "Arabic",
}

# Transient capacity / quota — retry, rotate key, or switch model
_RETRYABLE_MARKERS = (
    "503",
    "429",
    "UNAVAILABLE",
    "RESOURCE_EXHAUSTED",
    "high demand",
    "try again later",
    "overloaded",
    "quota",
)

# Retired / unknown model ids — skip to next model in the chain
_MODEL_GONE_MARKERS = (
    "404",
    "NOT_FOUND",
    "no longer available",
    "is not found",
    "not supported",
)


def _is_retryable(exc: BaseException) -> bool:
    msg = str(exc)
    return any(m.lower() in msg.lower() for m in _RETRYABLE_MARKERS)


def _is_model_gone(exc: BaseException) -> bool:
    msg = str(exc)
    return any(m.lower() in msg.lower() for m in _MODEL_GONE_MARKERS)


def _split_keys(*parts: str) -> List[str]:
    keys: List[str] = []
    seen = set()
    for part in parts:
        if not part:
            continue
        for raw in re.split(r"[,;\s]+", part.strip()):
            k = raw.strip()
            if k and k not in seen:
                seen.add(k)
                keys.append(k)
    return keys


class GeminiTranslator(TranslationEngine):
    """
    Cloud Gemini translation via Google Generative Language API.
    Preserves segment count/order so ASR timestamps stay valid.

    Resilience:
      - retries with backoff on 503/429
      - optional GEMINI_API_KEYS (comma-separated) rotation
      - GEMINI_FALLBACK_MODELS when primary model is overloaded
    """

    def __init__(self, model_id: Optional[str] = None):
        settings = get_settings()
        self.api_keys = _split_keys(
            getattr(settings, "gemini_api_keys", "") or "",
            settings.gemini_api_key or "",
        )
        self.model_id = model_id or settings.gemini_model or "gemini-3.6-flash"
        fallbacks = getattr(settings, "gemini_fallback_models", "") or ""
        self.models = self._model_chain(self.model_id, fallbacks)
        self.max_attempts = max(3, len(self.api_keys) * len(self.models))
        self._key_index = 0
        self._client = None
        self._client_key: Optional[str] = None
        logger.info(
            "gemini_translator_ready",
            model=self.model_id,
            chain=self.models,
            keys=len(self.api_keys),
            primary_key_suffix=(self.api_keys[0][-8:] if self.api_keys else ""),
        )

    # Retired / blocked for new API projects — never auto-append these
    _RETIRED_MODELS = frozenset(
        {
            "gemini-2.0-flash",
            "gemini-2.0-flash-001",
            "gemini-2.5-flash",
            "gemini-2.5-flash-lite",
            "gemini-1.5-flash",
            "gemini-1.5-pro",
        }
    )

    @classmethod
    def _model_chain(cls, primary: str, fallbacks_csv: str) -> List[str]:
        chain: List[str] = []
        for m in [primary, *re.split(r"[,;\s]+", (fallbacks_csv or "").strip())]:
            m = (m or "").strip()
            if not m or m in chain or m in cls._RETIRED_MODELS:
                continue
            chain.append(m)
        # Stable Flash ids only — skip "*-latest" aliases (quota/alias churn)
        for m in (
            "gemini-3.6-flash",
            "gemini-3.5-flash-lite",
            "gemini-3.8-flash",
        ):
            if m not in chain:
                chain.append(m)
        return chain

    @property
    def api_key(self) -> str:
        if not self.api_keys:
            return ""
        return self.api_keys[self._key_index % len(self.api_keys)]

    def load(self) -> None:
        if not self.api_keys:
            raise RuntimeError(
                "GEMINI_API_KEY is not set. Add it to ai-dubbing-studio/.env "
                "(or GEMINI_API_KEYS=key1,key2) and restart the backend."
            )
        key = self.api_key
        if self._client is not None and self._client_key == key:
            return
        try:
            from google import genai

            self._client = genai.Client(api_key=key)
            self._client_key = key
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"Failed to init Gemini client: {exc}") from exc

    def unload(self) -> None:
        self._client = None
        self._client_key = None

    def _rotate_key(self) -> None:
        if len(self.api_keys) <= 1:
            return
        self._key_index = (self._key_index + 1) % len(self.api_keys)
        self._client = None
        self._client_key = None
        logger.info("gemini_key_rotated", index=self._key_index, total=len(self.api_keys))

    def translate(self, texts: List[str], source_lang: str, target_lang: str) -> List[str]:
        self.load()
        if not texts:
            return []

        nonempty_idx = [i for i, t in enumerate(texts) if (t or "").strip()]
        if not nonempty_idx:
            return [""] * len(texts)

        batch = [(t or "").strip() for t in (texts[i] for i in nonempty_idx)]
        src = LANG_NAMES.get((source_lang or "auto").lower(), source_lang or "auto")
        tgt = LANG_NAMES.get((target_lang or "en").lower(), target_lang or "en")

        prompt = f"""You are a professional dialogue translator for video dubbing.

Translate each line from {src} to {tgt}.
Rules:
- Preserve the speaker's intended meaning, tone, and natural spoken phrasing.
- Prefer natural dubbed dialogue over literal word-for-word translation.
- Keep roughly similar length so lip-sync timing stays usable.
- Do not merge or split lines. Output one translation per input line.
- Do not add explanations, numbering, or markdown.
- Return ONLY a JSON array of strings with exactly {len(batch)} items.

Input lines (JSON array):
{json.dumps(batch, ensure_ascii=False)}
"""

        t0 = time.perf_counter()
        raw, used_model = self._generate_with_retries(prompt)
        translated_batch = self._parse_json_array(raw, expected=len(batch))
        logger.info(
            "gemini_translate_done",
            model=used_model,
            segments=len(batch),
            ms=int((time.perf_counter() - t0) * 1000),
            keys=len(self.api_keys),
        )

        out = [""] * len(texts)
        for idx, tr in zip(nonempty_idx, translated_batch):
            out[idx] = tr
        return out

    def _generate_with_retries(self, prompt: str) -> Tuple[str, str]:
        last_err: Optional[BaseException] = None
        attempt = 0
        for model in self.models:
            for _ in range(max(1, len(self.api_keys))):
                attempt += 1
                if attempt > self.max_attempts:
                    break
                self.load()
                assert self._client is not None
                try:
                    response = self._client.models.generate_content(
                        model=model,
                        contents=prompt,
                    )
                    raw = (getattr(response, "text", None) or "").strip()
                    if not raw:
                        raw = self._http_generate(prompt, model)
                    if raw:
                        return raw, model
                    raise RuntimeError("Empty Gemini response")
                except Exception as exc:  # noqa: BLE001
                    last_err = exc
                    if _is_model_gone(exc):
                        logger.warning(
                            "gemini_model_unavailable",
                            model=model,
                            error=str(exc)[:240],
                        )
                        break  # try next model in chain
                    if not _is_retryable(exc):
                        # Non-retryable: try HTTP once, then next model
                        try:
                            raw = self._http_generate(prompt, model)
                            if raw:
                                return raw, model
                        except Exception as http_exc:  # noqa: BLE001
                            last_err = http_exc
                            if _is_model_gone(http_exc):
                                logger.warning(
                                    "gemini_model_unavailable",
                                    model=model,
                                    error=str(http_exc)[:240],
                                )
                                break
                            logger.warning(
                                "gemini_non_retryable",
                                model=model,
                                error=str(http_exc)[:240],
                            )
                            break
                        continue
                    logger.warning(
                        "gemini_retryable",
                        attempt=attempt,
                        model=model,
                        key_index=self._key_index,
                        error=str(exc)[:240],
                    )
                    # Backoff then rotate key / try next model
                    time.sleep(min(2.0 * attempt, 12.0))
                    self._rotate_key()
                    try:
                        raw = self._http_generate(prompt, model)
                        if raw:
                            return raw, model
                    except Exception as http_exc:  # noqa: BLE001
                        last_err = http_exc
                        if _is_model_gone(http_exc):
                            break
                        if not _is_retryable(http_exc):
                            break
                        time.sleep(min(2.0 * attempt, 12.0))
                        self._rotate_key()
        raise RuntimeError(
            "Gemini unavailable after retries (high demand / quota / retired model). "
            "Wait a minute and retry, add more keys via GEMINI_API_KEYS, "
            f"or set GEMINI_MODEL=gemini-3.6-flash. Last error: {last_err}"
        )

    def _http_generate(self, prompt: str, model: Optional[str] = None) -> str:
        import httpx

        model = model or self.model_id
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model}:generateContent"
        )
        r = httpx.post(
            url,
            params={"key": self.api_key},
            json={"contents": [{"parts": [{"text": prompt}]}]},
            timeout=120.0,
        )
        if r.status_code >= 400:
            raise RuntimeError(f"Gemini API error {r.status_code}: {r.text[:400]}")
        data = r.json()
        try:
            return data["candidates"][0]["content"]["parts"][0]["text"]
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"Unexpected Gemini response: {data!r}") from exc

    @staticmethod
    def _parse_json_array(raw: str, expected: int) -> List[str]:
        text = (raw or "").strip()
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*", "", text)
            text = re.sub(r"\s*```$", "", text)
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            m = re.search(r"\[[\s\S]*\]", text)
            if not m:
                raise RuntimeError(f"Gemini did not return a JSON array: {text[:300]!r}")
            data = json.loads(m.group(0))
        if not isinstance(data, list):
            raise RuntimeError("Gemini JSON was not a list")
        if len(data) != expected:
            if len(data) < expected:
                data = data + [""] * (expected - len(data))
            else:
                data = data[:expected]
        return [str(x).strip() if x is not None else "" for x in data]
