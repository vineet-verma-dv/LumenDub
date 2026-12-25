"""Application configuration from environment variables."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# ai-dubbing-studio/ root (backend/app/core -> ../../..)
PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "AI Dubbing Studio"
    app_env: str = "development"
    debug: bool = True
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    cors_origins: str = "http://localhost:3000,http://127.0.0.1:3000"

    storage_dir: str = "storage"
    models_dir: str = "models"
    database_url: str = "sqlite:///./storage/dubbing.db"

    max_upload_mb: int = 500
    max_duration_seconds: int = 300
    allowed_extensions: str = ".mp4,.mov"

    worker_mode: str = "local"  # local | redis
    redis_url: str = "redis://127.0.0.1:6379/0"
    job_concurrency: int = 1

    device: str = "auto"  # auto | cuda | cpu
    use_fp16: bool = True
    # Stronger multilingual ASR (better Hindi than whisper-small)
    asr_model: str = "faster-whisper-large-v3-turbo"
    # Gemini API for natural segment translation (timestamps come from ASR)
    translation_model: str = "gemini"
    gemini_api_key: str = ""
    # Optional comma-separated keys for 503/429 rotation (in addition to gemini_api_key)
    gemini_api_keys: str = ""
    gemini_model: str = "gemini-3.6-flash"
    # Comma-separated fallbacks when primary model is overloaded
    gemini_fallback_models: str = "gemini-3.5-flash-lite,gemini-3.8-flash,gemini-flash-latest"
    # VoxCPM2 (2B) default — multilingual clone ~8GB; alternatives: voxcpm-0.6b, qwen3-tts-0.6b
    tts_model: str = "voxcpm-2b"
    # Prefer LatentSync 1.5 when installed (~8GB). Wav2Lip remains the light fallback.
    lipsync_model: str = "latentsync-1.5"
    hf_home: str = "./models/huggingface"
    torch_home: str = "./models/torch"

    api_key: str = ""
    require_auth: bool = False
    voice_cloning_consent_required: bool = True
    job_retention_hours: int = 72
    # Comma-separated job IDs protected from delete (demo showcase)
    pinned_job_ids: str = "20bceb7f-d194-420f-a7ac-7f32d6e2ed21"

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _stringify_origins(cls, v: object) -> str:
        if isinstance(v, list):
            return ",".join(str(x) for x in v)
        return str(v)

    @property
    def cors_origin_list(self) -> List[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def pinned_job_id_set(self) -> set[str]:
        return {j.strip() for j in self.pinned_job_ids.split(",") if j.strip()}

    @property
    def allowed_extension_list(self) -> List[str]:
        return [e.strip().lower() for e in self.allowed_extensions.split(",") if e.strip()]

    @property
    def project_root(self) -> Path:
        return PROJECT_ROOT

    @property
    def storage_path(self) -> Path:
        p = Path(self.storage_dir)
        if not p.is_absolute():
            p = PROJECT_ROOT / p
        return p

    @property
    def models_path(self) -> Path:
        p = Path(self.models_dir)
        if not p.is_absolute():
            p = PROJECT_ROOT / p
        return p

    @property
    def jobs_path(self) -> Path:
        return self.storage_path / "jobs"

    @property
    def uploads_path(self) -> Path:
        return self.storage_path / "uploads"

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


@lru_cache
def get_settings() -> Settings:
    return Settings()
