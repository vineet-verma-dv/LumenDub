"""Pydantic schemas for jobs and transcripts."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class JobStatus(str, Enum):
    queued = "queued"
    validating = "validating"
    extracting_audio = "extracting_audio"
    transcribing = "transcribing"
    translating = "translating"
    waiting_for_review = "waiting_for_review"
    generating_audio = "generating_audio"
    aligning_audio = "aligning_audio"
    lip_syncing = "lip_syncing"
    rendering = "rendering"
    validating_output = "validating_output"
    completed = "completed"
    failed = "failed"
    cancelled = "cancelled"
    waiting_for_resources = "waiting_for_resources"


PIPELINE_STAGES = [
    "validating",
    "extracting_audio",
    "transcribing",
    "translating",
    "generating_audio",
    "aligning_audio",
    "lip_syncing",
    "rendering",
    "validating_output",
]


class VoiceMode(str, Enum):
    preserve = "preserve"
    default = "default"


class SubtitleMode(str, Enum):
    none = "none"
    soft = "soft"
    burned = "burned"


class Segment(BaseModel):
    id: str
    start: float
    end: float
    text: str
    translated_text: Optional[str] = None
    audio_path: Optional[str] = None
    has_audio: bool = False
    generated_duration: Optional[float] = None


class Transcript(BaseModel):
    language: Optional[str] = None
    target_language: Optional[str] = None
    segments: List[Segment] = Field(default_factory=list)


class JobCreateResponse(BaseModel):
    job_id: str
    status: JobStatus
    message: str


class JobSummary(BaseModel):
    """Lightweight row for Running / History lists."""

    job_id: str
    status: JobStatus
    progress: float = 0.0
    current_stage: Optional[str] = None
    original_filename: Optional[str] = None
    source_language: Optional[str] = None
    target_language: Optional[str] = None
    lipsync_model: Optional[str] = None
    tts_model: Optional[str] = None
    error: Optional[str] = None
    result_available: bool = False
    dubbed_audio_available: bool = False
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None


class JobListResponse(BaseModel):
    jobs: List[JobSummary] = Field(default_factory=list)
    total: int = 0
    running_count: int = 0
    history_count: int = 0


class JobOptions(BaseModel):
    source_language: str = "auto"
    target_language: str = "en"
    voice_mode: VoiceMode = VoiceMode.preserve
    voice_consent: bool = False
    lipsync_model: str = "wav2lip-gan"
    asr_model: Optional[str] = None
    translation_model: Optional[str] = None
    tts_model: Optional[str] = None
    subtitle_mode: SubtitleMode = SubtitleMode.soft
    output_resolution: str = "original"
    quality: str = "balanced"


class StageProgress(BaseModel):
    stage: str
    status: str  # pending | running | completed | failed | skipped
    progress: float = 0.0
    message: Optional[str] = None
    started_at: Optional[datetime] = None
    finished_at: Optional[datetime] = None
    duration_ms: Optional[int] = None


class JobEvent(BaseModel):
    type: str
    job_id: str
    status: JobStatus
    stage: Optional[str] = None
    progress: float = 0.0
    message: Optional[str] = None
    timestamp: datetime
    data: Optional[Dict[str, Any]] = None


class JobResponse(BaseModel):
    job_id: str
    status: JobStatus
    progress: float = 0.0
    current_stage: Optional[str] = None
    stages: List[StageProgress] = Field(default_factory=list)
    options: Optional[JobOptions] = None
    media: Optional[Dict[str, Any]] = None
    transcript: Optional[Transcript] = None
    error: Optional[str] = None
    warnings: List[str] = Field(default_factory=list)
    models_used: Dict[str, str] = Field(default_factory=dict)
    metrics: Dict[str, Any] = Field(default_factory=dict)
    result_available: bool = False
    dubbed_audio_available: bool = False
    is_owner: bool = False
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None


class TranscriptUpdate(BaseModel):
    segments: List[Segment]
    language: Optional[str] = None
    target_language: Optional[str] = None


class ErrorResponse(BaseModel):
    detail: str
    code: Optional[str] = None
    job_id: Optional[str] = None
