"""Job persistence and serialization helpers."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from sqlalchemy.orm import Session

from app.db.models import JobRecord
from app.schemas.jobs import (
    PIPELINE_STAGES,
    JobOptions,
    JobResponse,
    JobStatus,
    JobSummary,
    StageProgress,
    Transcript,
)

# Terminal statuses shown under History; everything else is Running/Active.
HISTORY_STATUSES = {
    JobStatus.completed.value,
    JobStatus.failed.value,
    JobStatus.cancelled.value,
}


def _dumps(obj: Any) -> str:
    return json.dumps(obj, default=str)


def _loads(text: str, default: Any) -> Any:
    try:
        return json.loads(text or "")
    except Exception:  # noqa: BLE001
        return default


def default_stages() -> List[Dict[str, Any]]:
    return [
        {
            "stage": s,
            "status": "pending",
            "progress": 0.0,
            "message": None,
            "started_at": None,
            "finished_at": None,
            "duration_ms": None,
        }
        for s in PIPELINE_STAGES
    ]


def create_job(
    db: Session,
    job_id: str,
    workspace: str,
    filename: str,
    options: JobOptions,
    user_id: Optional[str] = None,
) -> JobRecord:
    rec = JobRecord(
        id=job_id,
        user_id=user_id,
        status=JobStatus.queued.value,
        progress=0.0,
        current_stage=None,
        options_json=_dumps(options.model_dump()),
        media_json="{}",
        transcript_json="{}",
        stages_json=_dumps(default_stages()),
        models_json="{}",
        metrics_json="{}",
        warnings_json="[]",
        workspace_path=workspace,
        original_filename=filename,
    )
    db.add(rec)
    db.commit()
    db.refresh(rec)
    return rec


def get_job(db: Session, job_id: str) -> Optional[JobRecord]:
    return db.get(JobRecord, job_id)


def list_jobs(
    db: Session,
    *,
    user_id: str,
    bucket: Optional[str] = None,
    limit: int = 100,
) -> List[JobRecord]:
    """Return the user's jobs newest-first. bucket: running | history | None (all)."""
    q = (
        db.query(JobRecord)
        .filter(JobRecord.user_id == user_id)
        .order_by(JobRecord.updated_at.desc())
    )
    hist = list(HISTORY_STATUSES)
    if bucket == "running":
        q = q.filter(JobRecord.status.notin_(hist))
    elif bucket == "history":
        q = q.filter(JobRecord.status.in_(hist))
    return q.limit(max(1, min(limit, 500))).all()


def to_summary(rec: JobRecord) -> JobSummary:
    options_raw = _loads(rec.options_json, {})
    workspace = Path(rec.workspace_path) if rec.workspace_path else None
    err = rec.error
    if err and len(err) > 280:
        err = err[:277] + "…"
    status = (
        JobStatus(rec.status)
        if rec.status in JobStatus._value2member_map_
        else JobStatus.failed
    )
    return JobSummary(
        job_id=rec.id,
        status=status,
        progress=rec.progress or 0.0,
        current_stage=rec.current_stage,
        original_filename=rec.original_filename,
        source_language=options_raw.get("source_language"),
        target_language=options_raw.get("target_language"),
        lipsync_model=options_raw.get("lipsync_model"),
        tts_model=options_raw.get("tts_model"),
        error=err,
        result_available=bool(rec.result_path),
        dubbed_audio_available=bool(workspace and _dubbed_audio_path(workspace)),
        created_at=rec.created_at,
        updated_at=rec.updated_at,
        completed_at=rec.completed_at,
    )


def update_job(db: Session, rec: JobRecord, **fields: Any) -> JobRecord:
    for k, v in fields.items():
        if k.endswith("_json") and not isinstance(v, str):
            setattr(rec, k, _dumps(v))
        else:
            setattr(rec, k, v)
    rec.updated_at = datetime.now(timezone.utc)
    db.add(rec)
    db.commit()
    db.refresh(rec)
    return rec


def set_stage(
    db: Session,
    rec: JobRecord,
    stage: str,
    status: str,
    progress: float = 0.0,
    message: Optional[str] = None,
) -> JobRecord:
    stages: List[Dict[str, Any]] = _loads(rec.stages_json, default_stages())
    now = datetime.now(timezone.utc).isoformat()
    for s in stages:
        if s["stage"] == stage:
            if status == "running" and s.get("status") != "running":
                s["started_at"] = now
            if status in {"completed", "failed", "skipped"}:
                s["finished_at"] = now
                if s.get("started_at"):
                    try:
                        start = datetime.fromisoformat(s["started_at"])
                        s["duration_ms"] = int(
                            (datetime.now(timezone.utc) - start).total_seconds() * 1000
                        )
                    except Exception:  # noqa: BLE001
                        pass
            s["status"] = status
            s["progress"] = progress
            s["message"] = message
    # overall progress
    done = sum(1 for s in stages if s["status"] in {"completed", "skipped"})
    overall = done / max(len(stages), 1)
    if status == "running":
        overall = (done + progress) / max(len(stages), 1)

    fields: Dict[str, Any] = {
        "stages_json": stages,
        "progress": round(overall * 100, 2),
        "current_stage": stage if status == "running" else rec.current_stage,
        "status": stage if status == "running" else rec.status,
    }
    if status == "running":
        fields["status"] = stage
    return update_job(db, rec, **fields)


def _dubbed_audio_path(workspace: Path) -> Optional[Path]:
    for name in ("final_dubbed_audio.wav", "dubbed.wav"):
        p = workspace / "audio" / name
        if p.exists() and p.stat().st_size > 44:
            return p
    return None


def resolve_resume_stage(rec: JobRecord) -> Dict[str, str]:
    """
    Pick the earliest stage that can resume without redoing finished work.

    If TTS segment WAVs exist, restart at aligning_audio so the master track is
    rebuilt (picks up audio quality fixes) then continues through lip-sync.
    """
    workspace = Path(rec.workspace_path) if rec.workspace_path else None
    stages = {s.get("stage"): s for s in _loads(rec.stages_json, []) if isinstance(s, dict)}

    def completed(name: str) -> bool:
        return (stages.get(name) or {}).get("status") == "completed"

    has_segments = False
    has_lipsync = False
    if workspace:
        seg_dir = workspace / "audio" / "segments"
        has_segments = seg_dir.exists() and any(seg_dir.glob("*.wav"))
        has_lipsync = (workspace / "video" / "lipsynced.mp4").exists()
    has_dubbed = bool(workspace and _dubbed_audio_path(workspace))
    transcript = _loads(rec.transcript_json, {})
    has_transcript = bool(transcript.get("segments"))
    failed_stage = (rec.current_stage or "").strip()

    if has_lipsync and not completed("validating_output"):
        stage = "rendering" if not completed("rendering") else "validating_output"
        return {
            "stage": stage,
            "message": f"Resume from {stage.replace('_', ' ')} (lip-synced video kept)",
        }

    if has_segments:
        # Rebuild clean master audio, then lip-sync → finish (skip ASR/translate/TTS)
        return {
            "stage": "aligning_audio",
            "message": "Resume from audio align + lip-sync (TTS segments kept, master track rebuilt)",
        }

    if has_dubbed and failed_stage in {"lip_syncing", "rendering", "aligning_audio"}:
        return {
            "stage": "lip_syncing" if failed_stage != "aligning_audio" else "aligning_audio",
            "message": "Resume from lip-sync (dubbed audio kept)",
        }

    if has_transcript and completed("translating"):
        return {
            "stage": "generating_audio",
            "message": "Resume from TTS generation (transcript kept)",
        }

    if completed("extracting_audio") or (workspace and (workspace / "audio" / "source.wav").exists()):
        return {
            "stage": "transcribing",
            "message": "Resume from transcription",
        }

    return {
        "stage": "validating",
        "message": "Resume from the beginning (not enough checkpoints)",
    }


def to_response(rec: JobRecord, viewer_id: Optional[str] = None) -> JobResponse:
    options_raw = _loads(rec.options_json, {})
    transcript_raw = _loads(rec.transcript_json, {})
    stages_raw = _loads(rec.stages_json, [])
    workspace = Path(rec.workspace_path) if rec.workspace_path else None
    dubbed_ready = bool(workspace and _dubbed_audio_path(workspace))
    # Hide absolute server paths from the client; keep a boolean for UI play buttons.
    if transcript_raw and isinstance(transcript_raw.get("segments"), list):
        for seg in transcript_raw["segments"]:
            if not isinstance(seg, dict):
                continue
            ap = seg.get("audio_path")
            has = bool(ap and Path(str(ap)).exists())
            seg["has_audio"] = has
            seg.pop("audio_path", None)
    return JobResponse(
        job_id=rec.id,
        status=JobStatus(rec.status) if rec.status in JobStatus._value2member_map_ else JobStatus.failed,
        progress=rec.progress or 0.0,
        current_stage=rec.current_stage,
        stages=[StageProgress(**s) for s in stages_raw],
        options=JobOptions(**options_raw) if options_raw else None,
        media=_loads(rec.media_json, {}),
        transcript=Transcript(**transcript_raw) if transcript_raw else None,
        error=rec.error,
        warnings=_loads(rec.warnings_json, []),
        models_used=_loads(rec.models_json, {}),
        metrics=_loads(rec.metrics_json, {}),
        result_available=bool(rec.result_path),
        dubbed_audio_available=dubbed_ready,
        is_owner=bool(viewer_id and rec.user_id == viewer_id),
        created_at=rec.created_at,
        updated_at=rec.updated_at,
        completed_at=rec.completed_at,
    )
