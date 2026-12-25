"""REST API routes."""

from __future__ import annotations

import asyncio
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncGenerator, Dict, List, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from fastapi.responses import FileResponse, JSONResponse
from sqlalchemy.orm import Session
from sse_starlette.sse import EventSourceResponse

from app.api.deps import current_user, current_user_optional
from app.core.config import get_settings
from app.core.system_info import get_system_capabilities
from app.db.models import JobRecord, UserRecord
from app.db.session import get_db
from app.models.lipsync import lipsync_diagnostics
from app.schemas.jobs import (
    JobCreateResponse,
    JobListResponse,
    JobOptions,
    JobResponse,
    JobStatus,
    SubtitleMode,
    TranscriptUpdate,
    VoiceMode,
)
from app.services import job_store
from app.services.pipeline import clear_cancel, request_cancel, run_pipeline
from app.utils.paths import ensure_within, new_job_id, safe_filename
from app.workers.local_worker import get_worker

router = APIRouter(prefix="/api")


def _owned_job(db: Session, job_id: str, user: UserRecord) -> JobRecord:
    rec = job_store.get_job(db, job_id)
    # 404 (not 403) so other users cannot probe which job IDs exist.
    if not rec or rec.user_id != user.id:
        raise HTTPException(404, "Job not found")
    return rec


def _readable_job(db: Session, job_id: str, user: Optional[UserRecord]) -> JobRecord:
    """Owner access, plus read-only public access to the pinned demo job."""
    rec = job_store.get_job(db, job_id)
    if rec and job_id in get_settings().pinned_job_id_set:
        return rec
    if user is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Sign in required")
    if not rec or rec.user_id != user.id:
        raise HTTPException(404, "Job not found")
    return rec


def _parse_options(
    source_language: str,
    target_language: str,
    voice_mode: str,
    voice_consent: bool,
    lipsync_model: str,
    subtitle_mode: str,
    asr_model: Optional[str],
    translation_model: Optional[str],
    tts_model: Optional[str],
    output_resolution: str,
    quality: str,
) -> JobOptions:
    return JobOptions(
        source_language=source_language,
        target_language=target_language,
        voice_mode=VoiceMode(voice_mode),
        voice_consent=voice_consent,
        lipsync_model=lipsync_model,
        subtitle_mode=SubtitleMode(subtitle_mode),
        asr_model=asr_model,
        translation_model=translation_model,
        tts_model=tts_model,
        output_resolution=output_resolution,
        quality=quality,
    )


@router.get("/health")
def health() -> Dict[str, Any]:
    settings = get_settings()
    gemini: Dict[str, Any] = {
        "model": settings.gemini_model,
        "fallbacks": settings.gemini_fallback_models,
        "keys_configured": bool(settings.gemini_api_key or settings.gemini_api_keys),
    }
    try:
        from app.models.gemini_translate import GeminiTranslator

        gt = GeminiTranslator()
        gemini["chain"] = gt.models
        gemini["key_count"] = len(gt.api_keys)
        gemini["primary_key_suffix"] = gt.api_keys[0][-8:] if gt.api_keys else ""
    except Exception as exc:  # noqa: BLE001
        gemini["error"] = str(exc)[:200]
    return {
        "status": "ok",
        "time": datetime.now(timezone.utc).isoformat(),
        "app": settings.app_name,
        "gemini": gemini,
    }


@router.get("/system/capabilities")
def capabilities() -> Dict[str, Any]:
    caps = get_system_capabilities()
    caps["lipsync"] = lipsync_diagnostics()
    # model registry
    reg = get_settings().models_path / "registry.json"
    if not reg.exists():
        # project models/registry.json
        reg = get_settings().project_root / "models" / "registry.json"
    if reg.exists():
        caps["model_registry"] = json.loads(reg.read_text(encoding="utf-8"))
    return caps


@router.get("/models")
def list_models() -> Dict[str, Any]:
    reg = get_settings().project_root / "models" / "registry.json"
    if not reg.exists():
        return {"models": []}
    return json.loads(reg.read_text(encoding="utf-8"))


@router.get("/jobs", response_model=JobListResponse)
def list_jobs(
    bucket: Optional[str] = None,
    limit: int = 100,
    db: Session = Depends(get_db),
    user: UserRecord = Depends(current_user),
) -> JobListResponse:
    """List the signed-in user's jobs. bucket=running|history filters active vs finished."""
    if bucket is not None and bucket not in {"running", "history"}:
        raise HTTPException(400, "bucket must be 'running', 'history', or omitted")
    rows = job_store.list_jobs(db, user_id=user.id, bucket=bucket, limit=limit)

    hist = list(job_store.HISTORY_STATUSES)
    mine = db.query(JobRecord).filter(JobRecord.user_id == user.id)
    running_count = mine.filter(JobRecord.status.notin_(hist)).count()
    history_count = mine.filter(JobRecord.status.in_(hist)).count()
    return JobListResponse(
        jobs=[job_store.to_summary(r) for r in rows],
        total=len(rows),
        running_count=int(running_count),
        history_count=int(history_count),
    )


@router.post("/jobs", response_model=JobCreateResponse)
async def create_job(
    file: UploadFile = File(...),
    source_language: str = Form("auto"),
    target_language: str = Form("en"),
    voice_mode: str = Form("default"),
    voice_consent: bool = Form(False),
    lipsync_model: str = Form("wav2lip-gan"),
    subtitle_mode: str = Form("soft"),
    asr_model: Optional[str] = Form(None),
    translation_model: Optional[str] = Form(None),
    tts_model: Optional[str] = Form(None),
    output_resolution: str = Form("original"),
    quality: str = Form("balanced"),
    auto_start: bool = Form(True),
    pause_for_review: bool = Form(True),
    db: Session = Depends(get_db),
    user: UserRecord = Depends(current_user),
) -> JobCreateResponse:
    settings = get_settings()
    filename = safe_filename(file.filename or "video.mp4")
    ext = Path(filename).suffix.lower()
    if ext not in settings.allowed_extension_list:
        raise HTTPException(400, f"Unsupported extension {ext}")

    # Size guard via spool
    job_id = new_job_id()
    workspace = settings.jobs_path / job_id
    original_dir = workspace / "original"
    original_dir.mkdir(parents=True, exist_ok=True)
    dest = original_dir / filename

    size = 0
    with dest.open("wb") as out:
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            size += len(chunk)
            if size > settings.max_upload_bytes:
                out.close()
                shutil.rmtree(workspace, ignore_errors=True)
                raise HTTPException(413, f"File exceeds {settings.max_upload_mb} MB")
            out.write(chunk)

    options = _parse_options(
        source_language,
        target_language,
        voice_mode,
        voice_consent,
        lipsync_model,
        subtitle_mode,
        asr_model,
        translation_model,
        tts_model,
        output_resolution,
        quality,
    )
    job_store.create_job(db, job_id, str(workspace), filename, options, user_id=user.id)

    if auto_start:
        worker = get_worker()
        # Run through translation then pause for review by default
        worker.submit(
            job_id,
            run_pipeline,
            job_id,
            "validating",
            not pause_for_review,
        )

    return JobCreateResponse(
        job_id=job_id,
        status=JobStatus.queued,
        message="Job created" + (" and queued" if auto_start else ""),
    )


@router.get("/jobs/{job_id}", response_model=JobResponse)
def get_job(
    job_id: str,
    db: Session = Depends(get_db),
    user: Optional[UserRecord] = Depends(current_user_optional),
) -> JobResponse:
    rec = _readable_job(db, job_id, user)
    return job_store.to_response(rec, user.id if user else None)


@router.get("/jobs/{job_id}/events")
async def job_events(
    job_id: str,
    db: Session = Depends(get_db),
    user: Optional[UserRecord] = Depends(current_user_optional),
) -> EventSourceResponse:
    _readable_job(db, job_id, user)
    viewer_id = user.id if user else None

    async def gen() -> AsyncGenerator[Dict[str, str], None]:
        last = None
        while True:
            session = next(get_db())
            try:
                r = job_store.get_job(session, job_id)
                if not r:
                    yield {"event": "error", "data": json.dumps({"detail": "missing"})}
                    break
                payload = job_store.to_response(r, viewer_id).model_dump(mode="json")
                serialized = json.dumps(payload)
                if serialized != last:
                    yield {"event": "job", "data": serialized}
                    last = serialized
                if r.status in {
                    JobStatus.completed.value,
                    JobStatus.failed.value,
                    JobStatus.cancelled.value,
                    JobStatus.waiting_for_review.value,
                }:
                    break
            finally:
                session.close()
            await asyncio.sleep(1.0)

    return EventSourceResponse(gen())


@router.post("/jobs/{job_id}/transcribe", response_model=JobResponse)
def transcribe(
    job_id: str, db: Session = Depends(get_db), user: UserRecord = Depends(current_user)
) -> JobResponse:
    rec = _owned_job(db, job_id, user)
    get_worker().submit(job_id, run_pipeline, job_id, "transcribing", False)
    return job_store.to_response(rec, user.id)


@router.post("/jobs/{job_id}/translate", response_model=JobResponse)
def translate(
    job_id: str, db: Session = Depends(get_db), user: UserRecord = Depends(current_user)
) -> JobResponse:
    rec = _owned_job(db, job_id, user)
    get_worker().submit(job_id, run_pipeline, job_id, "translating", False)
    return job_store.to_response(rec, user.id)


@router.put("/jobs/{job_id}/transcript", response_model=JobResponse)
def update_transcript(
    job_id: str,
    body: TranscriptUpdate,
    db: Session = Depends(get_db),
    user: UserRecord = Depends(current_user),
) -> JobResponse:
    rec = _owned_job(db, job_id, user)
    data = body.model_dump()
    job_store.update_job(db, rec, transcript_json=data)
    rec = job_store.get_job(db, job_id)
    return job_store.to_response(rec, user.id)  # type: ignore[arg-type]


@router.post("/jobs/{job_id}/generate-audio", response_model=JobResponse)
def generate_audio(
    job_id: str, db: Session = Depends(get_db), user: UserRecord = Depends(current_user)
) -> JobResponse:
    rec = _owned_job(db, job_id, user)
    # Continue from audio generation through completion
    get_worker().submit(job_id, run_pipeline, job_id, "generating_audio", True)
    job_store.update_job(db, rec, status=JobStatus.generating_audio.value)
    rec = job_store.get_job(db, job_id)
    return job_store.to_response(rec, user.id)  # type: ignore[arg-type]


@router.post("/jobs/{job_id}/lip-sync", response_model=JobResponse)
def lip_sync(
    job_id: str, db: Session = Depends(get_db), user: UserRecord = Depends(current_user)
) -> JobResponse:
    rec = _owned_job(db, job_id, user)
    get_worker().submit(job_id, run_pipeline, job_id, "lip_syncing", True)
    return job_store.to_response(rec, user.id)


@router.post("/jobs/{job_id}/render", response_model=JobResponse)
def render(
    job_id: str, db: Session = Depends(get_db), user: UserRecord = Depends(current_user)
) -> JobResponse:
    rec = _owned_job(db, job_id, user)
    get_worker().submit(job_id, run_pipeline, job_id, "rendering", True)
    return job_store.to_response(rec, user.id)


@router.post("/jobs/{job_id}/continue", response_model=JobResponse)
def continue_job(
    job_id: str, db: Session = Depends(get_db), user: UserRecord = Depends(current_user)
) -> JobResponse:
    """Continue after transcript review (generate audio → finish)."""
    rec = _owned_job(db, job_id, user)
    get_worker().submit(job_id, run_pipeline, job_id, "generating_audio", True)
    job_store.update_job(db, rec, status=JobStatus.generating_audio.value, error=None)
    rec = job_store.get_job(db, job_id)
    return job_store.to_response(rec, user.id)  # type: ignore[arg-type]


@router.post("/jobs/{job_id}/resume", response_model=JobResponse)
def resume_job(
    job_id: str, db: Session = Depends(get_db), user: UserRecord = Depends(current_user)
) -> JobResponse:
    """
    Resume a failed/cancelled job from the latest safe checkpoint.

    Skips finished stages (e.g. keeps TTS WAVs, rebuilds master track, retries lip-sync).
    """
    from app.services.pipeline import clear_cancel

    rec = _owned_job(db, job_id, user)
    if rec.status not in {
        JobStatus.failed.value,
        JobStatus.cancelled.value,
        JobStatus.waiting_for_resources.value,
    }:
        raise HTTPException(
            400,
            f"Job is '{rec.status}' — resume is only for failed/cancelled jobs. "
            "Use Cancel first if a run is stuck.",
        )
    plan = job_store.resolve_resume_stage(rec)
    stage = plan["stage"]
    clear_cancel(job_id)
    # Reset the failed stage marker so UI shows running again
    try:
        job_store.set_stage(db, rec, stage, "pending", 0.0, plan["message"])
    except Exception:  # noqa: BLE001
        pass
    job_store.update_job(
        db,
        rec,
        status=stage,
        error=None,
        current_stage=stage,
    )
    get_worker().submit(job_id, run_pipeline, job_id, stage, True)
    rec = job_store.get_job(db, job_id)
    return job_store.to_response(rec, user.id)  # type: ignore[arg-type]


@router.post("/jobs/{job_id}/cancel", response_model=JobResponse)
def cancel_job(
    job_id: str, db: Session = Depends(get_db), user: UserRecord = Depends(current_user)
) -> JobResponse:
    rec = _owned_job(db, job_id, user)
    request_cancel(job_id)
    job_store.update_job(db, rec, status=JobStatus.cancelled.value, error="Cancel requested")
    rec = job_store.get_job(db, job_id)
    return job_store.to_response(rec, user.id)  # type: ignore[arg-type]


@router.get("/jobs/{job_id}/result")
def get_result(
    job_id: str,
    db: Session = Depends(get_db),
    user: Optional[UserRecord] = Depends(current_user_optional),
):
    rec = _readable_job(db, job_id, user)
    if not rec.result_path:
        raise HTTPException(404, "Result not ready")
    path = Path(rec.result_path)
    settings = get_settings()
    try:
        ensure_within(settings.jobs_path, path)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    if not path.exists():
        raise HTTPException(404, "Result file missing")
    return FileResponse(path, media_type="video/mp4", filename=f"{job_id}_dubbed.mp4")


@router.get("/jobs/{job_id}/original")
def get_original(
    job_id: str,
    db: Session = Depends(get_db),
    user: Optional[UserRecord] = Depends(current_user_optional),
):
    rec = _readable_job(db, job_id, user)
    workspace = Path(rec.workspace_path)
    files = list((workspace / "original").glob("*"))
    if not files:
        raise HTTPException(404, "Original missing")
    return FileResponse(files[0], filename=files[0].name)


@router.get("/jobs/{job_id}/audio/{segment_id}")
def get_segment_audio(
    job_id: str,
    segment_id: str,
    db: Session = Depends(get_db),
    user: Optional[UserRecord] = Depends(current_user_optional),
):
    rec = _readable_job(db, job_id, user)
    path = Path(rec.workspace_path) / "audio" / "segments" / f"{segment_id}.wav"
    settings = get_settings()
    try:
        ensure_within(settings.jobs_path, path)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    if not path.exists():
        raise HTTPException(404, "Segment audio not found")
    return FileResponse(path, media_type="audio/wav")


@router.get("/jobs/{job_id}/dubbed-audio")
def get_dubbed_audio(
    job_id: str,
    db: Session = Depends(get_db),
    user: Optional[UserRecord] = Depends(current_user_optional),
):
    """Full dubbed TTS master track — available after align, while lip-sync may still run."""
    rec = _readable_job(db, job_id, user)
    path = job_store._dubbed_audio_path(Path(rec.workspace_path))
    if not path:
        raise HTTPException(404, "Dubbed audio not ready yet")
    settings = get_settings()
    try:
        ensure_within(settings.jobs_path, path)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return FileResponse(
        path,
        media_type="audio/wav",
        filename=f"{job_id}_dubbed.wav",
        headers={"Cache-Control": "no-store"},
    )


@router.delete("/jobs/{job_id}")
def delete_job(
    job_id: str, db: Session = Depends(get_db), user: UserRecord = Depends(current_user)
) -> Dict[str, str]:
    settings = get_settings()
    rec = _owned_job(db, job_id, user)
    if job_id in settings.pinned_job_id_set:
        raise HTTPException(403, "Pinned demo job cannot be deleted")
    request_cancel(job_id)
    clear_cancel(job_id)
    workspace = Path(rec.workspace_path) if rec.workspace_path else None
    if workspace is not None:
        try:
            ensure_within(settings.jobs_path, workspace)
            if workspace.exists():
                shutil.rmtree(workspace, ignore_errors=True)
        except ValueError:
            # Stale/orphaned workspace path — still drop the DB row for cleanup.
            pass
    db.delete(rec)
    db.commit()
    return {"status": "deleted", "job_id": job_id}
