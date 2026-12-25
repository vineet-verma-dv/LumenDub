"""End-to-end dubbing pipeline orchestration."""

from __future__ import annotations

import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.logging import get_logger
from app.db.session import SessionLocal
from app.models.asr import get_asr_engine
from app.models.lipsync import get_lipsync_engine, lipsync_diagnostics
from app.models.translation import get_translation_engine
from app.models.tts import get_tts_engine
from app.schemas.jobs import JobOptions, JobStatus, SubtitleMode
from app.services import job_store
from app.utils.media import (
    MediaError,
    assert_duration_match,
    build_master_audio_timeline,
    extract_audio_wav,
    free_disk_bytes,
    get_audio_duration,
    mux_video_audio,
    normalize_loudness,
    probe_media,
    validate_output_video,
    write_srt,
)

logger = get_logger(__name__)

# In-process cancellation flags
_CANCELLED: set[str] = set()


def request_cancel(job_id: str) -> None:
    _CANCELLED.add(job_id)


def is_cancelled(job_id: str) -> bool:
    return job_id in _CANCELLED


def clear_cancel(job_id: str) -> None:
    _CANCELLED.discard(job_id)


def _check_cancel(db: Session, rec, job_id: str) -> None:
    if is_cancelled(job_id):
        job_store.update_job(db, rec, status=JobStatus.cancelled.value, error="Cancelled by user")
        clear_cancel(job_id)
        raise RuntimeError("Job cancelled")


def run_pipeline(job_id: str, start_from: str = "validating", auto_continue: bool = True) -> None:
    """Run pipeline stages. Designed to execute in a background worker thread."""
    db = SessionLocal()
    try:
        rec = job_store.get_job(db, job_id)
        if not rec:
            logger.error("job_not_found", job_id=job_id)
            return
        options = JobOptions(**job_store._loads(rec.options_json, {}))
        workspace = Path(rec.workspace_path)
        original = workspace / "original" / Path(rec.original_filename or "video.mp4").name
        if not original.exists():
            # fallback: any file in original/
            files = list((workspace / "original").glob("*"))
            if not files:
                raise MediaError("Original upload missing")
            original = files[0]

        metrics: Dict[str, Any] = job_store._loads(rec.metrics_json, {})
        warnings: List[str] = job_store._loads(rec.warnings_json, [])
        models_used: Dict[str, str] = job_store._loads(rec.models_json, {})

        stages_order = [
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
        start_idx = stages_order.index(start_from) if start_from in stages_order else 0

        # --- validating ---
        if start_idx <= 0:
            _check_cancel(db, rec, job_id)
            job_store.set_stage(db, rec, "validating", "running", 0.1, "Inspecting media")
            media = probe_media(original)
            if not media.get("has_video"):
                raise MediaError("Uploaded file has no video stream")
            if not media.get("has_audio"):
                raise MediaError("Uploaded file has no audio stream")
            settings = get_settings()
            if media["duration"] > settings.max_duration_seconds:
                raise MediaError(
                    f"Duration {media['duration']:.1f}s exceeds limit {settings.max_duration_seconds}s"
                )
            if free_disk_bytes(workspace) < media["size_bytes"] * 3:
                raise MediaError("Insufficient disk space for processing")
            job_store.update_job(db, rec, media_json=media)
            job_store.set_stage(db, rec, "validating", "completed", 1.0, "Media OK")
            rec = job_store.get_job(db, job_id)

        # --- extract audio ---
        audio_path = workspace / "audio" / "source_16k.wav"
        if start_idx <= 1:
            _check_cancel(db, rec, job_id)
            job_store.set_stage(db, rec, "extracting_audio", "running", 0.2, "Extracting WAV")
            extract_audio_wav(original, audio_path, sample_rate=16000)
            # also keep higher quality reference for voice cloning
            ref_audio = workspace / "audio" / "reference_24k.wav"
            extract_audio_wav(original, ref_audio, sample_rate=24000)
            job_store.set_stage(db, rec, "extracting_audio", "completed", 1.0, "Audio extracted")
            rec = job_store.get_job(db, job_id)

        # --- transcribe ---
        if start_idx <= 2:
            _check_cancel(db, rec, job_id)
            job_store.set_stage(db, rec, "transcribing", "running", 0.1, "Loading ASR model")
            asr = get_asr_engine(options.asr_model)
            try:
                result = asr.transcribe(
                    str(audio_path if audio_path.exists() else workspace / "audio" / "source_16k.wav"),
                    language=None if options.source_language == "auto" else options.source_language,
                )
            finally:
                asr.unload()
            transcript = {
                "language": result.get("language"),
                "target_language": options.target_language,
                "segments": result.get("segments", []),
            }
            models_used["asr"] = result.get("model", options.asr_model or "faster-whisper")
            metrics["asr"] = {
                "duration_ms": result.get("duration_ms"),
                "peak_vram_mb": result.get("peak_vram_mb"),
                "language_probability": result.get("language_probability"),
            }
            job_store.update_job(
                db,
                rec,
                transcript_json=transcript,
                models_json=models_used,
                metrics_json=metrics,
            )
            job_store.set_stage(
                db,
                rec,
                "transcribing",
                "completed",
                1.0,
                f"Detected language: {result.get('language')}",
            )
            rec = job_store.get_job(db, job_id)

        # --- translate ---
        if start_idx <= 3:
            _check_cancel(db, rec, job_id)
            job_store.set_stage(db, rec, "translating", "running", 0.1, "Translating segments")
            transcript = job_store._loads(rec.transcript_json, {})
            segments = transcript.get("segments", [])
            source_lang = transcript.get("language") or options.source_language
            if source_lang == "auto":
                source_lang = "hi"
            target_lang = options.target_language or "en"
            texts = [s.get("text", "") for s in segments]
            engine = get_translation_engine(options.translation_model, source_lang, target_lang)
            try:
                translated = engine.translate(texts, source_lang, target_lang)
            finally:
                engine.unload()
            for seg, t in zip(segments, translated):
                seg["translated_text"] = t
            transcript["segments"] = segments
            transcript["target_language"] = target_lang
            models_used["translation"] = (
                options.translation_model or get_settings().translation_model or "gemini"
            )
            job_store.update_job(
                db, rec, transcript_json=transcript, models_json=models_used, metrics_json=metrics
            )
            job_store.set_stage(db, rec, "translating", "completed", 1.0, "Translation ready")
            # Pause for review unless auto_continue past review
            if not auto_continue:
                job_store.update_job(db, rec, status=JobStatus.waiting_for_review.value)
                return
            rec = job_store.get_job(db, job_id)

        # Pause point: waiting_for_review can be set by API; if status is waiting, stop here
        rec = job_store.get_job(db, job_id)
        if rec and rec.status == JobStatus.waiting_for_review.value and start_from in {
            "validating",
            "extracting_audio",
            "transcribing",
            "translating",
        }:
            return

        # --- generate audio (VoxCPM / Qwen3-TTS) ---
        if start_idx <= 4:
            _check_cancel(db, rec, job_id)
            tts_id_preview = options.tts_model or get_settings().tts_model or "voxcpm-2b"
            job_store.set_stage(
                db,
                rec,
                "generating_audio",
                "running",
                0.05,
                f"Loading TTS ({tts_id_preview})",
            )
            transcript = job_store._loads(rec.transcript_json, {})
            segments = transcript.get("segments", [])
            target_lang = transcript.get("target_language") or options.target_language
            ref = workspace / "audio" / "reference_24k.wav"
            speaker = None
            if options.voice_mode.value == "preserve":
                if not options.voice_consent:
                    warnings.append(
                        "Voice preservation requested without consent; cloning disabled."
                    )
                elif ref.exists():
                    speaker = str(ref)
                else:
                    warnings.append("Voice preservation requested but reference audio is missing.")
            elif ref.exists():
                # Qwen Base clones best with a reference; use source audio when available
                speaker = str(ref)

            tts_id = options.tts_model or get_settings().tts_model or "voxcpm-2b"
            tts = get_tts_engine(tts_id)
            seg_dir = workspace / "audio" / "segments"
            seg_dir.mkdir(parents=True, exist_ok=True)
            seen_tts_warnings: set[str] = set()
            ref_text = " ".join(
                (s.get("text") or "").strip() for s in segments if (s.get("text") or "").strip()
            )
            try:
                if speaker and hasattr(tts, "prepare_clone"):
                    job_store.set_stage(
                        db, rec, "generating_audio", "running", 0.08, "Building voice clone prompt"
                    )
                    try:
                        tts.prepare_clone(speaker, ref_text, language=target_lang)  # type: ignore[attr-defined]
                    except TypeError:
                        tts.prepare_clone(speaker, ref_text)  # type: ignore[attr-defined]
                for i, seg in enumerate(segments):
                    _check_cancel(db, rec, job_id)
                    text = (seg.get("translated_text") or "").strip()
                    out_wav = seg_dir / f"{seg['id']}.wav"
                    if not text:
                        continue
                    try:
                        result = tts.synthesize(
                            text=text,
                            language=target_lang,
                            output_path=str(out_wav),
                            speaker_wav=speaker,
                        )
                    except Exception as exc:  # noqa: BLE001
                        raise RuntimeError(
                            f"Generating dubbed audio failed ({tts_id}). {exc}"
                        ) from exc
                    w = result.get("warning")
                    if w and w not in seen_tts_warnings:
                        warnings.append(w)
                        seen_tts_warnings.add(w)
                    seg["audio_path"] = str(out_wav)
                    seg["generated_duration"] = result.get("duration")
                    models_used["tts"] = result.get("model", tts_id)
                    job_store.set_stage(
                        db,
                        rec,
                        "generating_audio",
                        "running",
                        (i + 1) / max(len(segments), 1),
                        f"{tts_id} {i + 1}/{len(segments)}",
                    )
                    rec = job_store.get_job(db, job_id)
            finally:
                tts.unload()
                # Hard VRAM reclaim so lip-sync can use nearly the full GPU
                from app.models.vram import offload_vram

                metrics["vram_after_tts"] = offload_vram(reason="post_tts_before_timeline")
            transcript["segments"] = segments
            job_store.update_job(
                db,
                rec,
                transcript_json=transcript,
                models_json=models_used,
                warnings_json=warnings,
                metrics_json=metrics,
            )
            job_store.set_stage(db, rec, "generating_audio", "completed", 1.0, "Speech generated")
            rec = job_store.get_job(db, job_id)

        # --- align audio: absolute silent canvas + timestamp placement ---
        dubbed_audio = workspace / "audio" / "final_dubbed_audio.wav"
        # Keep legacy filename as a copy for older Wav2Lip / debug paths
        dubbed_audio_legacy = workspace / "audio" / "dubbed.wav"
        source_duration = 0.0
        if start_idx <= 5:
            _check_cancel(db, rec, job_id)
            job_store.set_stage(
                db,
                rec,
                "aligning_audio",
                "running",
                0.2,
                "Building absolute master audio timeline",
            )
            transcript = job_store._loads(rec.transcript_json, {})
            segments = transcript.get("segments", [])
            media = job_store._loads(rec.media_json, {})
            # Always re-probe the original video — never trust a stale/short duration
            source_duration = float(probe_media(original).get("duration") or 0.0)
            if source_duration <= 0.1:
                source_duration = float(media.get("duration") or 0.0)
            if source_duration <= 0.1:
                raise MediaError("Cannot determine source video duration for timeline")
            # Persist authoritative duration for later mux / validation
            media["duration"] = source_duration
            job_store.update_job(db, rec, media_json=media)

            # Repair audio_path pointers from disk (resume after failed lip-sync)
            seg_dir = workspace / "audio" / "segments"
            for seg in segments:
                ap = seg.get("audio_path")
                if ap and Path(str(ap)).exists():
                    continue
                sid = seg.get("id")
                if not sid:
                    continue
                cand = seg_dir / f"{sid}.wav"
                if cand.exists():
                    seg["audio_path"] = str(cand)
            transcript["segments"] = segments
            job_store.update_job(db, rec, transcript_json=transcript)

            if not any(seg.get("audio_path") and Path(seg["audio_path"]).exists() for seg in segments):
                raise MediaError("No generated audio segments to align")

            raw_timeline = workspace / "audio" / "dubbed_raw.wav"
            # Native TTS rate (VoxCPM 48k) — avoid 24k downsample + loudnorm damage
            build_master_audio_timeline(
                segments,
                raw_timeline,
                total_duration=source_duration,
                sample_rate=None,
            )
            import shutil

            try:
                normalize_loudness(raw_timeline, dubbed_audio)
            except Exception as exc:  # noqa: BLE001
                logger.warning("peak_norm_failed_using_raw", error=str(exc))
                shutil.copy2(raw_timeline, dubbed_audio)

            try:
                assert_duration_match(dubbed_audio, source_duration, label="final_dubbed_audio")
            except MediaError:
                logger.warning("timeline_duration_drift_using_raw")
                shutil.copy2(raw_timeline, dubbed_audio)
                assert_duration_match(dubbed_audio, source_duration, label="final_dubbed_audio")

            shutil.copy2(dubbed_audio, dubbed_audio_legacy)
            try:
                import soundfile as sf

                timeline_sr = int(sf.info(str(dubbed_audio)).samplerate)
            except Exception:  # noqa: BLE001
                timeline_sr = 48000
            metrics["timeline"] = {
                "source_duration_s": source_duration,
                "dubbed_audio_duration_s": get_audio_duration(dubbed_audio),
                "sample_rate": timeline_sr,
                "method": "build_master_audio_timeline",
            }
            job_store.update_job(db, rec, metrics_json=metrics)
            job_store.set_stage(
                db,
                rec,
                "aligning_audio",
                "completed",
                1.0,
                f"Master timeline {source_duration:.2f}s ready",
            )
            rec = job_store.get_job(db, job_id)
        else:
            media = job_store._loads(rec.media_json, {})
            source_duration = float(media.get("duration") or 0.0)
            if source_duration <= 0.1 and original.exists():
                source_duration = float(probe_media(original).get("duration") or 0.0)
            if not dubbed_audio.exists() and dubbed_audio_legacy.exists():
                dubbed_audio = dubbed_audio_legacy

        # --- lip sync ---
        lipsync_video = workspace / "video" / "lipsynced.mp4"
        if start_idx <= 6:
            _check_cancel(db, rec, job_id)
            job_store.set_stage(
                db,
                rec,
                "lip_syncing",
                "running",
                0.1,
                "Freeing GPU memory before lip-sync",
            )
            from app.models.vram import offload_vram, vram_snapshot

            # Second hard offload right before lip-sync (TTS may have left residual allocs)
            metrics["vram_before_lipsync"] = offload_vram(reason="pre_lipsync", rounds=4)
            snap = vram_snapshot()
            logger.info("lipsync_vram_ready", **snap)
            if source_duration <= 0.1:
                source_duration = float(probe_media(original).get("duration") or 0.0)
            if dubbed_audio.exists():
                assert_duration_match(
                    dubbed_audio, source_duration, label="dubbed audio before lip-sync"
                )
            engine = get_lipsync_engine(options.lipsync_model)
            diag = lipsync_diagnostics()
            metrics["lipsync_diagnostics"] = diag
            free_mb = snap.get("free_mb")
            job_store.set_stage(
                db,
                rec,
                "lip_syncing",
                "running",
                0.35,
                f"Running {options.lipsync_model} on GPU"
                + (f" ({free_mb:.0f} MB free)" if free_mb is not None else ""),
            )
            try:
                result = engine.sync(
                    video_path=str(original),
                    audio_path=str(dubbed_audio if dubbed_audio.exists() else dubbed_audio_legacy),
                    output_path=str(lipsync_video),
                    force_duration=source_duration,
                )
            finally:
                engine.unload()
                metrics["vram_after_lipsync"] = offload_vram(reason="post_lipsync", rounds=2)
            models_used["lipsync"] = result.get("model", options.lipsync_model)
            if result.get("warning"):
                warnings.append(result["warning"])
            if result.get("lipsync_applied") is not True and options.lipsync_model not in {
                "audio-replace",
                "none",
                "skip",
            }:
                raise RuntimeError(
                    "Lip-sync did not apply. Install LatentSync/MuseTalk "
                    "(scripts/setup_lipsync_models.ps1) or VideoReTalking "
                    "(scripts/setup_video_retalking.ps1), and ensure a visible face."
                )
            metrics["lipsync"] = {
                "ms": result.get("ms"),
                "peak_vram_mb": result.get("peak_vram_mb"),
                "lipsync_applied": result.get("lipsync_applied"),
            }
            job_store.update_job(
                db, rec, models_json=models_used, warnings_json=warnings, metrics_json=metrics
            )
            job_store.set_stage(
                db,
                rec,
                "lip_syncing",
                "completed",
                1.0,
                result.get("model", "done"),
            )
            rec = job_store.get_job(db, job_id)

        # --- render ---
        final_path = workspace / "output" / "dubbed.mp4"
        if start_idx <= 7:
            _check_cancel(db, rec, job_id)
            job_store.set_stage(db, rec, "rendering", "running", 0.2, "Rendering MP4")
            if source_duration <= 0.1:
                source_duration = float(probe_media(original).get("duration") or 0.0)
            transcript = job_store._loads(rec.transcript_json, {})
            srt_path = workspace / "output" / "subtitles.srt"
            write_srt(transcript.get("segments", []), srt_path)
            video_in = lipsync_video if lipsync_video.exists() else original
            audio_in = dubbed_audio if dubbed_audio.exists() else dubbed_audio_legacy
            burn = options.subtitle_mode == SubtitleMode.burned
            soft = options.subtitle_mode == SubtitleMode.soft
            # Lock export length to the ORIGINAL video — never to a shortened Wav2Lip clip
            mux_video_audio(
                video_path=video_in,
                audio_path=audio_in,
                output_path=final_path,
                subtitle_path=srt_path if (burn or soft) else None,
                burn_subtitles=burn,
                force_duration=source_duration,
            )
            job_store.update_job(db, rec, result_path=str(final_path))
            job_store.set_stage(db, rec, "rendering", "completed", 1.0, "Render complete")
            rec = job_store.get_job(db, job_id)

        # --- validate output ---
        if start_idx <= 8:
            _check_cancel(db, rec, job_id)
            job_store.set_stage(db, rec, "validating_output", "running", 0.5, "Validating output")
            if source_duration <= 0.1:
                source_duration = float(probe_media(original).get("duration") or 0.0)
            info = validate_output_video(final_path, expected_duration=source_duration)
            metrics["output"] = info
            job_store.update_job(
                db,
                rec,
                status=JobStatus.completed.value,
                progress=100.0,
                metrics_json=metrics,
                warnings_json=warnings,
                models_json=models_used,
                completed_at=datetime.now(timezone.utc),
                result_path=str(final_path),
            )
            job_store.set_stage(db, rec, "validating_output", "completed", 1.0, "Output valid")
            logger.info("pipeline_completed", job_id=job_id, duration_s=source_duration)
    except Exception as exc:  # noqa: BLE001
        logger.error("pipeline_failed", job_id=job_id, error=str(exc), tb=traceback.format_exc())
        rec = job_store.get_job(db, job_id)
        if rec and rec.status != JobStatus.cancelled.value:
            stage = rec.current_stage or "failed"
            try:
                job_store.set_stage(db, rec, stage, "failed", 0.0, str(exc))
            except Exception:  # noqa: BLE001
                pass
            job_store.update_job(
                db,
                rec,
                status=JobStatus.failed.value,
                error=str(exc),
            )
    finally:
        db.close()
