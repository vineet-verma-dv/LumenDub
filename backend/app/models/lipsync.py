"""Lip-sync engines: memory-safe Wav2Lip GAN for RTX A4000 (16GB)."""

from __future__ import annotations

import gc
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.core.config import get_settings
from app.core.logging import get_logger
from app.models.base import LipSyncEngine, get_compute_device, peak_vram_mb, release_cuda
from app.utils.media import mux_video_audio, pad_or_trim_video_to_duration, probe_media, run_ffmpeg

logger = get_logger(__name__)

# Conservative defaults for ~6–8GB VRAM laptops (also safe on 16GB cards)
FACE_DET_BATCH = 1
WAV2LIP_BATCH = 4
MAX_WIDTH = 640
CHUNK_SECONDS = 3.0
INFER_TIMEOUT_PER_CHUNK = 900
# LatentSync loads full decoded frames into CPU RAM — cap width to avoid 20GB RAM spikes
LATENTSYNC_MAX_WIDTH = 720


def _cuda_alloc_env() -> str:
    """Windows CUDA allocator does not support expandable_segments."""
    if sys.platform.startswith("win"):
        return "max_split_size_mb:128"
    return "max_split_size_mb:128,expandable_segments:True"


def _project_venv_python() -> str:
    """Prefer backend\\.venv python even if uvicorn re-exec'd as system Python on Windows."""
    settings = get_settings()
    for cand in (
        settings.project_root / "backend" / ".venv" / "Scripts" / "python.exe",
        Path(sys.executable),
    ):
        if cand.exists():
            return str(cand)
    return sys.executable


def _run_logged_subprocess(
    cmd: List[str],
    *,
    cwd: str,
    env: Dict[str, str],
    log_path: Path,
    timeout: int,
) -> subprocess.CompletedProcess:
    """
    Run a long GPU job without PIPE deadlock.

    capture_output=True + tqdm/progress prints will fill the OS pipe buffer and
    freeze the child (looks like 'stuck offloading' with low GPU util).
    """
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", encoding="utf-8", errors="replace") as logf:
        logf.write("CMD: " + " ".join(cmd) + "\n\n")
        logf.flush()
        try:
            proc = subprocess.run(
                cmd,
                cwd=cwd,
                env=env,
                stdout=logf,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            detail = _tail_log(log_path)
            hours = timeout / 3600.0
            raise RuntimeError(
                f"Lip-sync timed out after {hours:.1f}h. "
                f"On 16GB GPUs prefer latentsync-1.5 or musetalk (not latentsync-1.6). "
                f"Last log:\n{detail.strip() or '(empty)'}"
            ) from exc
    return proc


def _tail_log(log_path: Path, max_chars: int = 4000) -> str:
    try:
        text = log_path.read_text(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        return ""
    # Prefer the real traceback over tqdm download spam
    tb = text.rfind("Traceback (most recent call last):")
    if tb >= 0:
        return text[tb:][-max_chars:]
    # Drop dense progress-bar noise from older logs
    lines = [
        ln
        for ln in text.splitlines()
        if "MB/s]" not in ln and "it/s]" not in ln and "kB/s]" not in ln
    ]
    cleaned = "\n".join(lines)
    return (cleaned or text)[-max_chars:]


def _purge_gpu_memory() -> None:
    """Free as much parent-process CUDA memory as possible before Wav2Lip subprocess."""
    release_cuda()
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
            # Reset peak stats for cleaner diagnostics in child is separate
    except Exception as exc:  # noqa: BLE001
        logger.warning("gpu_purge_partial", error=str(exc))


class Wav2LipEngine(LipSyncEngine):
    """
    Wav2Lip + GAN with VRAM-safe settings for ~6–8GB GPUs:
      - downscale to max 640p
      - face_det_batch_size=1, wav2lip_batch_size=4
      - process in ~3s temporal chunks then concatenate
    """

    def __init__(self):
        self.device = get_compute_device()
        settings = get_settings()
        self.root = settings.models_path / "wav2lip"
        self.checkpoint = self.root / "checkpoints" / "wav2lip_gan.pth"
        self.repo = self.root / "repo"
        self.s3fd = self.repo / "face_detection" / "detection" / "sfd" / "s3fd.pth"
        self._loaded = False

    def available(self) -> bool:
        return (
            self.checkpoint.exists()
            and self.checkpoint.stat().st_size > 100_000_000
            and self.repo.exists()
            and (self.repo / "inference.py").exists()
            and self.s3fd.exists()
        )

    def status(self) -> Dict[str, Any]:
        return {
            "engine": "wav2lip-gan",
            "checkpoint_present": self.checkpoint.exists(),
            "checkpoint_mb": round(self.checkpoint.stat().st_size / (1024**2), 1)
            if self.checkpoint.exists()
            else 0,
            "repo_present": self.repo.exists(),
            "s3fd_present": self.s3fd.exists(),
            "ready": self.available(),
            "device": self.device,
            "expected_vram_mb": 2500,
            "memory_mode": {
                "max_width": MAX_WIDTH,
                "chunk_seconds": CHUNK_SECONDS,
                "face_det_batch_size": FACE_DET_BATCH,
                "wav2lip_batch_size": WAV2LIP_BATCH,
            },
            "licence_note": (
                "Wav2Lip research weights - verify licence before commercial use."
            ),
        }

    def load(self) -> None:
        if not self.available():
            raise RuntimeError(
                "Wav2Lip is not ready. Expected checkpoint + repo + s3fd face detector under "
                f"{self.root}. Run scripts/setup_wav2lip.ps1."
            )
        self._loaded = True

    def unload(self) -> None:
        self._loaded = False
        _purge_gpu_memory()

    def _run_wav2lip_once(
        self,
        face: Path,
        audio: Path,
        outfile: Path,
        env: Dict[str, str],
    ) -> None:
        if outfile.exists():
            outfile.unlink()
        inference = self.repo / "inference.py"
        # Work in an isolated temp dir so concurrent chunk runs don't clash on temp/result.avi
        chunk_cwd = outfile.parent / f"cwd_{outfile.stem}"
        if chunk_cwd.exists():
            shutil.rmtree(chunk_cwd, ignore_errors=True)
        chunk_cwd.mkdir(parents=True, exist_ok=True)
        (chunk_cwd / "temp").mkdir(exist_ok=True)
        # Copy/symlink is heavy; instead chdir to repo but set unique outfile and
        # patch by using a unique temp via cwd copy of only needed structure.
        # Simplest reliable approach: run from repo with serialized chunks (one at a time).
        cmd = [
            _project_venv_python(),
            str(inference),
            "--checkpoint_path",
            str(self.checkpoint),
            "--face",
            str(face),
            "--audio",
            str(audio),
            "--outfile",
            str(outfile),
            "--pads",
            "0",
            "20",
            "0",
            "0",
            "--resize_factor",
            "1",
            "--face_det_batch_size",
            str(FACE_DET_BATCH),
            "--wav2lip_batch_size",
            str(WAV2LIP_BATCH),
        ]
        log_path = outfile.with_suffix(".log")
        logger.info("wav2lip_chunk", face=str(face), audio=str(audio), out=str(outfile))
        proc = _run_logged_subprocess(
            cmd,
            cwd=str(self.repo),
            env=env,
            log_path=log_path,
            timeout=INFER_TIMEOUT_PER_CHUNK,
        )
        if proc.returncode != 0 or not outfile.exists():
            detail = _tail_log(log_path, 3000)
            raise RuntimeError(f"Wav2Lip chunk failed:\n{detail.strip() or 'unknown error'}")

    def sync(
        self, video_path: str, audio_path: str, output_path: str, **kwargs: Any
    ) -> Dict[str, Any]:
        self.load()
        _purge_gpu_memory()

        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.exists():
            out.unlink()

        work = out.parent / "wav2lip_work"
        if work.exists():
            shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True, exist_ok=True)

        t0 = time.perf_counter()
        info = probe_media(Path(video_path))
        width = int((info.get("video") or {}).get("width") or 0)
        # Prefer caller-provided source duration (absolute timeline length)
        force_duration = float(kwargs.get("force_duration") or 0.0)
        duration = force_duration if force_duration > 0.1 else float(info.get("duration") or 0.0)
        if duration <= 0:
            duration = float(probe_media(Path(audio_path)).get("duration") or 0.0)

        # Always normalize to <=MAX_WIDTH / 25fps to keep face-det activations small
        scaled = work / "scaled.mp4"
        scale_expr = f"scale='min({MAX_WIDTH},iw)':-2"
        run_ffmpeg(
            [
                "-i",
                str(video_path),
                "-vf",
                f"{scale_expr},fps=25",
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                str(scaled),
            ],
            timeout=600,
        )

        env = os.environ.copy()
        env["PYTORCH_CUDA_ALLOC_CONF"] = _cuda_alloc_env()
        if self.device == "cpu":
            env["CUDA_VISIBLE_DEVICES"] = ""

        # Ensure ffmpeg on PATH for Wav2Lip's internal mux
        from app.core.system_info import find_ffmpeg

        ff = find_ffmpeg()
        if ff:
            env["PATH"] = str(Path(ff).parent) + os.pathsep + env.get("PATH", "")

        n_chunks = max(1, int(math.ceil(duration / CHUNK_SECONDS)))
        chunk_outs: List[Path] = []
        logger.info(
            "wav2lip_plan",
            width=width,
            duration=round(duration, 2),
            chunks=n_chunks,
            max_width=MAX_WIDTH,
            face_det_batch=FACE_DET_BATCH,
            wav2lip_batch=WAV2LIP_BATCH,
        )

        try:
            for i in range(n_chunks):
                start = i * CHUNK_SECONDS
                # Last chunk: take remaining time with small pad
                length = CHUNK_SECONDS if i < n_chunks - 1 else max(0.2, duration - start + 0.05)
                v_chunk = work / f"v_{i:03d}.mp4"
                a_chunk = work / f"a_{i:03d}.wav"
                o_chunk = work / f"o_{i:03d}.mp4"

                run_ffmpeg(
                    [
                        "-ss",
                        f"{start:.3f}",
                        "-t",
                        f"{length:.3f}",
                        "-i",
                        str(scaled),
                        "-an",
                        "-c:v",
                        "libx264",
                        "-preset",
                        "veryfast",
                        "-crf",
                        "18",
                        "-pix_fmt",
                        "yuv420p",
                        str(v_chunk),
                    ],
                    timeout=300,
                )
                # Pad/trim to exact chunk length so short source audio never yields empty WAV
                run_ffmpeg(
                    [
                        "-ss",
                        f"{start:.3f}",
                        "-t",
                        f"{length:.3f}",
                        "-i",
                        str(audio_path),
                        "-af",
                        f"apad=whole_dur={length:.3f}",
                        "-ac",
                        "1",
                        "-ar",
                        "16000",
                        str(a_chunk),
                    ],
                    timeout=300,
                )
                # Guard: reject empty / near-empty audio (Wav2Lip mel dies on empty arrays)
                if (not a_chunk.exists()) or a_chunk.stat().st_size < 1000:
                    raise RuntimeError(
                        f"Audio chunk {i} is empty after extract (start={start:.2f}s). "
                        "Dubbed audio may be shorter than the video."
                    )

                # Clear GPU between chunks (parent + hope WDDM releases)
                _purge_gpu_memory()
                time.sleep(0.5)

                self._run_wav2lip_once(v_chunk, a_chunk, o_chunk, env)
                chunk_outs.append(o_chunk)
                # Drop intermediate chunk inputs
                v_chunk.unlink(missing_ok=True)
                a_chunk.unlink(missing_ok=True)
                _purge_gpu_memory()

            if len(chunk_outs) == 1:
                merged_v = chunk_outs[0]
            else:
                concat_list = work / "concat.txt"
                lines = []
                for p in chunk_outs:
                    escaped = str(p).replace("\\", "/").replace("'", "'\\''")
                    lines.append(f"file '{escaped}'")
                concat_list.write_text("\n".join(lines), encoding="utf-8")
                merged_v = work / "merged.mp4"
                run_ffmpeg(
                    [
                        "-f",
                        "concat",
                        "-safe",
                        "0",
                        "-i",
                        str(concat_list),
                        "-c",
                        "copy",
                        str(merged_v),
                    ],
                    timeout=600,
                )

            # Wav2Lip often emits a shorter picture than the source. Pad/trim
            # to the absolute source duration BEFORE final audio mux.
            locked_v = work / "locked_duration.mp4"
            pad_or_trim_video_to_duration(merged_v, locked_v, duration)
            mux_video_audio(
                locked_v,
                Path(audio_path),
                out,
                force_duration=duration,
            )
        finally:
            # Keep work dir on failure for debugging; purge on success
            if out.exists():
                shutil.rmtree(work, ignore_errors=True)
            # Clean Wav2Lip repo temp artefacts
            for stale in [
                self.repo / "temp" / "result.avi",
                self.repo / "temp" / "temp.wav",
                self.repo / "temp" / "faulty_frame.jpg",
            ]:
                if stale.exists():
                    try:
                        stale.unlink()
                    except OSError:
                        pass

        if not out.exists():
            raise RuntimeError("Wav2Lip finished without producing an output file")

        return {
            "path": str(out),
            "model": "wav2lip-gan",
            "lipsync_applied": True,
            "ms": int((time.perf_counter() - t0) * 1000),
            "peak_vram_mb": peak_vram_mb(),
            "settings": {
                "max_width": MAX_WIDTH,
                "chunk_seconds": CHUNK_SECONDS,
                "chunks": n_chunks,
                "face_det_batch_size": FACE_DET_BATCH,
                "wav2lip_batch_size": WAV2LIP_BATCH,
                "source_width": width,
                "duration": duration,
            },
        }


class LatentSyncEngine(LipSyncEngine):
    """
    ByteDance LatentSync — diffusion lip-sync, much sharper than Wav2Lip.

    Recommended for this project: **1.5** (~8GB VRAM, Apache-2.0).
    LatentSync 1.6 is sharper (512²) but needs ~18GB — skip on 16GB cards.

    Install: scripts/setup_latentsync.ps1
    """

    def __init__(self, variant: str = "1.5"):
        self.device = get_compute_device()
        settings = get_settings()
        self.variant = "1.6" if "1.6" in (variant or "") else "1.5"
        self.root = settings.models_path / "latentsync"
        self.repo = self.root / "repo"
        self.ckpt = self._resolve_unet_ckpt()
        self.whisper = self._resolve_whisper()
        # 1.5 → stage2.yaml (256); 1.6 → stage2_512.yaml
        self.unet_config = (
            self.repo / "configs" / "unet" / "stage2_512.yaml"
            if self.variant == "1.6"
            else self.repo / "configs" / "unet" / "stage2.yaml"
        )
        self._loaded = False

    def _resolve_unet_ckpt(self) -> Path:
        ver = f"v{self.variant}"
        candidates = [
            self.root / "checkpoints" / ver / "latentsync_unet.pt",
            self.root / "checkpoints" / ver,
            self.root / "checkpoints" / "latentsync_unet.pt",
            self.repo / "checkpoints" / "latentsync_unet.pt",
        ]
        for c in candidates:
            if c.is_file() and c.stat().st_size > 50_000_000:
                return c
            if c.is_dir():
                hits = sorted(c.rglob("latentsync_unet.pt"), key=lambda p: p.stat().st_size, reverse=True)
                for h in hits:
                    if h.stat().st_size > 50_000_000:
                        return h
        return self.root / "checkpoints" / ver / "latentsync_unet.pt"

    def _resolve_whisper(self) -> Path:
        for c in [
            self.root / "checkpoints" / "whisper" / "tiny.pt",
            self.repo / "checkpoints" / "whisper" / "tiny.pt",
        ]:
            if c.exists():
                return c
            hits = list(c.parent.rglob("tiny.pt")) if c.parent.exists() else []
            if hits:
                return hits[0]
        return self.root / "checkpoints" / "whisper" / "tiny.pt"

    def available(self) -> bool:
        self.ckpt = self._resolve_unet_ckpt()
        return (
            self.repo.exists()
            and (self.repo / "scripts" / "inference.py").exists()
            and self.ckpt.exists()
            and self.ckpt.stat().st_size > 50_000_000
            and self.unet_config.exists()
        )

    def status(self) -> Dict[str, Any]:
        self.ckpt = self._resolve_unet_ckpt()
        return {
            "engine": f"latentsync-{self.variant}",
            "ready": self.available(),
            "repo_present": self.repo.exists(),
            "checkpoint_present": self.ckpt.exists(),
            "checkpoint_path": str(self.ckpt) if self.ckpt.exists() else None,
            "checkpoint_mb": round(self.ckpt.stat().st_size / (1024**2), 1)
            if self.ckpt.exists()
            else 0,
            "unet_config": str(self.unet_config) if self.unet_config.exists() else None,
            "expected_vram_mb": 18000 if self.variant == "1.6" else 8000,
            "licence_note": "Apache-2.0 / OpenRAIL++ (ByteDance LatentSync) — verify card",
            "setup": "scripts/setup_lipsync_models.ps1",
        }

    def load(self) -> None:
        if not self.available():
            raise RuntimeError(
                f"LatentSync {self.variant} is not installed. "
                f"Status: {self.status()}. Run scripts/setup_lipsync_models.ps1"
            )
        if self.variant == "1.6":
            from app.models.vram import vram_snapshot

            snap = vram_snapshot()
            total = snap.get("total_mb") or 0
            # Soft warn under 18GB — allow attempt after full TTS offload
            if total and total < 17500:
                logger.warning(
                    "latentsync_1_6_vram_tight",
                    total_mb=total,
                    tip="Official min ~18GB; may OOM on 16GB. Prefer latentsync-1.5.",
                )
        self._loaded = True

    def unload(self) -> None:
        self._loaded = False
        _purge_gpu_memory()

    def sync(
        self, video_path: str, audio_path: str, output_path: str, **kwargs: Any
    ) -> Dict[str, Any]:
        self.load()
        _purge_gpu_memory()
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.exists():
            out.unlink()

        force_duration = float(kwargs.get("force_duration") or 0.0)
        work = out.parent / "latentsync_work"
        if work.exists():
            shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True, exist_ok=True)

        t0 = time.perf_counter()
        # LatentSync expects ~25fps + 16kHz; downscale so CPU RAM doesn't explode
        # (pipeline reads ALL frames into numpy — 1080p ≈ multi‑GB RAM).
        prep_v = work / "input_25fps.mp4"
        prep_a = work / "input_16k.wav"
        run_ffmpeg(
            [
                "-i",
                str(video_path),
                "-vf",
                f"fps=25,scale='min({LATENTSYNC_MAX_WIDTH},iw)':-2",
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                str(prep_v),
            ],
            timeout=600,
        )
        run_ffmpeg(
            [
                "-i",
                str(audio_path),
                "-ac",
                "1",
                "-ar",
                "16000",
                str(prep_a),
            ],
            timeout=300,
        )

        raw_out = work / "latentsync_raw.mp4"
        log_path = work / "latentsync_infer.log"
        env = os.environ.copy()
        env["PYTORCH_CUDA_ALLOC_CONF"] = _cuda_alloc_env()
        env["PYTHONUNBUFFERED"] = "1"
        # Ensure CUDA is visible to the child even when parent held leftover allocs
        env.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
        py = _project_venv_python()
        cmd = [
            py,
            "-m",
            "scripts.inference",
            "--unet_config_path",
            str(self.unet_config),
            "--inference_ckpt_path",
            str(self.ckpt),
            "--inference_steps",
            "20",
            "--guidance_scale",
            "1.5",
            "--enable_deepcache",
            "--video_path",
            str(prep_v),
            "--audio_path",
            str(prep_a),
            "--video_out_path",
            str(raw_out),
        ]
        # 1.6 @ 512² on 16GB can take hours; 1.5 is the practical default.
        infer_timeout = 14400 if self.variant == "1.6" else 7200
        logger.info(
            "latentsync_run",
            variant=self.variant,
            python=py,
            log=str(log_path),
            timeout_s=infer_timeout,
            prep_mb=round(prep_v.stat().st_size / (1024**2), 1) if prep_v.exists() else 0,
        )
        proc = _run_logged_subprocess(
            cmd,
            cwd=str(self.repo),
            env=env,
            log_path=log_path,
            timeout=infer_timeout,
        )
        if proc.returncode != 0 or not raw_out.exists():
            detail = _tail_log(log_path)
            raise RuntimeError(
                f"LatentSync {self.variant} failed (exit {proc.returncode}):\n"
                f"{detail.strip() or 'no log output'}"
            )

        duration = force_duration
        if duration <= 0.1:
            duration = float(probe_media(Path(video_path)).get("duration") or 0.0)
        locked = work / "locked.mp4"
        pad_or_trim_video_to_duration(raw_out, locked, duration)
        mux_video_audio(locked, Path(audio_path), out, force_duration=duration)

        if out.exists():
            shutil.rmtree(work, ignore_errors=True)

        return {
            "path": str(out),
            "model": f"latentsync-{self.variant}",
            "lipsync_applied": True,
            "ms": int((time.perf_counter() - t0) * 1000),
            "peak_vram_mb": peak_vram_mb(),
            "settings": {"variant": self.variant, "inference_steps": 20, "guidance_scale": 1.5},
        }


class MuseTalkEngine(LipSyncEngine):
    """
    Tencent MuseTalk 1.5 — real-time-capable latent inpainting lip-sync (MIT).
    Install: scripts/setup_lipsync_models.ps1
    """

    def __init__(self):
        self.device = get_compute_device()
        settings = get_settings()
        self.root = settings.models_path / "musetalk"
        self.repo = self.root / "repo"
        self.models = self.repo / "models"
        self.unet = self.models / "musetalkV15" / "unet.pth"
        self.unet_config = self.models / "musetalkV15" / "musetalk.json"
        # some releases use config.json
        if not self.unet_config.exists():
            alt = self.models / "musetalkV15" / "config.json"
            if alt.exists():
                self.unet_config = alt
        self.whisper_dir = self.models / "whisper"
        self.vae_dir = self.models / "sd-vae"
        self._loaded = False

    def available(self) -> bool:
        return (
            self.repo.exists()
            and (self.repo / "scripts" / "inference.py").exists()
            and self.unet.exists()
            and self.unet.stat().st_size > 50_000_000
            and self.unet_config.exists()
            and self.whisper_dir.exists()
            and self.vae_dir.exists()
        )

    def status(self) -> Dict[str, Any]:
        return {
            "engine": "musetalk-1.5",
            "ready": self.available(),
            "repo_present": self.repo.exists(),
            "unet_present": self.unet.exists(),
            "unet_mb": round(self.unet.stat().st_size / (1024**2), 1) if self.unet.exists() else 0,
            "whisper_present": self.whisper_dir.exists(),
            "vae_present": self.vae_dir.exists(),
            "expected_vram_mb": 4000,
            "licence_note": "MIT (MuseTalk code/weights) — dependency licenses still apply",
            "setup": "scripts/setup_lipsync_models.ps1",
        }

    def load(self) -> None:
        if not self.available():
            raise RuntimeError(
                f"MuseTalk is not installed. Status: {self.status()}. "
                "Run scripts/setup_lipsync_models.ps1"
            )
        self._loaded = True

    def unload(self) -> None:
        self._loaded = False
        _purge_gpu_memory()

    def sync(
        self, video_path: str, audio_path: str, output_path: str, **kwargs: Any
    ) -> Dict[str, Any]:
        self.load()
        _purge_gpu_memory()
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.exists():
            out.unlink()

        force_duration = float(kwargs.get("force_duration") or 0.0)
        work = out.parent / "musetalk_work"
        if work.exists():
            shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True, exist_ok=True)

        t0 = time.perf_counter()
        prep_v = work / "input_25fps.mp4"
        prep_a = work / "input_16k.wav"
        run_ffmpeg(
            [
                "-i",
                str(video_path),
                "-vf",
                f"fps=25,scale='min({LATENTSYNC_MAX_WIDTH},iw)':-2",
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                str(prep_v),
            ],
            timeout=600,
        )
        run_ffmpeg(
            ["-i", str(audio_path), "-ac", "1", "-ar", "16000", str(prep_a)],
            timeout=300,
        )

        # MuseTalk reads tasks from a YAML inference config
        cfg_path = work / "inference.yaml"
        result_dir = work / "results"
        result_dir.mkdir(parents=True, exist_ok=True)
        # Escape Windows paths for YAML
        v_esc = str(prep_v).replace("\\", "/")
        a_esc = str(prep_a).replace("\\", "/")
        cfg_path.write_text(
            "task_0:\n"
            f"  video_path: \"{v_esc}\"\n"
            f"  audio_path: \"{a_esc}\"\n"
            "  result_name: musetalk_out.mp4\n",
            encoding="utf-8",
        )

        from app.core.system_info import find_ffmpeg

        ff = find_ffmpeg()
        ffmpeg_bin = str(Path(ff).parent) if ff else ""

        env = os.environ.copy()
        env["PYTORCH_CUDA_ALLOC_CONF"] = _cuda_alloc_env()
        # face_alignment / torch.compile is flaky on Windows; force eager
        env["TORCHDYNAMO_DISABLE"] = "1"
        env["TORCH_COMPILE_DISABLE"] = "1"
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUTF8"] = "1"
        # Ensure musetalk + bundled face_detection imports resolve
        py_paths = [str(self.repo), str(self.repo / "musetalk" / "utils")]
        env["PYTHONPATH"] = os.pathsep.join(py_paths + [env.get("PYTHONPATH", "")])
        if ffmpeg_bin:
            env["PATH"] = ffmpeg_bin + os.pathsep + env.get("PATH", "")

        log_path = work / "musetalk_infer.log"
        cmd = [
            _project_venv_python(),
            "-m",
            "scripts.inference",
            "--inference_config",
            str(cfg_path),
            "--result_dir",
            str(result_dir),
            "--unet_model_path",
            str(self.unet),
            "--unet_config",
            str(self.unet_config),
            "--whisper_dir",
            str(self.whisper_dir),
            "--vae_type",
            "sd-vae",
            "--version",
            "v15",
            "--use_float16",
            "--batch_size",
            "4",
            "--ffmpeg_path",
            ffmpeg_bin or ".",
        ]
        logger.info("musetalk_run", log=str(log_path))
        proc = _run_logged_subprocess(
            cmd,
            cwd=str(self.repo),
            env=env,
            log_path=log_path,
            timeout=3600,
        )
        # MuseTalk writes under results/v15/... (prefer named output, ignore frame dumps)
        named = list(result_dir.rglob("musetalk_out.mp4"))
        others = [
            p
            for p in result_dir.rglob("*.mp4")
            if p.name != "musetalk_out.mp4" and "temp_" not in p.name
        ]
        candidates = named + sorted(others, key=lambda p: p.stat().st_mtime, reverse=True)
        raw_out = candidates[0] if candidates else None
        if proc.returncode != 0 or raw_out is None or not raw_out.exists():
            detail = _tail_log(log_path)
            raise RuntimeError(
                f"MuseTalk failed (exit {proc.returncode}):\n{detail.strip() or 'no output video'}"
            )

        duration = force_duration
        if duration <= 0.1:
            duration = float(probe_media(Path(video_path)).get("duration") or 0.0)
        locked = work / "locked.mp4"
        pad_or_trim_video_to_duration(raw_out, locked, duration)
        mux_video_audio(locked, Path(audio_path), out, force_duration=duration)
        if out.exists():
            shutil.rmtree(work, ignore_errors=True)

        return {
            "path": str(out),
            "model": "musetalk-1.5",
            "lipsync_applied": True,
            "ms": int((time.perf_counter() - t0) * 1000),
            "peak_vram_mb": peak_vram_mb(),
            "settings": {"version": "v15", "use_float16": True, "batch_size": 4},
        }


class AudioReplaceEngine(LipSyncEngine):
    """Explicit non-lipsync option only."""

    def load(self) -> None:
        return

    def unload(self) -> None:
        return

    def sync(
        self, video_path: str, audio_path: str, output_path: str, **kwargs: Any
    ) -> Dict[str, Any]:
        out = Path(output_path)
        force_duration = kwargs.get("force_duration")
        mux_video_audio(
            Path(video_path),
            Path(audio_path),
            out,
            force_duration=float(force_duration) if force_duration else None,
        )
        return {
            "path": str(out),
            "model": "audio-replace-only",
            "lipsync_applied": False,
            "warning": "Audio-replace mode selected (no lip-sync).",
            "ms": 0,
        }


def _ensure_basicsr_torchvision_compat() -> None:
    """
    basicsr still imports torchvision.transforms.functional_tensor, which was
    removed in newer torchvision. Patch + shim before VideoReTalking subprocess.
    """
    settings = get_settings()
    patcher = settings.project_root / "scripts" / "patches" / "fix_basicsr_torchvision.py"
    if not patcher.exists():
        return
    try:
        # Import as a one-shot module (idempotent)
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "fix_basicsr_torchvision", patcher
        )
        if spec is None or spec.loader is None:
            return
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.patch_basicsr()
        mod.ensure_functional_tensor_shim()
    except Exception as exc:  # noqa: BLE001
        logger.warning("basicsr_torchvision_patch_failed", error=str(exc)[:300])


class VideoReTalkingEngine(LipSyncEngine):
    """
    OpenTalker VideoReTalking — isolated subprocess inference for VRAM isolation.

    Repo: https://github.com/OpenTalker/video-retalking
    Install: scripts/setup_video_retalking.ps1
    """

    def __init__(self) -> None:
        settings = get_settings()
        self.root = settings.models_path / "video-retalking"
        self.inference = self.root / "inference.py"
        self.checkpoints = self.root / "checkpoints"

    def available(self) -> bool:
        required = [
            self.inference,
            self.checkpoints / "DNet.pt",
            self.checkpoints / "LNet.pth",
            self.checkpoints / "ENet.pth",
            self.checkpoints / "GFPGANv1.3.pth",
            self.checkpoints / "GPEN-BFR-512.pth",
            self.checkpoints / "face3d_pretrain_epoch_20.pth",
            self.checkpoints / "shape_predictor_68_face_landmarks.dat",
        ]
        return all(p.exists() and p.stat().st_size > 1000 for p in required)

    def status(self) -> Dict[str, Any]:
        return {
            "engine": "video-retalking",
            "ready": self.available(),
            "repo_present": self.inference.exists(),
            "checkpoints_dir": str(self.checkpoints),
            "expected_vram_mb": 10000,
            "licence_note": "Apache-2.0 (VideoReTalking) — dependency licenses still apply",
            "setup": "scripts/setup_video_retalking.ps1",
        }

    def load(self) -> None:
        if not self.available():
            raise RuntimeError(
                f"VideoReTalking is not installed. Status: {self.status()}. "
                "Run scripts/setup_video_retalking.ps1"
            )
        _ensure_basicsr_torchvision_compat()

    def unload(self) -> None:
        _purge_gpu_memory()

    @staticmethod
    def _clear_vram(reason: str) -> None:
        """Hard VRAM clear around the isolated subprocess (user + after)."""
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                try:
                    torch.cuda.ipc_collect()
                except Exception:  # noqa: BLE001
                    pass
        except Exception:  # noqa: BLE001
            pass
        gc.collect()
        logger.info("video_retalking_vram_clear", reason=reason)

    def sync(
        self, video_path: str, audio_path: str, output_path: str, **kwargs: Any
    ) -> Dict[str, Any]:
        self.load()
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.exists():
            out.unlink()

        force_duration = float(kwargs.get("force_duration") or 0.0)
        work = out.parent / "video_retalking_work"
        if work.exists():
            shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True, exist_ok=True)

        # Absolute paths — child cwd is the video-retalking repo
        face = str(Path(video_path).resolve())
        audio = str(Path(audio_path).resolve())
        raw_out = (work / "retalk_raw.mp4").resolve()

        from app.core.system_info import find_ffmpeg

        ff = find_ffmpeg()
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTORCH_CUDA_ALLOC_CONF"] = _cuda_alloc_env()
        # Keep VR on GPU 0; parent VRAM is cleared just before spawn
        env.setdefault("CUDA_VISIBLE_DEVICES", "0")
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        if ff:
            env["PATH"] = str(Path(ff).parent) + os.pathsep + env.get("PATH", "")

        log_path = work / "video_retalking_infer.log"
        # Repo nests as temp/<tmp_dir>/... — keep a short relative slug under cwd
        tmp_slug = f"run_{int(time.time())}"
        cmd = [
            _project_venv_python(),
            str(self.inference.resolve()),
            "--face",
            face,
            "--audio",
            audio,
            "--outfile",
            str(raw_out),
            "--up_face_res",
            "--exp_img",
            "neutral",
            "--up_face",
            "original",
            # 16GB VRAM — prior 2/4 caused FaceDet thrashing (hours for 18s clips)
            "--face_det_batch_size",
            "16",
            "--LNet_batch_size",
            "16",
            "--tmp_dir",
            tmp_slug,
        ]

        t0 = time.perf_counter()
        self._clear_vram("pre_video_retalking_subprocess")
        logger.info(
            "video_retalking_run",
            cwd=str(self.root),
            log=str(log_path),
            face=face,
            audio=audio,
        )
        try:
            proc = _run_logged_subprocess(
                cmd,
                cwd=str(self.root),
                env=env,
                log_path=log_path,
                timeout=7200,
            )
        finally:
            self._clear_vram("post_video_retalking_subprocess")

        if proc.returncode != 0 or not raw_out.exists():
            detail = _tail_log(log_path)
            raise RuntimeError(
                f"VideoReTalking failed (exit {proc.returncode}):\n"
                f"{detail.strip() or 'no log output'}"
            )

        duration = force_duration
        if duration <= 0.1:
            duration = float(probe_media(Path(video_path)).get("duration") or 0.0)
        locked = work / "locked.mp4"
        pad_or_trim_video_to_duration(raw_out, locked, duration)
        mux_video_audio(locked, Path(audio_path), out, force_duration=duration)

        if out.exists():
            shutil.rmtree(work, ignore_errors=True)

        return {
            "path": str(out),
            "model": "video-retalking",
            "lipsync_applied": True,
            "ms": int((time.perf_counter() - t0) * 1000),
            "peak_vram_mb": peak_vram_mb(),
            "settings": {
                "up_face_res": True,
                "exp_img": "neutral",
                "up_face": "original",
                "face_det_batch_size": 16,
                "LNet_batch_size": 16,
            },
        }


class LivePortraitAudioEngine(LipSyncEngine):
    """
    Hekenye LivePortrait-AudioDriven — isolated subprocess for VRAM isolation.

    Repo: https://github.com/Hekenye/LivePortrait-AudioDriven
    Install: scripts/setup_liveportrait_audio.ps1

    IMPORTANT: The author does NOT publish Audio-to-Motion weights. You must train
    (or obtain) audio2motion.safetensors + statistic.pt yourself. Base LivePortrait
    + Whisper Tiny alone are not enough to run inference.
    Source input is a face IMAGE (we extract a frame from the job video).
    """

    def __init__(self) -> None:
        settings = get_settings()
        self.root = settings.models_path / "LivePortrait-AudioDriven"
        self.inference = self.root / "inference_with_audio.py"
        self.weights = self.root / "pretrained_weights"
        self.whisper = self.weights / "audio_processor" / "tiny.pt"
        self.statistic = self.weights / "statistic.pt"
        # Prefer safetensors (what Generator.load_file expects); also accept .pth name
        self.audio2motion = self._find_audio2motion()

    def _find_audio2motion(self) -> Path:
        for name in (
            "audio2motion.safetensors",
            "audio2motion.pth",
            "best_model.safetensors",
            "best_model.pth",
        ):
            p = self.weights / name
            if p.exists() and p.stat().st_size > 1000:
                return p
        return self.weights / "audio2motion.safetensors"

    def available(self) -> bool:
        base_ok = (
            self.inference.exists()
            and self.whisper.exists()
            and self.whisper.stat().st_size > 10_000
            and (self.weights / "liveportrait" / "base_models" / "spade_generator.pth").exists()
        )
        motion_ok = (
            self.audio2motion.exists()
            and self.audio2motion.stat().st_size > 1000
            and self.statistic.exists()
            and self.statistic.stat().st_size > 100
        )
        return bool(base_ok and motion_ok)

    def status(self) -> Dict[str, Any]:
        base = (self.weights / "liveportrait" / "base_models" / "spade_generator.pth").exists()
        return {
            "engine": "liveportrait-audio",
            "ready": self.available(),
            "repo_present": self.inference.exists(),
            "base_liveportrait": base,
            "whisper_tiny": self.whisper.exists(),
            "statistic_pt": self.statistic.exists(),
            "audio2motion": self.audio2motion.exists(),
            "audio2motion_path": str(self.audio2motion),
            "expected_vram_mb": 6000,
            "licence_note": "LivePortrait research code — Audio-to-Motion weights NOT published by author",
            "setup": "scripts/setup_liveportrait_audio.ps1",
            "blocker": (
                None
                if self.available()
                else (
                    "Missing trained Audio-to-Motion weights. Author Hekenye does not release "
                    "pretrained_model / statistic.pt — you must train on MEAD or supply "
                    "pretrained_weights/audio2motion.safetensors + statistic.pt. "
                    "See https://github.com/Hekenye/LivePortrait-AudioDriven/issues/1"
                )
            ),
        }

    def load(self) -> None:
        if not self.available():
            raise RuntimeError(
                f"LivePortrait-AudioDriven is not ready. {self.status()}. "
                "Run scripts/setup_liveportrait_audio.ps1 for base weights, then place "
                "trained audio2motion.safetensors + statistic.pt under pretrained_weights/."
            )

    def unload(self) -> None:
        _purge_gpu_memory()

    @staticmethod
    def _clear_vram(reason: str) -> None:
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                try:
                    torch.cuda.ipc_collect()
                except Exception:  # noqa: BLE001
                    pass
        except Exception:  # noqa: BLE001
            pass
        gc.collect()
        logger.info("liveportrait_audio_vram_clear", reason=reason)

    def _extract_source_face(self, video_path: Path, out_jpg: Path) -> Path:
        """LivePortrait-AudioDriven expects a face IMAGE, not a video."""
        out_jpg.parent.mkdir(parents=True, exist_ok=True)
        from app.utils.media import run_ffmpeg

        # Prefer ~1s in (skip fade-in); fall back to first frame
        try:
            run_ffmpeg(
                [
                    "-y",
                    "-ss",
                    "1",
                    "-i",
                    str(video_path),
                    "-vframes",
                    "1",
                    "-q:v",
                    "2",
                    str(out_jpg),
                ]
            )
        except Exception:  # noqa: BLE001
            run_ffmpeg(
                ["-y", "-i", str(video_path), "-vframes", "1", "-q:v", "2", str(out_jpg)]
            )
        if not out_jpg.exists() or out_jpg.stat().st_size < 1000:
            raise RuntimeError(f"Failed to extract source face frame from {video_path}")
        return out_jpg

    def sync(
        self, video_path: str, audio_path: str, output_path: str, **kwargs: Any
    ) -> Dict[str, Any]:
        self.load()
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.exists():
            out.unlink()

        force_duration = float(kwargs.get("force_duration") or 0.0)
        work = out.parent / "liveportrait_audio_work"
        if work.exists():
            shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True, exist_ok=True)
        gen_dir = work / "generated"
        gen_dir.mkdir(parents=True, exist_ok=True)

        face_jpg = self._extract_source_face(Path(video_path), work / "source_face.jpg")
        audio = str(Path(audio_path).resolve())
        face = str(face_jpg.resolve())
        out_dir = str(gen_dir.resolve())

        from app.core.system_info import find_ffmpeg

        ff = find_ffmpeg()
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTORCH_CUDA_ALLOC_CONF"] = _cuda_alloc_env()
        env.setdefault("CUDA_VISIBLE_DEVICES", "0")
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        if ff:
            env["PATH"] = str(Path(ff).parent) + os.pathsep + env.get("PATH", "")

        log_path = work / "liveportrait_audio_infer.log"
        # Relative weight paths so cwd=repo resolves correctly
        stat_rel = "pretrained_weights/statistic.pt"
        model_rel = f"pretrained_weights/{self.audio2motion.name}"
        cmd = [
            _project_venv_python(),
            str(self.inference.resolve()),
            "-s",
            face,
            "-d",
            audio,
            "-o",
            out_dir,
            "--statistic-path",
            stat_rel,
            "--pretrained-model-path",
            model_rel,
            "--device",
            "cuda",
        ]

        t0 = time.perf_counter()
        self._clear_vram("pre_liveportrait_audio_subprocess")
        logger.info(
            "liveportrait_audio_run",
            cwd=str(self.root),
            log=str(log_path),
            face=face,
            audio=audio,
        )
        try:
            proc = _run_logged_subprocess(
                cmd,
                cwd=str(self.root),
                env=env,
                log_path=log_path,
                timeout=3600,
            )
        finally:
            self._clear_vram("post_liveportrait_audio_subprocess")

        produced = sorted(gen_dir.glob("*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True)
        raw_out = produced[0] if produced else None
        if proc.returncode != 0 or not raw_out or not raw_out.exists():
            detail = _tail_log(log_path)
            raise RuntimeError(
                f"LivePortrait-AudioDriven failed (exit {proc.returncode}):\n"
                f"{detail.strip() or 'no log output'}"
            )

        duration = force_duration
        if duration <= 0.1:
            duration = float(probe_media(Path(video_path)).get("duration") or 0.0)
        locked = work / "locked.mp4"
        pad_or_trim_video_to_duration(raw_out, locked, duration)
        mux_video_audio(locked, Path(audio_path), out, force_duration=duration)

        if out.exists():
            shutil.rmtree(work, ignore_errors=True)

        return {
            "path": str(out),
            "model": "liveportrait-audio",
            "lipsync_applied": True,
            "ms": int((time.perf_counter() - t0) * 1000),
            "peak_vram_mb": peak_vram_mb(),
            "warning": (
                "Source is a still face frame animated by audio (not full video retalk). "
                "Original head pose / body motion is not preserved."
            ),
            "settings": {
                "statistic": stat_rel,
                "audio2motion": model_rel,
            },
        }


def get_lipsync_engine(model_id: Optional[str] = None) -> LipSyncEngine:
    settings = get_settings()
    mid = (model_id or settings.lipsync_model or "wav2lip-gan").lower()
    if mid in {"audio-replace", "none", "skip"}:
        return AudioReplaceEngine()
    if mid in {
        "liveportrait-audio",
        "liveportrait_audio",
        "liveportrait",
        "lp-audio",
    }:
        engine = LivePortraitAudioEngine()
        if engine.available():
            return engine
        raise RuntimeError(
            f"LivePortrait-AudioDriven not ready. {engine.status()}. "
            "Run scripts/setup_liveportrait_audio.ps1 then add trained "
            "audio2motion.safetensors + statistic.pt (not published by the author)."
        )
    if mid in {
        "video-retalking",
        "videoretalking",
        "video_retalking",
        "retalking",
    }:
        engine = VideoReTalkingEngine()
        if engine.available():
            return engine
        raise RuntimeError(
            f"VideoReTalking not installed. {engine.status()}. "
            "Run scripts/setup_video_retalking.ps1"
        )
    if mid in {"musetalk", "muse-talk", "musetalk-1.5", "musetalk_1.5"}:
        engine = MuseTalkEngine()
        if engine.available():
            return engine
        w = Wav2LipEngine()
        if w.available():
            logger.warning("musetalk_missing_fallback_wav2lip")
            return w
        raise RuntimeError(
            f"MuseTalk not installed. {engine.status()}. Run scripts/setup_lipsync_models.ps1"
        )
    if "latentsync" in mid or mid in {"latent-sync", "latent_sync"}:
        variant = "1.6" if "1.6" in mid else "1.5"
        engine = LatentSyncEngine(variant=variant)
        if engine.available():
            return engine
        # Soft fallback so Studio still works before setup_latentsync.ps1 is run
        w = Wav2LipEngine()
        if w.available():
            logger.warning(
                "latentsync_missing_fallback_wav2lip",
                requested=mid,
                hint="Run scripts/setup_latentsync.ps1 for better quality",
            )
            return w
        raise RuntimeError(
            f"LatentSync {variant} requested but not installed, and Wav2Lip is also missing. "
            f"{engine.status()}. Run scripts/setup_latentsync.ps1 "
            "(recommended on 8–16GB GPUs) or scripts/setup_wav2lip.ps1."
        )
    engine = Wav2LipEngine()
    if engine.available():
        return engine
    ls = LatentSyncEngine("1.5")
    if ls.available():
        return ls
    raise RuntimeError(
        "No lip-sync engine ready. Install LatentSync 1.5 (scripts/setup_latentsync.ps1) "
        "or Wav2Lip (scripts/setup_wav2lip.ps1), or set lipsync_model=audio-replace."
    )


def lipsync_diagnostics() -> Dict[str, Any]:
    from app.models.vram import vram_snapshot

    w = Wav2LipEngine()
    ls15 = LatentSyncEngine("1.5")
    ls16 = LatentSyncEngine("1.6")
    mt = MuseTalkEngine()
    vr = VideoReTalkingEngine()
    lp = LivePortraitAudioEngine()
    return {
        "selected": get_settings().lipsync_model,
        "vram": vram_snapshot(),
        "wav2lip": w.status(),
        "latentsync_1_5": ls15.status(),
        "latentsync_1_6": ls16.status(),
        "musetalk": mt.status(),
        "video_retalking": vr.status(),
        "liveportrait_audio": lp.status(),
        "recommendation": (
            "LatentSync 1.5 (~8GB) for quality on 16GB GPUs; MuseTalk for speed; "
            "VideoReTalking for wild talking-head retalk + face restore. "
            "LivePortrait-Audio needs self-trained audio2motion weights (not published). "
            "TTS VRAM is offloaded before lip-sync."
        ),
    }
