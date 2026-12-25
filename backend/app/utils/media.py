"""FFmpeg / FFprobe media helpers — no shell interpolation."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.core.logging import get_logger
from app.core.system_info import find_ffmpeg, find_ffprobe

logger = get_logger(__name__)


class MediaError(RuntimeError):
    pass


def _require_tool(name: str, path: Optional[str]) -> str:
    if not path:
        raise MediaError(f"{name} is not installed or not on PATH")
    return path


def run_ffmpeg(args: List[str], timeout: int = 600) -> None:
    ffmpeg = _require_tool("ffmpeg", find_ffmpeg())
    cmd = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", *args]
    logger.info("ffmpeg_run", cmd=cmd)
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    if proc.returncode != 0:
        raise MediaError(proc.stderr.strip() or proc.stdout.strip() or "ffmpeg failed")


def probe_media(path: Path) -> Dict[str, Any]:
    ffprobe = _require_tool("ffprobe", find_ffprobe())
    cmd = [
        ffprobe,
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
    if proc.returncode != 0:
        raise MediaError(proc.stderr.strip() or "ffprobe failed")
    data = json.loads(proc.stdout)
    video = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"), None)
    audio = next((s for s in data.get("streams", []) if s.get("codec_type") == "audio"), None)
    duration = float(data.get("format", {}).get("duration") or 0)
    result: Dict[str, Any] = {
        "duration": duration,
        "format_name": data.get("format", {}).get("format_name"),
        "size_bytes": int(data.get("format", {}).get("size") or path.stat().st_size),
        "has_video": video is not None,
        "has_audio": audio is not None,
        "video": None,
        "audio": None,
    }
    if video:
        fps = 0.0
        rate = video.get("avg_frame_rate") or video.get("r_frame_rate") or "0/1"
        try:
            num, den = rate.split("/")
            fps = float(num) / float(den) if float(den) else 0.0
        except Exception:  # noqa: BLE001
            fps = 0.0
        result["video"] = {
            "codec": video.get("codec_name"),
            "width": int(video.get("width") or 0),
            "height": int(video.get("height") or 0),
            "fps": round(fps, 3),
            "pix_fmt": video.get("pix_fmt"),
        }
    if audio:
        result["audio"] = {
            "codec": audio.get("codec_name"),
            "sample_rate": int(audio.get("sample_rate") or 0),
            "channels": int(audio.get("channels") or 0),
        }
    return result


def extract_audio_wav(video_path: Path, audio_out: Path, sample_rate: int = 16000) -> Path:
    audio_out.parent.mkdir(parents=True, exist_ok=True)
    run_ffmpeg(
        [
            "-i",
            str(video_path),
            "-vn",
            "-acodec",
            "pcm_s16le",
            "-ar",
            str(sample_rate),
            "-ac",
            "1",
            str(audio_out),
        ]
    )
    if not audio_out.exists() or audio_out.stat().st_size == 0:
        raise MediaError("Audio extraction produced empty file")
    return audio_out


def get_audio_duration(path: Path) -> float:
    info = probe_media(path)
    return float(info.get("duration") or 0.0)


# Pitch-preserving stretch bounds (librosa rate = original/target)
# Keep stretch mild — heavy librosa stretch + loudnorm was making the master track
# sound echoed / noisy vs crisp per-segment VoxCPM clips.
STRETCH_RATE_MIN = 0.88  # slow down at most ~14%
STRETCH_RATE_MAX = 1.15  # speed up at most 15%
CROSSFADE_MS = 12.0
DURATION_MATCH_TOLERANCE_S = 0.10


def concat_audio_segments(
    segment_paths: List[Path],
    output_path: Path,
    target_durations: Optional[List[float]] = None,
) -> Path:
    """Legacy sequential concat — DO NOT use for dubbing. Use build_master_audio_timeline."""
    import numpy as np
    import soundfile as sf

    if not segment_paths:
        raise MediaError("No audio segments to concatenate")

    chunks: List[np.ndarray] = []
    sr = None
    for i, p in enumerate(segment_paths):
        data, file_sr = sf.read(str(p), always_2d=False)
        if sr is None:
            sr = file_sr
        elif file_sr != sr:
            raise MediaError(f"Sample rate mismatch: {file_sr} vs {sr}")
        if data.ndim > 1:
            data = data.mean(axis=1)
        chunks.append(data.astype(np.float32))
        if target_durations and i < len(target_durations):
            target = target_durations[i]
            current = len(data) / float(sr)
            if target > current + 0.05:
                pad = int((target - current) * sr)
                chunks.append(np.zeros(pad, dtype=np.float32))

    audio = np.concatenate(chunks) if chunks else np.zeros(1, dtype=np.float32)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output_path), audio, sr or 24000)
    return output_path


def _resample_mono(data: "np.ndarray", src_sr: int, dst_sr: int) -> "np.ndarray":
    """Resample mono float32 audio to dst_sr (librosa when available)."""
    import numpy as np

    if src_sr == dst_sr or src_sr <= 0 or len(data) == 0:
        return data.astype(np.float32)
    try:
        import librosa

        return librosa.resample(
            data.astype(np.float32), orig_sr=src_sr, target_sr=dst_sr
        ).astype(np.float32)
    except Exception:  # noqa: BLE001
        duration = len(data) / float(src_sr)
        new_n = max(1, int(round(duration * dst_sr)))
        x_old = np.linspace(0.0, 1.0, num=len(data), endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=new_n, endpoint=False)
        return np.interp(x_new, x_old, data.astype(np.float32)).astype(np.float32)


def _soft_edges(data: "np.ndarray", sample_rate: int, fade_ms: float = CROSSFADE_MS) -> "np.ndarray":
    """Short fade in/out to avoid clicks when placing clips on the canvas."""
    import numpy as np

    wav = data.astype(np.float32).reshape(-1)
    if wav.size < 8 or sample_rate <= 0:
        return wav
    n = min(wav.size // 3, max(1, int(round(fade_ms * 0.001 * sample_rate))))
    if n <= 1:
        return wav
    ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
    wav = wav.copy()
    wav[:n] *= ramp
    wav[-n:] *= ramp[::-1]
    return wav


def _pitch_preserving_fit(
    data: "np.ndarray",
    sample_rate: int,
    target_duration: float,
    max_duration: Optional[float] = None,
) -> "np.ndarray":
    """
    Fit a TTS clip into a timeline slot with minimal processing.

    Prefers natural length (pad short clips; spill into following silence when longer).
    Only applies mild pitch-preserving stretch when the mismatch is small.
    """
    import numpy as np

    slot = max(0.08, float(target_duration))
    ceiling = max(slot, float(max_duration) if max_duration and max_duration > 0 else slot)
    wav = data.astype(np.float32).reshape(-1)
    if sample_rate <= 0 or wav.size == 0:
        return np.zeros(max(1, int(round(slot * max(sample_rate, 1)))), dtype=np.float32)

    actual = len(wav) / float(sample_rate)
    # Prefer keeping natural speech; use up to the silence before the next cue
    prefer = min(actual, ceiling)

    # Near-natural: no stretch
    if abs(actual - prefer) <= 0.08 or abs(actual - slot) <= 0.08:
        target_n = max(1, int(round(prefer * sample_rate)))
        if len(wav) < target_n:
            out = np.pad(wav, (0, target_n - len(wav)))
        else:
            out = wav[:target_n]
        return _soft_edges(out, sample_rate)

    # Mild stretch only when ratio stays inside clamp toward `prefer`
    rate = actual / max(prefer, 1e-6)
    if STRETCH_RATE_MIN <= rate <= STRETCH_RATE_MAX:
        try:
            import librosa

            stretched = librosa.effects.time_stretch(wav, rate=rate).astype(np.float32)
        except Exception as exc:  # noqa: BLE001
            logger.warning("time_stretch_fallback_linear", error=str(exc))
            new_len = max(1, int(round(len(wav) / rate)))
            x_old = np.linspace(0.0, 1.0, num=len(wav), endpoint=False)
            x_new = np.linspace(0.0, 1.0, num=new_len, endpoint=False)
            stretched = np.interp(x_new, x_old, wav).astype(np.float32)
        target_n = max(1, int(round(prefer * sample_rate)))
        if len(stretched) < target_n:
            stretched = np.pad(stretched, (0, target_n - len(stretched)))
        else:
            stretched = stretched[:target_n]
        return _soft_edges(stretched, sample_rate)

    # Too far to stretch cleanly — pad or soft-trim to ceiling (keeps voice natural)
    target_n = max(1, int(round(min(actual, ceiling) * sample_rate)))
    if len(wav) < target_n:
        out = np.pad(wav, (0, target_n - len(wav)))
    else:
        out = wav[:target_n]
    return _soft_edges(out, sample_rate)


def _overlay_replace(
    canvas: "np.ndarray",
    start_i: int,
    clip: "np.ndarray",
    sample_rate: int,
) -> None:
    """Place clip with short crossfade (no additive double-speak / echo)."""
    import numpy as np

    if clip.size == 0 or start_i >= len(canvas):
        return
    end_i = min(len(canvas), start_i + len(clip))
    fitted = clip[: end_i - start_i]
    fade = min(fitted.size // 3, max(1, int(round(CROSSFADE_MS * 0.001 * sample_rate))))
    region = canvas[start_i:end_i]
    if fade > 1 and region.size >= fade:
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        mixed = fitted.copy()
        # Crossfade only the overlapping head into whatever is already there
        mixed[:fade] = region[:fade] * (1.0 - ramp) + fitted[:fade] * ramp
        canvas[start_i:end_i] = mixed
    else:
        canvas[start_i:end_i] = fitted


def assert_duration_match(
    path: Path,
    expected_seconds: float,
    tolerance: float = DURATION_MATCH_TOLERANCE_S,
    label: str = "audio",
) -> float:
    """Raise MediaError if probed duration differs from expected by more than tolerance."""
    actual = get_audio_duration(path)
    if abs(actual - expected_seconds) > tolerance:
        raise MediaError(
            f"{label} duration mismatch: got {actual:.3f}s, expected {expected_seconds:.3f}s "
            f"(tol ±{tolerance:.2f}s). Absolute timeline rebuild failed."
        )
    return actual


def pad_or_trim_video_to_duration(video_path: Path, output_path: Path, duration: float) -> Path:
    """
    Force video stream length to exactly `duration` seconds.
    Pads by cloning the last frame when short; trims when long.
    Prevents Wav2Lip-shortened clips from truncating the final export.
    """
    if duration <= 0.05:
        raise MediaError("Invalid duration for video pad/trim")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    src_dur = float(probe_media(video_path).get("duration") or 0.0)
    # tpad stop_duration = how many seconds of last-frame to APPEND
    pad_s = max(0.0, duration - src_dur + 0.05)
    vf = f"trim=duration={duration:.3f},setpts=PTS-STARTPTS"
    if pad_s > 0.05:
        vf = (
            f"tpad=stop_mode=clone:stop_duration={pad_s:.3f},"
            f"trim=duration={duration:.3f},setpts=PTS-STARTPTS"
        )
    run_ffmpeg(
        [
            "-i",
            str(video_path),
            "-vf",
            vf,
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-t",
            f"{duration:.3f}",
            str(output_path),
        ],
        timeout=900,
    )
    if not output_path.exists():
        raise MediaError("pad_or_trim_video_to_duration produced no output")
    return output_path


def _detect_timeline_sample_rate(segments: List[Dict[str, Any]], fallback: int = 48000) -> int:
    """Prefer native TTS rate (VoxCPM=48k) so the master track is not downsampled."""
    import soundfile as sf

    rates: List[int] = []
    for seg in segments:
        path = seg.get("audio_path")
        if not path:
            continue
        p = Path(str(path))
        if not p.exists():
            continue
        try:
            rates.append(int(sf.info(str(p)).samplerate))
        except Exception:  # noqa: BLE001
            continue
        if len(rates) >= 3:
            break
    if not rates:
        return fallback
    # Majority / max — VoxCPM and Qwen both benefit from keeping their native rate
    return max(set(rates), key=rates.count)


def build_master_audio_timeline(
    segments: List[Dict[str, Any]],
    output_path: Path,
    total_duration: float,
    sample_rate: Optional[int] = None,
) -> Path:
    """
    Absolute Timeline Reconstruction:
      1) Allocate a silent float32 canvas of exactly total_duration * sample_rate samples.
      2) For each Whisper segment with start/end + generated TTS wav:
         - place natural TTS (mild stretch only); spill into following silence if needed
         - replace onto canvas with a short crossfade (no additive echo)
      3) Gaps between segments remain silence (original pauses preserved).
      4) Export WAV and verify duration within ±0.1s of total_duration.

    Never concatenates clips sequentially — that collapses pauses and shortens the film.
    """
    import numpy as np
    import soundfile as sf

    if total_duration <= 0.1:
        raise MediaError("Invalid total_duration for master audio timeline")
    if sample_rate is None or sample_rate < 8000:
        sample_rate = _detect_timeline_sample_rate(segments, fallback=48000)
    if sample_rate < 8000:
        raise MediaError(f"Invalid sample_rate {sample_rate}")

    # Exact sample count for the source video length (no +1s headroom that confuses probes)
    exact_n = max(1, int(round(float(total_duration) * sample_rate)))
    canvas = np.zeros(exact_n, dtype=np.float32)

    # Precompute starts for spill-into-gap
    starts: List[float] = []
    for seg in segments:
        starts.append(max(0.0, float(seg.get("start") or 0.0)))

    placed = 0
    skipped: List[str] = []
    for idx, seg in enumerate(segments):
        path = seg.get("audio_path")
        if not path:
            skipped.append(f"seg[{idx}]: missing audio_path")
            continue
        wav_path = Path(str(path))
        if not wav_path.exists():
            skipped.append(f"seg[{idx}]: file missing ({wav_path})")
            continue

        try:
            data, sr = sf.read(str(wav_path), always_2d=False)
        except Exception as exc:  # noqa: BLE001
            skipped.append(f"seg[{idx}]: read failed ({exc})")
            continue

        if getattr(data, "ndim", 1) > 1:
            data = data.mean(axis=1)
        data = np.asarray(data, dtype=np.float32).reshape(-1)
        if data.size == 0:
            skipped.append(f"seg[{idx}]: empty wav")
            continue

        # Unify sample rate onto the master canvas rate
        if int(sr) != sample_rate:
            data = _resample_mono(data, int(sr), sample_rate)

        start = starts[idx]
        end_raw = seg.get("end")
        if end_raw is None:
            end = start + (len(data) / float(sample_rate))
        else:
            end = float(end_raw)
        if end <= start:
            end = start + max(0.08, len(data) / float(sample_rate))

        target_duration = max(0.08, end - start)
        # Allow spilling into silence before the next cue (keeps natural TTS length)
        next_start = starts[idx + 1] if idx + 1 < len(starts) else float(total_duration)
        max_duration = max(target_duration, max(0.08, next_start - start - 0.02))

        fitted = _pitch_preserving_fit(
            data, sample_rate, target_duration, max_duration=max_duration
        )

        start_i = int(math.floor(start * sample_rate))
        if start_i >= exact_n:
            skipped.append(f"seg[{idx}]: start {start:.2f}s beyond canvas")
            continue
        if start_i + len(fitted) > exact_n:
            fitted = fitted[: exact_n - start_i]
        if fitted.size == 0:
            continue

        _overlay_replace(canvas, start_i, fitted, sample_rate)
        placed += 1

    if placed == 0:
        detail = "; ".join(skipped[:8]) if skipped else "no segments"
        raise MediaError(f"No dubbed segments placed on master timeline ({detail})")

    # Soft peak normalize (~-1 dBFS) — no loudnorm (was degrading VoxCPM)
    peak = float(np.max(np.abs(canvas))) if canvas.size else 0.0
    if peak > 1e-6:
        canvas = canvas * (0.89 / peak)
    canvas = np.clip(canvas, -1.0, 1.0)

    # Guarantee exact length after any numeric drift
    if len(canvas) < exact_n:
        canvas = np.pad(canvas, (0, exact_n - len(canvas)))
    else:
        canvas = canvas[:exact_n]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output_path), canvas, sample_rate)

    # Integrity: file duration must match source video (±0.1s)
    assert_duration_match(
        output_path,
        float(total_duration),
        tolerance=DURATION_MATCH_TOLERANCE_S,
        label="final_dubbed_audio",
    )
    logger.info(
        "master_timeline_built",
        path=str(output_path),
        placed=placed,
        skipped=len(skipped),
        duration_s=round(exact_n / sample_rate, 3),
        sample_rate=sample_rate,
    )
    return output_path


def build_timeline_audio(
    segments: List[Dict[str, Any]],
    output_path: Path,
    total_duration: float,
    sample_rate: Optional[int] = None,
) -> Path:
    """Back-compat alias → absolute master timeline builder."""
    return build_master_audio_timeline(
        segments=segments,
        output_path=output_path,
        total_duration=total_duration,
        sample_rate=sample_rate,
    )


def normalize_loudness(input_path: Path, output_path: Path) -> Path:
    """
    Gentle peak-safe copy (no ffmpeg loudnorm).

    Loudnorm + 24k→48k upsample was making the master dub sound noisy/echoey
    compared to crisp per-segment VoxCPM clips. Peak normalize is enough.
    """
    import shutil

    import numpy as np
    import soundfile as sf

    output_path.parent.mkdir(parents=True, exist_ok=True)
    data, sr = sf.read(str(input_path), always_2d=False)
    if getattr(data, "ndim", 1) > 1:
        data = data.mean(axis=1)
    data = np.asarray(data, dtype=np.float32).reshape(-1)
    peak = float(np.max(np.abs(data))) if data.size else 0.0
    if peak > 1e-6:
        data = np.clip(data * (0.89 / peak), -1.0, 1.0)
    try:
        sf.write(str(output_path), data, int(sr))
    except Exception:  # noqa: BLE001
        shutil.copy2(input_path, output_path)
    return output_path


def mux_video_audio(
    video_path: Path,
    audio_path: Path,
    output_path: Path,
    subtitle_path: Optional[Path] = None,
    burn_subtitles: bool = False,
    force_duration: Optional[float] = None,
) -> Path:
    """
    Replace the video's audio with dubbed_audio only.
    Never maps stream 0:a — original speaker audio cannot leak into the export.

    Duration lock:
      - Prefer force_duration (source video length) when provided.
      - Never use ffmpeg -shortest (that truncates picture to short audio).
      - Pad/trim audio to the locked duration; if the video stream is shorter
        than force_duration, pad it with cloned last frames first.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    vinfo = probe_media(video_path)
    v_dur = float(vinfo.get("duration") or 0.0)
    duration = float(force_duration) if force_duration and force_duration > 0.05 else v_dur

    # If caller demands a longer duration than the video stream (Wav2Lip shortened
    # the picture), pad the video to the locked length before muxing.
    video_for_mux = video_path
    if force_duration and force_duration > 0.05 and v_dur > 0.05 and (force_duration - v_dur) > 0.12:
        padded = output_path.parent / f"{output_path.stem}_vpad.mp4"
        logger.warning(
            "mux_padding_short_video",
            video_duration=round(v_dur, 3),
            force_duration=round(force_duration, 3),
        )
        pad_or_trim_video_to_duration(video_path, padded, force_duration)
        video_for_mux = padded

    # Explicit filter graph: only dubbed audio (input 1), never original 0:a
    if duration > 0.05:
        agraph = f"[1:a:0]apad,atrim=0:{duration:.3f},asetpts=PTS-STARTPTS[aout]"
    else:
        agraph = "[1:a:0]apad,asetpts=PTS-STARTPTS[aout]"

    if subtitle_path and subtitle_path.exists() and burn_subtitles:
        sub = str(subtitle_path).replace("\\", "/").replace(":", "\\:")
        # Single filter_complex — cannot combine -vf with -filter_complex
        complex_graph = f"[0:v:0]subtitles='{sub}'[vout];{agraph}"
        args: List[str] = [
            "-i",
            str(video_for_mux),
            "-i",
            str(audio_path),
            "-filter_complex",
            complex_graph,
            "-map",
            "[vout]",
            "-map",
            "[aout]",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "18",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ac",
            "1",
        ]
        if duration > 0.05:
            args += ["-t", f"{duration:.3f}"]
        args.append(str(output_path))
    elif subtitle_path and subtitle_path.exists():
        # Re-encode video when we may have padded; copy only if lengths already match
        vcodec = "copy" if video_for_mux == video_path else "libx264"
        args = [
            "-i",
            str(video_for_mux),
            "-i",
            str(audio_path),
            "-i",
            str(subtitle_path),
            "-filter_complex",
            agraph,
            "-map",
            "0:v:0",
            "-map",
            "[aout]",
            "-map",
            "2:0",
            "-c:v",
            vcodec,
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ac",
            "1",
            "-c:s",
            "mov_text",
        ]
        if vcodec != "copy":
            args += ["-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p"]
        if duration > 0.05:
            args += ["-t", f"{duration:.3f}"]
        args.append(str(output_path))
    else:
        vcodec = "copy" if video_for_mux == video_path else "libx264"
        args = [
            "-i",
            str(video_for_mux),
            "-i",
            str(audio_path),
            "-filter_complex",
            agraph,
            "-map",
            "0:v:0",
            "-map",
            "[aout]",
            "-c:v",
            vcodec,
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ac",
            "1",
        ]
        if vcodec != "copy":
            args += ["-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p"]
        if duration > 0.05:
            args += ["-t", f"{duration:.3f}"]
        args.append(str(output_path))
    run_ffmpeg(args, timeout=900)
    if not output_path.exists():
        raise MediaError("Mux produced no output")
    return output_path


def write_srt(segments: List[Dict[str, Any]], path: Path) -> Path:
    def ts(seconds: float) -> str:
        ms = int(round(seconds * 1000))
        h, rem = divmod(ms, 3600000)
        m, rem = divmod(rem, 60000)
        s, milli = divmod(rem, 1000)
        return f"{h:02d}:{m:02d}:{s:02d},{milli:03d}"

    lines: List[str] = []
    for i, seg in enumerate(segments, start=1):
        text = (seg.get("translated_text") or seg.get("text") or "").strip()
        if not text:
            continue
        lines.append(str(i))
        lines.append(f"{ts(float(seg['start']))} --> {ts(float(seg['end']))}")
        lines.append(text)
        lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def validate_output_video(
    path: Path,
    min_duration: float = 0.2,
    expected_duration: Optional[float] = None,
    tolerance: float = DURATION_MATCH_TOLERANCE_S,
) -> Dict[str, Any]:
    if not path.exists():
        raise MediaError("Output file missing")
    info = probe_media(path)
    if not info.get("has_video"):
        raise MediaError("Output has no video stream")
    if not info.get("has_audio"):
        raise MediaError("Output has no audio stream")
    dur = float(info.get("duration") or 0)
    if dur < min_duration:
        raise MediaError("Output duration too short")
    if expected_duration is not None and expected_duration > 0.1:
        if abs(dur - expected_duration) > tolerance:
            raise MediaError(
                f"Output duration {dur:.3f}s does not match source {expected_duration:.3f}s "
                f"(tol ±{tolerance:.2f}s)"
            )
    return info


def free_disk_bytes(path: Path) -> int:
    usage = shutil.disk_usage(str(path if path.is_dir() else path.parent))
    return int(usage.free)
