"""GPU / system capability detection."""

from __future__ import annotations

import shutil
import subprocess
from typing import Any, Dict, List, Optional

import psutil

from app.core.config import get_settings
from app.core.logging import get_logger

logger = get_logger(__name__)


def _run(cmd: List[str], timeout: int = 15) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return proc.returncode, proc.stdout.strip(), proc.stderr.strip()
    except FileNotFoundError:
        return 127, "", f"command not found: {cmd[0]}"
    except subprocess.TimeoutExpired:
        return 124, "", "timeout"
    except Exception as exc:  # noqa: BLE001
        return 1, "", str(exc)


def find_ffmpeg() -> Optional[str]:
    return shutil.which("ffmpeg")


def find_ffprobe() -> Optional[str]:
    return shutil.which("ffprobe")


def get_nvidia_smi() -> Dict[str, Any]:
    code, out, err = _run(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total,memory.used,memory.free,utilization.gpu",
            "--format=csv,noheader,nounits",
        ]
    )
    if code != 0:
        return {"available": False, "error": err or out or "nvidia-smi failed"}
    gpus = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 6:
            gpus.append(
                {
                    "name": parts[0],
                    "driver_version": parts[1],
                    "memory_total_mb": float(parts[2]),
                    "memory_used_mb": float(parts[3]),
                    "memory_free_mb": float(parts[4]),
                    "utilization_pct": float(parts[5]),
                }
            )
    return {"available": bool(gpus), "gpus": gpus}


def get_torch_info() -> Dict[str, Any]:
    try:
        import torch

        cuda_available = torch.cuda.is_available()
        info: Dict[str, Any] = {
            "installed": True,
            "version": torch.__version__,
            "cuda_available": cuda_available,
            "cuda_version": getattr(torch.version, "cuda", None),
            "device_count": torch.cuda.device_count() if cuda_available else 0,
            "devices": [],
        }
        if cuda_available:
            for i in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(i)
                info["devices"].append(
                    {
                        "index": i,
                        "name": props.name,
                        "total_memory_mb": round(props.total_memory / (1024**2), 1),
                        "compute_capability": f"{props.major}.{props.minor}",
                    }
                )
                allocated = torch.cuda.memory_allocated(i) / (1024**2)
                reserved = torch.cuda.memory_reserved(i) / (1024**2)
                info["devices"][-1]["allocated_mb"] = round(allocated, 1)
                info["devices"][-1]["reserved_mb"] = round(reserved, 1)
        return info
    except ImportError:
        return {"installed": False, "cuda_available": False, "error": "torch not installed"}
    except Exception as exc:  # noqa: BLE001
        return {"installed": True, "cuda_available": False, "error": str(exc)}


def resolve_device() -> str:
    settings = get_settings()
    if settings.device in ("cuda", "cpu"):
        return settings.device
    torch_info = get_torch_info()
    if torch_info.get("cuda_available"):
        return "cuda"
    return "cpu"


def get_system_capabilities() -> Dict[str, Any]:
    settings = get_settings()
    mem = psutil.virtual_memory()
    disk = psutil.disk_usage(str(settings.project_root))
    nvidia = get_nvidia_smi()
    torch_info = get_torch_info()
    device = resolve_device()

    ffmpeg_path = find_ffmpeg()
    ffprobe_path = find_ffprobe()

    return {
        "app_name": settings.app_name,
        "app_env": settings.app_env,
        "device": device,
        "use_fp16": settings.use_fp16 and device == "cuda",
        "worker_mode": settings.worker_mode,
        "cpu": {
            "count": psutil.cpu_count(logical=True),
            "percent": psutil.cpu_percent(interval=0.1),
        },
        "memory": {
            "total_gb": round(mem.total / (1024**3), 2),
            "available_gb": round(mem.available / (1024**3), 2),
            "percent": mem.percent,
        },
        "disk": {
            "total_gb": round(disk.total / (1024**3), 2),
            "free_gb": round(disk.free / (1024**3), 2),
            "percent": round(disk.percent, 1),
        },
        "ffmpeg": {
            "available": ffmpeg_path is not None,
            "path": ffmpeg_path,
        },
        "ffprobe": {
            "available": ffprobe_path is not None,
            "path": ffprobe_path,
        },
        "nvidia": nvidia,
        "torch": torch_info,
        "models": {
            "asr": settings.asr_model,
            "translation": settings.translation_model,
            "tts": settings.tts_model,
            "lipsync": settings.lipsync_model,
        },
        "limits": {
            "max_upload_mb": settings.max_upload_mb,
            "max_duration_seconds": settings.max_duration_seconds,
            "allowed_extensions": settings.allowed_extension_list,
        },
        "languages": {
            "primary_pair": {"source": "hi", "target": "en"},
            "supported_source": ["hi", "en", "auto"],
            # Official Qwen languages + Hindi via community LoRA
            "supported_target": ["en", "hi", "zh", "ja", "ko", "de", "fr", "es", "pt", "ru", "it"],
            "notes": (
                "Hindi→English is the validated first path. "
                "ASR: faster-whisper turbo. Translation: Gemini. "
                "TTS: Qwen3-TTS (Hindi uses community LoRA)."
            ),
        },
    }
