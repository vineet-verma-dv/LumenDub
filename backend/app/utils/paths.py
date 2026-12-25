"""Safe path helpers."""

from __future__ import annotations

import re
import uuid
from pathlib import Path


SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def new_job_id() -> str:
    return str(uuid.uuid4())


def safe_filename(name: str, fallback: str = "video.mp4") -> str:
    base = Path(name).name
    cleaned = SAFE_NAME_RE.sub("_", base).strip("._")
    if not cleaned or cleaned in {".", ".."}:
        return fallback
    if len(cleaned) > 180:
        stem = Path(cleaned).stem[:150]
        suffix = Path(cleaned).suffix[:20]
        cleaned = f"{stem}{suffix}"
    return cleaned


def ensure_within(base: Path, target: Path) -> Path:
    base_r = base.resolve()
    target_r = target.resolve()
    if not str(target_r).startswith(str(base_r)):
        raise ValueError("Path traversal detected")
    return target_r
