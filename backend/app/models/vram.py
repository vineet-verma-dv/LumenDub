"""Stage-aware GPU memory offload — free VRAM before the next heavy model."""

from __future__ import annotations

import gc
import time
from typing import Any, Dict, Optional

from app.core.logging import get_logger

logger = get_logger(__name__)


def vram_snapshot() -> Dict[str, Optional[float]]:
    """Return allocated / reserved / free VRAM in MB (None if no CUDA)."""
    try:
        import torch

        if not torch.cuda.is_available():
            return {"allocated_mb": None, "reserved_mb": None, "free_mb": None, "total_mb": None}
        props = torch.cuda.get_device_properties(0)
        total = props.total_memory
        reserved = torch.cuda.memory_reserved(0)
        allocated = torch.cuda.memory_allocated(0)
        free = max(0, total - reserved)
        return {
            "allocated_mb": round(allocated / (1024**2), 1),
            "reserved_mb": round(reserved / (1024**2), 1),
            "free_mb": round(free / (1024**2), 1),
            "total_mb": round(total / (1024**2), 1),
        }
    except Exception:  # noqa: BLE001
        return {"allocated_mb": None, "reserved_mb": None, "free_mb": None, "total_mb": None}


def offload_vram(reason: str = "stage_handoff", rounds: int = 3) -> Dict[str, Any]:
    """
    Aggressively release CUDA memory so the next stage (e.g. lip-sync) can use
    the full GPU. Call after TTS / ASR / translation unload().

    Strategy:
      1) Run Python GC several times (breaks ref cycles to nn.Modules)
      2) empty_cache + ipc_collect + synchronize
      3) Optional: reset peak stats for cleaner diagnostics
    """
    before = vram_snapshot()
    try:
        import torch

        for _ in range(max(1, rounds)):
            gc.collect()
            if torch.cuda.is_available():
                try:
                    torch.cuda.synchronize()
                except Exception:  # noqa: BLE001
                    pass
                torch.cuda.empty_cache()
                try:
                    torch.cuda.ipc_collect()
                except Exception:  # noqa: BLE001
                    pass
            time.sleep(0.05)

        if torch.cuda.is_available():
            try:
                torch.cuda.reset_peak_memory_stats()
            except Exception:  # noqa: BLE001
                pass
    except Exception as exc:  # noqa: BLE001
        logger.warning("vram_offload_partial", reason=reason, error=str(exc))

    after = vram_snapshot()
    logger.info(
        "vram_offload",
        reason=reason,
        before_allocated_mb=before.get("allocated_mb"),
        after_allocated_mb=after.get("allocated_mb"),
        after_free_mb=after.get("free_mb"),
        total_mb=after.get("total_mb"),
    )
    return {"before": before, "after": after, "reason": reason}
