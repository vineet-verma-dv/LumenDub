"""PyTorch 2.6+ compatibility helpers for MuseTalk checkpoints."""

from __future__ import annotations

from typing import Any, Optional, Union

import torch


def safe_torch_load(
    path: Union[str, Any],
    map_location: Optional[Any] = None,
    **kwargs: Any,
) -> Any:
    """
    Load local MuseTalk / face-parse weights.

    PyTorch 2.6 defaults weights_only=True, which breaks legacy .pth/.tar
    checkpoints (resnet18, some FAN weights). These files are from our install.
    """
    kwargs.setdefault("weights_only", False)
    if map_location is not None:
        return torch.load(path, map_location=map_location, **kwargs)
    return torch.load(path, **kwargs)
