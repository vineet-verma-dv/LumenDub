"""Fix basicsr + modern torchvision (functional_tensor removed)."""

from __future__ import annotations

import sys
from pathlib import Path


def patch_basicsr(site_packages: Path | None = None) -> bool:
    if site_packages is None:
        # Prefer the running interpreter's site-packages
        for p in map(Path, sys.path):
            cand = p / "basicsr" / "data" / "degradations.py"
            if cand.exists():
                site_packages = p
                break
    if site_packages is None:
        print("basicsr not found")
        return False

    target = site_packages / "basicsr" / "data" / "degradations.py"
    if not target.exists():
        print("missing", target)
        return False

    text = target.read_text(encoding="utf-8", errors="replace")
    if "except ModuleNotFoundError" in text and "rgb_to_grayscale" in text:
        print("already patched:", target)
        return True

    old = "from torchvision.transforms.functional_tensor import rgb_to_grayscale"
    new = (
        "try:\n"
        "    from torchvision.transforms.functional_tensor import rgb_to_grayscale\n"
        "except ModuleNotFoundError:  # torchvision>=0.17\n"
        "    from torchvision.transforms.functional import rgb_to_grayscale"
    )
    if old not in text:
        print("pattern not found in", target)
        return False
    target.write_text(text.replace(old, new, 1), encoding="utf-8")
    print("patched:", target)
    return True


def ensure_functional_tensor_shim(site_packages: Path | None = None) -> None:
    """Drop-in shim module for any remaining imports of functional_tensor."""
    if site_packages is None:
        for p in map(Path, sys.path):
            if (p / "torchvision" / "transforms").exists():
                site_packages = p
                break
    if site_packages is None:
        return
    shim_dir = site_packages / "torchvision" / "transforms"
    shim = shim_dir / "functional_tensor.py"
    if shim.exists():
        return
    shim.write_text(
        '"""Compat shim — torchvision removed functional_tensor; re-export from functional."""\n'
        "from torchvision.transforms.functional import *  # noqa: F403\n",
        encoding="utf-8",
    )
    print("wrote shim:", shim)


if __name__ == "__main__":
    ok = patch_basicsr()
    ensure_functional_tensor_shim()
    raise SystemExit(0 if ok else 1)
