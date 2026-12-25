"""Fast parallel checkpoint download for VideoReTalking."""
from __future__ import annotations

import shutil
import zipfile
from pathlib import Path

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]
CKPT = ROOT / "models" / "video-retalking" / "checkpoints"
CKPT.mkdir(parents=True, exist_ok=True)

REQUIRED = [
    "DNet.pt",
    "LNet.pth",
    "ENet.pth",
    "GFPGANv1.3.pth",
    "GPEN-BFR-512.pth",
    "face3d_pretrain_epoch_20.pth",
    "shape_predictor_68_face_landmarks.dat",
]

print("snapshot_download camenduru/video-retalking ...", flush=True)
local = snapshot_download(
    repo_id="camenduru/video-retalking",
    local_dir=str(CKPT / "_hf"),
    local_dir_use_symlinks=False,
    max_workers=8,
    allow_patterns=[
        "DNet.pt",
        "LNet.pth",
        "ENet.pth",
        "GFPGANv1.3.pth",
        "GPEN-BFR-512.pth",
        "ParseNet-latest.pth",
        "RetinaFace-R50.pth",
        "face3d_pretrain_epoch_20.pth",
        "shape_predictor_68_face_landmarks.dat",
        "expression.mat",
        "30_net_gen.pth",
        "BFM.zip",
        "BFM/*",
    ],
)
print("downloaded to", local, flush=True)
src = Path(local)

for p in src.rglob("*"):
    if not p.is_file():
        continue
    if "BFM" in p.parts and p.suffix != ".zip":
        rel = Path(*p.parts[p.parts.index("BFM") :])
        dst = CKPT / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists() or dst.stat().st_size != p.stat().st_size:
            shutil.copy2(p, dst)
        continue
    dst = CKPT / p.name
    if not dst.exists() or dst.stat().st_size != p.stat().st_size:
        shutil.copy2(p, dst)
        print(f"  {p.name}: {dst.stat().st_size / 1e6:.1f} MB", flush=True)

bfm_zip = CKPT / "BFM.zip"
bfm_dir = CKPT / "BFM"
if bfm_zip.exists() and (not bfm_dir.exists() or not any(bfm_dir.iterdir())):
    print("extracting BFM.zip ...", flush=True)
    with zipfile.ZipFile(bfm_zip, "r") as z:
        z.extractall(CKPT)

gpen_dir = CKPT / "GPEN-BFR-512"
gpen_dir.mkdir(exist_ok=True)
src_g = CKPT / "GPEN-BFR-512.pth"
if src_g.exists():
    shutil.copy2(src_g, gpen_dir / "GPEN-BFR-512.pth")

missing = [
    r for r in REQUIRED if not (CKPT / r).exists() or (CKPT / r).stat().st_size < 1_000_000
]
for r in REQUIRED:
    p = CKPT / r
    if p.exists():
        print(f"OK  {r}: {p.stat().st_size / 1e6:.1f} MB", flush=True)
    else:
        print(f"ABSENT {r}", flush=True)
if missing:
    raise SystemExit(f"MISSING: {missing}")

# readiness via engine
import sys

sys.path.insert(0, str(ROOT / "backend"))
from app.models.lipsync import VideoReTalkingEngine

st = VideoReTalkingEngine().status()
print(st, flush=True)
if not st["ready"]:
    raise SystemExit("engine not ready")
print("VIDEO_RETALKING_FULLY_INSTALLED", flush=True)
