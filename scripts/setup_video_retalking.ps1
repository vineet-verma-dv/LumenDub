# Install OpenTalker/video-retalking + checkpoints for subprocess lip-sync
# https://github.com/OpenTalker/video-retalking
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Models = Join-Path $Root "models"
$Repo = Join-Path $Models "video-retalking"
$Ckpt = Join-Path $Repo "checkpoints"
$Py = Join-Path $Root "backend\.venv\Scripts\python.exe"
$Pip = Join-Path $Root "backend\.venv\Scripts\pip.exe"
$Log = Join-Path $PSScriptRoot "setup_video_retalking.log"
$Patcher = Join-Path $PSScriptRoot "patches\apply_video_retalking_patches.py"

function Log([string]$msg) {
  $line = "[{0}] {1}" -f (Get-Date -Format "HH:mm:ss"), $msg
  Write-Host $line
  Add-Content -Path $Log -Value $line
}

function Ensure-Dir($p) { New-Item -ItemType Directory -Force -Path $p | Out-Null }

function Download-File($Url, $Out) {
  Ensure-Dir (Split-Path -Parent $Out)
  if ((Test-Path $Out) -and (Get-Item $Out).Length -gt 1000) {
    Log "  skip (exists): $Out"
    return
  }
  Log "  GET $Url"
  & curl.exe -L --retry 5 --retry-delay 2 --continue-at - -o $Out $Url
  if (-not (Test-Path $Out) -or (Get-Item $Out).Length -lt 1000) {
    throw "Download failed or too small: $Out"
  }
}

if (-not (Test-Path $Py)) { throw "Missing backend venv. Run scripts\setup_backend.ps1 first." }

"" | Set-Content $Log
Log "Project: $Root"

Write-Host "============================================"
Write-Host " 1) Clone / extract VideoReTalking"
Write-Host "============================================"
Ensure-Dir $Models
$zip = Join-Path $Models "video-retalking-src.zip"
if (-not (Test-Path (Join-Path $Repo "inference.py"))) {
  Download-File "https://github.com/OpenTalker/video-retalking/archive/refs/heads/main.zip" $zip
  $extract = Join-Path $Models "_extract_video_retalking"
  if (Test-Path $extract) { Remove-Item -Recurse -Force $extract }
  Ensure-Dir $extract
  Expand-Archive -Path $zip -DestinationPath $extract -Force
  $extracted = Get-ChildItem $extract -Directory | Select-Object -First 1
  if (-not $extracted) { throw "Zip extract failed" }
  if (Test-Path $Repo) { Remove-Item -Recurse -Force $Repo }
  Move-Item $extracted.FullName $Repo
  Remove-Item -Recurse -Force $extract -ErrorAction SilentlyContinue
  Log "Repo ready: $Repo"
} else {
  Log "Repo already present: $Repo"
}

Write-Host "============================================"
Write-Host " 2) Apply Windows + --up_face_res patches"
Write-Host "============================================"
& $Py $Patcher $Repo
if ($LASTEXITCODE -ne 0) { throw "Patcher failed" }

Write-Host "============================================"
Write-Host " 3) Lightweight Python deps (reuse venv torch)"
Write-Host "============================================"
# Do NOT pin torch==1.9 — keep the studio CUDA torch. Install remaining libs.
& $Pip install "face-alignment" "kornia" "ninja" "dlib-bin" "basicsr" "facexlib" "gfpgan" "yapf" "tb-nightly" "lpips" 2>&1 | Tee-Object -FilePath $Log -Append

Write-Host "============================================"
Write-Host " 3b) Patch basicsr for modern torchvision"
Write-Host "============================================"
$BasicsrPatch = Join-Path $PSScriptRoot "patches\fix_basicsr_torchvision.py"
& $Py $BasicsrPatch 2>&1 | Tee-Object -FilePath $Log -Append

Write-Host "============================================"
Write-Host " 4) Download checkpoints (GitHub release + HF)"
Write-Host "============================================"
Ensure-Dir $Ckpt
$Release = "https://github.com/OpenTalker/video-retalking/releases/download/v0.0.1"
$files = @(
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
  "BFM.zip"
)
foreach ($f in $files) {
  Download-File "$Release/$f" (Join-Path $Ckpt $f)
}

# BFM folder
$BfmZip = Join-Path $Ckpt "BFM.zip"
$BfmDir = Join-Path $Ckpt "BFM"
if (-not (Test-Path $BfmDir)) {
  Log "Extracting BFM.zip ..."
  Expand-Archive -Path $BfmZip -DestinationPath $Ckpt -Force
  # zip may contain a BFM/ folder or loose files
  if (-not (Test-Path $BfmDir)) {
    $maybe = Get-ChildItem $Ckpt -Directory | Where-Object { $_.Name -match "BFM" } | Select-Object -First 1
    if ($maybe -and $maybe.FullName -ne $BfmDir) {
      Move-Item $maybe.FullName $BfmDir
    }
  }
}

# GPEN / GFPGAN often look for models under checkpoints/ subfolders too
$GpenDir = Join-Path $Ckpt "GPEN-BFR-512"
Ensure-Dir $GpenDir
$GpenSrc = Join-Path $Ckpt "GPEN-BFR-512.pth"
$GpenDst = Join-Path $GpenDir "GPEN-BFR-512.pth"
if ((Test-Path $GpenSrc) -and -not (Test-Path $GpenDst)) {
  Copy-Item $GpenSrc $GpenDst
}

# ganimation weight expected under checkpoints/
$Gani = Join-Path $Ckpt "30_net_gen.pth"

Write-Host "============================================"
Write-Host " 5) Readiness check"
Write-Host "============================================"
& $Py -c @"
from pathlib import Path
import sys
sys.path.insert(0, r'$Root\backend')
from app.models.lipsync import VideoReTalkingEngine
e = VideoReTalkingEngine()
print(e.status())
if not e.available():
    raise SystemExit('VideoReTalking not ready — missing checkpoints')
print('READY')
"@
if ($LASTEXITCODE -ne 0) { throw "Readiness check failed" }

Log "Done. Select VideoReTalking in Studio lip-sync dropdown."
Write-Host "Log: $Log"
