# Install ByteDance LatentSync (recommended 1.5 for 8–16GB VRAM)
# Better mouth sync quality than Wav2Lip. Apache-2.0.
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Target = Join-Path $Root "models\latentsync"
$Repo = Join-Path $Target "repo"
$CkptDir = Join-Path $Target "checkpoints"
New-Item -ItemType Directory -Force -Path $CkptDir | Out-Null

Write-Host "==> Cloning LatentSync..."
if (-not (Test-Path (Join-Path $Repo ".git"))) {
  if (Test-Path $Repo) { Remove-Item -Recurse -Force $Repo }
  git clone --depth 1 https://github.com/bytedance/LatentSync.git $Repo
} else {
  Write-Host "Repo already present: $Repo"
}

Write-Host "==> Installing LatentSync Python deps into backend venv (best-effort)..."
$Py = Join-Path $Root "backend\.venv\Scripts\pip.exe"
if (Test-Path $Py) {
  # Core deps commonly required; full env may need setup_env.sh extras
  & $Py install -q omegaconf einops diffusers accelerate "transformers>=4.39" opencv-python-headless 2>$null
} else {
  Write-Host "WARN: backend venv pip not found — install deps manually inside LatentSync docs."
}

Write-Host "==> Downloading checkpoints (LatentSync 1.5 / shared unet + whisper tiny)..."
# Official HF host. 1.5/1.6 share similar layout; unet filename is latentsync_unet.pt
$UNet = Join-Path $CkptDir "latentsync_unet.pt"
$WhisperDir = Join-Path $CkptDir "whisper"
New-Item -ItemType Directory -Force -Path $WhisperDir | Out-Null
$Whisper = Join-Path $WhisperDir "tiny.pt"

if (-not (Test-Path $UNet) -or (Get-Item $UNet).Length -lt 50MB) {
  Write-Host "Downloading latentsync_unet.pt (large)..."
  # Prefer 1.5 weights when available; fall back to LatentSync-1.6 repo file name
  curl.exe -L --retry 3 -o $UNet `
    "https://huggingface.co/ByteDance/LatentSync-1.5/resolve/main/latentsync_unet.pt"
  if (-not (Test-Path $UNet) -or (Get-Item $UNet).Length -lt 50MB) {
    Write-Host "1.5 URL failed — trying LatentSync-1.6 bucket filename..."
    curl.exe -L --retry 3 -o $UNet `
      "https://huggingface.co/ByteDance/LatentSync-1.6/resolve/main/latentsync_unet.pt"
  }
}
if (-not (Test-Path $Whisper) -or (Get-Item $Whisper).Length -lt 1MB) {
  curl.exe -L --retry 3 -o $Whisper `
    "https://huggingface.co/ByteDance/LatentSync-1.6/resolve/main/whisper/tiny.pt"
}

# LatentSync inference often expects ./checkpoints relative to repo cwd
$RepoCkpt = Join-Path $Repo "checkpoints"
New-Item -ItemType Directory -Force -Path $RepoCkpt | Out-Null
$RepoWhisper = Join-Path $RepoCkpt "whisper"
New-Item -ItemType Directory -Force -Path $RepoWhisper | Out-Null
Copy-Item -Force $UNet (Join-Path $RepoCkpt "latentsync_unet.pt")
if (Test-Path $Whisper) {
  Copy-Item -Force $Whisper (Join-Path $RepoWhisper "tiny.pt")
}

Write-Host ""
Write-Host "LatentSync layout:"
Get-ChildItem $CkptDir -Recurse | Select-Object FullName, Length | Format-Table -AutoSize
Write-Host ""
Write-Host "Done. In Studio set Lip-sync = LatentSync 1.5 (~8GB VRAM)."
Write-Host "Avoid LatentSync 1.6 on 16GB GPUs (needs ~18GB)."
Write-Host "Ensure TTS VRAM is offloaded first (pipeline does this automatically)."
