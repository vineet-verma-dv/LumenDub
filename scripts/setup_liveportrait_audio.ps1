# Install Hekenye/LivePortrait-AudioDriven base weights (LivePortrait + Whisper Tiny).
# NOTE: Audio-to-Motion (audio2motion.safetensors + statistic.pt) is NOT published.
# You must train or obtain those separately before the engine becomes ready.
# https://github.com/Hekenye/LivePortrait-AudioDriven/issues/1
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Models = Join-Path $Root "models"
$Repo = Join-Path $Models "LivePortrait-AudioDriven"
$Weights = Join-Path $Repo "pretrained_weights"
$AudioProc = Join-Path $Weights "audio_processor"
$Py = Join-Path $Root "backend\.venv\Scripts\python.exe"
$Pip = Join-Path $Root "backend\.venv\Scripts\pip.exe"
$Log = Join-Path $PSScriptRoot "setup_liveportrait_audio.log"

function Log([string]$msg) {
  $line = "[{0}] {1}" -f (Get-Date -Format "HH:mm:ss"), $msg
  Write-Host $line
  Add-Content -Path $Log -Value $line
}

function Ensure-Dir($p) { New-Item -ItemType Directory -Force -Path $p | Out-Null }

if (-not (Test-Path $Py)) { throw "Missing backend venv. Run scripts\setup_backend.ps1 first." }
if (-not (Test-Path (Join-Path $Repo "inference_with_audio.py"))) {
  throw "Repo missing at $Repo - re-run extract/clone of Hekenye/LivePortrait-AudioDriven"
}

"" | Set-Content $Log
Log "Project: $Root"
Log "Repo: $Repo"

Write-Host "============================================"
Write-Host " 1) Python deps (reuse studio CUDA torch)"
Write-Host "============================================"
# Do not reinstall torch — keep backend CUDA build
# Do NOT pin transformers — studio TTS (VoxCPM/Qwen) needs a recent transformers.
& $Pip install "tyro" "einops" "safetensors" "torchdiffeq" "onnxruntime-gpu" "decord" "omegaconf" "pyyaml" "opencv-python" "imageio" "imageio-ffmpeg" "scikit-image" 2>&1 | Tee-Object -FilePath $Log -Append

Write-Host "============================================"
Write-Host " 2) Download LivePortrait base weights (HF)"
Write-Host "============================================"
Ensure-Dir $Weights
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
& $Py -u -c @"
from pathlib import Path
from huggingface_hub import snapshot_download
import shutil

weights = Path(r'$Weights')
weights.mkdir(parents=True, exist_ok=True)
print('Downloading KlingTeam/LivePortrait ->', weights, flush=True)
local = snapshot_download(
    repo_id='KlingTeam/LivePortrait',
    local_dir=str(weights / '_hf_lp'),
    local_dir_use_symlinks=False,
    max_workers=8,
    ignore_patterns=['*.git*', 'README.md', 'docs/*', '.gitattributes'],
)
src = Path(local)
for p in src.rglob('*'):
    if not p.is_file():
        continue
    rel = p.relative_to(src)
    dst = weights / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists() or dst.stat().st_size != p.stat().st_size:
        shutil.copy2(p, dst)
        print(' ', rel, flush=True)
print('LivePortrait base OK', flush=True)
"@
if ($LASTEXITCODE -ne 0) { throw "LivePortrait weight download failed" }

Write-Host "============================================"
Write-Host " 3) Whisper Tiny for audio_processor"
Write-Host "============================================"
Ensure-Dir $AudioProc
$Tiny = Join-Path $AudioProc "tiny.pt"
if (-not (Test-Path $Tiny) -or (Get-Item $Tiny).Length -lt 10MB) {
  $Url = "https://openaipublic.azureedge.net/main/whisper/models/65147644a518d12f04e32d6f3b26facc3f8dd46e5390956a9424a650c0ce22b9/tiny.pt"
  Log "GET $Url"
  & curl.exe -L --retry 5 --retry-delay 2 -o $Tiny $Url
}
if (-not (Test-Path $Tiny) -or (Get-Item $Tiny).Length -lt 10MB) {
  throw "Whisper tiny.pt missing/corrupt at $Tiny"
}
Log "Whisper tiny: $([math]::Round((Get-Item $Tiny).Length/1MB,1)) MB"

# Allow .pth audio2motion via torch.load (upstream uses safetensors.load_file only)
$Gen = Join-Path $Repo "src\generator.py"
if (Test-Path $Gen) {
  $txt = Get-Content $Gen -Raw
  if ($txt -notmatch "torch.load.*pretrained_model_path") {
    $old = "state_dict = load_file(args.pretrained_model_path)"
    $new = @"
if str(args.pretrained_model_path).endswith(('.safetensors',)):
            state_dict = load_file(args.pretrained_model_path)
        else:
            state_dict = torch.load(args.pretrained_model_path, map_location=args.device, weights_only=False)
"@
    if ($txt.Contains($old)) {
      $txt = $txt.Replace($old, $new)
      Set-Content -Path $Gen -Value $txt -Encoding UTF8
      Log "Patched generator.py to accept .pth checkpoints"
    }
  }
}

Write-Host "============================================"
Write-Host " 4) Readiness check"
Write-Host "============================================"
& $Py -c @"
import sys
sys.path.insert(0, r'$Root\backend')
from app.models.lipsync import LivePortraitAudioEngine
e = LivePortraitAudioEngine()
print(e.status())
if e.available():
    print('READY')
else:
    print('PARTIAL - place trained audio2motion.safetensors + statistic.pt under:')
    print(r'  $Weights')
    print('Author does not publish these weights (train on MEAD).')
"@

Log "Done. Engine ready only after audio2motion + statistic.pt are present."
Write-Host "Log: $Log"
