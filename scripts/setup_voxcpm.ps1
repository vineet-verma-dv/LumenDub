# Install VoxCPM package + download VoxCPM2 (2B) and VoxCPM1.5 (~0.6B) weights
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Backend = Join-Path $Root "backend"
$VenvPy = Join-Path $Backend ".venv\Scripts\python.exe"
$Pip = Join-Path $Backend ".venv\Scripts\pip.exe"
$Log = Join-Path $PSScriptRoot "setup_voxcpm.log"

function Log([string]$msg) {
  $line = "[{0}] {1}" -f (Get-Date -Format "HH:mm:ss"), $msg
  Write-Host $line
  Add-Content -Path $Log -Value $line
}

if (-not (Test-Path $VenvPy)) {
  throw "Backend venv missing. Run scripts/setup_backend.ps1 first."
}

"" | Set-Content $Log
Log "Project: $Root"
Log "Installing voxcpm into backend/.venv"

& $Pip install --upgrade "voxcpm>=2.0.0" 2>&1 | Tee-Object -FilePath $Log -Append
if ($LASTEXITCODE -ne 0) { throw "pip install voxcpm failed" }

Log "Downloading weights (VoxCPM2 + VoxCPM1.5) — this can take a while"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
& $VenvPy -c @"
import os, sys
os.environ.setdefault('HF_HUB_DISABLE_SYMLINKS_WARNING', '1')
sys.path.insert(0, r'$Backend')
from app.models.voxcpm_tts import ensure_voxcpm_model_local, MODEL_MAP
for key in ('voxcpm-2b', 'voxcpm-0.6b'):
    repo = MODEL_MAP[key]
    print('==> ensuring', key, '->', repo, flush=True)
    path = ensure_voxcpm_model_local(repo)
    print('ready:', path, flush=True)
from voxcpm import VoxCPM
print('voxcpm import OK', flush=True)
"@ 2>&1 | Tee-Object -FilePath $Log -Append
if ($LASTEXITCODE -ne 0) { throw "VoxCPM weight download / import failed" }

Log "Done. Select VoxCPM2 or VoxCPM 0.6B in Studio TTS dropdown."
Write-Host "Log: $Log"
