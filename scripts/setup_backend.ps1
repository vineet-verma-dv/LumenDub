# Setup Python venv + PyTorch CUDA + backend deps
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Backend = Join-Path $Root "backend"
$Venv = Join-Path $Backend ".venv"

Write-Host "==> Project root: $Root"
$env:Path = [System.Environment]::GetEnvironmentVariable("Path","Machine") + ";" + [System.Environment]::GetEnvironmentVariable("Path","User")

python --version
if (-not (Test-Path $Venv)) {
  python -m venv $Venv
}
$Py = Join-Path $Venv "Scripts\python.exe"
$Pip = Join-Path $Venv "Scripts\pip.exe"

& $Py -m pip install --upgrade pip wheel setuptools

Write-Host "==> Installing PyTorch CUDA 12.4 wheels"
& $Pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

Write-Host "==> Installing backend requirements"
& $Pip install -r (Join-Path $Backend "requirements.txt")

Write-Host "==> Verifying CUDA"
& $Py -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"

Write-Host "Done. Activate with: $Backend\.venv\Scripts\Activate.ps1"
