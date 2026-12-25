$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Backend = Join-Path $Root "backend"
$env:Path = [System.Environment]::GetEnvironmentVariable("Path","Machine") + ";" + [System.Environment]::GetEnvironmentVariable("Path","User")

# Ensure FFmpeg from project tools if present
$ff = "c:\Users\Antplay\Desktop\major-project\.tools\ffmpeg\ffmpeg-master-latest-win64-gpl\bin"
if (Test-Path $ff) { $env:Path = "$ff;$env:Path" }

Set-Location $Backend
$Py = Join-Path $Backend ".venv\Scripts\python.exe"
if (-not (Test-Path $Py)) { throw "Missing venv. Run scripts\setup_backend.ps1 first." }

# Stop any stale uvicorn on :8000 (avoids old code / wrong Python still serving)
Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" | Where-Object {
  $_.CommandLine -and ($_.CommandLine -match 'uvicorn.*app\.main|:8000')
} | ForEach-Object {
  Write-Host "Stopping stale backend PID $($_.ProcessId)"
  Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue
}
Start-Sleep -Seconds 1

$env:PYTHONPATH = $Backend
# Avoid WinError 1314 when Hugging Face tries to create symlinks without admin/Developer Mode
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
# Prefer run_server.py so Windows venv does not re-exec system Python via `python -m`.
& $Py (Join-Path $Backend "run_server.py")
