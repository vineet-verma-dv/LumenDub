# Free public URL via Cloudflare Quick Tunnel (PC must stay on).
# Prerequisites: backend + frontend already running (ports 8000 + 3000).
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Tools = "c:\Users\Antplay\Desktop\major-project\.tools"
$CfDir = Join-Path $Tools "cloudflared"
$CfExe = Join-Path $CfDir "cloudflared.exe"

if (-not (Test-Path $CfExe)) {
  New-Item -ItemType Directory -Force -Path $CfDir | Out-Null
  $zip = Join-Path $CfDir "cloudflared-windows-amd64.exe"
  Write-Host "Downloading cloudflared..."
  Invoke-WebRequest -Uri "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-windows-amd64.exe" -OutFile $zip -UseBasicParsing
  Move-Item -Force $zip $CfExe
}

try {
  $null = Invoke-WebRequest -Uri "http://127.0.0.1:3000" -UseBasicParsing -TimeoutSec 5
} catch {
  throw "Frontend not reachable on :3000. Run scripts\start_frontend.ps1 first."
}
try {
  $null = Invoke-WebRequest -Uri "http://127.0.0.1:8000/api/health" -UseBasicParsing -TimeoutSec 5
} catch {
  throw "Backend not reachable on :8000. Run scripts\start_backend.ps1 first."
}

Write-Host ""
Write-Host "Starting free Cloudflare tunnel to http://127.0.0.1:3000"
Write-Host "Watch for a https://*.trycloudflare.com URL below."
Write-Host "Demo job: /jobs/20bceb7f-d194-420f-a7ac-7f32d6e2ed21"
Write-Host "PC must stay awake; URL changes each restart."
Write-Host ""

& $CfExe tunnel --url http://127.0.0.1:3000
