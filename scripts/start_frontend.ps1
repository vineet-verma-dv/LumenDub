$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Frontend = Join-Path $Root "frontend"
$env:Path = [System.Environment]::GetEnvironmentVariable("Path","Machine") + ";" + [System.Environment]::GetEnvironmentVariable("Path","User")

# Portable node from monorepo tools if needed
$nodeDir = "c:\Users\Antplay\Desktop\major-project\.tools\node-v20.18.0-win-x64"
if (Test-Path $nodeDir) { $env:Path = "$nodeDir;$env:Path" }

Set-Location $Frontend
if (-not (Test-Path (Join-Path $Frontend "node_modules"))) {
  npm install
}
# Empty = browser uses same-origin /api/* (Next rewrite → backend).
# Required for Cloudflare Tunnel / phone access; do not hardcode 127.0.0.1.
Remove-Item Env:NEXT_PUBLIC_API_URL -ErrorAction SilentlyContinue
$env:NEXT_PUBLIC_SHOWCASE_JOB_ID = "20bceb7f-d194-420f-a7ac-7f32d6e2ed21"
npm run dev
