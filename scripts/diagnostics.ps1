$ErrorActionPreference = "Continue"
$Root = Split-Path -Parent $PSScriptRoot
$Out = Join-Path $Root "docs\ENVIRONMENT.md"
$env:Path = [System.Environment]::GetEnvironmentVariable("Path","Machine") + ";" + [System.Environment]::GetEnvironmentVariable("Path","User")
$ff = "c:\Users\Antplay\Desktop\major-project\.tools\ffmpeg\ffmpeg-master-latest-win64-gpl\bin"
if (Test-Path $ff) { $env:Path = "$ff;$env:Path" }
$nodeDir = "c:\Users\Antplay\Desktop\major-project\.tools\node-v20.18.0-win-x64"
if (Test-Path $nodeDir) { $env:Path = "$nodeDir;$env:Path" }

$lines = @()
$lines += "# Environment diagnostics"
$lines += ""
$lines += "Generated: $(Get-Date -Format o)"
$lines += ""
$lines += "## OS / hardware"
$lines += '```'
$lines += (systeminfo | Select-String "OS Name","OS Version","Total Physical Memory" | ForEach-Object { $_.Line }) -join "`n"
$lines += '```'
$lines += ""
$lines += "## NVIDIA"
$lines += '```'
$lines += (nvidia-smi 2>&1 | Out-String)
$lines += '```'
$lines += ""
$lines += "## Tooling"
$lines += "- python: $(try { python --version 2>&1 } catch { $_ })"
$lines += "- node: $(try { node --version 2>&1 } catch { $_ })"
$lines += "- npm: $(try { npm --version 2>&1 } catch { $_ })"
$lines += "- ffmpeg: $(try { (ffmpeg -version 2>&1 | Select-Object -First 1) } catch { $_ })"
$lines += "- ffprobe: $(try { (ffprobe -version 2>&1 | Select-Object -First 1) } catch { $_ })"
$lines += "- git: $(try { git --version 2>&1 } catch { 'not installed' })"

$Py = Join-Path $Root "backend\.venv\Scripts\python.exe"
if (Test-Path $Py) {
  $lines += ""
  $lines += "## PyTorch"
  $lines += '```'
  $lines += (& $Py -c "import torch; print(torch.__version__); print('cuda', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')" 2>&1 | Out-String)
  $lines += '```'
}

New-Item -ItemType Directory -Force -Path (Split-Path $Out) | Out-Null
$lines -join "`n" | Set-Content -Path $Out -Encoding utf8
Write-Host "Wrote $Out"
Get-Content $Out
