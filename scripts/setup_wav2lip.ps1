# Download Wav2Lip repo + GAN checkpoint + S3FD face detector
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Target = Join-Path $Root "models\wav2lip"
$Repo = Join-Path $Target "repo"
$CkptDir = Join-Path $Target "checkpoints"
New-Item -ItemType Directory -Force -Path $CkptDir | Out-Null

Write-Host "Downloading Wav2Lip source zip..."
$zip = Join-Path $Target "Wav2Lip-master.zip"
curl.exe -L --retry 3 -o $zip "https://github.com/Rudrabha/Wav2Lip/archive/refs/heads/master.zip"
if (Test-Path $Repo) { Remove-Item -Recurse -Force $Repo }
Expand-Archive -Path $zip -DestinationPath $Target -Force
$extracted = Get-ChildItem $Target -Directory | Where-Object { $_.Name -like "Wav2Lip*" } | Select-Object -First 1
if ($extracted) {
  if (Test-Path $Repo) { Remove-Item -Recurse -Force $Repo }
  Move-Item $extracted.FullName $Repo
}

Write-Host "Downloading wav2lip_gan.pth from Hugging Face mirror..."
curl.exe -L --retry 3 -o (Join-Path $CkptDir "wav2lip_gan.pth") `
  "https://huggingface.co/camenduru/Wav2Lip/resolve/main/checkpoints/wav2lip_gan.pth"

Write-Host "Downloading S3FD face detector..."
$sfd = Join-Path $Repo "face_detection\detection\sfd"
New-Item -ItemType Directory -Force -Path $sfd | Out-Null
curl.exe -L --retry 3 -o (Join-Path $sfd "s3fd.pth") `
  "https://www.adrianbulat.com/downloads/python-fan/s3fd-619a316812.pth"

# Patch librosa API for modern versions
$audioPy = Join-Path $Repo "audio.py"
if (Test-Path $audioPy) {
  $txt = Get-Content $audioPy -Raw
  if ($txt -match 'librosa\.filters\.mel\(hp\.sample_rate') {
    $txt = $txt -replace 'return librosa\.filters\.mel\(hp\.sample_rate, hp\.n_fft, n_mels=hp\.num_mels,\s*fmin=hp\.fmin, fmax=hp\.fmax\)', @'
return librosa.filters.mel(
        sr=hp.sample_rate,
        n_fft=hp.n_fft,
        n_mels=hp.num_mels,
        fmin=hp.fmin,
        fmax=hp.fmax,
    )
'@
    Set-Content -Path $audioPy -Value $txt -Encoding utf8
  }
}
$utilsPy = Join-Path $Repo "face_detection\utils.py"
if (Test-Path $utilsPy) {
  (Get-Content $utilsPy -Raw) -replace 'dtype=np\.int\)', 'dtype=np.int32)' | Set-Content $utilsPy -Encoding utf8
}

Write-Host "Wav2Lip ready at $Target"
Get-ChildItem $CkptDir | Format-Table Name, Length
Get-ChildItem $sfd | Format-Table Name, Length
