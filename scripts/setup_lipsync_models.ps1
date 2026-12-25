# Full install: LatentSync 1.5 + 1.6 + MuseTalk 1.5 (repos + weights + deps)
# Uses GitHub zipballs (no git required) + huggingface_hub downloads.
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Models = Join-Path $Root "models"
$Py = Join-Path $Root "backend\.venv\Scripts\python.exe"
$Pip = Join-Path $Root "backend\.venv\Scripts\pip.exe"
if (-not (Test-Path $Py)) { throw "Missing backend venv. Run scripts\setup_backend.ps1 first." }

function Ensure-Dir($p) { New-Item -ItemType Directory -Force -Path $p | Out-Null }

function Download-File($Url, $Out) {
  Ensure-Dir (Split-Path -Parent $Out)
  Write-Host "  GET $Url"
  Write-Host "   -> $Out"
  & curl.exe -L --retry 5 --retry-delay 2 --continue-at - -o $Out $Url
  if (-not (Test-Path $Out) -or (Get-Item $Out).Length -lt 1000) {
    throw "Download failed or too small: $Out"
  }
}

function Expand-RepoZip($ZipUrl, $DestRepo, $NameGlob) {
  Ensure-Dir (Split-Path -Parent $DestRepo)
  $zip = Join-Path (Split-Path -Parent $DestRepo) "$NameGlob-src.zip"
  if (-not (Test-Path $DestRepo) -or -not (Test-Path (Join-Path $DestRepo "README.md"))) {
    Download-File $ZipUrl $zip
    $extractRoot = Join-Path (Split-Path -Parent $DestRepo) "_extract_$NameGlob"
    if (Test-Path $extractRoot) { Remove-Item -Recurse -Force $extractRoot }
    Ensure-Dir $extractRoot
    Expand-Archive -Path $zip -DestinationPath $extractRoot -Force
    $extracted = Get-ChildItem $extractRoot -Directory | Select-Object -First 1
    if (-not $extracted) { throw "Zip extract failed for $NameGlob" }
    if (Test-Path $DestRepo) { Remove-Item -Recurse -Force $DestRepo }
    Move-Item $extracted.FullName $DestRepo
    Remove-Item -Recurse -Force $extractRoot -ErrorAction SilentlyContinue
    Write-Host "  Repo ready: $DestRepo"
  } else {
    Write-Host "  Repo already present: $DestRepo"
  }
}

Write-Host "============================================"
Write-Host " 1) LatentSync code"
Write-Host "============================================"
$LsRoot = Join-Path $Models "latentsync"
$LsRepo = Join-Path $LsRoot "repo"
Expand-RepoZip `
  "https://github.com/bytedance/LatentSync/archive/refs/heads/main.zip" `
  $LsRepo `
  "LatentSync"

# Optional Windows-safe util (decord optional + librosa audio fallback)
$LsUtil = Join-Path $LsRepo "latentsync\utils\util.py"
$LsPatch = Join-Path $PSScriptRoot "patches\latentsync_util.py"
if (Test-Path $LsPatch) {
  Copy-Item -Force $LsPatch $LsUtil
  Write-Host "  Applied LatentSync util Windows patch"
}

Write-Host "============================================"
Write-Host " 2) LatentSync 1.5 + 1.6 checkpoints (HF)"
Write-Host "============================================"
& $Py -c @"
from pathlib import Path
from huggingface_hub import snapshot_download, hf_hub_download

root = Path(r'$Models') / 'latentsync'
ckpt = root / 'checkpoints'
ckpt.mkdir(parents=True, exist_ok=True)

# Shared whisper
whisper_dir = ckpt / 'whisper'
whisper_dir.mkdir(parents=True, exist_ok=True)
print('Downloading whisper/tiny.pt ...')
hf_hub_download('ByteDance/LatentSync-1.5', 'whisper/tiny.pt', local_dir=str(ckpt), local_dir_use_symlinks=False)

print('Downloading LatentSync 1.5 unet + syncnet ...')
v15 = ckpt / 'v1.5'
v15.mkdir(parents=True, exist_ok=True)
for f in ['latentsync_unet.pt', 'stable_syncnet.pt']:
    p = hf_hub_download('ByteDance/LatentSync-1.5', f, local_dir=str(v15), local_dir_use_symlinks=False)
    print(' ', f, Path(p).stat().st_size)

print('Downloading LatentSync 1.6 unet ...')
v16 = ckpt / 'v1.6'
v16.mkdir(parents=True, exist_ok=True)
p = hf_hub_download('ByteDance/LatentSync-1.6', 'latentsync_unet.pt', local_dir=str(v16), local_dir_use_symlinks=False)
print('  latentsync_unet.pt', Path(p).stat().st_size)

# Mirror into repo/checkpoints for relative paths (default to 1.5)
repo_ckpt = root / 'repo' / 'checkpoints'
repo_ckpt.mkdir(parents=True, exist_ok=True)
(repo_ckpt / 'whisper').mkdir(parents=True, exist_ok=True)
import shutil
src_unet = v15 / 'latentsync_unet.pt'
# HF may nest files under repo id folders depending on hub version
def find_file(base: Path, name: str):
    hits = list(base.rglob(name))
    return hits[0] if hits else None

u15 = find_file(v15, 'latentsync_unet.pt')
u16 = find_file(v16, 'latentsync_unet.pt')
w = find_file(ckpt, 'tiny.pt')

def safe_copy(src, dst):
    if src is None or not Path(src).exists():
        return
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        if dst.resolve() == Path(src).resolve():
            return
    except Exception:
        pass
    if not dst.exists() or dst.stat().st_size != Path(src).stat().st_size:
        shutil.copy2(src, dst)

if u15:
    safe_copy(u15, repo_ckpt / 'latentsync_unet.pt')
    safe_copy(u15, ckpt / 'latentsync_unet.pt')  # legacy engine path
if w:
    safe_copy(w, repo_ckpt / 'whisper' / 'tiny.pt')
    safe_copy(w, ckpt / 'whisper' / 'tiny.pt')
print('LatentSync checkpoints mirrored.')
print('1.5 unet:', u15)
print('1.6 unet:', u16)
"@

Write-Host "============================================"
Write-Host " 3) MuseTalk code"
Write-Host "============================================"
$MtRoot = Join-Path $Models "musetalk"
$MtRepo = Join-Path $MtRoot "repo"
Expand-RepoZip `
  "https://github.com/TMElyralab/MuseTalk/archive/refs/heads/main.zip" `
  $MtRepo `
  "MuseTalk"

# Windows patches: face_alignment landmarks + PyTorch 2.6 weights_only=False loads
$MtPre = Join-Path $MtRepo "musetalk\utils\preprocessing.py"
$MtPatch = Join-Path $PSScriptRoot "patches\musetalk_preprocessing.py"
if (Test-Path $MtPatch) {
  Copy-Item -Force $MtPatch $MtPre
  Write-Host "  Applied MuseTalk preprocessing Windows patch"
}
$MtTorch = Join-Path $MtRepo "musetalk\utils\torch_compat.py"
$MtTorchPatch = Join-Path $PSScriptRoot "patches\musetalk_torch_compat.py"
if (Test-Path $MtTorchPatch) {
  Copy-Item -Force $MtTorchPatch $MtTorch
  Write-Host "  Applied MuseTalk torch_compat (PyTorch 2.6) patch"
}

Write-Host "============================================"
Write-Host " 4) MuseTalk weights (HF + auxiliaries)"
Write-Host "============================================"
& $Py -c @"
from pathlib import Path
from huggingface_hub import snapshot_download, hf_hub_download
import shutil

root = Path(r'$MtRoot')
# MuseTalk expects weights under repo/models/
models_dir = root / 'repo' / 'models'
models_dir.mkdir(parents=True, exist_ok=True)

print('Downloading TMElyralab/MuseTalk (musetalk + musetalkV15) ...')
snapshot_download(
    'TMElyralab/MuseTalk',
    local_dir=str(models_dir / '_hf_musetalk'),
    local_dir_use_symlinks=False,
    allow_patterns=[
        'musetalk/*',
        'musetalkV15/*',
    ],
)

def hoist(src_name, dst_name):
    src = models_dir / '_hf_musetalk' / src_name
    # sometimes nested
    if not src.exists():
        hits = list((models_dir / '_hf_musetalk').rglob(src_name))
        # find directory named src_name
        dirs = [p for p in (models_dir / '_hf_musetalk').rglob('*') if p.is_dir() and p.name == src_name]
        src = dirs[0] if dirs else src
    dst = models_dir / dst_name
    if src.exists():
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst)
        print('  hoisted', src, '->', dst)
    else:
        print('  MISSING', src_name)

hoist('musetalk', 'musetalk')
hoist('musetalkV15', 'musetalkV15')

print('Downloading sd-vae-ft-mse ...')
snapshot_download(
    'stabilityai/sd-vae-ft-mse',
    local_dir=str(models_dir / 'sd-vae'),
    local_dir_use_symlinks=False,
    allow_patterns=['config.json', 'diffusion_pytorch_model.bin', 'diffusion_pytorch_model.safetensors'],
)

print('Downloading openai/whisper-tiny ...')
snapshot_download(
    'openai/whisper-tiny',
    local_dir=str(models_dir / 'whisper'),
    local_dir_use_symlinks=False,
    allow_patterns=['config.json', 'pytorch_model.bin', 'preprocessor_config.json', 'model.safetensors'],
)

print('Downloading DWPose ...')
dw = models_dir / 'dwpose'
dw.mkdir(parents=True, exist_ok=True)
hf_hub_download('yzd-v/DWPose', 'dw-ll_ucoco_384.pth', local_dir=str(dw), local_dir_use_symlinks=False)

print('Downloading SyncNet (from LatentSync) ...')
sn = models_dir / 'syncnet'
sn.mkdir(parents=True, exist_ok=True)
# MuseTalk docs reference latentsync_syncnet.pt — try stable_syncnet / syncnet names
try:
    p = hf_hub_download('ByteDance/LatentSync-1.5', 'stable_syncnet.pt', local_dir=str(sn), local_dir_use_symlinks=False)
    # also copy expected filename
    src = Path(p)
    dest = sn / 'latentsync_syncnet.pt'
    if src.exists() and not dest.exists():
        shutil.copy2(src, dest)
    print('  syncnet ok', dest if dest.exists() else src)
except Exception as e:
    print('  syncnet warn', e)

print('Downloading face-parse resnet18 ...')
fp = models_dir / 'face-parse-bisent'
fp.mkdir(parents=True, exist_ok=True)
import urllib.request
resnet = fp / 'resnet18-5c106cde.pth'
if not resnet.exists() or resnet.stat().st_size < 1_000_000:
    urllib.request.urlretrieve(
        'https://download.pytorch.org/models/resnet18-5c106cde.pth',
        resnet,
    )
print('  resnet18', resnet.stat().st_size)

# face parsing 79999_iter.pth — try HF mirrors
print('Trying face-parse 79999_iter.pth mirrors ...')
iter_path = fp / '79999_iter.pth'
if not iter_path.exists() or iter_path.stat().st_size < 1_000_000:
    mirrors = [
        'https://huggingface.co/ManyOtherFunctions/face-parse-bisent/resolve/main/79999_iter.pth',
        'https://huggingface.co/cleardusk/Live3D-Assets/resolve/main/79999_iter.pth',
    ]
    for url in mirrors:
        try:
            print('  try', url)
            urllib.request.urlretrieve(url, iter_path)
            if iter_path.stat().st_size > 1_000_000:
                print('  ok', iter_path.stat().st_size)
                break
        except Exception as e:
            print('  fail', e)
if not iter_path.exists() or iter_path.stat().st_size < 1_000_000:
    print('WARN: 79999_iter.pth missing — MuseTalk face parsing may need manual download.')

print('MuseTalk models tree:')
for p in sorted(models_dir.rglob('*')):
    if p.is_file() and p.stat().st_size > 1000:
        print(f'  {p.relative_to(models_dir)}  {p.stat().st_size/1e6:.1f} MB')
"@

Write-Host "============================================"
Write-Host " 5) Python deps (shared + MuseTalk MMLab)"
Write-Host "============================================"
# pip writes dependency warnings to stderr; do not abort the whole install
$prevEap = $ErrorActionPreference
$ErrorActionPreference = "Continue"
& $Pip install -q omegaconf einops diffusers accelerate "opencv-python-headless>=4.8" imageio imageio-ffmpeg scikit-image librosa soundfile ffmpeg-python
# LatentSync: decord has no reliable Win wheel for Py3.11 — use eva-decord (same import path)
& $Pip install -q "eva-decord==0.6.1" DeepCache kornia lpips scenedetect python_speech_features
try {
  & $Pip install -q "mediapipe>=0.10.9" "insightface==0.7.3"
} catch {
  Write-Host "WARN: mediapipe/insightface optional install issue: $_"
}
& $Pip install -q "numpy==1.26.4" "setuptools==70.0.0"
# Keep transformers-compatible hub + numpy for the rest of the studio
& $Pip install -q "setuptools==70.0.0" "numpy>=1.26,<2.0" "huggingface_hub>=0.34,<1.0" "rich>=13.8"
# MuseTalk MMLab stack — official mmcv CUDA wheels are Linux-only;
# on Windows use mmcv-lite (2.x API) which is enough for DWPose/mmpose imports.
& $Pip install -q --no-cache-dir -U openmim
& $Pip install -q "mmengine" "mmcv-lite==2.1.0" "mmdet==3.2.0" "diffusers==0.30.2"
& $Pip install -q --no-build-isolation chumpy
& $Pip install -q "mmpose==1.3.1"
# Rebuild COCO bindings against the pinned numpy (avoid dtype ABI mismatch)
& $Pip install -q --force-reinstall --no-cache-dir "numpy==1.26.4" xtcocotools pycocotools
& $Pip install -q "face-alignment" "gfpgan"
# Patch mmpose so EDPoseHead (needs mmcv._ext) does not break MuseTalk DWPose imports on Windows
$HeadsInit = Join-Path $Root "backend\.venv\Lib\site-packages\mmpose\models\heads\__init__.py"
if (Test-Path $HeadsInit) {
  $txt = Get-Content -Raw $HeadsInit
  if ($txt -notmatch "skip EDPose when ops are unavailable") {
    $txt = $txt -replace "from \.transformer_heads import EDPoseHead", @"
# EDPoseHead needs full mmcv CUDA ops (mmcv._ext). On Windows we ship mmcv-lite
# for MuseTalk/DWPose (RTMCCHead); skip EDPose when ops are unavailable.
try:
    from .transformer_heads import EDPoseHead
except Exception:  # noqa: BLE001
    EDPoseHead = None  # type: ignore
"@
    Set-Content -Path $HeadsInit -Value $txt -Encoding UTF8
    Write-Host "  Patched mmpose heads __init__ for mmcv-lite"
  }
}
$ErrorActionPreference = $prevEap

Write-Host "============================================"
Write-Host " 6) Readiness check"
Write-Host "============================================"
& $Py -c @"
from pathlib import Path
root = Path(r'$Models')
checks = {
  'latentsync_repo': root/'latentsync'/'repo'/'scripts'/'inference.py',
  'latentsync_1.5_unet': None,
  'latentsync_1.6_unet': None,
  'latentsync_whisper': None,
  'musetalk_repo': root/'musetalk'/'repo'/'scripts'/'inference.py',
  'musetalk_v15_unet': root/'musetalk'/'repo'/'models'/'musetalkV15'/'unet.pth',
  'musetalk_vae': root/'musetalk'/'repo'/'models'/'sd-vae'/'config.json',
  'musetalk_whisper': root/'musetalk'/'repo'/'models'/'whisper'/'config.json',
}
# find unets
ls = root/'latentsync'/'checkpoints'
hits15 = list(ls.rglob('latentsync_unet.pt'))
# Prefer v1.5 folder
u15 = [p for p in hits15 if 'v1.5' in str(p).replace('\\\\','/')] or hits15
u16 = [p for p in hits15 if 'v1.6' in str(p).replace('\\\\','/')]
w = list(ls.rglob('tiny.pt'))
print('LatentSync 1.5 unet:', u15[0] if u15 else 'MISSING', (u15[0].stat().st_size/1e9 if u15 else 0))
print('LatentSync 1.6 unet:', u16[0] if u16 else 'MISSING', (u16[0].stat().st_size/1e9 if u16 else 0))
print('LatentSync whisper:', w[0] if w else 'MISSING')
for k,p in checks.items():
  if p is None: continue
  print(k, 'OK' if p.exists() else 'MISSING', p)
"@

Write-Host ""
Write-Host "Install finished. Restart backend, then pick LatentSync 1.5 / 1.6 / MuseTalk in Studio."
