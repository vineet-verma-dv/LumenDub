"""Apply Windows + --up_face_res patches to a cloned OpenTalker/video-retalking tree."""

from __future__ import annotations

import re
import sys
from pathlib import Path


def _patch_inference_utils(path: Path) -> None:
    text = path.read_text(encoding="utf-8", errors="replace")
    if "--up_face_res" in text:
        print("inference_utils: --up_face_res already present")
    else:
        needle = "parser.add_argument('--up_face', default='original')"
        insert = (
            "parser.add_argument('--up_face', default='original')\n"
            "    parser.add_argument(\n"
            "        '--up_face_res',\n"
            "        action='store_true',\n"
            "        help='Enable higher-res face restoration path for 1080p quality',\n"
            "    )"
        )
        if needle not in text:
            # double-quote variant
            needle = 'parser.add_argument("--up_face", default="original")'
            insert = (
                'parser.add_argument("--up_face", default="original")\n'
                "    parser.add_argument(\n"
                '        "--up_face_res",\n'
                '        action="store_true",\n'
                '        help="Enable higher-res face restoration path for 1080p quality",\n'
                "    )"
            )
        if needle not in text:
            raise RuntimeError(f"Could not find --up_face argparse in {path}")
        text = text.replace(needle, insert, 1)
        print("inference_utils: added --up_face_res")

    # PyTorch 2.6+: default weights_only=True breaks legacy ckpts
    if "weights_only=False" not in text:
        text = text.replace(
            "checkpoint = torch.load(checkpoint_path)",
            'checkpoint = torch.load(checkpoint_path, map_location="cuda", weights_only=False)',
        )
        text = re.sub(
            r"checkpoint = torch\.load\(\s*checkpoint_path,\s*\n\s*map_location=lambda storage, loc: storage\)",
            "checkpoint = torch.load(\n"
            "            checkpoint_path,\n"
            "            map_location=lambda storage, loc: storage,\n"
            "            weights_only=False)",
            text,
            count=1,
        )
        text = text.replace(
            "checkpoint = torch.load(ckpt_path, map_location=device)",
            "checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)",
        )
        print("inference_utils: torch.load weights_only=False")

    # Fix upstream typo: README says angry, dict key was props
    text = text.replace("'props':", "'angry':")
    path.write_text(text, encoding="utf-8")


def _patch_inference_py(path: Path) -> None:
    text = path.read_text(encoding="utf-8", errors="replace")

    # --up_face_res: keep GPEN face enhance on (already default) and raise Laplacian blend to 1024
    # for sharper 1080p composites. Do NOT force use_sr=True — RealESRGAN weights are not in the release.
    if "blend_size = 1024 if getattr(args, 'up_face_res'" not in text:
        marker = "enhancer = FaceEnhancement("
        if marker in text and "blend_size" not in text:
            text = text.replace(
                marker,
                "blend_size = 1024 if getattr(args, 'up_face_res', False) else 512\n"
                "    enhancer = FaceEnhancement(",
                1,
            )
            print("inference.py: wired --up_face_res -> blend_size")

    if "blend_size" in text and "cv2.resize(x, (512, 512))" in text:
        text = text.replace(
            "restored_img, ff, full_mask = [cv2.resize(x, (512, 512)) for x in (restored_img, ff, np.float32(mouse_mask))]",
            "restored_img, ff, full_mask = [cv2.resize(x, (blend_size, blend_size)) for x in (restored_img, ff, np.float32(mouse_mask))]",
        )
        print("inference.py: blend_size for laplacian")

    # Windows-safe basename / extension checks
    if "os.path.basename(args.face)" not in text:
        text = text.replace(
            "base_name = args.face.split('/')[-1]",
            "base_name = os.path.basename(args.face.replace('\\\\', '/'))",
        )
        text = text.replace(
            "if os.path.isfile(args.face) and args.face.split('.')[1] in ['jpg', 'png', 'jpeg']:",
            "if os.path.isfile(args.face) and os.path.splitext(args.face)[1].lower().lstrip('.') in ['jpg', 'png', 'jpeg']:",
        )
        text = text.replace(
            "elif args.face.split('.')[1] in ['jpg', 'png', 'jpeg']:",
            "elif os.path.splitext(args.face)[1].lower().lstrip('.') in ['jpg', 'png', 'jpeg']:",
        )
        print("inference.py: Windows path basename/ext fixes")

    # ffmpeg on Windows needs shell=True when command is a string
    text = text.replace(
        "subprocess.call(command, shell=platform.system() != 'Windows')",
        "subprocess.call(command, shell=True)",
    )

    path.write_text(text, encoding="utf-8")


def _patch_numpy_align_img(root: Path) -> None:
    """Fix NumPy>=1.24 inhomogeneous array error in face3d align_img / POS."""
    path = root / "third_part" / "face3d" / "util" / "preprocess.py"
    if not path.exists():
        print("skip missing", path)
        return
    text = path.read_text(encoding="utf-8", errors="replace")
    if "Force plain floats" in text or "np.asarray(s).reshape(-1)[0]" in text:
        print("preprocess.py: numpy align already patched")
        return
    old_pos = (
        "    k, _, _, _ = np.linalg.lstsq(A, b)\n"
        "\n"
        "    R1 = k[0:3]\n"
        "    R2 = k[4:7]\n"
        "    sTx = k[3]\n"
        "    sTy = k[7]\n"
        "    s = (np.linalg.norm(R1) + np.linalg.norm(R2))/2\n"
        "    t = np.stack([sTx, sTy], axis=0)\n"
        "\n"
        "    return t, s"
    )
    new_pos = (
        "    k, _, _, _ = np.linalg.lstsq(A, b, rcond=None)\n"
        "    k = np.asarray(k).reshape(-1)\n"
        "\n"
        "    R1 = k[0:3]\n"
        "    R2 = k[4:7]\n"
        "    sTx = float(k[3])\n"
        "    sTy = float(k[7])\n"
        "    s = float((np.linalg.norm(R1) + np.linalg.norm(R2)) / 2)\n"
        "    t = np.array([sTx, sTy], dtype=np.float64)\n"
        "\n"
        "    return t, s"
    )
    if old_pos in text:
        text = text.replace(old_pos, new_pos, 1)
        print("preprocess.py: patched POS for NumPy 1.24+")
    old_tp = "    trans_params = np.array([w0, h0, s, t[0], t[1]])"
    new_tp = (
        "    trans_params = np.array(\n"
        "        [\n"
        "            float(w0),\n"
        "            float(h0),\n"
        "            float(np.asarray(s).reshape(-1)[0]),\n"
        "            float(np.asarray(t[0]).reshape(-1)[0]),\n"
        "            float(np.asarray(t[1]).reshape(-1)[0]),\n"
        "        ],\n"
        "        dtype=np.float64,\n"
        "    )"
    )
    if old_tp in text:
        text = text.replace(old_tp, new_tp, 1)
        print("preprocess.py: patched align_img trans_params")
    path.write_text(text, encoding="utf-8")


def _patch_face_alignment_api(root: Path) -> None:
    """face_alignment>=1.4: LandmarksType._2D renamed to TWO_D."""
    targets = [
        root / "third_part" / "face3d" / "extract_kp_videos.py",
        root / "utils" / "alignment_stit.py",
    ]
    for path in targets:
        if not path.exists():
            print("skip missing", path)
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        if "TWO_D" in text and "LandmarksType._2D" not in text:
            print("already face_alignment-compat:", path.name)
            continue
        # extract_kp_videos KeypointExtractor init
        old_kp = (
            "class KeypointExtractor():\n"
            "    def __init__(self):\n"
            "        device = 'cuda' if torch.cuda.is_available() else 'cpu'\n"
            "        self.detector = face_alignment.FaceAlignment(face_alignment.LandmarksType._2D, device=device)"
        )
        new_kp = (
            "def _landmarks_type_2d():\n"
            '    """face_alignment>=1.4 renamed LandmarksType._2D -> TWO_D."""\n'
            "    lt = face_alignment.LandmarksType\n"
            '    return getattr(lt, "TWO_D", None) or getattr(lt, "_2D")\n'
            "\n"
            "\n"
            "class KeypointExtractor():\n"
            "    def __init__(self):\n"
            "        device = 'cuda:0' if torch.cuda.is_available() else 'cpu'\n"
            "        print(f'[Info] KeypointExtractor device={device} cuda={torch.cuda.is_available()}', flush=True)\n"
            "        fa_kwargs = dict(\n"
            "            device=device,\n"
            "            dtype=torch.float16 if device.startswith(\"cuda\") else torch.float32,\n"
            "        )\n"
            "        try:\n"
            "            self.detector = face_alignment.FaceAlignment(\n"
            "                _landmarks_type_2d(), compile=False, **fa_kwargs\n"
            "            )\n"
            "        except TypeError:\n"
            "            self.detector = face_alignment.FaceAlignment(_landmarks_type_2d(), **fa_kwargs)"
        )
        if old_kp in text:
            text = text.replace(old_kp, new_kp, 1)
            print("patched KeypointExtractor:", path.name)
        old_fa = (
            "device = 'cuda' if torch.cuda.is_available() else 'cpu'\n"
            "            fa = face_alignment.FaceAlignment(face_alignment.LandmarksType._2D, flip_input=True, device=device)"
        )
        new_fa = (
            "device = 'cuda:0' if torch.cuda.is_available() else 'cpu'\n"
            '            lt = getattr(face_alignment.LandmarksType, "TWO_D", None) or getattr(\n'
            "                face_alignment.LandmarksType, \"_2D\"\n"
            "            )\n"
            "            try:\n"
            "                fa = face_alignment.FaceAlignment(\n"
            "                    lt, flip_input=True, device=device, compile=False\n"
            "                )\n"
            "            except TypeError:\n"
            "                fa = face_alignment.FaceAlignment(lt, flip_input=True, device=device)"
        )
        if old_fa in text:
            text = text.replace(old_fa, new_fa, 1)
            print("patched crop_faces fa:", path.name)
        # Fallback: any remaining _2D on pip face_alignment
        if "face_alignment.LandmarksType._2D" in text:
            text = text.replace(
                "face_alignment.LandmarksType._2D",
                'getattr(face_alignment.LandmarksType, "TWO_D", None) or face_alignment.LandmarksType._2D',
            )
            print("patched remaining LandmarksType._2D:", path.name)
        path.write_text(text, encoding="utf-8")


def _patch_librosa_audio(root: Path) -> None:
    """librosa>=0.10: filters.mel() is keyword-only."""
    path = root / "utils" / "audio.py"
    if not path.exists():
        return
    text = path.read_text(encoding="utf-8", errors="replace")
    if "sr=hp.sample_rate" in text:
        print("audio.py: librosa mel already patched")
        return
    old = (
        "    return librosa.filters.mel(hp.sample_rate, hp.n_fft, n_mels=hp.num_mels,\n"
        "                               fmin=hp.fmin, fmax=hp.fmax)"
    )
    new = (
        "    return librosa.filters.mel(\n"
        "        sr=hp.sample_rate,\n"
        "        n_fft=hp.n_fft,\n"
        "        n_mels=hp.num_mels,\n"
        "        fmin=hp.fmin,\n"
        "        fmax=hp.fmax,\n"
        "    )"
    )
    if old not in text:
        print("audio.py: mel pattern missing")
        return
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    print("audio.py: patched librosa.filters.mel kwargs")


def _patch_torch_load_compat(root: Path) -> None:
    """Ensure inference.py monkeypatches torch.load for PyTorch 2.6+."""
    path = root / "inference.py"
    text = path.read_text(encoding="utf-8", errors="replace")
    if "_torch_load_compat" in text:
        print("inference.py: torch.load compat already present")
        return
    needle = "from scipy.io import loadmat\n"
    insert = (
        "from scipy.io import loadmat\n"
        "\n"
        "# PyTorch 2.6+: default weights_only=True breaks every legacy VR checkpoint.\n"
        "_orig_torch_load = torch.load\n"
        "\n"
        "\n"
        "def _torch_load_compat(*args, **kwargs):\n"
        '    kwargs.setdefault("weights_only", False)\n'
        "    return _orig_torch_load(*args, **kwargs)\n"
        "\n"
        "\n"
        "torch.load = _torch_load_compat  # type: ignore[assignment]\n"
    )
    if needle not in text:
        print("inference.py: could not insert torch.load compat")
        return
    path.write_text(text.replace(needle, insert, 1), encoding="utf-8")
    print("inference.py: added torch.load weights_only compat")


def _patch_models_torch_load(root: Path) -> None:
    path = root / "models" / "__init__.py"
    if not path.exists():
        return
    text = path.read_text(encoding="utf-8", errors="replace")
    if "weights_only=False" in text:
        print("models/__init__.py: weights_only already set")
        return
    text = text.replace(
        "checkpoint = torch.load(checkpoint_path, map_location=map_location)",
        "checkpoint = torch.load(\n"
        "        checkpoint_path, map_location=map_location, weights_only=False\n"
        "    )",
    )
    text = text.replace(
        "checkpoint =  torch.load(args.DNet_path, map_location=lambda storage, loc: storage)",
        "checkpoint = torch.load(\n"
        "        args.DNet_path,\n"
        "        map_location=lambda storage, loc: storage,\n"
        "        weights_only=False,\n"
        "    )",
    )
    path.write_text(text, encoding="utf-8")
    print("models/__init__.py: patched torch.load")


def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: apply_video_retalking_patches.py <repo_root>")
        return 2
    root = Path(sys.argv[1])
    utils = root / "utils" / "inference_utils.py"
    inference = root / "inference.py"
    if not utils.exists() or not inference.exists():
        raise SystemExit(f"Not a video-retalking repo: {root}")
    _patch_inference_utils(utils)
    _patch_inference_py(inference)
    _patch_numpy_align_img(root)
    _patch_face_alignment_api(root)
    _patch_librosa_audio(root)
    _patch_torch_load_compat(root)
    _patch_models_torch_load(root)
    print("VideoReTalking patches applied.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
