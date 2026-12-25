# Lumen Dub — On-Device AI Video Dubbing & Lip-Sync Studio

Lumen Dub is a full-stack, local-first web application for end-to-end AI video dubbing with synchronized lip movement. Upload a talking-head video, automatically transcribe and translate it, review or edit the timestamped transcript before synthesis, clone the speaker's voice, align dubbed audio to the original timeline, run neural lip-sync, and export a validated MP4 — with per-user account isolation so each user only sees and manages their own projects.

> **Current language support (Beta):** Hindi ↔ English, with the pipeline and model registry structured to support additional languages.

---

## Key Features

- **End-to-End Dubbing Pipeline:** Media validation, audio extraction, ASR transcription, neural translation, voice-cloned TTS, timeline audio alignment, neural lip-sync, and MP4 muxing/validation.
- **Human-in-the-Loop Transcript Review:** Pauses after translation (`waiting_for_review`) so users can inspect and edit source/target segments before spending GPU time on TTS and lip-sync.
- **Multi-Model Registry & Fallbacks:** Pluggable adapters for ASR (`faster-whisper`), translation (`Gemini API` / `NLLB-200`), voice-cloned TTS (`VoxCPM2`, `Qwen3-TTS`), and lip-sync (`LatentSync 1.5/1.6`, `MuseTalk 1.5`, `VideoReTalking`, `Wav2Lip GAN`, or audio-replace only).
- **Real-Time Job Streaming & Checkpointing:** Server-Sent Events (SSE) stream stage progress to the UI, and failed jobs can resume from the last completed checkpoint.
- **Per-User Accounts & Isolation:** Built-in sign-up/sign-in with `scrypt` password hashing, HTTP-only session cookies, and strict ownership checks so users only see their own jobs and media.
- **VRAM-Aware Execution:** Models are loaded sequentially and explicitly unloaded between stages to fit comfortably on a single consumer/workstation GPU (6–16 GB VRAM).

---

## Architecture Overview

```
┌──────────────────────────────┐        Same-origin /api/*        ┌──────────────────────────────┐
│   Next.js 14 (App Router)    │ ───────────────────────────────► │      FastAPI Backend         │
│   React 18 · Tailwind CSS    │ ◄─────── SSE / JSON / MP4 ────── │   SQLAlchemy · SQLite DB     │
└──────────────────────────────┘                                  └──────────────┬───────────────┘
                                                                                 │
                                                                    ┌────────────▼───────────────┐
                                                                    │  Local Sequential Worker   │
                                                                    │  (1 active GPU job, VRAM   │
                                                                    │   offload between stages)  │
                                                                    └────────────┬───────────────┘
                                                                                 │
            ┌────────────────────────────────────────────────────────────────────┼────────────────────────────┐
            ▼                                  ▼                                 ▼                            ▼
  ┌──────────────────┐              ┌────────────────────┐            ┌────────────────────┐       ┌────────────────────┐
  │ ASR              │              │ Translation        │            │ Voice-Cloned TTS   │       │ Lip-Sync & Render  │
  │ faster-whisper   │ ───────────► │ Gemini API / NLLB  │ ──(Pause)─►│ VoxCPM2 / Qwen3    │ ────► │ LatentSync /       │
  │ large-v3-turbo   │              │ (segment-aligned)  │   Review   │ + timeline align   │       │ MuseTalk / FFmpeg  │
  └──────────────────┘              └────────────────────┘            └────────────────────┘       └────────────────────┘
```

### Pipeline Stages

```
queued → validating → extracting_audio → transcribing → translating
  → waiting_for_review → generating_audio → aligning_audio
  → lip_syncing → rendering → validating_output → completed
```

Each stage persists its artifacts inside `storage/jobs/<job_id>/` so interrupted or failed runs can be resumed from the last valid checkpoint without redoing earlier stages.

---

## Tech Stack

| Layer | Technologies |
|-------|--------------|
| **Frontend** | Next.js 14 (App Router), React 18, TypeScript, Tailwind CSS, Lucide Icons |
| **Backend API** | FastAPI, Uvicorn, Pydantic v2, SSE (`sse-starlette`), SQLAlchemy 2.0, SQLite |
| **ML & Media** | PyTorch (CUDA), `faster-whisper`, `google-genai`, `voxcpm`, `qwen-tts`, `diffusers`, `transformers`, OpenCV, `librosa`, `soundfile`, FFmpeg / FFprobe |
| **Auth & Security** | Python stdlib `hashlib.scrypt`, SHA-256 hashed session tokens, `HttpOnly` / `SameSite=Lax` cookies, path-traversal guards |

---

## Model Stack (`models/registry.json`)

| Stage | Primary Model | Alternatives / Fallbacks | Notes |
|-------|---------------|--------------------------|-------|
| **ASR** | `faster-whisper-large-v3-turbo` | `faster-whisper-small` | Segment timestamps + language detection |
| **Translation** | Google Gemini API | `NLLB-200 Distilled 600M` (offline) | Preserves ASR segment count & timing |
| **TTS (Voice Clone)** | `VoxCPM2 (2B)` | `VoxCPM1.5`, `Qwen3-TTS 0.6B / 1.7B` | Clones speaker timbre from source audio |
| **Lip-Sync** | `LatentSync 1.5 / 1.6` | `MuseTalk 1.5`, `VideoReTalking`, `Wav2Lip GAN`, Audio-replace only | Offloads TTS VRAM before running |

### GPU Memory Policy

To avoid out-of-memory errors on 6–16 GB GPUs:
1. Only one heavy pipeline job runs at a time (`local_worker.py`).
2. Each stage explicitly releases model weights and calls `torch.cuda.empty_cache()` via `backend/app/models/vram.py` before the next stage loads.
3. Heavy lip-sync models that have conflicting dependencies run in isolated subprocesses.

---

## Authentication & Account Isolation

- **Passwords:** Salted `hashlib.scrypt` (`n=2^14, r=8, p=1`), verified with `hmac.compare_digest`.
- **Sessions:** Cryptographically random tokens (`secrets.token_urlsafe(32)`) stored in SQLite (`sessions` table) as SHA-256 hashes only, delivered via an `HttpOnly`, `SameSite=Lax` cookie (`lumen_session`, 30-day expiry).
- **Ownership Enforcement:**
  - Every job stores `user_id` (`jobs.user_id`).
  - `GET /api/jobs` filters strictly by the authenticated user.
  - Accessing or mutating another user's job returns `404 Not Found` (preventing job ID enumeration).
  - Protected frontend routes (`/studio`, `/jobs`, `/settings`) redirect signed-out visitors to `/signin?next=...` with open-redirect protection.
- **Public Showcase Demo:** A configurable `PINNED_JOB_IDS` entry remains publicly viewable in read-only mode (`is_owner: false`) and cannot be edited or deleted.

---

## Repository Structure

```
ai-dubbing-studio/
├── backend/
│   ├── app/
│   │   ├── api/
│   │   │   ├── auth_routes.py      # /api/auth/{signup,signin,signout,me}
│   │   │   ├── deps.py             # Session cookie & auth dependencies
│   │   │   └── routes.py           # Job lifecycle, SSE events, media streaming, system info
│   │   ├── core/
│   │   │   ├── config.py           # Pydantic settings loaded from .env
│   │   │   ├── logging.py          # Structured logging setup
│   │   │   └── system_info.py      # GPU / CUDA / FFmpeg capability detection
│   │   ├── db/
│   │   │   ├── models.py           # SQLAlchemy ORM: UserRecord, SessionRecord, JobRecord
│   │   │   └── session.py          # SQLite engine, session factory, startup migrations
│   │   ├── models/
│   │   │   ├── asr.py              # faster-whisper adapter
│   │   │   ├── gemini_translate.py # Gemini segment-aligned translation
│   │   │   ├── translation.py      # Translation router + NLLB fallback
│   │   │   ├── voxcpm_tts.py       # VoxCPM2 / 1.5 voice-cloning adapter
│   │   │   ├── qwen_tts.py         # Qwen3-TTS adapter (+ Hindi LoRA support)
│   │   │   ├── tts.py              # TTS router & audio alignment
│   │   │   ├── lipsync.py          # LatentSync / MuseTalk / VideoReTalking / Wav2Lip adapters
│   │   │   └── vram.py             # CUDA memory cleanup utilities
│   │   ├── schemas/
│   │   │   └── jobs.py             # Pydantic request/response models
│   │   ├── services/
│   │   │   ├── auth.py             # Password hashing, user creation, session management
│   │   │   ├── job_store.py        # DB CRUD for jobs & response serialization
│   │   │   └── pipeline.py         # Multi-stage dubbing orchestrator + checkpoint resume
│   │   ├── utils/
│   │   │   ├── media.py            # Safe FFmpeg/FFprobe wrappers (argv-only, no shell)
│   │   │   └── paths.py            # Workspace & path-traversal guards
│   │   ├── workers/
│   │   │   └── local_worker.py     # Background job queue & SSE event broadcaster
│   │   └── main.py                 # FastAPI app entrypoint & startup hooks
│   ├── tests/                      # Pytest unit tests (health, upload/job flows)
│   ├── requirements.txt
│   └── run_server.py
├── frontend/
│   ├── app/
│   │   ├── layout.tsx              # Root layout + AuthProvider + SiteHeader
│   │   ├── page.tsx                # Landing page & showcase demo CTA
│   │   ├── signin/page.tsx         # Sign-in page
│   │   ├── signup/page.tsx         # Sign-up page
│   │   ├── studio/                 # Upload & dubbing configuration workspace (auth-gated)
│   │   ├── jobs/                   # User's job history & active runs (auth-gated)
│   │   │   └── [id]/page.tsx       # Live progress, transcript editor, side-by-side result player
│   │   └── settings/               # System capabilities & model diagnostics (auth-gated)
│   ├── components/
│   │   ├── AuthProvider.tsx        # Client auth context & session hydration
│   │   ├── AuthForm.tsx            # Shared sign-in / sign-up form
│   │   ├── RequireAuth.tsx         # Client route guard
│   │   ├── SiteHeader.tsx          # Navigation, user indicator, theme toggle
│   │   └── FunFactBox.tsx          # Engaging progress card during long GPU runs
│   ├── lib/
│   │   ├── api.ts                  # Typed API client (credentials: include)
│   │   └── labels.ts               # Human-readable language & stage labels
│   └── types/
│       └── job.ts                  # Shared TypeScript interfaces
├── models/
│   └── registry.json               # Model metadata, VRAM budgets, licences (weights gitignored)
├── scripts/                        # PowerShell setup, startup, diagnostics & tunnel scripts
├── docs/                           # Environment & model notes
├── .env.example                    # Template environment variables
├── docker-compose.yml
└── README.md
```

---

## API Endpoints

### Authentication
| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/auth/signup` | Create account and set session cookie |
| `POST` | `/api/auth/signin` | Verify credentials and set session cookie |
| `POST` | `/api/auth/signout` | Revoke session and clear cookie |
| `GET` | `/api/auth/me` | Return the currently authenticated user |

### Jobs & Pipeline
| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/api/jobs` | List the authenticated user's active & historical jobs |
| `POST` | `/api/jobs` | Upload a video and start a new dubbing job |
| `GET` | `/api/jobs/{id}` | Fetch job metadata, stage status, and transcript |
| `GET` | `/api/jobs/{id}/events` | Server-Sent Events stream for real-time progress |
| `PUT` | `/api/jobs/{id}/transcript` | Save edited transcript segments during review |
| `POST` | `/api/jobs/{id}/continue` | Resume pipeline after transcript review |
| `POST` | `/api/jobs/{id}/resume` | Resume a failed job from its last checkpoint |
| `POST` | `/api/jobs/{id}/cancel` | Cancel an active job |
| `GET` | `/api/jobs/{id}/result` | Stream/download the final dubbed MP4 |
| `GET` | `/api/jobs/{id}/original` | Stream the original uploaded video |
| `DELETE` | `/api/jobs/{id}` | Delete an owned job and its workspace files |

### System
| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/api/health` | Health check |
| `GET` | `/api/system/capabilities` | Detected GPU, VRAM, CUDA, and FFmpeg status |
| `GET` | `/api/models` | Registered models and install status |

---

## Getting Started (Local Setup)

### Prerequisites
- **NVIDIA GPU** with CUDA support (6–16 GB VRAM recommended)
- **Python 3.11+**
- **Node.js 20+**
- **FFmpeg & FFprobe** on `PATH`

### 1. Configure Environment
Copy `.env.example` to `.env` and fill in your settings:

```env
ASR_MODEL=faster-whisper-large-v3-turbo
TRANSLATION_MODEL=gemini
GEMINI_API_KEY=your_gemini_api_key
TTS_MODEL=voxcpm-2b
```

> Never commit `.env` — it is excluded via `.gitignore`.

### 2. Install & Run (Windows PowerShell)

```powershell
cd ai-dubbing-studio

# Create Python venv, install PyTorch CUDA + backend dependencies
.\scripts\setup_backend.ps1

# Optional: install lip-sync / TTS weights
.\scripts\setup_voxcpm.ps1
.\scripts\setup_lipsync_models.ps1

# Terminal 1 — Start FastAPI backend (http://127.0.0.1:8000)
.\scripts\start_backend.ps1

# Terminal 2 — Start Next.js frontend (http://localhost:3000)
.\scripts\start_frontend.ps1
```

Open `http://localhost:3000` (interactive API docs at `http://127.0.0.1:8000/docs`).

### 3. Run Tests

```powershell
cd backend
.\.venv\Scripts\Activate.ps1
$env:PYTHONPATH = (Get-Location).Path
pytest -q
```

---

## Security & Privacy Practices

- **No secrets or large artifacts in Git:** `.env`, `.env.local`, `node_modules/`, `.venv/`, SQLite databases (`*.db`), uploaded media, and model checkpoints are all excluded in `.gitignore`.
- **Safe media processing:** All FFmpeg/FFprobe calls use explicit argument arrays without shell interpolation.
- **Path traversal protection:** Every file read/delete is validated against the job workspace root via `ensure_within()`.
- **Voice-cloning consent:** Studio requires explicit user confirmation before cloning a speaker's voice.

---

## Licence

Application source code is provided for this project. Third-party model weights retain their respective licences — see `models/registry.json` before commercial deployment.
