"""Generate Lumen Dub project brief PDF (purpose / scope / tech / models / future)."""

from __future__ import annotations

from datetime import date
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    ListFlowable,
    ListItem,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "Lumen_Dub_Project_Brief.pdf"


def styles():
    base = getSampleStyleSheet()
    return {
        "cover_brand": ParagraphStyle(
            "cover_brand",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=28,
            leading=34,
            textColor=colors.HexColor("#1a1a1a"),
            alignment=TA_CENTER,
            spaceAfter=8,
        ),
        "cover_sub": ParagraphStyle(
            "cover_sub",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=12,
            leading=16,
            textColor=colors.HexColor("#444444"),
            alignment=TA_CENTER,
            spaceAfter=6,
        ),
        "h1": ParagraphStyle(
            "h1",
            parent=base["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=16,
            leading=20,
            textColor=colors.HexColor("#1a1a1a"),
            spaceBefore=14,
            spaceAfter=8,
            borderPadding=3,
        ),
        "h2": ParagraphStyle(
            "h2",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=12,
            leading=15,
            textColor=colors.HexColor("#2c2c2c"),
            spaceBefore=10,
            spaceAfter=5,
        ),
        "body": ParagraphStyle(
            "body",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=10,
            leading=14,
            alignment=TA_JUSTIFY,
            textColor=colors.HexColor("#222222"),
            spaceAfter=6,
        ),
        "bullet": ParagraphStyle(
            "bullet",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=10,
            leading=13,
            textColor=colors.HexColor("#222222"),
        ),
        "meta": ParagraphStyle(
            "meta",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=9,
            leading=12,
            textColor=colors.HexColor("#666666"),
            alignment=TA_CENTER,
        ),
        "footer": ParagraphStyle(
            "footer",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=8,
            textColor=colors.HexColor("#888888"),
            alignment=TA_CENTER,
        ),
        "cell": ParagraphStyle(
            "cell",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=8.5,
            leading=11,
            textColor=colors.HexColor("#222222"),
        ),
        "cell_h": ParagraphStyle(
            "cell_h",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=8.5,
            leading=11,
            textColor=colors.HexColor("#111111"),
        ),
    }


def bullets(items, st):
    return ListFlowable(
        [ListItem(Paragraph(i, st["bullet"]), leftIndent=8, value="bullet") for i in items],
        bulletType="bullet",
        start="circle",
        leftIndent=12,
        bulletFontName="Helvetica",
        bulletFontSize=8,
    )


def table(headers, rows, st, col_widths=None):
    data = [[Paragraph(h, st["cell_h"]) for h in headers]]
    for row in rows:
        data.append([Paragraph(str(c), st["cell"]) for c in row])
    t = Table(data, colWidths=col_widths, hAlign="LEFT", repeatRows=1)
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8e4dc")),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cccccc")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#faf9f7")]),
            ]
        )
    )
    return t


def add_page_number(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#888888"))
    canvas.drawCentredString(
        A4[0] / 2,
        12 * mm,
        f"Lumen Dub — Project Brief  |  Page {doc.page}",
    )
    canvas.restoreState()


def build():
    st = styles()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(OUT),
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=16 * mm,
        bottomMargin=18 * mm,
        title="Lumen Dub — Project Brief",
        author="AI Dubbing Studio / Major Project",
    )
    story = []
    w = A4[0] - 36 * mm

    # Cover
    story.append(Spacer(1, 40 * mm))
    story.append(Paragraph("LUMEN DUB", st["cover_brand"]))
    story.append(Paragraph("AI Video Dubbing &amp; Lip-Sync Studio", st["cover_sub"]))
    story.append(Spacer(1, 8 * mm))
    story.append(
        Paragraph(
            "Project Brief: Purpose, Scope, Aims, Technology, Models &amp; Future Work",
            st["cover_sub"],
        )
    )
    story.append(Spacer(1, 16 * mm))
    story.append(Paragraph(f"Document date: {date.today().isoformat()}", st["meta"]))
    story.append(Paragraph("Target platform: Local GPU workstation (NVIDIA RTX A4000, 16 GB)", st["meta"]))
    story.append(Paragraph("Stack: Next.js frontend · FastAPI backend · PyTorch CUDA", st["meta"]))
    story.append(PageBreak())

    # 1 Purpose
    story.append(Paragraph("1. Purpose", st["h1"]))
    story.append(
        Paragraph(
            "Lumen Dub is a local-first web application that converts talking-head videos from "
            "one spoken language into another while keeping the speaker visually aligned with the "
            "new soundtrack. The primary language pair for this major project is "
            "<b>Hindi → English</b>, with an architecture that can extend to other pairs.",
            st["body"],
        )
    )
    story.append(
        Paragraph(
            "Unlike cloud-only dubbing services, Lumen Dub keeps media on the operator’s machine "
            "for ASR, TTS, and lip-sync. Translation may use a cloud LLM (Gemini) when configured, "
            "with an offline fallback path. The product goal is a practical studio workflow: upload, "
            "review text, generate speech, sync mouths, and export a validated MP4.",
            st["body"],
        )
    )

    # 2 Aim
    story.append(Paragraph("2. Aim &amp; Objectives", st["h1"]))
    story.append(Paragraph("Primary aim", st["h2"]))
    story.append(
        Paragraph(
            "Design and implement an end-to-end AI dubbing pipeline that produces intelligible "
            "English speech from Hindi source video and optional lip-synchronised output, "
            "constrained to a single 16 GB GPU workstation.",
            st["body"],
        )
    )
    story.append(Paragraph("Specific objectives", st["h2"]))
    story.append(
        bullets(
            [
                "Build a staged pipeline: validate → extract audio → ASR → translate → human review → TTS → timeline align → lip-sync → render → validate.",
                "Provide a Studio UI for upload, model selection, transcript editing, job progress, resume-from-checkpoint, and result download.",
                "Manage VRAM by loading one heavy model stage at a time and unloading before the next stage; run lip-sync engines in isolated subprocesses where needed.",
                "Support multiple TTS and lip-sync backends so quality/speed can be traded off (e.g. MuseTalk for speed, LatentSync 1.5 for quality on 16 GB).",
                "Document models, licences, and hardware limits for academic evaluation and reproducible setup scripts.",
            ],
            st,
        )
    )

    # 3 Scope
    story.append(Paragraph("3. Scope", st["h1"]))
    story.append(Paragraph("In scope", st["h2"]))
    story.append(
        bullets(
            [
                "Talking-head / interview-style clips with a visible face (lip-sync requires detectable face).",
                "Hindi source speech → English dubbed audio (primary demo path).",
                "Local ASR (faster-whisper), local TTS (VoxCPM / Qwen3-TTS / Silero), optional Gemini translation.",
                "Video–audio lip-sync engines: MuseTalk, LatentSync 1.5, VideoReTalking, Wav2Lip; audio-replace-only mode.",
                "Job history UI (running vs finished), cancel/resume, dubbed-audio preview while lip-sync runs.",
                "Windows PowerShell setup scripts and diagnostics for the major-project environment.",
            ],
            st,
        )
    )
    story.append(Paragraph("Out of scope (current release)", st["h2"]))
    story.append(
        bullets(
            [
                "Multi-speaker diarisation and per-speaker voice assignment.",
                "Full cinematic / multi-shot editing or subtitle localisation workflows beyond soft/burned options.",
                "Guaranteed real-time streaming dubbing.",
                "Training large models from scratch (the system consumes open checkpoints; LivePortrait-AudioDriven audio2motion training is optional research, not a deliverable).",
                "LatentSync 1.6 as a recommended path on 16 GB (VRAM/time unsuitable for interactive use).",
            ],
            st,
        )
    )

    # 4 System overview
    story.append(Paragraph("4. System Overview", st["h1"]))
    story.append(
        Paragraph(
            "The application is branded <b>Lumen Dub</b> in the UI. Users open Studio, upload a video, "
            "choose ASR / translation / TTS / lip-sync options, and start a job. After translation the "
            "pipeline pauses for transcript review. TTS segment WAVs are placed on a native-sample-rate "
            "master timeline with short crossfades, then lip-sync (if selected) rewrites facial motion "
            "before final mux and validation.",
            st["body"],
        )
    )
    story.append(Paragraph("Pipeline stages", st["h2"]))
    story.append(
        Paragraph(
            "<font face='Courier' size='8'>queued → validating → extracting_audio → transcribing → "
            "translating → waiting_for_review → generating_audio → aligning_audio → lip_syncing → "
            "rendering → validating_output → completed</font>",
            st["body"],
        )
    )
    story.append(Paragraph("Architecture layers", st["h2"]))
    story.append(
        table(
            ["Layer", "Technology", "Role"],
            [
                ["Frontend", "Next.js, Tailwind, TypeScript", "Studio, Jobs (Running/History), Diagnostics"],
                ["API", "FastAPI, SQLAlchemy, SSE", "Job CRUD, resume/cancel, media endpoints"],
                ["Workers", "Local process queue", "Single-job GPU pipeline execution"],
                ["Media", "FFmpeg / FFprobe", "Extract, align, mux, probe, validate"],
                ["Models", "PyTorch CUDA + adapters", "ASR, TTS, lip-sync; VRAM clear between stages"],
            ],
            st,
            col_widths=[28 * mm, 55 * mm, w - 83 * mm],
        )
    )

    story.append(PageBreak())

    # 5 Tech
    story.append(Paragraph("5. Technology Stack", st["h1"]))
    story.append(
        table(
            ["Area", "Choice", "Notes"],
            [
                ["OS / GPU", "Windows 10/11 · RTX A4000 16 GB", "Pipeline tuned for sequential GPU use"],
                ["Backend runtime", "Python 3.11 + venv", "CUDA PyTorch for inference"],
                ["Frontend runtime", "Node.js 20", "Local Next.js app"],
                ["API style", "REST + Server-Sent Events", "Job progress streaming"],
                ["Persistence", "SQLite job store", "Workspace folders under storage/jobs"],
                ["Privacy", "Local media by default", "Optional API auth for remote deploy"],
                ["Compatibility pins", "transformers &lt; 5, matching diffusers", "Avoid LatentSync/diffusers breakages"],
            ],
            st,
            col_widths=[32 * mm, 50 * mm, w - 82 * mm],
        )
    )
    story.append(Paragraph("VRAM &amp; process policy", st["h2"]))
    story.append(
        bullets(
            [
                "Load ASR → unload → translate → unload → TTS → unload → lip-sync → unload.",
                "Heavy lip-sync (VideoReTalking, LatentSync, MuseTalk) runs as an isolated subprocess with CUDA cache cleared before/after.",
                "Job concurrency default = 1 to avoid GPU contention.",
                "Resume-from-checkpoint skips finished stages (e.g. keep TTS segments, rebuild master audio, retry lip-sync).",
            ],
            st,
        )
    )

    # 6 Models
    story.append(Paragraph("6. Models &amp; Components", st["h1"]))
    story.append(
        Paragraph(
            "Model identifiers and licences are tracked in <font face='Courier'>models/registry.json</font>. "
            "The table below summarises the stack used in the major-project build.",
            st["body"],
        )
    )
    story.append(Paragraph("Speech &amp; language", st["h2"]))
    story.append(
        table(
            ["Stage", "Model(s)", "Role / notes"],
            [
                ["ASR", "faster-whisper large-v3-turbo (small fallback)", "Hindi-capable transcription + timestamps"],
                ["Translation", "Gemini API (primary); NLLB-200 600M (offline fallback)", "Segment-aligned hi→en text"],
                ["TTS", "VoxCPM2 / VoxCPM1.5; Qwen3-TTS 0.6B/1.7B; Silero", "Dubbed speech; voice clone where supported"],
            ],
            st,
            col_widths=[28 * mm, 58 * mm, w - 86 * mm],
        )
    )
    story.append(Spacer(1, 3 * mm))
    story.append(Paragraph("Lip-sync (video + dubbed audio)", st["h2"]))
    story.append(
        table(
            ["Engine", "Approx. VRAM", "When to use"],
            [
                ["MuseTalk 1.5", "~4–8 GB", "Fast video retalk for short clips; recommended default when hurried"],
                ["LatentSync 1.5", "~8 GB", "Higher visual quality on 16 GB; slower than MuseTalk"],
                ["VideoReTalking", "~10 GB", "Wild talking-head retalk + face restore; high quality, long runtime"],
                ["Wav2Lip GAN", "~2–4 GB", "Legacy fallback; lower face resolution"],
                ["Audio replace only", "—", "Mux new audio without mouth rewrite"],
                ["LivePortrait-Audio", "~6 GB*", "Still-image animation path; *needs self-trained audio2motion weights (not published)"],
            ],
            st,
            col_widths=[38 * mm, 28 * mm, w - 66 * mm],
        )
    )
    story.append(Paragraph("Quality notes", st["h2"]))
    story.append(
        bullets(
            [
                "Master dubbed audio is built at native sample rate with short crossfades (avoid loudnorm-induced pumping).",
                "Image-driven avatar models (Sonic, EMO, LivePortrait-Audio) generate head motion from a still; they do not preserve original video body/camera motion like MuseTalk/LatentSync.",
                "Licences vary (MIT, Apache-2.0, research/non-commercial). Commercial use must be verified per checkpoint.",
            ],
            st,
        )
    )

    # 7 Future
    story.append(Paragraph("7. Future Work", st["h1"]))
    story.append(
        Paragraph(
            "The following directions extend the major project beyond the current deliverable "
            "without changing the core local-first design.",
            st["body"],
        )
    )
    story.append(
        bullets(
            [
                "<b>Language expansion:</b> additional source/target pairs, stronger Hindi TTS evaluation, and glossary-aware translation.",
                "<b>Multi-speaker:</b> diarisation, speaker-linked voices, and shot-aware face selection.",
                "<b>Quality polish:</b> optional mouth-crop restoration after MuseTalk; better temporal consistency for LatentSync presets.",
                "<b>Performance:</b> further batch/VRAM tuning for VideoReTalking; queueing multiple GPUs if available.",
                "<b>Product UX:</b> richer Jobs analytics, side-by-side A/B of lip-sync engines, export presets (social vs archive).",
                "<b>Deployment:</b> hardened auth, air-gapped offline packs, and CI for adapter smoke tests without full GPU CI cost.",
                "<b>Research track (optional):</b> only if needed—train or obtain LivePortrait-AudioDriven audio2motion weights; evaluate Sonic as a separate “animate selfie” mode, not as video retalk.",
            ],
            st,
        )
    )

    # 8 Conclusion
    story.append(Paragraph("8. Conclusion", st["h1"]))
    story.append(
        Paragraph(
            "Lumen Dub demonstrates a complete, GPU-aware Hindi→English dubbing studio: "
            "transcription, translation with human review, modern TTS, timeline assembly, and "
            "selectable lip-sync backends under a 16 GB VRAM budget. The project prioritises "
            "privacy, resumable jobs, and practical quality–speed trade-offs over cloud-only "
            "convenience, and leaves a clear path for multi-speaker and multi-language expansion.",
            st["body"],
        )
    )
    story.append(Spacer(1, 8 * mm))
    story.append(
        Paragraph(
            "References for implementation: project <font face='Courier'>README.md</font>, "
            "<font face='Courier'>models/registry.json</font>, "
            "<font face='Courier'>docs/ENVIRONMENT.md</font>, and setup scripts under "
            "<font face='Courier'>scripts/</font>.",
            st["body"],
        )
    )

    doc.build(story, onFirstPage=add_page_number, onLaterPages=add_page_number)
    return OUT


if __name__ == "__main__":
    path = build()
    print(path)
