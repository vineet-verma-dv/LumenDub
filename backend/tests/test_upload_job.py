"""Upload validation and job create tests (pipeline mocked)."""

from __future__ import annotations

import io
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("STORAGE_DIR", str(tmp_path / "storage"))
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{(tmp_path / 'test.db').as_posix()}")
    from app.core.config import get_settings

    get_settings.cache_clear()

    # Avoid starting real pipeline work
    import app.api.routes as routes

    monkeypatch.setattr(
        routes,
        "get_worker",
        lambda: type("W", (), {"submit": staticmethod(lambda *a, **k: None)})(),
    )

    from app.main import create_app

    app = create_app()
    with TestClient(app) as c:
        yield c
    get_settings.cache_clear()


def test_reject_bad_extension(client):
    files = {"file": ("notes.txt", io.BytesIO(b"hello"), "text/plain")}
    r = client.post("/api/jobs", files=files, data={"auto_start": "false"})
    assert r.status_code == 400


def test_create_job_accepts_mp4_bytes(client, tmp_path):
    # Minimal non-media bytes — job is created; validation happens in worker
    payload = b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 64
    files = {"file": ("clip.mp4", io.BytesIO(payload), "video/mp4")}
    r = client.post(
        "/api/jobs",
        files=files,
        data={
            "auto_start": "false",
            "source_language": "hi",
            "target_language": "en",
            "voice_consent": "true",
        },
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert "job_id" in body
    job = client.get(f"/api/jobs/{body['job_id']}")
    assert job.status_code == 200
    assert job.json()["status"] == "queued"
