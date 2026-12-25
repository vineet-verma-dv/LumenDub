"""Upload validation and job create tests (pipeline mocked)."""

from __future__ import annotations

import io
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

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

    # The engine is created at import time, so point it at a throwaway database
    import app.db.session as db_session

    engine = create_engine(
        f"sqlite:///{(tmp_path / 'test.db').as_posix()}",
        connect_args={"check_same_thread": False},
    )
    monkeypatch.setattr(db_session, "engine", engine)
    monkeypatch.setattr(
        db_session, "SessionLocal", sessionmaker(bind=engine, autoflush=False)
    )

    from app.main import create_app

    app = create_app()
    with TestClient(app) as c:
        yield c
    get_settings.cache_clear()
    engine.dispose()


def sign_up(client, email="tester@example.com"):
    """Create an account; the client keeps the session cookie."""
    r = client.post(
        "/api/auth/signup",
        json={"name": "Tester", "email": email, "password": "test-password"},
    )
    assert r.status_code == 200, r.text


def test_upload_requires_sign_in(client):
    files = {"file": ("clip.mp4", io.BytesIO(b"data"), "video/mp4")}
    r = client.post("/api/jobs", files=files, data={"auto_start": "false"})
    assert r.status_code == 401


def test_reject_bad_extension(client):
    sign_up(client)
    files = {"file": ("notes.txt", io.BytesIO(b"hello"), "text/plain")}
    r = client.post("/api/jobs", files=files, data={"auto_start": "false"})
    assert r.status_code == 400


def test_create_job_accepts_mp4_bytes(client, tmp_path):
    sign_up(client)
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


def test_user_cannot_see_another_users_job(client):
    sign_up(client, "owner@example.com")
    files = {"file": ("clip.mp4", io.BytesIO(b"data"), "video/mp4")}
    created = client.post("/api/jobs", files=files, data={"auto_start": "false"})
    assert created.status_code == 200, created.text
    job_id = created.json()["job_id"]

    client.post("/api/auth/signout")
    sign_up(client, "other@example.com")
    assert client.get(f"/api/jobs/{job_id}").status_code == 404
