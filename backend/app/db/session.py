"""SQLAlchemy engine and session helpers."""

from __future__ import annotations

from pathlib import Path

from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import DeclarativeBase, sessionmaker

from app.core.config import get_settings


class Base(DeclarativeBase):
    pass


def _sqlite_url() -> str:
    settings = get_settings()
    url = settings.database_url
    if url.startswith("sqlite:///"):
        raw = url[len("sqlite:///"):]
        if raw.startswith("./"):
            db_path = (settings.project_root / raw[2:]).resolve()
        elif Path(raw).is_absolute() or (len(raw) > 2 and raw[1] == ":"):
            db_path = Path(raw)
        else:
            db_path = (settings.project_root / raw).resolve()
        # Prefer storage/dubbing.db under project
        if db_path.name == "dubbing.db":
            db_path = settings.storage_path / "dubbing.db"
        db_path.parent.mkdir(parents=True, exist_ok=True)
        return f"sqlite:///{db_path.as_posix()}"
    return url


def get_engine():
    return create_engine(
        _sqlite_url(),
        connect_args={"check_same_thread": False},
        future=True,
    )


engine = get_engine()
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)


def init_db() -> None:
    from app.db import models  # noqa: F401

    Base.metadata.create_all(bind=engine)
    # create_all does not add columns to existing tables.
    job_cols = {c["name"] for c in inspect(engine).get_columns("jobs")}
    if "user_id" not in job_cols:
        with engine.begin() as conn:
            conn.execute(text("ALTER TABLE jobs ADD COLUMN user_id VARCHAR(36)"))
            conn.execute(text("CREATE INDEX IF NOT EXISTS ix_jobs_user_id ON jobs (user_id)"))


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
