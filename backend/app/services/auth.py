"""User accounts and cookie sessions (stdlib crypto only)."""

from __future__ import annotations

import base64
import hashlib
import hmac
import re
import secrets
import uuid
from datetime import datetime, timedelta, timezone
from typing import Optional

from sqlalchemy.orm import Session

from app.db.models import JobRecord, SessionRecord, UserRecord

SESSION_COOKIE = "lumen_session"
SESSION_DAYS = 30

_SCRYPT_N = 2**14
_SCRYPT_R = 8
_SCRYPT_P = 1
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def normalize_email(email: str) -> str:
    return email.strip().lower()


def valid_email(email: str) -> bool:
    return bool(_EMAIL_RE.match(email)) and len(email) <= 320


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(
        password.encode("utf-8"), salt=salt, n=_SCRYPT_N, r=_SCRYPT_R, p=_SCRYPT_P, dklen=32
    )
    return "scrypt${}${}${}${}${}".format(
        _SCRYPT_N,
        _SCRYPT_R,
        _SCRYPT_P,
        base64.b64encode(salt).decode(),
        base64.b64encode(digest).decode(),
    )


def verify_password(password: str, stored: str) -> bool:
    try:
        algo, n, r, p, salt_b64, digest_b64 = stored.split("$")
        if algo != "scrypt":
            return False
        expected = base64.b64decode(digest_b64)
        got = hashlib.scrypt(
            password.encode("utf-8"),
            salt=base64.b64decode(salt_b64),
            n=int(n),
            r=int(r),
            p=int(p),
            dklen=len(expected),
        )
        return hmac.compare_digest(got, expected)
    except Exception:  # noqa: BLE001
        return False


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def get_user_by_email(db: Session, email: str) -> Optional[UserRecord]:
    return db.query(UserRecord).filter(UserRecord.email == normalize_email(email)).first()


def create_user(db: Session, email: str, name: str, password: str) -> UserRecord:
    is_first_user = db.query(UserRecord).count() == 0
    user = UserRecord(
        id=str(uuid.uuid4()),
        email=normalize_email(email),
        name=name.strip()[:120],
        password_hash=hash_password(password),
    )
    db.add(user)
    db.flush()
    if is_first_user:
        # Jobs created before accounts existed belong to the original operator.
        db.query(JobRecord).filter(JobRecord.user_id.is_(None)).update(
            {JobRecord.user_id: user.id}, synchronize_session=False
        )
    db.commit()
    db.refresh(user)
    return user


def create_session(db: Session, user_id: str) -> str:
    token = secrets.token_urlsafe(32)
    db.add(
        SessionRecord(
            token_hash=_token_hash(token),
            user_id=user_id,
            expires_at=datetime.now(timezone.utc) + timedelta(days=SESSION_DAYS),
        )
    )
    db.commit()
    return token


def user_for_token(db: Session, token: Optional[str]) -> Optional[UserRecord]:
    if not token:
        return None
    sess = db.get(SessionRecord, _token_hash(token))
    if not sess:
        return None
    expires = sess.expires_at
    if expires.tzinfo is None:
        expires = expires.replace(tzinfo=timezone.utc)
    if expires < datetime.now(timezone.utc):
        db.delete(sess)
        db.commit()
        return None
    return db.get(UserRecord, sess.user_id)


def delete_session(db: Session, token: Optional[str]) -> None:
    if not token:
        return
    sess = db.get(SessionRecord, _token_hash(token))
    if sess:
        db.delete(sess)
        db.commit()
