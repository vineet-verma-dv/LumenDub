"""API dependencies."""

from __future__ import annotations

from typing import Optional

from fastapi import Cookie, Depends, Header, HTTPException, status
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.db.models import UserRecord
from app.db.session import get_db
from app.services import auth


async def optional_auth(x_api_key: str | None = Header(default=None)) -> None:
    settings = get_settings()
    if not settings.require_auth:
        return
    if not settings.api_key or x_api_key != settings.api_key:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid API key")


def current_user_optional(
    lumen_session: Optional[str] = Cookie(default=None),
    db: Session = Depends(get_db),
) -> Optional[UserRecord]:
    return auth.user_for_token(db, lumen_session)


def current_user(
    user: Optional[UserRecord] = Depends(current_user_optional),
) -> UserRecord:
    if user is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Sign in required")
    return user
