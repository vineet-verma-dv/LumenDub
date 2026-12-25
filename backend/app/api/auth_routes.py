"""Sign up / sign in / sign out."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Cookie, Depends, HTTPException, Request, Response
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.api.deps import current_user
from app.db.models import UserRecord
from app.db.session import get_db
from app.services import auth

router = APIRouter(prefix="/api/auth")


class SignUpBody(BaseModel):
    name: str
    email: str
    password: str


class SignInBody(BaseModel):
    email: str
    password: str


class UserOut(BaseModel):
    id: str
    name: str
    email: str


def _user_out(user: UserRecord) -> UserOut:
    return UserOut(id=user.id, name=user.name, email=user.email)


def _set_session_cookie(request: Request, response: Response, token: str) -> None:
    forwarded = request.headers.get("x-forwarded-proto", "")
    response.set_cookie(
        auth.SESSION_COOKIE,
        token,
        max_age=auth.SESSION_DAYS * 24 * 3600,
        httponly=True,
        samesite="lax",
        secure=request.url.scheme == "https" or forwarded == "https",
        path="/",
    )


@router.post("/signup", response_model=UserOut)
def sign_up(
    body: SignUpBody, request: Request, response: Response, db: Session = Depends(get_db)
) -> UserOut:
    email = auth.normalize_email(body.email)
    if not body.name.strip():
        raise HTTPException(400, "Enter your name")
    if not auth.valid_email(email):
        raise HTTPException(400, "Enter a valid email address")
    if len(body.password) < 8:
        raise HTTPException(400, "Password must be at least 8 characters")
    if auth.get_user_by_email(db, email):
        raise HTTPException(409, "An account with this email already exists")
    user = auth.create_user(db, email, body.name, body.password)
    _set_session_cookie(request, response, auth.create_session(db, user.id))
    return _user_out(user)


@router.post("/signin", response_model=UserOut)
def sign_in(
    body: SignInBody, request: Request, response: Response, db: Session = Depends(get_db)
) -> UserOut:
    user = auth.get_user_by_email(db, body.email)
    if not user or not auth.verify_password(body.password, user.password_hash):
        raise HTTPException(401, "Incorrect email or password")
    _set_session_cookie(request, response, auth.create_session(db, user.id))
    return _user_out(user)


@router.post("/signout")
def sign_out(
    response: Response,
    lumen_session: Optional[str] = Cookie(default=None),
    db: Session = Depends(get_db),
) -> dict:
    auth.delete_session(db, lumen_session)
    response.delete_cookie(auth.SESSION_COOKIE, path="/")
    return {"status": "signed_out"}


@router.get("/me", response_model=UserOut)
def me(user: UserRecord = Depends(current_user)) -> UserOut:
    return _user_out(user)
