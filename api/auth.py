"""Password hashing (stdlib PBKDF2) and JWT bearer authentication (PyJWT + OAuth2PasswordBearer)."""
from __future__ import annotations

import hashlib
import hmac
import os
from datetime import datetime, timedelta, timezone
from typing import Annotated, Any

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer

from . import config, db

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="token")
_SCHEME = "pbkdf2_sha256"


def hash_password(password: str, iterations: int | None = None) -> str:
    iterations = iterations or config.hash_iterations()
    salt = os.urandom(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return f"{_SCHEME}${iterations}${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        scheme, iters, salt_hex, digest_hex = stored.split("$")
        if scheme != _SCHEME:
            return False
        digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), bytes.fromhex(salt_hex), int(iters))
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(digest.hex(), digest_hex)  # constant-time comparison


_DUMMY_HASH = hash_password("timing-equaliser-not-a-real-password")


def authenticate_user(username: str, password: str) -> dict[str, Any] | None:
    user = db.get_user(username)
    if user is None:
        verify_password(password, _DUMMY_HASH)  # same work whether or not the user exists
        return None
    return user if verify_password(password, user["password_hash"]) else None


def create_access_token(username: str, role: str, expires_minutes: int | None = None) -> str:
    now = datetime.now(timezone.utc)
    minutes = config.token_expire_minutes() if expires_minutes is None else expires_minutes
    payload = {"sub": username, "role": role, "iat": now, "exp": now + timedelta(minutes=minutes)}
    return jwt.encode(payload, config.jwt_secret(), algorithm=config.jwt_algorithm())


def get_current_user(token: Annotated[str, Depends(oauth2_scheme)]) -> dict[str, Any]:
    unauthorized = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid or expired token",
        headers={"WWW-Authenticate": "Bearer"},
    )
    try:
        payload = jwt.decode(  # algorithms is an explicit list: never trust the token's own "alg" header
            token, config.jwt_secret(), algorithms=[config.jwt_algorithm()], options={"require": ["exp", "sub"]}
        )
    except jwt.PyJWTError:
        raise unauthorized from None
    user = db.get_user(str(payload["sub"]))
    if user is None:  # account removed after the token was issued
        raise unauthorized
    return user


def require_admin(user: Annotated[dict[str, Any], Depends(get_current_user)]) -> dict[str, Any]:
    if user["role"] != "admin":
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Admin role required")
    return user
