"""User registration, login, and session helpers."""
from __future__ import annotations

import bcrypt

from src.auth.db import get_conn, init_db


def _hash(password: str) -> str:
    return bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()


def _verify(password: str, hashed: str) -> bool:
    return bcrypt.checkpw(password.encode(), hashed.encode())


def register(username: str, password: str) -> tuple[bool, str]:
    """Return (success, message)."""
    init_db()
    if len(username.strip()) < 3:
        return False, "Username must be at least 3 characters."
    if len(password) < 6:
        return False, "Password must be at least 6 characters."
    with get_conn() as conn:
        existing = conn.execute("SELECT id FROM users WHERE username = ?", (username,)).fetchone()
        if existing:
            return False, "Username already taken."
        conn.execute(
            "INSERT INTO users (username, password_hash) VALUES (?, ?)",
            (username, _hash(password)),
        )
    return True, "Account created successfully."


def login(username: str, password: str) -> tuple[bool, str, int | None]:
    """Return (success, message, user_id)."""
    init_db()
    with get_conn() as conn:
        row = conn.execute("SELECT id, password_hash FROM users WHERE username = ?", (username,)).fetchone()
    if not row or not _verify(password, row["password_hash"]):
        return False, "Invalid username or password.", None
    return True, "Login successful.", row["id"]
