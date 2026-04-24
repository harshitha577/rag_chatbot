"""SQLite schema and connection helpers for auth + long-term memory."""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager

from src.config.settings import settings


def _db_path() -> str:
    settings.app_db_path.parent.mkdir(parents=True, exist_ok=True)
    return str(settings.app_db_path)


@contextmanager
def get_conn():
    conn = sqlite3.connect(_db_path(), check_same_thread=False)  # Streamlit serves requests across threads
    conn.row_factory = sqlite3.Row  # lets callers access columns by name instead of index
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    """Create tables if they don't exist."""
    with get_conn() as conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS users (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                username    TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                created_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS user_profiles (
                user_id     INTEGER PRIMARY KEY REFERENCES users(id),
                summary     TEXT NOT NULL DEFAULT '',
                updated_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
        """)
