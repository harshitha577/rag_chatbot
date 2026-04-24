"""SqliteSaver factory — drop-in persistent replacement for MemorySaver."""
from __future__ import annotations

import sqlite3

from langgraph.checkpoint.sqlite import SqliteSaver

from src.config.settings import settings


def get_checkpointer() -> SqliteSaver:
    """Return a SqliteSaver backed by vector_db/checkpoints.sqlite."""
    settings.checkpoint_db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(settings.checkpoint_db_path), check_same_thread=False)  # Streamlit runs on multiple threads
    return SqliteSaver(conn)
