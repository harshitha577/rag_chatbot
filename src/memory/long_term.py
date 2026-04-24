"""Per-user long-term memory: a rolling summary stored in SQLite.

At session start: load the summary → inject into AgentState.long_term_context.
At session end  : summarize the new conversation → append to the stored summary.
"""
from __future__ import annotations

from langchain_core.messages import BaseMessage

from src.auth.db import get_conn, init_db
from src.config.llm import get_llm

_MAX_SUMMARY_TOKENS = 400  # rough character cap — 1 token ≈ 4 chars → ~1600 chars


def load_summary(user_id: int) -> str:
    """Return the stored summary for user_id, or empty string."""
    init_db()
    with get_conn() as conn:
        row = conn.execute("SELECT summary FROM user_profiles WHERE user_id = ?", (user_id,)).fetchone()
    return row["summary"] if row else ""


def _ensure_profile(conn, user_id: int) -> None:
    conn.execute(
        "INSERT OR IGNORE INTO user_profiles (user_id, summary) VALUES (?, '')",
        (user_id,),
    )


def save_summary(user_id: int, new_summary: str) -> None:
    """Persist a new summary for user_id."""
    init_db()
    with get_conn() as conn:
        _ensure_profile(conn, user_id)
        conn.execute(
            "UPDATE user_profiles SET summary = ?, updated_at = CURRENT_TIMESTAMP WHERE user_id = ?",
            (new_summary, user_id),
        )


def update_after_session(user_id: int, messages: list[BaseMessage]) -> None:
    """Summarise the session's messages and merge with the existing summary."""
    if not messages:
        return

    existing = load_summary(user_id)
    transcript = "\n".join(
        f"{'User' if m.type == 'human' else 'Assistant'}: {m.content}"
        for m in messages
    )

    prompt = (
        "You are a memory manager. Given an existing user summary and a new conversation transcript, "
        "produce a concise updated summary (max 400 tokens) capturing key facts, preferences, and context "
        "that would be useful in future sessions.\n\n"
        f"Existing summary:\n{existing or '(none)'}\n\n"
        f"New conversation:\n{transcript}\n\n"
        "Updated summary:"
    )

    try:
        llm = get_llm(temperature=0)
        response = llm.invoke(prompt)
        new_summary = response.content.strip()
        # Hard-cap on length
        if len(new_summary) > _MAX_SUMMARY_TOKENS * 4:
            new_summary = new_summary[: _MAX_SUMMARY_TOKENS * 4]
        save_summary(user_id, new_summary)
    except Exception as exc:  # noqa: BLE001
        print(f"[long_term] Failed to update summary for user {user_id}: {exc}")
