"""Reusable Streamlit UI components."""
from __future__ import annotations

from pathlib import Path

import streamlit as st
from langchain_core.documents import Document

from src.config.settings import settings
from src.ingestion.pipeline import ingest_files
from src.ui.voice import transcribe


# Maps uploaded-file extension → subfolder inside data_source/.
_UPLOAD_SUBDIR: dict[str, str] = {
    ".pdf":  "pdf",
    ".docx": "doc",
    ".doc":  "doc",
    ".xlsx": "other",
    ".xls":  "other",
    ".txt":  "txt",
}

_ALLOWED_EXTS = list(_UPLOAD_SUBDIR.keys())


def render_sources(docs: list[Document], used_web: bool = False) -> None:
    """Render source citations in a collapsible expander."""
    if not docs:
        return
    label = f"Sources ({len(docs)})" + (" — includes web results" if used_web else "")
    with st.expander(label, expanded=False):
        for i, doc in enumerate(docs, 1):
            filename = doc.metadata.get("filename", doc.metadata.get("source", "unknown"))
            is_web = doc.metadata.get("web_result", False)
            if is_web:
                st.markdown(f"**{i}. Web:** [{filename}]({filename})")
            else:
                page = doc.metadata.get("page", "")
                page_info = f" — page {page + 1}" if page != "" else ""
                st.markdown(f"**{i}. {filename}**{page_info}")
            st.caption(doc.page_content[:300] + ("…" if len(doc.page_content) > 300 else ""))
            st.divider()


def _save_upload(uploaded_file) -> Path | None:
    """Save an UploadedFile to the right data_source/ subfolder. Returns its path."""
    ext = Path(uploaded_file.name).suffix.lower()
    subdir = _UPLOAD_SUBDIR.get(ext)
    if subdir is None:
        return None
    target_dir = settings.data_source_dir / subdir
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = target_dir / uploaded_file.name
    with target_path.open("wb") as f:
        f.write(uploaded_file.getbuffer())
    return target_path


def upload_panel(on_ingested) -> None:
    """Render the document upload panel. Calls `on_ingested()` after successful ingest.

    `on_ingested` is a callback used by the caller to rebuild the graph so the
    new chunks are immediately queryable in the same session.
    """
    st.markdown("**📄 Upload documents**")
    uploads = st.file_uploader(
        "Supported: PDF, Word (.docx/.doc), Excel (.xlsx/.xls), Text (.txt)",
        type=[e.lstrip(".") for e in _ALLOWED_EXTS],
        accept_multiple_files=True,
        label_visibility="collapsed",
        key="doc_uploader",
    )
    if not uploads:
        return

    if st.button("Ingest uploaded files", type="primary", use_container_width=True):
        saved_paths: list[Path] = []
        skipped: list[str] = []
        for up in uploads:
            p = _save_upload(up)
            if p:
                saved_paths.append(p)
            else:
                skipped.append(up.name)

        if skipped:
            st.warning(f"Skipped (unsupported): {', '.join(skipped)}")
        if not saved_paths:
            return

        with st.spinner(f"Ingesting {len(saved_paths)} file(s)…"):
            try:
                stats = ingest_files(saved_paths)
            except Exception as exc:  # noqa: BLE001
                st.error(f"Ingestion failed: {exc}")
                return

        if stats["errors"]:
            st.warning(f"Could not load: {', '.join(stats['errors'])}")
        if stats["chunks"] > 0:
            st.success(
                f"Ingested {stats['loaded_docs']} document(s) "
                f"into {stats['chunks']} chunk(s). You can ask questions about them now."
            )
            on_ingested()
        else:
            st.info("Nothing new to index.")


def voice_popover(counter: int) -> str | None:
    """Compact mic popover above the chat input.

    Returns the transcribed text when the user clicks Send, else None.
    The `counter` is used to key the audio widget so it resets after each send.
    """
    with st.popover("🎤", help="Record a voice question", use_container_width=True):
        audio = st.audio_input(
            "record",
            key=f"voice_audio_{counter}",
            label_visibility="collapsed",
        )
        if audio:
            with st.spinner("Transcribing…"):
                text = transcribe(audio.read(), filename="recording.wav")
            if text:
                st.info(f"**{text}**")
                if st.button("Send", key=f"voice_send_{counter}", use_container_width=True):
                    return text
            else:
                st.warning("Could not transcribe. Try again.")
    return None


def login_form() -> tuple[str, str, str]:
    """Render login/register tabs; return (mode, username, password)."""
    tab_login, tab_register = st.tabs(["Login", "Register"])

    with tab_login:
        with st.form("login_form"):
            username = st.text_input("Username")
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Login")
        if submitted:
            return "login", username, password

    with tab_register:
        with st.form("register_form"):
            username = st.text_input("Username", key="reg_user")
            password = st.text_input("Password", type="password", key="reg_pass")
            submitted = st.form_submit_button("Register")
        if submitted:
            return "register", username, password

    return "", "", ""
