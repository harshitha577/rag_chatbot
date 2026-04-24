"""Streamlit chat application.

Run:
    streamlit run src/ui/app.py
or:
    python demo.py chat
"""
from __future__ import annotations
import sys
from pathlib import Path

# Ensure the project root is on sys.path so `src.*` imports work when
# Streamlit runs this file directly (it doesn't inherit the calling process's path).
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import datetime
import uuid

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage

from src.agents.graph import build_graph
from src.agents.nodes import Deps
from src.auth.auth import login, register
from src.auth.db import init_db
from src.config.llm import get_llm
from src.ingestion.vectorstore import get_retriever
from src.memory.long_term import load_summary, update_after_session
from src.search.web_search import WebSearcher
from src.ui.components import (
    login_form,
    render_sources,
    upload_panel,
    voice_popover,
)

st.set_page_config(page_title="RAG Chatbot", page_icon="🤖", layout="wide")


# ---------------------------------------------------------------------------
# Cached resources — created once per app process
# ---------------------------------------------------------------------------

@st.cache_resource
def _get_graph():
    """Build the LangGraph graph (expensive — only once)."""
    retriever = get_retriever()
    llm = get_llm()
    web_searcher = WebSearcher()
    deps = Deps(llm=llm, retriever=retriever, web_searcher=web_searcher)
    return build_graph(deps)


# ---------------------------------------------------------------------------
# Session state helpers
# ---------------------------------------------------------------------------

def _init_session() -> None:
    defaults = {
        "authenticated": False,
        "user_id": None,
        "username": "",
        "session_id": str(uuid.uuid4()),
        "display_messages": [],   # list of {"role", "content", "sources", "used_web", "timestamp"}
        "voice_counter": 0,       # bumped after each voice send → resets audio widget
    }
    for k, v in defaults.items():
        st.session_state.setdefault(k, v)


def _on_docs_ingested() -> None:
    """Rebuild the graph so the retriever's Chroma client sees newly-ingested chunks."""
    _get_graph.clear()  # each Chroma client holds its own in-memory view; rebuild forces a fresh one


def _thread_id() -> str:
    return f"{st.session_state.user_id}:{st.session_state.session_id}"


def _now() -> str:
    """Return the current time formatted like '10:42 AM' for message timestamps."""
    return datetime.datetime.now().strftime("%I:%M %p").lstrip("0")


def _ask(question: str) -> None:
    """Invoke the graph and append to display_messages."""
    graph = _get_graph()
    long_term_ctx = load_summary(st.session_state.user_id)

    ts_user = _now()
    result = graph.invoke(
        {
            "question": question,
            "user_id": str(st.session_state.user_id),
            "long_term_context": long_term_ctx,
        },
        config={"configurable": {"thread_id": _thread_id()}},
    )

    # Extract last AI message
    messages = result.get("messages", [])
    answer = next(
        (m.content for m in reversed(messages) if isinstance(m, AIMessage)),
        "No response generated.",
    )

    sources = result.get("relevant_docs", [])
    used_web = result.get("used_web_search", False)

    st.session_state.display_messages.append({
        "role": "user",
        "content": question,
        "timestamp": ts_user,
    })
    st.session_state.display_messages.append({
        "role": "assistant",
        "content": answer,
        "sources": sources,
        "used_web": used_web,
        "timestamp": _now(),
    })


def _end_session() -> None:
    """Summarise conversation into long-term memory and reset session."""
    graph = _get_graph()
    state = graph.get_state(config={"configurable": {"thread_id": _thread_id()}})
    if state and state.values:
        msgs = state.values.get("messages", [])
        update_after_session(st.session_state.user_id, msgs)

    # New session — keeps auth
    st.session_state.session_id = str(uuid.uuid4())
    st.session_state.display_messages = []
    st.rerun()


# ---------------------------------------------------------------------------
# Login / registration page
# ---------------------------------------------------------------------------

def _auth_page() -> None:
    st.title("🤖 RAG Chatbot")
    st.caption("Login or create an account to start chatting.")

    mode, username, password = login_form()

    if mode == "login" and username:
        ok, msg, uid = login(username, password)
        if ok:
            st.session_state.update(authenticated=True, user_id=uid, username=username)
            st.rerun()
        else:
            st.error(msg)

    elif mode == "register" and username:
        ok, msg = register(username, password)
        if ok:
            st.success(msg + " You can now log in.")
        else:
            st.error(msg)


# ---------------------------------------------------------------------------
# Chat page
# ---------------------------------------------------------------------------

def _chat_page() -> None:
    # ----- Sidebar -----
    with st.sidebar:
        st.markdown(f"Logged in as: **{st.session_state.username}**")
        if st.button("New session", type="primary", use_container_width=True):
            _end_session()
        if st.button("Logout", use_container_width=True):
            st.session_state.authenticated = False  # must be before _end_session; st.rerun() inside it halts execution
            _end_session()
        st.divider()
        upload_panel(on_ingested=_on_docs_ingested)

    # ----- Centered title -----
    st.markdown(
        "<h1 style='text-align: center; margin-bottom: 1.5rem;'>🤖 RAG Chatbot</h1>",
        unsafe_allow_html=True,
    )

    # ----- Render message history -----
    for msg in st.session_state.display_messages:
        with st.chat_message(msg["role"]):
            content_col, ts_col = st.columns([10, 1])
            with content_col:
                st.markdown(msg["content"])
            with ts_col:
                if msg.get("timestamp"):
                    st.caption(msg["timestamp"])
            if msg["role"] == "assistant" and msg.get("sources"):
                render_sources(msg["sources"], msg.get("used_web", False))

    # ----- Composer: chat_input + mic button side by side -----
    input_col, mic_col = st.columns([20, 1])
    with input_col:
        text_input = st.chat_input("Ask a question about your documents…")
    with mic_col:
        voice_text = voice_popover(counter=st.session_state.voice_counter)

    question = voice_text or text_input

    if voice_text:
        # Bump so the audio widget remounts fresh next render
        st.session_state.voice_counter += 1

    if question:
        with st.spinner("Thinking…"):
            _ask(question)
        st.rerun()


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    init_db()
    _init_session()

    if not st.session_state.authenticated:
        _auth_page()
    else:
        _chat_page()


main()
