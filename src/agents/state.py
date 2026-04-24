"""LangGraph state schema for the RAG pipeline."""
from __future__ import annotations

from typing import Annotated
from typing_extensions import TypedDict

from langchain_core.documents import Document
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    # Full conversation — uses add_messages reducer (append-only, no overwrites)
    messages: Annotated[list[BaseMessage], add_messages]

    # Current-turn working fields (reset each turn in rephrase_query)
    question: str
    refined_query: str
    retrieved_docs: list[Document]
    relevant_docs: list[Document]
    ready_for_response: bool
    refinement_attempts: int
    used_web_search: bool

    # Per-user context
    user_id: str
    long_term_context: str  # injected summary from long-term memory store
