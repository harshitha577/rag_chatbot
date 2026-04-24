"""Routing (conditional edge) functions for the LangGraph workflow."""
from __future__ import annotations

from src.agents.state import AgentState


def route_after_evaluate(state: AgentState) -> str:
    if state.get("ready_for_response"):
        return "generate"
    if state.get("refinement_attempts", 0) < 2:
        return "tweak_question"
    return "web_search"  # exhausted retries → try the web


def route_after_web_search(state: AgentState) -> str:
    return "generate" if state.get("relevant_docs") else "fallback_response"
