"""Build and compile the LangGraph RAG workflow.

Usage:
    from src.agents.graph import build_graph
    from src.agents.nodes import Deps

    deps = Deps(llm=..., retriever=..., web_searcher=...)
    graph = build_graph(deps)
    result = graph.invoke(
        {"question": "...", "user_id": "alice", "long_term_context": ""},
        config={"configurable": {"thread_id": "alice:session1"}},
    )
"""
from __future__ import annotations

import functools

from langgraph.graph import END, StateGraph

from src.agents.edges import (
    route_after_evaluate,
    route_after_web_search,
)
from src.agents.nodes import (
    Deps,
    evaluate_docs,
    fallback_response,
    fetch_docs,
    generate,
    rephrase_query,
    tweak_question,
    web_search,
)
from src.agents.state import AgentState
from src.memory.checkpointer import get_checkpointer


def _bind(fn, deps: Deps):
    """Wrap a node function so it only receives `state` (LangGraph requirement)."""
    @functools.wraps(fn)  # preserves fn.__name__ so LangGraph uses the right node name in traces
    def _wrapped(state: AgentState) -> dict:
        return fn(state, deps)
    return _wrapped


def build_graph(deps: Deps):
    """Return a compiled LangGraph with SqliteSaver checkpointing."""
    wf = StateGraph(AgentState)

    wf.add_node("rephrase_query",    _bind(rephrase_query,    deps))
    wf.add_node("fetch_docs",        _bind(fetch_docs,        deps))
    wf.add_node("evaluate_docs",     _bind(evaluate_docs,     deps))
    wf.add_node("tweak_question",    _bind(tweak_question,    deps))
    wf.add_node("web_search",        _bind(web_search,        deps))
    wf.add_node("generate",          _bind(generate,          deps))
    wf.add_node("fallback_response", _bind(fallback_response, deps))

    wf.set_entry_point("rephrase_query")
    wf.add_edge("rephrase_query", "fetch_docs")

    wf.add_edge("fetch_docs", "evaluate_docs")

    wf.add_conditional_edges(
        "evaluate_docs",
        route_after_evaluate,
        {
            "generate": "generate",
            "tweak_question": "tweak_question",
            "web_search": "web_search",
        },
    )

    wf.add_edge("tweak_question", "fetch_docs")

    wf.add_conditional_edges(
        "web_search",
        route_after_web_search,
        {"generate": "generate", "fallback_response": "fallback_response"},
    )

    wf.add_edge("generate", END)
    wf.add_edge("fallback_response", END)

    checkpointer = get_checkpointer()
    return wf.compile(checkpointer=checkpointer)
