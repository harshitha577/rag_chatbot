"""Pure node functions: each takes AgentState (+ injected deps) and returns a state update dict.
No graph construction here — that lives in graph.py.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from tenacity import retry, stop_after_attempt, wait_exponential

from src.agents.prompts import (
    GENERATE_PROMPT,
    GRADE_SYSTEM,
    GRADE_USER,
    REPHRASE_SYSTEM,
    TWEAK_SYSTEM,
    WEB_GENERATE_PROMPT,
)

if TYPE_CHECKING:
    from langchain_core.language_models import BaseChatModel
    from langchain_core.retrievers import BaseRetriever

    from src.agents.state import AgentState
    from src.search.web_search import WebSearcher


class RelevanceGrade(BaseModel):
    score: str = Field(description="'Yes' or 'No' — is the chunk relevant?")


@dataclass
class Deps:
    llm: BaseChatModel
    retriever: BaseRetriever
    web_searcher: WebSearcher


def _llm_call(llm, messages):
    # inner function so tenacity wraps a clean callable, not the outer signature
    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=8))
    def _call():
        return llm.invoke(messages)
    return _call()


def rephrase_query(state: AgentState, deps: Deps) -> dict:
    """Convert follow-up questions into standalone queries; reset per-turn fields."""
    question = state["question"]
    prior_messages = state.get("messages", [])

    update: dict = {
        "retrieved_docs": [],
        "relevant_docs": [],
        "ready_for_response": False,
        "refinement_attempts": 0,
        "used_web_search": False,
        "messages": [HumanMessage(content=question)],  # add_messages appends
    }

    if prior_messages:
        prompt_messages = [SystemMessage(content=REPHRASE_SYSTEM)] + prior_messages + [HumanMessage(content=question)]
        response = _llm_call(deps.llm, prompt_messages)
        update["refined_query"] = response.content.strip()
    else:
        update["refined_query"] = question

    return update


def fetch_docs(state: AgentState, deps: Deps) -> dict:
    """Retrieve top-k chunks from Chroma."""
    docs = deps.retriever.invoke(state["refined_query"])
    return {"retrieved_docs": docs}


def evaluate_docs(state: AgentState, deps: Deps) -> dict:
    """Grade each retrieved chunk for relevance; keep only relevant ones."""
    structured_llm = deps.llm.with_structured_output(RelevanceGrade)
    relevant = []

    for doc in state.get("retrieved_docs", []):
        sys_msg = SystemMessage(content=GRADE_SYSTEM)
        user_msg = HumanMessage(content=GRADE_USER.format(question=state["refined_query"], content=doc.page_content))
        prompt = ChatPromptTemplate.from_messages([sys_msg, user_msg])

        # _grade is redefined each iteration so it closes over the current `prompt`
        @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=8))
        def _grade():
            return (prompt | structured_llm).invoke({})

        result = _grade()
        if result.score.strip().lower() == "yes":
            relevant.append(doc)

    return {"relevant_docs": relevant, "ready_for_response": len(relevant) > 0}


def tweak_question(state: AgentState, deps: Deps) -> dict:
    """Refine the query when retrieval found nothing useful."""
    sys_msg = SystemMessage(content=TWEAK_SYSTEM)
    user_msg = HumanMessage(content=state["refined_query"])
    response = _llm_call(deps.llm, [sys_msg, user_msg])
    return {
        "refined_query": response.content.strip(),
        "refinement_attempts": state.get("refinement_attempts", 0) + 1,
    }


def generate(state: AgentState, deps: Deps) -> dict:
    """Generate a grounded answer from relevant docs or web snippets."""
    relevant = state.get("relevant_docs") or []
    retrieved = state.get("retrieved_docs") or []

    # Pad with ungraded retrieved docs when the grader was too aggressive
    if not state.get("used_web_search") and len(relevant) < 3:
        seen = {id(d) for d in relevant}  # identity-based dedup, not content
        for d in retrieved:
            if id(d) not in seen:
                relevant.append(d)
                seen.add(id(d))

    context = "\n\n".join(
        f"[Source: {d.metadata.get('filename', d.metadata.get('source', 'unknown'))}]\n{d.page_content}"
        for d in relevant
    )

    if state.get("used_web_search"):
        chain = WEB_GENERATE_PROMPT | deps.llm
        response = chain.invoke({"context": context, "question": state["refined_query"]})
    else:
        long_term = state.get("long_term_context", "")
        lt_block = f"User context from previous sessions:\n{long_term}\n" if long_term else ""
        chain = GENERATE_PROMPT | deps.llm
        response = chain.invoke({
            "long_term_context": lt_block,
            "context": context,
            "question": state["refined_query"],
        })

    return {"messages": [AIMessage(content=response.content.strip())]}


_VOWELS = set("aeiouAEIOU")

def web_search(state: AgentState, deps: Deps) -> dict:
    """DuckDuckGo fallback when corpus retrieval + retry both fail."""
    query = state["refined_query"]
    words = query.split()
    alpha_chars = sum(c.isalpha() for c in query)
    has_vowel_word = any(any(c in _VOWELS for c in w) for w in words)
    # skip web call for keyboard mash / single-token gibberish
    if len(words) < 2 or alpha_chars < 4 or not has_vowel_word:
        return {"relevant_docs": [], "used_web_search": True}
    results = deps.web_searcher.search(query)
    return {"relevant_docs": results, "used_web_search": True}


def fallback_response(state: AgentState, deps: Deps) -> dict:
    """Return a graceful 'not found' message."""
    return {"messages": [AIMessage(content="I'm sorry, I couldn't find relevant information to answer your question. Try rephrasing or ask something else.")]}
