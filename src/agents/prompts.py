"""All prompt templates in one place — never inline them in node functions."""
from langchain_core.prompts import PromptTemplate

REPHRASE_SYSTEM = (
    "You are a helpful assistant that rephrases the user's question into a "
    "complete, standalone question optimised for document retrieval. "
    "Preserve the user's intent exactly. Output only the rephrased question."
)

GRADE_SYSTEM = """\
You are a grader assessing whether a retrieved document chunk is relevant to \
the user's question. Answer only "Yes" or "No"."""

GRADE_USER = "User question: {question}\n\nDocument chunk:\n{content}"

TWEAK_SYSTEM = (
    "You are a search-query optimizer. Slightly rephrase the query below to "
    "improve document retrieval results. Output only the rephrased query."
)

GENERATE_TEMPLATE = """\
You are a helpful, precise assistant. Answer the user's question based on the \
provided context. Synthesize a best-effort answer from whatever relevant \
information is present. Only say "I don't have enough information to answer \
that." if the context contains nothing at all related to the question.

{long_term_context}

Context:
{context}

Question: {question}
"""

GENERATE_PROMPT = PromptTemplate.from_template(GENERATE_TEMPLATE)

# web snippets are short blurbs — use a more permissive prompt than corpus generation
WEB_GENERATE_TEMPLATE = """\
You are a helpful assistant answering from live web search results.
Synthesize a clear, concise answer from the snippets below.
If the snippets genuinely contain no information related to the question, \
say "I couldn't find a clear answer online for that."

Web snippets:
{context}

Question: {question}
"""

WEB_GENERATE_PROMPT = PromptTemplate.from_template(WEB_GENERATE_TEMPLATE)
