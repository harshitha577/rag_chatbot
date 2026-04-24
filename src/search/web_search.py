"""DuckDuckGo web search wrapper — returns results as LangChain Documents."""
from __future__ import annotations

from langchain_core.documents import Document


class WebSearcher:
    def __init__(self, max_results: int = 5):
        self.max_results = max_results

    def search(self, query: str) -> list[Document]:
        try:
            from ddgs import DDGS
            with DDGS() as ddgs:
                results = list(ddgs.text(query, max_results=self.max_results))
        except Exception as exc:  # noqa: BLE001
            print(f"[web_search] DuckDuckGo error: {exc}")
            return []

        docs = []
        for r in results:
            content = f"{r.get('title', '')}\n{r.get('body', '')}"
            docs.append(Document(
                page_content=content,
                metadata={
                    "source": r.get("href", ""),
                    "filename": r.get("href", "web"),
                    "web_result": True,
                },
            ))
        return docs
