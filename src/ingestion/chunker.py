"""Split Documents into fixed-size overlapping chunks."""
from __future__ import annotations

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config.settings import settings


def chunk_documents(docs: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        add_start_index=True,  # adds 'start_index' to metadata for citation context
    )
    chunks = splitter.split_documents(docs)
    print(f"Chunked {len(docs)} document(s) → {len(chunks)} chunk(s)")
    return chunks
