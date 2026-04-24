"""Persistent Chroma operations: upsert, wipe, retriever factory."""
from __future__ import annotations

import hashlib

from langchain_core.documents import Document

from src.config.llm import get_vector_store
from src.config.settings import settings


def _content_id(doc: Document) -> str:
    """Stable ID derived from content — makes upserts idempotent."""
    return hashlib.md5(doc.page_content.encode()).hexdigest()


def upsert_chunks(chunks: list[Document], collection: str = "rag_docs") -> None:
    """Add chunks to Chroma; skip any chunk whose ID already exists."""
    store = get_vector_store(collection)

    ids = [_content_id(c) for c in chunks]
    existing = set(store._collection.get(ids=ids)["ids"])  # _collection is the raw chromadb Collection
    new_chunks = [c for c, cid in zip(chunks, ids) if cid not in existing]
    new_ids = [cid for cid, c in zip(ids, chunks) if cid not in existing]

    if not new_chunks:
        print("All chunks already indexed — nothing to add.")
        return

    batch_size = 5000  # Chroma's hard limit is 5461; stay under it
    for i in range(0, len(new_chunks), batch_size):
        store.add_documents(new_chunks[i:i + batch_size], ids=new_ids[i:i + batch_size])
        print(f"  Upserted batch {i // batch_size + 1} ({min(i + batch_size, len(new_chunks))}/{len(new_chunks)} chunks)")

    print(f"Upserted {len(new_chunks)} new chunk(s) (skipped {len(chunks) - len(new_chunks)} duplicate(s))")


def wipe_collection(collection: str = "rag_docs") -> None:
    """Delete and recreate the collection (used by --rebuild)."""
    import chromadb
    settings.vector_db_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(settings.vector_db_dir))
    client.delete_collection(collection)
    print(f"Collection '{collection}' wiped.")


def get_retriever(collection: str = "rag_docs"):
    """Return a configured LangChain retriever."""
    store = get_vector_store(collection)
    return store.as_retriever(search_kwargs={"k": settings.top_k})
