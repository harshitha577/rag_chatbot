"""End-to-end ingestion: load → chunk → embed → upsert.
Called by `python demo.py ingest [--rebuild]`.
"""
from __future__ import annotations

from pathlib import Path

from src.config.settings import settings
from src.ingestion.chunker import chunk_documents
from src.ingestion.loaders import load_directory, load_file
from src.ingestion.vectorstore import upsert_chunks, wipe_collection


def ingest_files(paths: list[Path]) -> dict:
    """Ingest a specific set of files (load → chunk → upsert).

    Used by the UI upload flow — does NOT wipe existing collection and only
    processes the paths passed in. Returns a stats dict for UI feedback.
    """
    stats = {"files": len(paths), "loaded_docs": 0, "chunks": 0, "errors": []}
    all_docs = []
    for p in paths:
        docs = load_file(p)
        if not docs:
            stats["errors"].append(p.name)
            continue
        all_docs.extend(docs)

    stats["loaded_docs"] = len(all_docs)
    if not all_docs:
        return stats

    chunks = chunk_documents(all_docs)
    stats["chunks"] = len(chunks)
    upsert_chunks(chunks)
    return stats


def run_ingest(rebuild: bool = False) -> int:
    print("=== RAG Ingestion Pipeline ===")

    if rebuild:
        print("--rebuild: wiping existing collection …")
        try:
            wipe_collection()
        except Exception:  # noqa: BLE001
            pass  # collection may not exist yet — that's fine

    root = settings.data_source_dir
    if not root.exists():
        print(f"ERROR: data_source directory not found at '{root}'. Create it and add documents.")
        return 1

    docs = load_directory(root)
    if not docs:
        print("No documents loaded. Add files to data_source/ and try again.")
        return 1

    chunks = chunk_documents(docs)
    upsert_chunks(chunks)

    print("=== Ingestion complete ===")
    return 0
