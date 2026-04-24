"""Dispatch document loading by file extension.
Returns a flat list of LangChain Documents for any supported file.
"""
from __future__ import annotations

from pathlib import Path

from langchain_core.documents import Document
from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader,
    UnstructuredExcelLoader,
    CSVLoader,
    TextLoader,
)

# Map extension → loader class (or factory callable)
_LOADER_MAP: dict[str, type] = {
    ".pdf":  PyPDFLoader,
    ".docx": Docx2txtLoader,
    ".doc":  Docx2txtLoader,
    ".xlsx": UnstructuredExcelLoader,
    ".xls":  UnstructuredExcelLoader,
    ".csv":  CSVLoader,
    ".txt":  TextLoader,
    ".md":   TextLoader,
}


def load_file(path: Path) -> list[Document]:
    """Load a single file and return its pages/sections as Documents."""
    ext = path.suffix.lower()
    loader_cls = _LOADER_MAP.get(ext)
    if loader_cls is None:
        print(f"  [skip] unsupported extension: {path.name}")
        return []

    try:
        loader = loader_cls(str(path))
        docs = loader.load()
        for doc in docs:
            doc.metadata.setdefault("source", str(path))  # some loaders already set this; don't overwrite
            doc.metadata["filename"] = path.name
        return docs
    except Exception as exc:  # noqa: BLE001
        print(f"  [error] could not load {path.name}: {exc}")
        return []


def load_directory(root: Path) -> list[Document]:
    """Recursively load all supported files under root."""
    docs: list[Document] = []
    supported = set(_LOADER_MAP.keys())
    files = sorted(f for f in root.rglob("*") if f.is_file() and f.suffix.lower() in supported)
    print(f"Found {len(files)} supported file(s) under {root}")
    for f in files:
        print(f"  Loading {f.relative_to(root)} …")
        docs.extend(load_file(f))
    return docs
