"""Pure retrieval metadata helpers."""

from __future__ import annotations

from typing import Any


def canonical_doc_id(doc: dict[str, Any], faiss_index: int) -> str:
    for key in ("id", "_id", "doc_id"):
        value = doc.get(key)
        if value not in (None, ""):
            return str(value)
    return f"faiss:{int(faiss_index)}"


def content_from_doc(doc: dict[str, Any]) -> str:
    return str(doc.get("contents", doc.get("text", "")))

