"""JSONL snapshots of bilevel retrieval events for offline analysis."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from verl_tool.bilevel_rag.rag.events import BilevelEvent


def _pick(values: list[Any], index: int, default: Any) -> Any:
    if index < len(values):
        return values[index]
    return default


def _truncate(text: Any, max_chars: int) -> tuple[str, bool]:
    value = "" if text is None else str(text)
    if max_chars is None or max_chars < 0 or len(value) <= max_chars:
        return value, False
    return value[:max_chars] + "...[truncated]", True


def _title_from_contents(contents: str) -> str:
    for line in contents.splitlines():
        line = line.strip()
        if line:
            return line
    return ""


def event_to_audit_row(
    event: BilevelEvent,
    *,
    global_step: int,
    event_index: int,
    content_chars: int = 2048,
    prefix_chars: int = 1024,
) -> dict[str, Any]:
    """Convert one retrieval event into a compact, document-bearing JSON row."""

    prefix_text, prefix_truncated = _truncate(event.prefix_text, prefix_chars)
    candidates = []
    n_candidates = max(
        len(event.contents),
        len(event.doc_ids),
        len(event.faiss_indices),
        len(event.scores),
        len(event.old_logprobs),
    )
    for rank in range(n_candidates):
        contents = str(_pick(event.contents, rank, ""))
        contents_out, contents_truncated = _truncate(contents, content_chars)
        candidates.append(
            {
                "rank": rank,
                "selected": rank == event.selected_rank,
                "doc_id": str(_pick(event.doc_ids, rank, "")),
                "faiss_index": int(_pick(event.faiss_indices, rank, -1)),
                "score": float(_pick(event.scores, rank, 0.0)),
                "old_logprob": float(_pick(event.old_logprobs, rank, 0.0)),
                "title": _title_from_contents(contents),
                "contents": contents_out,
                "contents_num_chars": len(contents),
                "contents_truncated": contents_truncated,
            }
        )

    return {
        "global_step": int(global_step),
        "event_index": int(event_index),
        "event_id": event.event_id,
        "trajectory_id": event.trajectory_id,
        "row_idx": int(event.row_idx),
        "turn_id": int(event.turn_id),
        "query": event.query,
        "question": event.question,
        "gold_answers": event.gold_answers,
        "selected_rank": int(event.selected_rank),
        "advantage": float(event.advantage),
        "weight": float(event.weight),
        "prefix_text": prefix_text,
        "prefix_num_chars": len(event.prefix_text),
        "prefix_truncated": prefix_truncated,
        "candidates": candidates,
    }


def write_retrieval_audit(
    events: list[BilevelEvent],
    path: str | os.PathLike[str],
    *,
    global_step: int,
    max_events: int = 0,
    content_chars: int = 2048,
    prefix_chars: int = 1024,
) -> int:
    """Write retrieval event rows to JSONL and return the number of rows."""

    selected_events = events if max_events <= 0 else events[:max_events]
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_name(output_path.name + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        for event_index, event in enumerate(selected_events):
            row = event_to_audit_row(
                event,
                global_step=global_step,
                event_index=event_index,
                content_chars=content_chars,
                prefix_chars=prefix_chars,
            )
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    os.replace(tmp_path, output_path)
    return len(selected_events)
