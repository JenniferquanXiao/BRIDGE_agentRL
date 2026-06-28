from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from verl_tool.bilevel_rag.rag.events import BilevelEvent, truncate_bilevel_events
from verl_tool.bilevel_rag.retrieval.metadata import content_from_doc


@dataclass(frozen=True)
class ValidationExample:
    input_text: str
    output_text: str
    reward: float
    score: float
    step: int


def _audit_path(config: dict[str, Any], step: int) -> Path:
    return Path(config["run"]["retrieval_audit_dir"]) / f"global_step_{int(step)}.jsonl"


def _validation_path(config: dict[str, Any], step: int) -> Path:
    return Path(config["run"]["validation_dump_dir"]) / f"{int(step)}.jsonl"


def _event_from_audit_row(row: dict[str, Any]) -> BilevelEvent:
    candidates = list(row.get("candidates", []))
    return BilevelEvent(
        event_id=str(row.get("event_id", "")),
        row_idx=int(row.get("row_idx", row.get("event_index", 0))),
        trajectory_id=str(row.get("trajectory_id", "")),
        turn_id=int(row.get("turn_id", 0)),
        query=str(row.get("query", "")),
        prefix_text=str(row.get("prefix_text", "")),
        question=str(row.get("question", "")),
        gold_answers=[str(x) for x in row.get("gold_answers", [])],
        selected_rank=int(row.get("selected_rank", 0)),
        doc_ids=[str(c.get("doc_id", "")) for c in candidates],
        faiss_indices=[int(c.get("faiss_index", -1)) for c in candidates],
        contents=[str(c.get("contents", "")) for c in candidates],
        scores=[float(c.get("score", 0.0)) for c in candidates],
        old_logprobs=[float(c.get("old_logprob", 0.0)) for c in candidates],
        weight=float(row.get("weight", 1.0)),
        advantage=float(row.get("advantage", 0.0)),
        extra={
            "audit_global_step": row.get("global_step"),
            "event_index": row.get("event_index"),
            "contents_truncated": [bool(c.get("contents_truncated", False)) for c in candidates],
            "prefix_truncated": bool(row.get("prefix_truncated", False)),
        },
    )


def _sample_rows(rows: list[Any], *, limit: int, seed: int) -> list[Any]:
    if limit <= 0 or len(rows) <= limit:
        return rows
    rng = random.Random(seed)
    indices = sorted(rng.sample(range(len(rows)), limit))
    return [rows[i] for i in indices]


def _reservoir_sample_jsonl(path: Path, *, limit: int, seed: int, parser):
    rng = random.Random(seed)
    sample = []
    total = 0
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            total += 1
            item = parser(json.loads(line))
            if limit <= 0:
                sample.append(item)
            elif len(sample) < limit:
                sample.append(item)
            else:
                replace_idx = rng.randrange(total)
                if replace_idx < limit:
                    sample[replace_idx] = item
    return sample, total


def load_audit_events(
    config: dict[str, Any],
    *,
    step: int,
    max_events: int,
    seed: int,
    internal_topk: int,
) -> tuple[list[BilevelEvent], dict[str, Any]]:
    path = _audit_path(config, step)
    if not path.exists():
        raise FileNotFoundError(f"Retrieval audit file not found: {path}")
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    sampled = _sample_rows(rows, limit=max_events, seed=seed)
    events = [_event_from_audit_row(row) for row in sampled]
    if internal_topk > 0:
        events = truncate_bilevel_events(events, internal_topk=internal_topk)
    if not events:
        raise ValueError(f"No usable events loaded from {path}")
    truncated_candidates = sum(
        sum(bool(x) for x in event.extra.get("contents_truncated", [])) for event in events
    )
    total_candidates = sum(len(event.contents) for event in events)
    meta = {
        "path": str(path),
        "source_rows": len(rows),
        "loaded_events": len(events),
        "internal_topk": int(internal_topk),
        "candidate_count": int(total_candidates),
        "candidate_truncated_fraction": float(truncated_candidates / max(total_candidates, 1)),
        "nonzero_advantage_events": int(sum(abs(event.advantage) > 1e-12 for event in events)),
    }
    return events, meta


def load_validation_examples(
    config: dict[str, Any],
    *,
    step: int,
    max_examples: int,
    seed: int,
) -> tuple[list[ValidationExample], dict[str, Any]]:
    path = _validation_path(config, step)
    if not path.exists():
        raise FileNotFoundError(f"Validation dump file not found: {path}")
    def parse(row: dict[str, Any]) -> ValidationExample:
        return ValidationExample(
            input_text=str(row.get("input", "")),
            output_text=str(row.get("output", "")),
            reward=float(row.get("reward", row.get("score", 0.0))),
            score=float(row.get("score", row.get("reward", 0.0))),
            step=int(row.get("step", step)),
        )

    examples, total = _reservoir_sample_jsonl(path, limit=max_examples, seed=seed, parser=parse)
    meta = {"path": str(path), "source_rows": total, "loaded_examples": len(examples)}
    return examples, meta


def _iter_corpus_lines(corpus_path: str):
    import tarfile

    path = Path(corpus_path)
    if tarfile.is_tarfile(path):
        with tarfile.open(path, "r:*") as tar:
            members = [m for m in tar.getmembers() if m.isfile()]
            jsonl_members = [m for m in members if m.name.endswith(".jsonl")]
            member = jsonl_members[0] if jsonl_members else members[0]
            extracted = tar.extractfile(member)
            if extracted is None:
                raise FileNotFoundError(f"Could not extract corpus member from tar: {member.name}")
            with extracted:
                for raw_line in extracted:
                    yield raw_line.decode("utf-8", errors="replace")
        return
    with path.open("r", encoding="utf-8", errors="replace") as f:
        yield from f


def _load_corpus_docs_by_index(corpus_path: str, indices: list[int]) -> tuple[dict[int, str], dict[str, Any]]:
    wanted = sorted({int(idx) for idx in indices if int(idx) >= 0})
    wanted_set = set(wanted)
    if not wanted:
        return {}, {"unique_indices": 0, "max_index": -1, "malformed_requested": 0, "missing_indices": 0}
    max_index = wanted[-1]
    docs: dict[int, str] = {}
    malformed_requested = 0
    for line_idx, line in enumerate(_iter_corpus_lines(corpus_path)):
        if line_idx > max_index or len(docs) == len(wanted_set):
            break
        if line_idx not in wanted_set:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            malformed_requested += 1
            continue
        docs[line_idx] = content_from_doc(row)
    missing = len(wanted_set) - len(docs)
    return docs, {
        "unique_indices": len(wanted_set),
        "max_index": int(max_index),
        "malformed_requested": int(malformed_requested),
        "missing_indices": int(missing),
    }


def hydrate_event_docs_from_corpus(events: list[BilevelEvent], corpus_path: str) -> dict[str, Any]:
    """Replace audit-truncated candidate text with full corpus text by FAISS index.

    The Search-R1 corpus file here is tar-wrapped JSONL and may contain malformed
    rows that break Arrow/datasets ingestion. We only parse requested line numbers,
    matching the retrieval server's `corpus[int(faiss_index)]` behavior.
    """

    unique_indices = sorted({int(idx) for event in events for idx in event.faiss_indices if int(idx) >= 0})
    doc_text, lookup_meta = _load_corpus_docs_by_index(corpus_path, unique_indices)
    replaced = 0
    for event in events:
        contents = list(event.contents)
        for rank, faiss_idx in enumerate(event.faiss_indices):
            text = doc_text.get(int(faiss_idx))
            if rank < len(contents) and text is not None:
                contents[rank] = text
                replaced += 1
        event.contents = contents
        event.extra["docs_hydrated_from_corpus"] = True
    return {
        "hydrated": True,
        "corpus_path": str(corpus_path),
        "candidate_texts_replaced": replaced,
        **lookup_meta,
    }


def write_subset_manifest(path: Path, *, events_meta: dict[str, Any], validation_meta: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump({"events": events_meta, "validation": validation_meta}, f, indent=2, sort_keys=True)
