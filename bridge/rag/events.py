"""Extraction and shaping of bilevel retrieval events from verl DataProto batches."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import torch


@dataclass
class BilevelEvent:
    event_id: str
    row_idx: int
    trajectory_id: str
    turn_id: int
    query: str
    prefix_text: str
    question: str
    gold_answers: list[str]
    selected_rank: int
    doc_ids: list[str]
    faiss_indices: list[int]
    contents: list[str]
    scores: list[float]
    old_logprobs: list[float]
    weight: float = 1.0
    advantage: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def normalize_gold_answers(value: Any) -> list[str]:
    if isinstance(value, dict):
        value = value.get("target", value.get("answer", value.get("answers", [])))
    answers = _as_list(value)
    out = []
    for answer in answers:
        if isinstance(answer, np.ndarray):
            out.extend(normalize_gold_answers(answer.tolist()))
        elif answer is not None:
            out.append(str(answer))
    return out


def extract_ground_truth(non_tensor_row: dict[str, Any]) -> list[str]:
    reward_model = non_tensor_row.get("reward_model")
    if isinstance(reward_model, dict) and "ground_truth" in reward_model:
        return normalize_gold_answers(reward_model["ground_truth"])
    if "ground_truth" in non_tensor_row:
        return normalize_gold_answers(non_tensor_row["ground_truth"])
    if "golden_answers" in non_tensor_row:
        return normalize_gold_answers(non_tensor_row["golden_answers"])
    return []


def trajectory_scalar(row_idx: int, batch: Any) -> float:
    """Prefer masked mean advantage; fallback to summed token reward."""

    if "advantages" in batch.batch and "response_mask" in batch.batch:
        adv = batch.batch["advantages"][row_idx].detach().float()
        mask = batch.batch["response_mask"][row_idx].detach().float()
        denom = mask.sum().clamp_min(1.0)
        return float((adv * mask).sum().cpu() / denom.cpu())
    if "token_level_rewards" in batch.batch:
        return float(batch.batch["token_level_rewards"][row_idx].detach().float().sum().cpu())
    if "token_level_scores" in batch.batch:
        return float(batch.batch["token_level_scores"][row_idx].detach().float().sum().cpu())
    return 0.0


def extract_bilevel_events(batch: Any, max_gold_answers: int = 4) -> list[BilevelEvent]:
    """Collect all valid bilevel retrieval events from a DataProto batch."""

    raw_infos = batch.non_tensor_batch.get("tool_interact_info")
    if raw_infos is None:
        return []

    events: list[BilevelEvent] = []
    for row_idx, raw_info in enumerate(_as_list(raw_infos)):
        non_tensor_row = {k: v[row_idx] for k, v in batch.non_tensor_batch.items() if len(v) > row_idx}
        gold_answers = extract_ground_truth(non_tensor_row)[:max_gold_answers]
        if not gold_answers:
            continue
        infos = _as_list(raw_info)
        for info_idx, info in enumerate(infos):
            if not isinstance(info, dict):
                continue
            event_dicts = info.get("bilevel_events", [])
            for event_dict in _as_list(event_dicts):
                if not isinstance(event_dict, dict):
                    continue
                faiss_indices = [int(x) for x in _as_list(event_dict.get("faiss_indices"))]
                contents = [str(x) for x in _as_list(event_dict.get("contents"))]
                if not faiss_indices or not contents:
                    continue
                event_id = str(
                    event_dict.get(
                        "event_id",
                        f"{event_dict.get('trajectory_id', info.get('trajectory_id', row_idx))}:{info_idx}",
                    )
                )
                events.append(
                    BilevelEvent(
                        event_id=event_id,
                        row_idx=row_idx,
                        trajectory_id=str(event_dict.get("trajectory_id", info.get("trajectory_id", ""))),
                        turn_id=int(event_dict.get("turn_id", info_idx)),
                        query=str(event_dict.get("query", "")),
                        prefix_text=str(
                            event_dict.get("prefix_text", event_dict.get("bilevel_prefix_text", ""))
                        ),
                        question=str(
                            event_dict.get(
                                "question", non_tensor_row.get("extra_info", {}).get("question", "")
                            )
                        ),
                        gold_answers=gold_answers,
                        selected_rank=int(event_dict.get("selected_rank", 0)),
                        doc_ids=[str(x) for x in _as_list(event_dict.get("doc_ids"))],
                        faiss_indices=faiss_indices,
                        contents=contents,
                        scores=[float(x) for x in _as_list(event_dict.get("scores"))],
                        old_logprobs=[float(x) for x in _as_list(event_dict.get("old_logprobs"))],
                        advantage=trajectory_scalar(row_idx, batch),
                        extra={"source_info": info},
                    )
                )

    counts = Counter(event.trajectory_id for event in events)
    for event in events:
        event.weight = 1.0 / max(counts[event.trajectory_id], 1)
    return events


def truncate_bilevel_events(events: list[BilevelEvent], internal_topk: int) -> list[BilevelEvent]:
    """Keep only the scheduled candidate prefix used by eta/RAG optimization."""

    if internal_topk <= 0:
        raise ValueError("internal_topk must be positive")

    truncated = []
    for event in events:
        limit = min(internal_topk, len(event.faiss_indices), len(event.contents))
        if limit <= 0 or event.selected_rank >= limit:
            continue
        truncated.append(
            replace(
                event,
                doc_ids=event.doc_ids[:limit],
                faiss_indices=event.faiss_indices[:limit],
                contents=event.contents[:limit],
                scores=event.scores[:limit],
                old_logprobs=event.old_logprobs[:limit],
            )
        )
    return truncated


def build_likelihood_rows(events: list[BilevelEvent]) -> dict[str, list[Any]]:
    """Flatten events into event/candidate/gold rows for theta likelihood."""

    rows: dict[str, list[Any]] = {
        "event_ids": [],
        "candidate_ranks": [],
        "prefix_texts": [],
        "doc_texts": [],
        "gold_answers": [],
    }
    for event in events:
        for rank, doc_text in enumerate(event.contents):
            for gold_answer in event.gold_answers:
                rows["event_ids"].append(event.event_id)
                rows["candidate_ranks"].append(rank)
                rows["prefix_texts"].append(event.prefix_text)
                rows["doc_texts"].append(doc_text)
                rows["gold_answers"].append(gold_answer)
    return rows


def event_weights(events: list[BilevelEvent], device: torch.device | None = None) -> torch.Tensor:
    return torch.tensor([event.weight for event in events], dtype=torch.float32, device=device)
