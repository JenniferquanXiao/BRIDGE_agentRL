"""Extraction and shaping of bilevel retrieval events from verl DataProto batches."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field, replace
from math import isfinite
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
                        prefix_text=str(event_dict.get("prefix_text", event_dict.get("bilevel_prefix_text", ""))),
                        question=str(event_dict.get("question", non_tensor_row.get("extra_info", {}).get("question", ""))),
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


def _safe_mean(values: list[float]) -> float:
    finite = [float(value) for value in values if isfinite(float(value))]
    if not finite:
        return 0.0
    return float(sum(finite) / len(finite))


def _safe_min(values: list[float]) -> float:
    finite = [float(value) for value in values if isfinite(float(value))]
    if not finite:
        return 0.0
    return float(min(finite))


def _safe_max(values: list[float]) -> float:
    finite = [float(value) for value in values if isfinite(float(value))]
    if not finite:
        return 0.0
    return float(max(finite))


def summarize_bilevel_events(
    events: list[BilevelEvent],
    *,
    raw_event_count: int | None = None,
    raw_candidate_count: int | None = None,
    rollout_row_count: int | None = None,
) -> dict[str, float]:
    """Return W&B-friendly scalar diagnostics for retrieval-side training."""

    event_count = len(events)
    raw_events = event_count if raw_event_count is None else int(raw_event_count)
    candidates = sum(len(event.faiss_indices) for event in events)
    raw_candidates = candidates if raw_candidate_count is None else int(raw_candidate_count)
    rollout_rows = 0 if rollout_row_count is None else int(rollout_row_count)
    event_rows = {int(event.row_idx) for event in events}
    event_trajectories = {event.trajectory_id for event in events if event.trajectory_id}
    doc_ids = [doc_id for event in events for doc_id in event.doc_ids if doc_id]
    selected_ranks = [float(event.selected_rank) for event in events]
    advantages = [float(event.advantage) for event in events]
    weights = [float(event.weight) for event in events]
    query_chars = [float(len(event.query)) for event in events]
    prefix_chars = [float(len(event.prefix_text)) for event in events]
    gold_counts = [float(len(event.gold_answers)) for event in events]

    selected_scores: list[float] = []
    top_scores: list[float] = []
    selected_old_logprobs: list[float] = []
    for event in events:
        if event.scores:
            top_scores.append(float(event.scores[0]))
        if 0 <= event.selected_rank < len(event.scores):
            selected_scores.append(float(event.scores[event.selected_rank]))
        if 0 <= event.selected_rank < len(event.old_logprobs):
            selected_old_logprobs.append(float(event.old_logprobs[event.selected_rank]))

    return {
        "bilevel/raw_event_count": float(raw_events),
        "bilevel/num_events": float(event_count),
        "bilevel/raw_candidate_count": float(raw_candidates),
        "bilevel/candidate_count": float(candidates),
        "bilevel/rollout_row_count": float(rollout_rows),
        "bilevel/event_row_count": float(len(event_rows)),
        "bilevel/event_trajectory_count": float(len(event_trajectories)),
        "bilevel/event_row_frac": float(len(event_rows) / rollout_rows) if rollout_rows > 0 else 0.0,
        "bilevel/events_per_rollout_row": float(event_count / rollout_rows) if rollout_rows > 0 else 0.0,
        "bilevel/events_dropped_by_truncation": float(max(raw_events - event_count, 0)),
        "bilevel/event_truncation_frac": float(max(raw_events - event_count, 0) / raw_events) if raw_events > 0 else 0.0,
        "bilevel/candidates_per_event": float(candidates / event_count) if event_count > 0 else 0.0,
        "bilevel/raw_candidates_per_raw_event": float(raw_candidates / raw_events) if raw_events > 0 else 0.0,
        "bilevel/selected_rank_mean": _safe_mean(selected_ranks),
        "bilevel/selected_rank_max": _safe_max(selected_ranks),
        "bilevel/selected_rank0_frac": (
            float(sum(1 for rank in selected_ranks if rank == 0.0) / event_count) if event_count > 0 else 0.0
        ),
        "bilevel/advantage_mean": _safe_mean(advantages),
        "bilevel/advantage_min": _safe_min(advantages),
        "bilevel/advantage_max": _safe_max(advantages),
        "bilevel/advantage_abs_mean": _safe_mean([abs(value) for value in advantages]),
        "bilevel/advantage_positive_frac": (
            float(sum(1 for value in advantages if value > 0.0) / event_count) if event_count > 0 else 0.0
        ),
        "bilevel/event_weight_mean": _safe_mean(weights),
        "bilevel/event_weight_max": _safe_max(weights),
        "bilevel/query_chars_mean": _safe_mean(query_chars),
        "bilevel/prefix_chars_mean": _safe_mean(prefix_chars),
        "bilevel/gold_answer_count_mean": _safe_mean(gold_counts),
        "bilevel/doc_id_unique_frac": float(len(set(doc_ids)) / len(doc_ids)) if doc_ids else 0.0,
        "bilevel/retriever_score_top0_mean": _safe_mean(top_scores),
        "bilevel/retriever_score_selected_mean": _safe_mean(selected_scores),
        "bilevel/old_logprob_selected_mean": _safe_mean(selected_old_logprobs),
    }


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
