"""Tokenization payloads for theta-side RAG likelihood."""

from __future__ import annotations

from typing import Any

import torch

from verl_tool.bilevel_rag.rag.events import BilevelEvent, build_likelihood_rows


def _position_ids(attention_mask: list[int]) -> list[int]:
    out = []
    pos = 0
    for value in attention_mask:
        if value:
            out.append(pos)
            pos += 1
        else:
            out.append(0)
    return out


def _doc_to_information(doc_text: str) -> str:
    title = doc_text.split("\n")[0] if doc_text else "No title"
    body = "\n".join(doc_text.split("\n")[1:]) if doc_text else "No content"
    return f"\n\n<information>Doc 1(Title: {title}) {body}</information>\n\n"


ANSWER_TARGET_FORMAT = "search_r1_spaced"


def format_answer_target(gold: Any, answer_format: str = ANSWER_TARGET_FORMAT) -> str:
    """Render the answer string whose tokens define log p_theta(y | h, d)."""

    if answer_format == "search_r1_spaced":
        return f"<answer> {gold} </answer>"
    if answer_format == "compact":
        return f"<answer>{gold}</answer>"
    raise ValueError(f"Unsupported answer_format: {answer_format}")


def build_theta_payload_from_rows(
    *,
    tokenizer: Any,
    rows: dict[str, list[Any]],
    max_length: int,
    log_q_penalty: list[float] | None = None,
    log_q_rag: list[float] | None = None,
    event_weights: dict[str, float] | None = None,
    micro_batch_size: int = 1,
    answer_format: str = ANSWER_TARGET_FORMAT,
) -> dict[str, Any]:
    input_ids = []
    attention_masks = []
    target_masks = []

    for prefix, doc, gold in zip(
        rows["prefix_texts"], rows["doc_texts"], rows["gold_answers"], strict=True
    ):
        context = str(prefix) + _doc_to_information(str(doc))
        target = format_answer_target(gold, answer_format=answer_format)
        context_ids = tokenizer.encode(context, add_special_tokens=False)
        target_ids = tokenizer.encode(target, add_special_tokens=False)
        # Keep the answer target intact when truncating long prefixes.
        available_context = max(max_length - len(target_ids), 1)
        context_ids = context_ids[-available_context:]
        ids = context_ids + target_ids
        target_mask = [0] * len(context_ids) + [1] * len(target_ids)
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        if len(ids) < max_length:
            pad = [pad_id] * (max_length - len(ids))
            ids = ids + pad
            target_mask = target_mask + [0] * len(pad)
        else:
            ids = ids[:max_length]
            target_mask = target_mask[:max_length]
        attention_mask = [0 if idx == pad_id and tm == 0 and pos >= len(context_ids) + len(target_ids) else 1 for pos, (idx, tm) in enumerate(zip(ids, target_mask, strict=True))]
        input_ids.append(ids)
        attention_masks.append(attention_mask)
        target_masks.append(target_mask)

    payload: dict[str, Any] = {
        "input_ids": input_ids,
        "attention_mask": attention_masks,
        "position_ids": [_position_ids(mask) for mask in attention_masks],
        "target_mask": target_masks,
        "event_ids": [str(x) for x in rows["event_ids"]],
        "candidate_ranks": [int(x) for x in rows["candidate_ranks"]],
        "micro_batch_size": micro_batch_size,
    }
    if log_q_penalty is not None:
        payload["log_q_penalty"] = [float(x) for x in log_q_penalty]
    if log_q_rag is not None:
        payload["log_q_rag"] = [float(x) for x in log_q_rag]
    if event_weights is not None:
        payload["event_weights"] = {str(k): float(v) for k, v in event_weights.items()}
    return payload


def build_theta_payload_from_events(
    *,
    tokenizer: Any,
    events: list[BilevelEvent],
    max_length: int,
    log_q_penalty: list[float] | None = None,
    log_q_rag: list[float] | None = None,
    micro_batch_size: int = 1,
    answer_format: str = ANSWER_TARGET_FORMAT,
) -> dict[str, Any]:
    rows = build_likelihood_rows(events)
    return build_theta_payload_from_rows(
        tokenizer=tokenizer,
        rows=rows,
        max_length=max_length,
        log_q_penalty=log_q_penalty,
        log_q_rag=log_q_rag,
        event_weights={event.event_id: event.weight for event in events},
        micro_batch_size=micro_batch_size,
        answer_format=answer_format,
    )


def tensor_to_list(value: torch.Tensor) -> list[float]:
    return [float(x) for x in value.detach().cpu().reshape(-1).tolist()]

