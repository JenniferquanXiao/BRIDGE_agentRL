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


def _pad_id(tokenizer: Any) -> int:
    return tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id


def build_unpadded_theta_payload_from_rows(
    *,
    tokenizer: Any,
    rows: dict[str, list[Any]],
    max_length: int,
    micro_batch_size: int = 1,
    answer_format: str = ANSWER_TARGET_FORMAT,
) -> dict[str, Any]:
    """Build exact, unpadded likelihood rows with cached component tokenization.

    This preserves the previous tokenization semantics: the rollout prefix plus one
    information block is tokenized as one context string, and the answer target is
    tokenized separately before concatenation.
    """

    input_ids: list[list[int]] = []
    row_lengths: list[int] = []
    target_lengths: list[int] = []
    row_truncated: list[float] = []
    context_cache: dict[tuple[str, str], list[int]] = {}
    target_cache: dict[tuple[str, str], list[int]] = {}

    for prefix, doc, gold in zip(
        rows["prefix_texts"], rows["doc_texts"], rows["gold_answers"], strict=True
    ):
        prefix_text = str(prefix)
        doc_text = str(doc)
        gold_text = str(gold)
        context_key = (prefix_text, doc_text)
        context_ids = context_cache.get(context_key)
        if context_ids is None:
            context = prefix_text + _doc_to_information(doc_text)
            context_ids = tokenizer.encode(context, add_special_tokens=False)
            context_cache[context_key] = context_ids

        target_key = (gold_text, answer_format)
        target_ids = target_cache.get(target_key)
        if target_ids is None:
            target = format_answer_target(gold_text, answer_format=answer_format)
            target_ids = tokenizer.encode(target, add_special_tokens=False)
            target_cache[target_key] = target_ids

        original_context_len = len(context_ids)
        target_len = len(target_ids)
        available_context = max(max_length - target_len, 1)
        trimmed_context_ids = context_ids[-available_context:]
        full_ids = trimmed_context_ids + target_ids
        was_truncated = original_context_len > len(trimmed_context_ids) or len(full_ids) > max_length
        ids = full_ids[:max_length]
        kept_context_len = min(len(trimmed_context_ids), len(ids))
        kept_target_len = max(len(ids) - kept_context_len, 0)
        input_ids.append(ids)
        row_lengths.append(len(ids))
        target_lengths.append(kept_target_len)
        row_truncated.append(float(was_truncated))

    return {
        "input_ids": input_ids,
        "row_lengths": row_lengths,
        "target_lengths": target_lengths,
        "row_truncated": row_truncated,
        "event_ids": [str(x) for x in rows["event_ids"]],
        "candidate_ranks": [int(x) for x in rows["candidate_ranks"]],
        "micro_batch_size": micro_batch_size,
        "pad_id": int(_pad_id(tokenizer)),
        "unpadded": True,
    }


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
    unpadded = build_unpadded_theta_payload_from_rows(
        tokenizer=tokenizer,
        rows=rows,
        max_length=max_length,
        micro_batch_size=micro_batch_size,
        answer_format=answer_format,
    )
    pad_id = int(unpadded["pad_id"])
    input_ids = []
    attention_masks = []
    target_masks = []

    for ids, row_len, target_len in zip(
        unpadded["input_ids"], unpadded["row_lengths"], unpadded["target_lengths"], strict=True
    ):
        pad = [pad_id] * (max_length - len(ids))
        padded_ids = ids + pad
        attention_mask = [1] * row_len + [0] * len(pad)
        target_start = max(row_len - target_len, 0)
        target_mask = [1 if target_start <= pos < row_len else 0 for pos in range(max_length)]
        input_ids.append(padded_ids)
        attention_masks.append(attention_mask)
        target_masks.append(target_mask)

    payload: dict[str, Any] = {
        "input_ids": input_ids,
        "attention_mask": attention_masks,
        "position_ids": [_position_ids(mask) for mask in attention_masks],
        "target_mask": target_masks,
        "row_lengths": unpadded["row_lengths"],
        "target_lengths": unpadded["target_lengths"],
        "row_truncated": unpadded["row_truncated"],
        "event_ids": unpadded["event_ids"],
        "candidate_ranks": unpadded["candidate_ranks"],
        "micro_batch_size": micro_batch_size,
        "pad_id": pad_id,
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
