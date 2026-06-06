"""Small loss helpers shared by eta and theta bilevel updates."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class RagLossOutput:
    loss: torch.Tensor
    per_event_loss: torch.Tensor
    event_ids: list[str]


def rag_loss_from_logps(
    *,
    event_ids: Iterable[str],
    candidate_ranks: Iterable[int],
    log_q: torch.Tensor,
    logp_y: torch.Tensor,
    weights: torch.Tensor | None = None,
) -> RagLossOutput:
    """Compute -logsumexp_i(log q_i + log p(y|d_i)) per retrieval event.

    `event_ids`, `candidate_ranks`, `log_q`, and `logp_y` are row-aligned. If a
    candidate has multiple rows, they are treated as multiple gold answers and
    combined with logsumexp before the candidate participates in the RAG mixture.
    """

    event_ids = list(event_ids)
    candidate_ranks = list(candidate_ranks)
    if len(event_ids) != len(candidate_ranks):
        raise ValueError("event_ids and candidate_ranks must have the same length")
    if log_q.numel() != len(event_ids) or logp_y.numel() != len(event_ids):
        raise ValueError("log_q/logp_y length must match event_ids")

    grouped: dict[str, dict[int, list[int]]] = defaultdict(lambda: defaultdict(list))
    for row_idx, (event_id, rank) in enumerate(zip(event_ids, candidate_ranks, strict=True)):
        grouped[str(event_id)][int(rank)].append(row_idx)

    losses = []
    ordered_event_ids = []
    for event_id in sorted(grouped.keys()):
        candidate_terms = []
        for rank in sorted(grouped[event_id].keys()):
            row_idxs = torch.tensor(grouped[event_id][rank], device=logp_y.device, dtype=torch.long)
            gold_logp = torch.logsumexp(logp_y.index_select(0, row_idxs), dim=0)
            candidate_log_q = log_q[row_idxs[0]]
            candidate_terms.append(candidate_log_q + gold_logp)
        terms = torch.stack(candidate_terms)
        losses.append(-torch.logsumexp(terms, dim=0))
        ordered_event_ids.append(event_id)

    if not losses:
        zero = log_q.sum() * 0.0
        return RagLossOutput(loss=zero, per_event_loss=zero.reshape(1)[:0], event_ids=[])

    per_event = torch.stack(losses)
    if weights is not None:
        if weights.numel() != len(per_event):
            raise ValueError("weights must have one value per event")
        loss = (per_event * weights.to(per_event.device)).sum() / weights.to(per_event.device).sum().clamp_min(1e-8)
    else:
        loss = per_event.mean()
    return RagLossOutput(loss=loss, per_event_loss=per_event, event_ids=ordered_event_ids)


def clipped_retriever_ppo_loss(
    *,
    new_logprob: torch.Tensor,
    old_logprob: torch.Tensor,
    advantage: torch.Tensor,
    clip_range: float = 0.2,
    weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """PPO clipped objective for the top-1 retriever action."""

    ratio = torch.exp(new_logprob - old_logprob)
    unclipped = ratio * advantage
    clipped = torch.clamp(ratio, 1.0 - clip_range, 1.0 + clip_range) * advantage
    loss = -torch.minimum(unclipped, clipped)
    if weights is not None:
        weights = weights.to(loss.device)
        return (loss * weights).sum() / weights.sum().clamp_min(1e-8)
    return loss.mean()


def weighted_eta_loss(*, rl_loss: torch.Tensor, rag_loss: torch.Tensor, eta_rl_weight: float) -> torch.Tensor:
    """Combine eta policy-gradient and RAG losses with lambda weighting."""

    if eta_rl_weight < 0.0 or eta_rl_weight > 1.0:
        raise ValueError("eta_rl_weight must be in [0, 1]")
    return eta_rl_weight * rl_loss + (1.0 - eta_rl_weight) * rag_loss


def topk_logprobs(query_emb: torch.Tensor, doc_embs: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """Compute log q_eta(d_i|query) over a provided top-k candidate set."""

    if query_emb.dim() != 1:
        raise ValueError("query_emb must be a single vector")
    if doc_embs.dim() != 2:
        raise ValueError("doc_embs must be [topk, dim]")
    query_emb = F.normalize(query_emb.float(), dim=-1)
    doc_embs = F.normalize(doc_embs.float(), dim=-1)
    logits = torch.matmul(doc_embs, query_emb) / temperature
    return F.log_softmax(logits, dim=-1)

