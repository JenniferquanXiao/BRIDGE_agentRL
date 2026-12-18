from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from bridge.eta.doc_store import FaissDocVectorStore
from bridge.eta.query_encoder import E5QueryEncoder, QueryEncoderConfig
from bridge.rag.events import BilevelEvent
from bridge.rag.losses import (
    clipped_retriever_ppo_loss,
    clipped_retriever_ppo_topk_loss,
    rag_posterior_from_logps,
)


def _peft_runtime_key(adapter_key: str) -> str:
    if adapter_key.endswith(".weight") and ".default." not in adapter_key:
        return adapter_key[: -len(".weight")] + ".default.weight"
    return adapter_key


def load_adapter_state(adapter_path: str | Path | None, reference_keys: list[str]) -> dict[str, torch.Tensor]:
    if adapter_path is None or str(adapter_path) == "fresh_noop_adapter":
        return {key: torch.zeros((), dtype=torch.float32) for key in reference_keys}
    path = Path(adapter_path)
    if path.is_dir():
        path = path / "adapter_model.safetensors"
    raw = load_file(str(path), device="cpu")
    return {_peft_runtime_key(key): value.float() for key, value in raw.items()}


def eta_adapter_path_for_center(center: dict[str, Any]) -> str | None:
    if center.get("kind") == "initialization":
        return None
    return str(Path(center["checkpoint_path"]) / "bilevel_eta" / "adapter")


class EtaLandscapeEvaluator:
    def __init__(
        self,
        *,
        model_path: str,
        index_path: str,
        device: str,
        query_batch_size: int,
        q_temperature: float,
        use_fp16: bool = True,
    ):
        self.device = torch.device(device)
        cfg = QueryEncoderConfig(model_path=model_path, use_fp16=use_fp16)
        self.encoder = E5QueryEncoder(cfg, trainable=True).to(self.device)
        self.encoder.eval()
        self.doc_store = FaissDocVectorStore(
            index_path,
            use_mmap=True,
            vector_path=Path(index_path).with_name("doc_vectors.f32"),
            corpus_path=Path(index_path).with_name("wiki-18.jsonl"),
        )
        self.query_batch_size = int(query_batch_size)
        self.q_temperature = float(q_temperature)
        self.adapter_keys = [key for key in self.encoder.model.state_dict().keys() if "lora_" in key]

    def set_adapter_state(self, state: dict[str, torch.Tensor]) -> None:
        current = self.encoder.model.state_dict()
        patched = {}
        for key in self.adapter_keys:
            value = state.get(key)
            if value is None or value.numel() == 1 and value.shape == torch.Size([]):
                value = torch.zeros_like(current[key], dtype=torch.float32)
            patched[key] = value.to(device=current[key].device, dtype=current[key].dtype)
        self.encoder.model.load_state_dict(patched, strict=False)

    def interpolate_adapter(
        self,
        *,
        center_state: dict[str, torch.Tensor],
        direction_state: dict[str, torch.Tensor],
        beta: float,
    ) -> None:
        state = {}
        for key in self.adapter_keys:
            center = center_state.get(key)
            direction = direction_state.get(key)
            if center is None or center.numel() == 1 and center.shape == torch.Size([]):
                center = torch.zeros_like(
                    self.encoder.model.state_dict()[key], dtype=torch.float32, device="cpu"
                )
            if direction is None or direction.numel() == 1 and direction.shape == torch.Size([]):
                direction = torch.zeros_like(center, dtype=torch.float32, device="cpu")
            state[key] = center.float() + float(beta) * direction.float()
        self.set_adapter_state(state)

    def set_adapter_from_directions(
        self,
        *,
        center_state: dict[str, torch.Tensor],
        direction_states: list[dict[str, torch.Tensor]],
        coefficients: list[float],
    ) -> None:
        if len(direction_states) != len(coefficients):
            raise ValueError("direction_states and coefficients must have the same length")
        state = {}
        current = self.encoder.model.state_dict()
        for key in self.adapter_keys:
            center = center_state.get(key)
            if center is None or center.numel() == 1 and center.shape == torch.Size([]):
                center = torch.zeros_like(current[key], dtype=torch.float32, device="cpu")
            value = center.float().detach().cpu().clone()
            for direction_state, coefficient in zip(direction_states, coefficients, strict=True):
                direction = direction_state.get(key)
                if direction is None or direction.numel() == 1 and direction.shape == torch.Size([]):
                    direction = torch.zeros_like(value, dtype=torch.float32, device="cpu")
                value = value + float(coefficient) * direction.float()
            state[key] = value
        self.set_adapter_state(state)

    def event_logqs(self, events: list[BilevelEvent]) -> list[torch.Tensor]:
        if not events:
            return []
        per_event: list[torch.Tensor | None] = [None] * len(events)
        by_topk: dict[int, list[int]] = {}
        for idx, event in enumerate(events):
            by_topk.setdefault(len(event.faiss_indices), []).append(idx)
        with torch.inference_mode():
            for _topk, event_indices in by_topk.items():
                for start in range(0, len(event_indices), self.query_batch_size):
                    batch_indices = event_indices[start : start + self.query_batch_size]
                    batch_events = [events[idx] for idx in batch_indices]
                    query_embs = self.encoder.encode([event.query for event in batch_events])
                    doc_embs = self.doc_store.get_many(
                        [event.faiss_indices for event in batch_events],
                        device=query_embs.device,
                    )
                    query_embs = F.normalize(query_embs.float(), dim=-1)
                    doc_embs = F.normalize(doc_embs.float(), dim=-1)
                    logits = torch.einsum("bkd,bd->bk", doc_embs, query_embs) / self.q_temperature
                    logqs = torch.log_softmax(logits, dim=-1)
                    for offset, event_idx in enumerate(batch_indices):
                        per_event[event_idx] = logqs[offset]
        if any(value is None for value in per_event):
            raise RuntimeError("failed to compute eta logprobs for all events")
        return [value for value in per_event if value is not None]

    @staticmethod
    def flatten_event_logqs(
        per_event_logq: list[torch.Tensor], events: list[BilevelEvent]
    ) -> tuple[list[str], list[int], torch.Tensor]:
        event_ids = []
        ranks = []
        values = []
        device = per_event_logq[0].device if per_event_logq else torch.device("cpu")
        for event, log_q in zip(events, per_event_logq, strict=True):
            for rank in range(len(event.faiss_indices)):
                for _gold in event.gold_answers:
                    event_ids.append(event.event_id)
                    ranks.append(rank)
                    values.append(log_q[rank])
        return event_ids, ranks, torch.stack(values) if values else torch.empty(0, device=device)

    @staticmethod
    def flatten_old_logqs(
        per_event_logq: list[torch.Tensor], events: list[BilevelEvent], device: torch.device
    ) -> torch.Tensor:
        values = []
        for event, log_q in zip(events, per_event_logq, strict=True):
            for rank in range(len(event.faiss_indices)):
                old = (
                    event.old_logprobs[rank]
                    if rank < len(event.old_logprobs)
                    else float(log_q[rank].detach().cpu())
                )
                for _gold in event.gold_answers:
                    values.append(float(old))
        return torch.tensor(values, dtype=torch.float32, device=device)

    @staticmethod
    def flatten_candidates(
        per_event_logq: list[torch.Tensor], events: list[BilevelEvent], device: torch.device
    ):
        event_ids = []
        ranks = []
        new_values = []
        old_values = []
        advantages = []
        weights = []
        for event, log_q in zip(events, per_event_logq, strict=True):
            for rank in range(len(event.faiss_indices)):
                event_ids.append(event.event_id)
                ranks.append(rank)
                new_values.append(log_q[rank])
                old_values.append(
                    event.old_logprobs[rank]
                    if rank < len(event.old_logprobs)
                    else float(log_q[rank].detach().cpu())
                )
                advantages.append(event.advantage)
                weights.append(event.weight)
        return (
            event_ids,
            ranks,
            torch.stack(new_values) if new_values else torch.empty(0, device=device),
            torch.tensor(old_values, dtype=torch.float32, device=device),
            torch.tensor(advantages, dtype=torch.float32, device=device),
            torch.tensor(weights, dtype=torch.float32, device=device),
        )

    @staticmethod
    def rag_event_weights(events: list[BilevelEvent], device: torch.device) -> torch.Tensor:
        weight_by_id = {event.event_id: event.weight for event in events}
        return torch.tensor(
            [weight_by_id[event_id] for event_id in sorted(weight_by_id)], dtype=torch.float32, device=device
        )

    def retriever_rl_loss(
        self,
        *,
        per_event_logq: list[torch.Tensor],
        events: list[BilevelEvent],
        theta_logp_rows: torch.Tensor | None,
        posterior_temperature: float,
        credit: str = "posterior_topk",
    ) -> torch.Tensor:
        if credit == "posterior_topk" and theta_logp_rows is not None:
            event_ids, ranks, logq_rows = self.flatten_event_logqs(per_event_logq, events)
            old_rows = self.flatten_old_logqs(per_event_logq, events, logq_rows.device)
            posterior = rag_posterior_from_logps(
                event_ids=event_ids,
                candidate_ranks=ranks,
                log_q=old_rows,
                logp_y=theta_logp_rows.to(logq_rows.device).float(),
                temperature=posterior_temperature,
            )
            cand_event_ids, cand_ranks, new_logq, old_logq, advantages, weights = self.flatten_candidates(
                per_event_logq, events, logq_rows.device
            )
            if posterior.event_ids != cand_event_ids or posterior.candidate_ranks != cand_ranks:
                raise ValueError("posterior ordering does not match candidate ordering")
            return clipped_retriever_ppo_topk_loss(
                new_logprob=new_logq,
                old_logprob=old_logq,
                advantage=advantages,
                credit=posterior.posterior,
                weights=weights,
            )
        selected_new = []
        selected_old = []
        advantages = []
        weights = []
        for event, log_q in zip(events, per_event_logq, strict=True):
            rank = int(event.selected_rank)
            selected_new.append(log_q[rank])
            selected_old.append(
                event.old_logprobs[rank]
                if rank < len(event.old_logprobs)
                else float(log_q[rank].detach().cpu())
            )
            advantages.append(event.advantage)
            weights.append(event.weight)
        return clipped_retriever_ppo_loss(
            new_logprob=torch.stack(selected_new),
            old_logprob=torch.tensor(selected_old, dtype=torch.float32, device=selected_new[0].device),
            advantage=torch.tensor(advantages, dtype=torch.float32, device=selected_new[0].device),
            weights=torch.tensor(weights, dtype=torch.float32, device=selected_new[0].device),
        )
