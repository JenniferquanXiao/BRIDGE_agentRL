"""Eta-side optimization manager for the simplified single-eta algorithm."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests
import torch
import torch.nn.functional as F

from verl_tool.bilevel_rag.eta.doc_store import FaissDocVectorStore
from verl_tool.bilevel_rag.eta.query_encoder import E5QueryEncoder, QueryEncoderConfig
from verl_tool.bilevel_rag.rag.events import BilevelEvent, event_weights
from verl_tool.bilevel_rag.rag.losses import (
    clipped_retriever_ppo_loss,
    clipped_retriever_ppo_topk_loss,
    rag_loss_from_logps,
    rag_posterior_from_logps,
    topk_logprobs,
    weighted_eta_loss,
)


@dataclass
class EtaUpdateResult:
    metrics: dict[str, float]


class BilevelEtaManager:
    """Single LoRA eta updater: lambda * retriever PG + (1-lambda) * RAG."""

    def __init__(self, config: Any):
        bilevel_cfg = config.get("bilevel_rag", {})
        model_path = bilevel_cfg.get("retriever_model", "/ephemeral/quan/models/e5-base-v2")
        query_cfg = QueryEncoderConfig(
            model_path=model_path,
            lora_rank=int(bilevel_cfg.get("lora_rank", 16)),
            lora_alpha=int(bilevel_cfg.get("lora_alpha", 16)),
            lora_dropout=float(bilevel_cfg.get("lora_dropout", 0.0)),
            init_std=float(bilevel_cfg.get("lora_init_std", 0.02)),
            max_length=int(bilevel_cfg.get("retrieval_query_max_length", 256)),
            use_fp16=bool(bilevel_cfg.get("retrieval_use_fp16", True)),
        )
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device
        self.query_cfg = query_cfg
        self.eta = E5QueryEncoder(query_cfg, trainable=True).to(device)
        self.doc_store = FaissDocVectorStore(bilevel_cfg.get("index_path", "./data/search_r1/retriever_index/e5_Flat.index"))
        self.eta_lr = float(bilevel_cfg.get("eta_lr", 1e-5))
        self.eta_weight_decay = float(bilevel_cfg.get("eta_weight_decay", 0.0))
        self.eta_optim = self._build_optimizer()
        self.q_temperature = float(bilevel_cfg.get("q_temperature", 1.0))
        self.eta_query_batch_size = int(bilevel_cfg.get("eta_query_batch_size", 256))
        if self.eta_query_batch_size <= 0:
            raise ValueError("bilevel_rag.eta_query_batch_size must be positive")
        self.post_update_eta_metrics = bool(bilevel_cfg.get("post_update_eta_metrics", True))
        self.post_update_eta_metric_max_events = int(bilevel_cfg.get("post_update_eta_metric_max_events", 0))
        if self.post_update_eta_metric_max_events < 0:
            raise ValueError("bilevel_rag.post_update_eta_metric_max_events must be non-negative")
        self.eta_rl_weight = float(bilevel_cfg.get("eta_rl_weight", 0.5))
        if self.eta_rl_weight < 0.0 or self.eta_rl_weight > 1.0:
            raise ValueError("bilevel_rag.eta_rl_weight must be in [0, 1]")
        self.retriever_rl_credit = str(bilevel_cfg.get("retriever_rl_credit", "selected"))
        if self.retriever_rl_credit not in {"selected", "posterior_topk"}:
            raise ValueError("bilevel_rag.retriever_rl_credit must be one of: selected, posterior_topk")
        self.posterior_temperature = float(bilevel_cfg.get("posterior_temperature", 1.0))
        if self.posterior_temperature <= 0.0:
            raise ValueError("bilevel_rag.posterior_temperature must be positive")
        self.adapter_save_freq = int(bilevel_cfg.get("adapter_save_freq", 20))
        self.eta_update_stage_steps, self.eta_update_intervals = self._parse_update_schedule(bilevel_cfg)
        self.runtime_dir = Path(bilevel_cfg.get("runtime_dir", "/ephemeral/verl-tool/bilevel-rag/runtime"))
        self.checkpoint_dir = Path(bilevel_cfg.get("checkpoint_dir", "/ephemeral/verl-tool/bilevel-rag/checkpoints"))
        self.reload_url = bilevel_cfg.get("reload_url")


    @staticmethod
    def _parse_int_sequence(value: Any, *, name: str) -> list[int]:
        if value is None:
            return []
        if isinstance(value, str):
            text = value.strip()
            if not text:
                return []
            if text.startswith("[") and text.endswith("]"):
                text = text[1:-1].strip()
            if not text:
                return []
            parts = [part.strip() for part in text.split(",")]
        elif isinstance(value, (list, tuple)) or (hasattr(value, "__iter__") and not isinstance(value, (bytes, dict))):
            parts = list(value)
        else:
            parts = [value]
        try:
            return [int(part) for part in parts if str(part).strip()]
        except (TypeError, ValueError) as exc:
            raise ValueError(f"bilevel_rag.{name} must be an int sequence") from exc

    @classmethod
    def _parse_update_schedule(cls, bilevel_cfg: Any) -> tuple[tuple[int, ...], tuple[int, ...]]:
        stage_steps = cls._parse_int_sequence(
            bilevel_cfg.get("eta_update_stage_steps", []),
            name="eta_update_stage_steps",
        )
        intervals = cls._parse_int_sequence(
            bilevel_cfg.get("eta_update_intervals", [1]),
            name="eta_update_intervals",
        )
        if not intervals:
            intervals = [1]
        if len(intervals) != len(stage_steps) + 1:
            raise ValueError(
                "bilevel_rag.eta_update_intervals must have exactly one more value than "
                "bilevel_rag.eta_update_stage_steps"
            )
        if any(step <= 0 for step in stage_steps):
            raise ValueError("bilevel_rag.eta_update_stage_steps must contain positive global steps")
        if any(curr >= nxt for curr, nxt in zip(stage_steps, stage_steps[1:])):
            raise ValueError("bilevel_rag.eta_update_stage_steps must be strictly increasing")
        if any(interval <= 0 for interval in intervals):
            raise ValueError("bilevel_rag.eta_update_intervals must contain positive intervals")
        return tuple(stage_steps), tuple(intervals)

    def eta_update_interval(self, global_step: int) -> int:
        for boundary, interval in zip(self.eta_update_stage_steps, self.eta_update_intervals):
            if global_step <= boundary:
                return int(interval)
        return int(self.eta_update_intervals[-1])

    def should_update(self, global_step: int) -> bool:
        interval = self.eta_update_interval(global_step)
        return int(global_step) % interval == 0

    def _build_optimizer(self) -> torch.optim.Optimizer:
        return torch.optim.AdamW(
            (p for p in self.eta.parameters() if p.requires_grad),
            lr=self.eta_lr,
            weight_decay=self.eta_weight_decay,
        )

    def _checkpoint_metadata(self, *, global_step: int, adapter_dir: Path) -> dict[str, Any]:
        return {
            "global_step": int(global_step),
            "adapter_path": str(adapter_dir),
            "retriever_model": self.query_cfg.model_path,
            "lora_rank": self.query_cfg.lora_rank,
            "lora_alpha": self.query_cfg.lora_alpha,
            "lora_dropout": self.query_cfg.lora_dropout,
            "lora_target_modules": list(self.query_cfg.target_modules),
            "lora_init_std": self.query_cfg.init_std,
            "retrieval_query_max_length": self.query_cfg.max_length,
            "retrieval_use_fp16": self.query_cfg.use_fp16,
            "eta_lr": self.eta_lr,
            "eta_weight_decay": self.eta_weight_decay,
            "eta_rl_weight": self.eta_rl_weight,
            "retriever_rl_credit": self.retriever_rl_credit,
            "posterior_temperature": self.posterior_temperature,
            "eta_update_stage_steps": list(self.eta_update_stage_steps),
            "eta_update_intervals": list(self.eta_update_intervals),
            "q_temperature": self.q_temperature,
            "eta_query_batch_size": self.eta_query_batch_size,
            "post_update_eta_metrics": self.post_update_eta_metrics,
            "post_update_eta_metric_max_events": self.post_update_eta_metric_max_events,
        }

    def save_checkpoint(self, global_step_dir: str | Path, *, global_step: int) -> Path:
        eta_root = Path(global_step_dir) / "bilevel_eta"
        adapter_dir = eta_root / "adapter"
        eta_root.mkdir(parents=True, exist_ok=True)
        self.eta.save_adapter(adapter_dir)
        torch.save(self.eta_optim.state_dict(), eta_root / "optimizer.pt")
        metadata = self._checkpoint_metadata(global_step=global_step, adapter_dir=adapter_dir)
        with open(eta_root / "eta_state.json", "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)
        return eta_root

    def load_checkpoint(self, global_step_dir: str | Path) -> dict[str, Any]:
        eta_root = Path(global_step_dir) / "bilevel_eta"
        adapter_dir = eta_root / "adapter"
        optimizer_path = eta_root / "optimizer.pt"
        metadata_path = eta_root / "eta_state.json"
        if not eta_root.exists():
            raise FileNotFoundError(f"Bilevel eta checkpoint missing for resumed checkpoint: {eta_root}")
        if not adapter_dir.exists():
            raise FileNotFoundError(f"Bilevel eta adapter missing for resumed checkpoint: {adapter_dir}")
        if not optimizer_path.exists():
            raise FileNotFoundError(f"Bilevel eta optimizer state missing for resumed checkpoint: {optimizer_path}")

        old_eta = self.eta
        self.eta = E5QueryEncoder(self.query_cfg, adapter_path=str(adapter_dir), trainable=True).to(self.device)
        self.eta_optim = self._build_optimizer()
        optimizer_state = torch.load(optimizer_path, map_location=self.device, weights_only=False)
        self.eta_optim.load_state_dict(optimizer_state)
        del old_eta
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if metadata_path.exists():
            with open(metadata_path, "r", encoding="utf-8") as f:
                return json.load(f)
        return {"adapter_path": str(adapter_dir)}

    def _event_logqs(self, events: list[BilevelEvent]) -> list[torch.Tensor]:
        if not events:
            return []
        per_event: list[torch.Tensor | None] = [None] * len(events)
        by_topk: dict[int, list[int]] = {}
        for idx, event in enumerate(events):
            by_topk.setdefault(len(event.faiss_indices), []).append(idx)

        for topk, event_indices in by_topk.items():
            if topk <= 0:
                raise ValueError("bilevel events must contain at least one FAISS index")
            for start in range(0, len(event_indices), self.eta_query_batch_size):
                batch_indices = event_indices[start : start + self.eta_query_batch_size]
                batch_events = [events[idx] for idx in batch_indices]
                query_embs = self.eta.encode([event.query for event in batch_events])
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

        if any(log_q is None for log_q in per_event):
            raise RuntimeError("failed to compute eta logprobs for all events")
        return [log_q for log_q in per_event if log_q is not None]

    @staticmethod
    def _flatten_event_logqs(per_event_logq: list[torch.Tensor], events: list[BilevelEvent]) -> tuple[list[str], list[int], torch.Tensor]:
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
    def _old_logprob_for_rank(event: BilevelEvent, rank: int, fallback: torch.Tensor) -> float:
        if event.old_logprobs and rank < len(event.old_logprobs):
            return float(event.old_logprobs[rank])
        return float(fallback.detach().cpu())

    @classmethod
    def _flatten_event_old_logqs(
        cls,
        per_event_logq: list[torch.Tensor],
        events: list[BilevelEvent],
        device: torch.device,
    ) -> torch.Tensor:
        values = []
        for event, log_q in zip(events, per_event_logq, strict=True):
            for rank in range(len(event.faiss_indices)):
                old_value = cls._old_logprob_for_rank(event, rank, log_q[rank])
                for _gold in event.gold_answers:
                    values.append(old_value)
        return torch.tensor(values, dtype=torch.float32, device=device)

    @classmethod
    def _flatten_event_candidates(
        cls,
        per_event_logq: list[torch.Tensor],
        events: list[BilevelEvent],
        device: torch.device,
    ) -> tuple[list[str], list[int], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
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
                old_values.append(cls._old_logprob_for_rank(event, rank, log_q[rank]))
                advantages.append(event.advantage)
                weights.append(event.weight)
        new_tensor = torch.stack(new_values) if new_values else torch.empty(0, device=device)
        return (
            event_ids,
            ranks,
            new_tensor,
            torch.tensor(old_values, dtype=torch.float32, device=device),
            torch.tensor(advantages, dtype=torch.float32, device=device),
            torch.tensor(weights, dtype=torch.float32, device=device),
        )

    @staticmethod
    def _rag_weights(events: list[BilevelEvent], device: torch.device) -> torch.Tensor:
        weight_by_id = {event.event_id: event.weight for event in events}
        return torch.tensor([weight_by_id[event_id] for event_id in sorted(weight_by_id.keys())], dtype=torch.float32, device=device)

    def update(
        self,
        events: list[BilevelEvent],
        theta_logp_rows: torch.Tensor,
        *,
        global_step: int,
        is_last_step: bool = False,
    ) -> EtaUpdateResult:
        if not events:
            return EtaUpdateResult(metrics={"bilevel/num_events": 0.0})

        theta_logp_rows = theta_logp_rows.to(self.device).detach().float()
        logqs = self._event_logqs(events)
        event_ids, ranks, logq_rows = self._flatten_event_logqs(logqs, events)
        rag_loss = rag_loss_from_logps(
            event_ids=event_ids,
            candidate_ranks=ranks,
            log_q=logq_rows,
            logp_y=theta_logp_rows,
            weights=self._rag_weights(events, self.device),
        ).loss

        posterior_metrics: dict[str, float] = {}
        if self.retriever_rl_credit == "posterior_topk":
            old_logq_rows = self._flatten_event_old_logqs(logqs, events, self.device)
            posterior = rag_posterior_from_logps(
                event_ids=event_ids,
                candidate_ranks=ranks,
                log_q=old_logq_rows,
                logp_y=theta_logp_rows,
                temperature=self.posterior_temperature,
            )
            (
                candidate_event_ids,
                candidate_ranks,
                candidate_new_logq,
                candidate_old_logq,
                candidate_advantages,
                candidate_weights,
            ) = self._flatten_event_candidates(logqs, events, self.device)
            if posterior.event_ids != candidate_event_ids or posterior.candidate_ranks != candidate_ranks:
                raise ValueError("posterior candidate ordering does not match eta candidate ordering")
            retriever_rl_loss = clipped_retriever_ppo_topk_loss(
                new_logprob=candidate_new_logq,
                old_logprob=candidate_old_logq,
                advantage=candidate_advantages,
                credit=posterior.posterior,
                weights=candidate_weights,
            )
            posterior_metrics = {
                "bilevel/posterior_entropy_mean": float(posterior.per_event_entropy.mean().detach().cpu()),
                "bilevel/posterior_rank0_mean": float(posterior.per_event_rank0.mean().detach().cpu()),
                "bilevel/posterior_max_mean": float(posterior.per_event_max.mean().detach().cpu()),
            }
        else:
            new_top1 = torch.stack([log_q[event.selected_rank] for event, log_q in zip(events, logqs, strict=True)])
            old_top1 = torch.tensor(
                [
                    self._old_logprob_for_rank(event, event.selected_rank, log_q[event.selected_rank])
                    for event, log_q in zip(events, logqs, strict=True)
                ],
                dtype=torch.float32,
                device=self.device,
            )
            advantages = torch.tensor([event.advantage for event in events], dtype=torch.float32, device=self.device)
            retriever_rl_loss = clipped_retriever_ppo_loss(
                new_logprob=new_top1,
                old_logprob=old_top1,
                advantage=advantages,
                weights=event_weights(events, device=self.device),
            )
        eta_loss = weighted_eta_loss(rl_loss=retriever_rl_loss, rag_loss=rag_loss, eta_rl_weight=self.eta_rl_weight)

        self.eta_optim.zero_grad()
        eta_loss.backward()
        self.eta_optim.step()

        top1_logq_mean: float | None = None
        if self.post_update_eta_metrics:
            metric_events = events
            if self.post_update_eta_metric_max_events > 0:
                metric_events = events[: self.post_update_eta_metric_max_events]
            with torch.no_grad():
                post_logqs = self._event_logqs(metric_events)
                top1_logqs = torch.stack(
                    [log_q[event.selected_rank] for event, log_q in zip(metric_events, post_logqs, strict=True)]
                )
                top1_logq_mean = float(top1_logqs.mean().detach().cpu())

        self.save_runtime_and_maybe_checkpoint(global_step=global_step, is_last_step=is_last_step)
        metrics = {
            "bilevel/num_events": float(len(events)),
            "bilevel/eta_update_skipped": 0.0,
            "bilevel/eta_update_interval": float(self.eta_update_interval(global_step)),
            "bilevel/eta_marginal_loss": float(rag_loss.detach().cpu()),
            "bilevel/eta_rl_loss": float(retriever_rl_loss.detach().cpu()),
            "bilevel/eta_loss": float(eta_loss.detach().cpu()),
            "bilevel/eta_rl_weight": float(self.eta_rl_weight),
            "bilevel/eta_rl_credit_posterior_topk": float(self.retriever_rl_credit == "posterior_topk"),
            "bilevel/posterior_temperature": float(self.posterior_temperature),
            "bilevel/post_update_eta_metrics": float(self.post_update_eta_metrics),
        }
        if top1_logq_mean is not None:
            metrics["bilevel/eta_top1_logq_mean"] = top1_logq_mean
        metrics.update(posterior_metrics)
        return EtaUpdateResult(metrics=metrics)

    def save_runtime_and_maybe_checkpoint(self, *, global_step: int, is_last_step: bool = False) -> None:
        latest_path = self.runtime_dir / "eta_latest"
        self.eta.save_adapter(latest_path)
        if self.reload_url:
            response = requests.post(
                self.reload_url,
                json={"adapter_path": str(latest_path), "version": f"global_step_{global_step}"},
                timeout=60,
            )
            response.raise_for_status()

        latest_json: dict[str, Any] = {"runtime_eta": str(latest_path), "global_step": global_step}
        if self.adapter_save_freq > 0 and (is_last_step or global_step % self.adapter_save_freq == 0):
            eta_dir = self.checkpoint_dir / f"global_step_{global_step}" / "eta"
            self.eta.save_adapter(eta_dir)
            latest_json.update({"checkpoint_eta": str(eta_dir)})
        self.runtime_dir.mkdir(parents=True, exist_ok=True)
        with open(self.runtime_dir / "latest.json", "w", encoding="utf-8") as f:
            json.dump(latest_json, f, indent=2)
