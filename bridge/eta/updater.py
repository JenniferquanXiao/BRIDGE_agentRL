"""Eta-side optimization manager for the simplified single-eta algorithm."""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests
import torch
import torch.nn.functional as F

from bridge.eta.doc_store import FaissDocVectorStore
from bridge.eta.query_encoder import E5QueryEncoder, QueryEncoderConfig
from bridge.rag.events import BilevelEvent, event_weights
from bridge.rag.losses import (
    clipped_retriever_ppo_loss,
    clipped_retriever_ppo_topk_loss,
    rag_loss_from_logps,
    rag_posterior_from_logps,
    weighted_eta_loss,
)


@dataclass
class EtaUpdateResult:
    metrics: dict[str, float]


def post_retriever_reload(
    reload_url: str,
    *,
    adapter_path: str | Path,
    version: str,
    q_temperature: float,
    timeout: int | None = None,
) -> None:
    """Tell the retriever server to hot-swap the eta adapter.

    Shared by the in-driver manager and the trainer's remote-actor path: the
    reload URL is head-node-local (127.0.0.1), so when the eta manager lives in
    a remote actor the file save happens there but this POST stays on the driver.
    """
    timeout = int(os.getenv("ETA_RELOAD_TIMEOUT", "300")) if timeout is None else timeout
    response = requests.post(
        reload_url,
        json={
            "adapter_path": str(adapter_path),
            "version": version,
            "q_temperature": float(q_temperature),
        },
        timeout=timeout,
    )
    response.raise_for_status()


class BilevelEtaManager:
    """Single LoRA eta updater: lambda * retriever PG + (1-lambda) * RAG."""

    def __init__(self, config: Any):
        bilevel_cfg = config.get("bilevel_rag", {})
        model_path = bilevel_cfg["retriever_model"]
        query_cfg = QueryEncoderConfig(
            model_path=model_path,
            output_dimension=int(bilevel_cfg.get("retrieval_embedding_dimension", 0)),
            lora_rank=int(bilevel_cfg.get("lora_rank", 16)),
            lora_alpha=int(bilevel_cfg.get("lora_alpha", 16)),
            lora_dropout=float(bilevel_cfg.get("lora_dropout", 0.0)),
            init_std=float(bilevel_cfg.get("lora_init_std", 0.02)),
            max_length=int(bilevel_cfg.get("retrieval_query_max_length", 256)),
            use_fp16=bool(bilevel_cfg.get("retrieval_use_fp16", True)),
        )
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device
        if device.type == "cuda":
            free_bytes, total_bytes = torch.cuda.mem_get_info()
            print(
                f"[bilevel_eta] cuda device {torch.cuda.get_device_name(device)}: "
                f"free {free_bytes / 2**30:.1f}GiB / total {total_bytes / 2**30:.1f}GiB",
                flush=True,
            )
        self.query_cfg = query_cfg
        initial_eta_adapter_path = self._optional_path(bilevel_cfg.get("initial_eta_adapter_path"))
        self.eta = E5QueryEncoder(query_cfg, adapter_path=initial_eta_adapter_path, trainable=True).to(device)
        self.doc_store = FaissDocVectorStore(
            bilevel_cfg.get("index_path", "./data/retrieval/e5_Flat.index"),
            use_mmap=bool(bilevel_cfg.get("doc_vector_mmap", False)),
            vector_path=bilevel_cfg.get("doc_vector_path"),
            metadata_path=bilevel_cfg.get("doc_vector_metadata_path"),
            corpus_path=bilevel_cfg.get("corpus_path"),
        )
        if self.doc_store.dimension != self.eta.output_dimension:
            raise ValueError("Retriever and document-index dimensions differ")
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
        self.eta_loss_normalization = str(bilevel_cfg.get("eta_loss_normalization", "none")).strip().lower()
        if self.eta_loss_normalization not in {"none", "grad_norm"}:
            raise ValueError("bilevel_rag.eta_loss_normalization must be one of: none, grad_norm")
        self.eta_loss_norm_ema_beta = float(bilevel_cfg.get("eta_loss_norm_ema_beta", 0.95))
        if self.eta_loss_norm_ema_beta < 0.0 or self.eta_loss_norm_ema_beta >= 1.0:
            raise ValueError("bilevel_rag.eta_loss_norm_ema_beta must be in [0, 1)")
        self.eta_loss_norm_eps = float(bilevel_cfg.get("eta_loss_norm_eps", 1e-8))
        if self.eta_loss_norm_eps <= 0.0:
            raise ValueError("bilevel_rag.eta_loss_norm_eps must be positive")
        self.eta_loss_norm_clip = float(bilevel_cfg.get("eta_loss_norm_clip", 100.0))
        if self.eta_loss_norm_clip < 0.0:
            raise ValueError("bilevel_rag.eta_loss_norm_clip must be non-negative")
        self._eta_loss_norm_ema: dict[str, float | None] = {"rl": None, "rag": None}
        self.eta_update_chunk_size = int(bilevel_cfg.get("eta_update_chunk_size", 0))
        if self.eta_update_chunk_size < 0:
            raise ValueError("bilevel_rag.eta_update_chunk_size must be non-negative")
        if self.eta_update_chunk_size > 0 and self.eta_loss_normalization != "none":
            raise ValueError(
                "bilevel_rag.eta_update_chunk_size > 0 requires eta_loss_normalization=none; "
                "grad_norm scaling needs the full-batch loss graph"
            )
        self.retriever_rl_credit = str(bilevel_cfg.get("retriever_rl_credit", "selected"))
        if self.retriever_rl_credit not in {"selected", "posterior_topk"}:
            raise ValueError("bilevel_rag.retriever_rl_credit must be one of: selected, posterior_topk")
        self.posterior_temperature = float(bilevel_cfg.get("posterior_temperature", 1.0))
        if self.posterior_temperature <= 0.0:
            raise ValueError("bilevel_rag.posterior_temperature must be positive")
        self.adapter_save_freq = int(bilevel_cfg.get("adapter_save_freq", 20))
        self.eta_update_stage_steps, self.eta_update_intervals = self._parse_update_schedule(bilevel_cfg)
        default_internal_topk = int(bilevel_cfg.get("internal_topk", 10))
        self.internal_topk_stage_steps, self.internal_topk_values = self._parse_int_value_schedule(
            bilevel_cfg,
            stage_key="internal_topk_stage_steps",
            values_key="internal_topk_values",
            default_stage_steps=[150],
            default_values=[default_internal_topk, 20],
            positive=True,
        )
        self.eta_rl_weight_stage_steps, self.eta_rl_weight_values = self._parse_float_value_schedule(
            bilevel_cfg,
            stage_key="eta_rl_weight_stage_steps",
            values_key="eta_rl_weight_values",
            default_stage_steps=[150],
            default_values=[self.eta_rl_weight, self.eta_rl_weight],
            min_value=0.0,
            max_value=1.0,
        )
        self.q_temperature_stage_steps, self.q_temperature_values = self._parse_float_value_schedule(
            bilevel_cfg,
            stage_key="q_temperature_stage_steps",
            values_key="q_temperature_values",
            default_stage_steps=[150],
            default_values=[self.q_temperature, self.q_temperature],
            min_value=0.0,
            min_exclusive=True,
        )
        self.posterior_temperature_stage_steps, self.posterior_temperature_values = (
            self._parse_float_value_schedule(
                bilevel_cfg,
                stage_key="posterior_temperature_stage_steps",
                values_key="posterior_temperature_values",
                default_stage_steps=[150],
                default_values=[self.posterior_temperature, self.posterior_temperature],
                min_value=0.0,
                min_exclusive=True,
            )
        )
        self.runtime_dir = Path(bilevel_cfg["runtime_dir"])
        self.checkpoint_dir = Path(bilevel_cfg["checkpoint_dir"])
        self.reload_url = bilevel_cfg.get("reload_url")

    @staticmethod
    def _optional_path(value: Any) -> str | None:
        if value is None:
            return None
        text = str(value).strip()
        if not text or text.lower() in {"none", "null"}:
            return None
        if not Path(text).exists():
            raise FileNotFoundError(f"bilevel_rag.initial_eta_adapter_path does not exist: {text}")
        return text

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
        elif isinstance(value, (list, tuple)) or (
            hasattr(value, "__iter__") and not isinstance(value, (bytes, dict))
        ):
            parts = list(value)
        else:
            parts = [value]
        try:
            return [int(part) for part in parts if str(part).strip()]
        except (TypeError, ValueError) as exc:
            raise ValueError(f"bilevel_rag.{name} must be an int sequence") from exc

    @staticmethod
    def _parse_float_sequence(value: Any, *, name: str) -> list[float]:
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
        elif isinstance(value, (list, tuple)) or (
            hasattr(value, "__iter__") and not isinstance(value, (bytes, dict))
        ):
            parts = list(value)
        else:
            parts = [value]
        try:
            return [float(part) for part in parts if str(part).strip()]
        except (TypeError, ValueError) as exc:
            raise ValueError(f"bilevel_rag.{name} must be a float sequence") from exc

    @staticmethod
    def _validate_schedule_lengths(
        stage_steps: list[int], values: list[Any], *, stage_key: str, values_key: str
    ) -> None:
        if len(values) != len(stage_steps) + 1:
            raise ValueError(
                f"bilevel_rag.{values_key} must have exactly one more value than bilevel_rag.{stage_key}"
            )
        if any(step <= 0 for step in stage_steps):
            raise ValueError(f"bilevel_rag.{stage_key} must contain positive global steps")
        if any(curr >= nxt for curr, nxt in zip(stage_steps, stage_steps[1:])):
            raise ValueError(f"bilevel_rag.{stage_key} must be strictly increasing")

    @classmethod
    def _parse_int_value_schedule(
        cls,
        bilevel_cfg: Any,
        *,
        stage_key: str,
        values_key: str,
        default_stage_steps: list[int],
        default_values: list[int],
        positive: bool = False,
    ) -> tuple[tuple[int, ...], tuple[int, ...]]:
        stage_steps = cls._parse_int_sequence(bilevel_cfg.get(stage_key, default_stage_steps), name=stage_key)
        values = cls._parse_int_sequence(bilevel_cfg.get(values_key, default_values), name=values_key)
        cls._validate_schedule_lengths(stage_steps, values, stage_key=stage_key, values_key=values_key)
        if positive and any(value <= 0 for value in values):
            raise ValueError(f"bilevel_rag.{values_key} must contain positive values")
        return tuple(stage_steps), tuple(values)

    @classmethod
    def _parse_float_value_schedule(
        cls,
        bilevel_cfg: Any,
        *,
        stage_key: str,
        values_key: str,
        default_stage_steps: list[int],
        default_values: list[float],
        min_value: float | None = None,
        max_value: float | None = None,
        min_exclusive: bool = False,
    ) -> tuple[tuple[int, ...], tuple[float, ...]]:
        stage_steps = cls._parse_int_sequence(bilevel_cfg.get(stage_key, default_stage_steps), name=stage_key)
        values = cls._parse_float_sequence(bilevel_cfg.get(values_key, default_values), name=values_key)
        cls._validate_schedule_lengths(stage_steps, values, stage_key=stage_key, values_key=values_key)
        if min_value is not None:
            if min_exclusive and any(value <= min_value for value in values):
                raise ValueError(f"bilevel_rag.{values_key} must contain values > {min_value}")
            if not min_exclusive and any(value < min_value for value in values):
                raise ValueError(f"bilevel_rag.{values_key} must contain values >= {min_value}")
        if max_value is not None and any(value > max_value for value in values):
            raise ValueError(f"bilevel_rag.{values_key} must contain values <= {max_value}")
        return tuple(stage_steps), tuple(values)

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

    @staticmethod
    def _scheduled_value(stage_steps: tuple[int, ...], values: tuple[Any, ...], global_step: int) -> Any:
        for boundary, value in zip(stage_steps, values):
            if global_step <= boundary:
                return value
        return values[-1]

    def eta_update_interval(self, global_step: int) -> int:
        for boundary, interval in zip(self.eta_update_stage_steps, self.eta_update_intervals):
            if global_step <= boundary:
                return int(interval)
        return int(self.eta_update_intervals[-1])

    def internal_topk_at(self, global_step: int) -> int:
        return int(
            self._scheduled_value(self.internal_topk_stage_steps, self.internal_topk_values, global_step)
        )

    def eta_rl_weight_at(self, global_step: int) -> float:
        return float(
            self._scheduled_value(self.eta_rl_weight_stage_steps, self.eta_rl_weight_values, global_step)
        )

    def q_temperature_at(self, global_step: int) -> float:
        return float(
            self._scheduled_value(self.q_temperature_stage_steps, self.q_temperature_values, global_step)
        )

    def posterior_temperature_at(self, global_step: int) -> float:
        return float(
            self._scheduled_value(
                self.posterior_temperature_stage_steps, self.posterior_temperature_values, global_step
            )
        )

    def apply_scheduled_values(self, global_step: int) -> None:
        self.eta_rl_weight = self.eta_rl_weight_at(global_step)
        self.q_temperature = self.q_temperature_at(global_step)
        self.posterior_temperature = self.posterior_temperature_at(global_step)

    def should_update(self, global_step: int) -> bool:
        interval = self.eta_update_interval(global_step)
        return int(global_step) % interval == 0

    def uses_theta_likelihood(self, global_step: int | None = None) -> bool:
        eta_rl_weight = self.eta_rl_weight if global_step is None else self.eta_rl_weight_at(global_step)
        return not (abs(eta_rl_weight - 1.0) < 1e-12 and self.retriever_rl_credit == "selected")

    def _build_optimizer(self) -> torch.optim.Optimizer:
        return torch.optim.AdamW(
            (p for p in self.eta.parameters() if p.requires_grad),
            lr=self.eta_lr,
            weight_decay=self.eta_weight_decay,
        )

    def _trainable_eta_params(self) -> list[torch.nn.Parameter]:
        return [p for p in self.eta.parameters() if p.requires_grad]

    def _step_eta_optimizer(self) -> None:
        for name, param in self.eta.named_parameters():
            if param.requires_grad and param.grad is not None and not torch.isfinite(param.grad).all():
                raise FloatingPointError(f"non-finite eta gradient before optimizer step: {name}")
        self.eta_optim.step()
        for name, param in self.eta.named_parameters():
            if param.requires_grad and not torch.isfinite(param).all():
                raise FloatingPointError(f"non-finite eta parameter after optimizer step: {name}")

    def _loss_grad_norm(self, loss: torch.Tensor) -> torch.Tensor:
        grads = torch.autograd.grad(
            loss,
            self._trainable_eta_params(),
            retain_graph=True,
            allow_unused=True,
        )
        total = loss.new_tensor(0.0)
        for grad in grads:
            if grad is not None:
                total = total + grad.detach().float().pow(2).sum()
        return torch.sqrt(total).detach()

    def _update_loss_norm_ema(self, name: str, value: float) -> float:
        value = max(float(value), self.eta_loss_norm_eps)
        previous = self._eta_loss_norm_ema[name]
        if previous is None:
            updated = value
        else:
            beta = self.eta_loss_norm_ema_beta
            updated = beta * previous + (1.0 - beta) * value
        self._eta_loss_norm_ema[name] = updated
        return updated

    def _eta_loss_scales(
        self,
        *,
        rl_loss: torch.Tensor,
        rag_loss: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
        one = rl_loss.new_tensor(1.0)
        if self.eta_loss_normalization == "none":
            return one, one, {}
        if self.eta_loss_normalization != "grad_norm":
            raise ValueError(f"unsupported eta_loss_normalization: {self.eta_loss_normalization}")

        rl_grad_norm = self._loss_grad_norm(rl_loss)
        rag_grad_norm = self._loss_grad_norm(rag_loss)
        rl_ema = self._update_loss_norm_ema("rl", float(rl_grad_norm.cpu()))
        rag_ema = self._update_loss_norm_ema("rag", float(rag_grad_norm.cpu()))
        rl_scale = one / (one.new_tensor(rl_ema) + self.eta_loss_norm_eps)
        rag_scale = one / (one.new_tensor(rag_ema) + self.eta_loss_norm_eps)
        if self.eta_loss_norm_clip > 0.0:
            rl_scale = rl_scale.clamp(max=self.eta_loss_norm_clip)
            rag_scale = rag_scale.clamp(max=self.eta_loss_norm_clip)
        metrics = {
            "bilevel/eta_loss_normalization_grad_norm": 1.0,
            "bilevel/eta_rl_grad_norm": float(rl_grad_norm.cpu()),
            "bilevel/eta_rag_grad_norm": float(rag_grad_norm.cpu()),
            "bilevel/eta_rl_grad_norm_ema": float(rl_ema),
            "bilevel/eta_rag_grad_norm_ema": float(rag_ema),
            "bilevel/eta_rl_loss_scale": float(rl_scale.detach().cpu()),
            "bilevel/eta_rag_loss_scale": float(rag_scale.detach().cpu()),
        }
        return rl_scale.detach(), rag_scale.detach(), metrics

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
            "internal_topk_stage_steps": list(self.internal_topk_stage_steps),
            "internal_topk_values": list(self.internal_topk_values),
            "eta_rl_weight_stage_steps": list(self.eta_rl_weight_stage_steps),
            "eta_rl_weight_values": list(self.eta_rl_weight_values),
            "q_temperature_stage_steps": list(self.q_temperature_stage_steps),
            "q_temperature_values": list(self.q_temperature_values),
            "posterior_temperature_stage_steps": list(self.posterior_temperature_stage_steps),
            "posterior_temperature_values": list(self.posterior_temperature_values),
            "eta_loss_normalization": self.eta_loss_normalization,
            "eta_loss_norm_ema_beta": self.eta_loss_norm_ema_beta,
            "eta_loss_norm_eps": self.eta_loss_norm_eps,
            "eta_loss_norm_clip": self.eta_loss_norm_clip,
            "eta_loss_norm_ema": dict(self._eta_loss_norm_ema),
            "retriever_rl_credit": self.retriever_rl_credit,
            "posterior_temperature": self.posterior_temperature,
            "eta_update_stage_steps": list(self.eta_update_stage_steps),
            "eta_update_intervals": list(self.eta_update_intervals),
            "q_temperature": self.q_temperature,
            "eta_query_batch_size": self.eta_query_batch_size,
            "eta_update_chunk_size": self.eta_update_chunk_size,
            "doc_vector_store": self.doc_store.describe() if hasattr(self, "doc_store") else None,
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
            raise FileNotFoundError(
                f"Bilevel eta optimizer state missing for resumed checkpoint: {optimizer_path}"
            )

        old_eta = self.eta
        self.eta = E5QueryEncoder(self.query_cfg, adapter_path=str(adapter_dir), trainable=True).to(
            self.device
        )
        self.eta_optim = self._build_optimizer()
        optimizer_state = torch.load(optimizer_path, map_location=self.device, weights_only=False)
        self.eta_optim.load_state_dict(optimizer_state)
        del old_eta
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if metadata_path.exists():
            with open(metadata_path, "r", encoding="utf-8") as f:
                metadata = json.load(f)
            ema_state = metadata.get("eta_loss_norm_ema")
            if isinstance(ema_state, dict):
                for key in ("rl", "rag"):
                    value = ema_state.get(key)
                    self._eta_loss_norm_ema[key] = None if value is None else float(value)
            saved_store = metadata.get("doc_vector_store")
            if isinstance(saved_store, dict) and hasattr(self, "doc_store"):
                current_store = self.doc_store.describe()
                for key in ("rows", "dimension", "index_sha256", "vector_sha256", "corpus_sha256"):
                    expected = saved_store.get(key)
                    if expected is not None and current_store.get(key) != expected:
                        raise RuntimeError(
                            f"resumed eta checkpoint uses a different document-vector artifact: {key} "
                            f"{current_store.get(key)!r} != {expected!r}"
                        )
            return metadata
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
    def _flatten_event_logqs(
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
    def _old_logprob_for_rank(event: BilevelEvent, rank: int, fallback: torch.Tensor) -> float:
        if event.old_logprobs and rank < len(event.old_logprobs):
            return float(event.old_logprobs[rank])
        return float(fallback.detach().cpu())

    @staticmethod
    def _renormalized_old_logqs(event: BilevelEvent) -> torch.Tensor | None:
        """Behavior-policy log-probs conditioned on the kept candidate prefix.

        The retriever server normalizes old_logprobs over its full internal
        candidate set; after truncate_bilevel_events only a prefix survives, so
        the kept values must be renormalized to a distribution over that prefix
        for the PPO ratio to compare old and new policies on the same support.
        Exact no-op when old_logprobs already sum to one over the kept
        candidates. Returns None when old_logprobs do not cover the kept
        candidates (the per-rank fallback then applies as before).
        """
        kept = len(event.faiss_indices)
        if not event.old_logprobs or len(event.old_logprobs) < kept:
            return None
        old = torch.tensor(event.old_logprobs[:kept], dtype=torch.float32)
        return old - torch.logsumexp(old, dim=0)

    @classmethod
    def _selected_old_logqs(
        cls,
        events: list[BilevelEvent],
        per_event_logq: list[torch.Tensor],
        device: torch.device,
    ) -> torch.Tensor:
        values = []
        for event, log_q in zip(events, per_event_logq, strict=True):
            renorm = cls._renormalized_old_logqs(event)
            if renorm is not None:
                values.append(float(renorm[event.selected_rank]))
            else:
                values.append(
                    cls._old_logprob_for_rank(event, event.selected_rank, log_q[event.selected_rank])
                )
        return torch.tensor(values, dtype=torch.float32, device=device)

    @classmethod
    def _renorm_offset_metrics(cls, events: list[BilevelEvent]) -> dict[str, float]:
        """Diagnostics: how much probability mass truncation removed from old log q.

        The offset equals log of the pre-fix PPO-ratio inflation factor; 0 means
        the kept candidates already carried the full distribution.
        """
        offsets = []
        for event in events:
            renorm = cls._renormalized_old_logqs(event)
            if renorm is None:
                continue
            old = torch.tensor(event.old_logprobs[: len(event.faiss_indices)], dtype=torch.float32)
            offsets.append(float(-torch.logsumexp(old, dim=0)))
        if not offsets:
            return {
                "bilevel/old_logq_renorm_offset_mean": 0.0,
                "bilevel/old_logq_renorm_offset_max": 0.0,
            }
        return {
            "bilevel/old_logq_renorm_offset_mean": float(sum(offsets) / len(offsets)),
            "bilevel/old_logq_renorm_offset_max": float(max(offsets)),
        }

    @classmethod
    def _flatten_event_old_logqs(
        cls,
        per_event_logq: list[torch.Tensor],
        events: list[BilevelEvent],
        device: torch.device,
    ) -> torch.Tensor:
        values = []
        for event, log_q in zip(events, per_event_logq, strict=True):
            renorm = cls._renormalized_old_logqs(event)
            for rank in range(len(event.faiss_indices)):
                if renorm is not None:
                    old_value = float(renorm[rank])
                else:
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
            renorm = cls._renormalized_old_logqs(event)
            for rank in range(len(event.faiss_indices)):
                event_ids.append(event.event_id)
                ranks.append(rank)
                new_values.append(log_q[rank])
                if renorm is not None:
                    old_values.append(float(renorm[rank]))
                else:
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
        return torch.tensor(
            [weight_by_id[event_id] for event_id in sorted(weight_by_id.keys())],
            dtype=torch.float32,
            device=device,
        )

    @staticmethod
    def _chunk_events(events: list[BilevelEvent], chunk_size: int) -> list[list[BilevelEvent]]:
        return [events[start : start + chunk_size] for start in range(0, len(events), chunk_size)]

    def _release_cuda_cache(self) -> None:
        """Release temporary buffers after each memory-bounded retriever update."""
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def _reset_cuda_peak_memory_stats(self) -> None:
        if self.device.type == "cuda":
            # Some PyTorch builds reject torch.device objects for this
            # API. The leaf actor exposes one selected GPU, so the implicit
            # current device is both unambiguous and portable here.
            torch.cuda.reset_peak_memory_stats()

    def _peak_memory_allocated_gib(self) -> float:
        if self.device.type != "cuda":
            return 0.0
        return float(torch.cuda.max_memory_allocated() / 2**30)

    def _peak_mem_note(self) -> str:
        if self.device.type != "cuda":
            return ""
        return f" peak={self._peak_memory_allocated_gib():.1f}GiB"

    def _update_observation_metrics(self, update_start: float) -> dict[str, float]:
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        return {
            "bilevel/eta_update_duration_s": float(time.perf_counter() - update_start),
            "bilevel/eta_update_peak_memory_gib": self._peak_memory_allocated_gib(),
        }

    @staticmethod
    def _flatten_event_row_keys(events: list[BilevelEvent]) -> tuple[list[str], list[int]]:
        event_ids = []
        ranks = []
        for event in events:
            for rank in range(len(event.faiss_indices)):
                for _gold in event.gold_answers:
                    event_ids.append(event.event_id)
                    ranks.append(rank)
        return event_ids, ranks

    @staticmethod
    def _flatten_event_old_logqs_strict(events: list[BilevelEvent], device: torch.device) -> torch.Tensor:
        values = []
        for event in events:
            if not event.old_logprobs or len(event.old_logprobs) < len(event.faiss_indices):
                raise ValueError(
                    "chunked eta update requires old_logprobs for every candidate "
                    f"(event {event.event_id} has {len(event.old_logprobs)} old_logprobs "
                    f"for {len(event.faiss_indices)} candidates)"
                )
            renorm = BilevelEtaManager._renormalized_old_logqs(event)
            for rank in range(len(event.faiss_indices)):
                old_value = float(renorm[rank])
                for _gold in event.gold_answers:
                    values.append(old_value)
        return torch.tensor(values, dtype=torch.float32, device=device)

    def _post_update_top1_logq(self, events: list[BilevelEvent]) -> float | None:
        if not self.post_update_eta_metrics:
            return None
        metric_events = events
        if self.post_update_eta_metric_max_events > 0:
            metric_events = events[: self.post_update_eta_metric_max_events]
        with torch.no_grad():
            post_logqs = self._event_logqs(metric_events)
            top1_logqs = torch.stack(
                [log_q[event.selected_rank] for event, log_q in zip(metric_events, post_logqs, strict=True)]
            )
            return float(top1_logqs.mean().detach().cpu())

    def _update_chunked(
        self,
        events: list[BilevelEvent],
        theta_logp_rows: torch.Tensor,
        *,
        global_step: int,
        is_last_step: bool,
    ) -> EtaUpdateResult:
        """Gradient-accumulated variant of the single-graph update in :meth:`update`.

        Every loss here has the form (weighted sum over rows) / (weight sum), where the
        denominator does not depend on eta. Each chunk therefore contributes
        ``chunk_loss * (chunk_denominator / global_denominator)`` and the accumulated
        gradients equal the single-graph gradients exactly, while only one chunk's
        encoder activations are alive at a time. Callers must run
        ``apply_scheduled_values`` first and pass detached ``theta_logp_rows``.
        """
        if self.eta_loss_normalization != "none":
            raise ValueError("chunked eta update requires eta_loss_normalization=none")
        chunks = self._chunk_events(events, int(self.eta_update_chunk_size))

        # Theta rows follow build_likelihood_rows ordering: per event,
        # len(faiss_indices) * len(gold_answers) rows.
        row_counts = [len(event.faiss_indices) * len(event.gold_answers) for event in events]
        if theta_logp_rows.numel() != sum(row_counts):
            raise ValueError(
                f"theta_logp_rows has {theta_logp_rows.numel()} rows, expected {sum(row_counts)}"
            )
        cand_counts = [len(event.faiss_indices) for event in events]

        rag_weight_total = self._rag_weights(events, self.device).sum().clamp_min(1e-8)
        use_posterior = self.retriever_rl_credit == "posterior_topk"
        posterior_all = None
        if use_posterior:
            # The posterior credit depends only on detached inputs (behavior-policy
            # old log q and theta likelihoods), so it is computed once globally;
            # per-event softmax makes the chunk slices identical to a global pass.
            all_event_ids, all_ranks = self._flatten_event_row_keys(events)
            old_rows_all = self._flatten_event_old_logqs_strict(events, self.device)
            posterior_all = rag_posterior_from_logps(
                event_ids=all_event_ids,
                candidate_ranks=all_ranks,
                log_q=old_rows_all,
                logp_y=theta_logp_rows,
                temperature=self.posterior_temperature,
            )
            cand_weights_all = torch.tensor(
                [event.weight for event in events for _ in range(len(event.faiss_indices))],
                dtype=torch.float32,
                device=self.device,
            )
            rl_denom_total = (posterior_all.posterior.detach() * cand_weights_all).sum().clamp_min(1e-8)
        else:
            rl_denom_total = event_weights(events, device=self.device).sum().clamp_min(1e-8)

        update_start = time.perf_counter()
        mem_note = ""
        if self.device.type == "cuda":
            free_bytes, _ = torch.cuda.mem_get_info()
            mem_note = f" gpu_free={free_bytes / 2**30:.1f}GiB"
        print(
            f"[bilevel_eta] chunked update start: events={len(events)} chunks={len(chunks)} "
            f"chunk_size={self.eta_update_chunk_size}{mem_note}",
            flush=True,
        )
        self._reset_cuda_peak_memory_stats()
        self.eta_optim.zero_grad()
        rag_loss_total = 0.0
        rl_loss_total = 0.0
        eta_loss_total = 0.0
        row_offset = 0
        cand_offset = 0
        event_offset = 0
        for chunk in chunks:
            chunk_rows = sum(row_counts[event_offset : event_offset + len(chunk)])
            chunk_cands = sum(cand_counts[event_offset : event_offset + len(chunk)])
            theta_rows_chunk = theta_logp_rows[row_offset : row_offset + chunk_rows]

            logqs = self._event_logqs(chunk)
            event_ids, ranks, logq_rows = self._flatten_event_logqs(logqs, chunk)
            chunk_rag_weights = self._rag_weights(chunk, self.device)
            rag_out = rag_loss_from_logps(
                event_ids=event_ids,
                candidate_ranks=ranks,
                log_q=logq_rows,
                logp_y=theta_rows_chunk,
                weights=chunk_rag_weights,
            )
            rag_factor = float(chunk_rag_weights.sum().clamp_min(1e-8) / rag_weight_total)

            if use_posterior:
                (
                    candidate_event_ids,
                    candidate_ranks_chunk,
                    candidate_new_logq,
                    candidate_old_logq,
                    candidate_advantages,
                    candidate_weights,
                ) = self._flatten_event_candidates(logqs, chunk, self.device)
                posterior_slice = posterior_all.posterior[cand_offset : cand_offset + chunk_cands]
                slice_event_ids = posterior_all.event_ids[cand_offset : cand_offset + chunk_cands]
                slice_ranks = posterior_all.candidate_ranks[cand_offset : cand_offset + chunk_cands]
                if slice_event_ids != candidate_event_ids or slice_ranks != candidate_ranks_chunk:
                    raise ValueError("posterior candidate ordering does not match eta candidate ordering")
                chunk_rl_loss = clipped_retriever_ppo_topk_loss(
                    new_logprob=candidate_new_logq,
                    old_logprob=candidate_old_logq,
                    advantage=candidate_advantages,
                    credit=posterior_slice,
                    weights=candidate_weights,
                )
                chunk_rl_denom = (posterior_slice.detach() * candidate_weights).sum().clamp_min(1e-8)
            else:
                new_top1 = torch.stack(
                    [log_q[event.selected_rank] for event, log_q in zip(chunk, logqs, strict=True)]
                )
                old_top1 = self._selected_old_logqs(chunk, logqs, self.device)
                advantages = torch.tensor(
                    [event.advantage for event in chunk], dtype=torch.float32, device=self.device
                )
                chunk_weights = event_weights(chunk, device=self.device)
                chunk_rl_loss = clipped_retriever_ppo_loss(
                    new_logprob=new_top1,
                    old_logprob=old_top1,
                    advantage=advantages,
                    weights=chunk_weights,
                )
                chunk_rl_denom = chunk_weights.sum().clamp_min(1e-8)
            rl_factor = float(chunk_rl_denom / rl_denom_total)

            chunk_loss = weighted_eta_loss(
                rl_loss=rl_factor * chunk_rl_loss,
                rag_loss=rag_factor * rag_out.loss,
                eta_rl_weight=self.eta_rl_weight,
            )
            chunk_loss.backward()
            rag_loss_total += rag_factor * float(rag_out.loss.detach().cpu())
            rl_loss_total += rl_factor * float(chunk_rl_loss.detach().cpu())
            eta_loss_total += float(chunk_loss.detach().cpu())

            row_offset += chunk_rows
            cand_offset += chunk_cands
            event_offset += len(chunk)

        self._step_eta_optimizer()
        print(
            f"[bilevel_eta] chunked update done in {time.perf_counter() - update_start:.1f}s{self._peak_mem_note()}",
            flush=True,
        )

        posterior_metrics: dict[str, float] = {}
        if use_posterior and posterior_all.per_event_entropy.numel():
            posterior_metrics = {
                "bilevel/posterior_entropy_mean": float(
                    posterior_all.per_event_entropy.mean().detach().cpu()
                ),
                "bilevel/posterior_rank0_mean": float(posterior_all.per_event_rank0.mean().detach().cpu()),
                "bilevel/posterior_max_mean": float(posterior_all.per_event_max.mean().detach().cpu()),
            }

        top1_logq_mean = self._post_update_top1_logq(events)
        self.save_runtime_and_maybe_checkpoint(global_step=global_step, is_last_step=is_last_step)
        metrics = {
            "bilevel/num_events": float(len(events)),
            "bilevel/eta_update_skipped": 0.0,
            "bilevel/eta_update_interval": float(self.eta_update_interval(global_step)),
            "bilevel/internal_topk": float(self.internal_topk_at(global_step)),
            "bilevel/q_temperature": float(self.q_temperature),
            "bilevel/eta_marginal_loss": rag_loss_total,
            "bilevel/eta_rl_loss": rl_loss_total,
            "bilevel/eta_loss": eta_loss_total,
            "bilevel/eta_rl_weight": float(self.eta_rl_weight),
            "bilevel/eta_rl_credit_posterior_topk": float(use_posterior),
            "bilevel/posterior_temperature": float(self.posterior_temperature),
            "bilevel/post_update_eta_metrics": float(self.post_update_eta_metrics),
            "bilevel/eta_update_num_chunks": float(len(chunks)),
        }
        if top1_logq_mean is not None:
            metrics["bilevel/eta_top1_logq_mean"] = top1_logq_mean
        metrics.update(posterior_metrics)
        metrics.update(self._renorm_offset_metrics(events))
        metrics.update(self._update_observation_metrics(update_start))
        self._release_cuda_cache()
        return EtaUpdateResult(metrics=metrics)

    def _update_rl_only_chunked(
        self,
        events: list[BilevelEvent],
        *,
        global_step: int,
        is_last_step: bool,
    ) -> EtaUpdateResult:
        """Gradient-accumulated variant of :meth:`update_rl_only`; same equivalence
        argument as :meth:`_update_chunked`."""
        chunks = self._chunk_events(events, int(self.eta_update_chunk_size))
        weight_total = event_weights(events, device=self.device).sum().clamp_min(1e-8)

        update_start = time.perf_counter()
        mem_note = ""
        if self.device.type == "cuda":
            free_bytes, _ = torch.cuda.mem_get_info()
            mem_note = f" gpu_free={free_bytes / 2**30:.1f}GiB"
        self._reset_cuda_peak_memory_stats()
        print(
            f"[bilevel_eta] chunked rl-only update start: events={len(events)} chunks={len(chunks)}{mem_note}",
            flush=True,
        )
        self.eta_optim.zero_grad()
        rl_loss_total = 0.0
        for chunk in chunks:
            logqs = self._event_logqs(chunk)
            new_top1 = torch.stack(
                [log_q[event.selected_rank] for event, log_q in zip(chunk, logqs, strict=True)]
            )
            old_top1 = self._selected_old_logqs(chunk, logqs, self.device)
            advantages = torch.tensor(
                [event.advantage for event in chunk], dtype=torch.float32, device=self.device
            )
            chunk_weights = event_weights(chunk, device=self.device)
            chunk_loss = clipped_retriever_ppo_loss(
                new_logprob=new_top1,
                old_logprob=old_top1,
                advantage=advantages,
                weights=chunk_weights,
            )
            factor = float(chunk_weights.sum().clamp_min(1e-8) / weight_total)
            (factor * chunk_loss).backward()
            rl_loss_total += factor * float(chunk_loss.detach().cpu())
        self._step_eta_optimizer()
        print(
            f"[bilevel_eta] chunked rl-only update done in {time.perf_counter() - update_start:.1f}s{self._peak_mem_note()}",
            flush=True,
        )

        top1_logq_mean = self._post_update_top1_logq(events)
        self.save_runtime_and_maybe_checkpoint(global_step=global_step, is_last_step=is_last_step)
        metrics = {
            "bilevel/num_events": float(len(events)),
            "bilevel/eta_update_skipped": 0.0,
            "bilevel/eta_update_interval": float(self.eta_update_interval(global_step)),
            "bilevel/internal_topk": float(self.internal_topk_at(global_step)),
            "bilevel/q_temperature": float(self.q_temperature),
            "bilevel/eta_rl_only": 1.0,
            "bilevel/theta_likelihood_skipped": 1.0,
            "bilevel/theta_likelihood_rows": 0.0,
            "bilevel/eta_marginal_loss": 0.0,
            "bilevel/eta_rl_loss": rl_loss_total,
            "bilevel/eta_loss": rl_loss_total,
            "bilevel/eta_rl_weight": float(self.eta_rl_weight),
            "bilevel/eta_rl_credit_posterior_topk": 0.0,
            "bilevel/posterior_temperature": float(self.posterior_temperature),
            "bilevel/post_update_eta_metrics": float(self.post_update_eta_metrics),
            "bilevel/eta_update_num_chunks": float(len(chunks)),
        }
        if top1_logq_mean is not None:
            metrics["bilevel/eta_top1_logq_mean"] = top1_logq_mean
        metrics.update(self._renorm_offset_metrics(events))
        metrics.update(self._update_observation_metrics(update_start))
        self._release_cuda_cache()
        return EtaUpdateResult(metrics=metrics)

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

        self.apply_scheduled_values(global_step)
        theta_logp_rows = theta_logp_rows.to(self.device).detach().float()
        if self.eta_update_chunk_size > 0 and len(events) > self.eta_update_chunk_size:
            return self._update_chunked(
                events, theta_logp_rows, global_step=global_step, is_last_step=is_last_step
            )
        update_start = time.perf_counter()
        self._reset_cuda_peak_memory_stats()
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
            new_top1 = torch.stack(
                [log_q[event.selected_rank] for event, log_q in zip(events, logqs, strict=True)]
            )
            old_top1 = self._selected_old_logqs(events, logqs, self.device)
            advantages = torch.tensor(
                [event.advantage for event in events], dtype=torch.float32, device=self.device
            )
            retriever_rl_loss = clipped_retriever_ppo_loss(
                new_logprob=new_top1,
                old_logprob=old_top1,
                advantage=advantages,
                weights=event_weights(events, device=self.device),
            )
        rl_scale, rag_scale, normalization_metrics = self._eta_loss_scales(
            rl_loss=retriever_rl_loss,
            rag_loss=rag_loss,
        )
        eta_loss = weighted_eta_loss(
            rl_loss=retriever_rl_loss,
            rag_loss=rag_loss,
            eta_rl_weight=self.eta_rl_weight,
            rl_scale=rl_scale,
            rag_scale=rag_scale,
        )

        self.eta_optim.zero_grad()
        eta_loss.backward()
        self._step_eta_optimizer()

        top1_logq_mean: float | None = None
        if self.post_update_eta_metrics:
            metric_events = events
            if self.post_update_eta_metric_max_events > 0:
                metric_events = events[: self.post_update_eta_metric_max_events]
            with torch.no_grad():
                post_logqs = self._event_logqs(metric_events)
                top1_logqs = torch.stack(
                    [
                        log_q[event.selected_rank]
                        for event, log_q in zip(metric_events, post_logqs, strict=True)
                    ]
                )
                top1_logq_mean = float(top1_logqs.mean().detach().cpu())

        self.save_runtime_and_maybe_checkpoint(global_step=global_step, is_last_step=is_last_step)
        metrics = {
            "bilevel/num_events": float(len(events)),
            "bilevel/eta_update_skipped": 0.0,
            "bilevel/eta_update_interval": float(self.eta_update_interval(global_step)),
            "bilevel/internal_topk": float(self.internal_topk_at(global_step)),
            "bilevel/q_temperature": float(self.q_temperature),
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
        metrics.update(normalization_metrics)
        metrics.update(posterior_metrics)
        metrics.update(self._renorm_offset_metrics(events))
        metrics.update(self._update_observation_metrics(update_start))
        self._release_cuda_cache()
        return EtaUpdateResult(metrics=metrics)

    def update_rl_only(
        self,
        events: list[BilevelEvent],
        *,
        global_step: int,
        is_last_step: bool = False,
    ) -> EtaUpdateResult:
        self.apply_scheduled_values(global_step)
        if self.uses_theta_likelihood(global_step):
            raise ValueError(
                "update_rl_only is only valid for eta_rl_weight=1.0 and retriever_rl_credit=selected"
            )
        if not events:
            return EtaUpdateResult(metrics={"bilevel/num_events": 0.0})

        if self.eta_update_chunk_size > 0 and len(events) > self.eta_update_chunk_size:
            return self._update_rl_only_chunked(events, global_step=global_step, is_last_step=is_last_step)
        update_start = time.perf_counter()
        self._reset_cuda_peak_memory_stats()
        logqs = self._event_logqs(events)
        new_top1 = torch.stack(
            [log_q[event.selected_rank] for event, log_q in zip(events, logqs, strict=True)]
        )
        old_top1 = self._selected_old_logqs(events, logqs, self.device)
        advantages = torch.tensor(
            [event.advantage for event in events], dtype=torch.float32, device=self.device
        )
        retriever_rl_loss = clipped_retriever_ppo_loss(
            new_logprob=new_top1,
            old_logprob=old_top1,
            advantage=advantages,
            weights=event_weights(events, device=self.device),
        )

        self.eta_optim.zero_grad()
        retriever_rl_loss.backward()
        self._step_eta_optimizer()

        top1_logq_mean: float | None = None
        if self.post_update_eta_metrics:
            metric_events = events
            if self.post_update_eta_metric_max_events > 0:
                metric_events = events[: self.post_update_eta_metric_max_events]
            with torch.no_grad():
                post_logqs = self._event_logqs(metric_events)
                top1_logqs = torch.stack(
                    [
                        log_q[event.selected_rank]
                        for event, log_q in zip(metric_events, post_logqs, strict=True)
                    ]
                )
                top1_logq_mean = float(top1_logqs.mean().detach().cpu())

        self.save_runtime_and_maybe_checkpoint(global_step=global_step, is_last_step=is_last_step)
        metrics = {
            "bilevel/num_events": float(len(events)),
            "bilevel/eta_update_skipped": 0.0,
            "bilevel/eta_update_interval": float(self.eta_update_interval(global_step)),
            "bilevel/internal_topk": float(self.internal_topk_at(global_step)),
            "bilevel/q_temperature": float(self.q_temperature),
            "bilevel/eta_rl_only": 1.0,
            "bilevel/theta_likelihood_skipped": 1.0,
            "bilevel/theta_likelihood_rows": 0.0,
            "bilevel/eta_marginal_loss": 0.0,
            "bilevel/eta_rl_loss": float(retriever_rl_loss.detach().cpu()),
            "bilevel/eta_loss": float(retriever_rl_loss.detach().cpu()),
            "bilevel/eta_rl_weight": float(self.eta_rl_weight),
            "bilevel/eta_rl_credit_posterior_topk": 0.0,
            "bilevel/posterior_temperature": float(self.posterior_temperature),
            "bilevel/post_update_eta_metrics": float(self.post_update_eta_metrics),
        }
        if top1_logq_mean is not None:
            metrics["bilevel/eta_top1_logq_mean"] = top1_logq_mean
        metrics.update(self._renorm_offset_metrics(events))
        metrics.update(self._update_observation_metrics(update_start))
        self._release_cuda_cache()
        return EtaUpdateResult(metrics=metrics)

    def save_runtime_and_maybe_checkpoint(self, *, global_step: int, is_last_step: bool = False) -> None:
        latest_path = self.runtime_dir / "eta_latest"
        self.eta.save_adapter(latest_path)
        if self.reload_url:
            post_retriever_reload(
                self.reload_url,
                adapter_path=latest_path,
                version=f"global_step_{global_step}",
                q_temperature=float(self.q_temperature),
            )

        latest_json: dict[str, Any] = {"runtime_eta": str(latest_path), "global_step": global_step}
        if self.adapter_save_freq > 0 and (is_last_step or global_step % self.adapter_save_freq == 0):
            eta_dir = self.checkpoint_dir / f"global_step_{global_step}" / "eta"
            self.eta.save_adapter(eta_dir)
            latest_json.update({"checkpoint_eta": str(eta_dir)})
        self.runtime_dir.mkdir(parents=True, exist_ok=True)
        with open(self.runtime_dir / "latest.json", "w", encoding="utf-8") as f:
            json.dump(latest_json, f, indent=2)


class EtaSchedule:
    """Config-only view of the eta schedules: no model, index, or optimizer.

    Used by the trainer when the eta manager lives in a remote actor
    (bilevel_rag.eta_remote_actor), so per-step schedule queries stay local.
    Parsing and accessors are shared with BilevelEtaManager so both views
    resolve identical values from the same config.
    """

    def __init__(self, config: Any):
        bilevel_cfg = config.get("bilevel_rag", {}) or {}
        self.eta_rl_weight = float(bilevel_cfg.get("eta_rl_weight", 0.5))
        if self.eta_rl_weight < 0.0 or self.eta_rl_weight > 1.0:
            raise ValueError("bilevel_rag.eta_rl_weight must be in [0, 1]")
        self.q_temperature = float(bilevel_cfg.get("q_temperature", 1.0))
        self.retriever_rl_credit = str(bilevel_cfg.get("retriever_rl_credit", "selected"))
        if self.retriever_rl_credit not in {"selected", "posterior_topk"}:
            raise ValueError("bilevel_rag.retriever_rl_credit must be one of: selected, posterior_topk")
        self.posterior_temperature = float(bilevel_cfg.get("posterior_temperature", 1.0))
        if self.posterior_temperature <= 0.0:
            raise ValueError("bilevel_rag.posterior_temperature must be positive")
        self.eta_update_stage_steps, self.eta_update_intervals = BilevelEtaManager._parse_update_schedule(
            bilevel_cfg
        )
        default_internal_topk = int(bilevel_cfg.get("internal_topk", 10))
        self.internal_topk_stage_steps, self.internal_topk_values = (
            BilevelEtaManager._parse_int_value_schedule(
                bilevel_cfg,
                stage_key="internal_topk_stage_steps",
                values_key="internal_topk_values",
                default_stage_steps=[150],
                default_values=[default_internal_topk, 20],
                positive=True,
            )
        )
        self.eta_rl_weight_stage_steps, self.eta_rl_weight_values = (
            BilevelEtaManager._parse_float_value_schedule(
                bilevel_cfg,
                stage_key="eta_rl_weight_stage_steps",
                values_key="eta_rl_weight_values",
                default_stage_steps=[150],
                default_values=[self.eta_rl_weight, self.eta_rl_weight],
                min_value=0.0,
                max_value=1.0,
            )
        )
        self.q_temperature_stage_steps, self.q_temperature_values = (
            BilevelEtaManager._parse_float_value_schedule(
                bilevel_cfg,
                stage_key="q_temperature_stage_steps",
                values_key="q_temperature_values",
                default_stage_steps=[150],
                default_values=[self.q_temperature, self.q_temperature],
                min_value=0.0,
                min_exclusive=True,
            )
        )
        self.posterior_temperature_stage_steps, self.posterior_temperature_values = (
            BilevelEtaManager._parse_float_value_schedule(
                bilevel_cfg,
                stage_key="posterior_temperature_stage_steps",
                values_key="posterior_temperature_values",
                default_stage_steps=[150],
                default_values=[self.posterior_temperature, self.posterior_temperature],
                min_value=0.0,
                min_exclusive=True,
            )
        )

    # Shared implementations: identical resolution semantics to the manager.
    _scheduled_value = staticmethod(BilevelEtaManager._scheduled_value)
    internal_topk_at = BilevelEtaManager.internal_topk_at
    eta_rl_weight_at = BilevelEtaManager.eta_rl_weight_at
    q_temperature_at = BilevelEtaManager.q_temperature_at
    posterior_temperature_at = BilevelEtaManager.posterior_temperature_at
    eta_update_interval = BilevelEtaManager.eta_update_interval
    should_update = BilevelEtaManager.should_update
    uses_theta_likelihood = BilevelEtaManager.uses_theta_likelihood
