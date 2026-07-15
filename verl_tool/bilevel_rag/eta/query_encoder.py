"""E5 query encoder with paper-style LoRA initialization."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer


@dataclass
class QueryEncoderConfig:
    model_path: str
    lora_rank: int = 16
    lora_alpha: int = 16
    lora_dropout: float = 0.0
    target_modules: tuple[str, ...] = ("query", "value")
    init_std: float = 0.02
    max_length: int = 256
    pooling_method: str = "mean"
    use_fp16: bool = True


def mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask[..., None].bool()
    hidden = last_hidden_state.masked_fill(~mask, 0.0)
    return hidden.sum(dim=1) / attention_mask.sum(dim=1).clamp_min(1)[..., None]


def apply_lora_paper_initialization(model: torch.nn.Module, init_std: float = 0.02) -> None:
    """Initialize LoRA A ~ N(0, std), LoRA B = 0 as in the LoRA paper."""

    for module in model.modules():
        lora_a = getattr(module, "lora_A", None)
        lora_b = getattr(module, "lora_B", None)
        if lora_a is not None:
            for adapter in lora_a.values():
                torch.nn.init.normal_(adapter.weight, mean=0.0, std=init_std)
        if lora_b is not None:
            for adapter in lora_b.values():
                torch.nn.init.zeros_(adapter.weight)


def set_lora_trainable_only(model: torch.nn.Module, trainable: bool = True) -> None:
    """Freeze the backbone and keep trainable LoRA weights in stable FP32."""

    for name, param in model.named_parameters():
        is_lora = "lora_" in name
        if is_lora and trainable and param.dtype != torch.float32:
            param.data = param.data.float()
        if is_lora and not torch.isfinite(param).all():
            raise FloatingPointError(f"non-finite LoRA adapter parameter: {name}")
        param.requires_grad_(is_lora and trainable)


class E5QueryEncoder(torch.nn.Module):
    """Frozen E5 base with trainable LoRA query-side adapters."""

    def __init__(self, config: QueryEncoderConfig, adapter_path: str | None = None, trainable: bool = True):
        super().__init__()
        try:
            from peft import LoraConfig, PeftModel, TaskType, get_peft_model
        except Exception as exc:  # pragma: no cover - dependency error is clearer at runtime
            raise RuntimeError("bilevel RAG requires the `peft` package for E5 LoRA adapters") from exc

        self.config = config
        self.tokenizer = AutoTokenizer.from_pretrained(config.model_path, use_fast=True, trust_remote_code=True)
        base = AutoModel.from_pretrained(config.model_path, trust_remote_code=True)
        for param in base.parameters():
            param.requires_grad_(False)

        if adapter_path and Path(adapter_path).exists():
            self.model = PeftModel.from_pretrained(base, adapter_path, is_trainable=trainable)
        else:
            lora_config = LoraConfig(
                task_type=TaskType.FEATURE_EXTRACTION,
                r=config.lora_rank,
                lora_alpha=config.lora_alpha,
                lora_dropout=config.lora_dropout,
                target_modules=list(config.target_modules),
                bias="none",
            )
            self.model = get_peft_model(base, lora_config)
            apply_lora_paper_initialization(self.model, init_std=config.init_std)

        if config.use_fp16:
            self.model = self.model.half()
        self.model.train(trainable)
        set_lora_trainable_only(self.model, trainable=trainable)

    def encode(self, queries: str | Iterable[str], add_e5_prefix: bool = True) -> torch.Tensor:
        if isinstance(queries, str):
            queries = [queries]
        queries = list(queries)
        if add_e5_prefix:
            queries = [q if q.startswith("query: ") else f"query: {q}" for q in queries]
        device = next(self.model.parameters()).device
        inputs = self.tokenizer(
            queries,
            max_length=self.config.max_length,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}
        output = self.model(**inputs, return_dict=True)
        emb = mean_pool(output.last_hidden_state, inputs["attention_mask"])
        return F.normalize(emb.float(), dim=-1)

    def save_adapter(self, path: str | os.PathLike[str]) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(path)
