"""E5 query encoder with trainable query-side LoRA."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel, AutoTokenizer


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
    output_dimension: int = 0
    query_instruction: str = "Given a web search query, retrieve relevant passages that answer the query"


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
    """Frozen E5 backbone with trainable query-side LoRA adapters."""

    def __init__(self, config: QueryEncoderConfig, adapter_path: str | None = None, trainable: bool = True):
        super().__init__()
        try:
            from peft import LoraConfig, PeftModel, TaskType, get_peft_model
        except Exception as exc:  # pragma: no cover - dependency error is clearer at runtime
            raise RuntimeError("bilevel RAG requires the `peft` package for E5 LoRA adapters") from exc

        self.config = config
        self.tokenizer = AutoTokenizer.from_pretrained(
            config.model_path, use_fast=True, trust_remote_code=False
        )
        backbone_config = AutoConfig.from_pretrained(config.model_path)
        if backbone_config.model_type != "bert":
            raise ValueError("Expected an E5-base-v2 BERT encoder")
        dtype = torch.float16 if config.use_fp16 else torch.float32
        base = AutoModel.from_pretrained(config.model_path, torch_dtype=dtype, trust_remote_code=False)
        self.output_dimension = config.output_dimension or backbone_config.hidden_size
        if not 1 <= self.output_dimension <= backbone_config.hidden_size:
            raise ValueError("Embedding dimension exceeds encoder hidden size")
        if self.output_dimension != backbone_config.hidden_size:
            raise ValueError("E5 requires its native embedding dimension")
        if adapter_path and (Path(adapter_path) / "bridge_encoder.json").exists():
            import json

            saved = json.loads((Path(adapter_path) / "bridge_encoder.json").read_text())
            expected = {
                "model_type": backbone_config.model_type,
                "dimension": self.output_dimension,
                "query_instruction": config.query_instruction,
            }
            if saved != expected:
                raise ValueError(f"Adapter encoding settings mismatch: {saved} != {expected}")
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
        return F.normalize(emb[:, : self.output_dimension].float(), dim=-1)

    def save_adapter(self, path: str | os.PathLike[str]) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(path)
        import json

        metadata = {
            "model_type": "bert",
            "dimension": self.output_dimension,
            "query_instruction": self.config.query_instruction,
        }
        (path / "bridge_encoder.json").write_text(json.dumps(metadata, indent=2) + "\n")
