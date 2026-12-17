from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from bridge.rag.events import build_likelihood_rows
from bridge.rag.theta_payload import build_unpadded_theta_payload_from_rows
from visualization.loss_landscape.src.audit_data import ValidationExample


@dataclass(frozen=True)
class PolicyLossOutput:
    loss: torch.Tensor
    mean_logp: torch.Tensor
    mean_reward: float
    examples: int


def _first_device(model: torch.nn.Module) -> torch.device:
    for param in model.parameters():
        return param.device
    return torch.device("cpu")


def _pad_batch(rows: list[list[int]], pad_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    max_len = max(len(row) for row in rows)
    input_ids = []
    attention = []
    for row in rows:
        pad = [pad_id] * (max_len - len(row))
        input_ids.append(row + pad)
        attention.append([1] * len(row) + [0] * len(pad))
    return torch.tensor(input_ids, dtype=torch.long), torch.tensor(attention, dtype=torch.long)


def _target_mask(row_lengths: list[int], target_lengths: list[int], width: int) -> torch.Tensor:
    masks = []
    for row_len, target_len in zip(row_lengths, target_lengths, strict=True):
        target_start = max(row_len - target_len, 0)
        masks.append([1 if target_start <= pos < row_len else 0 for pos in range(width)])
    return torch.tensor(masks, dtype=torch.float32)


class CausalLmLandscapeEvaluator:
    def __init__(
        self,
        *,
        model_path: str,
        torch_dtype: str = "bfloat16",
        device_map: str = "auto",
    ):
        dtype = getattr(torch, torch_dtype) if torch_dtype else torch.bfloat16
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, use_fast=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=dtype,
            device_map=device_map,
            trust_remote_code=True,
        )
        self.model.eval()
        self.pad_id = (
            self.tokenizer.pad_token_id
            if self.tokenizer.pad_token_id is not None
            else self.tokenizer.eos_token_id
        )

    def row_logps_for_events(
        self, events: list[Any], *, max_length: int, micro_batch_size: int
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        rows = build_likelihood_rows(events)
        payload = build_unpadded_theta_payload_from_rows(
            tokenizer=self.tokenizer,
            rows=rows,
            max_length=max_length,
            micro_batch_size=micro_batch_size,
        )
        row_logps = []
        device = _first_device(self.model)
        with torch.inference_mode():
            for start in range(0, len(payload["input_ids"]), micro_batch_size):
                ids_rows = payload["input_ids"][start : start + micro_batch_size]
                row_lengths = payload["row_lengths"][start : start + micro_batch_size]
                target_lengths = payload["target_lengths"][start : start + micro_batch_size]
                input_ids, attention = _pad_batch(ids_rows, int(payload["pad_id"]))
                target = _target_mask(row_lengths, target_lengths, input_ids.shape[1])
                input_ids = input_ids.to(device)
                attention = attention.to(device)
                target = target.to(device)
                logits = (
                    self.model(input_ids=input_ids, attention_mask=attention, use_cache=False)
                    .logits[:, :-1, :]
                    .float()
                )
                labels = input_ids[:, 1:]
                token_logps = torch.log_softmax(logits, dim=-1).gather(-1, labels.unsqueeze(-1)).squeeze(-1)
                mask = target[:, 1:]
                row_logps.append((token_logps * mask).sum(dim=-1).detach().cpu())
        out = torch.cat(row_logps, dim=0) if row_logps else torch.empty(0)
        meta = {
            "rows": int(out.numel()),
            "row_length_mean": float(torch.tensor(payload["row_lengths"], dtype=torch.float32).mean())
            if payload["row_lengths"]
            else 0.0,
            "truncation_frac": float(torch.tensor(payload["row_truncated"], dtype=torch.float32).mean())
            if payload["row_truncated"]
            else 0.0,
        }
        return out, meta

    def policy_loss(
        self,
        examples: list[ValidationExample],
        *,
        max_length: int,
        micro_batch_size: int,
        advantage_mode: str,
    ) -> PolicyLossOutput:
        if not examples:
            zero = torch.tensor(0.0)
            return PolicyLossOutput(loss=zero, mean_logp=zero, mean_reward=0.0, examples=0)
        rewards = torch.tensor([ex.reward for ex in examples], dtype=torch.float32)
        if advantage_mode == "reward_centered":
            advantages = rewards - rewards.mean()
        elif advantage_mode == "reward":
            advantages = rewards
        else:
            raise ValueError(f"unsupported rl_advantage_mode: {advantage_mode}")
        device = _first_device(self.model)
        losses = []
        logps = []
        adv_chunks = []
        encoded_rows = []
        row_lengths = []
        target_lengths = []
        encoded_advantages = []
        for ex, adv in zip(examples, advantages.tolist(), strict=True):
            context_ids = self.tokenizer.encode(ex.input_text, add_special_tokens=False)
            target_ids = self.tokenizer.encode(ex.output_text, add_special_tokens=False)
            available_context = max(max_length - len(target_ids), 1)
            context_ids = context_ids[-available_context:]
            ids = (context_ids + target_ids)[:max_length]
            kept_context_len = min(len(context_ids), len(ids))
            kept_target_len = max(len(ids) - kept_context_len, 0)
            if kept_target_len <= 0:
                continue
            encoded_rows.append(ids)
            row_lengths.append(len(ids))
            target_lengths.append(kept_target_len)
            encoded_advantages.append(float(adv))
        if not encoded_rows:
            zero = torch.tensor(0.0)
            return PolicyLossOutput(loss=zero, mean_logp=zero, mean_reward=float(rewards.mean()), examples=0)
        with torch.inference_mode():
            cursor = 0
            for start in range(0, len(encoded_rows), micro_batch_size):
                ids_rows = encoded_rows[start : start + micro_batch_size]
                lengths = row_lengths[start : start + micro_batch_size]
                targets = target_lengths[start : start + micro_batch_size]
                input_ids, attention = _pad_batch(ids_rows, self.pad_id)
                target = _target_mask(lengths, targets, input_ids.shape[1])
                bsz = input_ids.shape[0]
                adv = torch.tensor(
                    encoded_advantages[cursor : cursor + bsz], dtype=torch.float32, device=device
                )
                cursor += bsz
                input_ids = input_ids.to(device)
                attention = attention.to(device)
                target = target.to(device)
                logits = (
                    self.model(input_ids=input_ids, attention_mask=attention, use_cache=False)
                    .logits[:, :-1, :]
                    .float()
                )
                labels = input_ids[:, 1:]
                token_logps = torch.log_softmax(logits, dim=-1).gather(-1, labels.unsqueeze(-1)).squeeze(-1)
                mask = target[:, 1:]
                denom = mask.sum(dim=-1).clamp_min(1.0)
                seq_logp = (token_logps * mask).sum(dim=-1) / denom
                losses.append((-adv * seq_logp).detach().cpu())
                logps.append(seq_logp.detach().cpu())
                adv_chunks.append(adv.detach().cpu())
        per_example_loss = torch.cat(losses, dim=0)
        mean_logp = torch.cat(logps, dim=0).mean()
        return PolicyLossOutput(
            loss=per_example_loss.mean(),
            mean_logp=mean_logp,
            mean_reward=float(rewards.mean()),
            examples=int(per_example_loss.numel()),
        )
