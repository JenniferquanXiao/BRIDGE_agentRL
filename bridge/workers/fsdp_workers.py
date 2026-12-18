"""FSDP worker extension for detached bilevel theta likelihood scoring."""

from __future__ import annotations

import time

import torch
import torch.distributed as dist

from verl import DataProto
from verl.single_controller.base.decorator import make_nd_compute_dataproto_dispatch_fn, register
from verl.utils.device import get_device_id
from verl.utils.fsdp_utils import load_fsdp_model_to_gpu, offload_fsdp_model_to_cpu
from verl.utils.profiler import DistProfiler
from verl.utils.torch_functional import logprobs_from_logits
from verl.workers.fsdp_workers import ActorRolloutRefWorker as VerlActorRolloutRefWorker
from verl.workers.fsdp_workers import AsyncActorRolloutRefWorker as VerlAsyncActorRolloutRefWorker

from bridge.rag.theta_payload import build_unpadded_theta_payload_from_rows


def _as_bool(value, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def _trim_microbatch_to_active_length(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    position_ids: torch.Tensor,
    target_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    lengths = attention_mask.long().sum(dim=-1)
    seq_len = int(lengths.max().item()) if lengths.numel() else input_ids.shape[-1]
    seq_len = max(2, min(seq_len, input_ids.shape[-1]))
    return (
        input_ids[:, :seq_len],
        attention_mask[:, :seq_len],
        position_ids[:, :seq_len],
        target_mask[:, :seq_len],
    )


def _split_partitions_to_count(partitions: list[list[int]], target_count: int) -> list[list[int]]:
    if target_count < len(partitions):
        raise ValueError("target_count must be at least the current number of partitions")
    partitions = [list(partition) for partition in partitions]
    while len(partitions) < target_count:
        split_idx = max(range(len(partitions)), key=lambda idx: len(partitions[idx]))
        partition = partitions[split_idx]
        if len(partition) <= 1:
            raise RuntimeError(
                "cannot split bilevel theta likelihood partitions enough to match distributed microbatch count"
            )
        mid = len(partition) // 2
        partitions[split_idx : split_idx + 1] = [partition[:mid], partition[mid:]]
    return partitions


def _length_bucket_partitions_from_lengths(
    lengths: torch.Tensor,
    *,
    max_token_len: int,
    sort_rows: bool = True,
    sync_across_ranks: bool = True,
) -> list[list[int]]:
    lengths = lengths.long().cpu()
    if lengths.numel() == 0:
        return []
    max_seq_len = int(lengths.max().item())
    if max_token_len < max_seq_len:
        raise ValueError(
            "bilevel_rag.theta_likelihood_max_token_len_per_gpu must be at least the "
            f"active max sequence length. Got {max_token_len=} and {max_seq_len=}"
        )

    if sort_rows:
        order = torch.argsort(lengths, descending=True, stable=True).tolist()
    else:
        order = list(range(int(lengths.numel())))

    partitions: list[list[int]] = []
    current: list[int] = []
    current_max = 0
    for idx in order:
        seq_len = int(lengths[idx].item())
        next_max = max(current_max, seq_len)
        if current and next_max * (len(current) + 1) > max_token_len:
            partitions.append(current)
            current = []
            current_max = 0
            next_max = seq_len
        current.append(int(idx))
        current_max = next_max
    if current:
        partitions.append(current)

    target_count = len(partitions)
    if sync_across_ranks and dist.is_available() and dist.is_initialized():
        count = torch.tensor([target_count], dtype=torch.long, device=get_device_id())
        dist.all_reduce(count, op=dist.ReduceOp.MAX)
        target_count = int(count.item())

    return _split_partitions_to_count(partitions, target_count)


def _length_bucket_partitions(
    attention_mask: torch.Tensor,
    *,
    max_token_len: int,
    sort_rows: bool = True,
    sync_across_ranks: bool = True,
) -> list[list[int]]:
    lengths = attention_mask.long().sum(dim=-1)
    return _length_bucket_partitions_from_lengths(
        lengths,
        max_token_len=max_token_len,
        sort_rows=sort_rows,
        sync_across_ranks=sync_across_ranks,
    )


def _tensor_position_ids(attention_mask: torch.Tensor) -> torch.Tensor:
    return (attention_mask.long().cumsum(dim=-1) - 1).clamp_min(0)


def _pad_unpadded_partition(
    payload: dict,
    partition: list[int],
    *,
    device: torch.device | int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    row_lengths = [int(payload["row_lengths"][idx]) for idx in partition]
    target_lengths = [int(payload["target_lengths"][idx]) for idx in partition]
    seq_len = max(2, max(row_lengths))
    pad_id = int(payload.get("pad_id", 0))
    input_ids = torch.full((len(partition), seq_len), pad_id, dtype=torch.long, device=device)
    for row, idx in enumerate(partition):
        ids = payload["input_ids"][idx]
        input_ids[row, : len(ids)] = torch.as_tensor(ids, dtype=torch.long, device=device)

    row_lengths_t = torch.as_tensor(row_lengths, dtype=torch.long, device=device)
    target_lengths_t = torch.as_tensor(target_lengths, dtype=torch.long, device=device)
    positions = torch.arange(seq_len, dtype=torch.long, device=device).unsqueeze(0)
    attention_mask = positions < row_lengths_t.unsqueeze(1)
    target_start = (row_lengths_t - target_lengths_t).clamp_min(0)
    target_mask = (positions >= target_start.unsqueeze(1)) & (positions < row_lengths_t.unsqueeze(1))
    position_ids = _tensor_position_ids(attention_mask)
    return input_ids, attention_mask.long(), position_ids, target_mask.float()


class _BilevelActorMixin:
    """Add only the detached theta scorer; keep the original actor update path."""

    def _payload_row_logps(self, payload: dict, temperature: float) -> tuple[torch.Tensor, dict[str, float]]:
        use_unpadded = _as_bool(payload.get("unpadded"), default=False)
        device = get_device_id()
        micro_bsz = int(payload.get("micro_batch_size", 1))
        use_dynamic_bsz = _as_bool(payload.get("use_dynamic_bsz"), default=False)
        sort_rows = _as_bool(payload.get("sort_rows"), default=True)
        adaptive_bsz = _as_bool(payload.get("adaptive_bsz"), default=False)
        if adaptive_bsz and dist.is_available() and dist.is_initialized():
            raise ValueError(
                "bilevel_rag.theta_likelihood_adaptive_bsz is debug-only and is disabled for distributed FSDP. "
                "Use a fixed bilevel_rag.theta_likelihood_max_token_len_per_gpu for real runs."
            )

        if use_unpadded:
            row_lengths = torch.as_tensor(payload["row_lengths"], dtype=torch.long)
            num_rows = int(row_lengths.numel())
            if use_dynamic_bsz:
                max_token_len = int(payload.get("max_token_len_per_gpu", 8192))
                partitions = _length_bucket_partitions_from_lengths(
                    row_lengths,
                    max_token_len=max_token_len,
                    sort_rows=sort_rows,
                    sync_across_ranks=True,
                )
            else:
                max_token_len = 0
                partitions = [
                    list(range(start, min(start + micro_bsz, num_rows)))
                    for start in range(0, num_rows, micro_bsz)
                ]
            row_logps = torch.empty((num_rows,), dtype=torch.float32, device=device)
        else:
            input_ids = torch.as_tensor(payload["input_ids"], dtype=torch.long, device=device)
            attention_mask = torch.as_tensor(payload["attention_mask"], dtype=torch.long, device=device)
            target_mask = torch.as_tensor(payload["target_mask"], dtype=torch.float32, device=device)
            position_ids = payload.get("position_ids")
            if position_ids is None:
                position_ids = _tensor_position_ids(attention_mask)
            else:
                position_ids = torch.as_tensor(position_ids, dtype=torch.long, device=device)
            if use_dynamic_bsz:
                max_token_len = int(payload.get("max_token_len_per_gpu", 8192))
                partitions = _length_bucket_partitions(
                    attention_mask,
                    max_token_len=max_token_len,
                    sort_rows=sort_rows,
                    sync_across_ranks=True,
                )
            else:
                max_token_len = 0
                partitions = [
                    list(range(start, min(start + micro_bsz, input_ids.shape[0])))
                    for start in range(0, input_ids.shape[0], micro_bsz)
                ]
            row_logps = torch.empty((input_ids.shape[0],), dtype=torch.float32, device=input_ids.device)

        device_name = getattr(self, "device_name", "cuda" if torch.cuda.is_available() else "cpu")
        device_type = str(device_name).split(":", 1)[0]
        autocast_enabled = device_type != "cpu"
        prep_s = 0.0
        forward_s = 0.0
        for partition in partitions:
            prep_start = time.perf_counter()
            idx = torch.as_tensor(partition, dtype=torch.long, device=device)
            if use_unpadded:
                mb_input_ids, mb_attention_mask, mb_position_ids, mb_target_mask = _pad_unpadded_partition(
                    payload,
                    partition,
                    device=device,
                )
            else:
                mb_input_ids, mb_attention_mask, mb_position_ids, mb_target_mask = (
                    _trim_microbatch_to_active_length(
                        input_ids.index_select(0, idx),
                        attention_mask.index_select(0, idx),
                        position_ids.index_select(0, idx),
                        target_mask.index_select(0, idx),
                    )
                )
            prep_s += time.perf_counter() - prep_start
            forward_start = time.perf_counter()
            with torch.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=autocast_enabled):
                output = self.actor_module_fsdp(
                    input_ids=mb_input_ids,
                    attention_mask=mb_attention_mask,
                    position_ids=mb_position_ids,
                    use_cache=False,
                )
                logits = output.logits[:, :-1, :].float() / temperature
                labels = mb_input_ids[:, 1:]
                # The fused verl kernel requires CUDA even when the inputs are on CPU.
                if logits.is_cuda:
                    token_logps = logprobs_from_logits(logits, labels)
                else:
                    token_logps = logits.log_softmax(-1).gather(-1, labels.unsqueeze(-1)).squeeze(-1)
                mask = mb_target_mask[:, 1:]
                row_logps.index_copy_(0, idx, (token_logps * mask).sum(dim=-1).float())
            forward_s += time.perf_counter() - forward_start
        metrics = {
            "num_micro_batches": float(len(partitions)),
            "max_token_len_per_gpu": float(max_token_len),
            "microbatch_prep_s": float(prep_s),
            "forward_s": float(forward_s),
        }
        return row_logps, metrics

    @register(dispatch_mode=make_nd_compute_dataproto_dispatch_fn(mesh_name="actor"))
    @DistProfiler.annotate(color="purple", role="bilevel_compute_logp")
    def compute_bilevel_logp(self, data: DataProto):
        assert self._is_actor
        if self._is_offload_param:
            load_fsdp_model_to_gpu(self.actor_module_fsdp)
        rows = {key: value.tolist() for key, value in data.non_tensor_batch.items()}
        max_length = int(data.meta_info.get("max_length", self.config.rollout.get("max_model_len", 4096)))
        micro_batch_size = int(data.meta_info.get("micro_batch_size", 1))
        use_dynamic_bsz = _as_bool(data.meta_info.get("use_dynamic_bsz"), default=True)
        sort_rows = _as_bool(data.meta_info.get("sort_rows"), default=True)
        adaptive_bsz = _as_bool(data.meta_info.get("adaptive_bsz"), default=False)
        payload_start = time.perf_counter()
        payload = build_unpadded_theta_payload_from_rows(
            tokenizer=self.tokenizer,
            rows=rows,
            max_length=max_length,
            micro_batch_size=micro_batch_size,
        )
        payload_s = time.perf_counter() - payload_start
        payload["use_dynamic_bsz"] = use_dynamic_bsz
        payload["sort_rows"] = sort_rows
        payload["adaptive_bsz"] = adaptive_bsz
        payload["max_token_len_per_gpu"] = int(data.meta_info.get("max_token_len_per_gpu", 8192))
        was_training = self.actor_module_fsdp.training
        self.actor_module_fsdp.eval()
        with torch.inference_mode():
            logp, likelihood_metrics = self._payload_row_logps(
                payload,
                temperature=float(data.meta_info.get("temperature", 1.0)),
            )
        if was_training:
            self.actor_module_fsdp.train()
        row_lengths = torch.as_tensor(payload["row_lengths"], dtype=torch.float32)
        row_truncated = torch.as_tensor(payload["row_truncated"], dtype=torch.float32)
        row_num_micro_batches = torch.full_like(row_lengths, float(likelihood_metrics["num_micro_batches"]))
        row_max_token_len = torch.full_like(row_lengths, float(likelihood_metrics["max_token_len_per_gpu"]))
        row_payload_s = torch.full_like(row_lengths, float(payload_s))
        row_microbatch_prep_s = torch.full_like(row_lengths, float(likelihood_metrics["microbatch_prep_s"]))
        row_forward_s = torch.full_like(row_lengths, float(likelihood_metrics["forward_s"]))
        out = DataProto.from_dict(
            tensors={
                "bilevel_logp": logp.detach().cpu(),
                "bilevel_row_length": row_lengths.cpu(),
                "bilevel_row_truncated": row_truncated.cpu(),
                "bilevel_row_num_micro_batches": row_num_micro_batches.cpu(),
                "bilevel_row_max_token_len_per_gpu": row_max_token_len.cpu(),
                "bilevel_row_payload_s": row_payload_s.cpu(),
                "bilevel_row_microbatch_prep_s": row_microbatch_prep_s.cpu(),
                "bilevel_row_forward_s": row_forward_s.cpu(),
            }
        )
        if self._is_offload_param:
            offload_fsdp_model_to_cpu(self.actor_module_fsdp)
        return out


class ActorRolloutRefWorker(_BilevelActorMixin, VerlActorRolloutRefWorker):
    pass


class AsyncActorRolloutRefWorker(_BilevelActorMixin, VerlAsyncActorRolloutRefWorker):
    pass
