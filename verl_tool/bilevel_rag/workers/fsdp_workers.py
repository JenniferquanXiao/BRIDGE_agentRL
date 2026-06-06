"""FSDP worker extension for detached bilevel theta likelihood scoring."""

from __future__ import annotations

import torch

from verl import DataProto
from verl.single_controller.base.decorator import make_nd_compute_dataproto_dispatch_fn, register
from verl.utils.device import get_device_id
from verl.utils.fsdp_utils import load_fsdp_model_to_gpu, offload_fsdp_model_to_cpu
from verl.utils.profiler import DistProfiler
from verl.utils.torch_functional import logprobs_from_logits
from verl.workers.fsdp_workers import ActorRolloutRefWorker as VerlActorRolloutRefWorker
from verl.workers.fsdp_workers import AsyncActorRolloutRefWorker as VerlAsyncActorRolloutRefWorker

from verl_tool.bilevel_rag.rag.theta_payload import build_theta_payload_from_rows


class _BilevelActorMixin:
    """Add only the detached theta scorer; keep the original actor update path."""

    def _payload_row_logps(self, payload: dict, temperature: float) -> torch.Tensor:
        input_ids = torch.as_tensor(payload["input_ids"], dtype=torch.long, device=get_device_id())
        attention_mask = torch.as_tensor(payload["attention_mask"], dtype=torch.long, device=get_device_id())
        target_mask = torch.as_tensor(payload["target_mask"], dtype=torch.float32, device=get_device_id())
        position_ids = payload.get("position_ids")
        if position_ids is None:
            position_ids = attention_mask.cumsum(dim=-1) - 1
            position_ids = position_ids.clamp_min(0)
        else:
            position_ids = torch.as_tensor(position_ids, dtype=torch.long, device=get_device_id())

        micro_bsz = int(payload.get("micro_batch_size", 1))
        row_logps = []
        device_name = getattr(self, "device_name", "cuda" if torch.cuda.is_available() else "cpu")
        device_type = str(device_name).split(":", 1)[0]
        autocast_enabled = device_type != "cpu"
        for start in range(0, input_ids.shape[0], micro_bsz):
            end = min(start + micro_bsz, input_ids.shape[0])
            with torch.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=autocast_enabled):
                output = self.actor_module_fsdp(
                    input_ids=input_ids[start:end],
                    attention_mask=attention_mask[start:end],
                    position_ids=position_ids[start:end],
                    use_cache=False,
                )
                logits = output.logits[:, :-1, :].float() / temperature
                labels = input_ids[start:end, 1:]
                token_logps = logprobs_from_logits(logits, labels)
                mask = target_mask[start:end, 1:]
                row_logps.append((token_logps * mask).sum(dim=-1))
        return torch.cat(row_logps, dim=0)

    @register(dispatch_mode=make_nd_compute_dataproto_dispatch_fn(mesh_name="actor"))
    @DistProfiler.annotate(color="purple", role="bilevel_compute_logp")
    def compute_bilevel_logp(self, data: DataProto):
        assert self._is_actor
        if self._is_offload_param:
            load_fsdp_model_to_gpu(self.actor_module_fsdp)
        rows = {key: value.tolist() for key, value in data.non_tensor_batch.items()}
        max_length = int(data.meta_info.get("max_length", self.config.rollout.get("max_model_len", 4096)))
        micro_batch_size = int(data.meta_info.get("micro_batch_size", 1))
        payload = build_theta_payload_from_rows(
            tokenizer=self.tokenizer,
            rows=rows,
            max_length=max_length,
            micro_batch_size=micro_batch_size,
        )
        was_training = self.actor_module_fsdp.training
        self.actor_module_fsdp.eval()
        with torch.no_grad():
            logp = self._payload_row_logps(payload, temperature=float(data.meta_info.get("temperature", 1.0)))
        if was_training:
            self.actor_module_fsdp.train()
        out = DataProto.from_dict(tensors={"bilevel_logp": logp.detach().cpu()})
        if self._is_offload_param:
            offload_fsdp_model_to_cpu(self.actor_module_fsdp)
        return out


class ActorRolloutRefWorker(_BilevelActorMixin, VerlActorRolloutRefWorker):
    pass


class AsyncActorRolloutRefWorker(_BilevelActorMixin, VerlAsyncActorRolloutRefWorker):
    pass
