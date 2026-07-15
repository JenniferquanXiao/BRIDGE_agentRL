import pytest
import torch

from verl_tool.bilevel_rag.eta.query_encoder import set_lora_trainable_only
from verl_tool.bilevel_rag.eta.updater import BilevelEtaManager


def test_trainable_lora_parameters_stay_fp32_with_fp16_backbone():
    model = torch.nn.Module()
    model.backbone = torch.nn.Linear(2, 2).half()
    model.lora_A = torch.nn.Linear(2, 2, bias=False).half()

    set_lora_trainable_only(model, trainable=True)

    assert model.backbone.weight.dtype == torch.float16
    assert not model.backbone.weight.requires_grad
    assert model.lora_A.weight.dtype == torch.float32
    assert model.lora_A.weight.requires_grad


def test_eta_optimizer_rejects_nonfinite_gradient():
    manager = BilevelEtaManager.__new__(BilevelEtaManager)
    manager.eta = torch.nn.Linear(1, 1, bias=False)
    manager.eta_optim = torch.optim.AdamW(manager.eta.parameters(), lr=1e-5)
    parameter = next(manager.eta.parameters())
    parameter.grad = torch.full_like(parameter, float("inf"))

    with pytest.raises(FloatingPointError, match="non-finite eta gradient"):
        manager._step_eta_optimizer()
