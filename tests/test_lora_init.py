import torch

from bridge.eta.query_encoder import apply_lora_paper_initialization, set_lora_trainable_only


class FakeLoraLayer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lora_A = torch.nn.ModuleDict({"default": torch.nn.Linear(4, 2, bias=False)})
        self.lora_B = torch.nn.ModuleDict({"default": torch.nn.Linear(2, 4, bias=False)})


def test_lora_paper_initialization_zeroes_b_and_randomizes_a():
    layer = FakeLoraLayer()
    torch.nn.init.zeros_(layer.lora_A["default"].weight)
    torch.nn.init.ones_(layer.lora_B["default"].weight)
    apply_lora_paper_initialization(layer, init_std=0.02)
    assert not torch.allclose(
        layer.lora_A["default"].weight, torch.zeros_like(layer.lora_A["default"].weight)
    )
    torch.testing.assert_close(
        layer.lora_B["default"].weight, torch.zeros_like(layer.lora_B["default"].weight)
    )


class FakeMixedModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.base = torch.nn.Linear(4, 4)
        self.lora_A_default = torch.nn.Linear(4, 2, bias=False)
        self.lora_B_default = torch.nn.Linear(2, 4, bias=False)


def test_set_lora_trainable_only_freezes_base_parameters():
    model = FakeMixedModel()
    set_lora_trainable_only(model, trainable=True)
    trainable = {name: param.requires_grad for name, param in model.named_parameters()}
    assert not trainable["base.weight"]
    assert not trainable["base.bias"]
    assert trainable["lora_A_default.weight"]
    assert trainable["lora_B_default.weight"]
