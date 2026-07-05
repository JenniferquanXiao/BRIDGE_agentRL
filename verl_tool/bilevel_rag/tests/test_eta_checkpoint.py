from pathlib import Path
from unittest.mock import patch

import torch

from verl_tool.bilevel_rag.eta import updater
from verl_tool.bilevel_rag.eta.query_encoder import QueryEncoderConfig


class TinyEta(torch.nn.Module):
    def __init__(self, config=None, adapter_path=None, trainable=True, weight=0.0):
        super().__init__()
        if adapter_path is not None:
            state = torch.load(Path(adapter_path) / "adapter.pt", weights_only=False)
            weight = float(state["weight"])
        self.weight = torch.nn.Parameter(torch.tensor([weight], dtype=torch.float32), requires_grad=trainable)

    def save_adapter(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        torch.save({"weight": float(self.weight.detach())}, path / "adapter.pt")


def make_manager(weight=0.0):
    manager = updater.BilevelEtaManager.__new__(updater.BilevelEtaManager)
    manager.device = torch.device("cpu")
    manager.query_cfg = QueryEncoderConfig(model_path="tiny-e5", use_fp16=False)
    manager.eta = TinyEta(weight=weight)
    manager.eta_lr = 0.01
    manager.eta_weight_decay = 0.0
    manager.eta_optim = manager._build_optimizer()
    manager.q_temperature = 1.0
    manager.eta_rl_weight = 0.5
    manager.retriever_rl_credit = "selected"
    manager.posterior_temperature = 1.0
    manager.eta_update_stage_steps = ()
    manager.eta_update_intervals = (1,)
    manager.internal_topk_stage_steps = ()
    manager.internal_topk_values = (10,)
    manager.eta_rl_weight_stage_steps = ()
    manager.eta_rl_weight_values = (0.5,)
    manager.q_temperature_stage_steps = ()
    manager.q_temperature_values = (1.0,)
    manager.posterior_temperature_stage_steps = ()
    manager.posterior_temperature_values = (1.0,)
    manager.eta_loss_normalization = "none"
    manager.eta_loss_norm_ema_beta = 0.95
    manager.eta_loss_norm_eps = 1e-8
    manager.eta_loss_norm_clip = 100.0
    manager._eta_loss_norm_ema = {"rl": None, "rag": None}
    manager.eta_update_chunk_size = 0
    manager.eta_cpu_threads = 0
    manager.eta_query_batch_size = 256
    manager.post_update_eta_metrics = True
    manager.post_update_eta_metric_max_events = 0
    return manager


def test_eta_checkpoint_saves_adapter_optimizer_and_metadata(tmp_path):
    manager = make_manager(weight=2.0)
    loss = manager.eta.weight.square().sum()
    loss.backward()
    manager.eta_optim.step()

    step_dir = tmp_path / "global_step_400"
    eta_root = manager.save_checkpoint(step_dir, global_step=400)

    assert eta_root == step_dir / "bilevel_eta"
    assert (eta_root / "adapter" / "adapter.pt").exists()
    assert (eta_root / "optimizer.pt").exists()
    assert (eta_root / "eta_state.json").exists()


def test_eta_checkpoint_load_restores_adapter_and_optimizer_state(tmp_path):
    manager = make_manager(weight=2.0)
    loss = manager.eta.weight.square().sum()
    loss.backward()
    manager.eta_optim.step()
    saved_weight = manager.eta.weight.detach().clone()

    step_dir = tmp_path / "global_step_400"
    manager.save_checkpoint(step_dir, global_step=400)

    loaded = make_manager(weight=-5.0)
    with patch.object(updater, "E5QueryEncoder", TinyEta):
        metadata = loaded.load_checkpoint(step_dir)

    torch.testing.assert_close(loaded.eta.weight.detach(), saved_weight)
    assert metadata["global_step"] == 400
    assert loaded.eta_optim.state
    optim_state = next(iter(loaded.eta_optim.state.values()))
    assert "exp_avg" in optim_state


def test_eta_checkpoint_missing_resume_path_fails_clearly(tmp_path):
    manager = make_manager(weight=1.0)
    try:
        manager.load_checkpoint(tmp_path / "global_step_400")
    except FileNotFoundError as exc:
        assert "Bilevel eta checkpoint missing" in str(exc)
    else:
        raise AssertionError("expected missing eta checkpoint to fail")


def test_eta_update_piecewise_schedule_parsing_and_decision():
    cfg = {"eta_update_stage_steps": [25, 100], "eta_update_intervals": [2, 4, 8]}
    stage_steps, intervals = updater.BilevelEtaManager._parse_update_schedule(cfg)
    manager = updater.BilevelEtaManager.__new__(updater.BilevelEtaManager)
    manager.eta_update_stage_steps = stage_steps
    manager.eta_update_intervals = intervals

    assert manager.eta_update_interval(1) == 2
    assert manager.eta_update_interval(25) == 2
    assert manager.eta_update_interval(26) == 4
    assert manager.eta_update_interval(100) == 4
    assert manager.eta_update_interval(101) == 8
    assert not manager.should_update(11)
    assert manager.should_update(12)
    assert manager.should_update(28)
    assert not manager.should_update(30)
    assert manager.should_update(104)


def test_eta_update_schedule_rejects_invalid_shapes():
    try:
        updater.BilevelEtaManager._parse_update_schedule(
            {"eta_update_stage_steps": [25, 100], "eta_update_intervals": [2, 4]}
        )
    except ValueError as exc:
        assert "one more value" in str(exc)
    else:
        raise AssertionError("expected invalid eta update schedule shape to fail")


def test_optional_eta_adapter_path_parsing(tmp_path):
    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()

    assert updater.BilevelEtaManager._optional_path(None) is None
    assert updater.BilevelEtaManager._optional_path("null") is None
    assert updater.BilevelEtaManager._optional_path("None") is None
    assert updater.BilevelEtaManager._optional_path(str(adapter_dir)) == str(adapter_dir)

    try:
        updater.BilevelEtaManager._optional_path(str(tmp_path / "missing"))
    except FileNotFoundError as exc:
        assert "initial_eta_adapter_path" in str(exc)
    else:
        raise AssertionError("expected missing initial eta adapter path to fail")
