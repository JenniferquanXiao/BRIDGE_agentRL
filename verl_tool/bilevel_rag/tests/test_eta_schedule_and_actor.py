"""EtaSchedule parity and the remote eta actor boundary."""

from pathlib import Path

import pytest
import torch

from verl_tool.bilevel_rag.eta import updater as updater_module
from verl_tool.bilevel_rag.eta.actor import BilevelEtaWorker
from verl_tool.bilevel_rag.eta.updater import EtaSchedule, EtaUpdateResult, post_retriever_reload
from verl_tool.bilevel_rag.rag.events import BilevelEvent

FORMAL_LIKE_CONFIG = {
    "bilevel_rag": {
        "eta_rl_weight": 0.8,
        "eta_rl_weight_stage_steps": [],
        "eta_rl_weight_values": [0.8],
        "q_temperature": 0.4,
        "q_temperature_stage_steps": [],
        "q_temperature_values": [0.4],
        "posterior_temperature": 0.5,
        "posterior_temperature_stage_steps": [],
        "posterior_temperature_values": [0.5],
        "internal_topk": 10,
        "internal_topk_stage_steps": [100],
        "internal_topk_values": [10, 20],
        "eta_update_stage_steps": [25, 100],
        "eta_update_intervals": [2, 4, 8],
        "retriever_rl_credit": "posterior_topk",
    }
}


def test_schedule_matches_formal_run_expectations():
    schedule = EtaSchedule(FORMAL_LIKE_CONFIG)
    assert schedule.internal_topk_at(1) == 10
    assert schedule.internal_topk_at(100) == 10
    assert schedule.internal_topk_at(101) == 20
    assert schedule.eta_rl_weight_at(50) == pytest.approx(0.8)
    assert schedule.q_temperature_at(1) == pytest.approx(0.4)
    assert schedule.posterior_temperature_at(199) == pytest.approx(0.5)
    assert schedule.eta_update_interval(10) == 2
    assert schedule.eta_update_interval(26) == 4
    assert schedule.eta_update_interval(101) == 8
    assert schedule.should_update(2) is True
    assert schedule.should_update(3) is False
    assert schedule.should_update(28) is True
    assert schedule.should_update(26) is False
    assert schedule.uses_theta_likelihood(1) is True  # posterior credit needs theta


def test_schedule_rl_only_mode():
    config = {
        "bilevel_rag": {
            "eta_rl_weight": 1.0,
            "eta_rl_weight_stage_steps": [],
            "eta_rl_weight_values": [1.0],
            "retriever_rl_credit": "selected",
        }
    }
    schedule = EtaSchedule(config)
    assert schedule.uses_theta_likelihood(5) is False


def test_schedule_rejects_bad_shapes():
    config = {
        "bilevel_rag": {
            "internal_topk_stage_steps": [100],
            "internal_topk_values": [10],
        }
    }
    with pytest.raises(ValueError, match="internal_topk_values"):
        EtaSchedule(config)


class FakeManager:
    def __init__(self, cfg):
        self.cfg = cfg
        self.device = torch.device("cpu")
        self.runtime_dir = Path("/tmp/fake-eta-runtime")
        self.saved_runtime_steps = []

    def update(self, events, theta_logp_rows, *, global_step, is_last_step):
        return EtaUpdateResult(
            metrics={
                "bilevel/num_events": float(len(events)),
                "bilevel/theta_rows": float(theta_logp_rows.numel()),
            }
        )

    def update_rl_only(self, events, *, global_step, is_last_step):
        return EtaUpdateResult(metrics={"bilevel/eta_rl_only": 1.0, "bilevel/num_events": float(len(events))})

    def save_checkpoint(self, global_step_dir, *, global_step):
        return Path(global_step_dir) / "bilevel_eta"

    def load_checkpoint(self, global_step_dir):
        return {"global_step": 7, "adapter_path": str(global_step_dir)}

    def save_runtime_and_maybe_checkpoint(self, *, global_step, is_last_step):
        self.saved_runtime_steps.append(global_step)


def make_event(event_id="traj0:0", n_cands=3):
    return BilevelEvent(
        event_id=event_id,
        row_idx=0,
        trajectory_id="traj0",
        turn_id=0,
        query="q0",
        prefix_text="prefix",
        question="question",
        gold_answers=["gold"],
        selected_rank=0,
        doc_ids=[str(i) for i in range(n_cands)],
        faiss_indices=list(range(n_cands)),
        contents=[f"doc {i}" for i in range(n_cands)],
        scores=[1.0] * n_cands,
        old_logprobs=[-1.0] * n_cands,
        weight=1.0,
        advantage=0.5,
    )


def test_actor_strips_reload_url_and_delegates():
    config = {"bilevel_rag": {"reload_url": "http://127.0.0.1:8002/reload_adapter", "eta_lr": 1e-5}}
    worker = BilevelEtaWorker(config, manager_factory=FakeManager)
    assert "reload_url" not in worker.manager.cfg["bilevel_rag"]
    assert worker.manager.cfg["bilevel_rag"]["eta_lr"] == 1e-5

    events = [make_event()]
    metrics = worker.update(events, torch.zeros(3), global_step=2, is_last_step=False)
    assert metrics == {"bilevel/num_events": 1.0, "bilevel/theta_rows": 3.0}
    metrics = worker.update_rl_only(events, global_step=4, is_last_step=False)
    assert metrics["bilevel/eta_rl_only"] == 1.0
    assert worker.device() == "cpu"
    assert worker.save_checkpoint("/ckpt/global_step_2", global_step=2).endswith("bilevel_eta")
    assert worker.load_checkpoint("/ckpt/global_step_7")["global_step"] == 7
    assert worker.save_runtime(global_step=9, is_last_step=False).endswith("eta_latest")
    assert worker.manager.saved_runtime_steps == [9]


def test_events_survive_ray_object_store():
    ray = pytest.importorskip("ray")
    ray.init(num_cpus=1, include_dashboard=False, ignore_reinit_error=True, log_to_driver=False)
    try:
        events = [make_event(f"traj{i}:0") for i in range(3)]
        rows = torch.randn(9)
        ref = ray.put((events, rows))
        back_events, back_rows = ray.get(ref)
        assert back_events == events
        torch.testing.assert_close(back_rows, rows)
    finally:
        ray.shutdown()


def test_post_retriever_reload_payload(monkeypatch):
    calls = {}

    class FakeResponse:
        def raise_for_status(self):
            calls["checked"] = True

    def fake_post(url, json=None, timeout=None):
        calls["url"] = url
        calls["json"] = json
        calls["timeout"] = timeout
        return FakeResponse()

    monkeypatch.setattr(updater_module.requests, "post", fake_post)
    post_retriever_reload(
        "http://127.0.0.1:8002/reload_adapter",
        adapter_path="/runtime/eta_latest",
        version="global_step_12",
        q_temperature=0.4,
    )
    assert calls["url"] == "http://127.0.0.1:8002/reload_adapter"
    assert calls["json"] == {"adapter_path": "/runtime/eta_latest", "version": "global_step_12", "q_temperature": 0.4}
    assert calls["timeout"] == 300
    assert calls["checked"] is True
