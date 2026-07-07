"""Chunked (gradient-accumulated) eta updates must match the single-graph update."""

from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from verl_tool.bilevel_rag.eta.updater import BilevelEtaManager
from verl_tool.bilevel_rag.rag.events import BilevelEvent


class DiffTinyEta(torch.nn.Module):
    """Trainable stand-in for the E5 query encoder: one embedding row per query id."""

    def __init__(self, weight: torch.Tensor):
        super().__init__()
        self.emb = torch.nn.Parameter(weight.clone())

    def encode(self, queries):
        idxs = torch.tensor([int(str(query)[1:]) for query in queries], dtype=torch.long)
        return self.emb.index_select(0, idxs)

    def save_adapter(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        torch.save(self.emb.detach(), path / "adapter.pt")


class TinyDocStore:
    def __init__(self, n_docs: int = 16, dim: int = 4):
        generator = torch.Generator().manual_seed(7)
        self.embs = torch.randn(n_docs, dim, generator=generator)

    def get_many(self, faiss_indices, device=None):
        tensor = torch.stack([torch.stack([self.embs[int(idx)] for idx in row]) for row in faiss_indices])
        if device is not None:
            tensor = tensor.to(device)
        return F.normalize(tensor.float(), dim=-1)


def make_events(with_old_logprobs: bool = True) -> list[BilevelEvent]:
    generator = torch.Generator().manual_seed(11)
    specs = [
        # (query_idx, faiss_indices, n_golds, weight, advantage)
        (0, [0, 1, 2], 1, 1.0, 0.8),
        (1, [3, 4, 5], 2, 0.5, -0.6),
        (2, [6, 7], 1, 0.5, 1.5),
        (3, [8, 9, 10], 1, 1.0, -1.2),
        (4, [11, 12], 2, 1.0, 0.1),
        (5, [13, 14, 15], 1, 0.5, 2.5),
        (6, [1, 5, 9], 1, 1.0, -0.3),
    ]
    events = []
    for query_idx, faiss_indices, n_golds, weight, advantage in specs:
        n_cands = len(faiss_indices)
        # Behavior-policy logprobs deliberately offset from the current encoder so
        # that some PPO ratios land in the clipped regime; normalized over a larger
        # candidate set and sliced, like truncate_bilevel_events output.
        old_full = torch.log_softmax(torch.randn(n_cands + 4, generator=generator) * 2.0, dim=0)
        old_logprobs = old_full[:n_cands].tolist()
        events.append(
            BilevelEvent(
                event_id=f"traj{query_idx}:0",
                row_idx=query_idx,
                trajectory_id=f"traj{query_idx}",
                turn_id=0,
                query=f"q{query_idx}",
                prefix_text="prefix",
                question="question",
                gold_answers=[f"gold{g}" for g in range(n_golds)],
                selected_rank=0,
                doc_ids=[str(idx) for idx in faiss_indices],
                faiss_indices=faiss_indices,
                contents=[f"doc {idx}" for idx in faiss_indices],
                scores=[1.0] * n_cands,
                old_logprobs=old_logprobs if with_old_logprobs else [],
                weight=weight,
                advantage=advantage,
            )
        )
    return events


def theta_rows_for(events: list[BilevelEvent]) -> torch.Tensor:
    total_rows = sum(len(event.faiss_indices) * len(event.gold_answers) for event in events)
    generator = torch.Generator().manual_seed(23)
    return -(torch.rand(total_rows, generator=generator) * 4.0 + 0.5)


def make_manager(tmp_path, *, chunk_size, credit, lam, emb):
    manager = BilevelEtaManager.__new__(BilevelEtaManager)
    manager.device = torch.device("cpu")
    manager.eta = DiffTinyEta(emb)
    manager.doc_store = TinyDocStore()
    manager.eta_lr = 0.01
    manager.eta_weight_decay = 0.0
    manager.eta_optim = manager._build_optimizer()
    manager.q_temperature = 0.5
    manager.eta_query_batch_size = 2
    manager.post_update_eta_metrics = False
    manager.post_update_eta_metric_max_events = 0
    manager.eta_rl_weight = lam
    manager.eta_loss_normalization = "none"
    manager.eta_loss_norm_ema_beta = 0.95
    manager.eta_loss_norm_eps = 1e-8
    manager.eta_loss_norm_clip = 100.0
    manager._eta_loss_norm_ema = {"rl": None, "rag": None}
    manager.eta_update_chunk_size = chunk_size
    manager.retriever_rl_credit = credit
    manager.posterior_temperature = 0.5
    manager.adapter_save_freq = 0
    manager.eta_update_stage_steps = ()
    manager.eta_update_intervals = (1,)
    manager.internal_topk_stage_steps = ()
    manager.internal_topk_values = (3,)
    manager.eta_rl_weight_stage_steps = ()
    manager.eta_rl_weight_values = (lam,)
    manager.q_temperature_stage_steps = ()
    manager.q_temperature_values = (0.5,)
    manager.posterior_temperature_stage_steps = ()
    manager.posterior_temperature_values = (0.5,)
    manager.runtime_dir = tmp_path / f"runtime_chunk{chunk_size}"
    manager.checkpoint_dir = tmp_path / f"ckpt_chunk{chunk_size}"
    manager.reload_url = None
    return manager


def run_pair(tmp_path, *, credit, lam, chunk_size=3, rl_only=False):
    generator = torch.Generator().manual_seed(3)
    emb = torch.randn(8, 4, generator=generator)
    events = make_events()
    single = make_manager(tmp_path, chunk_size=0, credit=credit, lam=lam, emb=emb)
    chunked = make_manager(tmp_path, chunk_size=chunk_size, credit=credit, lam=lam, emb=emb)
    if rl_only:
        result_single = single.update_rl_only(events, global_step=2)
        result_chunked = chunked.update_rl_only(events, global_step=2)
    else:
        theta_rows = theta_rows_for(events)
        result_single = single.update(events, theta_rows, global_step=2)
        result_chunked = chunked.update(events, theta_rows, global_step=2)
    return single, chunked, result_single, result_chunked


def assert_grads_match(single, chunked):
    grad_single = single.eta.emb.grad
    grad_chunked = chunked.eta.emb.grad
    assert grad_single is not None and grad_chunked is not None
    assert grad_single.abs().sum() > 0.0
    torch.testing.assert_close(grad_chunked, grad_single, rtol=1e-5, atol=1e-7)


def test_chunked_update_matches_single_graph_posterior_topk(tmp_path):
    single, chunked, result_single, result_chunked = run_pair(tmp_path, credit="posterior_topk", lam=0.7)
    assert_grads_match(single, chunked)
    assert result_chunked.metrics["bilevel/eta_update_num_chunks"] == 3.0
    for key in (
        "bilevel/eta_loss",
        "bilevel/eta_marginal_loss",
        "bilevel/eta_rl_loss",
        "bilevel/posterior_entropy_mean",
        "bilevel/posterior_rank0_mean",
        "bilevel/posterior_max_mean",
    ):
        assert result_chunked.metrics[key] == pytest.approx(result_single.metrics[key], rel=1e-5, abs=1e-6)
    assert "bilevel/eta_update_num_chunks" not in result_single.metrics


def test_chunked_update_matches_single_graph_selected(tmp_path):
    single, chunked, result_single, result_chunked = run_pair(tmp_path, credit="selected", lam=0.4)
    assert_grads_match(single, chunked)
    for key in ("bilevel/eta_loss", "bilevel/eta_marginal_loss", "bilevel/eta_rl_loss"):
        assert result_chunked.metrics[key] == pytest.approx(result_single.metrics[key], rel=1e-5, abs=1e-6)


def test_chunked_rl_only_matches_single_graph(tmp_path):
    single, chunked, result_single, result_chunked = run_pair(
        tmp_path, credit="selected", lam=1.0, chunk_size=2, rl_only=True
    )
    assert_grads_match(single, chunked)
    assert result_chunked.metrics["bilevel/eta_update_num_chunks"] == 4.0
    assert result_chunked.metrics["bilevel/eta_rl_loss"] == pytest.approx(
        result_single.metrics["bilevel/eta_rl_loss"], rel=1e-5, abs=1e-6
    )


def test_chunk_boundary_smaller_batches_fall_back_to_single_graph(tmp_path):
    generator = torch.Generator().manual_seed(3)
    emb = torch.randn(8, 4, generator=generator)
    events = make_events()
    manager = make_manager(tmp_path, chunk_size=len(events), credit="posterior_topk", lam=0.7, emb=emb)
    result = manager.update(events, theta_rows_for(events), global_step=2)
    # len(events) <= chunk_size takes the unchanged single-graph path.
    assert "bilevel/eta_update_num_chunks" not in result.metrics


def test_chunked_update_requires_old_logprobs(tmp_path):
    generator = torch.Generator().manual_seed(3)
    emb = torch.randn(8, 4, generator=generator)
    events = make_events(with_old_logprobs=False)
    theta_rows = theta_rows_for(events)
    single = make_manager(tmp_path, chunk_size=0, credit="posterior_topk", lam=0.7, emb=emb)
    single.update(events, theta_rows, global_step=2)  # fallback path still works
    chunked = make_manager(tmp_path, chunk_size=3, credit="posterior_topk", lam=0.7, emb=emb)
    with pytest.raises(ValueError, match="old_logprobs"):
        chunked.update(events, theta_rows, global_step=2)


def test_chunked_update_rejects_grad_norm_normalization(tmp_path):
    generator = torch.Generator().manual_seed(3)
    emb = torch.randn(8, 4, generator=generator)
    events = make_events()
    manager = make_manager(tmp_path, chunk_size=3, credit="posterior_topk", lam=0.7, emb=emb)
    manager.eta_loss_normalization = "grad_norm"
    with pytest.raises(ValueError, match="eta_loss_normalization"):
        manager.update(events, theta_rows_for(events), global_step=2)


def test_release_cuda_cache_calls_empty_cache_only_on_cuda(monkeypatch):
    from types import SimpleNamespace

    from verl_tool.bilevel_rag.eta.updater import BilevelEtaManager

    calls = []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append(True))
    BilevelEtaManager._release_cuda_cache(SimpleNamespace(device=torch.device("cpu")))
    assert calls == []
    BilevelEtaManager._release_cuda_cache(SimpleNamespace(device=torch.device("cuda")))
    assert calls == [True]


def test_peak_mem_note_empty_on_cpu():
    from types import SimpleNamespace

    from verl_tool.bilevel_rag.eta.updater import BilevelEtaManager

    assert BilevelEtaManager._peak_mem_note(SimpleNamespace(device=torch.device("cpu"))) == ""


def test_cuda_peak_helpers_use_implicit_current_device(monkeypatch):
    from types import SimpleNamespace

    calls = []
    fake = SimpleNamespace(device=torch.device("cuda"))
    fake._peak_memory_allocated_gib = lambda: 2.5
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: calls.append("reset"))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: calls.append("synchronize"))

    BilevelEtaManager._reset_cuda_peak_memory_stats(fake)
    metrics = BilevelEtaManager._update_observation_metrics(fake, 0.0)

    assert calls == ["reset", "synchronize"]
    assert metrics["bilevel/eta_update_duration_s"] > 0.0
    assert metrics["bilevel/eta_update_peak_memory_gib"] == 2.5
