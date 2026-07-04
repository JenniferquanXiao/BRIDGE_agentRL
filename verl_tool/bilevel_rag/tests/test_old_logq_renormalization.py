"""Truncated behavior-policy log-probs must be renormalized onto the kept prefix."""

import torch

from verl_tool.bilevel_rag.eta.updater import BilevelEtaManager
from verl_tool.bilevel_rag.rag.events import BilevelEvent
from verl_tool.bilevel_rag.rag.losses import rag_posterior_from_logps


def make_event(old_logprobs, n_cands=3, n_golds=1, selected_rank=0):
    return BilevelEvent(
        event_id="traj0:0",
        row_idx=0,
        trajectory_id="traj0",
        turn_id=0,
        query="q0",
        prefix_text="prefix",
        question="question",
        gold_answers=[f"gold{g}" for g in range(n_golds)],
        selected_rank=selected_rank,
        doc_ids=[str(i) for i in range(n_cands)],
        faiss_indices=list(range(n_cands)),
        contents=[f"doc {i}" for i in range(n_cands)],
        scores=[1.0] * n_cands,
        old_logprobs=old_logprobs,
        weight=1.0,
        advantage=0.5,
    )


def truncated_old(n_full=8, n_kept=3, seed=13):
    scores = torch.randn(n_full, generator=torch.Generator().manual_seed(seed)) * 2.0
    return scores, torch.log_softmax(scores, dim=0)[:n_kept].tolist()


def test_renormalized_old_logqs_sums_to_one():
    _, old_kept = truncated_old()
    event = make_event(old_kept)
    renorm = BilevelEtaManager._renormalized_old_logqs(event)
    assert renorm is not None
    torch.testing.assert_close(renorm.exp().sum(), torch.tensor(1.0), rtol=1e-6, atol=1e-6)
    # kept mass was < 1 before renormalization
    assert float(torch.tensor(old_kept).exp().sum()) < 1.0


def test_noop_when_old_already_covers_kept_candidates():
    old = torch.log_softmax(torch.randn(3, generator=torch.Generator().manual_seed(3)), dim=0).tolist()
    event = make_event(old)
    renorm = BilevelEtaManager._renormalized_old_logqs(event)
    torch.testing.assert_close(renorm, torch.tensor(old, dtype=torch.float32), rtol=1e-6, atol=1e-6)


def test_renormalized_truncation_equals_softmax_of_kept_scores():
    # The identity behind "unchanged encoder => ratio 1": renormalizing the
    # truncated old distribution equals a fresh softmax over the kept scores.
    scores, old_kept = truncated_old()
    event = make_event(old_kept)
    renorm = BilevelEtaManager._renormalized_old_logqs(event)
    expected = torch.log_softmax(scores[:3], dim=0)
    torch.testing.assert_close(renorm, expected, rtol=1e-5, atol=1e-6)


def test_posterior_invariant_to_renormalization():
    _, old_kept = truncated_old()
    event = make_event(old_kept, n_golds=2)
    raw_rows = []
    event_ids = []
    ranks = []
    for rank in range(3):
        for _gold in range(2):
            raw_rows.append(old_kept[rank])
            event_ids.append(event.event_id)
            ranks.append(rank)
    theta_rows = -(torch.rand(len(raw_rows), generator=torch.Generator().manual_seed(7)) * 3.0 + 0.5)
    renorm = BilevelEtaManager._renormalized_old_logqs(event)
    renorm_rows = torch.tensor([float(renorm[rank]) for rank in ranks])
    raw = rag_posterior_from_logps(
        event_ids=event_ids, candidate_ranks=ranks, log_q=torch.tensor(raw_rows), logp_y=theta_rows, temperature=0.5
    )
    fixed = rag_posterior_from_logps(
        event_ids=event_ids, candidate_ranks=ranks, log_q=renorm_rows, logp_y=theta_rows, temperature=0.5
    )
    torch.testing.assert_close(fixed.posterior, raw.posterior, rtol=1e-5, atol=1e-6)


def test_flatten_helpers_use_renormalized_values():
    _, old_kept = truncated_old()
    event = make_event(old_kept, n_golds=2, selected_rank=1)
    renorm = BilevelEtaManager._renormalized_old_logqs(event)
    fake_logq = [torch.zeros(3)]
    device = torch.device("cpu")

    rows = BilevelEtaManager._flatten_event_old_logqs(fake_logq, [event], device)
    expected_rows = torch.tensor([float(renorm[rank]) for rank in range(3) for _ in range(2)])
    torch.testing.assert_close(rows, expected_rows, rtol=1e-6, atol=1e-6)

    _, _, _, old_cands, _, _ = BilevelEtaManager._flatten_event_candidates(fake_logq, [event], device)
    torch.testing.assert_close(old_cands, renorm, rtol=1e-6, atol=1e-6)

    selected = BilevelEtaManager._selected_old_logqs([event], fake_logq, device)
    torch.testing.assert_close(selected, renorm[1].reshape(1), rtol=1e-6, atol=1e-6)


def test_missing_old_logprobs_keeps_fallback_behavior():
    event = make_event(old_logprobs=[])
    assert BilevelEtaManager._renormalized_old_logqs(event) is None
    fake_logq = [torch.tensor([-1.0, -2.0, -3.0])]
    rows = BilevelEtaManager._flatten_event_old_logqs(fake_logq, [event], torch.device("cpu"))
    torch.testing.assert_close(rows, torch.tensor([-1.0, -2.0, -3.0]), rtol=1e-6, atol=1e-6)


def test_renorm_offset_metrics():
    _, old_kept = truncated_old()
    truncated_event = make_event(old_kept)
    normalized_event = make_event(
        torch.log_softmax(torch.randn(3, generator=torch.Generator().manual_seed(5)), dim=0).tolist()
    )
    metrics = BilevelEtaManager._renorm_offset_metrics([truncated_event, normalized_event])
    kept_mass = float(torch.tensor(old_kept).exp().sum())
    expected_offset = -float(torch.log(torch.tensor(kept_mass)))
    assert metrics["bilevel/old_logq_renorm_offset_max"] > 0.0
    assert abs(metrics["bilevel/old_logq_renorm_offset_max"] - expected_offset) < 1e-5
    assert abs(metrics["bilevel/old_logq_renorm_offset_mean"] - expected_offset / 2.0) < 1e-5

    no_old = make_event(old_logprobs=[])
    zeros = BilevelEtaManager._renorm_offset_metrics([no_old])
    assert zeros["bilevel/old_logq_renorm_offset_mean"] == 0.0
