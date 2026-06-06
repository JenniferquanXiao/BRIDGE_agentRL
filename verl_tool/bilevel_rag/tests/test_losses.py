import torch

from verl_tool.bilevel_rag.rag.losses import clipped_retriever_ppo_loss, rag_loss_from_logps, topk_logprobs, weighted_eta_loss


def test_rag_loss_matches_manual_logsumexp():
    event_ids = ["e0", "e0", "e1", "e1"]
    ranks = [0, 1, 0, 1]
    log_q = torch.tensor([-0.2, -1.7, -0.4, -1.1], requires_grad=True)
    logp_y = torch.tensor([-2.0, -0.5, -1.0, -3.0])
    out = rag_loss_from_logps(event_ids=event_ids, candidate_ranks=ranks, log_q=log_q, logp_y=logp_y)
    manual_e0 = -torch.logsumexp(torch.tensor([-0.2 - 2.0, -1.7 - 0.5]), dim=0)
    manual_e1 = -torch.logsumexp(torch.tensor([-0.4 - 1.0, -1.1 - 3.0]), dim=0)
    expected = torch.stack([manual_e0, manual_e1]).mean()
    torch.testing.assert_close(out.loss, expected)
    out.loss.backward()
    assert log_q.grad is not None


def test_retriever_ppo_loss_uses_clipped_ratio():
    loss = clipped_retriever_ppo_loss(
        new_logprob=torch.tensor([0.0]),
        old_logprob=torch.tensor([-1.0]),
        advantage=torch.tensor([1.0]),
        clip_range=0.2,
    )
    torch.testing.assert_close(loss, torch.tensor(-1.2))


def test_topk_logprobs_normalizes_candidate_set():
    query = torch.tensor([1.0, 0.0])
    docs = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    logp = topk_logprobs(query, docs)
    torch.testing.assert_close(torch.exp(logp).sum(), torch.tensor(1.0))



def test_weighted_eta_loss_combines_rl_and_rag_terms():
    rl_loss = torch.tensor(2.0, requires_grad=True)
    rag_loss = torch.tensor(6.0, requires_grad=True)
    loss = weighted_eta_loss(rl_loss=rl_loss, rag_loss=rag_loss, eta_rl_weight=0.25)
    torch.testing.assert_close(loss, torch.tensor(5.0))
    loss.backward()
    torch.testing.assert_close(rl_loss.grad, torch.tensor(0.25))
    torch.testing.assert_close(rag_loss.grad, torch.tensor(0.75))


def test_weighted_eta_loss_rejects_invalid_lambda():
    try:
        weighted_eta_loss(rl_loss=torch.tensor(1.0), rag_loss=torch.tensor(1.0), eta_rl_weight=1.5)
    except ValueError as exc:
        assert "eta_rl_weight" in str(exc)
    else:
        raise AssertionError("expected invalid eta_rl_weight to raise")


def test_retriever_ppo_loss_applies_weights_once():
    loss = clipped_retriever_ppo_loss(
        new_logprob=torch.tensor([0.0, 0.0]),
        old_logprob=torch.tensor([0.0, 0.0]),
        advantage=torch.tensor([2.0, 4.0]),
        weights=torch.tensor([0.5, 0.5]),
    )
    torch.testing.assert_close(loss, torch.tensor(-3.0))
