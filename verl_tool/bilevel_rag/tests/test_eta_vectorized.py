import torch
import torch.nn.functional as F

from verl_tool.bilevel_rag.eta.updater import BilevelEtaManager
from verl_tool.bilevel_rag.rag.events import BilevelEvent
from verl_tool.bilevel_rag.rag.losses import topk_logprobs


class TinyEta:
    def __init__(self):
        self.embs = {
            "q0": torch.tensor([1.0, 0.0, 0.0]),
            "q1": torch.tensor([0.0, 1.0, 0.0]),
            "q2": torch.tensor([0.0, 0.0, 1.0]),
        }

    def encode(self, queries):
        if isinstance(queries, str):
            queries = [queries]
        return F.normalize(torch.stack([self.embs[str(query)] for query in queries]), dim=-1)


class TinyDocStore:
    def __init__(self):
        self.embs = {
            0: torch.tensor([1.0, 0.0, 0.0]),
            1: torch.tensor([0.0, 1.0, 0.0]),
            2: torch.tensor([0.0, 0.0, 1.0]),
            3: torch.tensor([1.0, 1.0, 0.0]),
            4: torch.tensor([0.0, 1.0, 1.0]),
            5: torch.tensor([1.0, 0.0, 1.0]),
        }

    def get(self, faiss_indices, device=None):
        tensor = torch.stack([self.embs[int(idx)] for idx in faiss_indices])
        if device is not None:
            tensor = tensor.to(device)
        return F.normalize(tensor.float(), dim=-1)

    def get_many(self, faiss_indices, device=None):
        tensor = torch.stack([torch.stack([self.embs[int(idx)] for idx in row]) for row in faiss_indices])
        if device is not None:
            tensor = tensor.to(device)
        return F.normalize(tensor.float(), dim=-1)


def make_event(event_id, query, faiss_indices):
    return BilevelEvent(
        event_id=event_id,
        row_idx=0,
        trajectory_id=event_id,
        turn_id=0,
        query=query,
        prefix_text="prefix",
        question="question",
        gold_answers=["gold"],
        selected_rank=0,
        doc_ids=[str(idx) for idx in faiss_indices],
        faiss_indices=faiss_indices,
        contents=[f"doc {idx}" for idx in faiss_indices],
        scores=[0.0 for _ in faiss_indices],
        old_logprobs=[],
    )


def test_vectorized_event_logqs_match_per_event_topk_logprobs():
    manager = BilevelEtaManager.__new__(BilevelEtaManager)
    manager.eta = TinyEta()
    manager.doc_store = TinyDocStore()
    manager.q_temperature = 1.0
    manager.eta_query_batch_size = 2

    events = [
        make_event("e0", "q0", [0, 1, 2]),
        make_event("e1", "q1", [3, 4, 5]),
        make_event("e2", "q2", [2, 5]),
    ]

    got = manager._event_logqs(events)
    expected = [
        topk_logprobs(manager.eta.encode(event.query)[0], manager.doc_store.get(event.faiss_indices))
        for event in events
    ]

    assert len(got) == len(expected)
    for actual, target in zip(got, expected, strict=True):
        torch.testing.assert_close(actual, target)
