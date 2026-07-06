"""Server-side query batching must not change any /retrieve result."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import numpy as np
import pytest
import torch

faiss = pytest.importorskip("faiss")
datasets = pytest.importorskip("datasets")

from verl_tool.bilevel_rag.retrieval import server as server_module
from verl_tool.bilevel_rag.retrieval.server import (
    BilevelDenseRetriever,
    QueryBatcher,
    load_docs,
)
from verl_tool.bilevel_rag.tool_server.server import BilevelToolServer

DIM = 8


def make_corpus(n_docs: int = 64):
    return datasets.Dataset.from_list(
        [{"id": str(i), "title": f"title {i}", "text": f"body of doc {i}"} for i in range(n_docs)]
    )


class FakeEncoder:
    """Deterministic per-query embeddings without loading E5."""

    def encode(self, queries):
        vecs = []
        for query in queries:
            seed = int.from_bytes(query.encode("utf-8"), "little") % (2**32)
            rng = np.random.default_rng(seed)
            vecs.append(rng.standard_normal(DIM))
        return torch.tensor(np.stack(vecs), dtype=torch.float32)


def make_retriever(n_docs: int = 64, batch_size: int = 4) -> BilevelDenseRetriever:
    rng = np.random.default_rng(11)
    vectors = rng.standard_normal((n_docs, DIM), dtype=np.float32)
    index = faiss.IndexFlatIP(DIM)
    index.add(vectors)
    retriever = BilevelDenseRetriever.__new__(BilevelDenseRetriever)
    retriever.index = index
    retriever.cpu_index = index
    retriever.corpus = make_corpus(n_docs)
    retriever.encoder = FakeEncoder()
    retriever.adapter_version = "test-adapter"
    retriever.topk = 3
    retriever.batch_size = batch_size
    retriever.config = SimpleNamespace(q_temperature=0.4)
    return retriever


def test_load_docs_batched_matches_rowwise():
    corpus = make_corpus()
    idxs = [5, 3, 3, 17, 0]
    assert load_docs(corpus, idxs) == [corpus[int(i)] for i in idxs]


def test_load_docs_empty():
    assert load_docs(make_corpus(), []) == []


def assert_results_close(actual, expected):
    assert len(actual) == len(expected)
    for got, want in zip(actual, expected, strict=True):
        assert [c["doc_id"] for c in got] == [c["doc_id"] for c in want]
        assert [c["faiss_index"] for c in got] == [c["faiss_index"] for c in want]
        assert [c["rank"] for c in got] == [c["rank"] for c in want]
        assert [c["contents"] for c in got] == [c["contents"] for c in want]
        np.testing.assert_allclose(
            [c["score"] for c in got], [c["score"] for c in want], rtol=1e-5, atol=1e-6
        )
        np.testing.assert_allclose(
            [c["retriever_logprob"] for c in got], [c["retriever_logprob"] for c in want], rtol=1e-5, atol=1e-6
        )


def test_batch_search_matches_single_query_calls():
    retriever = make_retriever()
    queries = [f"query number {i}" for i in range(9)]  # crosses the batch_size=4 chunk boundary
    batched = retriever.batch_search(list(queries), num=3)
    singles = [retriever.batch_search([q], num=3)[0] for q in queries]
    assert_results_close(batched, singles)


class RecordingRetriever:
    def __init__(self, fail: bool = False):
        self.calls: list[tuple[list[str], int]] = []
        self.topk = 3
        self.fail = fail
        self.adapter_version = "recording"

    def batch_search(self, query_list, num=None):
        self.calls.append((list(query_list), num))
        if self.fail:
            raise RuntimeError("search backend down")
        return [[{"echo": query, "topk": num}] for query in query_list]


def test_batcher_coalesces_and_preserves_order():
    async def scenario():
        backend = RecordingRetriever()
        batcher = QueryBatcher(backend, window_ms=20.0, max_queries=512)
        await batcher.start()
        try:
            results = await asyncio.gather(*(batcher.submit([f"q{i}"], 3) for i in range(10)))
        finally:
            await batcher.stop()
        return backend.calls, results, dict(batcher.stats)

    calls, results, stats = asyncio.run(scenario())
    assert [r[0][0]["echo"] for r in results] == [f"q{i}" for i in range(10)]
    assert sum(len(queries) for queries, _ in calls) == 10
    assert len(calls) < 10  # coalesced, not one call per request
    assert stats["queries"] == 10
    assert stats["batches"] == len(calls)
    assert stats["max_batch_queries"] >= 2


def test_batcher_groups_by_topk():
    async def scenario():
        backend = RecordingRetriever()
        batcher = QueryBatcher(backend, window_ms=20.0, max_queries=512)
        await batcher.start()
        try:
            results = await asyncio.gather(
                *(batcher.submit([f"a{i}"], 3) for i in range(4)),
                *(batcher.submit([f"b{i}"], 5) for i in range(4)),
            )
        finally:
            await batcher.stop()
        return backend.calls, results

    calls, results = asyncio.run(scenario())
    for queries, num in calls:
        prefixes = {query[0] for query in queries}
        assert len(prefixes) == 1  # no mixed-topk batch
        assert num == (3 if prefixes == {"a"} else 5)
    assert [r[0][0]["topk"] for r in results] == [3] * 4 + [5] * 4


def test_batcher_respects_max_queries():
    async def scenario():
        backend = RecordingRetriever()
        batcher = QueryBatcher(backend, window_ms=20.0, max_queries=4)
        await batcher.start()
        try:
            await asyncio.gather(*(batcher.submit([f"q{i}"], 3) for i in range(10)))
        finally:
            await batcher.stop()
        return backend.calls

    calls = asyncio.run(scenario())
    assert all(len(queries) <= 4 for queries, _ in calls)
    assert sum(len(queries) for queries, _ in calls) == 10


def test_batcher_propagates_exceptions():
    async def scenario():
        backend = RecordingRetriever(fail=True)
        batcher = QueryBatcher(backend, window_ms=5.0, max_queries=512)
        await batcher.start()
        try:
            outcomes = await asyncio.gather(
                *(batcher.submit([f"q{i}"], 3) for i in range(3)), return_exceptions=True
            )
        finally:
            await batcher.stop()
        return outcomes

    outcomes = asyncio.run(scenario())
    assert len(outcomes) == 3
    assert all(isinstance(outcome, RuntimeError) for outcome in outcomes)


def test_retrieve_endpoint_batches_concurrent_requests(monkeypatch):
    httpx = pytest.importorskip("httpx")
    backend = make_retriever()
    monkeypatch.setattr(server_module, "retriever", backend)
    monkeypatch.setattr(server_module, "batcher", None)

    async def scenario():
        transport = httpx.ASGITransport(app=server_module.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            responses = await asyncio.gather(
                *(client.post("/retrieve", json={"queries": [f"query number {i}"]}) for i in range(6))
            )
            health = await client.get("/health")
        payloads = [response.json() for response in responses]
        active = server_module.batcher
        stats = dict(active.stats)
        await active.stop()
        server_module.batcher = None
        return payloads, health.json(), stats

    payloads, health, stats = asyncio.run(scenario())
    singles = {f"query number {i}": backend.batch_search([f"query number {i}"], num=3)[0] for i in range(6)}
    for i, payload in enumerate(payloads):
        assert payload["adapter_version"] == "test-adapter"
        assert payload["topk"] == 3
        assert_results_close(payload["result"], [singles[f"query number {i}"]])
    assert stats["queries"] == 6
    assert health["query_batcher"]["queries"] == 6


def test_tool_server_uses_dedicated_executor():
    server = BilevelToolServer(
        workers_per_tool=2,
        retriever_url="http://127.0.0.1:9/retrieve",
        topk=3,
        executor_threads=7,
    )
    assert server._executor._max_workers == 7
