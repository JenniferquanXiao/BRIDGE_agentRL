"""Distributed shards must reproduce exact full-index top-k retrieval."""

from __future__ import annotations

import json

import numpy as np
import pytest

faiss = pytest.importorskip("faiss")

from verl_tool.bilevel_rag.retrieval.distributed import merge_shard_results
from verl_tool.bilevel_rag.retrieval.shard_server import FaissVectorShard


def test_two_shard_merge_matches_full_flat_ip():
    rng = np.random.default_rng(17)
    vectors = rng.standard_normal((101, 16), dtype=np.float32)
    queries = rng.standard_normal((7, 16), dtype=np.float32)
    split = 53
    topk = 9

    full = faiss.IndexFlatIP(16)
    full.add(vectors)
    expected_scores, expected_indices = full.search(queries, topk)

    shard_results = []
    for start, stop in ((0, split), (split, len(vectors))):
        index = faiss.IndexFlatIP(16)
        index.add(vectors[start:stop])
        scores, indices = index.search(queries, topk)
        shard_results.append((scores, indices + start))
    scores, indices = merge_shard_results(shard_results, topk)

    np.testing.assert_array_equal(indices, expected_indices)
    np.testing.assert_allclose(scores, expected_scores, rtol=0, atol=0)


def test_vector_shard_uses_global_ids(tmp_path):
    rng = np.random.default_rng(23)
    vectors = rng.standard_normal((20, 8), dtype=np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    vector_path = tmp_path / "vectors.f32"
    vectors.tofile(vector_path)
    metadata_path = tmp_path / "vectors.json"
    metadata_path.write_text(json.dumps({"dimension": 8, "rows": 20, "dtype": "<f4"}))

    backend = FaissVectorShard(str(vector_path), str(metadata_path), 7, 20, add_chunk_rows=4)
    scores, indices = backend.search(vectors[[8, 15]], topk=3)

    assert scores.shape == (2, 3)
    assert indices.shape == (2, 3)
    assert indices[0, 0] == 8
    assert indices[1, 0] == 15
    assert np.all((indices == -1) | ((indices >= 7) & (indices < 20)))
