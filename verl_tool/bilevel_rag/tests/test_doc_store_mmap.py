"""Memory-mapped doc-vector store must return bytewise-identical vectors."""

import numpy as np
import pytest
import torch

faiss = pytest.importorskip("faiss")

from verl_tool.bilevel_rag.eta import doc_store as doc_store_module
from verl_tool.bilevel_rag.eta.doc_store import FaissDocVectorStore

needs_mmap_ifc = pytest.mark.skipif(
    not hasattr(faiss, "IO_FLAG_MMAP_IFC"), reason="faiss build lacks IO_FLAG_MMAP_IFC"
)


def build_index(tmp_path, n_docs=64, dim=8):
    rng = np.random.default_rng(5)
    vectors = rng.standard_normal((n_docs, dim), dtype=np.float32)
    index = faiss.IndexFlatIP(dim)
    index.add(vectors)
    path = tmp_path / "tiny_flat.index"
    faiss.write_index(index, str(path))
    return str(path), vectors


def test_default_full_load_unchanged(tmp_path):
    path, vectors = build_index(tmp_path)
    store = FaissDocVectorStore(path)
    assert store.use_mmap is False
    assert np.array_equal(store._reconstruct_one(3), vectors[3])


@needs_mmap_ifc
def test_mmap_reconstruct_bytewise_identical(tmp_path):
    path, vectors = build_index(tmp_path)
    full = FaissDocVectorStore(path)
    mmapped = FaissDocVectorStore(path, use_mmap=True)
    assert mmapped.use_mmap is True
    for idx in range(vectors.shape[0]):
        assert np.array_equal(mmapped._reconstruct_one(idx), vectors[idx])
        assert np.array_equal(mmapped._reconstruct_one(idx), full._reconstruct_one(idx))


@needs_mmap_ifc
def test_mmap_get_many_matches_full_load(tmp_path):
    path, _ = build_index(tmp_path)
    full = FaissDocVectorStore(path)
    mmapped = FaissDocVectorStore(path, use_mmap=True)
    rows = [[0, 3, 5], [7, 2, 9], [11, 11, 4]]
    torch.testing.assert_close(mmapped.get_many(rows), full.get_many(rows), rtol=0.0, atol=0.0)
    torch.testing.assert_close(mmapped.get([1, 6, 8]), full.get([1, 6, 8]), rtol=0.0, atol=0.0)


def test_mmap_requires_ifc_flag(tmp_path, monkeypatch):
    path, _ = build_index(tmp_path)
    monkeypatch.delattr(doc_store_module.faiss, "IO_FLAG_MMAP_IFC", raising=False)
    with pytest.raises(RuntimeError, match="IO_FLAG_MMAP_IFC"):
        FaissDocVectorStore(path, use_mmap=True)
