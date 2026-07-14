"""Memory-mapped doc-vector store must return bytewise-identical vectors."""

import numpy as np
import pytest
import torch

faiss = pytest.importorskip("faiss")

from verl_tool.bilevel_rag.eta import doc_store as doc_store_module
from verl_tool.bilevel_rag.eta.doc_store import FaissDocVectorStore
from verl_tool.bilevel_rag.eta.prepare_doc_vectors import build_and_validate_sidecar

needs_mmap_ifc = pytest.mark.skipif(
    not hasattr(faiss, "IO_FLAG_MMAP_IFC"), reason="faiss build lacks IO_FLAG_MMAP_IFC"
)


def build_index(tmp_path, n_docs=64, dim=8, seed=5):
    rng = np.random.default_rng(seed)
    vectors = rng.standard_normal((n_docs, dim), dtype=np.float32)
    index = faiss.IndexFlatIP(dim)
    index.add(vectors)
    path = tmp_path / "tiny_flat.index"
    faiss.write_index(index, str(path))
    return str(path), vectors


def build_sidecar(tmp_path, n_docs=64, dim=8):
    path, vectors = build_index(tmp_path, n_docs=n_docs, dim=dim)
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text("".join(f'{{"id": {idx}}}\n' for idx in range(n_docs)), encoding="utf-8")
    vector_path = tmp_path / "doc_vectors.f32"
    metadata_path = tmp_path / "doc_vectors.f32.json"
    metadata = build_and_validate_sidecar(
        index_path=path,
        vector_path=vector_path,
        metadata_path=metadata_path,
        corpus_path=corpus,
        chunk_rows=7,
    )
    return path, vectors, vector_path, metadata_path, corpus, metadata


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


def test_f32_sidecar_is_exhaustively_validated_and_bytewise_identical(tmp_path):
    path, vectors, vector_path, metadata_path, corpus, metadata = build_sidecar(tmp_path)

    assert metadata["validation"]["exhaustive_bytewise_equal"] is True
    assert metadata["rows"] == vectors.shape[0]
    assert metadata["dimension"] == vectors.shape[1]
    store = FaissDocVectorStore(
        path,
        use_mmap=True,
        vector_path=vector_path,
        metadata_path=metadata_path,
        corpus_path=corpus,
    )

    assert store.backend == "numpy_f32_mmap_sidecar"
    assert store.describe()["vector_sha256"] == metadata["vectors"]["sha256"]
    assert np.array_equal(store._gather(list(range(len(vectors)))), vectors)


def test_f32_sidecar_get_many_preserves_unsorted_duplicate_ids(tmp_path):
    path, _, vector_path, metadata_path, corpus, _ = build_sidecar(tmp_path)
    full = FaissDocVectorStore(path)
    mmapped = FaissDocVectorStore(
        path,
        use_mmap=True,
        vector_path=vector_path,
        metadata_path=metadata_path,
        corpus_path=corpus,
    )
    rows = [[7, 2, 7], [63, 0, 11]]

    torch.testing.assert_close(mmapped.get_many(rows), full.get_many(rows), rtol=0.0, atol=0.0)


def test_f32_sidecar_rejects_a_different_same_shape_faiss_index(tmp_path):
    path, _, vector_path, metadata_path, corpus, _ = build_sidecar(tmp_path)
    other_dir = tmp_path / "other"
    other_dir.mkdir()
    other_path, _ = build_index(other_dir, seed=6)

    with pytest.raises(RuntimeError, match="FAISS index quick fingerprint"):
        FaissDocVectorStore(
            other_path,
            use_mmap=True,
            vector_path=vector_path,
            metadata_path=metadata_path,
            corpus_path=corpus,
        )


def test_f32_sidecar_rejects_post_validation_corruption(tmp_path):
    path, _, vector_path, metadata_path, corpus, _ = build_sidecar(tmp_path)
    with vector_path.open("r+b") as handle:
        handle.seek(-1, 2)
        original = handle.read(1)
        handle.seek(-1, 2)
        handle.write(bytes([original[0] ^ 0x01]))

    with pytest.raises(RuntimeError, match="document-vector sidecar quick fingerprint"):
        FaissDocVectorStore(
            path,
            use_mmap=True,
            vector_path=vector_path,
            metadata_path=metadata_path,
            corpus_path=corpus,
        )
