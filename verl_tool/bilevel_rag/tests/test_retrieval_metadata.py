from verl_tool.bilevel_rag.retrieval.metadata import canonical_doc_id


def test_doc_id_prefers_stable_corpus_ids():
    assert canonical_doc_id({"id": "a", "_id": "b", "doc_id": "c"}, 7) == "a"
    assert canonical_doc_id({"_id": "b", "doc_id": "c"}, 7) == "b"
    assert canonical_doc_id({"doc_id": "c"}, 7) == "c"
    assert canonical_doc_id({}, 7) == "faiss:7"

