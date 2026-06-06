import json

from verl_tool.bilevel_rag.rag.events import BilevelEvent
from verl_tool.bilevel_rag.rag.retrieval_audit import write_retrieval_audit


def test_write_retrieval_audit_jsonl(tmp_path):
    event = BilevelEvent(
        event_id="traj0:0",
        row_idx=0,
        trajectory_id="traj0",
        turn_id=0,
        query="who wrote dune",
        prefix_text="<search>who wrote dune</search>",
        question="Who wrote Dune?",
        gold_answers=["Frank Herbert"],
        selected_rank=0,
        doc_ids=["doc-0", "doc-1"],
        faiss_indices=[10, 11],
        contents=["Dune\nDune is a novel by Frank Herbert.", "Other\nNot the selected doc."],
        scores=[12.0, 8.0],
        old_logprobs=[-0.1, -2.0],
        advantage=0.5,
        weight=1.0,
    )
    path = tmp_path / "audit" / "global_step_25.jsonl"

    written = write_retrieval_audit(
        [event],
        path,
        global_step=25,
        max_events=0,
        content_chars=12,
        prefix_chars=16,
    )

    assert written == 1
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) == 1
    assert rows[0]["global_step"] == 25
    assert rows[0]["event_id"] == "traj0:0"
    assert rows[0]["query"] == "who wrote dune"
    assert rows[0]["prefix_truncated"] is True
    assert rows[0]["candidates"][0]["selected"] is True
    assert rows[0]["candidates"][0]["doc_id"] == "doc-0"
    assert rows[0]["candidates"][0]["title"] == "Dune"
    assert rows[0]["candidates"][0]["contents"].startswith("Dune")
    assert rows[0]["candidates"][0]["contents_truncated"] is True
