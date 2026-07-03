from verl_tool.bilevel_rag.rag.events import BilevelEvent, summarize_bilevel_events, truncate_bilevel_events


def make_event(event_id, row_idx, trajectory_id, selected_rank=0, candidates=3, advantage=0.0):
    return BilevelEvent(
        event_id=event_id,
        row_idx=row_idx,
        trajectory_id=trajectory_id,
        turn_id=0,
        query="who wrote dune",
        prefix_text="Question: Who wrote Dune?\n<search>who wrote dune</search>",
        question="Who wrote Dune?",
        gold_answers=["Frank Herbert"],
        selected_rank=selected_rank,
        doc_ids=[f"doc-{rank}" for rank in range(candidates)],
        faiss_indices=list(range(candidates)),
        contents=[f"Doc {rank}\ncontents" for rank in range(candidates)],
        scores=[10.0 - rank for rank in range(candidates)],
        old_logprobs=[-0.1 - rank for rank in range(candidates)],
        advantage=advantage,
        weight=1.0,
    )


def test_summarize_bilevel_events_reports_retrieval_health():
    events = [
        make_event("traj0:0", row_idx=0, trajectory_id="traj0", selected_rank=0, candidates=3, advantage=0.5),
        make_event("traj0:1", row_idx=0, trajectory_id="traj0", selected_rank=1, candidates=2, advantage=0.5),
        make_event("traj1:0", row_idx=1, trajectory_id="traj1", selected_rank=0, candidates=1, advantage=-0.25),
    ]

    metrics = summarize_bilevel_events(
        events,
        raw_event_count=4,
        raw_candidate_count=9,
        rollout_row_count=8,
    )

    assert metrics["bilevel/raw_event_count"] == 4.0
    assert metrics["bilevel/num_events"] == 3.0
    assert metrics["bilevel/raw_candidate_count"] == 9.0
    assert metrics["bilevel/candidate_count"] == 6.0
    assert metrics["bilevel/event_row_count"] == 2.0
    assert metrics["bilevel/event_row_frac"] == 0.25
    assert metrics["bilevel/events_per_rollout_row"] == 0.375
    assert metrics["bilevel/events_dropped_by_truncation"] == 1.0
    assert metrics["bilevel/event_truncation_frac"] == 0.25
    assert metrics["bilevel/candidates_per_event"] == 2.0
    assert metrics["bilevel/raw_candidates_per_raw_event"] == 2.25
    assert metrics["bilevel/selected_rank_mean"] == 1.0 / 3.0
    assert metrics["bilevel/selected_rank_max"] == 1.0
    assert metrics["bilevel/selected_rank0_frac"] == 2.0 / 3.0
    assert metrics["bilevel/advantage_mean"] == 0.25
    assert metrics["bilevel/advantage_positive_frac"] == 2.0 / 3.0
    assert metrics["bilevel/doc_id_unique_frac"] == 3.0 / 6.0
    assert metrics["bilevel/retriever_score_top0_mean"] == 10.0
    assert metrics["bilevel/retriever_score_selected_mean"] == (10.0 + 9.0 + 10.0) / 3.0
    assert metrics["bilevel/old_logprob_selected_mean"] == (-0.1 - 1.1 - 0.1) / 3.0


def test_summarize_bilevel_events_reports_zeroes_for_empty_batch():
    metrics = summarize_bilevel_events([], raw_event_count=0, raw_candidate_count=0, rollout_row_count=8)

    assert metrics["bilevel/num_events"] == 0.0
    assert metrics["bilevel/event_row_frac"] == 0.0
    assert metrics["bilevel/events_per_rollout_row"] == 0.0
    assert metrics["bilevel/candidates_per_event"] == 0.0
    assert metrics["bilevel/selected_rank0_frac"] == 0.0


def test_summarize_bilevel_events_matches_truncated_events():
    raw_events = [
        make_event("traj0:0", row_idx=0, trajectory_id="traj0", selected_rank=0, candidates=4),
        make_event("traj1:0", row_idx=1, trajectory_id="traj1", selected_rank=3, candidates=4),
    ]
    truncated = truncate_bilevel_events(raw_events, internal_topk=2)

    metrics = summarize_bilevel_events(
        truncated,
        raw_event_count=len(raw_events),
        raw_candidate_count=sum(len(event.faiss_indices) for event in raw_events),
        rollout_row_count=2,
    )

    assert len(truncated) == 1
    assert metrics["bilevel/num_events"] == 1.0
    assert metrics["bilevel/candidate_count"] == 2.0
    assert metrics["bilevel/events_dropped_by_truncation"] == 1.0
    assert metrics["bilevel/event_truncation_frac"] == 0.5
