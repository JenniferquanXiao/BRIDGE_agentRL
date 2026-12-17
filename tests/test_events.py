import numpy as np
import torch
from tensordict import TensorDict

from verl import DataProto
from bridge.rag.events import extract_bilevel_events


def test_extract_events_normalizes_per_trajectory():
    event = {
        "event_id": "t0:0",
        "trajectory_id": "t0",
        "turn_id": 0,
        "query": "who",
        "prefix_text": "<search>who</search>",
        "doc_ids": ["d0"],
        "faiss_indices": [0],
        "contents": ["Title\nBody"],
        "scores": [1.0],
        "old_logprobs": [0.0],
    }
    batch = DataProto(
        batch=TensorDict(
            {
                "advantages": torch.tensor([[1.0, 1.0], [3.0, 3.0]]),
                "response_mask": torch.tensor([[1, 1], [1, 1]]),
            },
            batch_size=[2],
        ),
        non_tensor_batch={
            "tool_interact_info": np.array(
                [[{"bilevel_events": [event]}, {"bilevel_events": [event]}], []], dtype=object
            ),
            "reward_model": np.array([{"ground_truth": ["A"]}, {"ground_truth": ["B"]}], dtype=object),
            "extra_info": np.array([{"question": "q0"}, {"question": "q1"}], dtype=object),
        },
    )
    events = extract_bilevel_events(batch)
    assert len(events) == 2
    assert events[0].weight == 0.5
    assert events[1].weight == 0.5
    assert events[0].advantage == 1.0
    assert events[1].advantage == 1.0
