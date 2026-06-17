from verl_tool.bilevel_rag.rag.theta_payload import build_theta_payload_from_rows, format_answer_target


class TinyTokenizer:
    pad_token_id = 0
    eos_token_id = 2

    def encode(self, text, add_special_tokens=False):
        return [ord(ch) % 251 + 3 for ch in text]


def test_theta_payload_masks_only_answer_tokens():
    rows = {
        "event_ids": ["e0"],
        "candidate_ranks": [0],
        "prefix_texts": ["prefix"],
        "doc_texts": ["Title\nBody"],
        "gold_answers": ["gold"],
    }
    payload = build_theta_payload_from_rows(tokenizer=TinyTokenizer(), rows=rows, max_length=64)
    assert len(payload["input_ids"]) == 1
    assert sum(payload["target_mask"][0]) == len(TinyTokenizer().encode(format_answer_target("gold")))
    first_target = payload["target_mask"][0].index(1)
    assert all(v == 0 for v in payload["target_mask"][0][:first_target])



def test_answer_target_format_helper_preserves_search_r1_default():
    assert format_answer_target("gold") == "<answer> gold </answer>"
    assert format_answer_target("gold", answer_format="compact") == "<answer>gold</answer>"



def test_theta_payload_records_lengths_and_truncation():
    rows = {
        "event_ids": ["e0", "e1"],
        "candidate_ranks": [0, 0],
        "prefix_texts": ["short", "x" * 1000],
        "doc_texts": ["Title\nBody", "Title\nBody"],
        "gold_answers": ["gold", "gold"],
    }
    payload = build_theta_payload_from_rows(tokenizer=TinyTokenizer(), rows=rows, max_length=256)
    assert payload["row_lengths"][0] < 256
    assert payload["row_lengths"][1] == 256
    assert payload["row_truncated"] == [0.0, 1.0]



def test_unpadded_payload_uses_component_caches_without_changing_padded_output():
    from verl_tool.bilevel_rag.rag.theta_payload import build_unpadded_theta_payload_from_rows

    class CountingTokenizer(TinyTokenizer):
        def __init__(self):
            self.calls = []

        def encode(self, text, add_special_tokens=False):
            self.calls.append(text)
            return super().encode(text, add_special_tokens=add_special_tokens)

    rows = {
        "event_ids": ["e0", "e0"],
        "candidate_ranks": [0, 0],
        "prefix_texts": ["prefix", "prefix"],
        "doc_texts": ["Title\nBody", "Title\nBody"],
        "gold_answers": ["gold", "gold"],
    }
    tokenizer = CountingTokenizer()
    unpadded = build_unpadded_theta_payload_from_rows(tokenizer=tokenizer, rows=rows, max_length=64)
    padded = build_theta_payload_from_rows(tokenizer=TinyTokenizer(), rows=rows, max_length=64)

    assert len(tokenizer.calls) == 2
    assert unpadded["input_ids"][0] == padded["input_ids"][0][: unpadded["row_lengths"][0]]
    assert unpadded["input_ids"][1] == padded["input_ids"][1][: unpadded["row_lengths"][1]]
    assert sum(padded["target_mask"][0]) == unpadded["target_lengths"][0]
