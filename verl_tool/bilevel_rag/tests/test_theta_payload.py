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
