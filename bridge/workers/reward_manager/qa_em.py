"""Exact-match QA rewards shared by the two search methods."""

import torch
from verl.workers.reward_manager.registry import register
from bridge.scoring import count_answer_tags, em_check, extract_solution


def compute_score(solution_str, ground_truth):
    answer = extract_solution(solution_str)
    targets = ground_truth["target"] if isinstance(ground_truth, dict) else ground_truth
    if answer is None or not em_check(answer, targets):
        return 0.0
    # Preserve the training penalty for repeated answer tags. The offline
    # evaluation script reports plain, binary exact match.
    return 0.25 if max(count_answer_tags(solution_str)) > 10 else 1.0


@register("qa_em")
class VTSearchQAEMRewardManager:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, data, return_dict=False):
        responses = data.batch["responses"]
        rewards = torch.zeros_like(responses, dtype=torch.float32)
        lengths = data.batch["attention_mask"][:, -responses.size(1) :].sum(-1).tolist()
        texts = self.tokenizer.batch_decode(
            [row[: int(length)] for row, length in zip(responses, lengths, strict=True)],
            skip_special_tokens=True,
        )
        scores, correct, wrong = [], [], []
        for i, text in enumerate(texts):
            truth = data.non_tensor_batch["reward_model"][i]["ground_truth"]
            score = compute_score(text, truth)
            scores.append(score)
            length = int(lengths[i])
            (correct if score else wrong).append(length)
            if length:
                rewards[i, length - 1] = score
        if not return_dict:
            return rewards
        extras = {"score": scores}
        for key, values in (("correct", correct), ("wrong", wrong)):
            extras[f"{key}_response_length"] = [sum(values) / max(len(values), 1)] * len(scores)
        return {"reward_tensor": rewards, "reward_extra_info": extras}
