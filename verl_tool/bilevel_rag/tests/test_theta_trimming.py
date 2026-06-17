import torch

from verl_tool.bilevel_rag.workers.fsdp_workers import _trim_microbatch_to_active_length


def test_trim_microbatch_to_active_length_removes_only_padding_columns():
    input_ids = torch.arange(12).reshape(2, 6)
    attention_mask = torch.tensor([[1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 1, 0]])
    position_ids = torch.arange(6).repeat(2, 1)
    target_mask = torch.tensor([[0, 0, 1, 0, 0, 0], [0, 0, 0, 1, 1, 0]])

    trimmed_ids, trimmed_attention, trimmed_positions, trimmed_targets = _trim_microbatch_to_active_length(
        input_ids, attention_mask, position_ids, target_mask
    )

    assert trimmed_ids.shape == (2, 5)
    torch.testing.assert_close(trimmed_attention, attention_mask[:, :5])
    torch.testing.assert_close(trimmed_positions, position_ids[:, :5])
    torch.testing.assert_close(trimmed_targets, target_mask[:, :5])



def test_length_bucket_partitions_keep_batches_under_token_budget():
    from verl_tool.bilevel_rag.workers.fsdp_workers import _length_bucket_partitions

    attention_mask = torch.tensor([
        [1, 1, 1, 1, 1, 1, 0, 0],
        [1, 1, 0, 0, 0, 0, 0, 0],
        [1, 1, 1, 1, 1, 0, 0, 0],
        [1, 1, 1, 0, 0, 0, 0, 0],
    ])

    partitions = _length_bucket_partitions(
        attention_mask,
        max_token_len=6,
        sort_rows=True,
        sync_across_ranks=False,
    )

    seen = sorted(idx for partition in partitions for idx in partition)
    assert seen == [0, 1, 2, 3]
    lengths = attention_mask.sum(dim=-1).tolist()
    for partition in partitions:
        padded_tokens = max(lengths[idx] for idx in partition) * len(partition)
        assert padded_tokens <= 6


def test_dynamic_theta_logp_restores_original_row_order():
    from types import SimpleNamespace

    from verl_tool.bilevel_rag.workers.fsdp_workers import _BilevelActorMixin

    class UniformLogitModule(torch.nn.Module):
        def forward(self, input_ids, attention_mask, position_ids, use_cache=False):
            del attention_mask, position_ids, use_cache
            logits = torch.zeros((*input_ids.shape, 32), dtype=torch.float32, device=input_ids.device)
            return SimpleNamespace(logits=logits)

    class Worker(_BilevelActorMixin):
        actor_module_fsdp = UniformLogitModule()
        device_name = "cpu"

    payload = {
        "input_ids": [
            [1, 2, 3, 4, 5, 0, 0, 0],
            [1, 6, 7, 0, 0, 0, 0, 0],
            [1, 8, 9, 10, 11, 12, 0, 0],
            [1, 13, 14, 15, 0, 0, 0, 0],
        ],
        "attention_mask": [
            [1, 1, 1, 1, 1, 0, 0, 0],
            [1, 1, 1, 0, 0, 0, 0, 0],
            [1, 1, 1, 1, 1, 1, 0, 0],
            [1, 1, 1, 1, 0, 0, 0, 0],
        ],
        "position_ids": [list(range(8)) for _ in range(4)],
        "target_mask": [
            [0, 0, 0, 0, 1, 0, 0, 0],
            [0, 1, 1, 0, 0, 0, 0, 0],
            [0, 1, 1, 1, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0, 0, 0],
        ],
        "micro_batch_size": 1,
    }

    fixed_payload = dict(payload, use_dynamic_bsz=False)
    dynamic_payload = dict(
        payload,
        use_dynamic_bsz=True,
        sort_rows=True,
        max_token_len_per_gpu=8,
        adaptive_bsz=False,
    )

    fixed_logp, _ = Worker()._payload_row_logps(fixed_payload, temperature=1.0)
    dynamic_logp, metrics = Worker()._payload_row_logps(dynamic_payload, temperature=1.0)

    torch.testing.assert_close(dynamic_logp.cpu(), fixed_logp.cpu())
    assert metrics["num_micro_batches"] >= 1.0
    assert metrics["max_token_len_per_gpu"] == 8.0



def test_unpadded_dynamic_theta_logp_matches_padded_fixed_path():
    from types import SimpleNamespace

    from verl_tool.bilevel_rag.workers.fsdp_workers import _BilevelActorMixin

    class UniformLogitModule(torch.nn.Module):
        def forward(self, input_ids, attention_mask, position_ids, use_cache=False):
            del attention_mask, position_ids, use_cache
            logits = torch.zeros((*input_ids.shape, 32), dtype=torch.float32, device=input_ids.device)
            return SimpleNamespace(logits=logits)

    class Worker(_BilevelActorMixin):
        actor_module_fsdp = UniformLogitModule()
        device_name = "cpu"

    padded_payload = {
        "input_ids": [
            [1, 2, 3, 4, 5, 0, 0, 0],
            [1, 6, 7, 0, 0, 0, 0, 0],
            [1, 8, 9, 10, 11, 12, 0, 0],
        ],
        "attention_mask": [
            [1, 1, 1, 1, 1, 0, 0, 0],
            [1, 1, 1, 0, 0, 0, 0, 0],
            [1, 1, 1, 1, 1, 1, 0, 0],
        ],
        "position_ids": [list(range(8)) for _ in range(3)],
        "target_mask": [
            [0, 0, 0, 0, 1, 0, 0, 0],
            [0, 1, 1, 0, 0, 0, 0, 0],
            [0, 1, 1, 1, 0, 0, 0, 0],
        ],
        "micro_batch_size": 1,
    }
    unpadded_payload = {
        "input_ids": [
            [1, 2, 3, 4, 5],
            [1, 6, 7],
            [1, 8, 9, 10, 11, 12],
        ],
        "row_lengths": [5, 3, 6],
        "target_lengths": [1, 2, 3],
        "pad_id": 0,
        "micro_batch_size": 1,
        "unpadded": True,
        "use_dynamic_bsz": True,
        "sort_rows": True,
        "max_token_len_per_gpu": 8,
        "adaptive_bsz": False,
    }

    fixed_logp, _ = Worker()._payload_row_logps(dict(padded_payload, use_dynamic_bsz=False), temperature=1.0)
    dynamic_logp, metrics = Worker()._payload_row_logps(unpadded_payload, temperature=1.0)

    torch.testing.assert_close(dynamic_logp.cpu(), fixed_logp.cpu())
    assert metrics["microbatch_prep_s"] >= 0.0
    assert metrics["forward_s"] >= 0.0
