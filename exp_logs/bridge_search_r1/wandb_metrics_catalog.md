# BRIDGE Search-R1 W&B Metrics Catalog

Last updated: 2026-07-03 14:58 JST.

Scope:

- Experiment family: BRIDGE / bilevel RAG on Search-R1 7B.
- Formal run target: `bridge-search-r1-7b-formal200-nodef2-wandb-tsubame_8059932`.
- W&B project: `team-sasya/bridge_search_r1`.

Code sources:

- Event extraction and retrieval-health metrics:
  `verl_tool/bilevel_rag/rag/events.py`.
- Trainer insertion point, theta-likelihood metrics, audit metrics, and
  checkpoint cadence:
  `verl_tool/bilevel_rag/trainer/ray_trainer.py`.
- Eta-side optimization metrics:
  `verl_tool/bilevel_rag/eta/updater.py`.
- Regression tests:
  `verl_tool/bilevel_rag/tests/test_event_metrics.py`,
  `verl_tool/bilevel_rag/tests/test_retrieval_audit.py`,
  `verl_tool/bilevel_rag/tests/test_eta_checkpoint.py`.

## Primary Watchlist

These are the first curves to check when the formal W&B run starts:

```text
bilevel/num_events
bilevel/event_row_frac
bilevel/events_per_rollout_row
bilevel/event_truncation_frac
bilevel/candidates_per_event
bilevel/selected_rank0_frac
bilevel/advantage_mean
bilevel/advantage_positive_frac
bilevel/eta_update_skipped
bilevel/eta_update_interval
bilevel/eta_loss
bilevel/eta_rl_loss
bilevel/eta_marginal_loss
bilevel/posterior_entropy_mean
bilevel/posterior_rank0_mean
bilevel/theta_likelihood_rows
bilevel/theta_likelihood_truncation_frac
bilevel/retrieval_audit_events
critic/score/mean
actor/pg_loss
actor/ppo_kl
actor/lr
response/aborted_ratio
verl_tool/tool_call_success/mean
timing_s/gen
timing_s/bilevel_eta
timing_s/update_actor
perf/max_memory_allocated_gb
perf/cpu_memory_used_gb
```

## Event Coverage Metrics

These check whether the rollout is actually producing retrieval events that
can train eta.

```text
bilevel/raw_event_count
bilevel/num_events
bilevel/rollout_row_count
bilevel/event_row_count
bilevel/event_trajectory_count
bilevel/event_row_frac
bilevel/events_per_rollout_row
```

Interpretation:

- `raw_event_count`: all extracted events before internal top-k truncation.
- `num_events`: usable events after internal top-k truncation.
- `event_row_frac`: fraction of rollout rows with at least one usable event.
- `events_per_rollout_row`: usable retrieval events per rollout row.
- If `num_events` or `event_row_frac` collapses to zero, the tool/retrieval
  path or prompt behavior is broken even if PPO still logs steps.

## Candidate And Truncation Metrics

These diagnose whether the scheduled `internal_topk` is cutting away useful
events.

```text
bilevel/internal_topk
bilevel/raw_candidate_count
bilevel/candidate_count
bilevel/events_dropped_by_truncation
bilevel/event_truncation_frac
bilevel/candidates_per_event
bilevel/raw_candidates_per_raw_event
```

Interpretation:

- `event_truncation_frac` rises when selected documents fall outside the
  scheduled `internal_topk`.
- `candidates_per_event` should track the active `internal_topk` unless events
  have fewer candidates.
- For formal BRIDGE Search-R1, expected schedule is `internal_topk=10` through
  step 100, then `internal_topk=20`.

## Retrieval Selection Metrics

These show whether selected documents are mostly rank-0 or distributed across
candidate ranks.

```text
bilevel/selected_rank_mean
bilevel/selected_rank_max
bilevel/selected_rank0_frac
bilevel/retriever_score_top0_mean
bilevel/retriever_score_selected_mean
bilevel/old_logprob_selected_mean
bilevel/doc_id_unique_frac
```

Interpretation:

- `selected_rank0_frac` near 1.0 means visible retrieval is almost always top-1.
- `doc_id_unique_frac` helps catch repeated or degenerate retrieved documents.
- `retriever_score_selected_mean` compared with `retriever_score_top0_mean`
  indicates how far selected evidence is from the top FAISS candidate.

## Advantage And Weight Metrics

These show whether event-level retriever credit has signal.

```text
bilevel/advantage_mean
bilevel/advantage_min
bilevel/advantage_max
bilevel/advantage_abs_mean
bilevel/advantage_positive_frac
bilevel/event_weight_mean
bilevel/event_weight_max
```

Interpretation:

- `advantage_abs_mean` near zero means eta-side RL has little learning signal.
- `advantage_positive_frac` is a quick sanity check for reward balance.
- `event_weight_*` reflects per-trajectory event normalization.

## Eta Schedule And Update Metrics

These confirm whether eta is updating at the expected cadence and with the
intended objective mix.

```text
bilevel/eta_update_skipped
bilevel/eta_updates_disabled
bilevel/eta_update_interval
bilevel/eta_rl_weight
bilevel/q_temperature
bilevel/posterior_temperature
bilevel/eta_rl_credit_posterior_topk
bilevel/post_update_eta_metrics
bilevel/eta_rl_only
bilevel/theta_likelihood_skipped
```

Interpretation:

- `eta_update_skipped=1` is expected on non-update steps according to
  `eta_update_interval`; it is not by itself an error.
- Formal Search-R1 schedule: update every 2 steps through step 25, every 4
  steps through step 100, then every 8 steps.
- `eta_rl_credit_posterior_topk=1` means posterior top-k credit is active.

## Eta Loss Metrics

These show the eta optimizer objective values.

```text
bilevel/eta_loss
bilevel/eta_rl_loss
bilevel/eta_marginal_loss
bilevel/eta_top1_logq_mean
```

Interpretation:

- `eta_loss` is the weighted eta objective actually backpropagated.
- `eta_rl_loss` is retriever PPO-side loss.
- `eta_marginal_loss` is the RAG marginal likelihood loss.
- `eta_top1_logq_mean` is a post-update diagnostic when
  `post_update_eta_metrics=True`.

Optional grad-normalization metrics appear only when
`eta_loss_normalization=grad_norm`:

```text
bilevel/eta_loss_normalization_grad_norm
bilevel/eta_rl_grad_norm
bilevel/eta_rag_grad_norm
bilevel/eta_rl_grad_norm_ema
bilevel/eta_rag_grad_norm_ema
bilevel/eta_rl_loss_scale
bilevel/eta_rag_loss_scale
```

## Posterior Metrics

These appear when `retriever_rl_credit=posterior_topk`.

```text
bilevel/posterior_entropy_mean
bilevel/posterior_rank0_mean
bilevel/posterior_max_mean
```

Interpretation:

- `posterior_entropy_mean` measures how concentrated posterior credit is over
  top-k candidates.
- `posterior_rank0_mean` is posterior mass assigned to rank 0.
- `posterior_max_mean` is the max posterior mass per event.

## Theta-Likelihood Metrics

These diagnose the extra theta likelihood pass used by RAG-side eta updates.

```text
bilevel/theta_likelihood_rows
bilevel/theta_likelihood_seq_len_max
bilevel/theta_likelihood_seq_len_mean
bilevel/theta_likelihood_truncation_frac
bilevel/theta_likelihood_num_micro_batches
bilevel/theta_likelihood_max_token_len_per_gpu
bilevel/theta_likelihood_payload_s
bilevel/theta_likelihood_microbatch_prep_s
bilevel/theta_likelihood_forward_s
```

Interpretation:

- `theta_likelihood_rows` should roughly match usable event-candidate rows when
  RAG-side updates are active.
- `theta_likelihood_truncation_frac` should stay low; high values mean the
  likelihood prompt/candidate rows exceed configured max length.
- Timing keys help separate theta-likelihood overhead from rollout and actor
  update time.

## Retrieval Audit Metrics

```text
bilevel/retrieval_audit_events
bilevel/retrieval_audit_failed
```

Interpretation:

- `retrieval_audit_events` reports how many events were written to the JSONL
  audit file for a step.
- `retrieval_audit_failed=1` indicates audit writing failed and should be
  inspected in the training log.

Audit files are expected under:

```text
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/bridge_search_r1/trajectory_dumps/<run_name>/retrieval_audit/
```

## Freeze-Baseline Metrics

These should be absent or zero for the main formal BRIDGE run, but are useful
for ablations.

```text
bilevel/critic_update_skipped_freeze_theta
bilevel/theta_update_skipped_freeze_theta
```

Interpretation:

- These mark frozen-theta ablation behavior.
- If they appear in the main BRIDGE formal run, the launcher configuration is
  wrong.

## Standard Verl / VerlTool Metrics To Pair With Bilevel Metrics

BRIDGE-specific metrics should be read together with the normal PPO, tool, and
performance metrics already logged by the trainer:

```text
critic/score/mean
critic/rewards/mean
critic/advantages/mean
actor/pg_loss
actor/ppo_kl
actor/kl_loss
actor/kl_coef
actor/grad_norm
actor/lr
response_length/mean
response_length/clip_ratio
response/aborted_ratio
prompt_length/mean
verl_tool/tool_call_success/mean
verl_tool/valid_traj/mean
verl_tool/num_turns/mean
verl_tool/tool_processing_time_sec/mean
timing_s/gen
timing_s/reward
timing_s/old_log_prob
timing_s/ref
timing_s/adv
timing_s/bilevel_eta
timing_s/update_actor
timing_s/save_checkpoint
perf/max_memory_allocated_gb
perf/max_memory_reserved_gb
perf/cpu_memory_used_gb
perf/throughput
```

## First-Run Sanity Gates

When `8059932` starts, the first useful W&B/console checks are:

1. `bilevel/num_events > 0` after the first training step.
2. `bilevel/event_row_frac > 0`, otherwise rollouts are not using retrieval
   often enough to train eta.
3. `verl_tool/tool_call_success/mean == 1.0` or close to it.
4. `bilevel/theta_likelihood_rows > 0` on eta update steps.
5. `bilevel/eta_update_skipped` alternates according to the configured update
   interval.
6. `bilevel/retrieval_audit_events > 0` at audit steps.
7. `response/aborted_ratio` remains low.
8. `perf/max_memory_allocated_gb` and `perf/cpu_memory_used_gb` remain within
   the preflight envelope.
