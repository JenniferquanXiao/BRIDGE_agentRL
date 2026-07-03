# SQL / VT-SQL Reproduction Stage 4 Formal NodeF2 W&B Run

Goal: submit the formal VT-SQL baseline run after SQL data prep, tool probe, scheduled GPU smoke, and W&B preflight all passed.

Grounding:

- Paper: `docs/papers/verltool_2509.01055v1.pdf`, Appendix A.3/A.7, Table 6/Table 9.
- Official SQL README: `examples/train/skysql/README.md`.
- Official SQL recipe: `examples/train/skysql/train_7b.sh`.
- TSUBAME runbook: `docs/tsubame_runbook.md`.
- Prior SQL records:
  - `exp_logs/skysql_repro/stage1_plan_and_data.md`
  - `exp_logs/skysql_repro/stage2_gpu_smoke.md`
  - `exp_logs/skysql_repro/stage3_wandb_preflight_and_formal_plan.md`

Added scripts:

```text
scripts/tsubame/skysql_repro_gpu1x8_wandb.sh
scripts/tsubame/skysql_repro_nodef2_wandb.sh
```

Resource shape:

```text
resource=node_f=2
expected_ray_hosts=2
ray_gpus_per_host=4
expected_ray_gpus=8
trainer.n_gpus_per_node=4
trainer.nnodes=2
```

Topology caveat:

```text
official/local recipe shape=8 GPUs visible on one host
TSUBAME formal shape=8 H100s across 2 hosts, 4 visible GPUs per host
```

This is resource-equivalent but not topology-identical to the official script. Report this with any result.

Core formal parameters verified by config-only check:

```text
model=Qwen/Qwen2.5-Coder-7B-Instruct
reward_manager=sqlcoder
algorithm.adv_estimator=grpo
data.train_batch_size=256
data.val_batch_size=1024
actor_rollout_ref.actor.ppo_mini_batch_size=256
actor_rollout_ref.actor.optim.lr=1e-6
actor_rollout_ref.rollout.n=5
actor_rollout_ref.rollout.temperature=0.6
actor_rollout_ref.rollout.top_p=0.95
actor_rollout_ref.rollout.gpu_memory_utilization=0.8
actor_rollout_ref.rollout.max_num_seqs=512
actor_rollout_ref.rollout.enable_prefix_caching=False
actor_rollout_ref.rollout.agent.num_workers=8
actor_rollout_ref.agent.max_turns=5
actor_rollout_ref.agent.val_max_turns=5
actor_rollout_ref.agent.max_action_length=2048
actor_rollout_ref.agent.max_obs_length=1024
data.max_prompt_length=4096
data.max_response_length=4096
trainer.val_before_train=True
trainer.save_freq=5
trainer.test_freq=10
trainer.total_epochs=30
trainer.logger=['console','file','wandb']
WANDB_ENTITY=team-sasya
WANDB_PROJECT=sqlcoder
```

Launcher/resource difference:

```text
official_sql_recipe=verl_tool.servers.serve --tool_type sql --workers_per_tool 256 --use_ray True
tsubame_validated_path=verl_tool.servers.serve --tool_type sql --workers_per_tool 256 --use_ray False
```

Reason: the formal wrapper starts an explicit multi-host Ray cluster for trainer/vLLM workers. SQL data prep, CPU tool probe, scheduled GPU smoke, and W&B preflight all passed with the non-Ray SQL tool server path. This is recorded as a launcher/resource difference, not a model/training/reward hyperparameter change.

Submit command:

```bash
ssh tsubame 'cd /work/1/ua04001/projects/selective-agentRL && qsub -g tga-digitaltwin scripts/tsubame/skysql_repro_nodef2_wandb.sh'
```

Submitted:

```text
job_id=8034476
job_name=sql7b_n5
resource=node_f=2
slots=384
qsub_time=2026-06-30 06:26:22 JST
initial_state=qw
main_log=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/skysql_repro_nodef2_wandb.8034476.log
expected_run_name=skysql-qwen25-coder-7b-official-nodef2-8h100-wandb-tsubame_8034476
expected_trainer_log=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/skysql_repro/skysql-qwen25-coder-7b-official-nodef2-8h100-wandb-tsubame_8034476.trainer.log
expected_metrics_jsonl=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/skysql_repro/file_metrics/sqlcoder/skysql-qwen25-coder-7b-official-nodef2-8h100-wandb-tsubame_8034476.jsonl
```

Monitor before marking stable:

- Queue allocation and selected Ray hosts.
- Ray reports 8 GPUs.
- SQL tool server health and SQL probe pass.
- Qwen2.5-Coder-7B model path resolves.
- W&B run URL appears under `team-sasya/sqlcoder`.
- Initial validation starts/completes, or first train step starts if validation is skipped by override.
- File metrics JSONL and rollout/validation dump paths write.

## Completion Check

Checked at `2026-06-30 18:48-18:50 JST`.

```text
job_id=8034476
qstat_state=missing after completion
qacct_failed=0
qacct_exit_status=0
qacct_start_time=2026-06-30 15:32:10 JST
qacct_end_time=2026-06-30 18:29:29 JST
qacct_ru_wallclock=10638.902s
qacct_maxvmem=25.546T
metrics_jsonl_lines=61
last_metric_step=60
checkpoint=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/checkpoints/skysql_repro/skysql-qwen25-coder-7b-official-nodef2-8h100-wandb-tsubame_8034476/global_step_60
wandb_run=https://wandb.ai/team-sasya/sqlcoder/runs/iev90k7t
wandb_sync=Synced 5 W&B file(s), 7 media file(s), 14 artifact file(s)
```

The trainer and outer qsub logs contain a W&B atexit `BrokenPipeError` after
the run summary and W&B sync lines:

```text
Exception ignored in atexit callback: <function _start_and_connect_service.<locals>.teardown_atexit ...>
BrokenPipeError: [Errno 32] Broken pipe
```

Classification: nonfatal shutdown artifact. Evidence: SGE `exit_status=0`,
`failed=0`, step 60 metrics were written, `global_step_60` exists, and W&B
reported successful sync before the atexit callback. The monitoring script now
classifies this specific formal-run W&B teardown as known nonfatal only when
`qacct exit_status=0`, the W&B sync line is present, and the BrokenPipe teardown
is present.

Reproduction status: SQL / VT-SQL formal baseline finished successfully under
the recorded TSUBAME `node_f=2` topology. Training code, model/reward/tool
hyperparameters, and resource settings were not changed after submission.
