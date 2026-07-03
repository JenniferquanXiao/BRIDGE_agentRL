# SQL / VT-SQL Reproduction Stage 3 W&B Preflight And Formal Plan

Goal: validate SQL W&B logging and prepare the formal VT-SQL baseline shape after data, tool, and scheduled GPU smoke have passed.

Grounding checked before changes:

- VerlTool paper: `docs/papers/verltool_2509.01055v1.pdf`, Appendix A.3/A.7, Table 6/Table 9.
- Official SQL README: `examples/train/skysql/README.md`.
- Official SQL recipe: `examples/train/skysql/train_7b.sh`.
- Passed SQL data/tool/smoke records:
  - `exp_logs/skysql_repro/stage1_plan_and_data.md`
  - `exp_logs/skysql_repro/stage2_gpu_smoke.md`
- TSUBAME runbook: `docs/tsubame_runbook.md`.
- Existing multi-host/W&B launcher patterns:
  - `scripts/tsubame/deepsearch_repro_nodef2_8b_wandb.sh`
  - `scripts/tsubame/deepsearch_repro_gpu1x8_wandb.sh`
  - `scripts/tsubame/search_r1_baseline_nodef2_full1005_wandb.sh`
  - `scripts/tsubame/search_r1_baseline_gpu1x8_wandb.sh`

## Current Official Parameters To Preserve

From the paper Table 9 and `examples/train/skysql/train_7b.sh`:

```text
model=Qwen/Qwen2.5-Coder-7B-Instruct
reward_manager=sqlcoder
algorithm.adv_estimator=grpo
n_gpus_per_node=8
n_nodes=1
rollout_batch_size=256
n=5
ppo_mini_batch_size=256
temperature=0.6
top_p=0.95
lr=1e-6
max_turns=5
val_max_turns=5
max_prompt_length=4096
max_response_length=4096
max_action_length=2048
max_obs_length=1024
action_stop_tokens=</sql>
rollout_mode=async
actor.strategy=fsdp
critic.strategy=fsdp
gpu_memory_utilization=0.8
do_offload=False
save_freq=5
test_freq=10
total_epochs=30
enable_prefix_caching=False
```

Known topology deviation for TSUBAME:

```text
official/local recipe shape=single host with 8 visible GPUs
TSUBAME node_f=1=single host with 4 visible H100s
TSUBAME node_f=2=8 H100s across 2 hosts, 4 visible GPUs per host
```

Therefore a `node_f=2` run is resource-equivalent to 8 H100s but not topology-identical to the official single-node 8-GPU script. This must be reported with any formal result.

## W&B Preflight

Added:

```text
scripts/tsubame/skysql_preflight_nodeh1_wandb.sh
```

This wrapper reuses the passed `scripts/tsubame/skysql_smoke_nodeh1.sh` path and changes only logging identity:

```text
RUN_PROFILE=preflight-nodeh1-2h100-wandb
WANDB_MODE=online
WANDB_ENTITY=team-sasya
WANDB_PROJECT=sqlcoder
TRAINER_LOGGERS=['console','file','wandb']
```

It intentionally keeps the reduced smoke settings from Stage 2:

```text
resource=node_h=1
requested_gpus=2
TRAIN_STEPS=1
TRAIN_BATCH_SIZE=2
N_SAMPLES=2
AGENT_LOOP_WORKERS=2
VAL_BEFORE_TRAIN=False
SAVE_FREQ=-1
TEST_FREQ=-1
```

Purpose:

- Verify W&B online logging under `team-sasya/sqlcoder`.
- Reconfirm SQL tool server, rollout, reward, file metrics, and rollout dump after adding W&B.
- Avoid spending `node_f` before the logging path is known good.

Submit command:

```bash
ssh tsubame 'cd /work/1/ua04001/projects/selective-agentRL && qsub -g tga-digitaltwin scripts/tsubame/skysql_preflight_nodeh1_wandb.sh'
```

Submitted:

```text
job_id=8034469
job_name=skysql_wb_pf
resource=node_h=1
qsub_time=2026-06-30 06:07:57 JST
start_time=2026-06-30 06:07:59 JST
host=r23n4
state_at_2026-06-30_06:08_JST=running
main_log=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/skysql_preflight_nodeh1_wandb.8034469.log
expected_run_name=skysql-qwen25-coder-7b-preflight-nodeh1-2h100-wandb-tsubame_8034469
```

Outcome:

```text
status=deleted before completion
delete_time=2026-06-30 06:10 JST
reason=inner smoke script overwrote TRAINER_LOGGERS to ['console','file'], so the job could not validate W&B online logging
training_semantics_affected=no; this was a preflight logging wrapper issue
fix=scripts/tsubame/skysql_smoke_nodeh1.sh now uses TRAINER_LOGGERS="${TRAINER_LOGGERS:-['console','file']}"
grounding=matches existing env override pattern in scripts/skysql_train.sh and Search-R1/DeepSearch W&B wrappers
```

Resubmitted after the logging override fix:

```text
job_id=8034470
job_name=skysql_wb_pf
resource=node_h=1
qsub_time=2026-06-30 06:10:26 JST
start_time=2026-06-30 06:10:28 JST
host=r23n4
state_at_2026-06-30_06:10_JST=running
main_log=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/skysql_preflight_nodeh1_wandb.8034470.log
expected_run_name=skysql-qwen25-coder-7b-preflight-nodeh1-2h100-wandb-tsubame_8034470
```

Outcome:

```text
host=r23n4
qsub_time=2026-06-30 06:10:26 JST
start_time=2026-06-30 06:10:44 JST
end_time=2026-06-30 06:15:58 JST
failed=0
exit_status=0
ru_wallclock=313.829
wallclock=330.549
maxrss=65.275G
maxvmem=75.035T
max_usage_in_bytes=72.133G
wandb_run=https://wandb.ai/team-sasya/sqlcoder/runs/0834ksqn
file_metrics=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/skysql_repro/file_metrics/sqlcoder/skysql-qwen25-coder-7b-preflight-nodeh1-2h100-wandb-tsubame_8034470.jsonl
rollout_dump=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/skysql_repro/trajectory_dumps/skysql-qwen25-coder-7b-preflight-nodeh1-2h100-wandb-tsubame_8034470/rollout/1.jsonl
```

Success evidence:

```text
trainer.logger=['console','file','wandb']
wandb: View project at https://wandb.ai/team-sasya/sqlcoder
wandb: View run at https://wandb.ai/team-sasya/sqlcoder/runs/0834ksqn
training/global_step:1
critic/score/mean:0.0
critic/score/max:1.0
critic/score/min:-1.0
verl_tool/tool_call_success/mean:1.0
verl_tool/valid_traj/mean:1.0
Training Progress: 100%|...| 1/1
wandb: Synced 5 W&B file(s), 0 media file(s), 0 artifact file(s) and 0 other file(s)
```

Known nonfatal shutdown artifact:

```text
exception=BrokenPipeError: [Errno 32] Broken pipe
location=wandb atexit callback after sync
classification=nonfatal
reason=the run synced to W&B and SGE recorded exit_status=0; this matches the DeepSearch W&B preflight behavior already recorded in exp_logs/deepsearch_repro/stage4_repro_scripts_and_preflight.md
```

## Formal Plan

Do not submit the formal SQL baseline until the W&B preflight passes.

Planned formal run shape:

```text
resource=node_f=2
expected_ray_hosts=2
ray_gpus_per_host=4
total_h100=8
WANDB_MODE=online
WANDB_ENTITY=team-sasya
WANDB_PROJECT=sqlcoder
TRAINER_LOGGERS=['console','file','wandb']
```

Planned formal run will preserve official SQL hyperparameters unless a failure is traced to launcher/resource shape. Any launcher-only fix must be recorded separately from algorithmic parameters.

Launcher difference to record for formal run:

```text
official_sql_recipe=verl_tool.servers.serve --tool_type sql --workers_per_tool 256 --use_ray True
validated_tsubame_sql_path=verl_tool.servers.serve --tool_type sql --workers_per_tool 256 --use_ray False
reason=the explicit TSUBAME Ray cluster is used for trainer/vLLM workers; SQL data/tool/smoke/W&B preflight all passed with the non-Ray thread-pool SQL tool server path
classification=launcher/resource difference, not model/training/reward hyperparameter change
```
