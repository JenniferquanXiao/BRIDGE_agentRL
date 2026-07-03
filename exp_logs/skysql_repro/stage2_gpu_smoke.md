# SQL / VT-SQL Reproduction Stage 2 GPU Smoke

Goal: verify the official SQL training path can start the SQL tool server, run async agent rollout through vLLM, compute SQL rewards, write rollout dumps/file metrics, and complete one PPO/GRPO update on scheduled TSUBAME GPU resources before any formal VT-SQL run.

Grounding checked:

- Stage 1 grounding: `exp_logs/skysql_repro/stage1_plan_and_data.md`.
- Official local recipe: `examples/train/skysql/train_7b.sh`.
- Reusable launcher: `scripts/skysql_train.sh`.
- Smoke wrapper: `scripts/tsubame/skysql_smoke_nodeh1.sh`.
- VerlTool rollout worker default: `verl_tool/trainer/config/rollout/rollout.yaml`.
- Existing local official-style launchers with agent worker override:
  - `scripts/deepsearch_train.sh`
  - `scripts/search_r1_baseline_train.sh`

This smoke is not a paper-result reproduction. It intentionally reduces resource-sensitive values while keeping the official SQL/tool/reward/model/trainer path:

```text
model=Qwen/Qwen2.5-Coder-7B-Instruct
reward_manager=sqlcoder
algorithm.adv_estimator=grpo
rollout.name=vllm
rollout.mode=async
actor.strategy=fsdp
critic.strategy=fsdp
tool_type=sql
action_stop_tokens=</sql>
enable_prefix_caching=False
temperature=0.6
top_p=0.95
```

## Script Changes

Added reusable SQL training launcher:

```text
scripts/skysql_train.sh
```

Added scheduled TSUBAME smoke wrapper:

```text
scripts/tsubame/skysql_smoke_nodeh1.sh
```

Added one launcher knob after the first smoke failure:

```text
AGENT_LOOP_WORKERS="${AGENT_LOOP_WORKERS:-8}"
actor_rollout_ref.rollout.agent.num_workers=$AGENT_LOOP_WORKERS
```

Reason: the official configuration default is 8 agent loop workers. That remains the default in `scripts/skysql_train.sh`, preserving formal-run semantics. The smoke wrapper sets `AGENT_LOOP_WORKERS=2` because it uses only `TRAIN_BATCH_SIZE=2` and `N_SAMPLES=2`, producing 4 rollout prompts.

This mirrors the existing project launchers for Search-R1 and DeepSearch, which already expose `actor_rollout_ref.rollout.agent.num_workers` as a launcher parameter.

## First Smoke Attempt

Submit command:

```bash
ssh tsubame 'cd /work/1/ua04001/projects/selective-agentRL && qsub -g tga-digitaltwin scripts/tsubame/skysql_smoke_nodeh1.sh'
```

Job:

```text
job_id=8034388
job_name=skysql_nh1_sm
host=r20n6
resource=node_h=1
requested_gpus=2 via CUDA_VISIBLE_DEVICES=0,1
qsub_time=2026-06-30 05:40:14 JST
start_time=2026-06-30 05:40:37 JST
end_time=2026-06-30 05:46:55 JST
failed=0
exit_status=1
ru_wallclock=377.652
wallclock=399.146
maxrss=61.316G
maxvmem=72.218T
max_usage_in_bytes=72.887G
main_log=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/skysql_smoke_nodeh1.8034388.log
trainer_log=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/skysql_repro/skysql-qwen25-coder-7b-smoke-nodeh1-2h100-tsubame_8034388.trainer.log
```

Result:

```text
data present=yes
tool server health=yes
model/vLLM startup=yes
failure_stage=rollout dispatch before step completion
```

Failure:

```text
AssertionError: only support equal chunk. Got size of DataProto 4 and chunk 8.
```

Diagnosis:

```text
rollout prompts = train_batch_size 2 * n 2 = 4
agent loop workers = default 8
agent loop dispatch requires equal chunking across workers
```

The failure was a smoke-shape mismatch, not a SQL tool, model, vLLM, Ray, reward, or FSDP failure.

Fix:

```text
scripts/skysql_train.sh: add AGENT_LOOP_WORKERS default 8 and pass actor_rollout_ref.rollout.agent.num_workers
scripts/tsubame/skysql_smoke_nodeh1.sh: set AGENT_LOOP_WORKERS=2
```

Remote sync:

```bash
rsync -av scripts/skysql_train.sh tsubame:/work/1/ua04001/projects/selective-agentRL/scripts/
rsync -av scripts/tsubame/skysql_smoke_nodeh1.sh tsubame:/work/1/ua04001/projects/selective-agentRL/scripts/tsubame/
```

Config-only verification included:

```text
actor_rollout_ref.rollout.agent.num_workers=2
actor_rollout_ref.rollout.n=2
data.train_batch_size=2
trainer.total_training_steps=1
```

## Second Smoke Attempt

Submit command:

```bash
ssh tsubame 'cd /work/1/ua04001/projects/selective-agentRL && qsub -g tga-digitaltwin scripts/tsubame/skysql_smoke_nodeh1.sh'
```

Job:

```text
job_id=8034403
job_name=skysql_nh1_sm
host=r20n9
resource=node_h=1
requested_gpus=2 via CUDA_VISIBLE_DEVICES=0,1
qsub_time=2026-06-30 05:51:52 JST
start_time=2026-06-30 05:52:12 JST
end_time=2026-06-30 05:58:55 JST
failed=0
exit_status=0
ru_wallclock=403.038
wallclock=420.420
maxrss=64.251G
maxvmem=75.015T
max_usage_in_bytes=72.899G
```

Key paths:

```text
main_log=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/skysql_smoke_nodeh1.8034403.log
trainer_log=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/skysql_repro/skysql-qwen25-coder-7b-smoke-nodeh1-2h100-tsubame_8034403.trainer.log
overrides=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/skysql_repro/skysql-qwen25-coder-7b-smoke-nodeh1-2h100-tsubame_8034403.overrides.txt
tool_health=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/skysql_repro/skysql-qwen25-coder-7b-smoke-nodeh1-2h100-tsubame_8034403.tool_health.json
tool_probe=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/skysql_repro/skysql-qwen25-coder-7b-smoke-nodeh1-2h100-tsubame_8034403.sql_tool_probe.json
tool_server_log=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/skysql_repro/skysql-qwen25-coder-7b-smoke-nodeh1-2h100-tsubame_8034403.tool_server.log
file_metrics=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/skysql_repro/file_metrics/sqlcoder/skysql-qwen25-coder-7b-smoke-nodeh1-2h100-tsubame_8034403.jsonl
rollout_dump=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/skysql_repro/trajectory_dumps/skysql-qwen25-coder-7b-smoke-nodeh1-2h100-tsubame_8034403/rollout/1.jsonl
```

Smoke parameters:

```text
N_GPUS_PER_NODE=2
N_NODES=1
TRAIN_STEPS=1
TOTAL_EPOCHS=1
TRAIN_BATCH_SIZE=2
VAL_BATCH_SIZE=2
TRAIN_MAX_SAMPLES=2
VAL_MAX_SAMPLES=2
N_SAMPLES=2
PPO_MINI_BATCH_SIZE=4
PPO_MICRO_BATCH_SIZE_PER_GPU=1
LOG_PROB_MICRO_BATCH_SIZE_PER_GPU=1
MAX_PROMPT_LENGTH=1536
MAX_RESPONSE_LENGTH=256
MAX_ACTION_LENGTH=256
MAX_OBS_LENGTH=512
MAX_TURNS=2
VAL_MAX_TURNS=2
GPU_MEMORY_UTILIZATION=0.25
MAX_NUM_SEQS=8
MAX_NUM_BATCHED_TOKENS=2048
ENFORCE_EAGER=True
TOOL_WORKERS=4
TOOL_MAX_CONCURRENT_REQUESTS=16
TOOL_USE_RAY=False
AGENT_LOOP_WORKERS=2
SAVE_FREQ=-1
TEST_FREQ=-1
VAL_BEFORE_TRAIN=False
TRAINER_LOGGERS=['console','file']
WANDB_MODE=offline
```

Key success evidence:

```text
Initializing 2 agent loop workers...
Dispatching 4 prompts to 2 agent loop workers...
training/global_step:1
critic/score/mean:0.0
critic/score/max:1.0
critic/score/min:-1.0
verl_tool/tool_call_success/mean:1.0
verl_tool/valid_traj/mean:1.0
Final validation metrics: None
Training Progress: 100%|...| 1/1
```

Resource notes:

```text
perf/max_memory_allocated_gb=93.9473
perf/max_memory_reserved_gb=104.5742
perf/cpu_memory_used_gb=126.0072
```

Observed nonfatal warnings:

```text
FlashAttention dtype warning
vLLM multiprocessing spawn warning
FlashInfer not available
Hugging Face generation config override warning
FSDP deprecation/state-dict warnings
```

No action taken for these warnings because the scheduled smoke completed `exit_status=0` and they do not currently affect reproduction semantics.

## Next Step

Prepare the formal VT-SQL baseline run plan:

- Keep official/Table 9 hyperparameters by default.
- Enable W&B under `team-sasya` only after the formal wrapper is checked.
- Decide and record topology explicitly. The local official script assumes `n_gpus_per_node=8, n_nodes=1`; TSUBAME may require either same-host `node_h=1`/`node_f=1` or a carefully documented multi-node 8-H100 topology.
- Before submitting a long formal SQL job, run a config-only print and one more scheduled preflight if any topology or logging setting differs from the passed smoke.
