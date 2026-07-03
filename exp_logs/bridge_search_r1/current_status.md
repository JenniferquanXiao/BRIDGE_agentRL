# BRIDGE Search-R1 Current Status

Last updated: 2026-07-03 16:39 JST.

## Current Queue State

```text
8059932 bridge_200 ua04001 qw 07/03/2026 13:23:44 slots=384
8061368 bridge_rag ua04001 qw 07/03/2026 16:38:09 slots=384
8061369 bridge_rl  ua04001 qw 07/03/2026 16:38:09 slots=384
```

RAG-then-RL has not been submitted.

## Main Formal Run

```text
job_id=8059932
script=scripts/tsubame/bridge_search_r1_nodef2_formal200_wandb.sh
resource=node_f=2
target=BRIDGE Search-R1 7B, 200 steps, full validation, GPU FAISS
wandb=team-sasya/bridge_search_r1
run_name=bridge-search-r1-7b-formal200-nodef2-wandb-tsubame_8059932
state=queued
```

Formal run manifest:

```text
exp_logs/bridge_search_r1/formal200_run_manifest.md
```

## Smoke Evidence

Fresh supercomputer smoke:

```text
job_id=8060037
script=scripts/tsubame/bridge_search_r1_nodeh2_preflight1_wandb.sh
resource=node_h=2
result=qacct failed=0 exit_status=0
wandb=https://wandb.ai/team-sasya/bridge_search_r1/runs/ry4zm0z8
evidence=Ray READY 2.0, retriever faiss 1.8.0 gpus 2, /health 200, /retrieve 200, /get_observation 200, Training Progress 100% 1/1, global_step_1 + bilevel_eta checkpoints
```

Full node_f=2 preflight:

```text
job_id=8057776
resource=node_f=2
result=qacct failed=0 exit_status=0
wandb=https://wandb.ai/team-sasya/bridge_search_r1/runs/38t0m2pj
evidence=Ray READY 8.0, retriever faiss 1.8.0 gpus 4, train rollout 512 rows, capped validation, global_step_1 world_size=8 checkpoint, retrieval audit, bilevel_eta checkpoint
```

## Monitoring

Monitor helper:

```text
scripts/monitor_bridge_formal.sh
```

Daemon:

```text
pid=2369147
cmd=bash scripts/monitor_bridge_formal.sh --loop --interval 1800
log=exp_logs/monitoring/bridge_formal_monitor.log
stdout=exp_logs/monitoring/bridge_formal_monitor_daemon.out
```

The daemon only checks `qstat`/`qacct` and file/log presence. It does not load
models, start Ray, or run training on the login node.

Decoupled baseline monitor daemons:

```text
bridge_rag_monitor_pid=4117724
bridge_rag_monitor_log=exp_logs/monitoring/bridge_rag_monitor.log
bridge_rl_monitor_pid=4117755
bridge_rl_monitor_log=exp_logs/monitoring/bridge_rl_monitor.log
```

Latest manual check, 2026-07-03 15:23 JST:

```text
8059932 bridge_200 ua04001 qw 07/03/2026 13:23:44 slots=384
formal_log_missing=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/bridge_search_r1_formal200_nodef2_wandb.8059932.log
checkpoint_root_missing=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/checkpoints/bridge_search_r1/bridge-search-r1-7b-formal200-nodef2-wandb-tsubame_8059932
audit_root_missing=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/bridge_search_r1/trajectory_dumps/bridge-search-r1-7b-formal200-nodef2-wandb-tsubame_8059932/retrieval_audit
validation_root_missing=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/bridge_search_r1/trajectory_dumps/bridge-search-r1-7b-formal200-nodef2-wandb-tsubame_8059932/validation
monitor_daemon_pid=2369147 alive
monitor_log_mtime=2026-07-03 15:17:34 JST
```

Latest queue/blocking check, 2026-07-03 15:38 JST:

```text
8059932 bridge_200 ua04001 qw 07/03/2026 13:23:44 slots=384
formal_log_missing=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/bridge_search_r1_formal200_nodef2_wandb.8059932.log
monitor_daemon_pid=2369147 alive
monitor_log_mtime=2026-07-03 15:17:34 JST
blocking_condition=waiting for TSUBAME node_f=2 scheduling
```

Current execution state:

```text
smoke_verified=yes, job 8060037, qacct failed=0 exit_status=0
formal_submitted=yes, job 8059932
formal_started=no
decoupled_rag_submitted=yes, job 8061368
decoupled_rl_submitted=yes, job 8061369
rag_then_rl_submitted=no
duplicate_formal_submitted=no
next_action=wait for scheduler; when state becomes r, inspect startup gates below
```

## First Gates When `8059932` Starts

Check these in order:

```text
formal log exists:
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/bridge_search_r1_formal200_nodef2_wandb.8059932.log

Ray READY 8.0
training env import block completed
retriever env faiss 1.8.0 gpus >= 1
retriever /health 200
retriever /retrieve 200
tool server /health 200
tool server /get_observation 200
W&B online run appears under team-sasya/bridge_search_r1
initial full validation starts because VAL_BEFORE_TRAIN=True
first train step emits bilevel/* metrics
checkpoint root appears:
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/checkpoints/bridge_search_r1/bridge-search-r1-7b-formal200-nodef2-wandb-tsubame_8059932
```

W&B metric guide:

```text
exp_logs/bridge_search_r1/wandb_metrics_catalog.md
```

## Pre-start Hparam And Metrics Audit

Latest audit, 2026-07-03 15:26 JST:

```text
formal_wrapper=scripts/tsubame/bridge_search_r1_nodef2_formal200_wandb.sh
shared_launcher=scripts/tsubame/bridge_search_r1_gpu1x8_wandb.sh
recipe=verl_tool/bilevel_rag/scripts/train_search_r1_3b_bilevel.sh
remote_py_compile=passed for ray_trainer.py, events.py, fsdp_workers.py
```

Recipe-aligned defaults retained for the formal job:

```text
ROLLOUT_N=16
TRAIN_BATCH_SIZE=512
TOPK=3
ETA_RL_WEIGHT=0.8
Q_TEMPERATURE=0.4
POSTERIOR_TEMPERATURE=0.5
RETRIEVER_RL_CREDIT=posterior_topk
TRAINER_LOGGER=["console","wandb"]
```

Formal-run overrides are intentional and recorded in
`exp_logs/bridge_search_r1/formal200_run_manifest.md`:

```text
TOTAL_TRAINING_STEPS=200
VAL_BEFORE_TRAIN=True
VAL_MAX_SAMPLES=-1
SAVE_FREQ=10
TEST_FREQ=20
RETRIEVAL_AUDIT_FREQ=20
WANDB_ENTITY=team-sasya
WANDB_PROJECT=bridge_search_r1
```

Metrics path checked:

```text
summarize_bilevel_events() -> BilevelRayPPOTrainer._run_bilevel_updates()
-> metrics.update(...) -> Tracking(... logger=["console","wandb"])
-> logger.log(data=metrics, step=global_step)
```

First W&B sanity metrics after startup:

```text
bilevel/num_events
bilevel/event_row_frac
bilevel/eta_update_skipped
bilevel/eta_update_interval
bilevel/theta_likelihood_rows on eta update steps
bilevel/retrieval_audit_events at audit steps
```

## Local Regression Tests

Latest local bilevel test sweep:

```text
.venv/bin/python -m pytest -q verl_tool/bilevel_rag/tests
36 passed in 5.47s
```

This includes the CPU theta-trimming path after the local CPU fallback in
`verl_tool/bilevel_rag/workers/fsdp_workers.py`.

## Resume Plan

Prepared but not submitted:

```text
scripts/tsubame/bridge_search_r1_nodef2_formal200_resume_wandb.sh
```

Submit only if:

```text
8059932 is no longer active in qstat
latest_checkpointed_iteration.txt exists
global_step_N/data.pt exists
global_step_N/actor/ exists
N < 200
```

Resume keeps the same `RUN_NAME` and W&B run identity, uses
`RESUME_MODE=auto`, and sets `VAL_BEFORE_TRAIN=False` to avoid repeating the
initial full validation.

## Baseline Jobs

Decoupled-RAG:

```text
job_id=8061368
state=queued
scripts/tsubame/bridge_search_r1_nodef2_decoupled_rag200_wandb.sh
run_name=bridge-search-r1-7b-decoupled-rag200-nodef2-wandb-tsubame_8061368
log=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/bridge_search_r1_decoupled_rag200_nodef2_wandb.8061368.log
ETA_RL_WEIGHT=0.0
ETA_RL_WEIGHT_VALUES=[0.0]
RETRIEVER_RL_CREDIT=posterior_topk
```

Decoupled-RL:

```text
job_id=8061369
state=queued
scripts/tsubame/bridge_search_r1_nodef2_decoupled_rl200_wandb.sh
run_name=bridge-search-r1-7b-decoupled-rl200-nodef2-wandb-tsubame_8061369
log=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/bridge_search_r1_decoupled_rl200_nodef2_wandb.8061369.log
ETA_RL_WEIGHT=1.0
ETA_RL_WEIGHT_VALUES=[1.0]
RETRIEVER_RL_CREDIT=selected
```

Both reuse the formal wrapper and therefore inherit the paper-aligned
Search-R1 7B training-side settings, full validation, W&B
`team-sasya/bridge_search_r1`, and the same node_f=2 resource target.

RAG-then-RL adaptation note:

```text
exp_logs/bridge_search_r1/rag_then_rl_adaptation_notes.md
```

RAG-then-RL is not wrapped yet because it needs a two-phase entry under one Ray
allocation, which requires a reviewed change to the shared launcher after it is
safe to touch it.

## Source Of Truth Documents

```text
AGENT.md
docs/plans/plans.md
docs/tsubame_runbook.md
exp_logs/bridge_search_r1/stage1_plan_and_preflight.md
exp_logs/bridge_search_r1/formal200_run_manifest.md
exp_logs/bridge_search_r1/wandb_metrics_catalog.md
exp_logs/bridge_search_r1/rag_then_rl_adaptation_notes.md
```
