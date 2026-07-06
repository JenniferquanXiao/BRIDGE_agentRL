# BRIDGE Search-R1 Current Status

Last updated: 2026-07-06 21:40 JST.

## Current Queue State

```text
8075696 bridge_200_r qw  formal segment 2 (resume from 8070039 global_step_30, GPU eta via B-lite leaf actor)
8070039 bridge_200   done formal segment 1: healthy to step 30, deliberately qdel'ed 21:30 JST after the
                          step-30 checkpoint landed (walltime kill 23:06 could not reach the step-35 save;
                          early qdel gained ~1.7h of queue position at zero training loss)
```

## Formal Attempt 2 (active): 8070039 -> resume chain

```text
run_name=bridge-search-r1-7b-formal200-nodef2-wandb-tsubame_8070039 (same W&B run across segments)
wandb=https://wandb.ai/team-sasya/bridge_search_r1/runs/ug4tvmra
segment1=8070039: steps 1-30, checkpoints 5/10/15/20/25/30 (actor world_size=8 + bilevel_eta + data.pt),
  CPU eta (32 threads, eta tax ~12-13 min per update), zero errors, reward 0.126@4 -> 0.414@20
segment2=8075696 (qw): scripts/tsubame/bridge_search_r1_nodef2_formal200_resume_wandb.sh @ commit 377fb12,
  ETA_REMOTE_ACTOR=1 + BILEVEL_ETA_GPU=1 (B-lite leaf actor, rehearsed in 8070467->8070530)
segment2_startup_gates=Resuming ... from global_step_30; Loaded bilevel eta checkpoint (CPU->GPU
  cross-mode); remote eta actor ready on device=cuda; reload POST 200; first formal-scale GPU chunked
  update duration (projected ~95s chunk loop, eta tax ~12min -> ~3-4min); all training workers alive
watchpoint=step-40 full validation (falls in segment 2): NQ gap vs baseline / posterior rank0 / top1 logq
monitor=local workstation, 15-min ssh polls (task buakvgz5u)
```

Step-20 mid-run assessment and eta-side diagnosis are in AGENT.md (2026-07-06
entries). Baseline comparison: BRIDGE 7-set avg 0.3520 vs own Search-R1 7B
baseline 0.3886 at step 20; gap concentrated in NQ and 2Wiki.

Historical: formal attempt 1 (8059932) failed with a head-node OOM; archive in
`exp_logs/bridge_search_r1/incident_20260703_formal_8059932_oom.md`. The
sections below this line predate attempt 2 and are kept as history.

## Main Formal Run

```text
job_id=8059932
script=scripts/tsubame/bridge_search_r1_nodef2_formal200_wandb.sh
resource=node_f=2
target=BRIDGE Search-R1 7B, 200 steps, full validation, GPU FAISS
wandb=team-sasya/bridge_search_r1
run_name=bridge-search-r1-7b-formal200-nodef2-wandb-tsubame_8059932
state=failed_after_step1_ray_memory_oom
qacct=failed=0 exit_status=1 ru_wallclock=12488.235 maxvmem=15.264T maxrss=774.863G
wandb=https://wandb.ai/team-sasya/bridge_search_r1/runs/noykyim7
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
bridge_rag_monitor_pid=4117724 stale/not running as of 2026-07-04 19:24 JST
bridge_rag_monitor_log=exp_logs/monitoring/bridge_rag_monitor.log
bridge_rl_monitor_pid=4117755 stale/not running as of 2026-07-04 19:24 JST
bridge_rl_monitor_log=exp_logs/monitoring/bridge_rl_monitor.log
```

Latest failure/queue check, 2026-07-04 19:24-19:26 JST:

```text
formal qacct:
job_id=8059932
start_time=07/03/2026 16:55:41.349
end_time=07/03/2026 20:23:49.584
failed=0
exit_status=1
ru_wallclock=12488.235
maxvmem=15.264T
maxrss=774.863G

formal log:
retriever faiss 1.8.0 gpus 4
retriever /health and /retrieve 200
tool server /get_observation 200
W&B run=noykyim7
initial full validation metrics logged at step 0
training step 1 metrics logged with bilevel/* metrics
checkpoint_root_missing
retrieval_audit_missing
validation_dump=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/bridge_search_r1/trajectory_dumps/bridge-search-r1-7b-formal200-nodef2-wandb-tsubame_8059932/validation/0.jsonl
failure=ray.exceptions.OutOfMemoryError, Ray killed TaskRunner after node memory reached 717.31GB/755.03GB

queued ablations:
8061368 bridge_rag hqw
8061369 bridge_rl hqw
action=qhold 8061368 8061369
reason=both inherit the same high-memory formal wrapper and would likely repeat the failure before mitigation
```

Follow-up, 2026-07-05 00:4x-00:56 JST:

```text
action=qdel 8061368 8061369 (owner decision; supersedes the earlier hold-until-mitigation note)
queue_state=no jobs from this project remain in qstat
incident_archive=exp_logs/bridge_search_r1/incident_20260703_formal_8059932_oom.md
root_cause_summary=driver-side full FAISS index load + single autograd graph over all 7812
  events' E5 encodes during the first formal-scale eta update (step 2) on the co-located head node
secondary=23.1 min/step measured (200 steps ~= 77h >> 24h walltime); tool_calls mean 114s/traj
  with workers_per_tool=8; PPO old-logq normalization mismatch confirmed material by step-1 metrics
monitoring_policy=all future monitors run on the local workstation via ssh polling; no
  login-node daemons (all three prior daemons died unnoticed)
search_r1_baseline=concluded at global_step_120 (resume 8045291 ran full 24h segment, h_rt kill
  expected); owner decision: reward saturates within ~100 steps, no further resume segments
storage_policy=do not use /gs/fs (group file quota exceeded 5.80M/4.00M); stay on /gs/bs + /work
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
formal_started=yes
formal_finished=yes
formal_success=no
formal_failure=Ray node memory OOM after initial full validation and step 1; no checkpoint
decoupled_rag_submitted=yes, job 8061368, deleted 2026-07-05 before start
decoupled_rl_submitted=yes, job 8061369, deleted 2026-07-05 before start
rag_then_rl_submitted=no
duplicate_formal_submitted=no
next_action=implement mitigations M1-M7 in incident_20260703_formal_8059932_oom.md with unit
  tests, then a 3-step node_f=2 preflight that crosses the step-2 eta update, then resubmit
  formal and ablations with fixed code
```

Fix-verification preflight, submitted 2026-07-05 04:11 JST:

```text
job_id=8067139 bridge_nf2_pre3 (qw at submit)
wrapper=scripts/tsubame/bridge_search_r1_nodef2_preflight1_wandb.sh
profile=preflight-train3-nodef2-wandb, h_rt=2:30:00
steps=3 at formal scale (TRAIN_BATCH_SIZE=512, ROLLOUT_N=16), VAL capped 64
code=M1 chunked eta backward (ETA_UPDATE_CHUNK_SIZE=512) + M3 doc-vector mmap
  (IO_FLAG_MMAP_IFC, remote faiss 1.14.3 verified) + M7 old-logq renormalization,
  synced to TSUBAME with remote bash -n / py_compile passed
acceptance_gates=step-2 perf/cpu_memory_used_gb peak; bilevel/eta_update_num_chunks>1;
  bilevel/old_logq_renorm_offset_mean in ~0.3-0.5; timing_s/bilevel_eta; step wall time;
  verl_tool/session_request_time and tool_call_success=1.0 under BILEVEL_TOOL_WORKERS=32
monitoring=local workstation persistent poll (15 min, ssh qstat + log grep); no login-node daemon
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
state=held_queued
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
state=held_queued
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
They must not be released with `qrls` until the formal memory failure has a
mitigation plan.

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
