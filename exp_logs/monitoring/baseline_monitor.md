# Baseline Monitoring Ledger

Started: 2026-06-30 JST

Scope:

- Search-R1 / VT-Search full formal run: job `8027185`.
- Search-R1 external FAISS retriever service: job `8031457`.
- DeepSearch / VT-DeepSearch formal run: job `8033338`.
- SQL / VT-SQL data and environment prep: job `8033716`.
- SQL / VT-SQL tool probe: job `8034362`.
- SQL / VT-SQL GPU smoke attempts: jobs `8034388`, `8034403`.
- SQL / VT-SQL W&B preflight: jobs `8034469` (deleted invalid logging preflight), `8034470`.
- SQL / VT-SQL formal W&B run: job `8034476`.

Monitoring policy from user:

- If there is no issue, check roughly every 30 minutes.
- If an issue appears, diagnose and fix it only in ways that preserve paper / official reproduction semantics.
- Before changing code or training semantics, re-check the relevant paper, official README / recipe, TSUBAME runbook, and official or mature community guidance.

Local monitor script:

```bash
scripts/monitor_baselines.sh --once
scripts/monitor_baselines.sh --loop --interval 1800
```

Output log:

```text
exp_logs/monitoring/baseline_monitor.log
```

Initial one-shot check:

```text
time=2026-06-30 02:18 JST
script=scripts/monitor_baselines.sh --once
result=all four jobs still queued
Search-R1 formal 8027185=qw
Search-R1 retriever 8031457=qw
DeepSearch formal 8033338=qw
SQL data prep 8033716=qw
logs_created=no
ready_env_created=no
SQL parquet_created=no
immediate_failure_or_hold=no
```

Background monitor:

```bash
setsid bash -c 'cd /data1/sasya/project/selective-agentRL && exec scripts/monitor_baselines.sh --loop --interval 1800' </dev/null >> exp_logs/monitoring/baseline_monitor_daemon.out 2>&1 &
echo $! > exp_logs/monitoring/baseline_monitor.pid
```

Started:

```text
time=2026-06-30 02:21 JST
pid_file=exp_logs/monitoring/baseline_monitor.pid
pid=3989270
state=running
first_background_iteration=complete
next_check_interval_seconds=1800
latest_status_after_start=all four jobs still queued, no logs or output files yet
```

Note: an earlier plain `nohup` background launch exited during its first SSH check; `--loop` itself passed a short foreground stress test, so the monitor was restarted with `setsid` to detach from the shell session.

## 2026-06-30 02:51-02:52 JST

Background monitor iteration:

```text
time=2026-06-30 02:51 JST
pid=3989270
result=complete
Search-R1 formal 8027185=qw
Search-R1 retriever 8031457=qw
DeepSearch formal 8033338=qw
SQL data prep 8033716=qw
logs_created=no
ready_env_created=no
SQL parquet_created=no
qacct_failure_record=no
```

Manual active check:

```text
time=2026-06-30 02:52 JST
result=all monitored jobs still queued; no new logs or output files
background_monitor_state=running, child=sleep 1800
```

## 2026-06-30 03:21-03:23 JST

Background monitor iteration:

```text
time=2026-06-30 03:21 JST
pid=3989270
result=complete
Search-R1 formal 8027185=qw
Search-R1 retriever 8031457=qw
DeepSearch formal 8033338=qw
SQL data prep 8033716=qw
logs_created=no
ready_env_created=no
SQL parquet_created=no
qacct_failure_record=no
```

Manual active check:

```text
time=2026-06-30 03:23 JST
result=all monitored jobs still queued; no new logs or output files
background_monitor_state=running, child=sleep 1800
```

Monitor script update:

```text
time=2026-06-30 03:24 JST
change=added tail-based Alert Scan for traceback, CUDA OOM, OutOfMemory, RuntimeError, fatal, failed, and error patterns in key logs
validation=bash -n passed; scripts/monitor_baselines.sh --once passed
old_background_pid=3989270
new_background_pid=3999251
latest_status_after_restart=all monitored jobs still queued; Alert Scan empty
```

## 2026-06-30 03:25 JST

Manual active check:

```text
time=2026-06-30 03:25 JST
script=scripts/monitor_baselines.sh --once
Search-R1 formal 8027185=qw
Search-R1 retriever 8031457=qw
DeepSearch formal 8033338=qw
SQL data prep 8033716=qw
logs_created=no
ready_env_created=no
SQL parquet_created=no
Alert Scan=empty
action_taken=none; keep official/paper reproduction jobs unchanged
```

## 2026-06-30 03:54-03:56 JST

Background monitor iteration:

```text
time=2026-06-30 03:54 JST
pid=3999251
result=complete
Search-R1 formal 8027185=qw
Search-R1 retriever 8031457=qw
DeepSearch formal 8033338=qw
SQL data prep 8033716=qw
logs_created=no
ready_env_created=no
SQL parquet_created=no
Alert Scan=empty
```

Manual active check:

```text
time=2026-06-30 03:56 JST
script=scripts/monitor_baselines.sh --once
Search-R1 formal 8027185=qw
Search-R1 retriever 8031457=qw
DeepSearch formal 8033338=qw
SQL data prep 8033716=qw
logs_created=no
ready_env_created=no
SQL parquet_created=no
Alert Scan=empty
background_monitor_state=running, child=sleep 1800
action_taken=none; keep official/paper reproduction jobs unchanged
```

## 2026-06-30 04:24-04:27 JST

Background monitor iteration:

```text
time=2026-06-30 04:24 JST
pid=3999251
result=complete
Search-R1 formal 8027185=qw
Search-R1 retriever 8031457=qw
DeepSearch formal 8033338=qw
SQL data prep 8033716=qw
logs_created=no
ready_env_created=no
SQL parquet_created=no
Alert Scan=empty
```

Manual active check:

```text
time=2026-06-30 04:27 JST
script=scripts/monitor_baselines.sh --once
Search-R1 formal 8027185=qw
Search-R1 retriever 8031457=qw
DeepSearch formal 8033338=qw
SQL data prep 8033716=qw
logs_created=no
ready_env_created=no
SQL parquet_created=no
Alert Scan=empty
background_monitor_state=running, child=sleep 1800
action_taken=none; keep official/paper reproduction jobs unchanged
```

## 2026-06-30 04:28 JST

Manual active check:

```text
time=2026-06-30 04:28 JST
script=scripts/monitor_baselines.sh --once
Search-R1 formal 8027185=qw
Search-R1 retriever 8031457=qw
DeepSearch formal 8033338=qw
SQL data prep 8033716=qw
logs_created=no
ready_env_created=no
SQL parquet_created=no
Alert Scan=empty
action_taken=none; keep official/paper reproduction jobs unchanged
```

## 2026-06-30 04:55-04:58 JST

Background monitor iteration:

```text
time=2026-06-30 04:55 JST
pid=3999251
result=complete
Search-R1 formal 8027185=qw
Search-R1 retriever 8031457=qw
DeepSearch formal 8033338=qw
SQL data prep 8033716=qw
logs_created=no
ready_env_created=no
SQL parquet_created=no
Alert Scan=empty
```

Manual active check:

```text
time=2026-06-30 04:58 JST
script=scripts/monitor_baselines.sh --once
Search-R1 formal 8027185=qw
Search-R1 retriever 8031457=qw
DeepSearch formal 8033338=qw
SQL data prep 8033716=qw
logs_created=no
ready_env_created=no
SQL parquet_created=no
Alert Scan=empty
background_monitor_state=running, child=sleep 1800
action_taken=none; keep official/paper reproduction jobs unchanged
```

## 2026-06-30 04:59 JST

Manual active check:

```text
time=2026-06-30 04:59 JST
script=scripts/monitor_baselines.sh --once
Search-R1 formal 8027185=qw
Search-R1 retriever 8031457=qw
DeepSearch formal 8033338=qw
SQL data prep 8033716=qw
logs_created=no
ready_env_created=no
SQL parquet_created=no
Alert Scan=empty
action_taken=none; keep official/paper reproduction jobs unchanged
```

## 2026-06-30 05:30-05:36 JST

Manual active check:

```text
time=2026-06-30 05:30 JST
script=scripts/monitor_baselines.sh --once
Search-R1 formal 8027185=qw
Search-R1 retriever 8031457=qw
DeepSearch formal 8033338=qw
SQL data prep 8033716=completed
SQL data prep qacct.failed=0
SQL data prep qacct.exit_status=0
SQL parquet_created=yes
SQL row_counts=train 653; test 5258; spider_dev 1034; spider_dk 535; spider_test 2147; spider_syn 1034; spider_realistic 508
SQL first_gold_score=1.0 for train and all split files
known_nonfatal=official data script attempted push_to_hub after writing parquet and hit HF 401; wrapper verified parquet and exited 0
```

SQL tool probe:

```text
submit_time=2026-06-30 05:31 JST
job_id=8034362
job_name=skysql_tool
resource=cpu_4=1
status_at_2026-06-30_05:32_JST=running on r13n5
final_status_at_2026-06-30_05:34_JST=completed
qacct.failed=0
qacct.exit_status=0
health.status=healthy
response.valids=[true]
response.dones=[false]
main_log=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/skysql_tool_probe.8034362.log
health_json=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/skysql_repro/tool_probe/health.8034362.json
response_json=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/skysql_repro/tool_probe/response.8034362.json
```

Monitor script update:

```text
time=2026-06-30 05:32-05:36 JST
change=added SQL tool probe job 8034362 and logs to monitor; added long-line truncation; marked SQL data push_to_hub traceback as known nonfatal after verified exit 0/parquet/model path
validation=bash -n passed; scripts/monitor_baselines.sh --once passed
old_background_pid=3999251
new_background_pid=4049738
background_monitor_state=running, child=sleep 1800
```

## 2026-06-30 05:40-06:03 JST

SQL scheduled GPU smoke attempt 1:

```text
job_id=8034388
job_name=skysql_nh1_sm
resource=node_h=1
requested_gpus=2 via CUDA_VISIBLE_DEVICES=0,1
host=r20n6
qsub_time=2026-06-30 05:40:14 JST
start_time=2026-06-30 05:40:37 JST
end_time=2026-06-30 05:46:55 JST
failed=0
exit_status=1
main_log=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/skysql_smoke_nodeh1.8034388.log
trainer_log=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/skysql_repro/skysql-qwen25-coder-7b-smoke-nodeh1-2h100-tsubame_8034388.trainer.log
failure=AssertionError: only support equal chunk. Got size of DataProto 4 and chunk 8.
diagnosis=smoke produced 4 rollout prompts but default agent loop workers was 8
```

Smoke-only fix:

```text
grounding=verl_tool rollout config plus existing Search-R1/DeepSearch launchers that already expose actor_rollout_ref.rollout.agent.num_workers
scripts/skysql_train.sh=added AGENT_LOOP_WORKERS default 8 and passes actor_rollout_ref.rollout.agent.num_workers
scripts/tsubame/skysql_smoke_nodeh1.sh=sets AGENT_LOOP_WORKERS=2
formal_semantics=unchanged; default remains 8 for official-sized runs
remote_sync=rsync to /work/1/ua04001/projects/selective-agentRL
```

SQL scheduled GPU smoke attempt 2:

```text
job_id=8034403
job_name=skysql_nh1_sm
resource=node_h=1
requested_gpus=2 via CUDA_VISIBLE_DEVICES=0,1
host=r20n9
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
trainer_log=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/skysql_repro/skysql-qwen25-coder-7b-smoke-nodeh1-2h100-tsubame_8034403.trainer.log
file_metrics=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/skysql_repro/file_metrics/sqlcoder/skysql-qwen25-coder-7b-smoke-nodeh1-2h100-tsubame_8034403.jsonl
rollout_dump=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/skysql_repro/trajectory_dumps/skysql-qwen25-coder-7b-smoke-nodeh1-2h100-tsubame_8034403/rollout/1.jsonl
```

Success evidence:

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

Monitor script update:

```text
time=2026-06-30 06:03 JST
change=added SQL smoke jobs/logs to monitored scope; marked SQL smoke 8034388 chunking failure as known fixed after 8034403 exit 0
validation=bash -n passed
old_background_pid=4049738
new_background_pid=4053420
background_monitor_state=running, child=sleep 1800
current_queue=Search-R1 formal 8027185 qw; Search-R1 retriever 8031457 qw; DeepSearch formal 8033338 qw
action_taken=continue 30-minute monitoring; do not submit formal SQL until formal wrapper/topology is recorded
```

## 2026-06-30 06:07-06:08 JST

SQL W&B preflight:

```text
script=scripts/tsubame/skysql_preflight_nodeh1_wandb.sh
based_on=passed SQL node_h=1 smoke script, with only W&B/logging identity changed
submit_command=ssh tsubame 'cd /work/1/ua04001/projects/selective-agentRL && qsub -g tga-digitaltwin scripts/tsubame/skysql_preflight_nodeh1_wandb.sh'
job_id=8034469
job_name=skysql_wb_pf
resource=node_h=1
qsub_time=2026-06-30 06:07:57 JST
start_time=2026-06-30 06:07:59 JST
host=r23n4
state_at_2026-06-30_06:08_JST=running
WANDB_MODE=online
WANDB_ENTITY=team-sasya
WANDB_PROJECT=sqlcoder
TRAINER_LOGGERS=['console','file','wandb']
main_log=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/skysql_preflight_nodeh1_wandb.8034469.log
```

Correction:

```text
time=2026-06-30 06:10 JST
job_id=8034469
action=qdel before completion
reason=the inner smoke script overwrote TRAINER_LOGGERS to ['console','file'], so this job would not validate W&B online logging
fix=scripts/tsubame/skysql_smoke_nodeh1.sh changed to TRAINER_LOGGERS="${TRAINER_LOGGERS:-['console','file']}"
formal_semantics_affected=no
```

Monitor script update:

```text
time=2026-06-30 06:08 JST
change=added SQL W&B preflight job 8034469 and expected logs to monitored scope
```

SQL W&B preflight resubmit:

```text
time=2026-06-30 06:10 JST
job_id=8034470
job_name=skysql_wb_pf
resource=node_h=1
qsub_time=2026-06-30 06:10:26 JST
start_time=2026-06-30 06:10:28 JST
host=r23n4
state_at_2026-06-30_06:10_JST=running
main_log=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/skysql_preflight_nodeh1_wandb.8034470.log
```

Monitor script update:

```text
time=2026-06-30 06:10 JST
change=added SQL W&B preflight rerun job 8034470 and expected logs to monitored scope; kept 8034469 as known deleted preflight
```

## 2026-06-30 06:15-06:21 JST

SQL W&B preflight result:

```text
job_id=8034470
job_name=skysql_wb_pf
host=r23n4
resource=node_h=1
qsub_time=2026-06-30 06:10:26 JST
start_time=2026-06-30 06:10:44 JST
end_time=2026-06-30 06:15:58 JST
failed=0
exit_status=0
wandb_run=https://wandb.ai/team-sasya/sqlcoder/runs/0834ksqn
training/global_step=1
tool_call_success_mean=1.0
valid_traj_mean=1.0
file_metrics=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/skysql_repro/file_metrics/sqlcoder/skysql-qwen25-coder-7b-preflight-nodeh1-2h100-wandb-tsubame_8034470.jsonl
rollout_dump=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/skysql_repro/trajectory_dumps/skysql-qwen25-coder-7b-preflight-nodeh1-2h100-wandb-tsubame_8034470/rollout/1.jsonl
```

Known nonfatal alert:

```text
pattern=BrokenPipeError in W&B atexit callback
classification=nonfatal shutdown artifact
reason=W&B synced 5 files and qacct exit_status=0; same behavior already accepted for DeepSearch W&B preflight
```

Monitor script update:

```text
time=2026-06-30 06:21 JST
change=marked SQL preflight 8034470 W&B atexit BrokenPipeError as known nonfatal when W&B sync is present
```

## 2026-06-30 06:26 JST

SQL formal node_f=2 W&B run submitted:

```text
script=scripts/tsubame/skysql_repro_nodef2_wandb.sh
job_id=8034476
job_name=sql7b_n5
resource=node_f=2
slots=384
qsub_time=2026-06-30 06:26:22 JST
initial_state=qw
main_log=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/skysql_repro_nodef2_wandb.8034476.log
expected_run_name=skysql-qwen25-coder-7b-official-nodef2-8h100-wandb-tsubame_8034476
```

Monitor script update:

```text
time=2026-06-30 06:26 JST
change=added SQL formal job 8034476 and expected logs to monitored scope
old_background_pid=4056107
new_background_pid=4057378
background_monitor_state=running, child=sleep 1800
latest_manual_queue_check=Search-R1 formal 8027185 qw; Search-R1 retriever 8031457 qw; DeepSearch formal 8033338 qw; SQL formal 8034476 qw
next_expected_check=2026-06-30 06:58 JST
```

## 2026-06-30 06:29 JST

Manual active check:

```text
time=2026-06-30 06:29 JST
remote_time=2026-06-30 06:29 JST
Search-R1 formal 8027185=qw
Search-R1 retriever 8031457=qw
DeepSearch formal 8033338=qw
SQL formal 8034476=qw
background_monitor_pid=4057378
background_monitor_state=running, child=sleep 1800
new_logs_for_formal_jobs=no
new_real_alerts=no
action_taken=none; continue 30-minute monitoring
```

## 2026-06-30 06:30 JST

Manual active check:

```text
time=2026-06-30 06:30 JST
remote_time=2026-06-30 06:30 JST
Search-R1 formal 8027185=qw
Search-R1 retriever 8031457=qw
DeepSearch formal 8033338=qw
SQL formal 8034476=qw
background_monitor_pid=4057378
background_monitor_state=running, child=sleep 1800
new_logs_for_formal_jobs=no
new_real_alerts=no
action_taken=none; continue 30-minute monitoring
```

## 2026-06-30 06:32 JST

Manual active check:

```text
time=2026-06-30 06:32 JST
remote_time=2026-06-30 06:32 JST
Search-R1 formal 8027185=qw
Search-R1 retriever 8031457=qw
DeepSearch formal 8033338=qw
SQL formal 8034476=qw
background_monitor_pid=4057378
background_monitor_state=running
new_logs_for_formal_jobs=no
new_real_alerts=no
action_taken=none; continue 30-minute monitoring
```

## 2026-06-30 06:34 JST

Manual light check:

```text
time=2026-06-30 06:34 JST
remote_time=2026-06-30 06:34 JST
Search-R1 formal 8027185=qw
Search-R1 retriever 8031457=qw
DeepSearch formal 8033338=qw
SQL formal 8034476=qw
formal_job_logs_present=no
new_real_alerts=no
action_taken=none; queued jobs have not started yet, continue 30-minute monitoring
```

## 2026-06-30 06:35 JST

Manual light check:

```text
time=2026-06-30 06:35 JST
remote_time=2026-06-30 06:35 JST
Search-R1 formal 8027185=qw
Search-R1 retriever 8031457=qw
DeepSearch formal 8033338=qw
SQL formal 8034476=qw
formal_job_logs_present=no
background_monitor_pid=4057378
background_monitor_state=running, child=sleep 1800
new_real_alerts=no
action_taken=none; queued jobs have not started yet, continue 30-minute monitoring
```

## 2026-06-30 06:58 JST

Scheduled background monitor check:

```text
time=2026-06-30 06:58 JST
remote_time=2026-06-30 06:58 JST
Search-R1 formal 8027185=qw
Search-R1 retriever 8031457=qw
DeepSearch formal 8033338=qw
SQL formal 8034476=qw
background_monitor_pid=4057378
background_monitor_state=running, child=sleep 1800 restarted after check
formal_job_logs_present=no
new_real_alerts=no
known_ignored_items=SQL data push_to_hub traceback after verified outputs; SQL 8034388 fixed smoke failure; SQL 8034470 W&B atexit BrokenPipeError after successful sync and exit 0
action_taken=none; continue 30-minute monitoring
```

## 2026-06-30 07:28 JST

Scheduled background monitor check:

```text
time=2026-06-30 07:28 JST
remote_time=2026-06-30 07:28 JST
Search-R1 formal 8027185=qw
Search-R1 retriever 8031457=qw
DeepSearch formal 8033338=qw
SQL formal 8034476=qw
background_monitor_pid=4057378
background_monitor_state=running, child=sleep 1800 restarted after check
formal_job_logs_present=no
new_real_alerts=no
known_ignored_items=SQL data push_to_hub traceback after verified outputs; SQL 8034388 fixed smoke failure; SQL 8034470 W&B atexit BrokenPipeError after successful sync and exit 0
action_taken=none; continue 30-minute monitoring
```

## 2026-06-30 07:59 JST

Scheduled background monitor check:

```text
time=2026-06-30 07:59 JST
remote_time=2026-06-30 07:59 JST
Search-R1 formal 8027185=qw
Search-R1 retriever 8031457=qw
DeepSearch formal 8033338=qw
SQL formal 8034476=qw
background_monitor_pid=4057378
background_monitor_state=running, child=sleep 1800 restarted after check
formal_job_logs_present=no
new_real_alerts=no
known_ignored_items=SQL data push_to_hub traceback after verified outputs; SQL 8034388 fixed smoke failure; SQL 8034470 W&B atexit BrokenPipeError after successful sync and exit 0
action_taken=none; continue 30-minute monitoring
```

## 2026-06-30 08:29 JST

Scheduled background monitor check:

```text
time=2026-06-30 08:29 JST
remote_time=2026-06-30 08:29 JST
Search-R1 formal 8027185=qw
Search-R1 retriever 8031457=qw
DeepSearch formal 8033338=qw
SQL formal 8034476=qw
background_monitor_pid=4057378
background_monitor_state=running, child=sleep 1800 restarted after check
formal_job_logs_present=no
new_real_alerts=no
known_ignored_items=SQL data push_to_hub traceback after verified outputs; SQL 8034388 fixed smoke failure; SQL 8034470 W&B atexit BrokenPipeError after successful sync and exit 0
action_taken=none; continue 30-minute monitoring
```

## 2026-06-30 08:59 JST

Scheduled background monitor check:

```text
time=2026-06-30 08:59 JST
remote_time=2026-06-30 08:59 JST
Search-R1 formal 8027185=qw
Search-R1 retriever 8031457=qw
DeepSearch formal 8033338=qw
SQL formal 8034476=qw
background_monitor_pid=4057378
background_monitor_state=running, child=sleep 1800 restarted after check
formal_job_logs_present=no
new_real_alerts=no
known_ignored_items=SQL data push_to_hub traceback after verified outputs; SQL 8034388 fixed smoke failure; SQL 8034470 W&B atexit BrokenPipeError after successful sync and exit 0
action_taken=none; continue 30-minute monitoring
```

## 2026-06-30 09:30 JST

Scheduled background monitor check:

```text
time=2026-06-30 09:30 JST
remote_time=2026-06-30 09:30 JST
Search-R1 formal 8027185=qw
Search-R1 retriever 8031457=qw
DeepSearch formal 8033338=qw
SQL formal 8034476=qw
background_monitor_pid=4057378
background_monitor_state=running, child=sleep 1800 restarted after check
formal_job_logs_present=no
new_real_alerts=no
known_ignored_items=SQL data push_to_hub traceback after verified outputs; SQL 8034388 fixed smoke failure; SQL 8034470 W&B atexit BrokenPipeError after successful sync and exit 0
action_taken=none; continue 30-minute monitoring
```

## 2026-06-30 10:00 JST

Scheduled background monitor check:

```text
time=2026-06-30 10:00 JST
remote_time=2026-06-30 10:01 JST
Search-R1 formal 8027185=qw
Search-R1 retriever 8031457=qw
DeepSearch formal 8033338=qw
SQL formal 8034476=qw
background_monitor_pid=4057378
background_monitor_state=running, child=sleep 1800 restarted after check
formal_job_logs_present=no
new_real_alerts=no
known_ignored_items=SQL data push_to_hub traceback after verified outputs; SQL 8034388 fixed smoke failure; SQL 8034470 W&B atexit BrokenPipeError after successful sync and exit 0
action_taken=none; continue 30-minute monitoring
```

## 2026-06-30 10:31 JST

Scheduled background monitor check:

```text
time=2026-06-30 10:31 JST
remote_time=2026-06-30 10:31 JST
Search-R1 formal 8027185=qw
Search-R1 retriever 8031457=qw
DeepSearch formal 8033338=qw
SQL formal 8034476=qw
background_monitor_pid=4057378
background_monitor_state=running, child=sleep 1800 restarted after check
formal_job_logs_present=no
new_real_alerts=no
known_ignored_items=SQL data push_to_hub traceback after verified outputs; SQL 8034388 fixed smoke failure; SQL 8034470 W&B atexit BrokenPipeError after successful sync and exit 0
action_taken=none; continue 30-minute monitoring
```

## 2026-06-30 11:02 JST

Scheduled background monitor check:

```text
time=2026-06-30 11:02 JST
remote_time=2026-06-30 11:02 JST
Search-R1 formal 8027185=qw
Search-R1 retriever 8031457=qw
DeepSearch formal 8033338=qw
SQL formal 8034476=qw
background_monitor_pid=4057378
background_monitor_state=running, child=sleep 1800 restarted after check
formal_job_logs_present=no
new_real_alerts=no
known_ignored_items=SQL data push_to_hub traceback after verified outputs; SQL 8034388 fixed smoke failure; SQL 8034470 W&B atexit BrokenPipeError after successful sync and exit 0
action_taken=none; continue 30-minute monitoring
```

## 2026-06-30 11:32 JST

Scheduled background monitor check plus startup triage:

```text
time=2026-06-30 11:32 JST
remote_time=2026-06-30 11:32 JST
Search-R1 formal 8027185=r, started 2026-06-30 11:30:49 JST on all.q@r14n4 with exec hosts r14n4/r14n5
Search-R1 retriever 8031457=qw
DeepSearch formal 8033338=qw
SQL formal 8034476=qw
background_monitor_pid=4057378
background_monitor_state=running, child=sleep 1800 restarted after check
formal_job_logs_present=yes, Search-R1 8027185 only
new_real_alerts=no after manual triage
known_nonfatal_search_r1_startup_items=Ray FutureWarning about future accelerator env var behavior; t4-user-info command not found but guarded by "|| true"; unauthenticated HF Hub warning during retriever model load
Search-R1 startup evidence=Ray reported READY 8.0 GPUs at 11:33:41; retriever_8h loaded 199/199 weights; retriever_probe_8h returned 3 results; tool server healthy at 10.28.10.142:30124; tool backend search_retrieval active; tool_probe written; trainer log created
Search-R1 trainer evidence=validate_config passed; dataset len train=169615 val=51713; train dataloader=331 val dataloader=26; total_training_steps=1005; trainer.logger=['console','file','wandb']; n_gpus_per_node=4; nnodes=2
action_taken=classified startup warnings as nonfatal; switched Search-R1 to startup-phase short-interval monitoring until W&B/training progress or a real error appears
```

## 2026-06-30 11:45 JST

Search-R1 startup-phase manual check:

```text
time=2026-06-30 11:45 JST
Search-R1 formal 8027185=r, wallclock about 14m, still on r14n4/r14n5
other baseline jobs=Search-R1 retriever 8031457 qw; DeepSearch 8033338 qw; SQL 8034476 qw
retriever_status=healthy; retriever probe and run-local retriever probe both returned results
tool_server_status=healthy; search_retrieval and finish tools active; tool_probe written; backend stats show only readiness request so far
trainer_status=initializing; trainer log exists and grew to 76K; actor FSDP workers loaded Qwen2.5-7B checkpoint shards; vLLM HTTP server started initializing at 11:45
wandb_status=not observed yet
training_progress_status=not observed yet
new_real_alerts=no
known_nonfatal_items=Ray FutureWarning; t4-user-info missing but guarded; HF Hub unauthenticated warning; FSDP/Torch profiler deprecation warnings; vLLM LoRA development warning
action_taken=none; continue short-interval startup monitoring until W&B/training progress or a real error appears
```

## 2026-06-30 11:52 JST

Search-R1 startup-phase manual check:

```text
time=2026-06-30 11:52 JST
Search-R1 formal 8027185=r, wallclock about 21m
other baseline jobs=Search-R1 retriever 8031457 qw; DeepSearch 8033338 qw; SQL 8034476 qw
trainer_status=validation/rollout active; trainer log grew to 265K; RewardManagerWorker and AgentLoopWorker logs show retrieval-augmented trajectories; validation generation has started
tool_server_status=active under load; backend total_requests=9457, finished_requests=9201, active_requests=256 at 11:52:05
retriever_status=active through tool server; retrieval documents are being returned in trainer logs
wandb_status=not observed yet
training_progress_status=no training step yet; still in val_before_train/rollout path
new_real_alerts=no
known_nonfatal_items=deprecation/runtime warnings only; no traceback, OOM, killed, connection refused, or fatal error in current 8027185 logs
action_taken=none; continue short-interval monitoring until validation finishes and W&B/training progress appears
```

## 2026-06-30 11:58 JST

Search-R1 startup-phase manual check:

```text
time=2026-06-30 11:58 JST
Search-R1 formal 8027185=r, wallclock about 27m
other baseline jobs=Search-R1 retriever 8031457 qw; DeepSearch 8033338 qw; SQL 8034476 qw
trainer_status=validation/rollout still active; trainer log grew to 565K; AgentLoopWorker progress lines show workers continuing batches; RewardManagerWorker is scoring generated answers
tool_server_status=active under load; backend total_requests=19963, finished_requests=19707, active_requests=256 at 11:58:05
wandb_status=not observed yet
training_progress_status=no training step yet; still in val_before_train path
new_real_alerts=no
known_nonfatal_items=runtime/deprecation warnings only; no current fatal error in 8027185 logs
action_taken=none; continue monitoring; full validation may be long because val_before_train=True and val_max_samples=-1 in the formal run
```

## 2026-06-30 12:02 JST

Scheduled background monitor check plus Search-R1 manual triage:

```text
time=2026-06-30 12:02 JST
remote_time=2026-06-30 12:03 JST
Search-R1 formal 8027185=r, still running on r14n4/r14n5
Search-R1 external retriever 8031457=r, started 2026-06-30 11:58:30 JST on r12n6, still pending/loading
DeepSearch formal 8033338=qw
SQL formal 8034476=qw
background_monitor_pid=4057378
background_monitor_state=running, child=sleep 1800 restarted after check
Search-R1 formal status=healthy; validation/rollout active; W&B online run observed at https://wandb.ai/team-sasya/search_r1_baseline/runs/1huoj1tx
Search-R1 formal tool_server=active; ReadError count in router log is 1 and not increasing; backend total_requests=36165 and finished_requests=35909 at 12:06:05
Search-R1 formal training_progress=no training update step yet; still in val_before_train validation path
Search-R1 external retriever status=started but pending; env file records RETRIEVER_URL=http://10.28.10.123:8001/retrieve and STATUS=pending; faiss 1.8.0 and torch cuda devices=2 confirmed; service log empty as of 12:04
new_real_alerts=no after manual triage
known_nonfatal_items=Search-R1 runtime/deprecation warnings; one transient tool router ReadError with successful continued request completion; SQL historical known nonfatal/fixed items
action_taken=none; keep Search-R1 formal on short-interval monitoring during full validation; keep external retriever 8031457 on short-interval startup monitoring until ready or real error
```

## 2026-06-30 12:12 JST

Search-R1 short-interval manual check:

```text
time=2026-06-30 12:12 JST
Search-R1 formal 8027185=r, wallclock about 41m
Search-R1 external retriever 8031457=r, wallclock about 14m
DeepSearch formal 8033338=qw
SQL formal 8034476=qw
Search-R1 formal status=healthy; W&B run remains https://wandb.ai/team-sasya/search_r1_baseline/runs/1huoj1tx; validation/rollout still active
Search-R1 formal tool_server=active under sustained load; backend total_requests=49921, finished_requests=49665, active_requests=256 at 12:12:36
Search-R1 formal training_progress=no optimizer/training step yet; still in val_before_train validation path
Search-R1 external retriever status=ready; ready env written with RETRIEVER_URL=http://10.28.10.123:8001/retrieve; service loaded 199/199 weights; probe JSON returned 3 results
new_real_alerts=no
known_nonfatal_items=HF Hub unauthenticated warning; runtime/deprecation warnings; false-positive alert words inside retrieved passages such as "killed" are not runtime errors
action_taken=none; Search-R1 formal is healthy enough to move from startup triage toward normal monitoring while validation continues; keep watching external retriever as running service
```

## 2026-06-30 12:15 JST

Manual remote check after goal re-registration:

```text
time=2026-06-30 12:14:51 JST
Search-R1 formal 8027185=r, wallclock about 43m
Search-R1 external retriever 8031457=r, wallclock about 16m
DeepSearch formal 8033338=qw
SQL formal 8034476=qw
Search-R1 formal trainer_log_size=1.5M
Search-R1 formal status=healthy; W&B run remains https://wandb.ai/team-sasya/search_r1_baseline/runs/1huoj1tx; validation/rollout still active
Search-R1 formal qstat memory=maxvmem 21.318T, rss about 259G, cgroups failcnt=0
Search-R1 formal tool_server=active; backend total_requests=54199, finished_requests=53943, active_requests=256 at 12:14:36
Search-R1 formal training_progress=no optimizer/training step yet; still in val_before_train validation path
Search-R1 external retriever status=ready; ready env records RETRIEVER_URL=http://10.28.10.123:8001/retrieve; service loaded 199/199 weights
new_real_alerts=no
known_nonfatal_items=HF Hub unauthenticated warning; runtime/deprecation warnings; false-positive alert words inside retrieved passages such as "killed" are not runtime errors
action_taken=none; continue normal 30-minute monitoring, with one shorter Search-R1 startup follow-up if validation does not visibly progress
```

## 2026-06-30 12:25 JST

Search-R1 startup follow-up:

```text
time=2026-06-30 12:25:35 JST
Search-R1 formal 8027185=r, wallclock about 54m
Search-R1 external retriever 8031457=r, wallclock about 27m
DeepSearch formal 8033338=qw
SQL formal 8034476=qw
Search-R1 formal trainer_log_size=2.0M
Search-R1 formal status=healthy; validation/rollout still active; latest test_gen_batch meta remains validate=True, global_steps=0
Search-R1 formal qstat memory=maxvmem 21.322T, rss about 261G, cgroups failcnt=0
Search-R1 formal tool_server=active; backend total_requests=78757, finished_requests=78501, active_requests=256 at 12:25:36
Search-R1 formal training_progress=no optimizer/training step yet; still in val_before_train validation path
Search-R1 external retriever status=running and ready from prior check
new_real_alerts=no
known_nonfatal_items=alert scan only matched retrieved document text containing words such as "killed"; no traceback/OOM/fatal/runtime error in current formal log tails
action_taken=none; Search-R1 startup appears stable under sustained retrieval load; return to scheduled 30-minute monitoring unless a new alert appears
```

## 2026-06-30 12:35 JST

Scheduled monitor follow-up plus manual triage:

```text
time=2026-06-30 12:35:06 JST
Search-R1 formal 8027185=r, wallclock about 64m
Search-R1 external retriever 8031457=r, wallclock about 37m
DeepSearch formal 8033338=qw
SQL formal 8034476=qw
background_monitor_pid=4057378
background_monitor_state=running, child=sleep 1800 restarted after scheduled check
Search-R1 formal trainer_log_size=2.5M
Search-R1 formal status=healthy; validation/rollout still active; latest test_gen_batch meta remains validate=True, global_steps=0
Search-R1 formal tool_server=active; backend total_requests=98833, finished_requests=98577, active_requests=256 at 12:35:06
Search-R1 formal training_progress=no optimizer/training step yet; still in val_before_train validation path
Search-R1 external retriever status=running and ready from prior check
new_real_alerts=no after manual triage
known_nonfatal_items=scheduled alert scan matched retrieved document body text containing words such as "killed" or "Fatal"; no traceback/OOM/runtime/fatal framework error in trainer/tool/retriever tails
action_taken=none; keep 30-minute monitoring cadence while DeepSearch/SQL remain queued and Search-R1 validation continues
```

## 2026-06-30 12:40 JST

Monitor robustness adjustment:

```text
time=2026-06-30 12:40 JST
change=scripts/monitor_baselines.sh alert scan now filters retrieved-passage lines matching "<information>Doc", "Doc N(Title:", or "</information>" before broad error-keyword matching
reason=Search-R1 trainer logs print retrieved document bodies inline; those bodies contain words such as "killed" or "Fatal" that are not runtime alerts
reproduction_semantics=no training/model/framework code, hyperparams, data, queue jobs, or official reproduction commands changed
validation=bash -n scripts/monitor_baselines.sh passed; bash -x scripts/monitor_baselines.sh --once exited 0
validation_result=Search-R1 false-positive possible alert disappeared; known SQL historical nonfatal items still classified as known
background_monitor=old PID 4057378 replaced after script update; first wrapper attempt PID 4124558 did not survive session cleanup, then relaunched with setsid
current_background_monitor=wrapper PID 4124867 in exp_logs/monitoring/baseline_monitor.pid, reparented to PID 1, child sleep 1800
next_auto_check=about 2026-06-30 13:10 JST, then every 30 minutes
action_taken=monitoring infrastructure only; no experiment intervention needed
```

## 2026-06-30 12:42 JST

Manual follow-up after monitor restart:

```text
time=2026-06-30 12:42:49 JST
Search-R1 formal 8027185=r, wallclock about 71m
Search-R1 external retriever 8031457=r, wallclock about 43m
DeepSearch formal 8033338=qw
SQL formal 8034476=qw
background_monitor=wrapper PID 4124867 alive with child sleep 1800
Search-R1 formal trainer_log_size=2.9M
Search-R1 formal status=running; validation/rollout still active; latest test_gen_batch meta remains validate=True, global_steps=0
Search-R1 formal qstat memory=maxvmem 21.322T, rss about 266G, cgroups failcnt=0
Search-R1 formal tool_server=active; backend total_requests=113010, finished_requests=112948, active_requests=62 at 12:42:06
Search-R1 formal router_read_errors=20 total; attempt2_count=1; attempt3_or_persistent_count=0
Search-R1 formal retry_semantics=local verl_tool/servers/serve.py retries ReadError up to 3 times and only returns 502 when attempt==3 persists; no persistent retry failure observed
Search-R1 formal training_progress=no optimizer/training step yet; still in val_before_train validation path
new_real_alerts=no; however ReadError count increased and should be watched at short interval
action_taken=no experiment intervention; keep reproduction parameters untouched and recheck ReadError/backend/trainer progress shortly before returning to 30-minute cadence
```

## 2026-06-30 12:49 JST

Short-interval ReadError follow-up:

```text
time=2026-06-30 12:49:05 JST
Search-R1 formal 8027185=r, wallclock about 78m
Search-R1 external retriever 8031457=r
DeepSearch formal 8033338=qw
SQL formal 8034476=qw
Search-R1 formal trainer_log_size=3353684 bytes, modified 12:49:01 JST
Search-R1 formal backend_log_size=47232 bytes, modified 12:48:36 JST
Search-R1 formal qstat memory=maxvmem 21.329T, rss about 268G, cgroups failcnt=0
Search-R1 formal tool_server=active; backend total_requests=125162, finished_requests=125125, active_requests=37 at 12:48:36
Search-R1 formal router_read_errors=20 total, unchanged from 12:42 check; attempt2_count=1; attempt3_count=0; persist_count=0; upstream_502_count=0
Search-R1 formal training_progress=no optimizer/training step yet; still in val_before_train validation path
new_real_alerts=no
classification=ReadError burst is currently nonfatal retry-layer noise because it stopped increasing, backend requests continue completing, and there is no persistent retry failure or trainer/runtime error
action_taken=none; return to 30-minute monitoring cadence while keeping ReadError counts in the scheduled checks
```

## 2026-06-30 13:16 JST

Scheduled monitor and Search-R1 validation transition check:

```text
time=2026-06-30 13:15:50 JST
Search-R1 formal 8027185=r, wallclock about 105m
Search-R1 external retriever 8031457=r, wallclock about 77m
DeepSearch formal 8033338=qw
SQL formal 8034476=qw
background_monitor=PID 4124867 alive; scheduled 13:10 monitor completed at 13:11:18 and returned to sleep
monitor_script_change=scripts/monitor_baselines.sh alert regex tightened so bare "oom" only matches as an independent token; prevents false positive on strings like "Britain in Bloom" while preserving explicit OOM/RuntimeError/Traceback patterns
monitor_script_validation=bash -n passed; bash scripts/monitor_baselines.sh --once exited 0 at 13:13 with no Search-R1 possible alert
Search-R1 formal qstat memory=maxvmem 21.332T, rss about 277G, cgroups failcnt=0
Search-R1 formal validation_dump=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/search_r1_baseline/trajectory_dumps/search-r1-7b-full1005-8h100-wandb-tsubame_8027185/validation/0.jsonl
Search-R1 formal validation_dump_size=468M, mtime 13:03 JST
Search-R1 formal trainer_log_size=4804776 bytes, mtime 13:13:31 JST
Search-R1 formal validation_workers=8 agent workers reached 1024/1024 tasks
Search-R1 formal tool_server=idle after validation; backend total_requests=171116, finished_requests=171116, active_requests=0 at 13:15:36
Search-R1 formal router_read_errors=22 total; persist_count=0
Search-R1 formal training_progress=no optimizer/training step yet; likely between val_before_train rollout completion and validation summary/training transition
new_real_alerts=no
action_taken=none; keep reproduction semantics untouched; recheck in about 5 minutes to ensure transition into training is not stuck
```

## 2026-06-30 13:21 JST

Search-R1 post-validation short follow-up:

```text
time=2026-06-30 13:21:35 JST
Search-R1 formal 8027185=r, wallclock about 110m
Search-R1 external retriever 8031457=r
DeepSearch formal 8033338=qw
SQL formal 8034476=qw
Search-R1 formal qstat memory=maxvmem 26.270T, rss about 435G, cgroups failcnt=0
Search-R1 formal trainer_log_size=5010428 bytes, mtime 13:21:36 JST, increased from 4804776 bytes at 13:15
Search-R1 formal trainer_status=still producing validation/reward output; not stuck at 13:13
Search-R1 formal training_progress=no optimizer/training step yet; still before first training step
Search-R1 formal validation_dump=validation/0.jsonl remains present
new_real_alerts=no
watch_items=memory increased during validation aggregation/scoring but cgroup failcnt remains 0; continue monitoring until first training step or clear error
action_taken=none; keep reproduction semantics untouched and continue scheduled monitoring
```

## 2026-06-30 13:32 JST

Search-R1 first training progress confirmed:

```text
time=2026-06-30 13:32:18 JST
Search-R1 formal 8027185=r, wallclock about 121m
Search-R1 external retriever 8031457=r
DeepSearch formal 8033338=qw
SQL formal 8034476=qw
Search-R1 formal qstat memory=maxvmem 27.090T, rss about 462G, cgroups failcnt=0
Search-R1 formal trainer_log_size=5444817 bytes, mtime 13:32:18 JST
Search-R1 formal tool_server=active again for training rollout; backend total_requests=191785, finished_requests=191529, active_requests=256 at 13:32:06
Search-R1 formal router_read_errors=24 total; persist_count=0
Search-R1 formal training_progress=step:2 logged; training/global_step=2; Training Progress 2/1005
Search-R1 formal metrics_sample=actor/entropy 1.7788245678; actor/pg_loss 0.0026327819; actor/grad_norm 0.6890421994; actor/lr 1e-07; critic/score/mean 0.1116943359
new_real_alerts=no
classification=Search-R1 formal has passed startup, full validation/rollout, and early training update path; continue standard monitoring
action_taken=none; keep reproduction semantics untouched
```

## 2026-06-30 13:45 JST

Scheduled monitor follow-up plus timeout triage:

```text
time=2026-06-30 13:45:38 JST
Search-R1 formal 8027185=r, wallclock about 134m
Search-R1 external retriever 8031457=r
DeepSearch formal 8033338=qw
SQL formal 8034476=qw
background_monitor=PID 4124867 alive; scheduled 13:41 monitor completed at 13:41:55 and returned to sleep
Search-R1 formal qstat memory=maxvmem 27.096T, rss about 474G, cgroups failcnt=0
Search-R1 formal trainer_log_size=6161501 bytes, mtime 13:45:38 JST
Search-R1 formal training_progress=step:3 logged; training/global_step=3; Training Progress 3/1005
Search-R1 formal metrics_sample=actor/entropy 1.8206341267; actor/pg_loss 0.0023066635; actor/grad_norm 0.7438195944; actor/lr 2e-07; critic/score/mean 0.1123046875
Search-R1 formal tool_metrics=tool_call_success/mean 1.0; valid_traj/mean 1.0; tool_queue_time_sec/mean 4.2328840622; tool_processing_time_sec/mean 5.3386567820
Search-R1 formal router_read_errors=34 total; ReadError_attempt2=1; ReadError_persist=0
Search-R1 formal agent_timeout_retries=13 total; all are Attempt 1 only; Attempt 2 count=0; Attempt 3 count=0
Search-R1 formal retry_semantics=local verl_tool/agent_loop/verltool_agent_loop.py logs timeout attempts and retries; no final send_batch_requests_async failure or traceback observed
new_real_alerts=no
classification=timeout and ReadError signals are currently nonfatal retry-layer events because retries succeeded, tool_call_success/mean remains 1.0, training advanced from step 2 to step 3, and no persistent retry failure/traceback/OOM occurred
action_taken=none; keep reproduction semantics untouched and continue scheduled 30-minute monitoring
```

## 2026-06-30 13:47 JST

Lightweight follow-up after 13:45 triage:

```text
time=2026-06-30 13:47:24 JST
Search-R1 formal 8027185=r, wallclock about 136m
Search-R1 external retriever 8031457=r, wallclock about 108m
DeepSearch formal 8033338=qw
SQL formal 8034476=qw
background_monitor=PID 4124867 alive with child sleep 1800
Search-R1 formal qstat memory=maxvmem 27.096T, rss about 468G, cgroups failcnt=0
Search-R1 formal trainer_log_size=6305529 bytes, mtime 13:47:23 JST
Search-R1 formal backend_log_size=85040 bytes, mtime 13:47:06 JST
Search-R1 formal training_progress=latest completed step remains step:3 / training/global_step=3; backend active on next rollout batch
Search-R1 formal tool_server=active; backend total_requests=215946, finished_requests=215690, active_requests=256 at 13:47:06
Search-R1 formal router_read_errors=34 total; ReadError_attempt2=1; ReadError_persist=0
Search-R1 formal agent_timeout_retries=13 total; Attempt 2 count=0; Attempt 3 count=0
Search-R1 formal trainer_traceback_recent=0
new_real_alerts=no
action_taken=none; keep reproduction semantics untouched; continue scheduled 30-minute monitoring and switch DeepSearch/SQL to startup triage if either leaves qw
```

## 2026-06-30 14:14 JST

Scheduled monitor follow-up:

```text
time=2026-06-30 14:13:55 JST
Search-R1 formal 8027185=r, wallclock about 163m
Search-R1 external retriever 8031457=r, wallclock about 135m
DeepSearch formal 8033338=qw
SQL formal 8034476=qw
background_monitor=PID 4124867 alive; scheduled 14:11 monitor completed at 14:12:21 and returned to sleep
Search-R1 formal qstat memory=maxvmem 27.100T, rss about 484G, cgroups failcnt=0
Search-R1 formal trainer_log_size=7590261 bytes, mtime 14:13:55 JST
Search-R1 formal backend_log_size=102159 bytes, mtime 14:13:36 JST
Search-R1 formal training_progress=step:5 logged; training/global_step=5; Training Progress 5/1005
Search-R1 formal metrics_sample=actor/entropy 1.5925077200; actor/pg_loss 0.0015681031; actor/grad_norm 0.6338543259; actor/lr 4e-07; critic/score/mean 0.1397705078
Search-R1 formal tool_metrics=tool_call_success/mean 1.0; valid_traj/mean 1.0; tool_queue_time_sec/mean 24.0988427674; tool_processing_time_sec/mean 13.5623896073
Search-R1 formal tool_server=active; backend total_requests=257167, finished_requests=256911, active_requests=256 at 14:13:36
Search-R1 formal router_read_errors=35 total; ReadError_attempt2=1; ReadError_persist=0
Search-R1 formal agent_timeout_retries=14 total; Attempt 2 count=0; Attempt 3 count=0
Search-R1 formal real_alert_count_recent=0
new_real_alerts=no
classification=Search-R1 continues healthy training progression; retry-layer warnings remain nonfatal because there are no persistent failures and tool_call_success/mean remains 1.0
action_taken=none; keep reproduction semantics untouched and continue scheduled 30-minute monitoring
```

## 2026-06-30 14:45 JST

Scheduled monitor follow-up:

```text
time=2026-06-30 14:45:09 JST
Search-R1 formal 8027185=r, wallclock about 194m
Search-R1 external retriever 8031457=r, wallclock about 166m
DeepSearch formal 8033338=qw
SQL formal 8034476=qw
background_monitor=PID 4124867 alive; scheduled 14:42 monitor completed at 14:42:46 and returned to sleep
Search-R1 formal qstat memory=maxvmem 27.103T, rss about 492G, maxrss about 499G, cgroups failcnt=0
Search-R1 formal trainer_log_size=8958008 bytes, mtime 14:45:07 JST
Search-R1 formal backend_log_size=122667 bytes, mtime 14:45:07 JST
Search-R1 formal training_progress=step:7 logged; training/global_step=7; Training Progress 7/1005
Search-R1 formal metrics_sample=actor/entropy 1.1663581133; actor/pg_loss 0.0020164274; actor/grad_norm 0.7302348316; actor/lr 6e-07; critic/score/mean 0.2277832031
Search-R1 formal tool_metrics=tool_call_success/mean 1.0; valid_traj/mean 1.0; tool_queue_time_sec/mean 32.0490499967; tool_processing_time_sec/mean 17.6336310026
Search-R1 formal tool_server=active; backend total_requests=306593, finished_requests=306337, active_requests=256 at 14:45:07
Search-R1 formal router_read_errors=35 total; ReadError_attempt2=1; ReadError_persist=0
Search-R1 formal agent_timeout_retries=14 total; Attempt 2 count=0; Attempt 3 count=0
Search-R1 formal real_alert_count_recent=0
new_real_alerts=no
classification=Search-R1 continues healthy training progression; DeepSearch and SQL are still waiting in queue
action_taken=none; keep reproduction semantics untouched and continue scheduled 30-minute monitoring
```

## 2026-06-30 15:17 JST

Scheduled monitor follow-up:

```text
time=2026-06-30 15:17:41 JST
Search-R1 formal 8027185=r, wallclock about 226m
Search-R1 external retriever 8031457=r
DeepSearch formal 8033338=qw
SQL formal 8034476=qw
background_monitor=PID 4124867 alive; scheduled 15:12 monitor completed at 15:13:11 and returned to sleep
Search-R1 formal qstat memory=maxvmem 27.109T, rss about 504G, maxrss about 512G, cgroups failcnt=0
Search-R1 formal trainer_log_size=10592749 bytes, mtime 15:17:40 JST
Search-R1 formal backend_log_size=143877 bytes, mtime 15:17:37 JST
Search-R1 formal training_progress=Training Progress 9/1005
Search-R1 formal tool_server=active; backend total_requests=362550, finished_requests=362472, active_requests=78 at 15:17:37
Search-R1 formal router_read_errors=42 total; ReadError_attempt2=1; ReadError_persist=0
Search-R1 formal agent_timeout_retries=14 total; Attempt 2 count=0; Attempt 3 count=0
Search-R1 formal real_alert_count_recent=0
new_real_alerts=no
classification=Search-R1 continues healthy training progression; ReadError count rose but remains nonfatal because attempt2 did not increase and there is no persistent failure; DeepSearch and SQL remain queued
action_taken=none; keep reproduction semantics untouched and continue scheduled 30-minute monitoring
```

## 2026-06-30 15:52 JST

Manual compact follow-up after DeepSearch and SQL left the queue:

```text
time=2026-06-30 15:52:03 JST
Search-R1 formal 8027185=r, wallclock about 260m
Search-R1 external retriever 8031457=r, wallclock about 233m; not attached to current Search-R1 formal run
DeepSearch formal 8033338=r, wallclock about 21m
SQL formal 8034476=r, wallclock about 20m
background_monitor=PID 4124867 alive; scheduled 15:42 monitor completed and returned to sleep

Search-R1 formal qstat memory=maxvmem 27.114T, rss about 523G, maxrss about 594G, cgroups failcnt=0
Search-R1 formal trainer_log_size=12062774 bytes, mtime 15:49:42 JST
Search-R1 formal backend_log_size=166049 bytes, mtime 15:51:37 JST
Search-R1 formal training_progress=Training Progress 11/1005
Search-R1 formal tool_server=active; backend total_requests=416012, finished_requests=416012, active_requests=0 at 15:51:37
Search-R1 formal router_read_errors=44 total; ReadError_persist=0
Search-R1 formal agent_timeout_retries=14 total; Attempt 2 count=0
Search-R1 formal real_alert_count_recent=0

DeepSearch formal qstat memory=maxvmem 20.729T, rss about 256G, cgroups failcnt=0
DeepSearch formal wandb=https://wandb.ai/team-sasya/deepsearch/runs/8nxnyiz3
DeepSearch formal trainer_log_size=144749 bytes, mtime 15:52:03 JST
DeepSearch formal tool_server_log_size=14491 bytes, mtime 15:52:02 JST
DeepSearch formal phase=validation at global_steps=0; validation generation has completed at least once and continues
DeepSearch formal file_metrics_lines=0
DeepSearch formal tool_server=active; total_requests=2179, finished_requests=2179, active_requests=0 at 15:52:02
DeepSearch formal real_alert_count_recent=0

SQL formal qstat memory=maxvmem 23.818T, rss about 212G, cgroups failcnt=0
SQL formal wandb=https://wandb.ai/team-sasya/sqlcoder/runs/iev90k7t
SQL formal trainer_log_size=158271 bytes, mtime 15:50:53 JST
SQL formal tool_server_log_size=4239 bytes, mtime 15:35:23 JST
SQL formal training_progress=step:2 logged; Training Progress 2/60
SQL formal validation=step:0 validation metrics logged for spider_dev/spider_dk/spider_test/spider_syn
SQL formal file_metrics_lines=3
SQL formal tool_server=router and worker apps started; health probe passed earlier; no recent server errors
SQL formal real_alert_count_recent=0

classification=all three baselines are running without real alert signals; SQL has entered training, Search-R1 continues progressing, DeepSearch is still in startup validation/tool rollout and needs short-interval follow-up until first training step or a concrete failure
action_taken=none; reproduction semantics and parameters untouched
```

## 2026-07-01 13:40 JST

Manual status check after user asked "跑的怎么样了？":

```text
time=2026-07-01 13:40 JST

Search-R1 formal job 8027185 completed by scheduler enforcement, not clean training completion.
qacct: failed=44 "execd enforced h_rt limit", exit_status=137, start_time=2026-06-30 11:31:24 JST, end_time=2026-07-01 11:31:28 JST, ru_wallclock=86404.131, maxvmem=27.512T.
Search-R1 external retriever job 8031457 also ended by h_rt: failed=44, exit_status=137, end_time=2026-07-01 11:58:31 JST.
Search-R1 trainer log latest metric step=68; latest train critic/score/mean=54.00%; best train critic/score/mean=55.18% at step 67.
Search-R1 latest validation=step 60 avg 44.32% over 7 datasets; paper VT-Search GRPO avg target is 45.93%, so current validation gap is about -1.61 pp at step 60.
Search-R1 checkpoints present only through global_step_60; latest_checkpointed_iteration.txt=60. Step 68 metrics are logged but not a saved resume point.

DeepSearch formal job 8033338 remains completed cleanly: qacct failed=0, exit_status=0. Last metric step=80; GAIA=9.71%, HLE=2.53%, train score=35.83%.
SQL formal job 8034476 remains completed cleanly: qacct failed=0, exit_status=0. Last metric step=60; Spider-family avg=77.48%, train score=78.28%.

classification=Search-R1 made strong early progress but did not complete the intended 1005-step baseline because the 24h walltime expired. DeepSearch and SQL statuses are unchanged from prior completion records.
next_action_candidate=resume Search-R1 from global_step_60 if continuing the official baseline; because TSUBAME normal walltime is 24h and this topology reached only 68 logged steps, a full 1005-step Search-R1 reproduction requires planned checkpoint/resume chunks or a faster validated resource layout.
```

## 2026-06-30 15:59 JST

Short-interval startup follow-up:

```text
time=2026-06-30 15:59:32 JST
Search-R1 formal 8027185=r, wallclock about 268m
Search-R1 external retriever 8031457=r, wallclock about 240m; not attached to current Search-R1 formal run
DeepSearch formal 8033338=r, wallclock about 28m
SQL formal 8034476=r, wallclock about 28m

Search-R1 formal qstat memory=maxvmem 27.117T, rss about 520G, maxrss about 594G, cgroups failcnt=0
Search-R1 formal training_progress=step:12 logged; Training Progress 12/1005
Search-R1 formal trainer_log_size=12435607 bytes, mtime 15:59:33 JST
Search-R1 formal backend_log_size=170942 bytes, mtime 15:59:07 JST
Search-R1 formal tool_server=active; backend total_requests=426613, finished_requests=426357, active_requests=256 at 15:59:07
Search-R1 formal router_read_errors=47 total; ReadError_persist=0
Search-R1 formal agent_timeout_retries=14 total; Attempt 2 count=0
Search-R1 formal real_alert_count_recent=0

DeepSearch formal qstat memory=maxvmem 21.604T, rss about 258G, maxrss about 258G, cgroups failcnt=0
DeepSearch formal wandb=https://wandb.ai/team-sasya/deepsearch/runs/8nxnyiz3
DeepSearch formal trainer_log_size=184867 bytes, mtime 15:59:04 JST
DeepSearch formal tool_server_log_size=18891 bytes, mtime 15:59:02 JST
DeepSearch formal validation=step:0 metrics logged for gaia and hle
DeepSearch formal training_progress=Training Progress 0/100 started
DeepSearch formal file_metrics_lines=1
DeepSearch formal tool_server=active; total_requests=9617, finished_requests=9617, active_requests=0 at 15:59:02
DeepSearch formal real_alert_count_recent=0

SQL formal qstat memory=maxvmem 23.914T, rss about 213G, maxrss about 297G, cgroups failcnt=0
SQL formal wandb=https://wandb.ai/team-sasya/sqlcoder/runs/iev90k7t
SQL formal training_progress=step:5 logged; Training Progress 5/60
SQL formal checkpoint=global_step_5 actor checkpoint saved
SQL formal trainer_log_size=199113 bytes, mtime 15:59:31 JST
SQL formal file_metrics_lines=6
SQL formal real_alert_count_recent=0

classification=Search-R1 and SQL are healthy in training; DeepSearch passed validation startup and entered the training loop but still needs one more short follow-up for the first training step
action_taken=none; reproduction semantics and parameters untouched
```

## 2026-06-30 16:05 JST

Short-interval follow-up for DeepSearch first training step:

```text
time=2026-06-30 16:05:19 JST
Search-R1 formal 8027185=r, wallclock about 274m
Search-R1 external retriever 8031457=r, wallclock about 247m; not attached to current Search-R1 formal run
DeepSearch formal 8033338=r, wallclock about 34m
SQL formal 8034476=r, wallclock about 34m

Search-R1 formal qstat memory=maxvmem 27.117T, rss about 522G, maxrss about 594G, cgroups failcnt=0
Search-R1 formal training_progress=latest observed Training Progress 12/1005
Search-R1 formal real_alert_count_recent=0

DeepSearch formal qstat memory=maxvmem 27.327T, rss about 430G, maxrss about 431G, cgroups failcnt=0
DeepSearch formal wandb=https://wandb.ai/team-sasya/deepsearch/runs/8nxnyiz3
DeepSearch formal training_progress=step:1 logged; Training Progress 1/100
DeepSearch formal trainer_log_size=209507 bytes, mtime 16:04:08 JST
DeepSearch formal file_metrics_lines=2
DeepSearch formal tool_server=active; total_requests=15460, finished_requests=15460, active_requests=0 at 16:05:02
DeepSearch formal real_alert_count_recent=0

SQL formal qstat memory=maxvmem 23.914T, rss about 218G, maxrss about 297G, cgroups failcnt=0
SQL formal wandb=https://wandb.ai/team-sasya/sqlcoder/runs/iev90k7t
SQL formal training_progress=step:7 logged; Training Progress 7/60
SQL formal real_alert_count_recent=0

classification=all three baselines have entered training and show no real alert signals; startup short-interval checks can return to scheduled 30-minute monitoring
action_taken=none; reproduction semantics and parameters untouched
```

## 2026-06-30 16:08 JST

Manual regression run of the scheduled monitor after tightening alert scan:

```text
time=2026-06-30 16:08:19-16:08:45 JST
command=bash scripts/monitor_baselines.sh --once
result=exit 0
Search-R1 formal 8027185=r, wallclock about 277m, rss about 525G, maxrss about 594G, cgroups failcnt=0
Search-R1 external retriever 8031457=r, wallclock about 249m; not attached to current Search-R1 formal run
DeepSearch formal 8033338=r, wallclock about 38m, rss about 437G, maxrss about 438G, cgroups failcnt=0
SQL formal 8034476=r, wallclock about 37m, rss about 218G, maxrss about 297G, cgroups failcnt=0
SQL formal training_progress=step:8 logged; Training Progress 8/60
SQL formal file_metrics_lines=9
alert_scan=only known historical/nonfatal SQL prep/smoke/W&B artifacts; Ray FutureWarning no longer appears as possible alert after stricter monitor regex
classification=scheduled monitor script is healthy; all three active baselines remain running with no real alert signals
action_taken=monitoring-only change to scripts/monitor_baselines.sh alert regex; no training code, hyperparameters, or launcher semantics changed
```

## 2026-06-30 16:10 JST

Manual compact status follow-up:

```text
time=2026-06-30 16:10:32 JST
Search-R1 formal 8027185=r, wallclock about 280m, rss about 520G, maxrss about 594G, cgroups failcnt=0
Search-R1 external retriever 8031457=r, wallclock about 251m; not attached to current Search-R1 formal run
DeepSearch formal 8033338=r, wallclock about 40m, rss about 434G, maxrss about 439G, cgroups failcnt=0
SQL formal 8034476=r, wallclock about 38m, rss about 217G, maxrss about 297G, cgroups failcnt=0

Search-R1 formal training_progress=step:13 logged; Training Progress 13/1005
Search-R1 formal tool_server=active; backend total_requests=441064, finished_requests=440808, active_requests=256 at 16:10:07
Search-R1 formal router_read_errors=51 total; ReadError_persist=0
Search-R1 formal agent_timeout_retries=14 total; Attempt 2 count=0
Search-R1 formal real_alert_count_recent=0
Search-R1 formal file_metrics=no matching file_metrics jsonl found for 8027185; trainer/backend logs remain authoritative for progress

DeepSearch formal training_progress=step:3 logged; Training Progress 3/100
DeepSearch formal file_metrics_lines=4
DeepSearch formal tool_server=active; total_requests=27028, finished_requests=27027, active_requests=1 at 16:10:32
DeepSearch formal real_alert_count_recent=0

SQL formal training_progress=step:9 logged; Training Progress 9/60
SQL formal file_metrics_lines=10
SQL formal real_alert_count_recent=0

classification=all three active baselines continue healthy training progression; no OOM, traceback, actor/RPC failure, persistent ReadError, or cgroup memory failure observed
action_taken=none; reproduction semantics and parameters untouched
```

## 2026-06-30 16:12 JST

Manual compact status follow-up:

```text
time=2026-06-30 16:12:25 JST
background_monitor=PID 4124867 alive with child sleep 1800; latest automatic monitor log mtime 16:08:45 JST
Search-R1 formal 8027185=r, wallclock about 281m, rss about 520G, maxrss about 594G, cgroups failcnt=0
Search-R1 external retriever 8031457=r, wallclock about 253m; not attached to current Search-R1 formal run
DeepSearch formal 8033338=r, wallclock about 42m, rss about 440G, maxrss about 441G, cgroups failcnt=0
SQL formal 8034476=r, wallclock about 40m, rss about 244G, maxrss about 297G, cgroups failcnt=0

Search-R1 formal training_progress=latest observed step:13; Training Progress 13/1005
Search-R1 formal tool_server=active; backend total_requests=446361, finished_requests=446105, active_requests=256 at 16:12:07
Search-R1 formal router_read_errors=59 total; ReadError_persist=0
Search-R1 formal agent_timeout_retries=14 total; Attempt 2 count=0
Search-R1 formal real_alert_count_recent=0

DeepSearch formal training_progress=latest observed step:3; Training Progress 3/100
DeepSearch formal file_metrics_lines=4
DeepSearch formal tool_server=active; total_requests=27091, finished_requests=27091, active_requests=0 at 16:12:02
DeepSearch formal real_alert_count_recent=0

SQL formal training_progress=latest observed step:9; Training Progress 9/60
SQL formal file_metrics_lines=10
SQL formal real_alert_count_recent=0

classification=all three active baselines remain healthy; Search-R1 retry-layer ReadError count increased but has no persistent failures and training continues
action_taken=none; reproduction semantics and parameters untouched
```

## 2026-06-30 16:13 JST

Manual compact status follow-up:

```text
time=2026-06-30 16:13:51 JST
background_monitor=PID 4124867 alive with child sleep 1800; latest automatic monitor log mtime 16:08:45 JST
Search-R1 formal 8027185=r, wallclock about 282m, rss about 521G, maxrss about 594G, cgroups failcnt=0
Search-R1 external retriever 8031457=r, wallclock about 255m; not attached to current Search-R1 formal run
DeepSearch formal 8033338=r, wallclock about 43m, rss about 437G, maxrss about 441G, cgroups failcnt=0
SQL formal 8034476=r, wallclock about 42m, rss about 243G, maxrss about 297G, cgroups failcnt=0

Search-R1 formal training_progress=latest observed step:13; Training Progress 13/1005
Search-R1 formal tool_server=active; backend total_requests=450466, finished_requests=450210, active_requests=256 at 16:13:37
Search-R1 formal router_read_errors=59 total; ReadError_persist=0
Search-R1 formal agent_timeout_retries=14 total; Attempt 2 count=0
Search-R1 formal real_alert_count_recent=0

DeepSearch formal training_progress=step:4 logged; Training Progress 4/100
DeepSearch formal file_metrics_lines=5
DeepSearch formal tool_server=active; total_requests=32643, finished_requests=32642, active_requests=1 at 16:13:32
DeepSearch formal real_alert_count_recent=0

SQL formal training_progress=latest observed step:9; Training Progress 9/60
SQL formal file_metrics_lines=10
SQL formal real_alert_count_recent=0

classification=all three active baselines remain healthy; no OOM, traceback, actor/RPC failure, persistent ReadError, or cgroup memory failure observed
action_taken=none; reproduction semantics and parameters untouched
```

## 2026-06-30 16:14 JST

Scheduled monitor follow-up:

```text
time=2026-06-30 16:13:37-16:14:02 JST
background_monitor=PID 4124867 alive; scheduled monitor completed and returned to sleep
Search-R1 formal 8027185=r
Search-R1 external retriever 8031457=r; not attached to current Search-R1 formal run
DeepSearch formal 8033338=r
SQL formal 8034476=r

observed_progress=SQL trainer had step:9 metrics in file metrics and then entered validation with global_steps=10
alert_scan=only known historical/nonfatal SQL prep/smoke/W&B artifacts; no new possible alerts
classification=scheduled monitor completed normally; all three active baselines remain running without real alert signals
action_taken=none; reproduction semantics and parameters untouched
```

## 2026-06-30 16:46 JST

Scheduled monitor follow-up plus compact status:

```text
time=2026-06-30 16:44:02-16:46:16 JST
background_monitor=PID 4124867 alive; scheduled monitor completed at 16:44:25 and returned to sleep
Search-R1 formal 8027185=r, wallclock about 315m, rss about 529G, maxrss about 594G, cgroups failcnt=0
Search-R1 external retriever 8031457=r, wallclock about 287m; not attached to current Search-R1 formal run
DeepSearch formal 8033338=r, wallclock about 75m, rss about 544G, maxrss about 545G, cgroups failcnt=0
SQL formal 8034476=r, wallclock about 74m, rss about 219G, maxrss about 310G, cgroups failcnt=0

Search-R1 formal training_progress=latest observed Training Progress 15/1005
Search-R1 formal tool_server=active; backend total_requests=504756, finished_requests=504500, active_requests=256 at 16:46:07
Search-R1 formal router_read_errors=63 total; ReadError_persist=0
Search-R1 formal agent_timeout_retries=14 total; Attempt 2 count=0
Search-R1 formal real_alert_count_recent=0

DeepSearch formal training_progress=step:9 logged; Training Progress 9/100
DeepSearch formal file_metrics_lines=10
DeepSearch formal tool_server=active; total_requests=67776, finished_requests=67774, active_requests=2 at 16:46:02
DeepSearch formal real_alert_count_recent=0

SQL formal training_progress=step:21 logged; Training Progress 21/60
SQL formal file_metrics_lines=22
SQL formal checkpoint=global_step_20 actor checkpoint and HF model saved; old global_step_15 actor checkpoint removed by configured retention
SQL formal real_alert_count_recent=0

alert_scan=only known historical/nonfatal SQL prep/smoke/W&B artifacts; no new possible alerts
classification=all three active baselines remain healthy; no OOM, traceback, actor/RPC failure, persistent ReadError, or cgroup memory failure observed
action_taken=none; reproduction semantics and parameters untouched
```

## 2026-06-30 17:16 JST

Scheduled monitor follow-up plus compact status:

```text
time=2026-06-30 17:14:25-17:16:18 JST
background_monitor=PID 4124867 alive; scheduled monitor completed at 17:15:06 and returned to sleep
Search-R1 formal 8027185=r, wallclock about 345m, rss about 541G, maxrss about 594G, cgroups failcnt=0
Search-R1 external retriever 8031457=r, wallclock about 318m; not attached to current Search-R1 formal run
DeepSearch formal 8033338=r, wallclock about 105m, rss about 486G, maxrss about 578G, cgroups failcnt=0
SQL formal 8034476=r, wallclock about 105m, rss about 227G, maxrss about 310G, cgroups failcnt=0

Search-R1 formal training_progress=step:17 logged; Training Progress 17/1005
Search-R1 formal tool_server=active; backend total_requests=551394, finished_requests=551138, active_requests=256 at 17:16:07
Search-R1 formal router_read_errors=84 total; ReadError_persist=0
Search-R1 formal agent_timeout_retries=30 total; Attempt 2 count=0
Search-R1 formal real_alert_count_recent=0

DeepSearch formal training_progress=step:16 logged; Training Progress 16/100
DeepSearch formal file_metrics_lines=17
DeepSearch formal tool_server=active; total_requests=122657, finished_requests=121979, active_requests=678 at 17:16:02
DeepSearch formal real_alert_count_recent=0

SQL formal training_progress=step:33 logged; Training Progress 33/60
SQL formal file_metrics_lines=34
SQL formal checkpoint=global_step_30 actor checkpoint and HF model saved
SQL formal real_alert_count_recent=0

alert_scan=only known historical/nonfatal SQL prep/smoke/W&B artifacts; no new possible alerts
classification=all three active baselines remain healthy; Search-R1 retry-layer ReadError/timeout counts increased but no persistent failures, no Attempt 2 timeout, and training continues; no OOM, traceback, actor/RPC failure, or cgroup memory failure observed
action_taken=none; reproduction semantics and parameters untouched
```

## 2026-06-30 17:49 JST

Scheduled monitor follow-up plus compact status:

```text
time=2026-06-30 17:45:06-17:49:03 JST
background_monitor=PID 4124867 alive; scheduled monitor completed at 17:45:30 and returned to sleep
Search-R1 formal 8027185=r, wallclock about 378m, rss about 546G, maxrss about 594G, cgroups failcnt=0
Search-R1 external retriever 8031457=r, wallclock about 350m; not attached to current Search-R1 formal run
DeepSearch formal 8033338=r, wallclock about 138m, rss about 483G, maxrss about 580G, cgroups failcnt=0
SQL formal 8034476=r, wallclock about 137m, rss about 225G, maxrss about 313G, cgroups failcnt=0

Search-R1 formal training_progress=Training Progress 19/1005
Search-R1 formal tool_server=active; backend uptime=22202.4s, avg_per_request_processing_time=5378.4ms, max_per_request_processing_time=24583.3ms
Search-R1 formal router_read_errors=88 total; ReadError_persist=0
Search-R1 formal agent_timeout_retries=30 total; Attempt 2 count=0
Search-R1 formal real_alert_count_recent=0

DeepSearch formal training_progress=step:20 logged; Training Progress 20/100
DeepSearch formal file_metrics_lines=21
DeepSearch formal tool_server=active; total_requests=168513, finished_requests=168511, active_requests=2 at 17:49:02
DeepSearch formal checkpoint=global_step_20 actor checkpoint and HF model saved
DeepSearch formal real_alert_count_recent=0

SQL formal training_progress=step:45 logged; Training Progress 45/60
SQL formal file_metrics_lines=46
SQL formal checkpoint=global_step_45 actor checkpoint and HF model saved
SQL formal real_alert_count_recent=0

alert_scan=only known historical/nonfatal SQL prep/smoke/W&B artifacts; no new possible alerts
classification=all three active baselines remain healthy; Search-R1 retry-layer ReadError count increased but still no persistent failures, no Attempt 2 timeout, and training continues; no OOM, traceback, actor/RPC failure, or cgroup memory failure observed
action_taken=none; reproduction semantics and parameters untouched
```

## 2026-06-30 18:17 JST

Scheduled monitor follow-up plus compact status:

```text
time=2026-06-30 18:15:30-18:17:41 JST
background_monitor=PID 4124867 alive; scheduled monitor completed at 18:16:08 and returned to sleep
Search-R1 formal 8027185=r, wallclock about 406m, rss about 648G, maxrss about 669G, cgroups failcnt=0
Search-R1 external retriever 8031457=r, wallclock about 378m; not attached to current Search-R1 formal run
DeepSearch formal 8033338=r, wallclock about 166m, rss about 505G, maxrss about 580G, cgroups failcnt=0
SQL formal 8034476=r, wallclock about 165m, rss about 228G, maxrss about 316G, cgroups failcnt=0

Search-R1 formal training_progress=latest Training Progress still 19/1005; backend remains active
Search-R1 formal tool_server_backend=total_requests 648610->649654 and finished_requests 648354->649594 between 18:17:07 and 18:17:37; active_requests 256->60
Search-R1 formal router_read_errors=104 total; ReadError_persist=0
Search-R1 formal agent_timeout_retries=30 total; Attempt 2 count=0
Search-R1 formal real_alert_count_recent=0

DeepSearch formal training_progress=step:26 logged; Training Progress 26/100
DeepSearch formal file_metrics_lines=27
DeepSearch formal tool_server=active; total_requests=224095, finished_requests=224095, active_requests=0 at 18:17:03
DeepSearch formal real_alert_count_recent=0

SQL formal training_progress=step:56 logged; Training Progress 56/60
SQL formal file_metrics_lines=57
SQL formal checkpoint=global_step_55 actor checkpoint and HF model saved
SQL formal real_alert_count_recent=0

alert_scan=only known historical/nonfatal SQL prep/smoke/W&B artifacts; no new possible alerts
classification=all three active baselines remain healthy; Search-R1 has no new trainer step this window but backend request counters are still moving and retry-layer ReadError remains non-persistent; no OOM, traceback, actor/RPC failure, persistent ReadError, or cgroup memory failure observed
action_taken=none; reproduction semantics and parameters untouched
```

## 2026-06-30 18:50 JST

Scheduled monitor follow-up plus SQL completion check:

```text
time=2026-06-30 18:46:08-18:50:50 JST
background_monitor=PID 4124867 alive; scheduled monitor completed at 18:46:47 and returned to sleep; manual --once verification completed at 18:50:38
Search-R1 formal 8027185=r, wallclock about 437m, rss about 656G, maxrss about 669G, cgroups failcnt=0
Search-R1 external retriever 8031457=r, wallclock about 409m; not attached to current Search-R1 formal run
DeepSearch formal 8033338=r, wallclock about 197m, rss about 507G, maxrss about 599G, cgroups failcnt=0
SQL formal 8034476 completed; qstat missing as expected after completion; qacct failed=0, exit_status=0, end_time=2026-06-30 18:29:29 JST, ru_wallclock=10638.902s, maxvmem=25.546T

Search-R1 formal training_progress=latest Training Progress still 19/1005; backend remains active
Search-R1 formal tool_server_backend=total_requests=709877, finished_requests=709621, active_requests=256 at 18:48:07
Search-R1 formal router_read_errors=123 total; ReadError_persist=0
Search-R1 formal agent_timeout_retries=30 total; Attempt 2 count=0
Search-R1 formal real_alert_count_recent=0

DeepSearch formal training_progress=step:30 logged; Training Progress 30/100
DeepSearch formal file_metrics_lines=31
DeepSearch formal checkpoint=global_step_30 actor checkpoint and HF model saved
DeepSearch formal tool_server=active; total_requests=266288, finished_requests=266234, active_requests=54 at 18:48:03
DeepSearch formal real_alert_count_recent=0

SQL formal training_progress=step:60 logged; metrics_lines=61; checkpoint=global_step_60 written
SQL formal wandb=https://wandb.ai/team-sasya/sqlcoder/runs/iev90k7t; log reports Synced 5 W&B file(s), 7 media file(s), 14 artifact file(s)
SQL formal alert=wandb atexit BrokenPipeError after sync; verified nonfatal by qacct exit_status=0, checkpoint global_step_60, metrics step 60, and W&B sync log

external_reference_checked=W&B official finish()/Run.finish docs define a finished run as exit_code=0 with data synced; this matches local qacct and W&B sync evidence
monitoring_change=scripts/monitor_baselines.sh now classifies SQL formal 8034476 W&B atexit BrokenPipeError as known nonfatal only when qacct exit_status=0, W&B synced, and the BrokenPipe teardown is present
verification=bash -n scripts/monitor_baselines.sh passed; scripts/monitor_baselines.sh --once exit 0; manual verification moved SQL formal 8034476 BrokenPipe from possible alert to known nonfatal
classification=Search-R1 and DeepSearch remain healthy and running; SQL formal baseline completed successfully; no OOM, runtime traceback affecting training, actor/RPC failure, persistent ReadError, or cgroup memory failure observed
action_taken=monitoring-only alert classification update; training code, hyperparameters, environment, resources, and reproduction semantics untouched
```

## 2026-06-30 19:24 JST

Scheduled monitor follow-up plus Search-R1 retry-noise check:

```text
time=2026-06-30 19:16:47-19:24:51 JST
background_monitor=PID 4124867 alive; scheduled monitor completed at 19:17:17 and returned to sleep; manual --once verification completed at 19:24:40
Search-R1 formal 8027185=r, wallclock about 472m, rss about 601G, maxrss about 676G, cgroups failcnt=0
Search-R1 external retriever 8031457=r, wallclock about 444m; not attached to current Search-R1 formal run
DeepSearch formal 8033338=r, wallclock about 231m, rss about 485G, maxrss about 599G, cgroups failcnt=0
SQL formal 8034476 completed; qstat missing as expected after completion; qacct failed=0, exit_status=0, end_time=2026-06-30 18:29:29 JST

Search-R1 formal training_progress=step:20 logged; Training Progress 20/1005
Search-R1 formal tool_server_backend=total_requests 766081->766465 and finished_requests 766081->766209 between 19:22:37 and 19:23:07; active_requests 0->256
Search-R1 formal router_read_errors=157 total; ReadError_persist=0
Search-R1 formal agent_timeout_retries=49 total; Attempt 2 count=0
Search-R1 formal alert_detail=19:16 scheduled scan saw possible alerts from Search-R1 outer log; manual inspection showed only "Attempt 1 failed due to timeout ... Retrying" retry-layer lines, followed by successful step:20 logging and no Attempt 2 timeout
Search-R1 formal real_alert_count_recent=0

DeepSearch formal training_progress=step:38 logged; Training Progress 38/100
DeepSearch formal file_metrics_lines=39
DeepSearch formal tool_server=active; total_requests=338300, finished_requests=338070, active_requests=230 at 19:22:34
DeepSearch formal real_alert_count_recent=0

SQL formal metrics_lines=61; last_metric_step=60; checkpoint global_step_60 still present
SQL formal alert_status=known nonfatal W&B atexit BrokenPipe after sync; qacct remains exit_status=0

monitoring_change=scripts/monitor_baselines.sh now filters "Attempt 1 failed due to timeout ... Retrying" from alert scan while leaving persistent/Attempt 2 failures visible; retry counts remain recorded manually in this ledger
verification=bash -n scripts/monitor_baselines.sh passed; scripts/monitor_baselines.sh --once exit 0 at 19:24:40; Search-R1 retry lines no longer appear as possible alerts and SQL formal W&B shutdown remains known nonfatal
classification=Search-R1 and DeepSearch remain healthy and running; SQL formal baseline remains successfully completed; no OOM, runtime traceback affecting training, actor/RPC failure, persistent ReadError, Attempt 2 timeout, or cgroup memory failure observed
action_taken=monitoring-only alert filtering update; training code, hyperparameters, environment, resources, and reproduction semantics untouched
```

## 2026-06-30 19:56 JST

Scheduled monitor follow-up plus compact status:

```text
time=2026-06-30 19:47:17-19:56:41 JST
background_monitor=PID 4124867 alive; scheduled monitor completed at 19:47:49 and returned to sleep
Search-R1 formal 8027185=r, wallclock about 505m, rss about 587G, maxrss about 676G, cgroups failcnt=0
Search-R1 external retriever 8031457=r, wallclock about 478m; not attached to current Search-R1 formal run
DeepSearch formal 8033338=r, wallclock about 266m, rss about 497G, maxrss about 599G, cgroups failcnt=0
SQL formal 8034476 completed; qstat missing as expected after completion; qacct failed=0, exit_status=0, end_time=2026-06-30 18:29:29 JST

Search-R1 formal training_progress=step:22 logged; Training Progress 22/1005
Search-R1 formal tool_server_backend=total_requests=822703, finished_requests=822447, active_requests=256 at 19:56:37
Search-R1 formal router_read_errors=175 total; ReadError_persist=0
Search-R1 formal agent_timeout_retries=56 total; Attempt 2 count=0
Search-R1 formal real_alert_count_recent=0

DeepSearch formal training_progress=step:42 logged; Training Progress 42/100
DeepSearch formal file_metrics_lines=43
DeepSearch formal checkpoint=global_step_40 actor checkpoint and HF model saved
DeepSearch formal tool_server=active; total_requests=381743, finished_requests=381743, active_requests=0 at 19:56:34
DeepSearch formal real_alert_count_recent=0

SQL formal metrics_lines=61; last_metric_step=60; checkpoint global_step_60 still present
SQL formal alert_status=known nonfatal W&B atexit BrokenPipe after sync; qacct remains exit_status=0

alert_scan=only known historical/nonfatal SQL prep/smoke/W&B artifacts; no new possible alerts
classification=Search-R1 and DeepSearch remain healthy and running; SQL formal baseline remains successfully completed; no OOM, runtime traceback affecting training, actor/RPC failure, persistent ReadError, Attempt 2 timeout, or cgroup memory failure observed
action_taken=none; reproduction semantics and parameters untouched
```

## 2026-06-30 20:20 JST

Scheduled monitor follow-up plus compact status:

```text
time=2026-06-30 20:17:49-20:20:20 JST
background_monitor=PID 4124867 alive; scheduled monitor completed at 20:18:39 and returned to sleep
Search-R1 formal 8027185=r, wallclock about 529m, rss about 600G, maxrss about 676G, cgroups failcnt=0
Search-R1 external retriever 8031457=r, wallclock about 501m; not attached to current Search-R1 formal run
DeepSearch formal 8033338=r, wallclock about 289m, rss about 500G, maxrss about 599G, cgroups failcnt=0
SQL formal 8034476 completed; qstat missing as expected after completion; qacct failed=0, exit_status=0, end_time=2026-06-30 18:29:29 JST

Search-R1 formal training_progress=step:23 logged; Training Progress 23/1005
Search-R1 formal tool_server_backend=total_requests=864169, finished_requests=864169, active_requests=0 at 20:20:07
Search-R1 formal router_read_errors=175 total; ReadError_persist=0
Search-R1 formal agent_timeout_retries=56 total; Attempt 2 count=0
Search-R1 formal real_alert_count_recent=0

DeepSearch formal training_progress=step:47 logged; Training Progress 47/100
DeepSearch formal file_metrics_lines=48
DeepSearch formal tool_server=active; total_requests=426137, finished_requests=426137, active_requests=0 at 20:20:05
DeepSearch formal real_alert_count_recent=0

SQL formal metrics_lines=61; last_metric_step=60; checkpoint global_step_60 still present
SQL formal alert_status=known nonfatal W&B atexit BrokenPipe after sync; qacct remains exit_status=0

alert_scan=only known historical/nonfatal SQL prep/smoke/W&B artifacts; no new possible alerts
classification=Search-R1 and DeepSearch remain healthy and running; SQL formal baseline remains successfully completed; no OOM, runtime traceback affecting training, actor/RPC failure, persistent ReadError, Attempt 2 timeout, or cgroup memory failure observed
action_taken=none; reproduction semantics and parameters untouched
```

## 2026-06-30 20:50 JST

Scheduled monitor follow-up plus compact status:

```text
time=2026-06-30 20:48:39-20:50:57 JST
background_monitor=PID 4124867 alive; scheduled monitor completed at 20:49:24 and returned to sleep
Search-R1 formal 8027185=r, wallclock about 560m, rss about 593G, maxrss about 676G, cgroups failcnt=0
Search-R1 external retriever 8031457=r, wallclock about 532m; not attached to current Search-R1 formal run
DeepSearch formal 8033338=r, wallclock about 320m, rss about 484G, maxrss about 599G, cgroups failcnt=0
SQL formal 8034476 completed; qstat missing as expected after completion; qacct failed=0, exit_status=0, end_time=2026-06-30 18:29:29 JST

Search-R1 formal training_progress=step:25 logged; Training Progress 25/1005
Search-R1 formal tool_server_backend=total_requests=913242, finished_requests=913240, active_requests=2 at 20:50:38
Search-R1 formal router_read_errors=175 total; ReadError_persist=0
Search-R1 formal agent_timeout_retries=56 total; Attempt 2 count=0
Search-R1 formal real_alert_count_recent=0

DeepSearch formal training_progress=step:51 logged; Training Progress 51/100
DeepSearch formal file_metrics_lines=52
DeepSearch formal checkpoint=global_step_50 actor checkpoint and HF model saved
DeepSearch formal tool_server=active; total_requests=460133, finished_requests=459231, active_requests=902 at 20:50:35
DeepSearch formal real_alert_count_recent=0

SQL formal metrics_lines=61; last_metric_step=60; checkpoint global_step_60 still present
SQL formal alert_status=known nonfatal W&B atexit BrokenPipe after sync; qacct remains exit_status=0

alert_scan=only known historical/nonfatal SQL prep/smoke/W&B artifacts; no new possible alerts
classification=Search-R1 and DeepSearch remain healthy and running; SQL formal baseline remains successfully completed; no OOM, runtime traceback affecting training, actor/RPC failure, persistent ReadError, Attempt 2 timeout, or cgroup memory failure observed
action_taken=none; reproduction semantics and parameters untouched
```

## 2026-06-30 21:21 JST

Scheduled monitor follow-up plus compact status:

```text
time=2026-06-30 21:19:24-21:21:39 JST
background_monitor=PID 4124867 alive; scheduled monitor completed at 21:20:11 and returned to sleep
Search-R1 formal 8027185=r, wallclock about 590m, rss about 598G, maxrss about 676G, cgroups failcnt=0
Search-R1 external retriever 8031457=r, wallclock about 563m; not attached to current Search-R1 formal run
DeepSearch formal 8033338=r, wallclock about 350m, rss about 486G, maxrss about 599G, cgroups failcnt=0
SQL formal 8034476 completed; qstat missing as expected after completion; qacct failed=0, exit_status=0, end_time=2026-06-30 18:29:29 JST

Search-R1 formal training_progress=step:27 logged; Training Progress 27/1005
Search-R1 formal tool_server_backend=total_requests=959780, finished_requests=959524, active_requests=256 at 21:21:38
Search-R1 formal router_read_errors=178 total; ReadError_persist=0
Search-R1 formal agent_timeout_retries=56 total; Attempt 2 count=0
Search-R1 formal real_alert_count_recent=0

DeepSearch formal training_progress=step:58 logged; Training Progress 58/100
DeepSearch formal file_metrics_lines=59
DeepSearch formal tool_server=active; total_requests=526811, finished_requests=526796, active_requests=15 at 21:21:36
DeepSearch formal real_alert_count_recent=0

SQL formal metrics_lines=61; last_metric_step=60; checkpoint global_step_60 still present
SQL formal alert_status=known nonfatal W&B atexit BrokenPipe after sync; qacct remains exit_status=0

alert_scan=only known historical/nonfatal SQL prep/smoke/W&B artifacts; no new possible alerts
classification=Search-R1 and DeepSearch remain healthy and running; SQL formal baseline remains successfully completed; no OOM, runtime traceback affecting training, actor/RPC failure, persistent ReadError, Attempt 2 timeout, or cgroup memory failure observed
action_taken=none; reproduction semantics and parameters untouched
```

## 2026-06-30 21:52 JST

Scheduled monitor follow-up plus compact status:

```text
time=2026-06-30 21:50:11-21:52:54 JST
background_monitor=PID 4124867 alive; scheduled monitor completed at 21:50:51 and returned to sleep
Search-R1 formal 8027185=r, wallclock about 621m, rss about 601G, maxrss about 676G, cgroups failcnt=0
Search-R1 external retriever 8031457=r, wallclock about 594m; not attached to current Search-R1 formal run
DeepSearch formal 8033338=r, wallclock about 382m, rss about 491G, maxrss about 599G, cgroups failcnt=0
SQL formal 8034476 completed; qstat missing as expected after completion; qacct failed=0, exit_status=0, end_time=2026-06-30 18:29:29 JST

Search-R1 formal training_progress=step:29 logged; Training Progress 29/1005
Search-R1 formal tool_server_backend=total_requests=1007197, finished_requests=1006941, active_requests=256 at 21:52:38
Search-R1 formal router_read_errors=182 total; ReadError_persist=0
Search-R1 formal agent_timeout_retries=56 total; Attempt 2 count=0
Search-R1 formal real_alert_count_recent=0

DeepSearch formal training_progress=step:62 logged; Training Progress 62/100
DeepSearch formal file_metrics_lines=63
DeepSearch formal checkpoint=global_step_60 actor checkpoint and HF model saved
DeepSearch formal tool_server=active; total_requests=558096, finished_requests=558096, active_requests=0 at 21:52:37
DeepSearch formal real_alert_count_recent=0

SQL formal metrics_lines=61; last_metric_step=60; checkpoint global_step_60 still present
SQL formal alert_status=known nonfatal W&B atexit BrokenPipe after sync; qacct remains exit_status=0

alert_scan=only known historical/nonfatal SQL prep/smoke/W&B artifacts; no new possible alerts
classification=Search-R1 and DeepSearch remain healthy and running; SQL formal baseline remains successfully completed; no OOM, runtime traceback affecting training, actor/RPC failure, persistent ReadError, Attempt 2 timeout, or cgroup memory failure observed
action_taken=none; reproduction semantics and parameters untouched
```

## 2026-07-01 14:07 JST

Latest manual status snapshot:

```text
Search-R1 formal job 8027185 is no longer running. It ended at 2026-07-01 11:31:28 JST due to TSUBAME h_rt enforcement: qacct failed=44, exit_status=137, ru_wallclock=86404.131.
Search-R1 external retriever job 8031457 also ended due to h_rt at 2026-07-01 11:58:31 JST: failed=44, exit_status=137.
Search-R1 trainer metrics reached step 68; latest train critic/score/mean=54.00%, best train critic/score/mean=55.18% at step 67.
Search-R1 latest validation is step 60 avg=44.32% over 7 datasets, close to the paper VT-Search GRPO avg=45.93% but not final because the intended 1005-step run did not complete.
Search-R1 checkpoints are present only through global_step_60 and latest_checkpointed_iteration.txt=60; step 68 is logged but not checkpointed.

DeepSearch formal job 8033338 remains completed cleanly: failed=0, exit_status=0, last metric step=80.
SQL formal job 8034476 remains completed cleanly: failed=0, exit_status=0, last metric step=60.
Report refreshed at docs/reports/baseline_report_20260701.html with this latest Search-R1 status.
```

## 2026-07-01 14:24 JST

Search-R1 resume submission snapshot:

```text
Search-R1 resume job 8045291 submitted with scripts/tsubame/search_r1_resume_from60_nodef2_wandb.sh.
Queue state: qw, waiting for node_f=2; no outer log exists yet.
Resume point: latest_checkpointed_iteration.txt=60 under the original checkpoint root from job 8027185.
Resume settings: trainer.resume_mode=auto, TRAIN_STEPS=1005, TRAIN_BATCH_SIZE=512, N_SAMPLES=16, SAVE_FREQ=10, TEST_FREQ=20, VAL_BEFORE_TRAIN=False, W&B entity/team-sasya.
Pending verification after scheduling: checkpoint precheck, Ray/vLLM/tool server startup, load from global_step_60, W&B run creation, and first resumed optimization step.
DeepSearch and SQL status unchanged from the 14:07 JST snapshot: DeepSearch completed cleanly at step 80; SQL completed cleanly at step 60.
```

Monitoring maintenance:

```text
Updated scripts/monitor_baselines.sh to include Search-R1 resume job 8045291 and its expected outer/trainer/tool/file-metrics log paths.
Also marked DeepSearch job 8033338 W&B atexit BrokenPipeError as a known nonfatal shutdown artifact when qacct exit_status=0 and W&B sync completed, matching the already-recorded SQL handling.
Validation: bash -n scripts/monitor_baselines.sh passed.
Manual monitor snapshot completed at 2026-07-01 14:25 JST; 8045291 remained qw and no resume startup log existed yet.
The existing background monitor process remains alive and will pick up the updated script on its next 30-minute cycle.
```

## 2026-07-01 19:40 JST

Manual status check and report refresh:

```text
remote_time=2026-07-01 19:40:06 JST
Search-R1 original job 8027185=qacct completed with exit_status=137, ru_wallclock=86404.131, latest reliable checkpoint global_step_60.
Search-R1 resume job 8045291=qstat state qw, submitted 2026-07-01 14:21:40.219 JST, script scripts/tsubame/search_r1_resume_from60_nodef2_wandb.sh.
Search-R1 resume startup logs: outer log absent, trainer log absent, file metrics absent; parsed resume metric rows=0.
DeepSearch formal job 8033338 remains completed cleanly: failed=0, exit_status=0, last metric step=80.
SQL formal job 8034476 remains completed cleanly: failed=0, exit_status=0, last metric step=60.
Updated docs/reports/baseline_report_20260701.html and docs/reports/baseline_report_20260701_data.json with this snapshot.
Report generator now records search_resume job 8045291 and will merge Search resume metric rows into curves once the resume trainer log exists.
```
