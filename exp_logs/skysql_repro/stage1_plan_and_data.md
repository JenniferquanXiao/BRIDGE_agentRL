# SQL / VT-SQL Reproduction Stage 1

Goal: prepare and validate the official VerlTool SQL reproduction inputs before any training run.

Grounding checked on 2026-06-30 JST:

- VerlTool paper: `docs/papers/verltool_2509.01055v1.pdf`, Appendix A.3 and A.7, Table 6 and Table 9.
- Local official recipe README: `examples/train/skysql/README.md`.
- Local training recipe: `examples/train/skysql/train_7b.sh`.
- Local data script: `examples/data_preprocess/skysql/sql.py`.
- Local SQL tool: `verl_tool/servers/tools/sql.py`.
- Local SQL executor: `verl_tool/servers/tools/utils/sql_executor.py`.
- Local reward manager: `verl_tool/workers/reward_manager/sqlcoder.py`.
- TSUBAME runbook: `docs/tsubame_runbook.md`.

## Paper / Recipe Summary

Paper Appendix A.3 says VT-SQL is multi-turn NL2SQL generation with a SQL executor, trained on the SkyRL-SQL training set. The reward is execution accuracy:

```text
R_sql = 1 if match(y, y_g), otherwise -1
```

Paper Table 6 reports VT-SQL as `Qwen-2.5-Coder-7B-Instruct based + GRPO`, evaluated by execution/pass rate on:

```text
Spider Dev, Spider Test, Spider Realistic, Spider-DK, Spider-Syn
```

Paper Appendix A.7 / Table 9 lists VT-SQL training parameters:

```text
Rollout BS=256
N Samples=5
Gradient BS=256
Temperature=0.6
Top P=0.95
Learning Rate=1e-6
Val Temperature=0.0
Val Top P=0.95
Max Turns=5
MTRL=False
Max Prompt Length=4096
Max Response Length=4096
Max Action Length=2048
Max Observation Length=1024
Action Stop Token=</sql>
Evaluation Max Turns=5
```

Local `examples/train/skysql/train_7b.sh` matches these core parameters:

```text
reward_manager=sqlcoder
algorithm.adv_estimator=grpo
model_name=models/qwen2.5_coder_7b_instruct
n_gpus_per_node=8
n_nodes=1
n=5
batch_size=256
ppo_mini_batch_size=256
max_prompt_length=4096
max_response_length=4096
max_obs_length=1024
max_action_length=2048
temperature=0.6
top_p=0.95
lr=1e-6
max_turns=5
action_stop_tokens=</sql>
tool_type=sql
workers_per_tool=256
rollout_mode=async
gpu_memory_utilization=0.8
do_offload=False
trainer.val_before_train=True
trainer.save_freq=5
trainer.test_freq=10
trainer.total_epochs=30
```

Known paper/recipe inconsistency:

- Appendix A.3 prose says `Qwen2.5-7B-Instruct`.
- Table 6 and local recipe use a Coder model: `Qwen-2.5-Coder-7B-Instruct`.

For reproduction, use the local official training recipe / Table 6 interpretation first: `Qwen/Qwen2.5-Coder-7B-Instruct`. Record any deviation if we later choose the non-coder `Qwen/Qwen2.5-7B-Instruct`.

## Data And Environment Requirements

Official README path:

```bash
uv pip install -e .[sql_tool]
huggingface-cli download --local-dir "data/skysql" --repo-type dataset VerlTool/SkyRL-SQL-Reproduction databases.zip
unzip data/skysql/databases.zip -d data/skysql
python examples/data_preprocess/skysql/sql.py --dataset_path VerlTool/SkyRL-SQL-Reproduction --train_databases_dir ./data/skysql/databases --test_databases_dir ./data/skysql/databases --save_dir ./data/skysql
```

Current TSUBAME `verltool` env before SQL prep:

```text
datasets=True
pandas=True
func_timeout=True
fire=True
huggingface_hub=True
sqlparse=False
```

`pyproject.toml` shows the official `sql_tool` extra only adds:

```text
sqlparse
```

Current data status before prep:

```text
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/data contains search_r1 and deepsearch, no skysql.
```

Current model cache status before prep:

```text
Present:
  Qwen/Qwen2.5-7B-Instruct
  Qwen/Qwen2.5-7B
  Qwen/Qwen2.5-VL-7B-Instruct
Not yet observed:
  Qwen/Qwen2.5-Coder-7B-Instruct
```

## Stage 1 Prep Script

Added:

```text
scripts/tsubame/prepare_skysql_data.sh
scripts/tsubame/skysql_tool_probe.sh
scripts/skysql_train.sh
```

Purpose:

- Run on a scheduled TSUBAME CPU node, not login.
- Install the official SQL extra via `python -m pip install -e ".[sql_tool]"`.
- Download `VerlTool/SkyRL-SQL-Reproduction` `databases.zip`.
- Run official `examples/data_preprocess/skysql/sql.py`.
- Handle the script's inappropriate local-reproduction `push_to_hub` attempt by continuing only if `train.parquet` and `test.parquet` were successfully written.
- Split `test.parquet` into the per-benchmark files expected by `train_7b.sh`.
- Verify first-row DB paths and gold SQL execution through `sql_executor.score` / `sql_observation`.
- Download/cache `Qwen/Qwen2.5-Coder-7B-Instruct` unless `DOWNLOAD_MODEL=0`.

`scripts/skysql_train.sh` is a reusable training launcher aligned to `examples/train/skysql/train_7b.sh`, with environment overrides for smoke runs. It keeps the official/Table 9 defaults and explicitly sets:

```text
actor_rollout_ref.rollout.enable_prefix_caching=False
actor_rollout_ref.rollout.val_kwargs.temperature=0.0
actor_rollout_ref.rollout.val_kwargs.top_p=0.95
```

Reason: the README specifically warns that prefix caching must be disabled to reproduce validation results, while upstream `verl/verl/trainer/config/rollout/rollout.yaml` defaults it to `True`; `verl_tool/trainer/config/rollout/rollout.yaml` already sets it to `False`, but the explicit override makes the run record unambiguous.

Expected outputs:

```text
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/data/skysql/databases/
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/data/skysql/train.parquet
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/data/skysql/test.parquet
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/data/skysql/test_spider_dev.parquet
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/data/skysql/test_spider_dk.parquet
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/data/skysql/test_spider_test.parquet
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/data/skysql/test_spider_syn.parquet
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/data/skysql/test_spider_realistic.parquet
```

Submit command:

```bash
qsub -g tga-digitaltwin scripts/tsubame/prepare_skysql_data.sh
```

Submitted:

```text
job_id=8033716
job_name=skysql_data
resource=cpu_8=1
main_log=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/skysql_data.8033716.log
```

Initial queue check:

```text
checked_after_submit=about 1 minute
qstat_state=qw
logs_created=no
immediate_failure_or_hold=no
```

Next after Stage 1 passes:

- Run the SQL tool CPU probe:

```text
script=scripts/tsubame/skysql_tool_probe.sh
resource=cpu_4=1
purpose=start the SQL tool server through `verl_tool.servers.serve`, send a gold SQL action from the first train sample, and verify valid observation output.
submit_after=job 8033716 writes skysql train/test parquet and DB files
```

- Build a `node_h=1` or `node_f=1` smoke launcher with drastically reduced samples/lengths before any 8-H100 formal run.
- Keep formal hyperparameters aligned to `examples/train/skysql/train_7b.sh` / Table 9.
- Use W&B `team-sasya` only after tool/data smoke passes.

## Stage 1 Outcome

Data prep job:

```text
job_id=8033716
job_name=skysql_data
host=r1n2
resource=cpu_8=1
qsub_time=2026-06-30 01:46:53 JST
start_time=2026-06-30 05:04:58 JST
end_time=2026-06-30 05:09:05 JST
failed=0
exit_status=0
ru_wallclock=246.503
wallclock=260.341
maxrss=2.035G
maxvmem=4.562G
max_usage_in_bytes=18.401G
main_log=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/skysql_data.8033716.log
```

Expected `examples/data_preprocess/skysql/sql.py` behavior:

```text
script_exit=1
reason=the official local data script writes parquet and then attempts push_to_hub("VerlTool/SkyRL-SQL-Reproduction"), which fails with HF 401 in this environment
wrapper_result=continued only after train.parquet and test.parquet existed
job_result=exit_status 0
```

Verified outputs:

```text
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/data/skysql/train.parquet rows=653 columns=4 size=8800896
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/data/skysql/test.parquet rows=5258 columns=4 size=36906568
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/data/skysql/test_spider_dev.parquet rows=1034 columns=4 size=7383914
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/data/skysql/test_spider_dk.parquet rows=535 columns=4 size=3869089
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/data/skysql/test_spider_test.parquet rows=2147 columns=4 size=14958807
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/data/skysql/test_spider_syn.parquet rows=1034 columns=4 size=7386058
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/data/skysql/test_spider_realistic.parquet rows=508 columns=4 size=3446739
```

Gold SQL executor checks:

```text
train.parquet first_gold_score=1.0
test_spider_dev.parquet first_gold_score=1.0
test_spider_dk.parquet first_gold_score=1.0
test_spider_test.parquet first_gold_score=1.0
test_spider_syn.parquet first_gold_score=1.0
test_spider_realistic.parquet first_gold_score=1.0
```

Model cache:

```text
SKYSQL_MODEL_ID=Qwen/Qwen2.5-Coder-7B-Instruct
SKYSQL_MODEL_PATH=/gs/bs/tga-digitaltwin/sasya/hf-cache/hub/models--Qwen--Qwen2.5-Coder-7B-Instruct/snapshots/c03e6d358207e414f1eca0bb1891e29f1db0e242
```

SQL tool CPU probe:

```text
job_id=8034362
job_name=skysql_tool
host=r13n5
resource=cpu_4=1
qsub_time=2026-06-30 05:31:33 JST
start_time=2026-06-30 05:31:41 JST
end_time=2026-06-30 05:32:49 JST
failed=0
exit_status=0
ru_wallclock=68.305
wallclock=73.629
maxrss=179.715M
maxvmem=808.742M
main_log=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/skysql_tool_probe.8034362.log
server_log=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/skysql_repro/tool_probe/skysql_tool_server.8034362.log
health_json=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/skysql_repro/tool_probe/health.8034362.json
response_json=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/skysql_repro/tool_probe/response.8034362.json
```

Probe result:

```text
health.status=healthy
health.tools=["sql","finish"]
response.valids=[true]
response.dones=[false]
response.processing_time_ms=72.29828834533691
response.queue_time_ms=1.772165298461914
```

Next:

- Prepare a scheduled GPU training smoke before any formal VT-SQL run.
- Keep the smoke explicitly reduced and label it as a systems smoke, not a paper-result reproduction.
- Preserve formal hyperparameters in `scripts/skysql_train.sh`; only the smoke wrapper should override batch sizes, sequence lengths, validation, save/test frequency, and total steps for resource safety.
