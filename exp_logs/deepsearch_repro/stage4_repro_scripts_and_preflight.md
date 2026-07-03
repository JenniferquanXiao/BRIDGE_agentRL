# DeepSearch / VT-DeepSearch Stage 4 Reproduction Scripts And W&B Preflight

Goal: prepare the DeepSearch 8B reproduction launcher after the 8B `node_h=1` smoke passed, then validate the new reusable script path and W&B logging with a short same-host preflight before submitting the slow `node_f=2` formal run.

Grounding rechecked on 2026-06-29 JST:

- Paper: `docs/papers/verltool_2509.01055v1.pdf`, Appendix A.5.
- Official recipe: `examples/train/deepsearch/train_8b.sh`.
- Official README: `examples/train/deepsearch/README.md`.
- TSUBAME runbook: `docs/tsubame_runbook.md`.
- Passing smoke ledger: `exp_logs/deepsearch_repro/stage3_8b_smoke.md`.
- Tool server source checked before launcher decisions: `verl_tool/servers/serve.py`, `verl_tool/servers/tool_server.py`, `verl_tool/servers/ray_utils.py`, `verl_tool/servers/tools/google_search.py`, `verl_tool/servers/tools/ipython_code.py`.

## Added Scripts

```text
scripts/deepsearch_train.sh
scripts/tsubame/deepsearch_repro_gpu1x8_wandb.sh
scripts/tsubame/deepsearch_repro_nodef2_8b_wandb.sh
scripts/tsubame/deepsearch_repro_nodeh1_preflight_wandb.sh
```

Static checks:

```bash
bash -n scripts/deepsearch_train.sh
bash -n scripts/tsubame/deepsearch_repro_gpu1x8_wandb.sh
bash -n scripts/tsubame/deepsearch_repro_nodef2_8b_wandb.sh
bash -n scripts/tsubame/deepsearch_repro_nodeh1_preflight_wandb.sh
```

Result: all passed locally.

## Official 8B Parameters Preserved In Formal Script

Formal wrapper:

```text
scripts/tsubame/deepsearch_repro_nodef2_8b_wandb.sh
```

Resource:

```text
node_f=2
EXPECTED_RAY_GPUS=8
EXPECTED_RAY_HOSTS=2
RAY_GPUS_PER_HOST=4
trainer.n_gpus_per_node=4
trainer.nnodes=2
```

This is resource-equivalent to 8 H100s but not topology-identical to the official `n_gpus_per_node=8`, `n_nodes=1`, because TSUBAME `node_f=1` is 4 H100s. This deviation must be reported with any formal result.

Formal hyperparameters:

```text
model=Qwen/Qwen3-8B
algorithm.adv_estimator=grpo
reward_model.reward_manager=deepsearch
train_data=hard_search_1k.parquet
val_data=[gaia_test.parquet,hle_test.parquet,webwalker_test.parquet,xbench_test.parquet]
train_batch_size=128
val_batch_size=1024
rollout.n=16
ppo_mini_batch_size=128
ppo_micro_batch_size_per_gpu=1
log_prob_micro_batch_size_per_gpu=8
max_prompt_length=2048
max_response_length=8196
max_action_length=8196
max_obs_length=4096
max_turns=5
temperature=1.0
top_p=1.0
top_k=-1
strategy=fsdp
fsdp_size=-1
do_offload=True
use_dynamic_bsz=True
ulysses_sequence_parallel_size=1
gpu_memory_utilization=0.6
max_num_batched_tokens=16384
max_num_seqs=512
rollout.mode=async
kl_loss_coef=0.0
kl_coef=0
entropy_coeff=0
lr=1e-6
trainer.val_before_train=True
trainer.save_freq=10
trainer.test_freq=10
trainer.total_epochs=10
trainer.total_training_steps=100
trainer.logger=['console','file','wandb']
WANDB_ENTITY=team-sasya
trainer.project_name=deepsearch
```

## Launcher Differences From Official Recipe

Official `train_8b.sh` starts:

```text
python -m verl_tool.servers.serve --tool_type "google_search,ipython_code" --workers_per_tool 512 --use_ray True
```

The TSUBAME launcher starts a Ray cluster explicitly and launches:

```text
python -m verl_tool.servers.tool_server --tool_type google_search,ipython_code --workers_per_tool 512 --max_concurrent_requests 1024 --use_ray False
```

with:

```text
TOOL_RAY_ADDRESS=$HEAD_IP:$RAY_PORT
RAY_INIT_ADDRESS=$HEAD_IP:$RAY_PORT
```

Reason: Stage 1 probes found `serve.py` has a fixed 60s backend health timeout and `ipython_code` needs explicit Ray startup/addressing on TSUBAME. The direct `tool_server.py` path is the one already validated by the passing Stage 3 8B `node_h=1` smoke. This is an engineering launcher change, not a model/training hyperparameter change.

## W&B Preflight

Preflight wrapper:

```text
scripts/tsubame/deepsearch_repro_nodeh1_preflight_wandb.sh
```

Purpose:

- Validate the new reusable `scripts/deepsearch_train.sh` path.
- Validate `trainer.logger=['console','file','wandb']` with `WANDB_ENTITY=team-sasya`.
- Validate same-host Ray/tool startup before asking for slow `node_f=2`.

Resource:

```text
node_h=1
EXPECTED_RAY_GPUS=2
trainer.n_gpus_per_node=2
trainer.nnodes=1
```

Preflight intentionally reduced parameters:

```text
train_batch_size=2
val_batch_size=2
train_max_samples=2
val_max_samples=2
rollout.n=2
ppo_mini_batch_size=4
log_prob_micro_batch_size_per_gpu=1
max_prompt_length=768
max_response_length=256
max_action_length=256
max_obs_length=768
max_turns=2
gpu_memory_utilization=0.18
max_num_batched_tokens=1024
max_num_seqs=8
enforce_eager=True
trainer.val_before_train=False
trainer.save_freq=-1
trainer.test_freq=-1
trainer.total_training_steps=1
```

These match the resource-safe shape of the passing Stage 3 `node_h=1` smoke while changing logger/tool worker settings to the formal path.

Submission command:

```bash
ssh tsubame 'cd /work/1/ua04001/projects/selective-agentRL && qsub -g tga-digitaltwin scripts/tsubame/deepsearch_repro_nodeh1_preflight_wandb.sh'
```

Submitted:

```text
job_id=8033246
job_name=ds8b_pre_nh1
run_name=deepsearch-qwen3-8b-preflight-nodeh1-wandb-tsubame_8033246
main_log=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/deepsearch_preflight_nodeh1_wandb.8033246.log
trainer_log=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/deepsearch_repro/deepsearch-qwen3-8b-preflight-nodeh1-wandb-tsubame_8033246.trainer.log
tool_log=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/deepsearch_repro/deepsearch-qwen3-8b-preflight-nodeh1-wandb-tsubame_8033246.tool_server.log
metrics_jsonl=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/deepsearch_repro/file_metrics/deepsearch/deepsearch-qwen3-8b-preflight-nodeh1-wandb-tsubame_8033246.jsonl
wandb_run=https://wandb.ai/team-sasya/deepsearch/runs/s28kqet2
```

Outcome:

```text
qacct.failed=0
qacct.exit_status=1
qacct.ru_wallclock=450.436
qacct.wallclock=483.902
qacct.maxrss=276.274G
qacct.maxvmem=9.268T
```

What passed before failure:

- Ray resource check found 2 GPUs on `node_h=1`.
- Google cache and IPython tool probes passed.
- Qwen3-8B checkpoint loaded.
- FSDP/NCCL initialized.
- W&B online logging initialized under `team-sasya/deepsearch`.
- Agent rollout dispatched 4 prompts to 2 agent workers.
- Tool server observed 10 total requests and 4 finished trajectories.

Failure:

```text
TypeError: Object of type int64 is not JSON serializable
```

Stack:

```text
verl_tool/trainer/ppo/ray_trainer.py::_log_rollout_data
verl/verl/trainer/ppo/ray_trainer.py::_dump_generations
json.dumps(entry, ensure_ascii=False)
```

Interpretation: the preflight did not fail at model/tool/Ray/W&B startup. It failed when dumping rollout JSONL because an extra info field contained a NumPy scalar (`np.int64`).

## JSONL Dump Fix

Grounding checked before code change:

- Python official `json` documentation exposes `json.dumps(..., default=...)` for objects that the default encoder cannot serialize: https://docs.python.org/3/library/json.html
- NumPy official `ndarray.tolist()` documentation states arrays are returned as nested Python scalars/lists: https://numpy.org/doc/stable/reference/generated/numpy.ndarray.tolist.html
- NumPy official scalar `item()` documentation returns a standard Python scalar where possible: https://numpy.org/doc/stable/reference/generated/numpy.ndarray.item.html

Code change:

```text
file=verl/verl/trainer/ppo/ray_trainer.py
change=add _json_default for np.ndarray -> tolist() and np.generic -> item(); pass it to json.dumps in _dump_generations
```

Why this location: `_dump_generations` is the common JSONL writer called by both validation and rollout dumps; fixing only DeepSearch-specific fields would leave the same failure mode for other reward/tool metadata.

Local checks:

```bash
python3 -m py_compile verl/verl/trainer/ppo/ray_trainer.py
python3 - <<'PY'
import json
import numpy as np

def _json_default(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    raise TypeError(f"Object of type {obj.__class__.__name__} is not JSON serializable")

payload = {"i": np.int64(7), "a": np.array([np.int64(1), np.int64(2)]), "nested": {"f": np.float32(1.5)}}
print(json.dumps(payload, default=_json_default, sort_keys=True))
PY
```

Result:

```text
{"a": [1, 2], "i": 7, "nested": {"f": 1.5}}
```

Remote compile check after syncing to TSUBAME:

```bash
ssh tsubame 'cd /work/1/ua04001/projects/selective-agentRL && /work/1/ua04001/conda/envs/verltool/bin/python -m py_compile verl/verl/trainer/ppo/ray_trainer.py'
```

Result: passed.

## W&B Preflight Rerun After JSONL Fix

Submission command:

```bash
ssh tsubame 'cd /work/1/ua04001/projects/selective-agentRL && qsub -g tga-digitaltwin scripts/tsubame/deepsearch_repro_nodeh1_preflight_wandb.sh'
```

Submitted:

```text
job_id=8033308
job_name=ds8b_pre_nh1
run_name=deepsearch-qwen3-8b-preflight-nodeh1-wandb-tsubame_8033308
main_log=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/deepsearch_preflight_nodeh1_wandb.8033308.log
trainer_log=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/deepsearch_repro/deepsearch-qwen3-8b-preflight-nodeh1-wandb-tsubame_8033308.trainer.log
tool_log=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/deepsearch_repro/deepsearch-qwen3-8b-preflight-nodeh1-wandb-tsubame_8033308.tool_server.log
metrics_jsonl=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/deepsearch_repro/file_metrics/deepsearch/deepsearch-qwen3-8b-preflight-nodeh1-wandb-tsubame_8033308.jsonl
rollout_dump=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/deepsearch_repro/trajectory_dumps/deepsearch-qwen3-8b-preflight-nodeh1-wandb-tsubame_8033308/rollout/1.jsonl
wandb_run=https://wandb.ai/team-sasya/deepsearch/runs/midez9ud
```

Outcome:

```text
qacct.failed=0
qacct.exit_status=0
qacct.ru_wallclock=535.566
qacct.wallclock=572.781
qacct.maxrss=275.544G
qacct.maxvmem=9.064T
qacct.max_usage_in_bytes=260.303G
metrics_jsonl_lines=1
rollout_dump_size=23K
```

Key metrics from step 1:

```text
training/global_step=1
verl_tool/valid_traj/mean=1.0
verl_tool/tool_call_success/mean=1.0
verl_tool/empty_responses/mean=0.0
response/aborted_ratio=0.0
critic/score/mean=0.10000000149011612
response_length/mean=256.0
num_turns/mean=2.0
timing_s/gen=10.141704118999769
timing_s/old_log_prob=7.4072282330016606
timing_s/ref=24.437653603999934
timing_s/update_actor=28.78124334399763
timing_s/step=71.19125543299742
perf/max_memory_allocated_gb=92.95680952072144
perf/max_memory_reserved_gb=108.22265625
perf/cpu_memory_used_gb=203.2190818786621
perf/throughput=14.720909100786105
```

Validation notes:

- The rerun exercised Ray startup, direct `tool_server.py` startup, Google cache probe, IPython tool probe, Qwen3-8B load, FSDP/NCCL setup, vLLM rollout, reward computation, old/ref logprob, actor update, rollout JSONL dump, file logger JSONL, and W&B online logging.
- The previous `np.int64` JSONL serialization failure did not recur. File metrics and rollout dump both wrote successfully.
- W&B synced the run under `team-sasya/deepsearch`. The trainer emitted a `BrokenPipeError` in an ignored W&B atexit callback after sync, but SGE recorded `exit_status=0`; treat this as a non-fatal shutdown artifact unless it starts affecting formal run exit status.

## Formal 8-H100 W&B Run

Submission command:

```bash
ssh tsubame 'cd /work/1/ua04001/projects/selective-agentRL && qsub -g tga-digitaltwin scripts/tsubame/deepsearch_repro_nodef2_8b_wandb.sh'
```

Submitted on 2026-06-29 JST:

```text
job_id=8033338
job_name=ds8b_100_n2
script=scripts/tsubame/deepsearch_repro_nodef2_8b_wandb.sh
resource=node_f=2
expected_gpus=8
expected_hosts=2
expected_ray_gpus_per_host=4
run_profile=official100-nodef2-8h100-wandb
trainer.total_training_steps=100
trainer.logger=['console','file','wandb']
WANDB_ENTITY=team-sasya
WANDB_PROJECT=deepsearch
main_log=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/deepsearch_repro_nodef2_wandb.8033338.log
expected_run_name=deepsearch-qwen3-8b-official100-nodef2-8h100-wandb-tsubame_8033338
expected_trainer_log=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/deepsearch_repro/deepsearch-qwen3-8b-official100-nodef2-8h100-wandb-tsubame_8033338.trainer.log
expected_metrics_jsonl=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/deepsearch_repro/file_metrics/deepsearch/deepsearch-qwen3-8b-official100-nodef2-8h100-wandb-tsubame_8033338.jsonl
```

Monitor before marking stable:

- Queue allocation and selected hosts.
- Ray resources report 8 GPUs.
- Tool probes pass.
- Qwen3-8B loads across 8 workers.
- W&B run URL appears.
- First rollout completes and file metrics JSONL writes at least one line.

Initial queue check:

```text
checked_after_submit=about 1 minute
qstat_state=qw
logs_created=no
immediate_failure_or_hold=no
```

## 2026-07-01 Search Tool Failure Diagnosis and Guard Fix

User concern: VT-DeepSearch result was far below paper Table 7. Rechecked paper/official recipe before changing code:

- Paper Appendix A.5: DeepSearch uses Google Search API through SERPER with caching.
- Official `examples/train/deepsearch/README.md`: start tool server with `SERPER_API_KEY`; downloaded Serper cache is to save cost during training; RL training keeps `process_snippets=False`, evaluation can enable `process_snippets=True` and optionally QwQ-32B summarization.
- Official upstream `TIGER-AI-Lab/verl-tool` `google_search.py` matches local behavior: default `cache_size=10000`, `cache_ttl=3600`.

Diagnosis on formal job `8033338` trajectory dumps:

```text
validation/80.jsonl: rows=2499, search_calls=2860, search_failed=2859, api403=2859, page_results=0
rollout/80.jsonl:    rows=2048, search_calls=5565, search_failed=5565, api403=5565, page_results=0
validation/50.jsonl: search_failed/search_calls=3336/3340, page_results=0
rollout/50.jsonl:    search_failed/search_calls=6639/6639, page_results=0
```

Example observation:

```text
Search failed for 'average height of women in Philippines 2023': API error 403: {"message":"Unauthorized.","statusCode":403}
```

Therefore job `8033338` is not an effective VT-DeepSearch reproduction. The tool server was healthy and actions were syntactically valid, but Google search returned authorization failures. Because the reward grants `+0.1` for a valid tool action, this can still show high `tool_call_reward` while giving the model no useful search evidence.

Root cause:

- `SERPER_API_KEY` was not set on TSUBAME; launchers defaulted to `cache-only-dummy`.
- Official cache file has about 132k unique queries, but the tool only retains 10k in memory by default and expires cache entries after one hour.
- The old preflight probe used only one cache-hit query and asserted only `valid=True`, so it did not catch live API 403 failures or broad cache miss behavior.

Changes made locally and synchronized to TSUBAME runtime tree `/work/1/ua04001/projects/selective-agentRL`:

```text
verl_tool/servers/tools/google_search.py
scripts/deepsearch_train.sh
scripts/tsubame/deepsearch_repro_gpu1x8_wandb.sh
```

Change details:

- `GoogleSearchTool` now supports env overrides:
  - `GOOGLE_SEARCH_CACHE_FILE`
  - `GOOGLE_SEARCH_CACHE_SIZE`
  - `GOOGLE_SEARCH_CACHE_TTL`; `0` means no TTL expiration.
  - `GOOGLE_SEARCH_PROCESS_SNIPPETS`
  - `GOOGLE_SEARCH_SUMM_MODEL_URL`
  - `GOOGLE_SEARCH_SUMM_MODEL_PATH`
- DeepSearch launcher defaults:
  - `GOOGLE_SEARCH_CACHE_FILE=$HOME/.verl_cache/google_search_basic_cache.jsonl`
  - `GOOGLE_SEARCH_CACHE_SIZE=250000`
  - `GOOGLE_SEARCH_CACHE_TTL=0`
- Tool preflight now samples first/middle/last cache entries and requires returned observations to contain page results and no `Search failed`.
- Formal TSUBAME DeepSearch wrapper now defaults:
  - `DEEPSEARCH_REQUIRE_LIVE_SERPER=1`
  - `DEEPSEARCH_PROBE_LIVE_SERPER=1`
  - Without a real `SERPER_API_KEY`, it exits before starting training.

Verification:

```bash
bash -n scripts/deepsearch_train.sh scripts/tsubame/deepsearch_repro_gpu1x8_wandb.sh
python3 -m py_compile verl_tool/servers/tools/google_search.py
rsync -av verl_tool/servers/tools/google_search.py scripts/deepsearch_train.sh scripts/tsubame/deepsearch_repro_gpu1x8_wandb.sh tsubame:/work/1/ua04001/projects/selective-agentRL/ --relative
ssh tsubame 'cd /work/1/ua04001/projects/selective-agentRL && bash -n scripts/deepsearch_train.sh scripts/tsubame/deepsearch_repro_gpu1x8_wandb.sh && /work/1/ua04001/conda/envs/verltool/bin/python -m py_compile verl_tool/servers/tools/google_search.py'
ssh tsubame 'cd /work/1/ua04001/projects/selective-agentRL && /work/1/ua04001/conda/envs/verltool/bin/python <cache-env-unit-test>'
ssh tsubame 'cd /work/1/ua04001/projects/selective-agentRL && set +e; PYTHON_BIN=/work/1/ua04001/conda/envs/verltool/bin/python DATA_DIR=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/data/deepsearch TRAIN_DATA=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/data/deepsearch/hard_search_1k.parquet MODEL_PATH=Qwen/Qwen3-8B PRINT_CONFIG_ONLY=1 DEEPSEARCH_REQUIRE_LIVE_SERPER=1 SERPER_API_KEY=cache-only-dummy scripts/deepsearch_train.sh; echo exit_code=$?'
```

Observed verification results:

```text
TSUBAME syntax/py_compile: passed
cache env unit test: Loaded 5 cache entries; retained 5 in memory; cached query returned page result
dummy-key formal guard: exit_code=1, message says real SERPER_API_KEY is required
```

Next safe action:

- Do not submit a new formal VT-DeepSearch run until a real `SERPER_API_KEY` is available on TSUBAME or the user explicitly approves a cache-only diagnostic run with the known limitation.
- After key is available, run a short DeepSearch preflight/smoke and inspect trajectory dump for nonzero page-result search observations before any `node_f=2` formal rerun.
