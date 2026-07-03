# DeepSearch / VT-DeepSearch Reproduction Stage 1

Goal: prepare and validate the official VerlTool DeepSearch reproduction inputs before any training run.

Grounding checked on 2026-06-29 JST:

- Local official recipe README: `examples/train/deepsearch/README.md`.
- Local training recipes: `examples/train/deepsearch/train_8b.sh`, `examples/train/deepsearch/train_4b.sh`, `examples/train/deepsearch/eval.sh`.
- Local data script: `examples/data_preprocess/deepsearch.py`.
- Local tool implementation: `verl_tool/servers/tools/google_search.py`.
- Local reward implementation: `verl_tool/workers/reward_manager/deepsearch.py`.
- VerlTool paper: `docs/papers/verltool_2509.01055v1.pdf`, Appendix A.5 Agentic Web Search.
- TSUBAME runbook: `docs/tsubame_runbook.md`.
- Official Hugging Face dataset/model references:
  - `https://huggingface.co/datasets/VerlTool/deepsearch`
  - `https://huggingface.co/VerlTool/deepsearch-qwen_qwen3-8b-grpo-n16-b128-t1.0-lr1e-6-new_global_step_70`

## Paper / Recipe Summary

VT-DeepSearch is open-web question answering with real-time information retrieval and multi-step reasoning.

Paper Appendix A.5 says:

- Tool: Google Search API through SERPER with caching.
- Training data: 1K mixed examples from SimpleDeepSearcher and Web-Sailor, following Dong et al. (2025).
- Base model: Qwen3-8B.
- RL training uses returned snippets as content.
- Evaluation has two settings:
  - Snippet-only, aligned with RL training.
  - QwQ-32B, where a browser agent summarizes raw content from retrieved URLs.
- Reward: accuracy plus `+0.1` when the tool is called.

Local `train_8b.sh` defaults:

```text
model_name=Qwen/Qwen3-8B
reward_manager=deepsearch
rl_alg=grpo
n_gpus_per_node=8
n_nodes=1
n=16
batch_size=128
ppo_mini_batch_size=128
max_prompt_length=2048
max_response_length=8196
max_action_length=8196
max_obs_length=4096
max_turns=5
lr=1e-6
gpu_memory_utilization=0.6
do_offload=True
rollout_mode=async
tool_type=google_search,ipython_code
workers_per_tool=512
trainer.val_before_train=True
trainer.save_freq=10
trainer.test_freq=10
trainer.total_training_steps=100
trainer.project_name=deepsearch
trainer.logger=['console','wandb']
```

Local `eval.sh` defaults:

```text
model_name=VerlTool/deepsearch-qwen_qwen3-8b-grpo-n16-b128-t1.0-lr1e-6-new_global_step_70
n_gpus_per_node=4
n=16
batch_size=128
max_response_length=32768
max_action_length=16384
max_turns=10
trainer.total_training_steps=0
```

## Immediate Dependency Notes

- `SERPER_API_KEY` is required when the cache misses. It is not present in the current local shell.
- The README suggests downloading `google_search_cache.jsonl`.
- Current `GoogleSearchTool(process_snippets=False)` default path is `~/.verl_cache/google_search_basic_cache.jsonl`.
- Stage 1 therefore downloads the README cache and creates both:
  - `~/.verl_cache/google_search_cache.jsonl`
  - `~/.verl_cache/google_search_basic_cache.jsonl`
- This is an environment setup compatibility step, not a code modification.

## Stage 1 Data / Cache Job

Added:

```text
scripts/tsubame/prepare_deepsearch_data.sh
```

Purpose:

- Run on TSUBAME CPU resource, not login node.
- Generate parquet files from `VerlTool/deepsearch`.
- Download official `google_search_cache.jsonl`.
- Symlink cache to the filename current code actually reads.
- Print package versions, file sizes, parquet shapes, columns, and one sample row.

Expected outputs:

```text
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/data/deepsearch/hard_search_1k.parquet
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/data/deepsearch/gaia_test.parquet
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/data/deepsearch/hle_test.parquet
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/data/deepsearch/webwalker_test.parquet
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/data/deepsearch/xbench_test.parquet
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/cache/deepsearch/google_search_cache.jsonl
~/.verl_cache/google_search_basic_cache.jsonl
```

Submit command:

```bash
qsub -g tga-digitaltwin scripts/tsubame/prepare_deepsearch_data.sh
```

Result:

```text
job_id=8031501
resource=cpu_4=1
exit_status=0
log=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/deepsearch_data.8031501.log
```

Observed package versions:

```text
Python 3.10.20
datasets 5.0.0
huggingface_hub 0.36.2
pandas 2.3.3
pyarrow 24.0.0
```

Observed outputs:

```text
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/data/deepsearch/hard_search_1k.parquet        1071 rows
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/data/deepsearch/gaia_test.parquet              103 rows
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/data/deepsearch/hle_test.parquet               2096 rows
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/data/deepsearch/webwalker_test.parquet         200 rows
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/data/deepsearch/xbench_test.parquet            100 rows
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/cache/deepsearch/google_search_cache.jsonl     about 383 MiB
```

First train sample question:

```text
who illustrated the original winnie the pooh books
```

Ground truth:

```text
E. H. Shepard
```

## Stage 1 Tool Server Probes

Added:

```text
scripts/tsubame/deepsearch_tool_cache_probe.sh
scripts/tsubame/deepsearch_tool_direct_probe.sh
```

Purpose:

- Validate `google_search` cache-only behavior without a real `SERPER_API_KEY`.
- Validate the Python tool path before any GPU training smoke.
- Keep this on TSUBAME `cpu_4=1`; no training, model load, vLLM, or GPU use.

Important CLI finding:

```text
Remote fire version: 0.7.1
plain --tool_type google_search,ipython_code -> tuple ('google_search', 'ipython_code')
--tool_type '"google_search,ipython_code"' -> str 'google_search,ipython_code'
```

Current `verl_tool.servers.serve` writes `tool_type` into `os.environ["VT_TOOL_TYPE"]`, so the tuple form fails before backend startup. Any wrapper using `serve.py` with comma-separated tools must preserve `tool_type` as a string or change the launcher code after checking the official/community recommended fix.

Router probe attempts:

```text
job_id=8031514
script=scripts/tsubame/deepsearch_tool_cache_probe.sh
resource=cpu_4=1
status=failed
reason=Fire parsed google_search,ipython_code as tuple; serve.py attempted to assign tuple to os.environ.
log=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/deepsearch_tool_probe.8031514.log

job_id=8031518
script=scripts/tsubame/deepsearch_tool_cache_probe.sh
resource=cpu_4=1
status=failed
reason=Ray initialization failed before hidepid compatibility patch was applied to tool server process.
log=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/deepsearch_tool_probe.8031518.log

job_id=8031525
script=scripts/tsubame/deepsearch_tool_cache_probe.sh
resource=cpu_4=1
status=deleted after diagnosis
reason=hidepid patch worked and local Ray started, but outer use_ray=True path did not reach backend startup in the probe window.
log=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/deepsearch_tool_probe.8031525.log

job_id=8031553
script=scripts/tsubame/deepsearch_tool_cache_probe.sh
resource=cpu_4=1
status=failed
reason=serve.py fixed 60s backend health timeout fired before combined google_search,ipython_code backend finished initializing.
details=google_search initialized at about 37s; ipython_code started local Ray at about 52s; router killed backend at 60s.
log=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/deepsearch_tool_probe.8031553.log
exit_status=1
```

Direct tool probes:

```text
job_id=8031564
script=scripts/tsubame/deepsearch_tool_direct_probe.sh
resource=cpu_4=1
DEEPSEARCH_TOOL_TYPE=google_search
status=passed
exit_status=0
log=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/deepsearch_tool_direct.8031564.log
server_log=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/tmp/deepsearch_tool_direct/8031564.server.log
result=cache-only query returned valid search results; no SERPER failure.

job_id=8031563
script=scripts/tsubame/deepsearch_tool_direct_probe.sh
resource=cpu_4=1
DEEPSEARCH_TOOL_TYPE=ipython_code
status=failed
exit_status=1
log=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/deepsearch_tool_direct.8031563.log
server_log=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/tmp/deepsearch_tool_direct/8031563.server.log
reason=server never reached /health in 300s; it stopped after local Ray started and appeared stuck in Ray core worker registration.

job_id=8031578
script=scripts/tsubame/deepsearch_tool_direct_probe.sh
resource=cpu_4=1
DEEPSEARCH_TOOL_TYPE=python_code
status=passed
exit_status=0
log=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/deepsearch_tool_direct.8031578.log
server_log=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/tmp/deepsearch_tool_direct/8031578.server.log
result=<python>print(2 + 2)</python> returned valid output.

job_id=8032862
script=scripts/tsubame/deepsearch_tool_direct_probe.sh
resource=cpu_4=1
DEEPSEARCH_TOOL_TYPE=ipython_code
DEEPSEARCH_PRESTART_RAY=1
DEEPSEARCH_RAY_NUM_CPUS=4
status=passed
exit_status=0
wallclock=66.351s
maxvmem=1.117T
log=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/deepsearch_tool_direct.8032862.log
server_log=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/tmp/deepsearch_tool_direct/8032862.server.log
result=prestarted local Ray with explicit num_cpus/temp-dir and RAY_ADDRESS; ipython_code server reached /health and <python>print(2 + 2)</python> returned valid output.

job_id=8032872
script=scripts/tsubame/deepsearch_tool_direct_probe.sh
resource=cpu_4=1
DEEPSEARCH_TOOL_PRESET=google_ipython
DEEPSEARCH_TOOL_TYPE=google_search,ipython_code
DEEPSEARCH_PRESTART_RAY=1
DEEPSEARCH_RAY_NUM_CPUS=4
status=passed
exit_status=0
wallclock=93.984s
maxvmem=1.104T
log=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/deepsearch_tool_direct.8032872.log
server_log=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/tmp/deepsearch_tool_direct/8032872.server.log
result=prestarted local Ray; combined official DeepSearch tools reached /health; google_search cache query valid; ipython_code request valid.
```

Router fallback probes:

```text
job_id=8031591
script=scripts/tsubame/deepsearch_tool_cache_probe.sh
resource=cpu_4=1
intended=google_search,python_code
actual=google_search
status=passed for google_search only
exit_status=0
reason=qsub -v uses comma as an environment-variable separator, so DEEPSEARCH_TOOL_TYPE=google_search,python_code was truncated to google_search.
log=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/deepsearch_tool_probe.8031591.log

job_id=8031592
script=scripts/tsubame/deepsearch_tool_cache_probe.sh
resource=cpu_4=1
DEEPSEARCH_TOOL_PRESET=google_python
DEEPSEARCH_TOOL_TYPE=google_search,python_code
status=passed
exit_status=0
log=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/deepsearch_tool_probe.8031592.log
server_log=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/tmp/deepsearch_tool_probe/8031592/tool_server_backend_0.log
result=serve.py router became healthy; google_search cache query valid; python_code request valid.
```

Current interpretation:

- `google_search` with official cache is usable on TSUBAME.
- `python_code` is usable on TSUBAME.
- `ipython_code` with direct in-process `ray.init()` is not usable in the short CPU probe on TSUBAME; it blocks during Ray core worker setup.
- `ipython_code` is usable when a local Ray runtime is prestarted with explicit `--num-cpus`, `--temp-dir`, `--include-dashboard=false`, and `RAY_ADDRESS`.
- Official 8B recipe uses `google_search,ipython_code`, while local `train_4b.sh` and `eval.sh` use `google_search,python_code`.
- Using `python_code` for a smoke run is a practical diagnostic fallback, but it is a deviation from the official 8B recipe and must be recorded as such.
- `serve.py` plus `google_search,python_code` is verified as a workable launcher path for smoke jobs.
- `google_search,ipython_code` is verified in direct tool-server mode with prestarted Ray, so the official 8B tool combo is no longer blocked at the tool level.
- Do not use `qsub -v DEEPSEARCH_TOOL_TYPE=google_search,python_code` or `google_search,ipython_code`; use `DEEPSEARCH_TOOL_PRESET=google_python` / `google_ipython` or another no-comma wrapper variable.

Next steps before GPU training:

1. Add prestarted-Ray support to the DeepSearch GPU smoke launcher without changing core training/tool code.
2. Submit a minimal GPU training smoke with `google_search,ipython_code`.
3. If the official 8B small-step smoke passes, use the same launcher pattern for the formal 8B 100-step reproduction.
