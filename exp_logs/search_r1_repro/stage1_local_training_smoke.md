# Search-R1 / VerlTool Local Training Smoke

Date: 2026-06-29 JST
Workspace: `/data1/sasya/project/selective-agentRL`

## Purpose

Verify that the local env can run the Search-R1 / VerlTool training path end-to-end before moving real runs to TSUBAME.

This is a smoke test only. It is not a baseline result.

## Script Added

`scripts/search_r1_local_smoke.sh`

The script does not modify framework code. It is a local wrapper based on the Search-R1 README and `examples/train/search_r1/train_7b.sh`, with resource reductions for this machine:

- Existing retriever expected at `http://127.0.0.1:8001/retrieve`.
- Starts a temporary `search_retrieval` tool server.
- Runs `verl_tool.trainer.main_ppo` for 1 training step.
- Cleans up the temporary tool server on exit.
- Leaves retriever lifecycle external to avoid repeatedly loading the 61 GiB FAISS index.

## Environment Fix

First smoke attempt:

```bash
RUN_STAMP=20260629_0355_local LOG_DIR=/data1/sasya/project/selective-agentRL/exp_logs/search_r1_repro \
  stdbuf -oL -eL ./scripts/search_r1_local_smoke.sh \
  2>&1 | tee exp_logs/search_r1_repro/local_smoke_run_20260629_0355_local.log
```

Failed at import:

```text
ImportError: cannot import name 'AutoModelForVision2Seq' from 'transformers'
```

Cause:

- The initial editable install resolved `transformers==5.12.1`.
- Local `verl` imports `AutoModelForVision2Seq`, which is absent in transformers 5.x.
- Directly pinning the root `requirements.txt` value `transformers==4.51.3` would conflict with `vllm==0.11.0`, whose package metadata requires `transformers>=4.55.2`.

Fix applied:

```bash
uv pip install --python .venv/bin/python 'transformers>=4.55.2,<5'
```

Resolved versions:

- `transformers==4.57.6`
- `huggingface-hub==0.36.2`
- `vllm==0.11.0`
- `torch==2.8.0+cu128`

Sanity checks passed:

- `from transformers import AutoModelForVision2Seq`
- `import vllm, torch, verl, verl_tool`
- local model config/tokenizer load from `/data1/sasya/EasyEdit/hugging_cache/Qwen2.5-7B`

Snapshot:

- `exp_logs/search_r1_repro/pip_freeze_local_venv_after_transformers_fix.txt`

## Successful Smoke Command

Prerequisite retriever command used before the smoke:

```bash
export RETRIEVER_PORT=8001
stdbuf -oL -eL /data1/sasya/conda_envs/search-retriever/bin/python ./verl_tool/servers/tools/utils/retrieval_server.py \
  --index_path ./data/search_r1/retriever_index/e5_Flat.index \
  --corpus_path ./data/search_r1/retriever_index/wiki-18.jsonl \
  --topk 3 \
  --retriever_name e5 \
  --retriever_model intfloat/e5-base-v2 \
  --faiss_gpu 2>&1 | tee exp_logs/search_r1_repro/retrieval_server.log
```

Training smoke:

```bash
RUN_STAMP=20260629_0405_local LOG_DIR=/data1/sasya/project/selective-agentRL/exp_logs/search_r1_repro \
  stdbuf -oL -eL ./scripts/search_r1_local_smoke.sh \
  2>&1 | tee exp_logs/search_r1_repro/local_smoke_run_20260629_0405_local.log
```

Key settings:

- Model: `/data1/sasya/EasyEdit/hugging_cache/Qwen2.5-7B`
- GPUs: `CUDA_VISIBLE_DEVICES=0,1,2,3`
- Algorithm: `grpo`
- `data.train_batch_size=4`
- `actor_rollout_ref.rollout.n=2`
- Rollout batch: 8 prompts dispatched to 8 agent loop workers
- `actor_rollout_ref.actor.ppo_mini_batch_size=4`
- `actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1`
- `trainer.total_training_steps=1`
- `trainer.val_before_train=False`
- `trainer.logger=['console']`
- `data.max_prompt_length=2048`
- `data.max_response_length=512`
- `actor_rollout_ref.agent.max_turns=2`
- `actor_rollout_ref.rollout.max_num_seqs=16`
- `actor_rollout_ref.rollout.gpu_memory_utilization=0.4`
- Tool server URL during this run: `http://127.0.0.1:30090/get_observation`

## Results

The successful run reached:

- `[validate_config] All configuration checks passed successfully!`
- `Total training steps: 1`
- `Dispatching 8 prompts to 8 agent loop workers...`
- `Training Progress: 100%|...| 1/1`
- `Final validation metrics: None`

Selected metrics from step 1:

- `verl_tool/tool_call_success/mean=1.0`
- `verl_tool/valid_traj/mean=1.0`
- `verl_tool/valid_action/mean=0.875`
- `verl_tool/num_turns/mean=1.25`
- `critic/score/mean=0.0`
- `response_length/mean=499.125`
- `response_length/clip_ratio=0.875`
- `timing_s/gen=24.57509519578889`
- `timing_s/reward=0.17343838000670075`
- `timing_s/ref=23.005555177107453`
- `timing_s/update_actor=18.86232139589265`
- `timing_s/step=71.00847835326567`
- `perf/throughput=18.381607806132795`
- `perf/max_memory_allocated_gb=53.39409303665161`
- `perf/max_memory_reserved_gb=55.34375`
- `perf/cpu_memory_used_gb=174.40588760375977`

Output files:

- `exp_logs/search_r1_repro/local_smoke_run_20260629_0405_local.log`
- `exp_logs/search_r1_repro/local-smoke-search-r1-7b-20260629_0405_local.retriever_probe.json`
- `exp_logs/search_r1_repro/local-smoke-search-r1-7b-20260629_0405_local.tool_probe.json`
- `exp_logs/search_r1_repro/local-smoke-search-r1-7b-20260629_0405_local.tool_server.log`

## Cleanup

After the successful run:

- No `verl_tool.trainer.main_ppo` process remained.
- No temporary `verl_tool.servers.serve` / `tool_server` process remained.
- The local retriever server was stopped manually after verification.
- Port 8001 was released.
- GPU memory returned to 1 MiB per GPU.

## Notes Before Baseline Runs

- The smoke run used reduced lengths, batch size, and 1 step; do not compare its metrics to paper baselines.
- The smoke run used local 4 x RTX A6000 and a local model path, not TSUBAME.
- The base model produced zero EM reward in this tiny smoke sample, but tool-call plumbing succeeded.
- For real reproduction, use the official 7B/Search-R1 hyperparameters from `train_7b.sh` unless resource constraints require a documented change.
