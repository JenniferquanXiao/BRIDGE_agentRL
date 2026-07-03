# Search-R1 / VerlTool Local Bootstrap Log

Date: 2026-06-29 JST
Workspace: `/data1/sasya/project/selective-agentRL`

## Guardrails

- Follow `AGENT.md`: read the paper, official README, and current runbook before running or changing code.
- Record all commands, hyperparameters, settings, and environment changes.
- Do not run `examples/train/search_r1/train_7b.sh` unmodified because it hard-codes a foreign retriever Python path.
- Do not rely on memory for framework behavior; check local source or official/community guidance first.

## Source Context Read

- Paper PDF: `docs/papers/verltool_2509.01055v1.pdf`
- Plan: `docs/plans/plans_1.md`
- Official/local README snapshot: `exp_logs/search_r1_repro/search_r1_README.snapshot.md`
- Runbook: `docs/tsubame_runbook.md`
- Script snapshots:
  - `exp_logs/search_r1_repro/train_7b.snapshot.sh`
  - `exp_logs/search_r1_repro/train_3b.snapshot.sh`
  - `exp_logs/search_r1_repro/search_r1_preprocess.snapshot.py`

## Local Environment

Training/test env:

```bash
uv venv .venv --python 3.10
uv pip install --python .venv/bin/python -e verl
uv pip install --python .venv/bin/python -e ".[vllm,acecoder,torl,search_tool]"
uv pip install --python .venv/bin/python "flash-attn==2.8.3" --no-build-isolation
```

Sanity:

- Python: 3.10.19
- Torch: 2.8.0+cu128
- CUDA visible: 4 x RTX A6000
- `verl`: 0.7.0.dev
- `verl_tool`: import OK
- `vllm`: 0.11.0
- `flash_attn`: 2.8.3
- `transformers`: initially resolved to 5.12.1; later fixed to 4.57.6 for training compatibility, see `exp_logs/search_r1_repro/stage1_local_training_smoke.md`.

Snapshots:

- `exp_logs/search_r1_repro/python_version_local_venv.txt`
- `exp_logs/search_r1_repro/pip_freeze_local_venv_after_flash_attn.txt`
- `exp_logs/search_r1_repro/local_venv_notes.txt`

Retriever env:

```bash
/home/sasya/miniconda3/condabin/conda create -p /data1/sasya/conda_envs/search-retriever python=3.10
/home/sasya/miniconda3/condabin/conda install -p /data1/sasya/conda_envs/search-retriever -c pytorch -c nvidia faiss-gpu=1.8.0 -y
/data1/sasya/conda_envs/search-retriever/bin/python -m pip install transformers datasets fastapi numpy torch uvicorn
```

Sanity:

- Python: 3.10.20
- FAISS: 1.8.0, `faiss.get_num_gpus() == 4`
- Torch: 2.12.1+cu130, CUDA available
- `transformers`: 5.12.1
- `datasets`: 5.0.0

Snapshots:

- `exp_logs/search_r1_repro/python_version_search_retriever.txt`
- `exp_logs/search_r1_repro/pip_freeze_search_retriever.txt`
- `exp_logs/search_r1_repro/conda_list_search_retriever.txt`
- `exp_logs/search_r1_repro/retriever_env_notes.txt`

## Data

Retriever index/corpus command:

```bash
.venv/bin/python ./verl/examples/sglang_multiturn/search_r1_like/local_dense_retriever/download.py --save_path ./data/search_r1/retriever_index
cat ./data/search_r1/retriever_index/part_* > ./data/search_r1/retriever_index/e5_Flat.index
gzip -d ./data/search_r1/retriever_index/wiki-18.jsonl.gz
```

Outputs:

- `data/search_r1/retriever_index/e5_Flat.index` (~61 GiB)
- `data/search_r1/retriever_index/wiki-18.jsonl` (~14 GiB)
- Download log: `exp_logs/search_r1_repro/download_retriever_index.log`

Training data command:

```bash
.venv/bin/python examples/data_preprocess/search_r1.py --local_dir ./data/search_r1/training_data --prefix_type search_r1
```

Outputs:

- `data/search_r1/training_data/train.parquet`: 169,615 rows, 6 columns
- `data/search_r1/training_data/test.parquet`: 51,713 rows, 6 columns
- Preprocess log: `exp_logs/search_r1_repro/preprocess_search_r1.log`

## Retriever Server Smoke Test

Command:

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

Observed:

- Server generated the HF `datasets` cache over 21,015,324 wiki examples.
- Server bound to `0.0.0.0:8001`.
- Active retriever process during this log: PID 3796877.

Direct request:

```bash
curl -sS --max-time 120 -X POST http://127.0.0.1:8001/retrieve \
  -H 'Content-Type: application/json' \
  -d '{"queries":["Who wrote the novel 1984?"],"topk":3,"return_scores":true}' \
  -o exp_logs/search_r1_repro/retrieval_curl_test.json \
  -w 'http_code=%{http_code}\ntime_total=%{time_total}\nsize_download=%{size_download}\n'
```

Result:

- HTTP 200
- `time_total=0.905474`
- Returned 3 documents with scores.
- Response saved in `exp_logs/search_r1_repro/retrieval_curl_test.json`.

## VerlTool Search Tool Smoke Test

Command:

```bash
export RETRIEVER_URL=http://127.0.0.1:8001/retrieve
export RETRIEVER_TOPK=3
export RETRIEVER_TIMEOUT=120
stdbuf -oL -eL .venv/bin/python -m verl_tool.servers.serve \
  --tool_type search_retrieval \
  --host 127.0.0.1 \
  --port 5000 \
  --workers_per_tool 1 \
  --request_timeout 180 \
  --log_level info \
  --log_directory exp_logs/search_r1_repro/tool_server_logs \
  2>&1 | tee exp_logs/search_r1_repro/tool_server_search_retrieval.log
```

Observed:

- The CLI automatically raised `uvi_workers` to 4 and `router_workers` to 8 because default `max_concurrent_requests=1024`.
- The router bound to `127.0.0.1:5000`.

Request:

```bash
curl -sS --max-time 120 -X POST http://127.0.0.1:5000/get_observation \
  -H 'Content-Type: application/json' \
  -d '{"trajectory_ids":["smoke-search-r1-001"],"actions":["<search>Who wrote the novel 1984?</search>"],"extra_fields":[{}]}' \
  -o exp_logs/search_r1_repro/tool_server_get_observation_smoke.json \
  -w 'http_code=%{http_code}\ntime_total=%{time_total}\nsize_download=%{size_download}\n'
```

Result:

- HTTP 200
- `time_total=0.211715`
- Response had `valids=[true]`, `dones=[false]`, and an `<information>...</information>` observation.
- Response saved in `exp_logs/search_r1_repro/tool_server_get_observation_smoke.json`.
- The temporary tool server was stopped after the smoke test.

## Current Known Risks

- Root `requirements.txt` pins an older stack than the resolved local official install path. This is recorded and must be considered before comparing local vs cluster results.
- `vllm==0.11.0` requires `transformers>=4.55.2`, while this repo's training import is incompatible with transformers 5.x. The local smoke env now pins `transformers>=4.55.2,<5`, resolved as 4.57.6.
- `train_7b.sh` expects 8 GPUs and has a hard-coded retriever interpreter path; use an adapted script or explicit command wrapper.
- The retriever server is expensive to load from scratch because it builds/reads the HF datasets cache for the full wiki corpus.
- Do not run heavy training on the login environment; TSUBAME runs must go through scheduled jobs per `docs/tsubame_runbook.md`.
