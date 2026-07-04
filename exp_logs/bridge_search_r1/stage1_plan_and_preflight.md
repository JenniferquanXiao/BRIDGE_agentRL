# BRIDGE / Search-R1 7B Preparation

Date: 2026-07-02 JST

Goal: prepare the Search-R1 7B BRIDGE run and the immediately related Search-R1 baselines/ablations. DeepSearch and SQL are out of scope for this stage.

## Grounding Read Before Preparation

- Project rules: `AGENT.md`.
- Paper: `docs/papers/verltool_2509.01055v1.pdf`.
  - Table 5: VT-Search reports Search-R1 and VT-Search rows for `Qwen2.5-7B`.
  - Appendix A.2: Search uses E5 retriever + FAISS over 2018 Wikipedia; reward is answer accuracy / exact match.
  - Appendix A.7 / Table 9: VT-Search training-side settings are rollout batch 512, n=16, gradient batch 64, temperature 1.0, top-p 1.0, LR 1e-6, val temperature 0.0, val top-p 1.0, max turns 2, prompt/response/action/obs 4096/4096/2048/1024.
- Official Search-R1 recipe: `examples/train/search_r1/README.md` and `examples/train/search_r1/train_7b.sh`.
- Bilevel implementation/readme: `verl_tool/bilevel_rag/README.md`.
- Bilevel final summary from remote sync: `implementation-readmes/bilevel-rag-final-experiment-summary.md`.
- TSUBAME runbook: `docs/tsubame_runbook.md`.

## Remote Sync

Fetched and fast-forwarded local `main` from `e4567f3` to `d5de721`.

The remote update added:

- `implementation-readmes/bilevel-rag-final-experiment-summary.md`
- `verl_tool/bilevel_rag/scripts/baseline_rag_before_rl.sh`
- `verl_tool/bilevel_rag/scripts/baseline_rl_before_rag.sh`
- support in bilevel trainer/updater for fixed/frozen eta/theta baseline phases
- `visualization/loss_landscape/`

No direct path conflict with existing local experiment scripts/docs was detected before fast-forward.

## Current TSUBAME State

Checked with `qstat` on 2026-07-02 13:35 JST:

- Search-R1 resume job `8045291` is running on `node_f=2`, started 2026-07-02 10:14:42 JST.
- The remote repo under `/work/1/ua04001/projects/selective-agentRL` exists but is an rsync working tree without `.git`.
- Required Search-R1 data exist under `/gs/bs/tga-digitaltwin/sasya/selective-agentRL/data/search_r1/`:
  - retriever index `e5_Flat.index`, about 61 GB
  - corpus `wiki-18.jsonl`, about 14 GB
  - train parquet, about 339 MB
  - test parquet, about 69 MB
- Conda env entrypoints exist:
  - `/work/1/ua04001/conda/envs/verltool/bin/python`
  - `/work/1/ua04001/conda/envs/search-retriever/bin/python`

Do not submit the BRIDGE `node_f=2` formal job until we decide how to avoid interfering with the running Search-R1 resume and until the BRIDGE preflight passes.

## Code/Launcher Changes Prepared

Changed `verl_tool/bilevel_rag/scripts/train_search_r1_3b_bilevel.sh`:

- Added `BILEVEL_RETRIEVER_FAISS_GPU`, default `1`, to keep formal behavior unchanged while allowing CPU-FAISS startup smoke on `gpu_1=8`.
- Added `BILEVEL_TOOL_WORKERS` / `TOOL_WORKERS`, default `8`.
- Added retriever health + retrieval probe before trainer startup.
- Added tool-server health + `get_observation` probe before trainer startup.

Rationale:

- Search-R1 official README exposes GPU FAISS as an optional `--faiss_gpu` flag.
- Existing Search-R1 TSUBAME wrapper already uses explicit retriever/tool probes before training; this is the mature local pattern for avoiding expensive failed jobs.

New TSUBAME scripts:

- `scripts/tsubame/bridge_search_r1_env_check.sh`
  - `gpu_1=1`, no training/model load.
  - Checks bash syntax, data paths, Python deps, and py_compile for bilevel modules.
- `scripts/tsubame/bridge_search_r1_gpu1x8_wandb.sh`
  - generic multi-host Ray wrapper.
  - Defaults to `gpu_1=8` and `BILEVEL_RETRIEVER_FAISS_GPU=0` because `gpu_1=N` exposes one GPU per host.
- `scripts/tsubame/bridge_search_r1_nodef2_preflight1_wandb.sh`
  - `node_f=2`, 1 training step, GPU FAISS, reduced batch/n.
- `scripts/tsubame/bridge_search_r1_nodef2_formal200_wandb.sh`
  - `node_f=2`, 200 steps, GPU FAISS, paper-aligned Search-R1 7B training side.

Static checks run locally:

```bash
bash -n \
  verl_tool/bilevel_rag/scripts/train_search_r1_3b_bilevel.sh \
  scripts/tsubame/bridge_search_r1_gpu1x8_wandb.sh \
  scripts/tsubame/bridge_search_r1_nodef2_preflight1_wandb.sh \
  scripts/tsubame/bridge_search_r1_nodef2_formal200_wandb.sh \
  scripts/tsubame/bridge_search_r1_env_check.sh

python3 -m py_compile \
  verl_tool/bilevel_rag/retrieval/server.py \
  verl_tool/bilevel_rag/tool_server/server.py \
  verl_tool/bilevel_rag/tool_server/search_retrieval.py \
  verl_tool/bilevel_rag/trainer/main_ppo.py \
  verl_tool/bilevel_rag/trainer/ray_trainer.py \
  verl_tool/bilevel_rag/eta/updater.py \
  verl_tool/bilevel_rag/eta/query_encoder.py
```

Both checks passed locally.

Local pytest attempt:

```bash
python3 -m pytest -q \
  verl_tool/bilevel_rag/tests/test_eta_checkpoint.py \
  verl_tool/bilevel_rag/tests/test_theta_payload.py \
  verl_tool/bilevel_rag/tests/test_events.py \
  verl_tool/bilevel_rag/tests/test_losses.py
```

Result: not a valid code test. System Python is Python 3.12 and lacks `torch`, so pytest failed during collection with `ModuleNotFoundError: No module named 'torch'`.

Second attempt:

```bash
.venv/bin/python -m pytest -q ...
```

Result: not run because `.venv` lacks `pytest`. `.venv` can import `torch 2.8.0+cu128`, but this local env is not the formal TSUBAME runtime. Use TSUBAME env check job `8053255` as the authoritative dependency check.

## Local Link Smoke

Date: 2026-07-02 JST

Motivation: TSUBAME `gpu_1=1` env check job `8053255` was still queued, so we tested all local pieces that do not require the production GPU/vLLM training path.

Local constraints:

- `nvidia-smi` failed locally because the NVIDIA driver was not available, so no local GPU/vLLM training smoke was attempted.
- CPU memory is sufficient (`755 GiB` total, about `745 GiB` available at check time).
- Local Search-R1 data exist under `data/search_r1`, including full `e5_Flat.index` and `wiki-18.jsonl`, but this smoke intentionally used a tiny synthetic index to avoid loading the full 61 GB FAISS index.

Local test env:

```text
Python: .venv/bin/python
datasets==5.0.0
faiss-cpu==1.14.3
fastapi==0.138.1
numpy==2.2.6
peft==0.19.1
pytest==9.1.1
ray==2.55.1
torch==2.8.0
transformers==4.57.6
uvicorn==0.49.0
vllm==0.11.0
```

Local environment edits:

```bash
uv pip install --python .venv/bin/python 'faiss-cpu==1.8.0' pytest
uv pip install --python .venv/bin/python --upgrade faiss-cpu
```

Reason: `.venv` had PEFT/Transformers/Torch but no FAISS or pytest. `faiss-cpu==1.8.0` was incompatible with `.venv` NumPy 2.2.6, so it was upgraded to `faiss-cpu==1.14.3`.

Unit tests:

```bash
.venv/bin/python -m pytest -q \
  verl_tool/bilevel_rag/tests/test_eta_checkpoint.py \
  verl_tool/bilevel_rag/tests/test_theta_payload.py \
  verl_tool/bilevel_rag/tests/test_events.py \
  verl_tool/bilevel_rag/tests/test_losses.py
```

Initial result after enabling FAISS: 19 passed, 2 failed. Both failures were in `test_eta_checkpoint.py`; the fake `make_manager()` fixture bypassed `BilevelEtaManager.__init__` and did not define schedule/normalization attributes added by the remote sync.

Fix applied:

- `verl_tool/bilevel_rag/tests/test_eta_checkpoint.py`: added missing fixture attributes matching production `BilevelEtaManager.__init__`.

Rerun result:

```text
21 passed in 4.92s
```

Tiny local retriever assets:

```text
exp_logs/bridge_search_r1/local_smoke/tiny_e5.index
exp_logs/bridge_search_r1/local_smoke/tiny_wiki.jsonl
```

Generation command:

```bash
.venv/bin/python - <<'PY'
from pathlib import Path
import json
import numpy as np
import faiss
from transformers import AutoConfig

root = Path('exp_logs/bridge_search_r1/local_smoke')
root.mkdir(parents=True, exist_ok=True)
model = '/data1/sasya/huggingface/hub/models--intfloat--e5-base-v2/snapshots/f52bf8ec8c7124536f0efb74aca902b2995e5bcd'
config = AutoConfig.from_pretrained(model, local_files_only=True)
dim = int(config.hidden_size)
rng = np.random.default_rng(20260702)
vecs = rng.normal(size=(4, dim)).astype('float32')
faiss.normalize_L2(vecs)
index = faiss.IndexFlatIP(dim)
index.add(vecs)
faiss.write_index(index, str(root / 'tiny_e5.index'))

docs = [
    {'id': 'doc-george-orwell', 'title': 'George Orwell', 'text': 'George Orwell wrote the dystopian novel 1984.'},
    {'id': 'doc-paris', 'title': 'Paris', 'text': 'Paris is the capital city of France.'},
    {'id': 'doc-e5', 'title': 'E5 Retriever', 'text': 'E5 is a text embedding model used for dense retrieval.'},
    {'id': 'doc-faiss', 'title': 'FAISS', 'text': 'FAISS is a library for efficient similarity search over vectors.'},
]
with open(root / 'tiny_wiki.jsonl', 'w', encoding='utf-8') as f:
    for doc in docs:
        f.write(json.dumps(doc, ensure_ascii=True) + '\n')
PY
```

Retriever server smoke:

```bash
CUDA_VISIBLE_DEVICES= \
HF_HOME=/data1/sasya/huggingface \
TRANSFORMERS_OFFLINE=1 \
PYTHONPATH=$PWD \
.venv/bin/python -m verl_tool.bilevel_rag.retrieval.server \
  --index_path exp_logs/bridge_search_r1/local_smoke/tiny_e5.index \
  --corpus_path exp_logs/bridge_search_r1/local_smoke/tiny_wiki.jsonl \
  --retriever_model /data1/sasya/huggingface/hub/models--intfloat--e5-base-v2/snapshots/f52bf8ec8c7124536f0efb74aca902b2995e5bcd \
  --eta_adapter_path exp_logs/bridge_search_r1/local_smoke/missing_eta_latest \
  --topk 4 \
  --q_temperature 0.4 \
  --host 127.0.0.1 \
  --port 18002
```

Checks:

- `/health` returned `{"status":"healthy","adapter_version":"initial"}`.
- `/retrieve` returned Search-R1-compatible `result` with enriched `contents`, `score`, `rank`, `doc_id`, `faiss_index`, and `retriever_logprob`.
- Probe output: `exp_logs/bridge_search_r1/local_smoke/retrieve_probe.json`.

Tool server smoke:

```bash
PYTHONPATH=$PWD \
RETRIEVER_TIMEOUT=30 \
.venv/bin/python -m verl_tool.bilevel_rag.tool_server.server \
  --host 127.0.0.1 \
  --port 18003 \
  --workers_per_tool 2 \
  --retriever_url http://127.0.0.1:18002/retrieve \
  --topk 2 \
  --internal_topk 3
```

Probe:

```bash
curl -fsS -X POST http://127.0.0.1:18003/get_observation \
  -H 'Content-Type: application/json' \
  -d '{"trajectory_ids":["local-bridge-smoke-1"],"actions":["<search>Who wrote the novel 1984?</search>"],"extra_fields":[{"question":"Who wrote the novel 1984?","ground_truth":["George Orwell"],"bilevel_prefix_text":"Question: Who wrote the novel 1984?\n<think>Need to search.\n"}],"is_last_step":[false]}'
```

Result:

- `success=true`
- `valids=[true]`
- observation contains visible top-2 `<information>...</information>`
- `bilevel_events[0]` contains internal top-3 candidates with query, prefix text, gold answer, doc ids, FAISS ids, scores, and old logprobs.
- Probe output: `exp_logs/bridge_search_r1/local_smoke/tool_probe.json`.

Eta update + retriever reload smoke:

```bash
CUDA_VISIBLE_DEVICES= \
HF_HOME=/data1/sasya/huggingface \
TRANSFORMERS_OFFLINE=1 \
PYTHONPATH=$PWD \
.venv/bin/python - <<'PY'
# Loaded the event from tool_probe.json, built one BilevelEvent, then called:
# BilevelEtaManager.update([event], theta_logp_rows=torch.tensor([-0.2, -1.1, -2.0]), global_step=1, is_last_step=True)
# Config used the tiny index, local E5 snapshot, eta_rl_weight=0.8, retriever_rl_credit=posterior_topk, q_temperature=0.4, posterior_temperature=0.5, reload_url=http://127.0.0.1:18002/reload_adapter.
PY
```

Result:

- Metrics were produced, including `bilevel/eta_loss`, `bilevel/eta_marginal_loss`, `bilevel/eta_rl_loss`, posterior metrics, `bilevel/internal_topk=3`, and `bilevel/eta_update_skipped=0`.
- Runtime adapter saved at `exp_logs/bridge_search_r1/local_smoke/runtime/eta_latest`.
- Eta checkpoint saved at `exp_logs/bridge_search_r1/local_smoke/checkpoints/global_step_1/eta`.
- Retriever `/reload_adapter` succeeded; `/health` then returned `adapter_version=global_step_1`.
- Retrieve after reload succeeded and included `adapter_version=global_step_1`.
- Logs/outputs:
  - `exp_logs/bridge_search_r1/local_smoke/eta_update_probe.log`
  - `exp_logs/bridge_search_r1/local_smoke/retrieve_after_eta_update.json`

Trainer entry import smoke:

```bash
CUDA_VISIBLE_DEVICES= PYTHONPATH=$PWD .venv/bin/python - <<'PY'
import importlib
for name in [
    'verl_tool.bilevel_rag.trainer.main_ppo',
    'verl_tool.bilevel_rag.trainer.ray_trainer',
    'verl_tool.bilevel_rag.workers.fsdp_workers',
    'verl_tool.bilevel_rag.agent_loop.verltool_agent_loop',
]:
    importlib.import_module(name)
    print('import ok', name)
PY
```

Result:

```text
import ok verl_tool.bilevel_rag.trainer.main_ppo
import ok verl_tool.bilevel_rag.trainer.ray_trainer
import ok verl_tool.bilevel_rag.workers.fsdp_workers
import ok verl_tool.bilevel_rag.agent_loop.verltool_agent_loop
```

Conclusion:

- Local BRIDGE non-training chain is functional through:

```text
E5 query encoder -> FAISS retriever -> BRIDGE tool server -> bilevel event -> eta update -> adapter save -> retriever reload -> retrieve with new adapter version
```

- Not tested locally:
  - GPU FAISS on the full 61 GB Search-R1 index, because local GPU driver is unavailable.
  - Ray/vLLM/FSDP 7B trainer execution, because local GPU driver is unavailable and this is meant for TSUBAME.

## Main BRIDGE Formal Configuration

Use `scripts/tsubame/bridge_search_r1_nodef2_formal200_wandb.sh`.

Core paper-aligned Search-R1 7B settings:

```text
MODEL_NAME=Qwen/Qwen2.5-7B
RL_ALG=grpo
TOTAL_TRAINING_STEPS=200
TRAIN_BATCH_SIZE=512
VAL_BATCH_SIZE=2048
ROLLOUT_N=16
PPO_MINI_BATCH_SIZE=64
PPO_MICRO_BATCH_SIZE_PER_GPU=1
LOGPROB_MICRO_BATCH_SIZE_PER_GPU=8
MAX_PROMPT_LENGTH=4096
MAX_RESPONSE_LENGTH=4096
MAX_ACTION_LENGTH=2048
MAX_OBS_LENGTH=1024
MAX_TURNS=2
TOPK=3
ACTOR_LR=1e-6
CRITIC_LR=1e-5
VAL_BEFORE_TRAIN=True
SAVE_FREQ=10
TEST_FREQ=20
```

BRIDGE settings:

```text
ETA_LR=5e-5
ETA_RL_WEIGHT=0.8
ETA_RL_WEIGHT_STAGE_STEPS=[]
ETA_RL_WEIGHT_VALUES=[0.8]
RETRIEVER_RL_CREDIT=posterior_topk
Q_TEMPERATURE=0.4
Q_TEMPERATURE_STAGE_STEPS=[]
Q_TEMPERATURE_VALUES=[0.4]
POSTERIOR_TEMPERATURE=0.5
POSTERIOR_TEMPERATURE_STAGE_STEPS=[]
POSTERIOR_TEMPERATURE_VALUES=[0.5]
INTERNAL_TOPK_STAGE_STEPS=[100]
INTERNAL_TOPK_VALUES=[10,20]
ETA_UPDATE_STAGE_STEPS=[25,100]
ETA_UPDATE_INTERVALS=[2,4,8]
THETA_LIKELIHOOD_MICRO_BATCH_SIZE=8
MAX_LIKELIHOOD_LENGTH=512
RETRIEVAL_AUDIT_FREQ=20
```

Resource/logging:

```text
Resource: node_f=2
Expected Ray GPUs: 8
Ray GPUs per host: 4
BILEVEL_RETRIEVER_FAISS_GPU=1
WANDB_ENTITY=team-sasya
WANDB_PROJECT=bridge_search_r1
```

## Baseline Templates

Decoupled-RAG:

```bash
ETA_RL_WEIGHT=0 ETA_RL_WEIGHT_VALUES='[0.0]' \
qsub -g tga-digitaltwin scripts/tsubame/bridge_search_r1_nodef2_formal200_wandb.sh
```

Decoupled-RL:

```bash
ETA_RL_WEIGHT=1 ETA_RL_WEIGHT_VALUES='[1.0]' RETRIEVER_RL_CREDIT=selected \
qsub -g tga-digitaltwin scripts/tsubame/bridge_search_r1_nodef2_formal200_wandb.sh
```

Code note: in `BilevelEtaManager.uses_theta_likelihood`, theta likelihood is skipped only for `eta_rl_weight=1.0` and `retriever_rl_credit=selected`. Keeping `posterior_topk` would make the RL-only loss use theta likelihood for posterior credit, so it is not the strict Decoupled-RL baseline.

RAG-then-RL:

- Upstream script exists at `verl_tool/bilevel_rag/scripts/baseline_rag_before_rl.sh`.
- It still defaults to `/ephemeral/quan` paths, so a TSUBAME wrapper is still required before formal use.
- Initial target from upstream summary: RAG-only eta for 20 steps, then fixed-eta RL to the 200-step comparison window.

## Next Steps

1. Rsync the updated source/scripts/docs to TSUBAME.
2. Submit `scripts/tsubame/bridge_search_r1_env_check.sh`.
3. If env check passes, submit fast `gpu_1=8` BRIDGE smoke with CPU FAISS.
4. If startup/training path passes, submit `node_f=2` 1-step preflight with GPU FAISS when resource timing is acceptable.
5. Submit formal 200-step BRIDGE only after the above are clean and after considering current Search-R1 resume job `8045291`.

## Env Check Submission

Synced BRIDGE-related files to TSUBAME:

```bash
rsync -az --relative \
  AGENT.md \
  docs/plans/plans.md \
  exp_logs/bridge_search_r1/ \
  implementation-readmes/bilevel-rag-final-experiment-summary.md \
  verl_tool/bilevel_rag/ \
  scripts/tsubame/bridge_search_r1_env_check.sh \
  scripts/tsubame/bridge_search_r1_gpu1x8_wandb.sh \
  scripts/tsubame/bridge_search_r1_nodef2_preflight1_wandb.sh \
  scripts/tsubame/bridge_search_r1_nodef2_formal200_wandb.sh \
  tsubame:/work/1/ua04001/projects/selective-agentRL/
```

Submitted env check:

```bash
ssh tsubame 'cd /work/1/ua04001/projects/selective-agentRL && qsub -g tga-digitaltwin scripts/tsubame/bridge_search_r1_env_check.sh'
```

Result:

```text
Job ID: 8053255
Job name: bridge_env
Resource: gpu_1=1
Submitted: 2026-07-02 13:45:01 JST
Log: /gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/bridge_search_r1_env_check.8053255.log
Initial state: queued/scheduling; log not created yet at first check.
```

Final result checked 2026-07-03 JST:

- The job started on an H100 node and printed valid `nvidia-smi`.
- It failed before trainer smoke with:

```text
ModuleNotFoundError: No module named 'faiss'
```

Root cause:

- BRIDGE trainer imports the eta updater, and the eta updater imports
  `FaissDocVectorStore`; therefore the training environment itself needs
  FAISS, even when the full retrieval service is separate.
- Existing TSUBAME `verltool` env has the training stack but no FAISS.
- Existing TSUBAME `search-retriever` env has FAISS/retrieval deps but is not
  the official VerlTool training env and lacks the full actor/critic stack.

Decision:

- Do not mutate `/work/1/ua04001/conda/envs/verltool` while Search-R1 resume
  job `8045291` is still running.
- Create a dedicated clone
  `/work/1/ua04001/conda/envs/verltool-bridge` and install FAISS there using
  the Search-R1 README's conda FAISS route.

## BRIDGE TSUBAME Env Setup

Date: 2026-07-03 JST

Prepared and synced:

- `scripts/tsubame/setup_bridge_verltool_env.sh`
- updated `scripts/tsubame/bridge_search_r1_env_check.sh`
- updated `scripts/tsubame/bridge_search_r1_gpu1x8_wandb.sh`

Setup script behavior:

```text
Resource: gpu_1=1
Base env: /work/1/ua04001/conda/envs/verltool
Bridge env: /work/1/ua04001/conda/envs/verltool-bridge
FAISS install: conda install -c pytorch -c nvidia faiss-gpu=1.8.0
Verification imports: datasets, faiss, peft, torch, transformers
Version snapshots: $LOG_ROOT/env/bridge_verltool_*.{txt,pip.freeze,conda.list}
```

Submission:

```bash
ssh tsubame 'cd /work/1/ua04001/projects/selective-agentRL && qsub -g tga-digitaltwin scripts/tsubame/setup_bridge_verltool_env.sh'
```

Result at 2026-07-03 05:16 JST:

```text
Job ID: 8057502
Job name: bridge_env_setup
Resource: gpu_1=1
State: running on r13n6
Log: /gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/bridge_env_setup.8057502.log
Current stage: cloning verltool -> verltool-bridge
Observed bridge env size: 2.6G and growing
```

Final result:

```text
failed=0
exit_status=1
ru_wallclock=1203.512
```

The env setup completed the clone and installed `faiss-gpu=1.8.0` through
the Search-R1 README-era conda route, but the verification import failed:

```text
ValueError: All ufuncs must have type `numpy.ufunc`.
```

The failure path was:

```text
peft -> transformers -> sklearn -> scipy.special
```

Follow-up `bridge_search_r1_env_check` job:

```text
Job ID: 8057536
Resource: gpu_1=1
failed=0
exit_status=1
ru_wallclock=132.016
Log: /gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/bridge_search_r1_env_check.8057536.log
```

It reproduced the same SciPy/NumPy import failure on a compute node.

Diagnosis:

- The base `verltool` env is a pip-heavy training env with
  `numpy==2.2.6`, `scipy==1.15.3`, `scikit-learn==1.7.2`, `torch==2.8.0`,
  `transformers==4.57.6`, and `peft==0.19.1`.
- Installing `faiss-gpu=1.8.0` by conda added conda numerical libraries
  including `numpy-base==1.26.4`, `blas/openblas/mkl`, `libfaiss`, and
  `faiss-gpu`. This mixed the pip training stack and conda numerical stack.
- The result is not a usable BRIDGE training env even though FAISS itself was
  placed in the env.

Grounding for next env attempt:

- Current upstream FAISS INSTALL recommends conda installs and lists current
  stable `faiss-cpu/faiss-gpu=1.14.3`; it also says `faiss-gpu` needs the
  `pytorch`, `nvidia`, and `conda-forge` channels for current dependencies.
- The official PyPI `faiss-cpu` package is available as `faiss-cpu==1.14.3`
  and worked in the local `.venv` with `numpy==2.2.6`; CPU FAISS exposes
  `faiss.get_num_gpus()` and returns `0`.

Decision for immediate TSUBAME smoke:

- Rebuild `/work/1/ua04001/conda/envs/verltool-bridge` as a clean clone of
  `verltool`.
- Install only CPU FAISS through pip:

```bash
python -m pip install --upgrade 'faiss-cpu==1.14.3'
```

- Use this env for the `gpu_1=8` startup smoke, which already sets
  `BILEVEL_RETRIEVER_FAISS_GPU=0` because `gpu_1=N` exposes one GPU per host.
- Do not treat this as the final GPU FAISS solution for the later `node_f=2`
  GPU-FAISS preflight/formal run.

Updated setup script:

```text
scripts/tsubame/setup_bridge_verltool_env.sh
BRIDGE_FAISS_FLAVOR=cpu           # default for gpu_1 smoke
BRIDGE_FAISS_FLAVOR=gpu-official  # current upstream FAISS conda route
BRIDGE_FAISS_FLAVOR=gpu-search-r1 # README-era faiss-gpu=1.8.0 route
BRIDGE_RESET_ENV=1                # safely reset only verltool-bridge* envs
```

Submitted reset CPU-FAISS setup:

```bash
ssh tsubame 'cd /work/1/ua04001/projects/selective-agentRL && qsub -g tga-digitaltwin -v BRIDGE_RESET_ENV=1,BRIDGE_FAISS_FLAVOR=cpu scripts/tsubame/setup_bridge_verltool_env.sh'
```

Result at 2026-07-03 05:40 JST:

```text
Job ID: 8057598
Job name: bridge_env_setup
Resource: gpu_1=1
State: running on r5n8
Log: /gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/bridge_env_setup.8057598.log
Observed stage: reset existing /work/1/ua04001/conda/envs/verltool-bridge
```

Final result:

```text
failed=0
exit_status=1
ru_wallclock=1071.572
Error: OSError: [Errno 122] Disk quota exceeded
```

The full clone still required too much `/work` quota and failed after writing a
partial 13G clone.

Lightweight overlay env fix:

- Updated `scripts/tsubame/setup_bridge_verltool_env.sh` to support
  `BRIDGE_ENV_MODE=venv-overlay`.
- New default BRIDGE runtime path:

```text
/work/1/ua04001/venvs/verltool-bridge
```

- Creation command is effectively:

```bash
/work/1/ua04001/conda/envs/verltool/bin/python -m venv --system-site-packages /work/1/ua04001/venvs/verltool-bridge
/work/1/ua04001/venvs/verltool-bridge/bin/python -m pip install --upgrade 'faiss-cpu==1.14.3'
```

- Setup also removes the failed partial clone
  `/work/1/ua04001/conda/envs/verltool-bridge` when
  `BRIDGE_RESET_ENV=1`.

Overlay setup result:

```text
Job ID: 8057601
Resource: gpu_1=1
failed=0
exit_status=0
ru_wallclock=209.390
Env size: 87M
Log: /gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/bridge_env_setup.8057601.log
```

Verified versions:

```text
datasets 5.0.0
faiss 1.14.3
faiss_gpus 0
peft 0.19.1
torch 2.8.0+cu128 cuda True 1
transformers 4.57.6
```

Env check with overlay:

```text
Job ID: 8057602
Resource: gpu_1=1
failed=0
exit_status=0
ru_wallclock=26.304
Log: /gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/bridge_search_r1_env_check.8057602.log
```

Verified imports:

```text
faiss 1.14.3 gpus 0
ray 2.55.1
torch 2.8.0+cu128 cuda True 1
vllm 0.11.0
verl_tool import ok
bridge env check passed
```

## gpu_1=8 BRIDGE Smoke

First attempt:

```text
Job ID: 8057603
Resource: gpu_1=8
Status: force-deleted
failed=100
exit_status=137
```

Reason:

- The original wrapper called `ray stop --force`.
- On shared `gpu_1` hosts, that can attempt to stop other Ray processes owned
  by the same user. The log showed unrelated Ray process paths.
- This run was stopped before training, then the wrapper was fixed.

Wrapper fix:

- Removed all `ray stop --force` calls.
- Default Ray port now derives from `JOB_ID` instead of always using `6379`.
- Cleanup now targets only this job's `$RAY_TMPDIR`, e.g.
  `/local/<JOB_ID>/ray`, through `pkill -f "$RAY_TMPDIR"`.

Second attempt:

```text
Job ID: 8057604
Resource: gpu_1=8
Run name: bridge-search-r1-7b-smoke-tsubame_8057604
RAY_PORT=37604
BILEVEL_RETRIEVER_FAISS_GPU=0
BRIDGE_VERLTOOL_ENV=/work/1/ua04001/venvs/verltool-bridge
Log: /gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/bridge_search_r1_gpu1x8_wandb.8057604.log
```

Status as of 2026-07-03 06:17 JST:

- Ray cluster reached `READY 8.0`.
- Import check passed: datasets, faiss CPU, peft, ray, torch, transformers,
  vLLM, `verl_tool`.
- Model and retriever snapshots were found in cache.
- Tool server health passed.
- Retriever `/health` passed.
- Retriever `/retrieve` passed.
- BRIDGE tool server `/get_observation` passed.
- Trainer/vLLM initialization started; log reached
  `Automatically detected platform cuda`.

Final result:

```text
failed=0
exit_status=1
ru_wallclock=782.498
maxvmem=18.031T
W&B: https://wandb.ai/team-sasya/bridge_search_r1/runs/zb9hlyxo
```

This run reached the actual rollout path:

- Train/val datasets loaded.
- `Total training steps: 1`.
- Actor/ref workers loaded `Qwen2.5-7B` and connected FSDP ranks.
- Tool server continued serving `/get_observation` requests.

Failure:

```text
ValueError: action_stop_tokens file not found: /local/8057604/tmp.usHNs7ky2A
```

Root cause:

- `verl_tool/bilevel_rag/scripts/train_search_r1_3b_bilevel.sh` created
  `action_stop_tokens_file` with plain `mktemp`, which used head-node local
  `/local/8057604`.
- Ray agent workers run on other `gpu_1` hosts and cannot see that file.

Fix:

- Updated `verl_tool/bilevel_rag/scripts/train_search_r1_3b_bilevel.sh`.
- It now supports `ACTION_STOP_TOKENS_FILE` / `ACTION_STOP_TOKENS_DIR`.
- Default generated stop-token file path is now under
  `${runtime_root}/runtime/action_stop_tokens.*`, which is shared in the
  TSUBAME wrapper because `BILEVEL_RUNTIME_ROOT` is under `/gs/bs/.../outputs`.
- Cleanup removes only the launcher-created stop-token file.

## TSUBAME BRIDGE Smoke Continuation

Date: 2026-07-03 JST.

The smoke sequence after job `8057604` was:

```text
8057636: gpu_1=8, full CPU FAISS/wiki corpus, shared stop-token fix present.
8057644: gpu_1=8, smaller smoke parquet and BLAS thread caps.
8057649: gpu_1=9, head excluded from GPU workers, full CPU FAISS/wiki corpus.
8057658: gpu_1=9, full CPU FAISS/wiki corpus, Ray object store capped to 8 GB/host.
8057666: gpu_1=9, tiny FAISS/corpus, invalid qsub env list value.
8057676: gpu_1=9, tiny FAISS/corpus, passed end-to-end.
```

Observed failures and fixes:

- `8057636` reached rollout, but the retriever process died during retrieval.
  Log contained:

```text
BLAS : Program is Terminated. Because you tried to allocate too many memory regions.
```

  Fix: the TSUBAME wrapper now exports BLAS/thread caps before Python imports:
  `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `GOTO_NUM_THREADS=1`,
  `MKL_NUM_THREADS=1`, `NUMEXPR_MAX_THREADS=1`, `BLIS_NUM_THREADS=1`,
  `VECLIB_MAXIMUM_THREADS=1`.

- `8057644` used small 16/8 smoke parquet, but still placed CPU FAISS,
  Ray head, TaskRunner, and one FSDP/vLLM worker on the same `gpu_1` host.
  It failed during worker initialization with `WorkerDict_0` / NCCL connection
  reset symptoms. This motivated excluding the head from GPU workers.

- `8057649` and `8057658` used `gpu_1=9`, `RAY_HEAD_NUM_GPUS=0`, and
  `RAY_EXCLUDE_HEAD_FROM_WORKERS=1`. They proved the full CPU retriever can
  serve rollout requests on TSUBAME: Ray reached `READY 8.0`, W&B started,
  `/retrieve` and `/get_observation` returned 200, and all 8 agent workers
  finished rollout tasks. Both still failed after rollout/reward with
  `TaskRunner` `ActorDiedError` / worker connection error, consistent with
  head-node pressure from the full CPU FAISS/wiki corpus plus Ray controller
  and trainer-side objects. Job `8057658` W&B run:
  `https://wandb.ai/team-sasya/bridge_search_r1/runs/kt6xif6s`.

These full-index `gpu_1` CPU-FAISS runs are therefore useful diagnostics but
are not valid end-to-end smoke passes and should not be used as formal
BRIDGE/Search-R1 results.

### Passed Tiny-Index Smoke

To isolate the trainer/tool/Ray path from full-retriever memory pressure, the
local tiny retriever assets from this ledger were synced to TSUBAME:

```text
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/exp_logs/bridge_search_r1/local_smoke/tiny_e5.index
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/exp_logs/bridge_search_r1/local_smoke/tiny_wiki.jsonl
```

The tiny index was verified on TSUBAME with the same thread caps as the job:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_MAX_THREADS=1 \
  /work/1/ua04001/venvs/verltool-bridge/bin/python - <<'PY'
import faiss
idx="/gs/bs/tga-digitaltwin/sasya/selective-agentRL/exp_logs/bridge_search_r1/local_smoke/tiny_e5.index"
index=faiss.read_index(idx)
print("tiny_index", index.d, index.ntotal)
PY
```

Output:

```text
tiny_index 768 4
```

Invalid submit:

```text
Job ID: 8057666
Result: failed before training because qsub -v uses comma separators and split
        INTERNAL_TOPK_VALUES=[3,3] into an invalid value `[3`.
```

Passed submit command:

```bash
qsub -g tga-digitaltwin -l gpu_1=9 \
  -v RUN_PROFILE=smoke_tiny_g1x9_v2,RAY_EXCLUDE_HEAD_FROM_WORKERS=1,RAY_HEAD_NUM_GPUS=0,EXPECTED_RAY_HOSTS=8,EXPECTED_RAY_GPUS=8,RAY_OBJECT_STORE_MEMORY=4000000000,INDEX_FILE_PATH=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/exp_logs/bridge_search_r1/local_smoke/tiny_e5.index,CORPUS_FILE_PATH=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/exp_logs/bridge_search_r1/local_smoke/tiny_wiki.jsonl,TRAIN_DATA_FILE=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/data/search_r1/training_data/smoke/train_smoke16.parquet,VAL_DATA_FILE=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/data/search_r1/training_data/smoke/test_smoke8.parquet,TOTAL_TRAINING_STEPS=1,TRAIN_BATCH_SIZE=8,VAL_BATCH_SIZE=8,PPO_MINI_BATCH_SIZE=8,PPO_MICRO_BATCH_SIZE_PER_GPU=1,LOGPROB_MICRO_BATCH_SIZE_PER_GPU=1,ROLLOUT_N=1,MAX_PROMPT_LENGTH=1024,MAX_RESPONSE_LENGTH=512,MAX_ACTION_LENGTH=256,MAX_OBS_LENGTH=256,MAX_NUM_SEQS=8,AGENT_NUM_WORKERS=1,BILEVEL_TOOL_WORKERS=1,TOPK=2,INTERNAL_TOPK=3,INTERNAL_TOPK_STAGE_STEPS=[],INTERNAL_TOPK_VALUES=[3],TEST_FREQ=1000,SAVE_FREQ=1000,GPU_MEMORY_UTILIZATION=0.20,THETA_LIKELIHOOD_MICRO_BATCH_SIZE=1,ETA_QUERY_BATCH_SIZE=8,RETRIEVAL_AUDIT_MAX_EVENTS=8,BILEVEL_RETRIEVER_FAISS_GPU=0 \
  /work/1/ua04001/projects/selective-agentRL/scripts/tsubame/bridge_search_r1_gpu1x8_wandb.sh
```

Result:

```text
Job ID: 8057676
Run name: bridge-search-r1-7b-smoke_tiny_g1x9_v2-tsubame_8057676
Resource: gpu_1=9
Head host: one gpu_1 host with RAY_HEAD_NUM_GPUS=0
GPU workers: 8 one-GPU hosts
W&B: https://wandb.ai/team-sasya/bridge_search_r1/runs/9ivtpcz6
qacct: failed=0, exit_status=0, ru_wallclock=649.625, maxvmem=11.454T
```

Key successful log events:

```text
READY 8.0
faiss 1.14.3 gpus 0
BilevelSearchRetrievalTool ... visible_topk=2 internal_topk=3
POST /retrieve HTTP/1.1" 200 OK
POST /get_observation HTTP/1.1" 200 OK
Total training steps: 1
Training Progress: 100%|...| 1/1
Wrote bilevel retrieval audit .../retrieval_audit/global_step_1.jsonl (8 events)
validation generation end
step:1 ... training/global_step:1 ... verl_tool/tool_call_success/mean:1.0 ... valid_traj/mean:1.0
```

Outputs:

```text
Checkpoint:
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/checkpoints/bridge_search_r1/bridge-search-r1-7b-smoke_tiny_g1x9_v2-tsubame_8057676/global_step_1/

Retrieval audit:
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/bridge_search_r1/trajectory_dumps/bridge-search-r1-7b-smoke_tiny_g1x9_v2-tsubame_8057676/retrieval_audit/global_step_1.jsonl

Validation dump:
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/bridge_search_r1/trajectory_dumps/bridge-search-r1-7b-smoke_tiny_g1x9_v2-tsubame_8057676/validation/1.jsonl
```

Conclusion:

- TSUBAME BRIDGE/Search-R1 training chain is operational with Ray,
  FSDP actor/ref, vLLM rollout, tool server, retrieval server, reward,
  validation, checkpoint save, retrieval audit, and W&B sync.
- This smoke is intentionally not paper-aligned because it uses tiny retrieval
  assets and CPU FAISS. It only validates the execution chain.
- Formal or production preflight still needs a full 2018-Wikipedia FAISS
  topology, preferably `node_f/node_h` same-host GPU FAISS or another verified
  setup that avoids head-node full CPU retriever pressure.

## 2026-07-03 Repeat TSUBAME Tiny-Index Smoke

Purpose: after TSUBAME resources became available again, re-check that the
current synced BRIDGE/Search-R1 launcher still runs end-to-end on the
supercomputer. This is a chain smoke only. It is not paper-aligned because it
uses the tiny FAISS/corpus and CPU FAISS.

Before submission, the current local scripts/docs were synced to:

```text
/work/1/ua04001/projects/selective-agentRL
```

Synced files:

```text
AGENT.md
docs/tsubame_runbook.md
exp_logs/bridge_search_r1/stage1_plan_and_preflight.md
scripts/ray_hidepid_compat/
scripts/tsubame/bridge_search_r1_env_check.sh
scripts/tsubame/bridge_search_r1_gpu1x8_wandb.sh
scripts/tsubame/bridge_search_r1_nodef2_preflight1_wandb.sh
scripts/tsubame/setup_bridge_verltool_env.sh
verl_tool/bilevel_rag/scripts/train_search_r1_3b_bilevel.sh
```

Asset check:

```text
tiny_assets_ok
```

Submit command:

```bash
ssh tsubame <<'EOS'
set -euo pipefail
cd /work/1/ua04001/projects/selective-agentRL
bash -n scripts/tsubame/bridge_search_r1_gpu1x8_wandb.sh verl_tool/bilevel_rag/scripts/train_search_r1_3b_bilevel.sh
qsub -g tga-digitaltwin -l gpu_1=9 -l h_rt=2:00:00 -N bridge_smkg9 \
  -v 'RUN_PROFILE=smoke_tiny_g1x9_20260703a,RAY_EXCLUDE_HEAD_FROM_WORKERS=1,RAY_HEAD_NUM_GPUS=0,EXPECTED_RAY_HOSTS=8,EXPECTED_RAY_GPUS=8,RAY_OBJECT_STORE_MEMORY=4000000000,INDEX_FILE_PATH=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/exp_logs/bridge_search_r1/local_smoke/tiny_e5.index,CORPUS_FILE_PATH=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/exp_logs/bridge_search_r1/local_smoke/tiny_wiki.jsonl,TRAIN_DATA_FILE=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/data/search_r1/training_data/smoke/train_smoke16.parquet,VAL_DATA_FILE=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/data/search_r1/training_data/smoke/test_smoke8.parquet,TOTAL_TRAINING_STEPS=1,TRAIN_BATCH_SIZE=8,VAL_BATCH_SIZE=8,PPO_MINI_BATCH_SIZE=8,PPO_MICRO_BATCH_SIZE_PER_GPU=1,LOGPROB_MICRO_BATCH_SIZE_PER_GPU=1,ROLLOUT_N=1,MAX_PROMPT_LENGTH=1024,MAX_RESPONSE_LENGTH=512,MAX_ACTION_LENGTH=256,MAX_OBS_LENGTH=256,MAX_NUM_SEQS=8,AGENT_NUM_WORKERS=1,BILEVEL_TOOL_WORKERS=1,TOPK=2,INTERNAL_TOPK=3,INTERNAL_TOPK_STAGE_STEPS=[],INTERNAL_TOPK_VALUES=[3],TEST_FREQ=1000,SAVE_FREQ=1000,GPU_MEMORY_UTILIZATION=0.20,THETA_LIKELIHOOD_MICRO_BATCH_SIZE=1,ETA_QUERY_BATCH_SIZE=8,RETRIEVAL_AUDIT_MAX_EVENTS=8,BILEVEL_RETRIEVER_FAISS_GPU=0' \
  scripts/tsubame/bridge_search_r1_gpu1x8_wandb.sh
EOS
```

Result:

```text
Job ID: 8057685
Run name: bridge-search-r1-7b-smoke_tiny_g1x9_20260703a-tsubame_8057685
Resource: gpu_1=9
Head host: r17n7, RAY_HEAD_NUM_GPUS=0
GPU workers: r22n9 r6n4 r8n6 r13n4 r19n9 r1n1 r12n11 r5n6
Ray resources: READY 8.0
W&B: https://wandb.ai/team-sasya/bridge_search_r1/runs/uacvi56e
qacct: failed=0, exit_status=0, ru_wallclock=795.620, maxvmem=11.459T, maxrss=26.288G
```

Key successful log events:

```text
datasets 5.0.0
faiss 1.14.3 gpus 0
peft 0.19.1
ray 2.55.1
torch 2.8.0+cu128 cuda True 1
transformers 4.57.6
vllm 0.11.0
verl_tool import ok
BilevelSearchRetrievalTool URL=http://127.0.0.1:8002/retrieve visible_topk=2 internal_topk=3
GET /health HTTP/1.1" 200 OK
POST /retrieve HTTP/1.1" 200 OK
POST /get_observation HTTP/1.1" 200 OK
Total training steps: 1
Dispatching 8 prompts to 8 agent loop workers
Wrote bilevel retrieval audit .../retrieval_audit/global_step_1.jsonl (7 events)
validation generation end
Training Progress: 100%|...| 1/1
step:1 ... training/global_step:1 ... verl_tool/tool_call_success/mean:1.0 ... verl_tool/valid_traj/mean:1.0
```

Outputs:

```text
Main log:
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/bridge_search_r1_gpu1x8_wandb.8057685.log

Checkpoint:
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/checkpoints/bridge_search_r1/bridge-search-r1-7b-smoke_tiny_g1x9_20260703a-tsubame_8057685/global_step_1/

Retrieval audit:
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/bridge_search_r1/trajectory_dumps/bridge-search-r1-7b-smoke_tiny_g1x9_20260703a-tsubame_8057685/retrieval_audit/global_step_1.jsonl

Validation dump:
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/bridge_search_r1/trajectory_dumps/bridge-search-r1-7b-smoke_tiny_g1x9_20260703a-tsubame_8057685/validation/1.jsonl

Bilevel eta checkpoint:
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/checkpoints/bridge_search_r1/bridge-search-r1-7b-smoke_tiny_g1x9_20260703a-tsubame_8057685/global_step_1/bilevel_eta/
```

Nonfatal artifact:

```text
W&B printed an atexit BrokenPipeError after successful run sync.
qacct still reports failed=0 and exit_status=0, and W&B reports Synced 5 files.
This matches the nonfatal W&B shutdown artifact seen in earlier baseline runs.
```

Conclusion:

- TSUBAME can run the current BRIDGE/Search-R1 smoke now.
- The current tiny smoke validates Ray, FSDP actor/ref, vLLM rollout, tool
  server, retrieval server, reward, validation, checkpoint save, retrieval
  audit, bilevel eta checkpoint, and W&B sync.
- It is still not a paper-aligned or full-index preflight. The next
  production-relevant blocker is the full 2018-Wikipedia FAISS topology and
  GPU-FAISS environment for `node_f/node_h`, or an explicitly accepted CPU
  full-index fallback on a full node.

## 2026-07-03 W&B Metrics Smoke

Purpose: add BRIDGE-specific retrieval/eta observability to W&B before running
larger preflight/formal jobs, while keeping logging inside the existing trainer
step metrics path.

Grounding checked before code changes:

```text
W&B official log docs:
https://docs.wandb.ai/models/track/log

W&B official library integration guide:
https://docs.wandb.ai/models/integrations/add-wandb-to-any-library

W&B official custom axes guide:
https://docs.wandb.ai/models/track/log/customize-logging-axes
```

Decision: do not add scattered direct `wandb.log` calls. The local trainer
already collects a per-step metrics dictionary and logs it through the existing
`Tracking.log(data=metrics, step=self.global_steps)` path, matching the W&B
recommendation to log dictionaries with a stable step axis.

Files changed:

```text
verl_tool/bilevel_rag/rag/events.py
verl_tool/bilevel_rag/trainer/ray_trainer.py
verl_tool/bilevel_rag/tests/test_event_metrics.py
```

New metrics include:

```text
bilevel/raw_event_count
bilevel/num_events
bilevel/raw_candidate_count
bilevel/candidate_count
bilevel/rollout_row_count
bilevel/event_row_count
bilevel/event_trajectory_count
bilevel/event_row_frac
bilevel/events_per_rollout_row
bilevel/events_dropped_by_truncation
bilevel/event_truncation_frac
bilevel/candidates_per_event
bilevel/raw_candidates_per_raw_event
bilevel/selected_rank_mean
bilevel/selected_rank_max
bilevel/selected_rank0_frac
bilevel/advantage_mean
bilevel/advantage_min
bilevel/advantage_max
bilevel/advantage_abs_mean
bilevel/advantage_positive_frac
bilevel/event_weight_mean
bilevel/event_weight_max
bilevel/query_chars_mean
bilevel/prefix_chars_mean
bilevel/gold_answer_count_mean
bilevel/doc_id_unique_frac
bilevel/retriever_score_top0_mean
bilevel/retriever_score_selected_mean
bilevel/old_logprob_selected_mean
```

Local validation:

```bash
.venv/bin/python -m pytest -q \
  verl_tool/bilevel_rag/tests/test_event_metrics.py \
  verl_tool/bilevel_rag/tests/test_retrieval_audit.py \
  verl_tool/bilevel_rag/tests/test_eta_checkpoint.py
```

Result:

```text
10 passed in 4.41s
```

Remote import/compile validation:

```text
/work/1/ua04001/venvs/verltool-bridge/bin/python -m py_compile ...
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_MAX_THREADS=1
event_metrics_remote_ok
```

Submit command:

```bash
ssh tsubame <<'EOS'
set -euo pipefail
cd /work/1/ua04001/projects/selective-agentRL
bash -n scripts/tsubame/bridge_search_r1_gpu1x8_wandb.sh verl_tool/bilevel_rag/scripts/train_search_r1_3b_bilevel.sh
qsub -g tga-digitaltwin -l gpu_1=9 -l h_rt=2:00:00 -N bridge_mtrg9 \
  -v 'RUN_PROFILE=smoke_tiny_g1x9_metrics2_20260703a,RAY_EXCLUDE_HEAD_FROM_WORKERS=1,RAY_HEAD_NUM_GPUS=0,EXPECTED_RAY_HOSTS=8,EXPECTED_RAY_GPUS=8,RAY_OBJECT_STORE_MEMORY=4000000000,INDEX_FILE_PATH=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/exp_logs/bridge_search_r1/local_smoke/tiny_e5.index,CORPUS_FILE_PATH=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/exp_logs/bridge_search_r1/local_smoke/tiny_wiki.jsonl,TRAIN_DATA_FILE=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/data/search_r1/training_data/smoke/train_smoke16.parquet,VAL_DATA_FILE=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/data/search_r1/training_data/smoke/test_smoke8.parquet,TOTAL_TRAINING_STEPS=2,TRAIN_BATCH_SIZE=8,VAL_BATCH_SIZE=8,PPO_MINI_BATCH_SIZE=8,PPO_MICRO_BATCH_SIZE_PER_GPU=1,LOGPROB_MICRO_BATCH_SIZE_PER_GPU=1,ROLLOUT_N=1,MAX_PROMPT_LENGTH=1024,MAX_RESPONSE_LENGTH=512,MAX_ACTION_LENGTH=256,MAX_OBS_LENGTH=256,MAX_NUM_SEQS=8,AGENT_NUM_WORKERS=1,BILEVEL_TOOL_WORKERS=1,TOPK=2,INTERNAL_TOPK=3,INTERNAL_TOPK_STAGE_STEPS=[],INTERNAL_TOPK_VALUES=[3],TEST_FREQ=1000,SAVE_FREQ=1000,GPU_MEMORY_UTILIZATION=0.20,THETA_LIKELIHOOD_MICRO_BATCH_SIZE=1,ETA_QUERY_BATCH_SIZE=8,RETRIEVAL_AUDIT_MAX_EVENTS=8,BILEVEL_RETRIEVER_FAISS_GPU=0' \
  scripts/tsubame/bridge_search_r1_gpu1x8_wandb.sh
EOS
```

Result:

```text
Job ID: 8057719
Run name: bridge-search-r1-7b-smoke_tiny_g1x9_metrics2_20260703a-tsubame_8057719
Resource: gpu_1=9
Head host: r17n1, RAY_HEAD_NUM_GPUS=0
GPU workers: r5n6 r15n7 r11n8 r22n3 r20n2 r18n8 r7n8 r11n4
Ray resources: READY 8.0
W&B: https://wandb.ai/team-sasya/bridge_search_r1/runs/v4hdet62
qacct: failed=0, exit_status=0, ru_wallclock=796.810, maxvmem=11.578T, maxrss=26.910G
```

Key successful log events:

```text
Total training steps: 2
Dispatching 8 prompts to 8 agent loop workers
Wrote bilevel retrieval audit .../retrieval_audit/global_step_2.jsonl (5 events)
POST /reload_adapter HTTP/1.1" 200 OK
validation generation end
Training Progress: 100%|...| 2/2
wandb: Synced 5 W&B file(s)
```

Step-2 metric spot check:

```text
bilevel/internal_topk:3.0
bilevel/raw_event_count:5.0
bilevel/num_events:5.0
bilevel/raw_candidate_count:15.0
bilevel/candidate_count:15.0
bilevel/rollout_row_count:8.0
bilevel/event_row_frac:0.625
bilevel/events_per_rollout_row:0.625
bilevel/candidates_per_event:3.0
bilevel/retriever_score_selected_mean:0.007975772116333246
bilevel/theta_likelihood_rows:15.0
bilevel/eta_update_skipped:0.0
bilevel/eta_loss:2.4813320636749268
verl_tool/tool_call_success/mean:1.0
verl_tool/valid_traj/mean:1.0
training/global_step:2
```

Outputs:

```text
Main log:
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/bridge_search_r1_gpu1x8_wandb.8057719.log

Checkpoint:
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/checkpoints/bridge_search_r1/bridge-search-r1-7b-smoke_tiny_g1x9_metrics2_20260703a-tsubame_8057719/global_step_2/

Retrieval audit:
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/bridge_search_r1/trajectory_dumps/bridge-search-r1-7b-smoke_tiny_g1x9_metrics2_20260703a-tsubame_8057719/retrieval_audit/global_step_2.jsonl

Validation dump:
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/bridge_search_r1/trajectory_dumps/bridge-search-r1-7b-smoke_tiny_g1x9_metrics2_20260703a-tsubame_8057719/validation/2.jsonl

Bilevel eta checkpoint:
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/checkpoints/bridge_search_r1/bridge-search-r1-7b-smoke_tiny_g1x9_metrics2_20260703a-tsubame_8057719/global_step_2/bilevel_eta/
```

Nonfatal artifacts:

```text
W&B printed an atexit BrokenPipeError after successful sync.
vLLM engine shutdown messages appeared after checkpoint/W&B completion.
qacct still reports failed=0 and exit_status=0.
```

Conclusion:

- TSUBAME smoke is currently runnable and passed after the W&B metric changes.
- The two-step smoke confirms eta update is exercised, not only rollout.
- This remains a tiny-index CPU-FAISS chain smoke, not a full-index or
  paper-aligned BRIDGE preflight.

## 2026-07-03 Full-Index GPU FAISS Retriever and node_f Smoke

Purpose: verify a paper-relevant full-index retriever topology before using
slow `node_f=2` resources for BRIDGE training.

Grounding:

- FAISS official install docs currently recommend conda packages such as
  `faiss-gpu=1.14.3` from `pytorch`, `nvidia`, and `conda-forge`.
- Local official Search-R1 README recommends a separate retriever environment
  and gives a `faiss-gpu=1.8.0` conda route.
- Local retriever code follows the Search-R1 pattern:
  `faiss.GpuMultipleClonerOptions()`, `useFloat16=True`, `shard=True`, and
  `faiss.index_cpu_to_all_gpus(...)`.
- Because `index_cpu_to_all_gpus` shards only across GPUs visible in one
  process on one physical host, full-index GPU FAISS should be validated on
  `node_h` / `node_f`, not across separate `gpu_1` hosts.

Attempted current FAISS route:

```bash
qsub -g tga-digitaltwin -l gpu_1=1 -l h_rt=4:00:00 -N bridge_fgpu114 \
  -v 'BRIDGE_ENV_MODE=conda-clone,BRIDGE_VERLTOOL_ENV=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/envs/verltool-bridge-faissgpu114,BRIDGE_FAISS_FLAVOR=gpu-official,BRIDGE_RESET_ENV=0,CONDA_PKGS_DIRS=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/conda-pkgs,PIP_CACHE_DIR=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/pip-cache' \
  scripts/tsubame/setup_bridge_verltool_env.sh
```

Result:

```text
Job ID: 8057741
qacct: failed=0, exit_status=1, ru_wallclock=1090.412, maxvmem=1.635G, maxrss=917.922M
Reason: available faiss-gpu=1.14.3 solver route required CUDA 13.2-era packages,
        conflicting with the current Python/CUDA constraints used by the training env.
Action: failed env was removed and was not used for training.
```

Isolated retriever env:

```bash
qsub -g tga-digitaltwin -l gpu_1=1 -l h_rt=2:00:00 -N bridge_ret18 \
  scripts/tsubame/setup_bridge_retriever_env.sh
```

Result:

```text
Job ID: 8057756
Env: /gs/bs/tga-digitaltwin/sasya/selective-agentRL/envs/bridge-retriever-faissgpu18
qacct: failed=0, exit_status=0, ru_wallclock=214.713, maxvmem=15.032G, maxrss=853.410M
Versions: faiss 1.8.0, torch 2.8.0+cu128, transformers 4.57.6, datasets 5.0.0, peft 0.19.1
Validation: faiss.get_num_gpus() saw 1 GPU and a small GPU FAISS search passed.
```

Code integration:

```text
verl_tool/bilevel_rag/scripts/train_search_r1_3b_bilevel.sh
scripts/tsubame/bridge_search_r1_gpu1x8_wandb.sh
scripts/tsubame/setup_bridge_retriever_env.sh
scripts/tsubame/bridge_search_r1_retriever_probe_nodeh.sh
```

`RETRIEVER_PYTHON` was added so the training process can keep using
`/work/1/ua04001/venvs/verltool-bridge`, while the retriever server uses the
separate FAISS GPU env. This follows the official Search-R1 separate retriever
env pattern and avoids contaminating the training venv with conda FAISS libs.

2026-07-03 10:58 JST follow-up: `scripts/tsubame/bridge_search_r1_nodef2_preflight1_wandb.sh`
and `scripts/tsubame/bridge_search_r1_nodef2_formal200_wandb.sh` now default
`BRIDGE_RETRIEVER_ENV` to
`/gs/bs/tga-digitaltwin/sasya/selective-agentRL/envs/bridge-retriever-faissgpu18`
and `RETRIEVER_PYTHON` to `$BRIDGE_RETRIEVER_ENV/bin/python`, while still
allowing `qsub -v RETRIEVER_PYTHON=...` overrides. Current queued job `8057776`
already has the same value in its submitted env; this edit is for future
preflight/formal submissions.

Full-index retriever probe:

```bash
qsub -g tga-digitaltwin -l node_h=1 -l h_rt=2:00:00 -N bridge_retprobe \
  -v 'BRIDGE_VERLTOOL_ENV=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/envs/bridge-retriever-faissgpu18,INTERNAL_TOPK=10,Q_TEMPERATURE=0.4' \
  scripts/tsubame/bridge_search_r1_retriever_probe_nodeh.sh
```

Result:

```text
Job ID: 8057769
Host: r8n9
Visible GPUs: 2 x H100
Index: /gs/bs/tga-digitaltwin/sasya/selective-agentRL/data/search_r1/retriever_index/e5_Flat.index
Corpus: /gs/bs/tga-digitaltwin/sasya/selective-agentRL/data/search_r1/retriever_index/wiki-18.jsonl
Retriever model: intfloat/e5-base-v2 cached snapshot
qacct: failed=0, exit_status=0, ru_wallclock=252.271, maxvmem=145.725G, maxrss=62.085G
```

Key log checks:

```text
faiss 1.8.0 gpus 2
torch 2.8.0+cu128 cuda True 2
GET /health HTTP/1.1" 200 OK
POST /retrieve HTTP/1.1" 200 OK
retriever_probe_ok
first_doc_id 11864373
first_score 0.8580126762390137
GPU memory during server: about 18 GB per H100
bridge retriever probe passed
```

Logs:

```text
Main log:
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/bridge_search_r1_retriever_probe_nodeh.8057769.log

Server log:
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/bridge_search_r1/retriever_probe_server.8057769.log

Response:
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/bridge_search_r1/retriever_probe_response.8057769.json
```

Submitted node_f=2 1-step training smoke:

```bash
qsub -g tga-digitaltwin -N bridge_nf2_pre1 \
  -v 'BRIDGE_VERLTOOL_ENV=/work/1/ua04001/venvs/verltool-bridge,RETRIEVER_PYTHON=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/envs/bridge-retriever-faissgpu18/bin/python,BILEVEL_RETRIEVER_FAISS_GPU=1,RUN_PROFILE=preflight-train1-nodef2-faissgpu-wandb,TOTAL_TRAINING_STEPS=1,WANDB_ENTITY=team-sasya,WANDB_PROJECT=bridge_search_r1,WANDB_MODE=online' \
  scripts/tsubame/bridge_search_r1_nodef2_preflight1_wandb.sh
```

Current status at 2026-07-03 09:35 JST:

```text
Job ID: 8057776
State: qw
Resource: node_f=2, h_rt=4:00:00
Reason to wait: Search-R1 resume job 8045291 is still occupying node_f=2 resources.
```

Planned next check once `8057776` starts:

- Ray reports 8 GPUs across 2 node_f hosts.
- Training env import succeeds.
- Separate retriever env import succeeds and sees FAISS GPUs.
- Full-index retriever server health and tool-server probe pass.
- One rollout/train step completes, W&B records metrics, and checkpoint/audit
  artifacts are written.

Additional fast-start full-index test while `node_f=2` was queued:

```bash
qsub -g tga-digitaltwin -l gpu_1=9 -l h_rt=2:00:00 -N bridge_fullg9 \
  -v 'BRIDGE_VERLTOOL_ENV=/work/1/ua04001/venvs/verltool-bridge,RETRIEVER_PYTHON=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/envs/bridge-retriever-faissgpu18/bin/python,RUN_PROFILE=smoke_fullidx_g1x9_faissgpu_20260703a,RAY_EXCLUDE_HEAD_FROM_WORKERS=1,RAY_HEAD_NUM_GPUS=0,EXPECTED_RAY_HOSTS=8,EXPECTED_RAY_GPUS=8,RAY_OBJECT_STORE_MEMORY=4000000000,TOTAL_TRAINING_STEPS=1,TRAIN_BATCH_SIZE=8,VAL_BATCH_SIZE=8,PPO_MINI_BATCH_SIZE=8,PPO_MICRO_BATCH_SIZE_PER_GPU=1,LOGPROB_MICRO_BATCH_SIZE_PER_GPU=1,ROLLOUT_N=1,MAX_PROMPT_LENGTH=1024,MAX_RESPONSE_LENGTH=512,MAX_ACTION_LENGTH=256,MAX_OBS_LENGTH=256,MAX_NUM_SEQS=8,AGENT_NUM_WORKERS=1,BILEVEL_TOOL_WORKERS=1,TOPK=3,INTERNAL_TOPK=10,INTERNAL_TOPK_STAGE_STEPS=[],INTERNAL_TOPK_VALUES=[10],TEST_FREQ=1000,SAVE_FREQ=1000,GPU_MEMORY_UTILIZATION=0.20,THETA_LIKELIHOOD_MICRO_BATCH_SIZE=1,ETA_QUERY_BATCH_SIZE=8,RETRIEVAL_AUDIT_MAX_EVENTS=8,BILEVEL_RETRIEVER_FAISS_GPU=1,RETRIEVER_TIMEOUT=300,WANDB_ENTITY=team-sasya,WANDB_PROJECT=bridge_search_r1,WANDB_MODE=online' \
  scripts/tsubame/bridge_search_r1_gpu1x8_wandb.sh
```

Result:

```text
Job ID: 8057937
State: started quickly on 9 gpu_1 hosts
Ray: READY 8.0
Training env import: OK
Training env faiss: 1.14.3 gpus 0, expected because this is CPU FAISS overlay
Retriever env import: faiss 1.8.0 gpus 1, torch cuda True 1
Failure: full-index GPU FAISS failed on the single head GPU
qacct after manual deletion: failed=100, exit_status=137, ru_wallclock=765.654, maxvmem=252.592G, maxrss=65.364G
```

Failure stack:

```text
RuntimeError: StandardGpuResources: alloc fail type FlatData dev 0
size 32279537664 bytes (cudaMalloc error out of memory [2])
```

Interpretation:

- This is not a Ray startup failure; Ray reached 8 GPUs.
- This is not a separate retriever env import failure; the retriever env saw one
  FAISS GPU.
- It is specifically a single-GPU full-index FAISS allocation failure.
- Therefore `gpu_1=9` cannot be used as a faithful full-index GPU-FAISS BRIDGE
  training substitute. Continue to require same-host multi-GPU shard via
  `node_h` / `node_f`; this is consistent with the successful 2-GPU `node_h`
  full-index retriever probe `8057769`.

Additional same-host debug smoke submitted while `node_f=2` remained queued:

```bash
qsub -g tga-digitaltwin scripts/tsubame/bridge_search_r1_nodeh2_preflight1_wandb.sh
```

Wrapper:

```text
scripts/tsubame/bridge_search_r1_nodeh2_preflight1_wandb.sh
```

Purpose:

- Request `node_h=2` instead of `node_f=2`.
- Use the first half node as Ray head + full-index retriever/tool server, with
  `RAY_EXCLUDE_HEAD_FROM_WORKERS=1` and `RAY_HEAD_NUM_GPUS=0`.
- Use the second half node as the only Ray GPU worker, with 2 H100s.
- Keep full index, GPU FAISS, Qwen2.5-7B, W&B, and the same separate
  `RETRIEVER_PYTHON` env.
- Reduce only smoke-side batch/length/rollout settings:
  `TOTAL_TRAINING_STEPS=1`, `TRAIN_BATCH_SIZE=8`, `ROLLOUT_N=1`,
  prompt/response/action/obs `1024/512/256/256`.

Status at 2026-07-03 11:15 JST:

```text
Job ID: 8058173
State: qw
Resource: node_h=2, h_rt=4:00:00
```

This is not a replacement for the 8-H100 `node_f=2` preflight/formal run; it is
a faster-starting full-index integrated-chain smoke if `node_h=2` schedules
first.

Update after `8058173` started:

```text
Started: 2026-07-03 11:24:48 JST
Hosts: r17n1:96, r19n1:96
Ray: READY 2.0
Retriever env: faiss 1.8.0, gpus 2
Retriever health/probe: GET /health 200, POST /retrieve 200
Tool probe: POST /get_observation 200
Trainer config: Qwen2.5-7B, train_batch_size=8, rollout_n=1, total_training_steps=1
W&B: https://wandb.ai/team-sasya/bridge_search_r1/runs/3yk5b1md
Observed training progress: dispatched 8 prompts, tool/retrieve calls returned 200, wrote retrieval audit global_step_1 with 6 events.
```

Issue found:

```text
data.val_max_samples remained -1, so after the first training/audit path the
job began iterating through the full 51,713-row validation set in 8-row batches.
```

Action:

```text
qdel 8058173
qacct: failed=100, deleted_by=ua04001@login2, exit_status=137,
       ru_wallclock=1117.227, maxvmem=1.333T, maxrss=840.112G
```

Fix:

- Added `TRAIN_MAX_SAMPLES` / `VAL_MAX_SAMPLES` passthrough to
  `verl_tool/bilevel_rag/scripts/train_search_r1_3b_bilevel.sh`, following the
  existing `data.train_max_samples` / `data.val_max_samples` pattern in
  `scripts/search_r1_baseline_train.sh`, `scripts/deepsearch_train.sh`,
  `scripts/skysql_train.sh`, and `verl/verl/trainer/ppo/ray_trainer.py`.
- `scripts/tsubame/bridge_search_r1_gpu1x8_wandb.sh` now defaults
  `VAL_MAX_SAMPLES=64` for run profiles containing `smoke` or `preflight`, and
  `-1` otherwise.
- `scripts/tsubame/bridge_search_r1_nodef2_preflight1_wandb.sh` defaults
  `VAL_MAX_SAMPLES=64`.
- `scripts/tsubame/bridge_search_r1_nodeh2_preflight1_wandb.sh` defaults
  `VAL_MAX_SAMPLES=8`.
- `scripts/tsubame/bridge_search_r1_nodef2_formal200_wandb.sh` explicitly
  defaults `VAL_MAX_SAMPLES=-1`, preserving full validation for formal runs.

Resubmitted capped same-host debug smoke:

```text
Job ID: 8058698
Name: bridge_nh2_cap
Submitted: 2026-07-03 11:45 JST
State at submit check: qw
```

Additional smaller same-host smoke:

```text
Job ID: 8059289
Name: bridge_nh1_pre1
Submitted: 2026-07-03 12:09 JST
Resource: node_h=1, h_rt=4:00:00
State at submit check: qw
Wrapper: scripts/tsubame/bridge_search_r1_nodeh1_preflight1_wandb.sh
```

Purpose:

- Request only one half node, so it may schedule before `node_h=2` / `node_f=2`.
- Share the same 2 H100s between full-index GPU FAISS retriever and 2-GPU
  training smoke.
- Keep `VAL_MAX_SAMPLES=8`.
- Lower `GPU_MEMORY_UTILIZATION` to `0.12` to leave memory headroom for FAISS.

This is a resource-pressure smoke only. Passing it would be useful evidence for
the integrated chain, but the formal path remains `node_f=2`.

Update at 2026-07-03 12:36 JST:

```text
Job ID: 8059289
Result: failed during vLLM startup, qacct failed=0 exit_status=1
Resource: node_h=1, shared full-index GPU FAISS retriever + 2-GPU training
Root cause: vLLM reported "No available memory for the cache blocks" with
            GPU_MEMORY_UTILIZATION=0.12.
```

Interpretation:

- The failure was not a retriever or FAISS failure: Ray reached `READY 2.0`,
  retriever env reported `faiss 1.8.0 gpus 2`, and retriever/tool probes
  returned 200.
- It was a smoke-only resource split issue. Shared retriever + training on the
  same 2 H100s left too small a vLLM KV cache budget after lowering
  `GPU_MEMORY_UTILIZATION` aggressively.
- Do not use the `node_h=1` shared-retriever setting as evidence against the
  formal topology. The formal path remains isolated/full-node `node_f=2`.

Update for capped `node_h=2` smoke:

```text
Job ID: 8058698
Started: 2026-07-03 12:21 JST
Resource: node_h=2, first half node retriever/head, second half node training
Ray: READY 2.0
Retriever env: faiss 1.8.0 gpus 2
Retriever/tool probes: GET /health 200, POST /retrieve 200, POST /get_observation 200
W&B: https://wandb.ai/team-sasya/bridge_search_r1/runs/8rbfhd4l
Observed: rollout dispatched 8 prompts and wrote retrieval_audit/global_step_1.jsonl.
```

Issue:

- Although the Hydra config contained `data.val_max_samples=8`, BRIDGE's
  forked `verl_tool/bilevel_rag/trainer/main_ppo.py` did not pass
  `max_samples` into `create_rl_dataset`.
- Actual log:

```text
dataset len: 51713
Size of val dataloader: 6465
```

Action:

```text
qdel 8058698
qacct: failed=100, exit_status=137, ru_wallclock=929.275,
       maxvmem=1.333T, maxrss=840.614G
```

Fix made and synced to TSUBAME:

- `verl_tool/bilevel_rag/trainer/main_ppo.py` now mirrors upstream
  `verl/verl/trainer/main_ppo.py` and passes:
  - `max_samples=config.data.get("train_max_samples", -1)` for train data.
  - `max_samples=config.data.get("val_max_samples", -1)` for val data.
- `scripts/tsubame/bridge_search_r1_nodeh1_preflight1_wandb.sh`,
  `scripts/tsubame/bridge_search_r1_nodeh2_preflight1_wandb.sh`, and
  `scripts/tsubame/bridge_search_r1_nodef2_preflight1_wandb.sh` now default
  `TEST_FREQ=-1` for smoke/preflight. This follows existing local smoke
  patterns in DeepSearch/SQL/Search-R1 scripts and avoids final full validation
  during startup-chain checks.
- Formal wrapper `scripts/tsubame/bridge_search_r1_nodef2_formal200_wandb.sh`
  still explicitly preserves `VAL_MAX_SAMPLES=-1` for full validation.

Validation:

```bash
python3 -m py_compile verl_tool/bilevel_rag/trainer/main_ppo.py
bash -n scripts/tsubame/bridge_search_r1_nodeh1_preflight1_wandb.sh \
  scripts/tsubame/bridge_search_r1_nodeh2_preflight1_wandb.sh \
  scripts/tsubame/bridge_search_r1_nodef2_preflight1_wandb.sh \
  scripts/tsubame/bridge_search_r1_gpu1x8_wandb.sh \
  verl_tool/bilevel_rag/scripts/train_search_r1_3b_bilevel.sh
git diff --check
ssh tsubame 'cd /work/1/ua04001/projects/selective-agentRL && \
  /work/1/ua04001/venvs/verltool-bridge/bin/python -m py_compile \
    verl_tool/bilevel_rag/trainer/main_ppo.py && \
  bash -n scripts/tsubame/bridge_search_r1_nodeh1_preflight1_wandb.sh \
    scripts/tsubame/bridge_search_r1_nodeh2_preflight1_wandb.sh \
    scripts/tsubame/bridge_search_r1_nodef2_preflight1_wandb.sh \
    scripts/tsubame/bridge_search_r1_gpu1x8_wandb.sh \
    verl_tool/bilevel_rag/scripts/train_search_r1_3b_bilevel.sh'
```

Resubmitted and passed full-index `node_h=2` smoke:

```text
Job ID: 8059790
Submitted: 2026-07-03 12:38:30 JST
Started: 2026-07-03 12:39:26 JST
Ended: 2026-07-03 12:53:02 JST
Resource: node_h=2
Hosts: r18n10:96, r22n2:96
Topology: r18n10 Ray head + full-index retriever/tool, r22n2 2-H100 training worker
W&B: https://wandb.ai/team-sasya/bridge_search_r1/runs/wm3bzjxm
qacct: failed=0, exit_status=0, ru_wallclock=815.871,
       maxvmem=663.202G, maxrss=379.900G
```

Key evidence:

```text
Ray: READY 2.0
Retriever env: faiss 1.8.0 gpus 2
Retriever/tool probes: GET /health 200, POST /retrieve 200, POST /get_observation 200
Config: data.val_max_samples=8, trainer.test_freq=-1
Effective val dataloader: Size of val dataloader: 1
Training: Training Progress 100% 1/1
Audit: retrieval_audit/global_step_1.jsonl, 6 events
Checkpoint: global_step_1 actor rank 0/1, optimizer states, extra states
Bilevel eta checkpoint: global_step_1/bilevel_eta
Metrics: bilevel/event_row_frac=0.5, bilevel/events_per_rollout_row=0.75,
         bilevel/candidates_per_event=10.0, bilevel/eta_update_skipped=1.0
```

Output paths:

```text
Outer log:
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/bridge_search_r1_nodeh2_preflight1_wandb.8059790.log

Checkpoint:
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/checkpoints/bridge_search_r1/bridge-search-r1-7b-preflight-train1-nodeh2-isolated-retriever-wandb-tsubame_8059790/global_step_1

Retrieval audit:
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/bridge_search_r1/trajectory_dumps/bridge-search-r1-7b-preflight-train1-nodeh2-isolated-retriever-wandb-tsubame_8059790/retrieval_audit/global_step_1.jsonl
```

Notes:

- W&B printed the same nonfatal atexit `BrokenPipeError` already seen in prior
  successful runs, after W&B sync and after qacct reported exit 0.
- Ray head's blocking process is reported as `Killed` during wrapper cleanup
  after successful training; qacct exit 0 and checkpoint/audit/W&B sync are the
  source of truth.
- Current queue after this pass: `node_f=2` preflight `8057776` remains `qw`.
  Do not submit formal 200-step BRIDGE until `8057776` starts and its 8-H100
  topology is checked, unless explicitly instructed otherwise.

## 2026-07-03: Formal topology preflight passed

The queued `node_f=2` preflight started after the `node_h=2` smoke passed.

```text
Job ID: 8057776
Name: bridge_nf2_pre1
Submitted: 2026-07-03 09:34:46 JST
Started: 2026-07-03 12:55:47 JST
Ended: 2026-07-03 13:17:57 JST
Resource: node_f=2, 8 H100 total
Hosts: r9n9, r10n9
W&B: https://wandb.ai/team-sasya/bridge_search_r1/runs/38t0m2pj
qacct: failed=0, exit_status=0, ru_wallclock=1329.598,
       maxvmem=14.489T, maxrss=805.239G
```

Key effective config:

```text
TRAIN_BATCH_SIZE=128
ROLLOUT_N=4
MAX_PROMPT_LENGTH=4096
MAX_RESPONSE_LENGTH=4096
VAL_MAX_SAMPLES=64
VAL_BEFORE_TRAIN=False
TEST_FREQ=20
MODEL=Qwen/Qwen2.5-7B
Retriever: separate env /gs/bs/.../envs/bridge-retriever-faissgpu18
FAISS: full e5_Flat.index + wiki-18.jsonl, GPU FAISS
```

Key evidence:

```text
Ray: READY 8.0
Retriever env: faiss 1.8.0 gpus 4
Retriever/tool probes: GET /health 200, POST /retrieve 200, POST /get_observation 200
Effective val dataloader: selected 64 random samples, Size of val dataloader: 1
Training: Training Progress 100% 1/1
Rollout rows: 512
Retrieval audit: 502 events at global_step_1
Validation: validation/1.jsonl written
Checkpoint: global_step_1 actor world_size=8 model/optim/extra_state + HF files
Bilevel eta checkpoint: global_step_1/bilevel_eta
Metrics: bilevel/event_row_frac=0.681640625,
         bilevel/events_per_rollout_row=0.98046875,
         bilevel/candidates_per_event=10.0,
         bilevel/retrieval_audit_events=502.0,
         bilevel/eta_update_skipped=1.0
```

Output paths:

```text
Outer log:
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/bridge_search_r1_nodef2_preflight1_wandb.8057776.log

Checkpoint:
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/checkpoints/bridge_search_r1/bridge-search-r1-7b-preflight-train1-nodef2-faissgpu-wandb-tsubame_8057776/global_step_1

Retrieval audit:
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/bridge_search_r1/trajectory_dumps/bridge-search-r1-7b-preflight-train1-nodef2-faissgpu-wandb-tsubame_8057776/retrieval_audit/global_step_1.jsonl

Validation dump:
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/bridge_search_r1/trajectory_dumps/bridge-search-r1-7b-preflight-train1-nodef2-faissgpu-wandb-tsubame_8057776/validation/1.jsonl
```

Notes:

- This is the first passed BRIDGE full-index smoke on the intended 8-H100
  topology.
- The W&B atexit `BrokenPipeError` and Ray head `Killed` cleanup message
  occurred after W&B sync/checkpoint and qacct exit 0, matching earlier
  nonfatal cleanup artifacts.
- Preflight step timing was about 179 s for the main step plus validation and
  checkpoint. Formal `TRAIN_BATCH_SIZE=512` and `ROLLOUT_N=16` are much larger,
  so a 200-step run may exceed one 24h walltime and require resume.

## 2026-07-03: Formal BRIDGE 200-step submitted

Submission:

```bash
ssh tsubame 'cd /work/1/ua04001/projects/selective-agentRL && \
  qsub -g tga-digitaltwin scripts/tsubame/bridge_search_r1_nodef2_formal200_wandb.sh'
```

Job:

```text
Job ID: 8059932
Name: bridge_200
Submitted: 2026-07-03 13:23:44 JST
Initial state: qw
Resource: node_f=2, h_rt=24:00:00
W&B entity/project: team-sasya/bridge_search_r1
```

Formal wrapper:

```text
scripts/tsubame/bridge_search_r1_nodef2_formal200_wandb.sh
```

Formal target settings:

```text
TOTAL_TRAINING_STEPS=200
TRAIN_BATCH_SIZE=512
ROLLOUT_N=16
VAL_BATCH_SIZE=2048
VAL_MAX_SAMPLES=-1
VAL_BEFORE_TRAIN=True
SAVE_FREQ=10
TEST_FREQ=20
BILEVEL_RETRIEVER_FAISS_GPU=1
GPU_MEMORY_UTILIZATION=0.25
INTERNAL_TOPK_STAGE_STEPS=[100]
INTERNAL_TOPK_VALUES=[10,20]
ETA_RL_WEIGHT=0.8
ETA_LR=5e-5
Q_TEMPERATURE=0.4
POSTERIOR_TEMPERATURE=0.5
RETRIEVER_RL_CREDIT=posterior_topk
ETA_UPDATE_STAGE_STEPS=[25,100]
ETA_UPDATE_INTERVALS=[2,4,8]
```

## 2026-07-03: Fresh supercomputer smoke passed

After the user asked whether the supercomputer could smoke now, submitted a
fresh `node_h=2` 1-step smoke. This reused the previously validated full-index
same-host GPU-FAISS topology without disturbing the queued `node_f=2` formal
job.

Submission:

```bash
ssh tsubame 'cd /work/1/ua04001/projects/selective-agentRL && \
  qsub -g tga-digitaltwin scripts/tsubame/bridge_search_r1_nodeh2_preflight1_wandb.sh'
```

Job:

```text
Job ID: 8060037
Name: bridge_nh2_pre1
Submitted: 2026-07-03 13:54:38 JST
Started: 2026-07-03 13:55:04 JST
Ended: 2026-07-03 14:13:34 JST
Resource: node_h=2, 2 H100 visible to Ray training worker
Hosts: r10n8, r20n5
W&B: https://wandb.ai/team-sasya/bridge_search_r1/runs/ry4zm0z8
qacct: failed=0, exit_status=0, ru_wallclock=1110.386,
       maxvmem=662.998G, maxrss=381.018G
```

Key effective config:

```text
MODEL=Qwen/Qwen2.5-7B
TOTAL_TRAINING_STEPS=1
TRAIN_BATCH_SIZE=8
VAL_BATCH_SIZE=8
VAL_MAX_SAMPLES=8
VAL_BEFORE_TRAIN=False
TEST_FREQ=-1
ROLLOUT_N=1
TOPK=3
INTERNAL_TOPK=10
BILEVEL_RETRIEVER_FAISS_GPU=1
GPU_MEMORY_UTILIZATION=0.20
MAX_NUM_SEQS=8
MAX_PROMPT_LENGTH=1024
MAX_RESPONSE_LENGTH=512
MAX_ACTION_LENGTH=256
MAX_OBS_LENGTH=256
WANDB_ENTITY=team-sasya
WANDB_PROJECT=bridge_search_r1
Retriever env:
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/envs/bridge-retriever-faissgpu18
Retriever assets:
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/data/search_r1/retriever_index/e5_Flat.index
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/data/search_r1/retriever_index/wiki-18.jsonl
```

Key evidence:

```text
Ray: READY 2.0
Training env import: torch 2.8.0+cu128 cuda True 2, vllm 0.11.0
Retriever env: faiss 1.8.0 gpus 2, torch 2.8.0+cu128 cuda True 2
Retriever/tool probes: GET /health 200, POST /retrieve 200
Dataset cap: selected 8 random samples out of 51713; val dataloader size 1
W&B run: ry4zm0z8
Training: Training Progress 100% 1/1
Retrieval audit: global_step_1.jsonl, 5 events
Checkpoint: global_step_1 actor world_size=2 model/optim/extra_state + HF files
Bilevel eta checkpoint: global_step_1/bilevel_eta
```

Representative step metrics:

```text
bilevel/event_row_frac=0.5
bilevel/events_per_rollout_row=0.625
bilevel/candidates_per_event=10.0
bilevel/retrieval_audit_events=5.0
bilevel/eta_update_skipped=1.0
critic/score/mean=0.125
response/aborted_ratio=0.0
verl_tool/tool_call_success/mean=1.0
timing_s/step=81.34948184102541
timing_s/save_checkpoint=56.04404547502054
perf/max_memory_allocated_gb=88.5496277809143
perf/max_memory_reserved_gb=104.513671875
```

Output paths:

```text
Outer log:
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/bridge_search_r1_nodeh2_preflight1_wandb.8060037.log

Checkpoint:
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/checkpoints/bridge_search_r1/bridge-search-r1-7b-preflight-train1-nodeh2-isolated-retriever-wandb-tsubame_8060037/global_step_1

Retrieval audit:
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/bridge_search_r1/trajectory_dumps/bridge-search-r1-7b-preflight-train1-nodeh2-isolated-retriever-wandb-tsubame_8060037/retrieval_audit/global_step_1.jsonl

W&B local logs:
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/wandb/wandb/run-20260703_141105-ry4zm0z8/logs
```

Notes:

- This confirms a fresh supercomputer smoke can run now: Ray, GPU FAISS
  retriever, tool HTTP path, W&B, rollout, actor update, checkpoint, and bilevel
  audit all completed.
- W&B atexit `BrokenPipeError` and Ray head `Killed` cleanup message appeared
  only after W&B sync/checkpoint and qacct `exit_status=0`; keep treating this
  as nonfatal cleanup noise unless it appears before sync/checkpoint.
- Formal 200-step BRIDGE job `8059932` remained queued (`qw`) after this smoke.

## 2026-07-03 14:22 JST: Formal job still queued

Post-smoke monitor:

```bash
ssh tsubame 'for i in $(seq 1 10); do \
  echo --- $(date) ---; \
  qstat -u ua04001 | egrep "job-ID|8059932|bridge" || true; \
  if test -f /gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/bridge_search_r1_formal200_nodef2_wandb.8059932.log; then \
    tail -40 /gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/bridge_search_r1_formal200_nodef2_wandb.8059932.log; \
  fi; \
  sleep 30; \
done'
```

Observed state from 14:17:36 through 14:22:13 JST:

```text
8059932 bridge_200 ua04001 qw 07/03/2026 13:23:44 slots=384
Formal log: not created yet
```

Next monitor gates once it starts:

```text
Ray: expected READY 8.0
Retriever: expected faiss 1.8.0 gpus 4
Tool path: /health, /retrieve, and /get_observation must return 200
W&B: expected team-sasya/bridge_search_r1 online run
Validation: formal has VAL_BEFORE_TRAIN=True and VAL_MAX_SAMPLES=-1, so full validation before training is expected
Checkpoint: SAVE_FREQ=10, so prepare resume if the 24h walltime ends after checkpoints
```

## 2026-07-03 14:28 JST: Formal queue recheck

Short follow-up monitor from 14:24:39 through 14:28:14 JST:

```text
8059932 bridge_200 ua04001 qw 07/03/2026 13:23:44 slots=384
Formal log: not created yet
```

Interpretation: no new failure signal; the job is still waiting for `node_f=2`
scheduling.

## 2026-07-03 14:33 JST: Formal queue recheck

Short follow-up monitor from 14:30:54 through 14:33:27 JST:

```text
8059932 bridge_200 ua04001 qw 07/03/2026 13:23:44 slots=384
Formal log: not created yet
```

Interpretation: still queued; keep the single formal job in place and avoid
submitting additional `node_f=2` work while it waits.

## 2026-07-03: Formal resume wrapper prepared, not submitted

Prepared a guarded resume wrapper for the 200-step formal BRIDGE job:

```text
scripts/tsubame/bridge_search_r1_nodef2_formal200_resume_wandb.sh
```

Status:

```text
Prepared locally and synced to TSUBAME.
Not submitted.
```

Default resume target:

```text
SOURCE_JOB_ID=8059932
RUN_NAME=bridge-search-r1-7b-formal200-nodef2-wandb-tsubame_8059932
Checkpoint root:
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/checkpoints/bridge_search_r1/bridge-search-r1-7b-formal200-nodef2-wandb-tsubame_8059932
```

Resume safeguards:

```text
Refuses to run if source job 8059932 is still active in qstat.
Requires latest_checkpointed_iteration.txt.
Requires global_step_${latest_step}/data.pt.
Requires global_step_${latest_step}/actor/.
Refuses if latest_step >= TOTAL_TRAINING_STEPS.
```

Resume settings:

```text
RESUME_MODE=auto
RESUME_FROM_PATH=null
TOTAL_TRAINING_STEPS=200
TRAIN_BATCH_SIZE=512
ROLLOUT_N=16
VAL_MAX_SAMPLES=-1
VAL_BEFORE_TRAIN=False
SAVE_FREQ=10
TEST_FREQ=20
BILEVEL_RETRIEVER_FAISS_GPU=1
GPU_MEMORY_UTILIZATION=0.25
```

Notes:

- `VAL_BEFORE_TRAIN=False` is intentional for resume and follows the existing
  Search-R1 resume wrapper pattern, so a later resume does not repeat the
  initial full validation.
- Submit this only after `8059932` is no longer active and a valid checkpoint
  exists, for example if the 24h walltime ends after `global_step_10` or later.

## 2026-07-03: Formal monitor helper added

Added a focused monitor helper:

```text
scripts/monitor_bridge_formal.sh
```

Usage:

```bash
scripts/monitor_bridge_formal.sh --once
scripts/monitor_bridge_formal.sh --loop --interval 1800
```

Default target:

```text
BRIDGE_JOB_ID=8059932
BRIDGE_RUN_NAME=bridge-search-r1-7b-formal200-nodef2-wandb-tsubame_8059932
Log file: exp_logs/monitoring/bridge_formal_monitor.log
```

It reports:

```text
qstat/qacct state
formal outer log presence and key markers
checkpoint latest_checkpointed_iteration.txt
latest global_step_N file list
retrieval_audit global_step_*.jsonl files
validation dump files
```

Validation:

```bash
bash -n scripts/monitor_bridge_formal.sh
scripts/monitor_bridge_formal.sh --once
```

Once-mode result at 2026-07-03 14:40 JST:

```text
8059932 bridge_200 ua04001 qw 07/03/2026 13:23:44 slots=384
formal_log_missing=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/bridge_search_r1_formal200_nodef2_wandb.8059932.log
checkpoint_root_missing=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/checkpoints/bridge_search_r1/bridge-search-r1-7b-formal200-nodef2-wandb-tsubame_8059932
```

Follow-up fix:

- Initial remote direct invocation from TSUBAME login failed because the script
  defaulted to `ssh tsubame`, and that alias is only available from the local
  workstation.
- Updated the script to run the monitor payload directly when invoked on
  `login*` or when `TSUBAME_HOST=local`.
- Verified both local invocation and TSUBAME-login direct invocation.

Remote direct invocation result at 2026-07-03 14:42 JST remained:

```text
8059932 bridge_200 ua04001 qw 07/03/2026 13:23:44 slots=384
formal_log_missing=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/bridge_search_r1_formal200_nodef2_wandb.8059932.log
```

## 2026-07-03 14:45 JST: Formal monitor recheck

Command:

```bash
ssh tsubame 'cd /work/1/ua04001/projects/selective-agentRL && scripts/monitor_bridge_formal.sh --once'
```

Observed state:

```text
8059932 bridge_200 ua04001 qw 07/03/2026 13:23:44 slots=384
hard_resource_list: gn_mig=8,h_rt=86400,m_mem_free=3.9G,njobs=1
formal_log_missing=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/bridge_search_r1_formal200_nodef2_wandb.8059932.log
checkpoint_root_missing=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/checkpoints/bridge_search_r1/bridge-search-r1-7b-formal200-nodef2-wandb-tsubame_8059932
audit_root_missing=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/bridge_search_r1/trajectory_dumps/bridge-search-r1-7b-formal200-nodef2-wandb-tsubame_8059932/retrieval_audit
validation_root_missing=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/bridge_search_r1/trajectory_dumps/bridge-search-r1-7b-formal200-nodef2-wandb-tsubame_8059932/validation
```

Interpretation:

- Formal `node_f=2` 200-step job has not started yet.
- There is no startup-failure evidence because no formal log/checkpoint/audit
  directory has been created.
- Do not submit a duplicate formal job while `8059932` is active in `qstat`.
- Fresh TSUBAME smoke `8060037` already verified the supercomputer training
  chain on `node_h=2`; continue waiting for `node_f=2` scheduling.

## 2026-07-03 14:47 JST: 30-minute formal monitor loop

Checked for an existing monitor loop:

```bash
ssh tsubame 'pgrep -af "monitor_bridge_formal.sh --loop" || true'
```

No existing loop was running, so a lightweight monitor daemon was started on
the TSUBAME login node:

```bash
ssh tsubame 'cd /work/1/ua04001/projects/selective-agentRL && mkdir -p exp_logs/monitoring && if pgrep -af "monitor_bridge_formal.sh --loop" | grep -v pgrep >/dev/null; then pgrep -af "monitor_bridge_formal.sh --loop"; else nohup scripts/monitor_bridge_formal.sh --loop --interval 1800 > exp_logs/monitoring/bridge_formal_monitor_daemon.out 2>&1 & echo $! > exp_logs/monitoring/bridge_formal_monitor.pid; cat exp_logs/monitoring/bridge_formal_monitor.pid; fi'
```

Runtime state:

```text
pid=2369147
cmd=bash scripts/monitor_bridge_formal.sh --loop --interval 1800
pid_file=/work/1/ua04001/projects/selective-agentRL/exp_logs/monitoring/bridge_formal_monitor.pid
daemon_stdout=/work/1/ua04001/projects/selective-agentRL/exp_logs/monitoring/bridge_formal_monitor_daemon.out
structured_log=/work/1/ua04001/projects/selective-agentRL/exp_logs/monitoring/bridge_formal_monitor.log
```

First daemon iteration:

```text
2026-07-03 14:47:27 JST
8059932 bridge_200 ua04001 qw 07/03/2026 13:23:44 slots=384
formal_log_missing=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/bridge_search_r1_formal200_nodef2_wandb.8059932.log
checkpoint_root_missing=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/checkpoints/bridge_search_r1/bridge-search-r1-7b-formal200-nodef2-wandb-tsubame_8059932
```

This daemon only performs queue/accounting and file-log checks every 1800s; it
does not load models, start Ray, or run training on the login node.

## 2026-07-03 14:48 JST: Manual recheck while daemon is alive

Daemon health:

```bash
ssh tsubame 'cd /work/1/ua04001/projects/selective-agentRL && if [ -f exp_logs/monitoring/bridge_formal_monitor.pid ]; then pid=$(cat exp_logs/monitoring/bridge_formal_monitor.pid); ps -p "$pid" -o pid,ppid,etime,cmd; else echo no_pid_file; fi'
```

Observed:

```text
PID=2369147
CMD=bash scripts/monitor_bridge_formal.sh --loop --interval 1800
ELAPSED=00:01:25
```

Manual monitor command:

```bash
ssh tsubame 'cd /work/1/ua04001/projects/selective-agentRL && scripts/monitor_bridge_formal.sh --once'
```

Observed state:

```text
2026-07-03 14:48:52 JST
8059932 bridge_200 ua04001 qw 07/03/2026 13:23:44 slots=384
formal_log_missing=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/bridge_search_r1_formal200_nodef2_wandb.8059932.log
checkpoint_root_missing=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/checkpoints/bridge_search_r1/bridge-search-r1-7b-formal200-nodef2-wandb-tsubame_8059932
audit_root_missing=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/bridge_search_r1/trajectory_dumps/bridge-search-r1-7b-formal200-nodef2-wandb-tsubame_8059932/retrieval_audit
validation_root_missing=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/bridge_search_r1/trajectory_dumps/bridge-search-r1-7b-formal200-nodef2-wandb-tsubame_8059932/validation
```

Decision:

- Continue waiting for `node_f=2` scheduling.
- Do not submit a duplicate formal job while `8059932` remains active.
- Once it enters `r`, verify Ray `READY 8.0`, retriever `faiss 1.8.0 gpus 4`,
  W&B online logging, initial full validation, and checkpoint cadence.

## 2026-07-03 14:55 JST: Local guard checks while formal job queues

The `node_f=2` formal job is still waiting for scheduling, so no training
configuration was changed. Re-ran local guard checks to keep the current
instrumentation and wrapper state verified.

Commands:

```bash
.venv/bin/python -m pytest -q \
  verl_tool/bilevel_rag/tests/test_event_metrics.py \
  verl_tool/bilevel_rag/tests/test_retrieval_audit.py \
  verl_tool/bilevel_rag/tests/test_eta_checkpoint.py

bash -n \
  scripts/monitor_bridge_formal.sh \
  scripts/tsubame/bridge_search_r1_nodef2_formal200_wandb.sh \
  scripts/tsubame/bridge_search_r1_nodef2_formal200_resume_wandb.sh \
  scripts/tsubame/bridge_search_r1_nodeh2_preflight1_wandb.sh

ssh tsubame 'qstat | awk "NR==1 || /8059932|bridge_200/"'
```

Results:

```text
10 passed in 4.33s
bash -n: passed
8059932 bridge_200 ua04001 qw 07/03/2026 13:23:44 slots=384
```

Interpretation:

- Bilevel W&B/event metrics tests are still passing.
- Formal, resume, preflight, and monitor wrappers parse cleanly.
- Formal job remains queued; no duplicate submission.

## 2026-07-03 14:58 JST: W&B metric catalog

While formal `8059932` is queued, added a BRIDGE/Search-R1 W&B metric catalog:

```text
exp_logs/bridge_search_r1/wandb_metrics_catalog.md
```

This document maps the custom `bilevel/*` metrics to their code sources and
intended run-time interpretation. It covers:

- event coverage and retrieval health;
- internal top-k truncation;
- selected-rank and retrieved-document diagnostics;
- eta schedule, eta loss, posterior-credit, and theta-likelihood metrics;
- retrieval audit file metrics;
- standard Verl/VerlTool metrics to read alongside the custom curves;
- first-run W&B sanity gates for `8059932`.

## 2026-07-03 15:00 JST: Formal 200-step run manifest

Formal job `8059932` remains queued. Added a standalone manifest for the exact
formal 200-step job settings:

```text
exp_logs/bridge_search_r1/formal200_run_manifest.md
```

It records:

- TSUBAME job id, resource request, script chain, and output paths;
- training and retriever environments;
- model/data/index/corpus paths;
- PPO, rollout, tool, retriever, eta, theta-likelihood, audit, checkpoint,
  validation, W&B, and resume settings;
- first runtime gates to check when the job enters `r`.

## 2026-07-03 15:04 JST: Prepared decoupled baseline wrappers

Formal job `8059932` remains queued, so no additional jobs were submitted. While
waiting, prepared two node_f=2 wrappers for the Search-R1 7B decoupled
baselines from `docs/plans/plans.md`.

New wrappers:

```text
scripts/tsubame/bridge_search_r1_nodef2_decoupled_rag200_wandb.sh
scripts/tsubame/bridge_search_r1_nodef2_decoupled_rl200_wandb.sh
```

They both reuse the already-validated formal 200-step wrapper:

```text
scripts/tsubame/bridge_search_r1_nodef2_formal200_wandb.sh
```

Decoupled-RAG override:

```text
RUN_PROFILE=decoupled-rag200-nodef2-wandb
ETA_RL_WEIGHT=0.0
ETA_RL_WEIGHT_VALUES=[0.0]
RETRIEVER_RL_CREDIT=posterior_topk
```

Decoupled-RL override:

```text
RUN_PROFILE=decoupled-rl200-nodef2-wandb
ETA_RL_WEIGHT=1.0
ETA_RL_WEIGHT_VALUES=[1.0]
RETRIEVER_RL_CREDIT=selected
```

`RETRIEVER_RL_CREDIT=selected` is required for strict Decoupled-RL because
`BilevelEtaManager.uses_theta_likelihood()` only skips theta likelihood when
`eta_rl_weight=1.0` and retriever credit is `selected`.

RAG-then-RL is not wrapped yet: upstream
`verl_tool/bilevel_rag/scripts/baseline_rag_before_rl.sh` is a two-phase script
that still assumes old `/ephemeral/quan` defaults and direct access to the
training launcher. It needs a separate TSUBAME Ray launcher adaptation before
formal use.

## 2026-07-03 15:06 JST: RAG-then-RL adaptation note

Added a focused adaptation note:

```text
exp_logs/bridge_search_r1/rag_then_rl_adaptation_notes.md
```

Decision:

- Do not edit `scripts/tsubame/bridge_search_r1_gpu1x8_wandb.sh` while formal
  job `8059932` is queued, because the queued formal wrapper will call that
  shared launcher when it starts.
- RAG-then-RL needs a two-phase entry under one Ray allocation, so it should be
  wrapped only after the shared launcher can be changed and re-smoked without
  risking the already-submitted formal job.
- The note records the needed TSUBAME path overrides and the open design choice
  around whether the RL phase should run `200` updates after RAG or `180`
  updates for 200 total phase steps.

## 2026-07-03 15:09 JST: Current status index

Added a compact current status index:

```text
exp_logs/bridge_search_r1/current_status.md
```

It summarizes the active formal job, smoke evidence, monitor daemon, startup
gates, resume plan, prepared baseline wrappers, RAG-then-RL adaptation note, and
source-of-truth documents. This is intended as the next entry point for
continuing work after context compaction or a long queue wait.

## 2026-07-03 15:15 JST: Full local bilevel test pass after CPU fallback

While formal job `8059932` was still queued, expanded local regression coverage
from the targeted event/audit/eta tests to the full bilevel test directory:

```bash
.venv/bin/python -m pytest -q verl_tool/bilevel_rag/tests
```

Initial result:

```text
34 passed, 2 failed
```

Failure:

- `test_theta_trimming.py` CPU-only tests produced CPU logits.
- `verl.utils.torch_functional.logprobs_from_logits()` selected the installed
  flash-attn/Triton cross entropy because flash-attn is importable in the local
  env.
- That CUDA path failed on CPU tensors with `RuntimeError: invalid argument to
  exchangeDevice`.

Grounding:

- PyTorch official docs support standard CPU log-prob extraction via
  `torch.nn.functional.log_softmax` plus `torch.gather`.
- The local verl utility already provides `logprobs_from_logits_v2`, a torch
  fallback implementation.

Change:

```text
verl_tool/bilevel_rag/workers/fsdp_workers.py
```

Added `_logprobs_from_logits_for_device()`:

```text
CPU logits -> logprobs_from_logits_v2
non-CPU logits -> existing logprobs_from_logits
```

This avoids changing `verl/` core and preserves the GPU/formal training path.

Verification:

```bash
.venv/bin/python -m pytest -q verl_tool/bilevel_rag/tests
bash -n scripts/monitor_bridge_formal.sh \
  scripts/tsubame/bridge_search_r1_nodef2_formal200_wandb.sh \
  scripts/tsubame/bridge_search_r1_nodef2_formal200_resume_wandb.sh \
  scripts/tsubame/bridge_search_r1_nodef2_decoupled_rag200_wandb.sh \
  scripts/tsubame/bridge_search_r1_nodef2_decoupled_rl200_wandb.sh
ssh tsubame 'cd /work/1/ua04001/projects/selective-agentRL && /work/1/ua04001/venvs/verltool-bridge/bin/python -m py_compile verl_tool/bilevel_rag/workers/fsdp_workers.py'
```

Results:

```text
36 passed in 5.47s
bash -n: passed
remote py_compile: passed
```

Formal job state at the same check:

```text
8059932 bridge_200 ua04001 qw 07/03/2026 13:23:44 slots=384
```

## 2026-07-03 15:20 JST: Formal monitor still queued, smoke evidence intact

Manual TSUBAME check:

```bash
ssh tsubame 'date "+%F %T %Z"; qstat | awk "NR==1 || /8059932|bridge_200|bridge/"; qstat -j 8059932 2>/dev/null | egrep "job_number|job_name|submission_time|hard_resource_list|queue_name|usage|scheduling info|error reason|state" || true'
ssh tsubame 'for p in /gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/bridge_search_r1_formal200_nodef2_wandb.8059932.log /gs/bs/tga-digitaltwin/sasya/selective-agentRL/checkpoints/bridge_search_r1/bridge-search-r1-7b-formal200-nodef2-wandb-tsubame_8059932 /gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/bridge_search_r1/trajectory_dumps/bridge-search-r1-7b-formal200-nodef2-wandb-tsubame_8059932/retrieval_audit /gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/bridge_search_r1/trajectory_dumps/bridge-search-r1-7b-formal200-nodef2-wandb-tsubame_8059932/validation; do if test -e "$p"; then echo EXISTS:$p; ls -ld "$p"; else echo MISSING:$p; fi; done'
```

Result:

```text
2026-07-03 15:20:35 JST
8059932 bridge_200 ua04001 qw 07/03/2026 13:23:44 slots=384
hard_resource_list=gn_mig=8,h_rt=86400,m_mem_free=3.9G,njobs=1
formal_log_missing=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/bridge_search_r1_formal200_nodef2_wandb.8059932.log
checkpoint_root_missing=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/checkpoints/bridge_search_r1/bridge-search-r1-7b-formal200-nodef2-wandb-tsubame_8059932
audit_root_missing=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/bridge_search_r1/trajectory_dumps/bridge-search-r1-7b-formal200-nodef2-wandb-tsubame_8059932/retrieval_audit
validation_root_missing=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/bridge_search_r1/trajectory_dumps/bridge-search-r1-7b-formal200-nodef2-wandb-tsubame_8059932/validation
```

The monitor daemon remains alive:

```text
pid=2369147
cmd=bash scripts/monitor_bridge_formal.sh --loop --interval 1800
latest_log_mtime=2026-07-03 15:17:34 JST
```

Interpretation:

- Formal job `8059932` has not started yet; there is no startup failure log.
- No duplicate formal or decoupled baseline jobs were submitted.
- Fresh supercomputer smoke `8060037` remains the latest end-to-end smoke proof
  for the current BRIDGE Search-R1 code/env path.

## 2026-07-03 15:23 JST: Short formal queue recheck

Result:

```text
2026-07-03 15:23:15 JST
8059932 bridge_200 ua04001 qw 07/03/2026 13:23:44 slots=384
formal_log_missing=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/bridge_search_r1_formal200_nodef2_wandb.8059932.log
checkpoint_root_missing=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/checkpoints/bridge_search_r1/bridge-search-r1-7b-formal200-nodef2-wandb-tsubame_8059932
audit_root_missing=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/bridge_search_r1/trajectory_dumps/bridge-search-r1-7b-formal200-nodef2-wandb-tsubame_8059932/retrieval_audit
validation_root_missing=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/bridge_search_r1/trajectory_dumps/bridge-search-r1-7b-formal200-nodef2-wandb-tsubame_8059932/validation
monitor_daemon_pid=2369147 alive
```

Interpretation unchanged: `8059932` is still waiting for `node_f=2`
scheduling, not failing at startup.

## 2026-07-03 15:26 JST: Pre-start hparam and W&B metrics audit

Formal job `8059932` was still queued, so no runtime gates could be checked.
Used the queue wait to re-audit the formal wrapper, shared launcher, recipe
script, metrics catalog, and trainer metrics path.

Commands:

```bash
sed -n '1,220p' scripts/tsubame/bridge_search_r1_nodef2_formal200_wandb.sh
rg -n "TOTAL_TRAINING_STEPS|TRAIN_BATCH_SIZE|ROLLOUT_N|VAL_BEFORE_TRAIN|WANDB|BILEVEL|ETA|Q_TEMPERATURE|POSTERIOR|RETRIEVER|TOPK|SAVE_FREQ|TEST_FREQ|trainer.logger|wandb|bilevel/" \
  scripts/tsubame/bridge_search_r1_gpu1x8_wandb.sh \
  verl_tool/bilevel_rag/scripts/train_search_r1_3b_bilevel.sh \
  exp_logs/bridge_search_r1/wandb_metrics_catalog.md \
  exp_logs/bridge_search_r1/formal200_run_manifest.md
rg -n "bilevel/|wandb|Tracking|log_metrics|raw_event_count|eta_update|theta|retrieval_audit" \
  verl_tool/bilevel_rag/rag/events.py \
  verl_tool/bilevel_rag/trainer/ray_trainer.py \
  verl_tool/bilevel_rag/workers/fsdp_workers.py \
  verl_tool/bilevel_rag/tests/test_event_metrics.py
ssh tsubame 'cd /work/1/ua04001/projects/selective-agentRL && /work/1/ua04001/venvs/verltool-bridge/bin/python -m py_compile verl_tool/bilevel_rag/trainer/ray_trainer.py verl_tool/bilevel_rag/rag/events.py verl_tool/bilevel_rag/workers/fsdp_workers.py'
```

Result:

- Formal wrapper still targets `node_f=2`, 8 Ray GPUs across 2 hosts, 24h
  walltime, W&B `team-sasya/bridge_search_r1`, and the isolated GPU-FAISS
  retriever env.
- Recipe-aligned defaults retained: `ROLLOUT_N=16`, `TRAIN_BATCH_SIZE=512`,
  `TOPK=3`, `ETA_RL_WEIGHT=0.8`, `Q_TEMPERATURE=0.4`,
  `POSTERIOR_TEMPERATURE=0.5`, `RETRIEVER_RL_CREDIT=posterior_topk`, and
  `TRAINER_LOGGER=["console","wandb"]`.
- Formal-run overrides are intentional and documented in
  `formal200_run_manifest.md`: `TOTAL_TRAINING_STEPS=200`,
  `VAL_BEFORE_TRAIN=True`, `VAL_MAX_SAMPLES=-1`, `SAVE_FREQ=10`,
  `TEST_FREQ=20`, and `RETRIEVAL_AUDIT_FREQ=20`.
- Metrics path remains:
  `summarize_bilevel_events()` -> `_run_bilevel_updates()` ->
  `metrics.update(...)` -> `Tracking(... logger=["console","wandb"])` ->
  `logger.log(data=metrics, step=global_step)`.
- Remote training env `py_compile` passed for `ray_trainer.py`, `events.py`,
  and `fsdp_workers.py`.

First W&B sanity metrics once formal starts:

```text
bilevel/num_events
bilevel/event_row_frac
bilevel/eta_update_skipped
bilevel/eta_update_interval
bilevel/theta_likelihood_rows
bilevel/retrieval_audit_events
```

## 2026-07-03 15:38 JST: Queue wait blocking state

Repeated manual checks after the 15:26 pre-start audit show the same state:

```text
2026-07-03 15:38:05 JST
8059932 bridge_200 ua04001 qw 07/03/2026 13:23:44 slots=384
formal_log_missing=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/bridge_search_r1_formal200_nodef2_wandb.8059932.log
monitor_daemon_pid=2369147 alive
monitor_log_mtime=2026-07-03 15:17:34 JST
```

Interpretation:

- Smoke/preflight work is complete enough to justify the formal submission.
- Formal job `8059932` is submitted but has not started.
- There is no formal startup failure log and no partial checkpoint/audit output.
- The remaining blocker is external TSUBAME scheduling for `node_f=2`.
- The lightweight monitor daemon continues to poll every 30 minutes from the
  TSUBAME login node and does not run training work there.

When `qstat` changes from `qw` to `r`, inspect these gates immediately:

```text
formal log exists
Ray READY 8.0
retriever faiss 1.8.0 gpus 4
retriever /health and /retrieve return 200
tool server /health and /get_observation return 200
W&B run appears under team-sasya/bridge_search_r1
initial full validation starts
first training step emits bilevel/* metrics
checkpoint root appears
```

## 2026-07-03 16:38 JST: Submitted Task 1 decoupled ablations

Question: can the other Task 1 ablations be queued together, and can they be
done correctly?

Assessment:

- Decoupled-RAG and Decoupled-RL are safe to queue now. They reuse the already
  validated formal `node_f=2` wrapper and only override eta-side settings.
- RAG-then-RL is not safe to queue now. It requires a two-phase launcher path
  and would need a default-preserving shared launcher change; that shared
  launcher is still needed by queued formal job `8059932`.

Grounding checked:

```bash
sed -n '1,95p' docs/plans/plans.md
bash -n scripts/tsubame/bridge_search_r1_nodef2_decoupled_rag200_wandb.sh \
  scripts/tsubame/bridge_search_r1_nodef2_decoupled_rl200_wandb.sh \
  scripts/tsubame/bridge_search_r1_nodef2_formal200_wandb.sh \
  scripts/tsubame/bridge_search_r1_gpu1x8_wandb.sh \
  verl_tool/bilevel_rag/scripts/train_search_r1_3b_bilevel.sh
ssh tsubame 'cd /work/1/ua04001/projects/selective-agentRL && bash -n scripts/tsubame/bridge_search_r1_nodef2_decoupled_rag200_wandb.sh scripts/tsubame/bridge_search_r1_nodef2_decoupled_rl200_wandb.sh scripts/tsubame/bridge_search_r1_nodef2_formal200_wandb.sh scripts/tsubame/bridge_search_r1_gpu1x8_wandb.sh verl_tool/bilevel_rag/scripts/train_search_r1_3b_bilevel.sh'
```

Submission commands:

```bash
ssh tsubame 'cd /work/1/ua04001/projects/selective-agentRL && qsub -g tga-digitaltwin scripts/tsubame/bridge_search_r1_nodef2_decoupled_rag200_wandb.sh'
ssh tsubame 'cd /work/1/ua04001/projects/selective-agentRL && qsub -g tga-digitaltwin scripts/tsubame/bridge_search_r1_nodef2_decoupled_rl200_wandb.sh'
```

Submitted jobs:

```text
8061368 bridge_rag qw 07/03/2026 16:38:09 slots=384
8061369 bridge_rl  qw 07/03/2026 16:38:09 slots=384
```

Decoupled-RAG planned run:

```text
job_id=8061368
script=scripts/tsubame/bridge_search_r1_nodef2_decoupled_rag200_wandb.sh
run_name=bridge-search-r1-7b-decoupled-rag200-nodef2-wandb-tsubame_8061368
log=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/bridge_search_r1_decoupled_rag200_nodef2_wandb.8061368.log
ETA_RL_WEIGHT=0.0
ETA_RL_WEIGHT_VALUES=[0.0]
RETRIEVER_RL_CREDIT=posterior_topk
```

Decoupled-RL planned run:

```text
job_id=8061369
script=scripts/tsubame/bridge_search_r1_nodef2_decoupled_rl200_wandb.sh
run_name=bridge-search-r1-7b-decoupled-rl200-nodef2-wandb-tsubame_8061369
log=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/bridge_search_r1_decoupled_rl200_nodef2_wandb.8061369.log
ETA_RL_WEIGHT=1.0
ETA_RL_WEIGHT_VALUES=[1.0]
RETRIEVER_RL_CREDIT=selected
```

Both inherit formal wrapper settings:

```text
node_f=2
TOTAL_TRAINING_STEPS=200
TRAIN_BATCH_SIZE=512
ROLLOUT_N=16
VAL_BEFORE_TRAIN=True
VAL_MAX_SAMPLES=-1
SAVE_FREQ=10
TEST_FREQ=20
WANDB_ENTITY=team-sasya
WANDB_PROJECT=bridge_search_r1
```

Monitor adjustment:

- `scripts/monitor_bridge_formal.sh` now accepts optional `--job-log` /
  `BRIDGE_JOB_LOG`, because decoupled wrapper stdout paths differ from the
  formal default path.
- This does not change the formal default monitor behavior.

Decoupled monitor daemons:

```text
bridge_rag_monitor_pid=4117724
bridge_rag_monitor_log=exp_logs/monitoring/bridge_rag_monitor.log
bridge_rl_monitor_pid=4117755
bridge_rl_monitor_log=exp_logs/monitoring/bridge_rl_monitor.log
```

First monitor check:

```text
2026-07-03 16:39 JST
8059932 bridge_200 qw
8061368 bridge_rag qw
8061369 bridge_rl  qw
decoupled logs/checkpoints/audits/validation dumps missing because jobs have not started
```

## 2026-07-04 19:24 JST: Formal failed after step 1; ablations held

Status check:

```bash
ssh tsubame 'date "+%F %T %Z"; qstat | awk "NR==1 || /8059932|8061368|8061369|bridge_200|bridge_rag|bridge_rl/"'
ssh tsubame 'for j in 8059932 8061368 8061369; do echo === qacct $j ===; qacct -j $j 2>/dev/null | egrep "jobnumber|jobname|qname|hostname|qsub_time|start_time|end_time|failed|exit_status|ru_wallclock|maxvmem|maxrss|slots|submit_cmd" || echo no_qacct_yet; done'
```

Formal result:

```text
job_id=8059932
jobname=bridge_200
start_time=07/03/2026 16:55:41.349
end_time=07/03/2026 20:23:49.584
failed=0
exit_status=1
ru_wallclock=12488.235
maxvmem=15.264T
maxrss=774.863G
wandb=https://wandb.ai/team-sasya/bridge_search_r1/runs/noykyim7
```

What worked:

```text
retriever faiss 1.8.0 gpus 4
retriever /health and /retrieve 200
tool server /get_observation 200
W&B online run created
initial full validation metrics logged at step 0
training step 1 metrics logged, including bilevel/* metrics
validation dump written:
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/bridge_search_r1/trajectory_dumps/bridge-search-r1-7b-formal200-nodef2-wandb-tsubame_8059932/validation/0.jsonl
```

Step 0 validation metrics included:

```text
val-core/searchR1_nq/reward/mean@1=0.21024930747922438
val-core/searchR1_triviaqa/reward/mean@1=0.3847785733227261
val-core/searchR1_popqa/reward/mean@1=0.2740590173126796
val-core/searchR1_hotpotqa/reward/mean@1=0.11046590141796084
val-core/searchR1_2wikimultihopqa/reward/mean@1=0.045165394402035625
val-core/searchR1_musique/reward/mean@1=0.037236243276789406
val-core/searchR1_bamboogle/reward/mean@1=0.216
```

Step 1 train metrics included:

```text
training/global_step=1
bilevel/num_events=7812
bilevel/event_row_frac=0.6771240234375
bilevel/events_per_rollout_row=0.95361328125
bilevel/eta_update_skipped=1
bilevel/eta_update_interval=2
perf/cpu_memory_used_gb=201.67853927612305
timing_s/step=1387.3517284310074
```

Failure:

```text
ray.exceptions.OutOfMemoryError
Memory on node 10.28.10.67 was 717.31GB / 755.03GB, exceeding Ray threshold 0.95.
Ray killed TaskRunner.run / TaskRunner.__init actor with actual memory used 596.99GB.
vLLM EngineCore then died as a downstream effect.
No checkpoint was written because SAVE_FREQ=10 and the run failed before global_step_10.
No retrieval audit was written because RETRIEVAL_AUDIT_FREQ=20 and the run failed before global_step_20.
```

Immediate mitigation:

```bash
ssh tsubame 'qhold 8061368 8061369'
```

Result:

```text
8061368 bridge_rag hqw
8061369 bridge_rl  hqw
```

Rationale:

- Decoupled-RAG and Decoupled-RL inherit the same node_f=2 formal wrapper and
  therefore the same high-memory train batch / rollout path.
- Letting them start before a mitigation would likely waste another node_f=2
  allocation and fail similarly.
- The hold is reversible with `qrls 8061368 8061369` after a reviewed
  mitigation.

Next technical question:

- Determine a mitigation that preserves the paper/recipe comparison as much as
  possible. Candidate directions to verify against Ray docs, VerlTool recipe,
  and local implementation before changing code/config: reduce per-step CPU
  retention, reduce validation/rollout memory pressure, or adjust Ray memory
  monitor behavior only if safe on TSUBAME node_f memory.
