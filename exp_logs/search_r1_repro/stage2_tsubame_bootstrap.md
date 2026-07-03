# TSUBAME Bootstrap Log

Date: 2026-06-29 JST
Workspace synced from: `/data1/sasya/project/selective-agentRL`
Remote repo root: `/work/1/ua04001/projects/selective-agentRL`

## Login Checks

Command:

```bash
ssh -o BatchMode=yes -o ConnectTimeout=10 tsubame 'hostname; whoami; date'
```

Result:

- Host: `login2`
- User: `ua04001`
- Date: `Mon Jun 29 03:58:33 AM JST 2026`

Queue:

- `qstat` initially returned no active jobs.

Point balance:

- `tga-digitaltwin`: deposit `67.50`, balance `1961.85`
- `tga-sasya`: balance `0.00`

Disk:

- `/gs/fs/tga-digitaltwin`: `1893.67 / 2000.00 GB`, file count `5.80M / 4.00M`
- `/gs/bs/tga-digitaltwin`: `90207.86 / 200000.00 GB`, file count `2.57M / 400.00M`

Implication:

- Avoid adding files under `/gs/fs` because inode/file count is over the displayed quota.
- Use `/gs/bs/tga-digitaltwin/sasya/selective-agentRL` for logs, data, checkpoints, caches, and outputs.
- Use `/work/1/ua04001` for repo checkout and conda envs.

## Remote Directories

Created:

```bash
/work/1/ua04001/projects/selective-agentRL
/work/1/ua04001/conda/envs
/work/1/ua04001/conda/pkgs
/work/1/ua04001/pip-cache
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/{logs,outputs,data,checkpoints,tmp,wandb,wandb-cache}
/gs/bs/tga-digitaltwin/sasya/hf-cache
```

## Scripts Added

- `scripts/tsubame/setup_verltool_env.sh`
  - Resource: `cpu_8=1`, wall time `4:00:00`
  - Builds `verltool` and `search-retriever` conda envs under `/work/1/ua04001/conda/envs`
  - Pins training env to `transformers>=4.55.2,<5`
  - Installs `flash-attn==2.8.3`
  - Saves freeze files under `$LOG_ROOT/env`

- `scripts/tsubame/prepare_search_r1_data.sh`
  - Resource: `cpu_8=1`, wall time `8:00:00`
  - Downloads and assembles Search-R1 retriever index/corpus under `$DATA_ROOT/search_r1`
  - Generates train/test parquet under `$DATA_ROOT/search_r1/training_data`

- `scripts/tsubame/search_r1_smoke_node_f.sh`
  - Resource: `node_f=1`, wall time `2:00:00`
  - Starts retriever inside the job
  - Runs `scripts/search_r1_local_smoke.sh` on 4 visible H100 GPUs
  - Uses `Qwen/Qwen2.5-7B` by default and writes logs to `$LOG_ROOT/search_r1_smoke`

All three scripts passed local `bash -n`.

## Code Sync

Command:

```bash
rsync -az --delete \
  --exclude '.git' \
  --exclude '__pycache__' \
  --exclude '*.pyc' \
  --exclude '.venv' \
  --exclude '/wandb/' \
  --exclude '/outputs/' \
  --exclude '/checkpoints/' \
  --exclude '/verl_step_records/' \
  --exclude '/data/' \
  ./ tsubame:/work/1/ua04001/projects/selective-agentRL/
```

Remote verification:

- `AGENT.md`, `pyproject.toml`, `requirements.txt`, `verl/pyproject.toml`, and `verl/requirements.txt` exist remotely.
- TSUBAME scripts are executable remotely.

## Submitted Jobs

Environment setup:

```bash
ssh tsubame 'cd /work/1/ua04001/projects/selective-agentRL && qsub -g tga-digitaltwin scripts/tsubame/setup_verltool_env.sh'
```

Result:

- Job ID: `8026415`
- Job name: `verltool_setup`
- State at first check: running
- Exec host: `r3n1`
- Resource: `cpu_8=1`
- Log: `/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/verltool_setup.8026415.log`

Initial log check:

- Conda environment creation for `/work/1/ua04001/conda/envs/verltool` started successfully.

Final result:

- `qacct -j 8026415` returned `exit_status 1`.
- The failure happened while installing `flash-attn==2.8.3`.
- Log symptom:

```text
error: [Errno 18] Invalid cross-device link:
'flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp310-cp310-linux_x86_64.whl'
-> '/gs/bs/work/1/ua04001/pip-cache/.../flash_attn-2.8.3-cp310-cp310-linux_x86_64.whl'
```

Fix applied to `scripts/tsubame/setup_verltool_env.sh`:

- Set `JOB_TMP=${T4TMPDIR:-/tmp}` and `PIP_CACHE_DIR=$JOB_TMP/pip-cache`, so `flash-attn` build/cache files stay on the same local filesystem during the job.
- Re-pinned the training env after extras install with:

```bash
python -m pip install 'numpy<2.0.0' 'transformers>=4.55.2,<5'
```

Reason:

- The first attempt also showed `verl 0.7.0.dev0 requires numpy<2.0.0`, while extras had installed `numpy 2.2.6`.

Environment setup retry:

```bash
ssh tsubame 'cd /work/1/ua04001/projects/selective-agentRL && qsub -g tga-digitaltwin scripts/tsubame/setup_verltool_env.sh'
```

Result:

- Job ID: `8026477`
- Job name: `verltool_setup`
- Exec host: `r3n2`
- Resource: `cpu_8=1`
- Log: `/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/verltool_setup.8026477.log`
- `qacct -j 8026477` returned `exit_status 0`.

Sanity checks from the successful setup:

- Training env:
  - `torch 2.8.0+cu128`
  - `transformers 4.57.6`
  - `ray 2.55.1`
  - `vllm 0.11.0`
  - `verl 0.7.0.dev`
  - `verl_tool import ok`
- Retriever env:
  - `faiss 1.8.0`
  - `torch 2.12.1+cu130`
  - `transformers 5.12.1`
  - `datasets 5.0.0`
  - CPU setup job reported `torch.cuda.is_available() == False` and `faiss.get_num_gpus() == 0`, expected on `cpu_8`; GPU behavior will be checked in the `node_f` smoke job.

Freeze files:

```text
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/env/pip_freeze_verltool.8026477.txt
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/env/pip_freeze_search_retriever.8026477.txt
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/env/conda_list_search_retriever.8026477.txt
```

Data preparation:

```bash
ssh tsubame 'cd /work/1/ua04001/projects/selective-agentRL && qsub -g tga-digitaltwin scripts/tsubame/prepare_search_r1_data.sh'
```

Result:

- Job ID: `8026482`
- Job name: `search_r1_data`
- Final status: `qacct -j 8026482` returned `exit_status 0`
- Exec host: `r21n6`
- Resource: `cpu_8=1`
- Log: `/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/search_r1_data.8026482.log`
- Runtime: `start_time 2026-06-29 04:31:13 JST`, `end_time 2026-06-29 04:38:52 JST`

Generated data:

- Retriever index dir: `/gs/bs/tga-digitaltwin/sasya/selective-agentRL/data/search_r1/retriever_index`
  - `e5_Flat.index`: `61G`
  - `wiki-18.jsonl`: `14G`
  - `part_aa`: `40G`
  - `part_ab`: `21G`
- Training data dir: `/gs/bs/tga-digitaltwin/sasya/selective-agentRL/data/search_r1/training_data`
  - `train.parquet`: `339M`, shape `(169615, 6)`
  - `test.parquet`: `69M`, shape `(51713, 6)`
  - Columns: `data_source`, `prompt`, `ability`, `reward_model`, `extra_info`, `metadata`

Smoke job:

```bash
ssh tsubame 'cd /work/1/ua04001/projects/selective-agentRL && qsub -g tga-digitaltwin scripts/tsubame/search_r1_smoke_node_f.sh'
```

Result:

- Job ID: `8026489`
- Job name: `search_r1_smoke`
- Resource: `node_f=1`
- Log: `/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/search_r1_smoke.8026489.log`
- Final status: `qacct -j 8026489` returned `exit_status 1`

Successful checks before failure:

- Allocated host: `r4n7`
- `nvidia-smi` saw four full `NVIDIA H100` GPUs, MIG disabled.
- Retriever server started and generated:
  - `/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/search_r1_smoke/retriever.8026489.log`
  - `/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/search_r1_smoke/retriever_probe.8026489.json`
- Training env sanity inside `node_f` passed:
  - `torch 2.8.0+cu128 cuda True 4`
  - `transformers 4.57.6`
  - `vllm 0.11.0`
  - `verl_tool import ok`

Failure:

```text
Missing MODEL_PATH=Qwen/Qwen2.5-7B
```

Cause:

- Official Search-R1 recipe `examples/train/search_r1/train_7b.sh` uses `model_name="Qwen/Qwen2.5-7B"` and passes it to `actor_rollout_ref.model.path`.
- Our local smoke helper `scripts/search_r1_local_smoke.sh` is stricter and requires `MODEL_PATH` to already be a local directory.
- The first TSUBAME wrapper passed the Hugging Face repo id directly, so the local directory check failed before training started.

Fix applied to `scripts/tsubame/search_r1_smoke_node_f.sh`:

- Keep `scripts/search_r1_local_smoke.sh` unchanged.
- In the TSUBAME wrapper, if `MODEL_PATH`/`MODEL_ID` is not already a directory, call Hugging Face Hub `snapshot_download(repo_id=..., cache_dir=$HF_HUB_CACHE)` from the `verltool` env.
- Pass the returned local snapshot directory as `MODEL_PATH`.
- Record the resolved path in:

```text
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/search_r1_smoke/model_path.$JOB_ID.txt
```

Basis:

- Local source: `examples/train/search_r1/train_7b.sh` uses `Qwen/Qwen2.5-7B` as the official recipe model id.
- Official Hugging Face Hub download guide documents `snapshot_download()` as the helper for downloading a whole repository and returning its local snapshot path: `https://huggingface.co/docs/huggingface_hub/guides/download`.

Smoke retry:

```bash
ssh tsubame 'cd /work/1/ua04001/projects/selective-agentRL && qsub -g tga-digitaltwin scripts/tsubame/search_r1_smoke_node_f.sh'
```

Result:

- Job ID: `8026496`
- Job name: `search_r1_smoke`
- Resource: `node_f=1`
- Log: `/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/search_r1_smoke.8026496.log`
- Final status: `qacct -j 8026496` returned `exit_status 1`

Successful checks before failure:

- Retriever server started and generated:
  - `/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/search_r1_smoke/retriever.8026496.log`
  - `/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/search_r1_smoke/retriever_probe.8026496.json`
- Training env sanity inside `node_f` passed:
  - `torch 2.8.0+cu128 cuda True 4`
  - `transformers 4.57.6`
  - `vllm 0.11.0`
  - `verl_tool import ok`
- Model snapshot was downloaded/resolved:
  - Input: `Qwen/Qwen2.5-7B`
  - Resolved path: `/gs/bs/tga-digitaltwin/sasya/hf-cache/hub/models--Qwen--Qwen2.5-7B/snapshots/d149729398750b98c0af14eb82c78cfe92750796`
  - Cache size after download: `15G`

Failure:

```text
In 'ppo_trainer': Could not find 'data/legacy_data'
```

Cause:

- The first full repo sync used `--exclude 'data'`.
- That pattern excluded not only the root training-data directory, but also the code/config directory `verl_tool/trainer/config/data/`.
- Local file existed: `verl_tool/trainer/config/data/legacy_data.yaml`.
- Remote file was missing before the fix.

Fix:

- Re-synced the repo using root-anchored excludes:

```bash
rsync -az --delete \
  --exclude '.git' \
  --exclude '__pycache__' \
  --exclude '*.pyc' \
  --exclude '.venv' \
  --exclude '/wandb/' \
  --exclude '/outputs/' \
  --exclude '/checkpoints/' \
  --exclude '/verl_step_records/' \
  --exclude '/data/' \
  ./ tsubame:/work/1/ua04001/projects/selective-agentRL/
```

- Verified remotely:

```bash
test -f /work/1/ua04001/projects/selective-agentRL/verl_tool/trainer/config/data/legacy_data.yaml
```

Smoke retry after corrected repo sync:

```bash
ssh tsubame 'cd /work/1/ua04001/projects/selective-agentRL && qsub -g tga-digitaltwin scripts/tsubame/search_r1_smoke_node_f.sh'
```

Result:

- Job ID: `8026519`
- Job name: `search_r1_smoke`
- Resource: `node_f=1`
- Log: `/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/search_r1_smoke.8026519.log`
- Final status: `qacct -j 8026519` returned `exit_status 1`

Successful checks before failure:

- Retriever server started and probe succeeded.
- Model snapshot was reused from HF cache:
  - `/gs/bs/tga-digitaltwin/sasya/hf-cache/hub/models--Qwen--Qwen2.5-7B/snapshots/d149729398750b98c0af14eb82c78cfe92750796`
- Hydra config loaded successfully.
- Ray initialization started and printed:

```text
ray init kwargs: {'num_cpus': None, 'runtime_env': ...}
```

Failure:

```text
psutil.AccessDenied: (pid=1)
PermissionError: [Errno 1] Operation not permitted: '/proc/1/stat'
```

Cause:

- Ray 2.55.1 started dashboard-related processes by default.
- Current Ray source then calls `dashboard_process.children()`, which uses psutil's process-parent map and attempts to read `/proc/1/stat`.
- On TSUBAME compute nodes, ordinary jobs cannot read that proc entry.

Fix applied to `scripts/search_r1_local_smoke.sh`:

```bash
+ray_kwargs.ray_init.include_dashboard=False
+ray_kwargs.ray_init._temp_dir=${RAY_TMPDIR:-$LOG_DIR/ray}
```

Basis:

- Official Ray `ray.init` exposes `include_dashboard` for dashboard startup control.
- Current local Ray 2.55.1 signature confirms `include_dashboard: Optional[bool] = None`.
- Current Ray 2.55.1 source shows the failing psutil scan is only reached through dashboard child-process handling in `Node._get_system_processes_for_resource_isolation()`.
- Existing local bilevel Search-R1 script already uses `+ray_kwargs.ray_init._temp_dir="${ray_tmpdir}"` to keep Ray temp files under the runtime dir.

Smoke retry after Ray init override:

```bash
ssh tsubame 'cd /work/1/ua04001/projects/selective-agentRL && qsub -g tga-digitaltwin scripts/tsubame/search_r1_smoke_node_f.sh'
```

Result:

- Job ID: `8026525`
- Job name: `search_r1_smoke`
- Resource: `node_f=1`
- Log: `/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/search_r1_smoke.8026525.log`
- Final status: `qacct -j 8026525` returned `exit_status 1`

Failure:

- `include_dashboard=False` and `_temp_dir=/local/8026525/ray` were passed to `ray.init`.
- Ray 2.55.1 still started the dashboard API server process in minimal/no-frontend mode and still added it under `PROCESS_TYPE_DASHBOARD`.
- The same `/proc/1/stat` `psutil.AccessDenied(pid=1)` occurred.

Next fix:

- Pin Ray to the repository-pinned version:

```text
requirements.txt: ray==2.43.0
```

- Reason:
  - `verl` package metadata allows `ray[default]>=2.41.0`.
  - Ray community discussion reports the same `psutil.AccessDenied` family of regressions in newer Ray versions around process-parent/children scanning on restricted HPC-style systems: `https://discuss.ray.io/t/newly-introduced-changes-causing-psutil-accessdenied/23310`.
  - This is a lower-risk environment correction than patching Ray or trainer code.

Scripts updated:

- `scripts/tsubame/setup_verltool_env.sh` now pins `ray[default]==2.43.0` after the VerlTool extras install.
- Added `scripts/tsubame/pin_ray_2_43_sanity.sh`, a CPU sanity job that:
  - installs `ray[default]==2.43.0` into `/work/1/ua04001/conda/envs/verltool`
  - runs `ray.init(include_dashboard=False, _temp_dir=$T4TMPDIR/ray_sanity)`
  - writes `pip_freeze_verltool_ray243.$JOB_ID.txt`

Ray pin sanity job:

```bash
ssh tsubame 'cd /work/1/ua04001/projects/selective-agentRL && qsub -g tga-digitaltwin scripts/tsubame/pin_ray_2_43_sanity.sh'
```

Result:

- Job ID: `8026528`
- Job name: `ray243_sanity`
- Resource: `cpu_8=1`
- Log: `/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/ray243_sanity.8026528.log`
- Final status: `qacct -j 8026528` returned `exit_status 1`

Failure:

```text
ERROR: Could not install packages due to an OSError: [Errno 122] Disk quota exceeded
```

Cause:

- `/work/1/ua04001` has a separate `100G` quota and was full.
- Early setup had left `/work/1/ua04001/pip-cache` at `18G`.

Cleanup:

```bash
rm -rf /work/1/ua04001/pip-cache/*
```

Result:

- `/work/1/ua04001` changed from `100G/100G` used to `87G/100G` used, `14G` available.

Ray pin sanity retry:

```bash
ssh tsubame 'cd /work/1/ua04001/projects/selective-agentRL && qsub -g tga-digitaltwin scripts/tsubame/pin_ray_2_43_sanity.sh'
```

Result:

- Job ID: `8026532`
- Job name: `ray243_sanity`
- Resource: `cpu_8=1`
- Log: `/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/ray243_sanity.8026532.log`
- Final handling: job was deleted after proving this path is not usable for the smoke run.

Observation:

- `ray[default]==2.43.0` installed after clearing `/work` cache and started a local Ray instance.
- However, `vllm 0.11.0` requires `ray[cgraph]>=2.48.0`, so Ray 2.43.0 is incompatible with the official installed vLLM stack.

Revised fix:

- Keep vLLM-compatible Ray by restoring `ray[cgraph]==2.55.1`.
- Add a narrowly-scoped, env-gated compatibility patch in `verl_tool/trainer/main_ppo.py`:
  - env var: `VERLTOOL_RAY_HIDEPID_COMPAT=1`
  - catches only `psutil.AccessDenied` from Ray's `_get_system_processes_for_resource_isolation()`
  - falls back to the Ray processes already recorded in `self.all_processes`
- TSUBAME smoke wrapper enables the env var.
- `scripts/search_r1_local_smoke.sh` still passes:
  - `+ray_kwargs.ray_init.include_dashboard=False`
  - `+ray_kwargs.ray_init._temp_dir=${RAY_TMPDIR:-$LOG_DIR/ray}`
- Deleted `scripts/tsubame/pin_ray_2_43_sanity.sh`.
- Added `scripts/tsubame/ray_hidepid_sanity.sh`.

Ray hidepid sanity:

```bash
ssh tsubame 'cd /work/1/ua04001/projects/selective-agentRL && qsub -g tga-digitaltwin scripts/tsubame/ray_hidepid_sanity.sh'
```

Result:

- Job ID: `8026533`
- Job name: `ray_hidepid`
- Resource: `cpu_8=1`
- Log: `/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/ray_hidepid.8026533.log`
- Final handling: job was deleted after exposing two more environment details.

Observation:

- Installing `ray[cgraph]==2.55.1` upgraded `numpy` to `2.2.6`, conflicting with `verl 0.7.0.dev0` (`numpy<2.0.0`).
- The sanity script did not set `RAY_ENABLE_UV_RUN_RUNTIME_ENV=0`, so Ray failed earlier in `uv_runtime_env_hook.py` while calling `psutil.Process().parents()`.
- The TSUBAME smoke wrapper already sets `RAY_ENABLE_UV_RUN_RUNTIME_ENV=0`; the sanity script should match that.

Fix:

- `scripts/tsubame/setup_verltool_env.sh` now installs:

```bash
python -m pip install 'ray==2.55.1' 'numpy<2.0.0' 'transformers>=4.55.2,<5'
```

- `scripts/tsubame/ray_hidepid_sanity.sh` now sets:

```bash
export RAY_ENABLE_UV_RUN_RUNTIME_ENV=0
python -m pip install 'ray==2.55.1' 'numpy<2.0.0'
```

Ray hidepid sanity retry:

```bash
ssh tsubame 'cd /work/1/ua04001/projects/selective-agentRL && qsub -g tga-digitaltwin scripts/tsubame/ray_hidepid_sanity.sh'
```

Result:

- Job ID: `8026534`
- Job name: `ray_hidepid`
- Resource: `cpu_8=1`
- Log: `/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/ray_hidepid.8026534.log`
- Final handling: job was deleted after `ray.init` printed `Started a local Ray instance` but did not return promptly.

Observation:

- The `psutil.AccessDenied(pid=1)` was caught by the first compatibility patch.
- Ray still hung after starting a local instance. Ray 2.55.1 source shows `include_dashboard=False` still starts a dashboard/API-server process in minimal/no-frontend mode.

Revised patch:

- Added lightweight module `verl_tool/trainer/ray_compat.py`.
- `patch_ray_for_hidepid()` now:
  - skips Ray dashboard/API server startup entirely when `VERLTOOL_RAY_HIDEPID_COMPAT=1`
  - retains the `psutil.AccessDenied` fallback for Ray system process scanning
- `verl_tool/trainer/main_ppo.py` calls `patch_ray_for_hidepid()` before `ray.init()`.
- `scripts/tsubame/ray_hidepid_sanity.sh` imports only `verl_tool.trainer.ray_compat`, avoiding heavy trainer/vLLM imports during the CPU sanity.
- Sanity `ray.init` uses `num_cpus=2`, `include_dashboard=False`, and `_temp_dir=$T4TMPDIR/ray_sanity`.

Ray hidepid sanity retry:

```bash
ssh tsubame 'cd /work/1/ua04001/projects/selective-agentRL && qsub -g tga-digitaltwin scripts/tsubame/ray_hidepid_sanity.sh'
```

Result:

- Job ID: `8026537`
- Job name: `ray_hidepid`
- Resource: `cpu_8=1`
- Log: `/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/ray_hidepid.8026537.log`
- Final status: `qacct -j 8026537` returned `exit_status 0`
- Exec host: `r6n5`
- Runtime: `start_time 2026-06-29 05:52:59 JST`, `end_time 2026-06-29 05:54:09 JST`

Successful checks:

- `/proc` is mounted as `hidepid=noaccess` on the compute node.
- Env versions stayed compatible:
  - `ray 2.55.1`
  - `numpy 1.26.4`
- Patch path was exercised:

```text
VERLTOOL_RAY_HIDEPID_COMPAT skipped Ray dashboard/API server startup
```

- `ray.init(num_cpus=2, include_dashboard=False, _temp_dir=$T4TMPDIR/ray_sanity)` returned successfully.
- Ray reported available resources:

```text
{'CPU': 2.0, 'memory': 586263785472.0, 'object_store_memory': 200000000000.0, ...}
```

Artifacts:

```text
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/env/pip_freeze_verltool_ray255_hidepid.8026537.txt
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/env/pip_check_verltool_ray255_hidepid.8026537.txt
```

## Next Steps

1. Re-submit the `node_f` GPU smoke job:

```bash
ssh tsubame 'cd /work/1/ua04001/projects/selective-agentRL && qsub -g tga-digitaltwin scripts/tsubame/search_r1_smoke_node_f.sh'
```

Submitted:

- Job ID: `8026540`
- Job name: `search_r1_smoke`
- Resource: `node_f=1`
- Log: `/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/search_r1_smoke.8026540.log`

Final result:

- `qacct -j 8026540` returned `exit_status 0`
- Host: `r5n2`
- Resource allocation: `node_f=1`, `slots=192`, four H100 GPUs visible in `nvidia-smi`
- Runtime: `start_time 2026-06-29 05:57:10 JST`, `end_time 2026-06-29 06:09:00 JST`, `ru_wallclock 709.502s`
- Main log: `/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/search_r1_smoke.8026540.log`

Environment checks inside the job:

- `torch 2.8.0+cu128`, CUDA available, 4 GPUs
- `transformers 4.57.6`
- `vllm 0.11.0`
- Ray sanity before this smoke confirmed `ray 2.55.1` and `numpy 1.26.4`
- CUDA/NCCL modules in script: `cuda/12.8.0`, `nccl/2.29.3`
- Driver from `nvidia-smi`: `580.105.08`

Data and model:

- Train data: `/gs/bs/tga-digitaltwin/sasya/selective-agentRL/data/search_r1/training_data/train.parquet`
- Val data: `/gs/bs/tga-digitaltwin/sasya/selective-agentRL/data/search_r1/training_data/test.parquet`
- Retriever index: `/gs/bs/tga-digitaltwin/sasya/selective-agentRL/data/search_r1/retriever_index/e5_Flat.index`
- Retriever corpus: `/gs/bs/tga-digitaltwin/sasya/selective-agentRL/data/search_r1/retriever_index/wiki-18.jsonl`
- Model input: `Qwen/Qwen2.5-7B`
- Resolved model path: `/gs/bs/tga-digitaltwin/sasya/hf-cache/hub/models--Qwen--Qwen2.5-7B/snapshots/d149729398750b98c0af14eb82c78cfe92750796`

Run entrypoints:

```bash
ssh tsubame 'cd /work/1/ua04001/projects/selective-agentRL && qsub -g tga-digitaltwin scripts/tsubame/search_r1_smoke_node_f.sh'
```

The TSUBAME wrapper called:

```bash
./scripts/search_r1_local_smoke.sh
```

Key smoke hyperparameters:

- `trainer.total_training_steps=1`
- `trainer.n_gpus_per_node=4`, `trainer.nnodes=1`
- `data.train_batch_size=4`, `data.val_batch_size=4`
- `data.max_prompt_length=2048`, `data.max_response_length=512`
- `actor_rollout_ref.rollout.name=vllm`
- `actor_rollout_ref.rollout.tensor_model_parallel_size=1`
- `actor_rollout_ref.rollout.gpu_memory_utilization=0.4`
- `actor_rollout_ref.rollout.n=2`
- `actor_rollout_ref.agent.max_turns=2`
- `actor_rollout_ref.actor.strategy=fsdp`
- `actor_rollout_ref.actor.fsdp_config.param_offload=True`
- `actor_rollout_ref.actor.fsdp_config.optimizer_offload=True`
- `actor_rollout_ref.actor.optim.lr=1e-6`
- `actor_rollout_ref.actor.optim.lr_warmup_steps=1`
- `actor_rollout_ref.actor.kl_loss_coef=0.0001`
- `reward_model.reward_manager=search_r1_qa_em`
- Retriever server: `e5`, `intfloat/e5-base-v2`, `--faiss_gpu`, `RETRIEVER_TOPK=3`
- Ray overrides: `include_dashboard=False`, `_temp_dir=/local/8026540/ray`
- TSUBAME Ray compatibility env: `VERLTOOL_RAY_HIDEPID_COMPAT=1`, `RAY_ENABLE_UV_RUN_RUNTIME_ENV=0`

Successful trainer checks:

```text
ray init kwargs: {'num_cpus': None, 'include_dashboard': False, '_temp_dir': '/local/8026540/ray', ...}
VERLTOOL_RAY_HIDEPID_COMPAT skipped Ray dashboard/API server startup
Started a local Ray instance.
Total training steps: 1
Training Progress: 100%|...| 1/1
```

Key metrics from `step:1`:

- `training/global_step=1`
- `verl_tool/tool_call_success/mean=1.0`
- `verl_tool/valid_traj/mean=1.0`
- `verl_tool/valid_action/mean=0.75`
- `verl_tool/num_turns/mean=1.125`
- `response_length/mean=346.375`
- `perf/max_memory_allocated_gb=71.63676929473877`
- `perf/max_memory_reserved_gb=85.455078125`
- `perf/time_per_step=48.651384107768536`
- `perf/throughput=20.549261204685077`

Artifacts:

```text
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/search_r1_smoke/retriever.8026540.log
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/search_r1_smoke/retriever_probe.8026540.json
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/search_r1_smoke/model_path.8026540.txt
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/search_r1_smoke/local-smoke-search-r1-7b-tsubame_8026540.retriever_probe.json
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/search_r1_smoke/local-smoke-search-r1-7b-tsubame_8026540.tool_probe.json
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/search_r1_smoke/local-smoke-search-r1-7b-tsubame_8026540.tool_server.log
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/search_r1_smoke/local-smoke-search-r1-7b-tsubame_8026540.tool_logs/tool_server_backend_0.log
```

2. Next step: prepare a full baseline run script only after reviewing the Search-R1 official recipe parameters against this smoke configuration and the paper target setting.

The TSUBAME smoke job is complete and checked. Do not submit the full baseline run until the full-run hyperparameters, expected cost, checkpoint path, and validation cadence are recorded.
