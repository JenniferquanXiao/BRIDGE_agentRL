# TSUBAME4 Runbook for VerlTool

Snapshot: 2026-06-29 JST.

This runbook is for experiments under `/data1/sasya/project/selective-agentRL`, currently containing:

- `verl/`: upstream verl submodule used by VerlTool.
- `verl_tool/`: VerlTool agent loop, tool server, reward manager, and trainer extensions.
- `examples/`: data preprocessing and training recipes.
- `benchmarks/` and `eval_service/`: evaluation and serving utilities.

It is adapted from `/data1/sasya/project/adaptive_tooluse/docs/tsubame_runbook.md`.

## Local Machine Snapshot

Use the local machine for source inspection, small tests, formatting, CPU-only preprocessing, and short one-process smoke checks.

Observed on 2026-06-29 JST:

```text
CPU:     2 x Intel Xeon Silver 4214R, 48 logical CPUs total
Memory:  755 GiB total, about 729 GiB available at inspection time
GPU:     4 x NVIDIA RTX A6000, 49140 MiB each
Disk:    /data1 has about 13 TiB available
```

Local GPU checks:

```bash
nvidia-smi
free -h
df -h /data1
```

Local runs are fine for quick smoke jobs. Use TSUBAME for long training, large model loading, expensive vLLM/Ray runs, and reproducible production experiments.

## Non-Negotiable TSUBAME Rules

- Do not run training, model loading, vLLM, Ray, long Python jobs, parallel Python/MPI, VS Code Server, Jupyter, or memory-heavy commands on login nodes.
- Login nodes are for SSH, file transfer, editing, light compilation, `qsub`, `qstat`, and log inspection only.
- Use `qsub` or `qrsh` for real work.
- Always submit production jobs with `qsub -g tga-digitaltwin ...`. Without `-g`, TSUBAME may treat the job as a trial run, which is limited to small resources and about 3 minutes.
- Do not mix different TSUBAME resource types in one job request.
- Maximum normal job wall time is 24 hours.
- Use `$T4TMPDIR` for per-job local scratch; copy anything important back to persistent storage before the job exits.
- Avoid direct `/tmp` for large ML scratch.
- Treat `gpu_1=N` as N one-GPU allocations that may be on different physical hosts. It is not the same as one N-GPU node.

## Account And Login

Known TSUBAME account facts from the reference runbook:

```text
SSH alias:        tsubame
Login endpoint:  login.t4.gsic.titech.ac.jp
Specific nodes:  login1.t4.gsic.titech.ac.jp, login2.t4.gsic.titech.ac.jp
User:            ua04001
Home:            /home/1/ua04001
Work:            /work/1/ua04001
Main group:      tga-digitaltwin
```

Quick checks:

```bash
ssh tsubame 'hostname; whoami; pwd; date'
ssh tsubame 'qstat'
ssh tsubame 't4-user-info group point'
ssh tsubame 't4-user-info disk home'
ssh tsubame 't4-user-info disk group -g tga-digitaltwin'
```

If quota, point balance, or module details matter for a run, re-check them on TSUBAME before submitting.

## Storage Layout

Recommended remote roots for this project:

```bash
export PROJECT_NAME=selective-agentRL
export WORK=/work/1/ua04001
export REPO_ROOT=$WORK/projects/$PROJECT_NAME
export BS_ROOT=/gs/bs/tga-digitaltwin/sasya/$PROJECT_NAME
export LOG_ROOT=$BS_ROOT/logs
export OUT_ROOT=$BS_ROOT/outputs
export DATA_ROOT=$BS_ROOT/data
export CKPT_ROOT=$BS_ROOT/checkpoints
export HF_HOME=/gs/bs/tga-digitaltwin/sasya/hf-cache
```

Storage guidance:

- Put the active repo checkout under `/work/1/ua04001/projects/selective-agentRL`.
- Put large outputs, logs, datasets, model caches, W&B files, and checkpoints under `/gs/bs/tga-digitaltwin/sasya/selective-agentRL`.
- Avoid new many-file conda envs under `/gs/fs/tga-digitaltwin/sasya` unless quota and inode pressure have been rechecked.
- `/gs/fs` is SSD Lustre and faster for hot execution/data, but it has historically been close to byte and inode limits for this group.
- `/gs/bs` is HDD Lustre and larger; use it for large model caches, datasets, logs, checkpoints, and archived outputs.
- `$T4TMPDIR` is per-job local SSD scratch. Use it for Ray spill dirs, vLLM temp files, build scratch, and high-IO temporary copies.

Create remote directories:

```bash
ssh tsubame 'mkdir -p \
  /work/1/ua04001/projects \
  /gs/bs/tga-digitaltwin/sasya/selective-agentRL/{logs,outputs,data,checkpoints,tmp,wandb} \
  /gs/bs/tga-digitaltwin/sasya/hf-cache'
```

## Sync Code

From the local project root `/data1/sasya/project/selective-agentRL`:

```bash
rsync -az --delete \
  --exclude '.git' \
  --exclude '__pycache__' \
  --exclude '*.pyc' \
  --exclude '.venv' \
  --exclude 'wandb' \
  --exclude 'outputs' \
  --exclude 'checkpoints' \
  --exclude 'verl_step_records' \
  --exclude 'data' \
  ./ tsubame:/work/1/ua04001/projects/selective-agentRL/
```

Notes:

- Do not sync conda envs, HF caches, W&B directories, or large checkpoints through the repo tree.
- Sync generated datasets only when they are intentionally part of the experiment state.
- If a W&B key is needed, place it outside the repo tree, for example under `/gs/bs/tga-digitaltwin/sasya/selective-agentRL/wandb`, and keep permissions restrictive.
- If a running TSUBAME job uses a script, avoid editing that same script in place. Prefer staging job scripts into `$BS_ROOT/tmp/job_scripts/$JOB_ID` inside the job wrapper.

## Resource Selection

TSUBAME4 exposes logical resource slices. Practical choices for this project:

| Resource | GPUs | CPU/mem shape | Use here |
| --- | ---: | --- | --- |
| `cpu_4=1` / `cpu_8=1` | 0 | Small CPU slice | Import checks, data preprocessing, unit tests that do not load large models. |
| `gpu_1=1` | 1 full H100 | 8 cores / about 96 GB | One-GPU import/model-load smoke, small vLLM checks, small VerlTool recipe debugging. |
| `node_q=1` | 1 full H100 | More CPU/RAM than `gpu_1` | Safer one-GPU vLLM or model-load checks when CPU memory pressure is possible. |
| `node_h=1` | 2 H100 | Half node | Same-host 2-GPU tensor parallelism or small distributed training debug. |
| `node_f=1` | 4 H100 | Full node | Same-host 4-GPU VerlTool/verl training and tensor parallelism. |
| `gpu_1=N` | N H100 total | Usually one GPU per allocated host | Multi-node Ray or torch distributed only when the launcher parses `$PE_HOSTFILE`. |

Important implication:

- Use `node_f=1` when a script assumes all GPUs are visible on the same host.
- Do not submit `gpu_1=4` expecting four visible local GPUs in one process.
- For `gpu_1=N`, use a wrapper that starts Ray head/worker processes across the hosts listed in `$PE_HOSTFILE`.

## Modules And Environment

Use explicit modules in every job script:

```bash
module purge
module load cuda/12.8.0
module load nccl/2.29.3
module load miniconda/24.1.2
eval "$(/apps/t4/rhel9/free/miniconda/24.1.2/bin/conda shell.bash hook)"
```

Recommended cache variables:

```bash
export PROJECT_NAME=selective-agentRL
export WORK=/work/1/ua04001
export REPO_ROOT=$WORK/projects/$PROJECT_NAME
export BS_ROOT=/gs/bs/tga-digitaltwin/sasya/$PROJECT_NAME
export LOG_ROOT=$BS_ROOT/logs
export OUT_ROOT=$BS_ROOT/outputs
export DATA_ROOT=$BS_ROOT/data
export CKPT_ROOT=$BS_ROOT/checkpoints
export HF_HOME=/gs/bs/tga-digitaltwin/sasya/hf-cache
export HF_HUB_CACHE=$HF_HOME/hub
export TRANSFORMERS_CACHE=$HF_HOME/transformers
export HF_DATASETS_CACHE=$HF_HOME/datasets
export TORCH_HOME=$HF_HOME/torch
export CONDA_ENVS_PATH=$WORK/conda/envs
export CONDA_PKGS_DIRS=$WORK/conda/pkgs
export PIP_CACHE_DIR=$WORK/pip-cache
export JOB_TMP=${T4TMPDIR:-/tmp}
export TMPDIR=$JOB_TMP
export RAY_TMPDIR=$JOB_TMP/ray
export PYTHONNOUSERSITE=1
export RAY_ENABLE_UV_RUN_RUNTIME_ENV=0
```

Create caches inside jobs before use:

```bash
mkdir -p "$LOG_ROOT" "$OUT_ROOT" "$DATA_ROOT" "$CKPT_ROOT" \
  "$CONDA_ENVS_PATH" "$CONDA_PKGS_DIRS" "$PIP_CACHE_DIR" \
  "$HF_HOME" "$HF_HUB_CACHE" "$TRANSFORMERS_CACHE" "$HF_DATASETS_CACHE" "$TORCH_HOME" \
  "$RAY_TMPDIR"
```

## Conda Setup

Start with one environment:

```bash
conda create -y -n verltool python=3.10
conda activate verltool
python -m pip install --upgrade pip setuptools wheel
cd /work/1/ua04001/projects/selective-agentRL
git submodule update --init --recursive
python -m pip install -e verl
python -m pip install -e ".[vllm,acecoder,torl,search_tool,mcp_tool,python_code_dep]"
python -m pip install "flash-attn==2.8.3" --no-build-isolation
```

If dependency conflicts appear, split environments by workload:

```text
verltool-core   VerlTool/verl training and vLLM.
verltool-eval   eval_service, MCP, benchmark, and tool-server checks.
```

Keep the exact installed versions in the job log:

```bash
python - <<'PY'
import torch, transformers, ray, vllm
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.device_count())
print("transformers", transformers.__version__)
print("ray", ray.__version__)
print("vllm", vllm.__version__)
PY
```

## Minimal Job Template

Use this as the starting point for TSUBAME jobs:

```bash
#!/bin/bash
#$ -cwd
#$ -N verltool_smoke
#$ -l gpu_1=1
#$ -l h_rt=0:30:00
#$ -j y
#$ -o /gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/verltool_smoke.$JOB_ID.log

set -euo pipefail

module purge
module load cuda/12.8.0
module load nccl/2.29.3
module load miniconda/24.1.2
eval "$(/apps/t4/rhel9/free/miniconda/24.1.2/bin/conda shell.bash hook)"

export PROJECT_NAME=selective-agentRL
export WORK=/work/1/ua04001
export REPO_ROOT=$WORK/projects/$PROJECT_NAME
export BS_ROOT=/gs/bs/tga-digitaltwin/sasya/$PROJECT_NAME
export LOG_ROOT=$BS_ROOT/logs
export OUT_ROOT=$BS_ROOT/outputs
export DATA_ROOT=$BS_ROOT/data
export CKPT_ROOT=$BS_ROOT/checkpoints
export HF_HOME=/gs/bs/tga-digitaltwin/sasya/hf-cache
export HF_HUB_CACHE=$HF_HOME/hub
export TRANSFORMERS_CACHE=$HF_HOME/transformers
export HF_DATASETS_CACHE=$HF_HOME/datasets
export TORCH_HOME=$HF_HOME/torch
export CONDA_ENVS_PATH=$WORK/conda/envs
export CONDA_PKGS_DIRS=$WORK/conda/pkgs
export PIP_CACHE_DIR=$WORK/pip-cache
export JOB_TMP=${T4TMPDIR:-/tmp}
export TMPDIR=$JOB_TMP
export RAY_TMPDIR=$JOB_TMP/ray
export PYTHONNOUSERSITE=1
export RAY_ENABLE_UV_RUN_RUNTIME_ENV=0

mkdir -p "$LOG_ROOT" "$OUT_ROOT" "$DATA_ROOT" "$CKPT_ROOT" "$HF_HOME" "$RAY_TMPDIR"

conda activate verltool
cd "$REPO_ROOT"

echo "JOB_ID=${JOB_ID:-}"
hostname
date
echo "PE_HOSTFILE=${PE_HOSTFILE:-}"
test -n "${PE_HOSTFILE:-}" && cat "$PE_HOSTFILE"
echo "T4TMPDIR=${T4TMPDIR:-}"
nvidia-smi || true

python - <<'PY'
import torch
import verl_tool
print("verl_tool import ok")
print("torch", torch.__version__)
print("cuda available", torch.cuda.is_available())
print("cuda device count", torch.cuda.device_count())
PY
```

Submit:

```bash
qsub -g tga-digitaltwin scripts/tsubame/<job>.sh
```

Monitor:

```bash
qstat
qstat -j <JOB_ID>
tail -f /gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/<logfile>
qacct -j <JOB_ID>
qdel <JOB_ID>
```

## VerlTool Workflow

Do not start with a full RL run.

Initial order:

1. Sync the repo and initialize submodules on TSUBAME.
2. Build the `verltool` conda environment.
3. Run CPU import checks.
4. Run a one-GPU CUDA/vLLM/model-load smoke.
5. Preprocess a small dataset using an existing script under `examples/data_preprocess/`.
6. Run a short one-GPU recipe with tiny step counts.
7. Only then move to `node_h`, `node_f`, or multi-node `gpu_1=N` jobs.

### CPU Import Check

Use `cpu_4=1` or `cpu_8=1`.

```bash
conda activate verltool
cd "$REPO_ROOT"
python - <<'PY'
import verl_tool
from verl_tool.trainer.main_ppo import main
print("verl_tool trainer import ok", main)
PY
```

### Dataset Preprocessing

Example for a small math/code-tool path:

```bash
conda activate verltool
cd "$REPO_ROOT"
python examples/data_preprocess/gsm8k_code.py --local_dir "$DATA_ROOT/gsm8k_code"
```

If the chosen preprocessing script downloads from HuggingFace, make sure `HF_HOME`, `HF_HUB_CACHE`, and `HF_DATASETS_CACHE` are exported before Python starts.

### One-GPU Smoke

Use `gpu_1=1` first. Prefer the smallest model and shortest run supported by the recipe. Patch or override recipe variables so that:

```text
trainer.total_training_steps=1
trainer.test_freq=1
trainer.save_freq=1
trainer.n_gpus_per_node=1
trainer.nnodes=1
actor_rollout_ref.rollout.tensor_model_parallel_size=1
```

For recipe scripts under `examples/train/*`, inspect the script before submitting. Many assume multi-GPU resources or hard-coded output paths.

### Same-Host Multi-GPU

For a 4-GPU run:

```bash
#$ -l node_f=1
```

Set recipe overrides consistently:

```text
trainer.nnodes=1
trainer.n_gpus_per_node=4
actor_rollout_ref.rollout.tensor_model_parallel_size=1  # or 2/4 only when the script is designed for it
```

For 2-GPU same-host debug:

```bash
#$ -l node_h=1
```

Set:

```text
trainer.nnodes=1
trainer.n_gpus_per_node=2
```

### `gpu_1=N` Multi-Node Reminder

Previous probes in the reference project showed:

- `gpu_1=2` and `gpu_1=4` allocated one visible H100 per host.
- `$PE_HOSTFILE` listed separate hosts.
- PyTorch distributed all-reduce worked when launched as one rank per host.

For Ray/verl on `gpu_1=N`, a job wrapper must:

1. Parse `$PE_HOSTFILE`.
2. Pick the first host as Ray head.
3. Start `ray start --head` on the head with `--num-gpus=1`.
4. Start `ray start --address ...` on each worker host with `--num-gpus=1`.
5. Keep remote `ray start --block` processes alive.
6. Wait until `ray.cluster_resources()` reports the expected GPU count.
7. Launch the trainer on the head.

If this wrapper is not present, use `node_h` or `node_f` for same-host multi-GPU jobs instead.

## Tool Server And Eval Notes

- Tool servers may execute model-generated code or external calls. Run them inside scheduled compute jobs, not on login nodes.
- Keep tool server ports job-scoped. Avoid hard-coded ports that may collide across jobs.
- For retrieval/search/web tools, place caches and logs under `$BS_ROOT`, not the repo tree.
- For W&B, set `WANDB_DIR`, `WANDB_CACHE_DIR`, `WANDB_DATA_DIR`, and `WANDB_ARTIFACT_DIR` under `$BS_ROOT/wandb`.

Example:

```bash
export WANDB_DIR=$BS_ROOT/wandb
export WANDB_CACHE_DIR=$WANDB_DIR/cache
export WANDB_DATA_DIR=$WANDB_DIR/data
export WANDB_ARTIFACT_DIR=$WANDB_DIR/artifacts
mkdir -p "$WANDB_CACHE_DIR" "$WANDB_DATA_DIR" "$WANDB_ARTIFACT_DIR"
```

## Monitoring And Accounting

Before nontrivial jobs:

```bash
qstat -g c
t4-user-info group point
t4-user-info disk home
t4-user-info disk group -g tga-digitaltwin
qhost -F gpu_1,gpu_h,node_f,node_h,node_q,node_o
```

During a job:

```bash
qstat
qstat -j <JOB_ID>
tail -f "$LOG_ROOT/<logfile>"
```

After a job:

```bash
qacct -j <JOB_ID>
```

Look for:

- `exit_status`
- `failed`
- `maxvmem`, `maxrss`, `max_usage_in_bytes`
- Wallclock vs requested `h_rt`
- Whether the log reached the final saved/done marker

For GPU-heavy jobs, log at the beginning:

```bash
hostname
cat "${PE_HOSTFILE:-/dev/null}" || true
nvidia-smi
python - <<'PY'
import torch
print(torch.__version__)
print(torch.cuda.is_available())
print(torch.cuda.device_count())
PY
```

## Interactive Debugging

Use `qrsh` for short checks:

```bash
qrsh -g tga-digitaltwin -l gpu_1=1 -l h_rt=0:30:00
```

Inside the compute job:

```bash
hostname
nvidia-smi
module purge
module load cuda/12.8.0
module load nccl/2.29.3
module load miniconda/24.1.2
conda env list
```

Keep interactive jobs short. Anything reproducible should become a `qsub` script.

## Common Failure Modes

### Trial-run rejection

Symptom: job rejected or wall time/resource unexpectedly limited.

Cause: missing `-g tga-digitaltwin`.

Fix:

```bash
qsub -g tga-digitaltwin job.sh
```

### vLLM sees fewer GPUs than expected

Causes:

- Requested `gpu_1=N`, but the process runs on one host with one visible GPU.
- Recipe tensor parallel size assumes same-host GPUs.

Fix:

- For one-GPU resources, set tensor parallel size to `1`.
- For 4-GPU tensor parallelism on one host, request `node_f=1`.

### HF/dataset cache fills home

Fix: export cache paths to `/gs/bs/tga-digitaltwin/sasya/hf-cache` before Python starts.

### Ray process or port conflicts

Fix:

- Use job-scoped `RAY_TMPDIR`.
- Avoid global `ray stop --force` on shared nodes.
- For future multi-node jobs, use fixed job-derived Ray port ranges.

### Tool execution safety

Some VerlTool tools execute Python, shell commands, browser actions, or external service calls. Treat them as research tools, not strong sandboxes. Run untrusted tool-eval workloads only inside scheduled compute jobs and keep outputs isolated under `$BS_ROOT`.

## Useful Commands

```bash
# Account and quota
t4-user-info group point
t4-user-info group point -g tga-digitaltwin
t4-user-info disk home
t4-user-info disk group -g tga-digitaltwin

# Scheduler
qstat
qstat -r
qstat -g c
qstat -j <JOB_ID>
qacct -j <JOB_ID>
qdel <JOB_ID>
qconf -sql
qconf -sc
qconf -sq all.q

# Resources
qhost
qhost -F gpu_1,gpu_h,node_f,node_h,node_q,node_o

# Modules
module avail cuda
module avail nccl
module avail cudnn
module avail miniconda
module purge
module load cuda/12.8.0
module load nccl/2.29.3
module load miniconda/24.1.2

# Disk
df -h ~ /work/1/ua04001 /gs/fs/tga-digitaltwin/sasya /gs/bs/tga-digitaltwin
```

## Official References Consulted By The Source Runbook

- TSUBAME4 Getting Started / login node restrictions: https://www.t4.cii.isct.ac.jp/docs/handbook.en/start/
- TSUBAME4 Job Scheduler: https://www.t4.cii.isct.ac.jp/docs/handbook.en/jobs/
- TSUBAME4 Storage System: https://www.t4.cii.isct.ac.jp/docs/all/handbook.en/storage/
- TSUBAME4 Software Environment: https://www.t4.cii.isct.ac.jp/docs/all/handbook.en/software/
- TSUBAME4 Supported Applications: https://www.t4.cii.isct.ac.jp/en/applications
- TSUBAME4 login-node process restriction notice: https://www.t4.cii.isct.ac.jp/en/node/181
