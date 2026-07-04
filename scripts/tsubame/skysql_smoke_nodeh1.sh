#!/bin/bash
#$ -cwd
#$ -N skysql_nh1_sm
#$ -l node_h=1
#$ -l h_rt=4:00:00
#$ -j y
#$ -o /gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/skysql_smoke_nodeh1.$JOB_ID.log

set -euo pipefail
set -x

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
export DATA_ROOT=$BS_ROOT/data
export CKPT_ROOT=$BS_ROOT/checkpoints
export HF_HOME=/gs/bs/tga-digitaltwin/sasya/hf-cache
export HF_HUB_CACHE=$HF_HOME/hub
export HF_DATASETS_CACHE=$HF_HOME/datasets
export TRANSFORMERS_CACHE=$HF_HOME/transformers
export TORCH_HOME=$HF_HOME/torch
export CONDA_ENVS_PATH=$WORK/conda/envs
export CONDA_PKGS_DIRS=$WORK/conda/pkgs
export PIP_CACHE_DIR=$WORK/pip-cache
export JOB_TMP=${T4TMPDIR:-/tmp}
export TMPDIR=$JOB_TMP
export RAY_TMPDIR=$JOB_TMP/skysql_smoke_ray
export PYTHONNOUSERSITE=1
export RAY_ENABLE_UV_RUN_RUNTIME_ENV=0
export VERLTOOL_RAY_HIDEPID_COMPAT=1
export HYDRA_FULL_ERROR=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export NCCL_DEBUG="${NCCL_DEBUG:-INFO}"
export VLLM_USE_V1=1

export WANDB_MODE="${WANDB_MODE:-offline}"
export WANDB_DIR="${WANDB_DIR:-$BS_ROOT/wandb}"
export WANDB_CACHE_DIR="${WANDB_CACHE_DIR:-$BS_ROOT/wandb-cache}"
export WANDB_DATA_DIR="${WANDB_DATA_DIR:-$BS_ROOT/wandb-data}"
export WANDB_ARTIFACT_DIR="${WANDB_ARTIFACT_DIR:-$BS_ROOT/wandb-artifacts}"
export VERL_FILE_LOGGER_ROOT="${VERL_FILE_LOGGER_ROOT:-$LOG_ROOT/skysql_repro/file_metrics}"

mkdir -p \
  "$LOG_ROOT/skysql_repro" "$LOG_ROOT/env" "$DATA_ROOT/skysql" "$CKPT_ROOT/skysql_repro" \
  "$HF_HOME" "$HF_HUB_CACHE" "$HF_DATASETS_CACHE" "$TRANSFORMERS_CACHE" "$TORCH_HOME" \
  "$CONDA_ENVS_PATH" "$CONDA_PKGS_DIRS" "$PIP_CACHE_DIR" "$RAY_TMPDIR" \
  "$WANDB_DIR" "$WANDB_CACHE_DIR" "$WANDB_DATA_DIR" "$WANDB_ARTIFACT_DIR" "$VERL_FILE_LOGGER_ROOT"

cd "$REPO_ROOT"

echo "JOB_ID=${JOB_ID:-manual}"
hostname
hostname -f || true
date
echo "PE_HOSTFILE=${PE_HOSTFILE:-}"
test -n "${PE_HOSTFILE:-}" && cat "$PE_HOSTFILE"
echo "T4TMPDIR=${T4TMPDIR:-}"
t4-user-info group point -g tga-digitaltwin || true
t4-user-info disk group -g tga-digitaltwin || true
df -h "$WORK" "$BS_ROOT" || true
nvidia-smi
nvidia-smi -L
git rev-parse HEAD 2>/dev/null || true

conda activate "$CONDA_ENVS_PATH/verltool"
export PYTHON_BIN="$CONDA_ENVS_PATH/verltool/bin/python"
export PYTHONPATH="$REPO_ROOT/scripts/ray_hidepid_compat:$REPO_ROOT:${PYTHONPATH:-}"
# No global 'ray stop': it matches every same-user Ray on this (possibly shared) host.

export DATA_DIR="$DATA_ROOT/skysql"
export MODEL_PATH="${MODEL_PATH:-$HF_HUB_CACHE/models--Qwen--Qwen2.5-Coder-7B-Instruct/snapshots/c03e6d358207e414f1eca0bb1891e29f1db0e242}"
export LOG_DIR="$LOG_ROOT/skysql_repro"
export CKPT_DIR="$CKPT_ROOT/skysql_repro"
export RUN_PROFILE="${RUN_PROFILE:-smoke-nodeh1-2h100}"
export RUN_STAMP="${RUN_STAMP:-tsubame_${JOB_ID:-manual}}"

export N_GPUS_PER_NODE=2
export N_NODES=1
export TRAIN_STEPS=1
export TOTAL_EPOCHS=1
export TRAIN_BATCH_SIZE=2
export VAL_BATCH_SIZE=2
export TRAIN_MAX_SAMPLES=2
export VAL_MAX_SAMPLES=2
export N_SAMPLES=2
export PPO_MINI_BATCH_SIZE=4
export PPO_MICRO_BATCH_SIZE_PER_GPU=1
export LOG_PROB_MICRO_BATCH_SIZE_PER_GPU=1
export MAX_PROMPT_LENGTH=1536
export MAX_RESPONSE_LENGTH=256
export MAX_ACTION_LENGTH=256
export MAX_OBS_LENGTH=512
export MAX_TURNS=2
export VAL_MAX_TURNS=2
export GPU_MEMORY_UTILIZATION=0.25
export MAX_NUM_SEQS=8
export MAX_NUM_BATCHED_TOKENS=2048
export ENFORCE_EAGER=True
export TOOL_WORKERS=4
export TOOL_MAX_CONCURRENT_REQUESTS=16
export TOOL_USE_RAY=False
export AGENT_LOOP_WORKERS=2
export SAVE_FREQ=-1
export TEST_FREQ=-1
export VAL_BEFORE_TRAIN=False
export TRAINER_LOGGERS="${TRAINER_LOGGERS:-['console','file']}"
export LOG_VAL_GENERATIONS=0
export PROJECT_NAME_WANDB=sqlcoder

test -f "$DATA_DIR/train.parquet"
test -f "$DATA_DIR/test_spider_dev.parquet"
test -d "$MODEL_PATH"

"$PYTHON_BIN" - <<'PY'
import ray
import torch
import transformers
import vllm

print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.device_count())
print("transformers", transformers.__version__)
print("ray", ray.__version__)
print("vllm", vllm.__version__)
PY

exec bash "$REPO_ROOT/scripts/skysql_train.sh"
