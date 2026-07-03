#!/bin/bash
#$ -cwd
#$ -N search_r1_base40
#$ -l node_f=1
#$ -l h_rt=24:00:00
#$ -j y
#$ -o /gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/search_r1_baseline.$JOB_ID.log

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
export HF_DATASETS_CACHE=$HF_HOME/datasets
export TORCH_HOME=$HF_HOME/torch
export HF_HUB_DOWNLOAD_TIMEOUT="${HF_HUB_DOWNLOAD_TIMEOUT:-60}"
export CONDA_ENVS_PATH=$WORK/conda/envs
export CONDA_PKGS_DIRS=$WORK/conda/pkgs
export PIP_CACHE_DIR=$WORK/pip-cache
export JOB_TMP=${T4TMPDIR:-/tmp}
export TMPDIR=$JOB_TMP
export RAY_TMPDIR=$JOB_TMP/ray
export PYTHONNOUSERSITE=1
export RAY_ENABLE_UV_RUN_RUNTIME_ENV=0
export WANDB_MODE="${WANDB_MODE:-offline}"
export RETRIEVER_PORT="${RETRIEVER_PORT:-8001}"
export RETRIEVER_URL="http://127.0.0.1:${RETRIEVER_PORT}/retrieve"
export RETRIEVER_TOPK="${RETRIEVER_TOPK:-3}"
export RETRIEVER_TIMEOUT="${RETRIEVER_TIMEOUT:-120}"
export VERLTOOL_RAY_HIDEPID_COMPAT="${VERLTOOL_RAY_HIDEPID_COMPAT:-1}"
export HYDRA_FULL_ERROR="${HYDRA_FULL_ERROR:-1}"

mkdir -p \
  "$LOG_ROOT" "$LOG_ROOT/env" "$OUT_ROOT" "$DATA_ROOT" "$CKPT_ROOT" \
  "$HF_HOME" "$RAY_TMPDIR" "$LOG_ROOT/search_r1_baseline" \
  "$BS_ROOT/tmp/job_scripts/${JOB_ID:-manual}"

cd "$REPO_ROOT"

job_script_dir="$BS_ROOT/tmp/job_scripts/${JOB_ID:-manual}"
cp scripts/search_r1_baseline_train.sh "$job_script_dir/search_r1_baseline_train.sh"
chmod +x "$job_script_dir/search_r1_baseline_train.sh"

echo "JOB_ID=${JOB_ID:-}"
hostname
date
echo "PE_HOSTFILE=${PE_HOSTFILE:-}"
test -n "${PE_HOSTFILE:-}" && cat "$PE_HOSTFILE"
echo "T4TMPDIR=${T4TMPDIR:-}"
t4-user-info group point -g tga-digitaltwin || true
t4-user-info disk group -g tga-digitaltwin || true
df -h "$WORK" "$BS_ROOT" || true
nvidia-smi
git rev-parse HEAD 2>/dev/null || sed -n '1p' exp_logs/search_r1_repro/REPRO_VERSION.txt

index_file="$DATA_ROOT/search_r1/retriever_index/e5_Flat.index"
corpus_file="$DATA_ROOT/search_r1/retriever_index/wiki-18.jsonl"
train_file="$DATA_ROOT/search_r1/training_data/train.parquet"
val_file="$DATA_ROOT/search_r1/training_data/test.parquet"

test -f "$index_file"
test -f "$corpus_file"
test -f "$train_file"
test -f "$val_file"

retriever_log="$LOG_ROOT/search_r1_baseline/retriever.${JOB_ID:-manual}.log"
retriever_pid=""

cleanup() {
  if [[ -n "${retriever_pid:-}" ]]; then
    pkill -9 -P "$retriever_pid" 2>/dev/null || true
    kill -9 "$retriever_pid" 2>/dev/null || true
  fi
}
trap cleanup EXIT

"$CONDA_ENVS_PATH/search-retriever/bin/python" ./verl_tool/servers/tools/utils/retrieval_server.py \
  --index_path "$index_file" \
  --corpus_path "$corpus_file" \
  --topk "$RETRIEVER_TOPK" \
  --retriever_name e5 \
  --retriever_model intfloat/e5-base-v2 \
  --faiss_gpu \
  > "$retriever_log" 2>&1 &
retriever_pid=$!

for _ in $(seq 1 120); do
  if curl -fsS --max-time 10 -X POST "$RETRIEVER_URL" \
    -H 'Content-Type: application/json' \
    -d '{"queries":["retriever readiness probe"],"topk":1,"return_scores":true}' >/dev/null 2>&1; then
    break
  fi
  sleep 10
done

curl -fsS --max-time 30 -X POST "$RETRIEVER_URL" \
  -H 'Content-Type: application/json' \
  -d '{"queries":["Who wrote the novel 1984?"],"topk":3,"return_scores":true}' \
  -o "$LOG_ROOT/search_r1_baseline/retriever_probe.${JOB_ID:-manual}.json"

conda activate "$CONDA_ENVS_PATH/verltool"

python - <<'PY'
import numpy, ray, torch, transformers, vllm, verl_tool
from transformers import AutoModelForVision2Seq
print("numpy", numpy.__version__)
print("ray", ray.__version__)
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.device_count())
print("transformers", transformers.__version__, AutoModelForVision2Seq)
print("vllm", vllm.__version__)
print("verl_tool import ok")
PY

python -m pip freeze > "$LOG_ROOT/env/pip_freeze_verltool.baseline.${JOB_ID:-manual}.txt"
"$CONDA_ENVS_PATH/search-retriever/bin/python" -m pip freeze > "$LOG_ROOT/env/pip_freeze_search_retriever.baseline.${JOB_ID:-manual}.txt"

model_input="${MODEL_PATH:-${MODEL_ID:-Qwen/Qwen2.5-7B}}"
resolved_model_path="$model_input"
model_path_record="$LOG_ROOT/search_r1_baseline/model_path.${JOB_ID:-manual}.txt"

if [[ ! -d "$resolved_model_path" ]]; then
  MODEL_ID="$model_input" "$CONDA_ENVS_PATH/verltool/bin/python" - <<'PY' > "$model_path_record"
import os
from huggingface_hub import snapshot_download

repo_id = os.environ["MODEL_ID"]
revision = os.environ.get("MODEL_REVISION") or None
cache_dir = os.environ.get("HF_HUB_CACHE")
path = snapshot_download(repo_id=repo_id, revision=revision, cache_dir=cache_dir)
print(path)
PY
  resolved_model_path="$(tail -n 1 "$model_path_record")"
else
  printf '%s\n' "$resolved_model_path" > "$model_path_record"
fi

test -d "$resolved_model_path"
echo "MODEL_INPUT=$model_input"
echo "MODEL_PATH=$resolved_model_path"

PYTHON_BIN="$(command -v python)" \
MODEL_PATH="$resolved_model_path" \
TRAIN_DATA="$train_file" \
VAL_DATA="$val_file" \
LOG_DIR="$LOG_ROOT/search_r1_baseline" \
CKPT_DIR="$CKPT_ROOT/search_r1_baseline" \
RUN_PROFILE="${RUN_PROFILE:-pilot40}" \
RUN_STAMP="tsubame_${JOB_ID:-manual}" \
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}" \
RETRIEVER_URL="$RETRIEVER_URL" \
RETRIEVER_TOPK="$RETRIEVER_TOPK" \
RETRIEVER_TIMEOUT="$RETRIEVER_TIMEOUT" \
WANDB_DIR="$BS_ROOT/wandb" \
WANDB_CACHE_DIR="$BS_ROOT/wandb-cache" \
VERL_FILE_LOGGER_ROOT="$LOG_ROOT/search_r1_baseline/file_metrics" \
TRAIN_STEPS="${TRAIN_STEPS:-40}" \
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-256}" \
VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-256}" \
VAL_MAX_SAMPLES="${VAL_MAX_SAMPLES:-2048}" \
N_SAMPLES="${N_SAMPLES:-16}" \
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.4}" \
MAX_NUM_SEQS="${MAX_NUM_SEQS:-256}" \
SAVE_FREQ="${SAVE_FREQ:-10}" \
TEST_FREQ="${TEST_FREQ:-20}" \
"$job_script_dir/search_r1_baseline_train.sh"

date
