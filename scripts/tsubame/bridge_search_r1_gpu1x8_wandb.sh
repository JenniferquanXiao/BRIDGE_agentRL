#!/bin/bash
#$ -cwd
#$ -N bridge_g1x8
#$ -l gpu_1=8
#$ -l h_rt=24:00:00
#$ -j y
#$ -o /gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/bridge_search_r1_gpu1x8_wandb.$JOB_ID.log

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
export TRANSFORMERS_CACHE=$HF_HOME/transformers
export TORCH_HOME=$HF_HOME/torch
export HF_HUB_DOWNLOAD_TIMEOUT="${HF_HUB_DOWNLOAD_TIMEOUT:-60}"
export CONDA_ENVS_PATH=$WORK/conda/envs
export BRIDGE_VENVS_PATH="${BRIDGE_VENVS_PATH:-$WORK/venvs}"
export BRIDGE_VERLTOOL_ENV="${BRIDGE_VERLTOOL_ENV:-$BRIDGE_VENVS_PATH/verltool-bridge}"
export CONDA_PKGS_DIRS=$WORK/conda/pkgs
export PIP_CACHE_DIR=$WORK/pip-cache
export JOB_TMP=${T4TMPDIR:-/tmp}
export TMPDIR=$JOB_TMP
export RAY_TMPDIR=$JOB_TMP/ray
export PYTHONNOUSERSITE=1
export RAY_ENABLE_UV_RUN_RUNTIME_ENV=0
export WANDB_MODE="${WANDB_MODE:-online}"
export WANDB_ENTITY="${WANDB_ENTITY:-team-sasya}"
export WANDB_PROJECT="${WANDB_PROJECT:-bridge_search_r1}"
export WANDB_DIR="${WANDB_DIR:-$BS_ROOT/wandb}"
export WANDB_CACHE_DIR="${WANDB_CACHE_DIR:-$BS_ROOT/wandb-cache}"
export WANDB_DATA_DIR="${WANDB_DATA_DIR:-$BS_ROOT/wandb-data}"
export WANDB_ARTIFACT_DIR="${WANDB_ARTIFACT_DIR:-$BS_ROOT/wandb-artifacts}"
export TRAIN_MAX_SAMPLES="${TRAIN_MAX_SAMPLES:--1}"
if [[ -z "${VAL_MAX_SAMPLES:-}" ]]; then
  case "${RUN_PROFILE:-}" in
    *smoke*|*preflight*) export VAL_MAX_SAMPLES=64 ;;
    *) export VAL_MAX_SAMPLES=-1 ;;
  esac
fi
export RETRIEVER_PORT="${RETRIEVER_PORT:-8002}"
export RETRIEVER_TIMEOUT="${RETRIEVER_TIMEOUT:-120}"
export BILEVEL_RETRIEVER_FAISS_GPU="${BILEVEL_RETRIEVER_FAISS_GPU:-0}"
export VERLTOOL_RAY_HIDEPID_COMPAT="${VERLTOOL_RAY_HIDEPID_COMPAT:-1}"
export HYDRA_FULL_ERROR="${HYDRA_FULL_ERROR:-1}"
export PYTHONPATH="$REPO_ROOT/scripts/ray_hidepid_compat:$REPO_ROOT:${PYTHONPATH:-}"
export QRSH_BIN="${QRSH_BIN:-/apps/t4/rhel9/uge/latest/bin/lx-amd64/qrsh}"
export CUDA_PATH=/apps/t4/rhel9/cuda/12.8.0
export LD_LIBRARY_PATH="/apps/t4/rhel9/free/nccl/2.29.3/cuda13.1.1/lib:/apps/t4/rhel9/cuda/12.8.0/lib64:/apps/t4/rhel9/cuda/12.8.0/extras/CUPTI/lib64:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export GOTO_NUM_THREADS="${GOTO_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export NUMEXPR_MAX_THREADS="${NUMEXPR_MAX_THREADS:-1}"
export BLIS_NUM_THREADS="${BLIS_NUM_THREADS:-1}"
export VECLIB_MAXIMUM_THREADS="${VECLIB_MAXIMUM_THREADS:-1}"

mkdir -p \
  "$LOG_ROOT" "$LOG_ROOT/env" "$LOG_ROOT/bridge_search_r1" \
  "$OUT_ROOT/bridge_search_r1" "$DATA_ROOT" "$CKPT_ROOT/bridge_search_r1" \
  "$HF_HOME" "$HF_HUB_CACHE" "$HF_DATASETS_CACHE" "$TRANSFORMERS_CACHE" "$TORCH_HOME" \
  "$RAY_TMPDIR" "$BS_ROOT/tmp/job_scripts/${JOB_ID:-manual}" \
  "$WANDB_DIR" "$WANDB_CACHE_DIR" "$WANDB_DATA_DIR" "$WANDB_ARTIFACT_DIR"

cd "$REPO_ROOT"

job_script_dir="$BS_ROOT/tmp/job_scripts/${JOB_ID:-manual}"
cp verl_tool/bilevel_rag/scripts/train_search_r1_3b_bilevel.sh "$job_script_dir/train_search_r1_bilevel.sh"
chmod +x "$job_script_dir/train_search_r1_bilevel.sh"

echo "JOB_ID=${JOB_ID:-}"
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
if [[ ! -x "$BRIDGE_VERLTOOL_ENV/bin/python" ]]; then
  echo "Missing BRIDGE_VERLTOOL_ENV python: $BRIDGE_VERLTOOL_ENV/bin/python" >&2
  echo "Run scripts/tsubame/setup_bridge_verltool_env.sh before BRIDGE smoke/formal jobs." >&2
  exit 1
fi
if [[ ! -f "$HOME/.netrc" ]]; then
  echo "WARNING: $HOME/.netrc is missing; W&B online logging may fail without prior wandb login."
fi

if [[ -z "${PE_HOSTFILE:-}" || ! -f "$PE_HOSTFILE" ]]; then
  echo "BRIDGE run requires PE_HOSTFILE so Ray workers can be launched on allocated hosts." >&2
  exit 1
fi

mapfile -t allocated_hosts < <(awk '{print $1}' "$PE_HOSTFILE" | awk '!seen[$0]++')
expected_ray_gpus="${EXPECTED_RAY_GPUS:-8}"
ray_gpus_per_host="${RAY_GPUS_PER_HOST:-1}"
expected_ray_hosts="${EXPECTED_RAY_HOSTS:-$expected_ray_gpus}"
exclude_head_from_workers="${RAY_EXCLUDE_HEAD_FROM_WORKERS:-0}"
min_allocated_hosts="$expected_ray_hosts"
if [[ "$exclude_head_from_workers" == "1" ]]; then
  min_allocated_hosts="$((expected_ray_hosts + 1))"
fi
if (( ${#allocated_hosts[@]} < min_allocated_hosts )); then
  echo "Expected at least ${min_allocated_hosts} allocated hosts, got ${#allocated_hosts[@]}." >&2
  printf 'allocated_hosts: %s\n' "${allocated_hosts[@]}" >&2
  exit 1
fi

current_short="$(hostname -s)"
current_fqdn="$(hostname -f 2>/dev/null || hostname)"
current_host=""
for host in "${allocated_hosts[@]}"; do
  if [[ "$host" == "$current_short" || "$host" == "$current_fqdn" || "${host%%.*}" == "$current_short" ]]; then
    current_host="$host"
    break
  fi
done

if [[ -z "$current_host" ]]; then
  echo "Current host ${current_short}/${current_fqdn} is not listed in PE_HOSTFILE." >&2
  exit 1
fi

is_current_host() {
  local host="$1"
  [[ "$host" == "$current_host" || "$host" == "$current_short" || "${host%%.*}" == "$current_short" ]]
}

ray_gpu_hosts=()
if [[ "$exclude_head_from_workers" == "1" ]]; then
  ray_head_num_gpus="${RAY_HEAD_NUM_GPUS:-0}"
  for host in "${allocated_hosts[@]}"; do
    if ! is_current_host "$host" && (( ${#ray_gpu_hosts[@]} < expected_ray_hosts )); then
      ray_gpu_hosts+=("$host")
    fi
  done
  ordered_hosts=("$current_host" "${ray_gpu_hosts[@]}")
else
  ray_head_num_gpus="${RAY_HEAD_NUM_GPUS:-$ray_gpus_per_host}"
  ray_gpu_hosts=("$current_host")
  for host in "${allocated_hosts[@]}"; do
    if ! is_current_host "$host" && (( ${#ray_gpu_hosts[@]} < expected_ray_hosts )); then
      ray_gpu_hosts+=("$host")
    fi
  done
  ordered_hosts=("${ray_gpu_hosts[@]}")
fi
if (( ${#ray_gpu_hosts[@]} != expected_ray_hosts )); then
  echo "Could not select ${expected_ray_hosts} Ray GPU hosts from allocation." >&2
  printf 'allocated_hosts: %s\n' "${allocated_hosts[@]}" >&2
  printf 'ray_gpu_hosts: %s\n' "${ray_gpu_hosts[@]}" >&2
  exit 1
fi
worker_hosts=()
if [[ "$exclude_head_from_workers" == "1" ]]; then
  worker_hosts=("${ray_gpu_hosts[@]}")
else
  for host in "${ray_gpu_hosts[@]}"; do
    if ! is_current_host "$host"; then
      worker_hosts+=("$host")
    fi
  done
fi

head_host="$current_host"
head_ip="$(hostname -I | awk '{print $1}')"
if [[ -n "${RAY_PORT:-}" ]]; then
  ray_port="$RAY_PORT"
else
  ray_port="$((20000 + (${JOB_ID:-0} % 20000)))"
fi
ray_num_cpus_per_node="${RAY_NUM_CPUS_PER_NODE:-8}"
ray_num_gpus_per_node="${RAY_NUM_GPUS_PER_NODE:-$ray_gpus_per_host}"
ray_object_store_memory="${RAY_OBJECT_STORE_MEMORY:-8000000000}"

echo "HEAD_HOST=$head_host"
echo "HEAD_IP=$head_ip"
echo "RAY_PORT=$ray_port"
echo "RAY_HEAD_NUM_GPUS=$ray_head_num_gpus"
echo "RAY_NUM_GPUS_PER_NODE=$ray_num_gpus_per_node"
echo "RAY_OBJECT_STORE_MEMORY=$ray_object_store_memory"
echo "RAY_EXCLUDE_HEAD_FROM_WORKERS=$exclude_head_from_workers"
printf 'ORDERED_RAY_HOSTS=%s\n' "${ordered_hosts[*]}"
printf 'RAY_GPU_WORKER_HOSTS=%s\n' "${ray_gpu_hosts[*]}"

worker_launcher="$job_script_dir/start_bridge_ray_worker.sh"
cat > "$worker_launcher" <<'EOS'
#!/bin/bash
set -euo pipefail

head_ip="$1"
ray_port="$2"
ray_num_cpus="$3"
host_label="$4"
ray_num_gpus="$5"
ray_object_store_memory="$6"

echo "worker_host=$host_label"
hostname
hostname -f || true

export WORK=/work/1/ua04001
export REPO_ROOT=$WORK/projects/selective-agentRL
export CONDA_ENVS_PATH=$WORK/conda/envs
export BRIDGE_VENVS_PATH=${BRIDGE_VENVS_PATH:-$WORK/venvs}
export BRIDGE_VERLTOOL_ENV=${BRIDGE_VERLTOOL_ENV:-$BRIDGE_VENVS_PATH/verltool-bridge}
export RAY_ENABLE_UV_RUN_RUNTIME_ENV=0
export VERLTOOL_RAY_HIDEPID_COMPAT=1
export PYTHONNOUSERSITE=1
export PYTHONPATH="$REPO_ROOT/scripts/ray_hidepid_compat:$REPO_ROOT:${PYTHONPATH:-}"
export CUDA_PATH=/apps/t4/rhel9/cuda/12.8.0
export LD_LIBRARY_PATH="/apps/t4/rhel9/free/nccl/2.29.3/cuda13.1.1/lib:/apps/t4/rhel9/cuda/12.8.0/lib64:/apps/t4/rhel9/cuda/12.8.0/extras/CUPTI/lib64:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export GOTO_NUM_THREADS="${GOTO_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export NUMEXPR_MAX_THREADS="${NUMEXPR_MAX_THREADS:-1}"
export BLIS_NUM_THREADS="${BLIS_NUM_THREADS:-1}"
export VECLIB_MAXIMUM_THREADS="${VECLIB_MAXIMUM_THREADS:-1}"
export JOB_TMP=${T4TMPDIR:-/tmp}
export TMPDIR=$JOB_TMP
export RAY_TMPDIR=$JOB_TMP/ray
mkdir -p "$RAY_TMPDIR"

nvidia-smi -L || true
exec "$BRIDGE_VERLTOOL_ENV/bin/python" -m ray.scripts.scripts start \
  --address="$head_ip:$ray_port" \
  --num-cpus="$ray_num_cpus" \
  --num-gpus="$ray_num_gpus" \
  --object-store-memory="$ray_object_store_memory" \
  --temp-dir="$RAY_TMPDIR" \
  --block
EOS
chmod +x "$worker_launcher"

ray_head_pid=""
worker_ssh_pids=()

kill_ray_tmpdir_local() {
  pkill -TERM -u "$USER" -f "$RAY_TMPDIR" >/dev/null 2>&1 || true
  sleep 2
  pkill -KILL -u "$USER" -f "$RAY_TMPDIR" >/dev/null 2>&1 || true
}

cleanup() {
  set +e
  for pid in "${worker_ssh_pids[@]:-}"; do
    kill "$pid" 2>/dev/null || true
  done
  for host in "${ordered_hosts[@]:-}"; do
    if [[ "$host" == "$current_host" ]]; then
      kill_ray_tmpdir_local
    else
      timeout 30 "$QRSH_BIN" -inherit -verbose -nostdin -noshell -V "$host" \
        bash -lc 'ray_tmpdir="$1"; pkill -TERM -u "$USER" -f "$ray_tmpdir" >/dev/null 2>&1 || true; sleep 2; pkill -KILL -u "$USER" -f "$ray_tmpdir" >/dev/null 2>&1 || true' bash "$RAY_TMPDIR" >/dev/null 2>&1 || true
    fi
  done
  if [[ -n "${ray_head_pid:-}" ]]; then
    kill "$ray_head_pid" 2>/dev/null || true
  fi
}
trap cleanup EXIT

ray_head_log="$LOG_ROOT/bridge_search_r1/ray_head.${JOB_ID:-manual}.log"
"$BRIDGE_VERLTOOL_ENV/bin/python" -m ray.scripts.scripts start \
  --head \
  --node-ip-address="$head_ip" \
  --port="$ray_port" \
  --num-cpus="$ray_num_cpus_per_node" \
  --num-gpus="$ray_head_num_gpus" \
  --object-store-memory="$ray_object_store_memory" \
  --include-dashboard=False \
  --temp-dir="$RAY_TMPDIR" \
  --block \
  > "$ray_head_log" 2>&1 &
ray_head_pid=$!
sleep 10

for host in "${worker_hosts[@]}"; do
  worker_log="$LOG_ROOT/bridge_search_r1/ray_worker.${JOB_ID:-manual}.${host}.log"
  "$QRSH_BIN" -inherit -verbose -nostdin -noshell -V -v PWD="$REPO_ROOT" "$host" \
    bash "$worker_launcher" "$head_ip" "$ray_port" "$ray_num_cpus_per_node" "$host" "$ray_num_gpus_per_node" "$ray_object_store_memory" \
    > "$worker_log" 2>&1 &
  worker_ssh_pids+=("$!")
  sleep 1
done

ray_resources_log="$LOG_ROOT/bridge_search_r1/ray_resources.${JOB_ID:-manual}.log"
ray_ready=0
for attempt in $(seq 1 180); do
  if "$BRIDGE_VERLTOOL_ENV/bin/python" - "$head_ip:$ray_port" "$expected_ray_gpus" > "$ray_resources_log.tmp" 2>&1 <<'PY'
import json
import sys
import ray

address = sys.argv[1]
expected = float(sys.argv[2])
ray.init(address=address, ignore_reinit_error=True)
resources = ray.cluster_resources()
print(json.dumps(resources, sort_keys=True))
gpus = float(resources.get("GPU", 0))
print(("READY" if gpus >= expected else "WAIT"), gpus)
ray.shutdown()
PY
  then
    cat "$ray_resources_log.tmp" | tee -a "$ray_resources_log"
    if grep -q "^READY " "$ray_resources_log.tmp"; then
      ray_ready=1
      break
    fi
  else
    cat "$ray_resources_log.tmp" | tee -a "$ray_resources_log" || true
  fi
  sleep 5
done
rm -f "$ray_resources_log.tmp"

if [[ "$ray_ready" != "1" ]]; then
  echo "Ray cluster did not report ${expected_ray_gpus} GPUs." >&2
  tail -200 "$ray_head_log" >&2 || true
  for host in "${ordered_hosts[@]:1}"; do
    tail -80 "$LOG_ROOT/bridge_search_r1/ray_worker.${JOB_ID:-manual}.${host}.log" >&2 || true
  done
  exit 1
fi

verltool_python="$BRIDGE_VERLTOOL_ENV/bin/python"
test -x "$verltool_python"
export PATH="$BRIDGE_VERLTOOL_ENV/bin:$PATH"

"$verltool_python" - <<'PY'
import datasets, faiss, peft, ray, torch, transformers, vllm, verl_tool
print("datasets", datasets.__version__)
print("faiss", getattr(faiss, "__version__", "unknown"), "gpus", faiss.get_num_gpus())
print("peft", peft.__version__)
print("ray", ray.__version__)
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.device_count())
print("transformers", transformers.__version__)
print("vllm", vllm.__version__)
print("verl_tool import ok")
PY

retriever_python="${RETRIEVER_PYTHON:-$BRIDGE_VERLTOOL_ENV/bin/python}"
if [[ "$retriever_python" != "$verltool_python" ]]; then
  test -x "$retriever_python"
  EXPECT_FAISS_GPU="$BILEVEL_RETRIEVER_FAISS_GPU" "$retriever_python" - <<'PY'
import os

import datasets, faiss, peft, torch, transformers

print("retriever_python", os.environ.get("RETRIEVER_PYTHON", ""))
print("retriever datasets", datasets.__version__)
print("retriever faiss", getattr(faiss, "__version__", "unknown"), "gpus", faiss.get_num_gpus())
print("retriever peft", peft.__version__)
print("retriever torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.device_count())
print("retriever transformers", transformers.__version__)
if os.environ.get("EXPECT_FAISS_GPU", "").lower() in {"1", "true", "yes"} and faiss.get_num_gpus() < 1:
    raise SystemExit("retriever Python cannot see FAISS GPUs")
PY
fi

"$verltool_python" -m pip freeze > "$LOG_ROOT/env/pip_freeze_verltool.bridge_search_r1.${JOB_ID:-manual}.txt"

index_file="${INDEX_FILE_PATH:-$DATA_ROOT/search_r1/retriever_index/e5_Flat.index}"
corpus_file="${CORPUS_FILE_PATH:-$DATA_ROOT/search_r1/retriever_index/wiki-18.jsonl}"
train_file="${TRAIN_DATA_FILE:-$DATA_ROOT/search_r1/training_data/train.parquet}"
val_file="${VAL_DATA_FILE:-$DATA_ROOT/search_r1/training_data/test.parquet}"
test -f "$index_file"
test -f "$corpus_file"
test -f "$train_file"
test -f "$val_file"

model_input="${MODEL_NAME:-${MODEL_PATH:-Qwen/Qwen2.5-7B}}"
model_path_record="$LOG_ROOT/bridge_search_r1/model_path.${JOB_ID:-manual}.txt"
MODEL_ID="$model_input" "$verltool_python" - <<'PY' > "$model_path_record"
import os
from huggingface_hub import snapshot_download

repo_id = os.environ["MODEL_ID"]
revision = os.environ.get("MODEL_REVISION") or None
cache_dir = os.environ.get("HF_HUB_CACHE")
path = repo_id if os.path.isdir(repo_id) else snapshot_download(repo_id=repo_id, revision=revision, cache_dir=cache_dir)
print(path)
PY
resolved_model_path="$(tail -n 1 "$model_path_record")"
test -d "$resolved_model_path"

retriever_model_input="${RETRIEVER_MODEL:-intfloat/e5-base-v2}"
retriever_model_record="$LOG_ROOT/bridge_search_r1/retriever_model_path.${JOB_ID:-manual}.txt"
RETRIEVER_MODEL_ID="$retriever_model_input" "$verltool_python" - <<'PY' > "$retriever_model_record"
import os
from huggingface_hub import snapshot_download

repo_id = os.environ["RETRIEVER_MODEL_ID"]
revision = os.environ.get("RETRIEVER_MODEL_REVISION") or None
cache_dir = os.environ.get("HF_HUB_CACHE")
path = repo_id if os.path.isdir(repo_id) else snapshot_download(repo_id=repo_id, revision=revision, cache_dir=cache_dir)
print(path)
PY
resolved_retriever_model="$(tail -n 1 "$retriever_model_record")"
test -d "$resolved_retriever_model"

run_stamp="tsubame_${JOB_ID:-manual}"
run_name="${RUN_NAME:-bridge-search-r1-7b-${RUN_PROFILE:-preflight}-${run_stamp}}"
default_cuda_visible="$(seq -s, 0 $((ray_num_gpus_per_node - 1)))"

overrides_record="$LOG_ROOT/bridge_search_r1/${run_name}.overrides.txt"
{
  echo "RUN_NAME=$run_name"
  echo "MODEL_NAME=$resolved_model_path"
  echo "RETRIEVER_MODEL=$resolved_retriever_model"
  echo "TRAIN_DATA=$train_file"
  echo "VAL_DATA=$val_file"
  echo "INDEX_FILE=$index_file"
  echo "CORPUS_FILE=$corpus_file"
  echo "RAY_INIT_ADDRESS=$head_ip:$ray_port"
  echo "N_GPUS_PER_NODE=$ray_num_gpus_per_node"
  echo "NNODES=${#ray_gpu_hosts[@]}"
  echo "RAY_HEAD_NUM_GPUS=$ray_head_num_gpus"
  echo "RAY_OBJECT_STORE_MEMORY=$ray_object_store_memory"
  echo "RAY_EXCLUDE_HEAD_FROM_WORKERS=$exclude_head_from_workers"
  echo "RAY_GPU_WORKER_HOSTS=${ray_gpu_hosts[*]}"
  echo "BILEVEL_RETRIEVER_FAISS_GPU=$BILEVEL_RETRIEVER_FAISS_GPU"
  echo "RETRIEVER_PYTHON=${RETRIEVER_PYTHON:-$BRIDGE_VERLTOOL_ENV/bin/python}"
  echo "WANDB_ENTITY=$WANDB_ENTITY"
  echo "WANDB_PROJECT=$WANDB_PROJECT"
  echo "TRAIN_MAX_SAMPLES=$TRAIN_MAX_SAMPLES"
  echo "VAL_MAX_SAMPLES=$VAL_MAX_SAMPLES"
  echo "OMP_NUM_THREADS=$OMP_NUM_THREADS"
  echo "OPENBLAS_NUM_THREADS=$OPENBLAS_NUM_THREADS"
  echo "GOTO_NUM_THREADS=$GOTO_NUM_THREADS"
  echo "MKL_NUM_THREADS=$MKL_NUM_THREADS"
  echo "NUMEXPR_MAX_THREADS=$NUMEXPR_MAX_THREADS"
} > "$overrides_record"

PYTHONUNBUFFERED=1 \
EPHEMERAL_ROOT="$JOB_TMP/bridge_ephemeral" \
MODEL_NAME="$resolved_model_path" \
TRAIN_DATA="$train_file" \
VAL_DATA="$val_file" \
INDEX_FILE="$index_file" \
CORPUS_FILE="$corpus_file" \
RETRIEVER_MODEL="$resolved_retriever_model" \
RETRIEVER_PYTHON="${RETRIEVER_PYTHON:-$BRIDGE_VERLTOOL_ENV/bin/python}" \
BILEVEL_RUNTIME_ROOT="$OUT_ROOT/bridge_search_r1/$run_name" \
DEFAULT_LOCAL_DIR="$CKPT_ROOT/bridge_search_r1/$run_name" \
VALIDATION_DATA_DIR="$LOG_ROOT/bridge_search_r1/trajectory_dumps/$run_name/validation" \
RETRIEVAL_AUDIT_DIR="$LOG_ROOT/bridge_search_r1/trajectory_dumps/$run_name/retrieval_audit" \
PROJECT_NAME="$WANDB_PROJECT" \
EXPERIMENT_NAME="$run_name" \
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-$default_cuda_visible}" \
N_GPUS_PER_NODE="$ray_num_gpus_per_node" \
NNODES="${#ray_gpu_hosts[@]}" \
RAY_TMPDIR="$RAY_TMPDIR" \
RETRIEVER_PORT="$RETRIEVER_PORT" \
RETRIEVER_TIMEOUT="$RETRIEVER_TIMEOUT" \
BILEVEL_RETRIEVER_FAISS_GPU="$BILEVEL_RETRIEVER_FAISS_GPU" \
WANDB_MODE="$WANDB_MODE" \
WANDB_ENTITY="$WANDB_ENTITY" \
WANDB_PROJECT="$WANDB_PROJECT" \
WANDB_DIR="$WANDB_DIR" \
WANDB_CACHE_DIR="$WANDB_CACHE_DIR" \
WANDB_DATA_DIR="$WANDB_DATA_DIR" \
WANDB_ARTIFACT_DIR="$WANDB_ARTIFACT_DIR" \
TRAINER_LOGGER="${TRAINER_LOGGER:-[\"console\",\"wandb\"]}" \
RL_ALG="${RL_ALG:-grpo}" \
ROLLOUT_N="${ROLLOUT_N:-16}" \
TOPK="${TOPK:-3}" \
INTERNAL_TOPK="${INTERNAL_TOPK:-10}" \
INTERNAL_TOPK_STAGE_STEPS="${INTERNAL_TOPK_STAGE_STEPS:-[100]}" \
INTERNAL_TOPK_VALUES="${INTERNAL_TOPK_VALUES:-[10,20]}" \
TOTAL_TRAINING_STEPS="${TOTAL_TRAINING_STEPS:-1}" \
SAVE_FREQ="${SAVE_FREQ:-20}" \
TEST_FREQ="${TEST_FREQ:-20}" \
VAL_BEFORE_TRAIN="${VAL_BEFORE_TRAIN:-False}" \
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-128}" \
VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-64}" \
PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE:-64}" \
PPO_MICRO_BATCH_SIZE_PER_GPU="${PPO_MICRO_BATCH_SIZE_PER_GPU:-1}" \
LOGPROB_MICRO_BATCH_SIZE_PER_GPU="${LOGPROB_MICRO_BATCH_SIZE_PER_GPU:-8}" \
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.25}" \
MAX_NUM_SEQS="${MAX_NUM_SEQS:-128}" \
AGENT_NUM_WORKERS="${AGENT_NUM_WORKERS:-8}" \
ETA_LR="${ETA_LR:-5e-5}" \
ETA_RL_WEIGHT="${ETA_RL_WEIGHT:-0.8}" \
ETA_RL_WEIGHT_STAGE_STEPS="${ETA_RL_WEIGHT_STAGE_STEPS:-[]}" \
ETA_RL_WEIGHT_VALUES="${ETA_RL_WEIGHT_VALUES:-[0.8]}" \
Q_TEMPERATURE="${Q_TEMPERATURE:-0.4}" \
Q_TEMPERATURE_STAGE_STEPS="${Q_TEMPERATURE_STAGE_STEPS:-[]}" \
Q_TEMPERATURE_VALUES="${Q_TEMPERATURE_VALUES:-[0.4]}" \
POSTERIOR_TEMPERATURE="${POSTERIOR_TEMPERATURE:-0.5}" \
POSTERIOR_TEMPERATURE_STAGE_STEPS="${POSTERIOR_TEMPERATURE_STAGE_STEPS:-[]}" \
POSTERIOR_TEMPERATURE_VALUES="${POSTERIOR_TEMPERATURE_VALUES:-[0.5]}" \
RETRIEVER_RL_CREDIT="${RETRIEVER_RL_CREDIT:-posterior_topk}" \
ETA_UPDATE_STAGE_STEPS="${ETA_UPDATE_STAGE_STEPS:-[25,100]}" \
ETA_UPDATE_INTERVALS="${ETA_UPDATE_INTERVALS:-[2,4,8]}" \
THETA_LIKELIHOOD_MICRO_BATCH_SIZE="${THETA_LIKELIHOOD_MICRO_BATCH_SIZE:-8}" \
MAX_LIKELIHOOD_LENGTH="${MAX_LIKELIHOOD_LENGTH:-512}" \
RETRIEVAL_AUDIT_FREQ="${RETRIEVAL_AUDIT_FREQ:-20}" \
RETRIEVAL_AUDIT_MAX_EVENTS="${RETRIEVAL_AUDIT_MAX_EVENTS:-0}" \
RESUME_MODE="${RESUME_MODE:-disable}" \
RESUME_FROM_PATH="${RESUME_FROM_PATH:-null}" \
bash "$job_script_dir/train_search_r1_bilevel.sh" \
  "+ray_kwargs.ray_init.address=$head_ip:$ray_port"

date
