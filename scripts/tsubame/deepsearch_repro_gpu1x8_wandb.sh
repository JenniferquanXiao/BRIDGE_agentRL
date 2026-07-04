#!/bin/bash
#$ -cwd
#$ -N ds8b_8h_wb
#$ -l gpu_1=8
#$ -l h_rt=24:00:00
#$ -j y
#$ -o /gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/deepsearch_repro_8h_wandb.$JOB_ID.log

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
export OUT_ROOT=$BS_ROOT/outputs
export DATA_ROOT=$BS_ROOT/data
export CKPT_ROOT=$BS_ROOT/checkpoints
export HF_HOME=/gs/bs/tga-digitaltwin/sasya/hf-cache
export HF_HUB_CACHE=$HF_HOME/hub
export HF_DATASETS_CACHE=$HF_HOME/datasets
export TRANSFORMERS_CACHE=$HF_HOME/transformers
export TORCH_HOME=$HF_HOME/torch
export HF_HUB_DOWNLOAD_TIMEOUT="${HF_HUB_DOWNLOAD_TIMEOUT:-120}"
export CONDA_ENVS_PATH=$WORK/conda/envs
export CONDA_PKGS_DIRS=$WORK/conda/pkgs
export PIP_CACHE_DIR=$WORK/pip-cache
export JOB_TMP=${T4TMPDIR:-/tmp}
export TMPDIR=$JOB_TMP
export RAY_TMPDIR=$JOB_TMP/deepsearch_train_ray
export PYTHONNOUSERSITE=1
export RAY_ENABLE_UV_RUN_RUNTIME_ENV=0
export WANDB_MODE="${WANDB_MODE:-online}"
export WANDB_ENTITY="${WANDB_ENTITY:-team-sasya}"
export WANDB_PROJECT="${WANDB_PROJECT:-deepsearch}"
export WANDB_DIR="${WANDB_DIR:-$BS_ROOT/wandb}"
export WANDB_CACHE_DIR="${WANDB_CACHE_DIR:-$BS_ROOT/wandb-cache}"
export WANDB_DATA_DIR="${WANDB_DATA_DIR:-$BS_ROOT/wandb-data}"
export WANDB_ARTIFACT_DIR="${WANDB_ARTIFACT_DIR:-$BS_ROOT/wandb-artifacts}"
export VERL_FILE_LOGGER_ROOT="${VERL_FILE_LOGGER_ROOT:-$LOG_ROOT/deepsearch_repro/file_metrics}"
export NCCL_DEBUG="${NCCL_DEBUG:-INFO}"
export VLLM_USE_V1=1
export SERPER_API_KEY="${SERPER_API_KEY:-cache-only-dummy}"
export DEEPSEARCH_REQUIRE_LIVE_SERPER="${DEEPSEARCH_REQUIRE_LIVE_SERPER:-1}"
export DEEPSEARCH_PROBE_LIVE_SERPER="${DEEPSEARCH_PROBE_LIVE_SERPER:-1}"
export GOOGLE_SEARCH_CACHE_FILE="${GOOGLE_SEARCH_CACHE_FILE:-$HOME/.verl_cache/google_search_basic_cache.jsonl}"
export GOOGLE_SEARCH_CACHE_SIZE="${GOOGLE_SEARCH_CACHE_SIZE:-250000}"
export GOOGLE_SEARCH_CACHE_TTL="${GOOGLE_SEARCH_CACHE_TTL:-0}"
export HYDRA_FULL_ERROR=1
export QRSH_BIN="${QRSH_BIN:-/apps/t4/rhel9/uge/latest/bin/lx-amd64/qrsh}"

mkdir -p \
  "$LOG_ROOT/deepsearch_repro" "$LOG_ROOT/env" "$OUT_ROOT" "$DATA_ROOT/deepsearch" "$CKPT_ROOT/deepsearch_repro" \
  "$HF_HOME" "$HF_HUB_CACHE" "$HF_DATASETS_CACHE" "$TRANSFORMERS_CACHE" "$TORCH_HOME" \
  "$CONDA_ENVS_PATH" "$CONDA_PKGS_DIRS" "$PIP_CACHE_DIR" "$RAY_TMPDIR" \
  "$WANDB_DIR" "$WANDB_CACHE_DIR" "$WANDB_DATA_DIR" "$WANDB_ARTIFACT_DIR" "$VERL_FILE_LOGGER_ROOT" \
  "$HOME/.verl_cache" "$REPO_ROOT/data" "$BS_ROOT/tmp/job_scripts/${JOB_ID:-manual}"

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
git rev-parse HEAD 2>/dev/null || true
if [[ ! -f "$HOME/.netrc" ]]; then
  echo "WARNING: $HOME/.netrc is missing; W&B online logging may fail without prior wandb login."
fi

if [[ -z "${PE_HOSTFILE:-}" || ! -f "$PE_HOSTFILE" ]]; then
  echo "This run requires PE_HOSTFILE so Ray workers can be launched on allocated hosts." >&2
  exit 1
fi

mapfile -t allocated_hosts < <(awk '{print $1}' "$PE_HOSTFILE" | awk '!seen[$0]++')
expected_ray_gpus="${EXPECTED_RAY_GPUS:-8}"
ray_gpus_per_host="${RAY_GPUS_PER_HOST:-1}"
expected_ray_hosts="${EXPECTED_RAY_HOSTS:-$expected_ray_gpus}"
if (( ${#allocated_hosts[@]} < expected_ray_hosts )); then
  echo "Expected at least ${expected_ray_hosts} hosts, got ${#allocated_hosts[@]}." >&2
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

ordered_hosts=("$current_host")
for host in "${allocated_hosts[@]}"; do
  if [[ "$host" != "$current_host" && "${#ordered_hosts[@]}" -lt "$expected_ray_hosts" ]]; then
    ordered_hosts+=("$host")
  fi
done
if (( ${#ordered_hosts[@]} != expected_ray_hosts )); then
  echo "Could not select ${expected_ray_hosts} Ray hosts from allocation." >&2
  printf 'allocated_hosts: %s\n' "${allocated_hosts[@]}" >&2
  printf 'ordered_hosts: %s\n' "${ordered_hosts[@]}" >&2
  exit 1
fi

head_host="$current_host"
head_ip="$(hostname -I | awk '{print $1}')"
ray_port="${RAY_PORT:-6379}"
ray_num_cpus_per_node="${RAY_NUM_CPUS_PER_NODE:-8}"
ray_num_gpus_per_node="${RAY_NUM_GPUS_PER_NODE:-$ray_gpus_per_host}"
default_cuda_visible="$(seq -s, 0 $((ray_num_gpus_per_node - 1)))"
job_script_dir="$BS_ROOT/tmp/job_scripts/${JOB_ID:-manual}"

echo "HEAD_HOST=$head_host"
echo "HEAD_IP=$head_ip"
echo "RAY_PORT=$ray_port"
echo "RAY_NUM_GPUS_PER_NODE=$ray_num_gpus_per_node"
printf 'ORDERED_RAY_HOSTS=%s\n' "${ordered_hosts[*]}"

worker_launcher="$job_script_dir/start_deepsearch_ray_worker.sh"
cat > "$worker_launcher" <<'EOS'
#!/bin/bash
set -euo pipefail

head_ip="$1"
ray_port="$2"
ray_num_cpus="$3"
host_label="$4"
ray_num_gpus="$5"

echo "worker_host=$host_label"
hostname
hostname -f || true

export WORK=/work/1/ua04001
export REPO_ROOT=$WORK/projects/selective-agentRL
export CONDA_ENVS_PATH=$WORK/conda/envs
export RAY_ENABLE_UV_RUN_RUNTIME_ENV=0
export VERLTOOL_RAY_HIDEPID_COMPAT=1
export PYTHONNOUSERSITE=1
export PYTHONPATH="$REPO_ROOT/scripts/ray_hidepid_compat:$REPO_ROOT:${PYTHONPATH:-}"
export CUDA_PATH=/apps/t4/rhel9/cuda/12.8.0
export LD_LIBRARY_PATH="/apps/t4/rhel9/free/nccl/2.29.3/cuda13.1.1/lib:/apps/t4/rhel9/cuda/12.8.0/lib64:/apps/t4/rhel9/cuda/12.8.0/extras/CUPTI/lib64:${LD_LIBRARY_PATH:-}"
export JOB_TMP=${T4TMPDIR:-/tmp}
export TMPDIR=$JOB_TMP
export RAY_TMPDIR=$JOB_TMP/deepsearch_train_ray
mkdir -p "$RAY_TMPDIR"

nvidia-smi -L || true
# No global 'ray stop': it matches every same-user Ray on this (possibly shared) host.
exec "$CONDA_ENVS_PATH/verltool/bin/ray" start \
  --address="$head_ip:$ray_port" \
  --num-cpus="$ray_num_cpus" \
  --num-gpus="$ray_num_gpus" \
  --temp-dir="$RAY_TMPDIR" \
  --block
EOS
chmod +x "$worker_launcher"

ray_head_pid=""
worker_ssh_pids=()

cleanup() {
  set +e
  for pid in "${worker_ssh_pids[@]:-}"; do
    kill "$pid" 2>/dev/null || true
  done
  for host in "${ordered_hosts[@]:-}"; do
    # Session-scoped cleanup: Ray processes embed this job's RAY_TMPDIR in their
    # cmdline; a global 'ray stop --force' would kill same-user Ray sessions from
    # other projects co-scheduled on shared hosts.
    if [[ "$host" == "$current_host" ]]; then
      pkill -TERM -u "$USER" -f "$RAY_TMPDIR" >/dev/null 2>&1 || true
      sleep 2
      pkill -KILL -u "$USER" -f "$RAY_TMPDIR" >/dev/null 2>&1 || true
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

conda activate "$CONDA_ENVS_PATH/verltool"
export VERLTOOL_RAY_HIDEPID_COMPAT="${VERLTOOL_RAY_HIDEPID_COMPAT:-1}"
export PYTHONPATH="$REPO_ROOT/scripts/ray_hidepid_compat:$REPO_ROOT:${PYTHONPATH:-}"
# No global 'ray stop': it matches every same-user Ray on this (possibly shared) host.

ray_head_log="$LOG_ROOT/deepsearch_repro/ray_head.${JOB_ID:-manual}.log"
ray start \
  --head \
  --node-ip-address="$head_ip" \
  --port="$ray_port" \
  --num-cpus="$ray_num_cpus_per_node" \
  --num-gpus="$ray_num_gpus_per_node" \
  --include-dashboard=false \
  --disable-usage-stats \
  --temp-dir="$RAY_TMPDIR" \
  --block \
  > "$ray_head_log" 2>&1 &
ray_head_pid=$!
sleep 10

for host in "${ordered_hosts[@]:1}"; do
  worker_log="$LOG_ROOT/deepsearch_repro/ray_worker.${JOB_ID:-manual}.${host}.log"
  "$QRSH_BIN" -inherit -verbose -nostdin -noshell -V -v PWD="$REPO_ROOT" "$host" \
    bash "$worker_launcher" "$head_ip" "$ray_port" "$ray_num_cpus_per_node" "$host" "$ray_num_gpus_per_node" \
    > "$worker_log" 2>&1 &
  worker_ssh_pids+=("$!")
  sleep 1
done

ray_resources_log="$LOG_ROOT/deepsearch_repro/ray_resources.${JOB_ID:-manual}.log"
ray_ready=0
for attempt in $(seq 1 180); do
  if python - "$head_ip:$ray_port" "$expected_ray_gpus" > "$ray_resources_log.tmp" 2>&1 <<'PY'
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
    tail -80 "$LOG_ROOT/deepsearch_repro/ray_worker.${JOB_ID:-manual}.${host}.log" >&2 || true
  done
  exit 1
fi

ln -sfn "$DATA_ROOT/deepsearch" "$REPO_ROOT/data/deepsearch"
train_data="$DATA_ROOT/deepsearch/hard_search_1k.parquet"
val_data="[$DATA_ROOT/deepsearch/gaia_test.parquet,$DATA_ROOT/deepsearch/hle_test.parquet,$DATA_ROOT/deepsearch/webwalker_test.parquet,$DATA_ROOT/deepsearch/xbench_test.parquet]"
test -f "$train_data"
test -f "$DATA_ROOT/deepsearch/gaia_test.parquet"
test -f "$DATA_ROOT/deepsearch/hle_test.parquet"
test -f "$DATA_ROOT/deepsearch/webwalker_test.parquet"
test -f "$DATA_ROOT/deepsearch/xbench_test.parquet"
test -s "$HOME/.verl_cache/google_search_basic_cache.jsonl"

python - <<'PY'
import torch, transformers, ray, vllm
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.device_count())
print("transformers", transformers.__version__)
print("ray", ray.__version__)
print("vllm", vllm.__version__)
PY

python -m pip freeze > "$LOG_ROOT/env/pip_freeze_verltool.deepsearch_repro.${JOB_ID:-manual}.txt"

model_input="${MODEL_ID:-Qwen/Qwen3-8B}"
model_path_record="$LOG_ROOT/deepsearch_repro/model_path.${JOB_ID:-manual}.txt"
if [[ -d "$model_input" ]]; then
  model_path="$model_input"
  printf '%s\n' "$model_path" > "$model_path_record"
else
  MODEL_ID="$model_input" python - <<'PY' > "$model_path_record"
import os
from huggingface_hub import snapshot_download

repo_id = os.environ["MODEL_ID"]
revision = os.environ.get("MODEL_REVISION") or None
cache_dir = os.environ.get("HF_HUB_CACHE")
path = snapshot_download(repo_id=repo_id, revision=revision, cache_dir=cache_dir)
print(path)
PY
  model_path="$(tail -n 1 "$model_path_record")"
fi
test -d "$model_path"
echo "MODEL_INPUT=$model_input"
echo "MODEL_PATH=$model_path"

tool_port=$(shuf -i 30000-31000 -n 1)
run_stamp="tsubame_${JOB_ID:-manual}"
run_profile="${RUN_PROFILE:-official100-nodef2-8h100-wandb}"

PYTHON_BIN="$CONDA_ENVS_PATH/verltool/bin/python" \
DATA_DIR="$DATA_ROOT/deepsearch" \
MODEL_PATH="$model_path" \
TRAIN_DATA="$train_data" \
VAL_DATA="$val_data" \
LOG_DIR="$LOG_ROOT/deepsearch_repro" \
CKPT_DIR="$CKPT_ROOT/deepsearch_repro" \
RUN_PROFILE="$run_profile" \
RUN_STAMP="$run_stamp" \
TOOL_HOST="$head_ip" \
TOOL_PORT="$tool_port" \
TOOL_RAY_ADDRESS="$head_ip:$ray_port" \
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-$default_cuda_visible}" \
WANDB_MODE="$WANDB_MODE" \
WANDB_ENTITY="$WANDB_ENTITY" \
WANDB_PROJECT="$WANDB_PROJECT" \
WANDB_DIR="$WANDB_DIR" \
WANDB_CACHE_DIR="$WANDB_CACHE_DIR" \
WANDB_DATA_DIR="$WANDB_DATA_DIR" \
WANDB_ARTIFACT_DIR="$WANDB_ARTIFACT_DIR" \
VERL_FILE_LOGGER_ROOT="$VERL_FILE_LOGGER_ROOT" \
RAY_INIT_ADDRESS="$head_ip:$ray_port" \
N_GPUS_PER_NODE="$ray_num_gpus_per_node" \
N_NODES="${#ordered_hosts[@]}" \
scripts/deepsearch_train.sh

date
