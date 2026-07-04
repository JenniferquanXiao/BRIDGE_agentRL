#!/bin/bash
#$ -cwd
#$ -N search_r1_8h_wb
#$ -l gpu_1=8
#$ -l h_rt=24:00:00
#$ -j y
#$ -o /gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/search_r1_baseline_8h_wandb.$JOB_ID.log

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
export WANDB_MODE="${WANDB_MODE:-online}"
export WANDB_ENTITY="${WANDB_ENTITY:-team-sasya}"
export WANDB_PROJECT="${WANDB_PROJECT:-search_r1_baseline}"
export WANDB_DIR="${WANDB_DIR:-$BS_ROOT/wandb}"
export WANDB_CACHE_DIR="${WANDB_CACHE_DIR:-$BS_ROOT/wandb-cache}"
export WANDB_DATA_DIR="${WANDB_DATA_DIR:-$BS_ROOT/wandb-data}"
export WANDB_ARTIFACT_DIR="${WANDB_ARTIFACT_DIR:-$BS_ROOT/wandb-artifacts}"
export RETRIEVER_PORT="${RETRIEVER_PORT:-8001}"
export RETRIEVER_TOPK="${RETRIEVER_TOPK:-3}"
export RETRIEVER_TIMEOUT="${RETRIEVER_TIMEOUT:-120}"
export RETRIEVER_FAISS_GPU="${RETRIEVER_FAISS_GPU:-0}"
export RETRIEVER_DEDICATED_HOST="${RETRIEVER_DEDICATED_HOST:-0}"
export EXPECTED_RETRIEVER_HOSTS="${EXPECTED_RETRIEVER_HOSTS:-0}"
export EXTERNAL_RETRIEVER_URL="${EXTERNAL_RETRIEVER_URL:-}"
export VERLTOOL_RAY_HIDEPID_COMPAT="${VERLTOOL_RAY_HIDEPID_COMPAT:-1}"
export HYDRA_FULL_ERROR="${HYDRA_FULL_ERROR:-1}"
export PYTHONPATH="$REPO_ROOT/scripts/ray_hidepid_compat:$REPO_ROOT:${PYTHONPATH:-}"
export QRSH_BIN="${QRSH_BIN:-/apps/t4/rhel9/uge/latest/bin/lx-amd64/qrsh}"
cd "${PWD:-$REPO_ROOT}" 2>/dev/null || cd "$REPO_ROOT"

mkdir -p \
  "$LOG_ROOT" "$LOG_ROOT/env" "$OUT_ROOT" "$DATA_ROOT" "$CKPT_ROOT" \
  "$HF_HOME" "$RAY_TMPDIR" "$LOG_ROOT/search_r1_baseline" \
  "$BS_ROOT/tmp/job_scripts/${JOB_ID:-manual}" \
  "$WANDB_DIR" "$WANDB_CACHE_DIR" "$WANDB_DATA_DIR" "$WANDB_ARTIFACT_DIR"

cd "$REPO_ROOT"

job_script_dir="$BS_ROOT/tmp/job_scripts/${JOB_ID:-manual}"
cp scripts/search_r1_baseline_train.sh "$job_script_dir/search_r1_baseline_train.sh"
chmod +x "$job_script_dir/search_r1_baseline_train.sh"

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
git rev-parse HEAD 2>/dev/null || sed -n '1p' exp_logs/search_r1_repro/REPRO_VERSION.txt
if [[ ! -f "$HOME/.netrc" ]]; then
  echo "WARNING: $HOME/.netrc is missing; W&B online logging may fail without prior wandb login."
fi

if [[ -z "${PE_HOSTFILE:-}" || ! -f "$PE_HOSTFILE" ]]; then
  echo "gpu_1=8 run requires PE_HOSTFILE so Ray workers can be launched on allocated hosts." >&2
  exit 1
fi

mapfile -t allocated_hosts < <(awk '{print $1}' "$PE_HOSTFILE" | awk '!seen[$0]++')
expected_ray_gpus="${EXPECTED_RAY_GPUS:-8}"
ray_gpus_per_host="${RAY_GPUS_PER_HOST:-1}"
expected_ray_hosts="${EXPECTED_RAY_HOSTS:-$expected_ray_gpus}"
if [[ "$RETRIEVER_DEDICATED_HOST" == "1" && "$EXPECTED_RETRIEVER_HOSTS" == "0" ]]; then
  EXPECTED_RETRIEVER_HOSTS=1
fi
expected_total_hosts=$((expected_ray_hosts + EXPECTED_RETRIEVER_HOSTS))
if (( ${#allocated_hosts[@]} < expected_total_hosts )); then
  echo "Expected at least ${expected_total_hosts} hosts (${expected_ray_hosts} Ray + ${EXPECTED_RETRIEVER_HOSTS} retriever), got ${#allocated_hosts[@]}." >&2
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

retriever_host=""
if [[ "$RETRIEVER_DEDICATED_HOST" == "1" ]]; then
  for host in "${allocated_hosts[@]}"; do
    in_ray=0
    for ray_host in "${ordered_hosts[@]}"; do
      if [[ "$host" == "$ray_host" ]]; then
        in_ray=1
        break
      fi
    done
    if [[ "$in_ray" == "0" ]]; then
      retriever_host="$host"
      break
    fi
  done
  if [[ -z "$retriever_host" ]]; then
    echo "RETRIEVER_DEDICATED_HOST=1 but no non-Ray host is available." >&2
    printf 'allocated_hosts: %s\n' "${allocated_hosts[@]}" >&2
    printf 'ordered_hosts: %s\n' "${ordered_hosts[@]}" >&2
    exit 1
  fi
fi

head_host="$current_host"
head_ip="$(hostname -I | awk '{print $1}')"
ray_port="${RAY_PORT:-6379}"
ray_num_cpus_per_node="${RAY_NUM_CPUS_PER_NODE:-8}"
ray_num_gpus_per_node="${RAY_NUM_GPUS_PER_NODE:-$ray_gpus_per_host}"
retriever_ip="$head_ip"
if [[ -n "$retriever_host" ]]; then
  retriever_ip="$("$QRSH_BIN" -inherit -nostdin -noshell -V "$retriever_host" \
    bash -lc "hostname -I | cut -d' ' -f1" | tail -n 1)"
fi
export RETRIEVER_URL="http://${retriever_ip}:${RETRIEVER_PORT}/retrieve"
if [[ -n "$EXTERNAL_RETRIEVER_URL" ]]; then
  export RETRIEVER_URL="$EXTERNAL_RETRIEVER_URL"
fi

echo "HEAD_HOST=$head_host"
echo "HEAD_IP=$head_ip"
echo "RAY_PORT=$ray_port"
echo "RAY_NUM_GPUS_PER_NODE=$ray_num_gpus_per_node"
echo "RETRIEVER_DEDICATED_HOST=$RETRIEVER_DEDICATED_HOST"
echo "RETRIEVER_HOST=${retriever_host:-$head_host}"
echo "RETRIEVER_IP=$retriever_ip"
echo "EXTERNAL_RETRIEVER_URL=${EXTERNAL_RETRIEVER_URL:-}"
echo "RETRIEVER_URL=$RETRIEVER_URL"
printf 'ORDERED_RAY_HOSTS=%s\n' "${ordered_hosts[*]}"

worker_launcher="$job_script_dir/start_ray_worker.sh"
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
export RAY_TMPDIR=$JOB_TMP/ray
mkdir -p "$RAY_TMPDIR"

echo "PATH=$PATH"
echo "LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}"
echo "PYTHONPATH=${PYTHONPATH:-}"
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
retriever_pid=""
retriever_qrsh_pid=""
worker_ssh_pids=()

cleanup() {
  set +e
  if [[ -n "${retriever_pid:-}" ]]; then
    pkill -9 -P "$retriever_pid" 2>/dev/null || true
    kill -9 "$retriever_pid" 2>/dev/null || true
  fi
  if [[ -n "${retriever_qrsh_pid:-}" ]]; then
    kill "$retriever_qrsh_pid" 2>/dev/null || true
  fi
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

# No global 'ray stop': it matches every same-user Ray on this (possibly shared) host.
ray_head_log="$LOG_ROOT/search_r1_baseline/ray_head.${JOB_ID:-manual}.log"
"$CONDA_ENVS_PATH/verltool/bin/ray" start \
  --head \
  --node-ip-address="$head_ip" \
  --port="$ray_port" \
  --num-cpus="$ray_num_cpus_per_node" \
  --num-gpus="$ray_num_gpus_per_node" \
  --include-dashboard=False \
  --temp-dir="$RAY_TMPDIR" \
  --block \
  > "$ray_head_log" 2>&1 &
ray_head_pid=$!
sleep 10

for host in "${ordered_hosts[@]:1}"; do
  worker_log="$LOG_ROOT/search_r1_baseline/ray_worker.${JOB_ID:-manual}.${host}.log"
  "$QRSH_BIN" -inherit -verbose -nostdin -noshell -V -v PWD="$REPO_ROOT" "$host" \
    bash "$worker_launcher" "$head_ip" "$ray_port" "$ray_num_cpus_per_node" "$host" "$ray_num_gpus_per_node" \
    > "$worker_log" 2>&1 &
  worker_ssh_pids+=("$!")
  sleep 1
done

ray_resources_log="$LOG_ROOT/search_r1_baseline/ray_resources.${JOB_ID:-manual}.log"
ray_ready=0
for attempt in $(seq 1 180); do
  if "$CONDA_ENVS_PATH/verltool/bin/python" - "$head_ip:$ray_port" "$expected_ray_gpus" > "$ray_resources_log.tmp" 2>&1 <<'PY'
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
    tail -80 "$LOG_ROOT/search_r1_baseline/ray_worker.${JOB_ID:-manual}.${host}.log" >&2 || true
  done
  exit 1
fi

index_file="$DATA_ROOT/search_r1/retriever_index/e5_Flat.index"
corpus_file="$DATA_ROOT/search_r1/retriever_index/wiki-18.jsonl"
train_file="$DATA_ROOT/search_r1/training_data/train.parquet"
val_file="$DATA_ROOT/search_r1/training_data/test.parquet"

test -f "$index_file"
test -f "$corpus_file"
test -f "$train_file"
test -f "$val_file"

retriever_log="$LOG_ROOT/search_r1_baseline/retriever_8h.${JOB_ID:-manual}.log"
retriever_args=(
  ./verl_tool/servers/tools/utils/retrieval_server.py
  --index_path "$index_file"
  --corpus_path "$corpus_file"
  --topk "$RETRIEVER_TOPK"
  --retriever_name e5
  --retriever_model intfloat/e5-base-v2
)
if [[ "$RETRIEVER_FAISS_GPU" == "1" ]]; then
  retriever_args+=(--faiss_gpu)
fi

echo "RETRIEVER_FAISS_GPU=$RETRIEVER_FAISS_GPU"
if [[ -n "$EXTERNAL_RETRIEVER_URL" ]]; then
  echo "Using external retriever service at $RETRIEVER_URL; skipping local retrieval_server startup."
elif [[ -n "$retriever_host" ]]; then
  retriever_launcher="$job_script_dir/start_retriever.sh"
  cat > "$retriever_launcher" <<'EOS'
#!/bin/bash
set -euo pipefail

retriever_port="$1"
retriever_topk="$2"
retriever_faiss_gpu="$3"

export PROJECT_NAME=selective-agentRL
export WORK=/work/1/ua04001
export REPO_ROOT=$WORK/projects/$PROJECT_NAME
export BS_ROOT=/gs/bs/tga-digitaltwin/sasya/$PROJECT_NAME
export DATA_ROOT=$BS_ROOT/data
export HF_HOME=/gs/bs/tga-digitaltwin/sasya/hf-cache
export HF_HUB_CACHE=$HF_HOME/hub
export HF_DATASETS_CACHE=$HF_HOME/datasets
export TORCH_HOME=$HF_HOME/torch
export CONDA_ENVS_PATH=$WORK/conda/envs
export PYTHONNOUSERSITE=1
export RETRIEVER_PORT="$retriever_port"
export CUDA_PATH=/apps/t4/rhel9/cuda/12.8.0
export LD_LIBRARY_PATH="/apps/t4/rhel9/free/nccl/2.29.3/cuda13.1.1/lib:/apps/t4/rhel9/cuda/12.8.0/lib64:/apps/t4/rhel9/cuda/12.8.0/extras/CUPTI/lib64:${LD_LIBRARY_PATH:-}"

cd "$REPO_ROOT"
echo "retriever_host=$(hostname)"
hostname -f || true
nvidia-smi -L || true

index_file="$DATA_ROOT/search_r1/retriever_index/e5_Flat.index"
corpus_file="$DATA_ROOT/search_r1/retriever_index/wiki-18.jsonl"
test -f "$index_file"
test -f "$corpus_file"

retriever_args=(
  ./verl_tool/servers/tools/utils/retrieval_server.py
  --index_path "$index_file"
  --corpus_path "$corpus_file"
  --topk "$retriever_topk"
  --retriever_name e5
  --retriever_model intfloat/e5-base-v2
)
if [[ "$retriever_faiss_gpu" == "1" ]]; then
  retriever_args+=(--faiss_gpu)
fi

exec env PYTHONPATH="$REPO_ROOT" "$CONDA_ENVS_PATH/search-retriever/bin/python" "${retriever_args[@]}"
EOS
  chmod +x "$retriever_launcher"
  "$QRSH_BIN" -inherit -verbose -nostdin -noshell -V -v PWD="$REPO_ROOT" "$retriever_host" \
    bash "$retriever_launcher" "$RETRIEVER_PORT" "$RETRIEVER_TOPK" "$RETRIEVER_FAISS_GPU" \
    > "$retriever_log" 2>&1 &
  retriever_qrsh_pid=$!
else
  PYTHONPATH="$REPO_ROOT" "$CONDA_ENVS_PATH/search-retriever/bin/python" "${retriever_args[@]}" \
    > "$retriever_log" 2>&1 &
  retriever_pid=$!
fi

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
  -o "$LOG_ROOT/search_r1_baseline/retriever_probe_8h.${JOB_ID:-manual}.json"

verltool_python="$CONDA_ENVS_PATH/verltool/bin/python"
test -x "$verltool_python"
export PATH="$CONDA_ENVS_PATH/verltool/bin:$PATH"

"$verltool_python" - <<'PY'
import numpy, ray, torch, transformers, vllm, verl_tool
from transformers import AutoModelForVision2Seq
print("numpy", numpy.__version__)
print("ray", ray.__version__)
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.device_count())
print("transformers", transformers.__version__, AutoModelForVision2Seq)
print("vllm", vllm.__version__)
print("verl_tool import ok")
PY

"$verltool_python" -m pip freeze > "$LOG_ROOT/env/pip_freeze_verltool.baseline_8h.${JOB_ID:-manual}.txt"
"$CONDA_ENVS_PATH/search-retriever/bin/python" -m pip freeze > "$LOG_ROOT/env/pip_freeze_search_retriever.baseline_8h.${JOB_ID:-manual}.txt"

model_input="${MODEL_PATH:-${MODEL_ID:-Qwen/Qwen2.5-7B}}"
resolved_model_path="$model_input"
model_path_record="$LOG_ROOT/search_r1_baseline/model_path_8h.${JOB_ID:-manual}.txt"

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
default_cuda_visible="$(seq -s, 0 $((ray_num_gpus_per_node - 1)))"

PYTHON_BIN="$verltool_python" \
MODEL_PATH="$resolved_model_path" \
TRAIN_DATA="$train_file" \
VAL_DATA="$val_file" \
LOG_DIR="$LOG_ROOT/search_r1_baseline" \
CKPT_DIR="$CKPT_ROOT/search_r1_baseline" \
RUN_PROFILE="${RUN_PROFILE:-pilot40-8h100-wandb}" \
RUN_STAMP="tsubame_${JOB_ID:-manual}" \
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-$default_cuda_visible}" \
RETRIEVER_URL="$RETRIEVER_URL" \
RETRIEVER_TOPK="$RETRIEVER_TOPK" \
RETRIEVER_TIMEOUT="$RETRIEVER_TIMEOUT" \
TOOL_HOST="$head_ip" \
WANDB_MODE="$WANDB_MODE" \
WANDB_ENTITY="$WANDB_ENTITY" \
WANDB_PROJECT="$WANDB_PROJECT" \
WANDB_DIR="$WANDB_DIR" \
WANDB_CACHE_DIR="$WANDB_CACHE_DIR" \
WANDB_DATA_DIR="$WANDB_DATA_DIR" \
WANDB_ARTIFACT_DIR="$WANDB_ARTIFACT_DIR" \
TRAINER_LOGGERS="${TRAINER_LOGGERS:-['console','file','wandb']}" \
VERL_FILE_LOGGER_ROOT="$LOG_ROOT/search_r1_baseline/file_metrics" \
RAY_INIT_ADDRESS="$head_ip:$ray_port" \
TRAIN_STEPS="${TRAIN_STEPS:-40}" \
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-512}" \
VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-512}" \
VAL_MAX_SAMPLES="${VAL_MAX_SAMPLES:-2048}" \
VAL_BEFORE_TRAIN="${VAL_BEFORE_TRAIN:-True}" \
N_SAMPLES="${N_SAMPLES:-16}" \
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.4}" \
MAX_NUM_SEQS="${MAX_NUM_SEQS:-512}" \
SAVE_FREQ="${SAVE_FREQ:-10}" \
TEST_FREQ="${TEST_FREQ:-20}" \
N_GPUS_PER_NODE="$ray_num_gpus_per_node" \
N_NODES="${#ordered_hosts[@]}" \
"$job_script_dir/search_r1_baseline_train.sh"

date
