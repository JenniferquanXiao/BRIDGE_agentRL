#!/bin/bash
#$ -cwd
#$ -N sr1_ret_h
#$ -l node_h=1
#$ -l h_rt=24:00:00
#$ -j y
#$ -o /gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/search_r1_retriever_nodeh_service.$JOB_ID.log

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
export DATA_ROOT=$BS_ROOT/data
export HF_HOME=/gs/bs/tga-digitaltwin/sasya/hf-cache
export HF_HUB_CACHE=$HF_HOME/hub
export HF_DATASETS_CACHE=$HF_HOME/datasets
export TORCH_HOME=$HF_HOME/torch
export CONDA_ENVS_PATH=$WORK/conda/envs
export PYTHONNOUSERSITE=1
export JOB_TMP=${T4TMPDIR:-/tmp}
export TMPDIR=$JOB_TMP
export RETRIEVER_PORT="${RETRIEVER_PORT:-8001}"
export RETRIEVER_TOPK="${RETRIEVER_TOPK:-3}"
export SERVICE_TAG="${SERVICE_TAG:-nodeh_${JOB_ID:-manual}}"
export SERVICE_DIR="${SERVICE_DIR:-$BS_ROOT/tmp/search_r1_external_retriever}"

mkdir -p "$LOG_ROOT/search_r1_retriever_service" "$SERVICE_DIR" \
  "$HF_HOME" "$HF_HUB_CACHE" "$HF_DATASETS_CACHE" "$TORCH_HOME"
cd "$REPO_ROOT"

ready_env="$SERVICE_DIR/${SERVICE_TAG}.ready.env"
pending_env="$SERVICE_DIR/${SERVICE_TAG}.pending.env"
failed_env="$SERVICE_DIR/${SERVICE_TAG}.failed.env"
rm -f "$ready_env" "$pending_env" "$failed_env"

host_short="$(hostname -s)"
host_fqdn="$(hostname -f 2>/dev/null || hostname)"
host_ip="$(hostname -I | awk '{print $1}')"
retriever_url="http://${host_ip}:${RETRIEVER_PORT}/retrieve"

cat > "$pending_env" <<EOF
SERVICE_TAG=$SERVICE_TAG
JOB_ID=${JOB_ID:-manual}
HOST_SHORT=$host_short
HOST_FQDN=$host_fqdn
HOST_IP=$host_ip
RETRIEVER_PORT=$RETRIEVER_PORT
RETRIEVER_URL=$retriever_url
STATUS=pending
EOF

echo "JOB_ID=${JOB_ID:-manual}"
echo "SERVICE_TAG=$SERVICE_TAG"
echo "HOST_SHORT=$host_short"
echo "HOST_FQDN=$host_fqdn"
echo "HOST_IP=$host_ip"
echo "RETRIEVER_URL=$retriever_url"
date
nvidia-smi
nvidia-smi -L

index_file="$DATA_ROOT/search_r1/retriever_index/e5_Flat.index"
corpus_file="$DATA_ROOT/search_r1/retriever_index/wiki-18.jsonl"
test -f "$index_file"
test -f "$corpus_file"

"$CONDA_ENVS_PATH/search-retriever/bin/python" - <<'PY'
import faiss
import torch

print("faiss", faiss.__version__, "gpus", faiss.get_num_gpus())
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), "devices", torch.cuda.device_count())
PY

retriever_log="$LOG_ROOT/search_r1_retriever_service/retriever_nodeh.${SERVICE_TAG}.${JOB_ID:-manual}.log"
retriever_pid=""

cleanup() {
  set +e
  if [[ -n "${retriever_pid:-}" ]]; then
    pkill -9 -P "$retriever_pid" 2>/dev/null || true
    kill -9 "$retriever_pid" 2>/dev/null || true
  fi
  rm -f "$pending_env"
}
trap cleanup EXIT

PYTHONPATH="$REPO_ROOT" "$CONDA_ENVS_PATH/search-retriever/bin/python" \
  ./verl_tool/servers/tools/utils/retrieval_server.py \
  --index_path "$index_file" \
  --corpus_path "$corpus_file" \
  --topk "$RETRIEVER_TOPK" \
  --retriever_name e5 \
  --retriever_model intfloat/e5-base-v2 \
  --faiss_gpu \
  > "$retriever_log" 2>&1 &
retriever_pid=$!

ready=0
for _ in $(seq 1 240); do
  if ! kill -0 "$retriever_pid" 2>/dev/null; then
    echo "Retriever process exited before readiness." >&2
    tail -200 "$retriever_log" >&2 || true
    cat > "$failed_env" <<EOF
SERVICE_TAG=$SERVICE_TAG
JOB_ID=${JOB_ID:-manual}
HOST_IP=$host_ip
RETRIEVER_URL=$retriever_url
STATUS=failed
EOF
    exit 1
  fi
  if curl -fsS --max-time 10 -X POST "$retriever_url" \
    -H 'Content-Type: application/json' \
    -d '{"queries":["retriever readiness probe"],"topk":1,"return_scores":true}' >/dev/null 2>&1; then
    ready=1
    break
  fi
  sleep 10
done

if [[ "$ready" != "1" ]]; then
  echo "Retriever service did not become ready." >&2
  tail -200 "$retriever_log" >&2 || true
  cat > "$failed_env" <<EOF
SERVICE_TAG=$SERVICE_TAG
JOB_ID=${JOB_ID:-manual}
HOST_IP=$host_ip
RETRIEVER_URL=$retriever_url
STATUS=timeout
EOF
  exit 1
fi

probe_json="$LOG_ROOT/search_r1_retriever_service/retriever_nodeh_probe.${SERVICE_TAG}.${JOB_ID:-manual}.json"
curl -fsS --max-time 30 -X POST "$retriever_url" \
  -H 'Content-Type: application/json' \
  -d '{"queries":["Who wrote the novel 1984?"],"topk":3,"return_scores":true}' \
  -o "$probe_json"

cat > "$ready_env" <<EOF
SERVICE_TAG=$SERVICE_TAG
JOB_ID=${JOB_ID:-manual}
HOST_SHORT=$host_short
HOST_FQDN=$host_fqdn
HOST_IP=$host_ip
RETRIEVER_PORT=$RETRIEVER_PORT
RETRIEVER_URL=$retriever_url
RETRIEVER_LOG=$retriever_log
PROBE_JSON=$probe_json
STATUS=ready
EOF
rm -f "$pending_env"

echo "Retriever service ready: $retriever_url"
echo "READY_ENV=$ready_env"
tail -80 "$retriever_log" || true

wait "$retriever_pid"
