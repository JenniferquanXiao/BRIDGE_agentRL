#!/bin/bash
#$ -cwd
#$ -N sr1_faiss_probe
#$ -l node_h=1
#$ -l h_rt=2:00:00
#$ -j y
#$ -o /gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/search_r1_faiss_gpu_nodeh_probe.$JOB_ID.log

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
export RETRIEVER_URL="http://127.0.0.1:${RETRIEVER_PORT}/retrieve"

mkdir -p "$LOG_ROOT/search_r1_preflight" "$HF_HOME" "$HF_HUB_CACHE" "$HF_DATASETS_CACHE" "$TORCH_HOME"
cd "$REPO_ROOT"

echo "JOB_ID=${JOB_ID:-manual}"
hostname
hostname -f || true
date
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}"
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

retriever_log="$LOG_ROOT/search_r1_preflight/retriever_gpu_nodeh.${JOB_ID:-manual}.log"
retriever_pid=""

cleanup() {
  set +e
  if [[ -n "${retriever_pid:-}" ]]; then
    pkill -9 -P "$retriever_pid" 2>/dev/null || true
    kill -9 "$retriever_pid" 2>/dev/null || true
  fi
}
trap cleanup EXIT

PYTHONPATH="$REPO_ROOT" "$CONDA_ENVS_PATH/search-retriever/bin/python" \
  ./verl_tool/servers/tools/utils/retrieval_server.py \
  --index_path "$index_file" \
  --corpus_path "$corpus_file" \
  --topk 3 \
  --retriever_name e5 \
  --retriever_model intfloat/e5-base-v2 \
  --faiss_gpu \
  > "$retriever_log" 2>&1 &
retriever_pid=$!

ready=0
for _ in $(seq 1 180); do
  if curl -fsS --max-time 10 -X POST "$RETRIEVER_URL" \
    -H 'Content-Type: application/json' \
    -d '{"queries":["retriever readiness probe"],"topk":1,"return_scores":true}' >/dev/null 2>&1; then
    ready=1
    break
  fi
  sleep 10
done

if [[ "$ready" != "1" ]]; then
  echo "GPU FAISS retriever did not become ready." >&2
  tail -200 "$retriever_log" >&2 || true
  exit 1
fi

probe_json="$LOG_ROOT/search_r1_preflight/retriever_gpu_nodeh_probe.${JOB_ID:-manual}.json"
curl -fsS --max-time 30 -X POST "$RETRIEVER_URL" \
  -H 'Content-Type: application/json' \
  -d '{"queries":["Who wrote the novel 1984?"],"topk":3,"return_scores":true}' \
  -o "$probe_json"

"$CONDA_ENVS_PATH/search-retriever/bin/python" - "$probe_json" <<'PY'
import json
import sys

path = sys.argv[1]
with open(path, "r", encoding="utf-8") as f:
    data = json.load(f)
print(json.dumps(data, ensure_ascii=False)[:2000])
PY

tail -80 "$retriever_log" || true
echo "GPU FAISS node_h probe passed: $probe_json"
