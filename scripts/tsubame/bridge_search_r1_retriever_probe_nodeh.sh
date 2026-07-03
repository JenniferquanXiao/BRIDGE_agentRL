#!/bin/bash
#$ -cwd
#$ -N bridge_retprobe
#$ -l node_h=1
#$ -l h_rt=2:00:00
#$ -j y
#$ -o /gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/bridge_search_r1_retriever_probe_nodeh.$JOB_ID.log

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
export TRANSFORMERS_CACHE=$HF_HOME/transformers
export TORCH_HOME=$HF_HOME/torch
export BRIDGE_VERLTOOL_ENV="${BRIDGE_VERLTOOL_ENV:-$BS_ROOT/envs/verltool-bridge-faissgpu114}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"
export JOB_TMP=${T4TMPDIR:-/tmp}
export TMPDIR=$JOB_TMP
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export GOTO_NUM_THREADS="${GOTO_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export NUMEXPR_MAX_THREADS="${NUMEXPR_MAX_THREADS:-1}"

mkdir -p "$LOG_ROOT/bridge_search_r1" "$HF_HOME" "$HF_HUB_CACHE" "$HF_DATASETS_CACHE" "$TRANSFORMERS_CACHE" "$TORCH_HOME"
cd "$REPO_ROOT"

echo "JOB_ID=${JOB_ID:-}"
hostname
date
echo "PE_HOSTFILE=${PE_HOSTFILE:-}"
test -n "${PE_HOSTFILE:-}" && cat "$PE_HOSTFILE"
echo "BRIDGE_VERLTOOL_ENV=$BRIDGE_VERLTOOL_ENV"
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
nvidia-smi

if [[ ! -x "$BRIDGE_VERLTOOL_ENV/bin/python" ]]; then
  echo "Missing BRIDGE_VERLTOOL_ENV python: $BRIDGE_VERLTOOL_ENV/bin/python" >&2
  exit 1
fi

python_bin="$BRIDGE_VERLTOOL_ENV/bin/python"
index_file="${INDEX_FILE_PATH:-$DATA_ROOT/search_r1/retriever_index/e5_Flat.index}"
corpus_file="${CORPUS_FILE_PATH:-$DATA_ROOT/search_r1/retriever_index/wiki-18.jsonl}"
retriever_model_input="${RETRIEVER_MODEL:-intfloat/e5-base-v2}"
retriever_port="${RETRIEVER_PORT:-8002}"
internal_topk="${INTERNAL_TOPK:-10}"
q_temperature="${Q_TEMPERATURE:-0.4}"

test -f "$index_file"
test -f "$corpus_file"

"$python_bin" - <<'PY'
import datasets, faiss, peft, torch, transformers

print("datasets", datasets.__version__)
print("faiss", getattr(faiss, "__version__", "unknown"), "gpus", faiss.get_num_gpus())
print("peft", peft.__version__)
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.device_count())
print("transformers", transformers.__version__)
if faiss.get_num_gpus() < 1:
    raise SystemExit("faiss.get_num_gpus() < 1")
PY

retriever_model_record="$LOG_ROOT/bridge_search_r1/retriever_probe_model_path.${JOB_ID:-manual}.txt"
RETRIEVER_MODEL_ID="$retriever_model_input" "$python_bin" - <<'PY' > "$retriever_model_record"
import os
from huggingface_hub import snapshot_download

repo_id = os.environ["RETRIEVER_MODEL_ID"]
revision = os.environ.get("RETRIEVER_MODEL_REVISION") or None
cache_dir = os.environ.get("HF_HUB_CACHE")
path = repo_id if os.path.isdir(repo_id) else snapshot_download(repo_id=repo_id, revision=revision, cache_dir=cache_dir)
print(path)
PY
retriever_model="$(tail -n 1 "$retriever_model_record")"
test -d "$retriever_model"

response_file="$LOG_ROOT/bridge_search_r1/retriever_probe_response.${JOB_ID:-manual}.json"
server_log="$LOG_ROOT/bridge_search_r1/retriever_probe_server.${JOB_ID:-manual}.log"
server_pid=""

cleanup() {
  set +e
  if [[ -n "${server_pid:-}" ]]; then
    kill "$server_pid" 2>/dev/null || true
    sleep 2
    kill -9 "$server_pid" 2>/dev/null || true
  fi
}
trap cleanup EXIT

"$python_bin" -m verl_tool.bilevel_rag.retrieval.server \
  --index_path "$index_file" \
  --corpus_path "$corpus_file" \
  --retriever_model "$retriever_model" \
  --topk "$internal_topk" \
  --q_temperature "$q_temperature" \
  --faiss_gpu \
  --host 127.0.0.1 \
  --port "$retriever_port" \
  > "$server_log" 2>&1 &
server_pid=$!

for _ in $(seq 1 180); do
  if curl -fsS --max-time 10 "http://127.0.0.1:${retriever_port}/health" >/dev/null 2>&1; then
    break
  fi
  if ! kill -0 "$server_pid" 2>/dev/null; then
    echo "Retriever server exited before health check passed." >&2
    tail -n 200 "$server_log" >&2 || true
    exit 1
  fi
  sleep 10
done

curl -fsS --max-time 30 "http://127.0.0.1:${retriever_port}/health"
curl -fsS --max-time 120 -X POST "http://127.0.0.1:${retriever_port}/retrieve" \
  -H 'Content-Type: application/json' \
  -d '{"queries":["Who wrote the novel 1984?"],"topk":3,"return_scores":true}' \
  > "$response_file"

"$python_bin" - "$response_file" <<'PY'
import json
import sys
from pathlib import Path

payload = json.loads(Path(sys.argv[1]).read_text())
rows = payload.get("result") or []
if len(rows) != 1 or len(rows[0]) < 1:
    raise SystemExit(f"unexpected retrieval payload: {payload}")
first = rows[0][0]
print("retriever_probe_ok")
print("first_doc_id", first.get("doc_id"))
print("first_score", first.get("score"))
print("first_title", (first.get("document") or {}).get("title"))
PY

nvidia-smi
tail -n 80 "$server_log" || true
echo "bridge retriever probe passed"
