#!/bin/bash
#$ -cwd
#$ -N sr1_extret_p
#$ -l gpu_1=1
#$ -l h_rt=1:00:00
#$ -j y
#$ -o /gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/search_r1_external_retriever_probe_gpu1.$JOB_ID.log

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
export SERVICE_TAG="${SERVICE_TAG:?SERVICE_TAG is required}"
export SERVICE_DIR="${SERVICE_DIR:-$BS_ROOT/tmp/search_r1_external_retriever}"

mkdir -p "$LOG_ROOT/search_r1_retriever_service"
cd "$REPO_ROOT"

ready_env="$SERVICE_DIR/${SERVICE_TAG}.ready.env"
failed_env="$SERVICE_DIR/${SERVICE_TAG}.failed.env"

echo "JOB_ID=${JOB_ID:-manual}"
echo "SERVICE_TAG=$SERVICE_TAG"
hostname
hostname -f || true
date
nvidia-smi -L || true

for _ in $(seq 1 180); do
  if [[ -f "$ready_env" ]]; then
    break
  fi
  if [[ -f "$failed_env" ]]; then
    echo "Retriever service reported failure:" >&2
    cat "$failed_env" >&2
    exit 1
  fi
  sleep 10
done

if [[ ! -f "$ready_env" ]]; then
  echo "Timed out waiting for $ready_env" >&2
  exit 1
fi

retriever_url="$(awk -F= '$1 == "RETRIEVER_URL" {print $2}' "$ready_env" | tail -n 1)"
if [[ -z "$retriever_url" ]]; then
  echo "RETRIEVER_URL not found in $ready_env" >&2
  cat "$ready_env" >&2
  exit 1
fi

echo "Loaded ready env:"
cat "$ready_env"

probe_json="$LOG_ROOT/search_r1_retriever_service/external_probe_gpu1.${SERVICE_TAG}.${JOB_ID:-manual}.json"
curl -fsS --max-time 30 -X POST "$retriever_url" \
  -H 'Content-Type: application/json' \
  -d '{"queries":["Who wrote the novel 1984?"],"topk":3,"return_scores":true}' \
  -o "$probe_json"

python - "$probe_json" <<'PY'
import json
import sys

with open(sys.argv[1], "r", encoding="utf-8") as f:
    data = json.load(f)
print(json.dumps(data, ensure_ascii=False)[:2000])
PY

echo "External retriever probe passed: $probe_json"
