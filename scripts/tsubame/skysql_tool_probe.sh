#!/bin/bash
#$ -cwd
#$ -N skysql_tool
#$ -l cpu_4=1
#$ -l h_rt=2:00:00
#$ -j y
#$ -o /gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/skysql_tool_probe.$JOB_ID.log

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
export SKYSQL_ROOT=$DATA_ROOT/skysql
export HF_HOME=/gs/bs/tga-digitaltwin/sasya/hf-cache
export HF_HUB_CACHE=$HF_HOME/hub
export HF_DATASETS_CACHE=$HF_HOME/datasets
export CONDA_ENVS_PATH=$WORK/conda/envs
export CONDA_PKGS_DIRS=$WORK/conda/pkgs
export PIP_CACHE_DIR=$WORK/pip-cache
export JOB_TMP=${T4TMPDIR:-/tmp}
export TMPDIR=$JOB_TMP
export PYTHONNOUSERSITE=1
export SQL_TOOL_USE_RAY="${SQL_TOOL_USE_RAY:-False}"

mkdir -p "$LOG_ROOT/skysql_repro/tool_probe" "$CONDA_ENVS_PATH" "$CONDA_PKGS_DIRS" "$PIP_CACHE_DIR"
cd "$REPO_ROOT"

echo "JOB_ID=${JOB_ID:-manual}"
hostname
date

conda activate "$CONDA_ENVS_PATH/verltool"
python -m pip install -e ".[sql_tool]"

test -f "$SKYSQL_ROOT/train.parquet"
test -f "$SKYSQL_ROOT/test_spider_dev.parquet"

host=127.0.0.1
port=$(shuf -i 31001-31999 -n 1)
tool_url="http://${host}:${port}/get_observation"
server_log_dir="$LOG_ROOT/skysql_repro/tool_probe/server.${JOB_ID:-manual}"
mkdir -p "$server_log_dir"
server_log="$LOG_ROOT/skysql_repro/tool_probe/skysql_tool_server.${JOB_ID:-manual}.log"

server_pid=""
cleanup() {
  set +e
  if [[ -n "${server_pid:-}" ]]; then
    pkill -9 -P "$server_pid" 2>/dev/null || true
    kill -9 "$server_pid" 2>/dev/null || true
  fi
}
trap cleanup EXIT

python -m verl_tool.servers.serve \
  --host "$host" \
  --port "$port" \
  --tool_type sql \
  --workers_per_tool 4 \
  --max_concurrent_requests 16 \
  --use_ray "$SQL_TOOL_USE_RAY" \
  --log_level info \
  --log_directory "$server_log_dir" \
  > "$server_log" 2>&1 &
server_pid=$!

for _ in $(seq 1 120); do
  if curl -fsS --max-time 5 "http://${host}:${port}/health" >/dev/null 2>&1; then
    break
  fi
  sleep 2
done
curl -fsS --max-time 10 "http://${host}:${port}/health" > "$LOG_ROOT/skysql_repro/tool_probe/health.${JOB_ID:-manual}.json"

python - "$tool_url" "$SKYSQL_ROOT/train.parquet" "$LOG_ROOT/skysql_repro/tool_probe/response.${JOB_ID:-manual}.json" <<'PY'
import json
import sys
from pathlib import Path

import pandas as pd
import requests

tool_url = sys.argv[1]
train_path = sys.argv[2]
out_path = Path(sys.argv[3])

df = pd.read_parquet(train_path)
row = df.iloc[0]
extra = dict(row["extra_info"])
gold_sql = extra["gt_sql"]
extra.update({"current_step": 1, "max_turns": 5, "turns_left": 4})

payload = {
    "trajectory_ids": ["skysql-tool-probe-0"],
    "actions": [f"<sql>{gold_sql}</sql>"],
    "extra_fields": [extra],
}
response = requests.post(tool_url, json=payload, timeout=60)
out_path.write_text(response.text, encoding="utf-8")
response.raise_for_status()
data = response.json()
assert data["valids"][0] is True, data
obs = data["observations"][0]
obs_text = obs.get("obs", "") if isinstance(obs, dict) else str(obs)
assert "<observation>" in obs_text, data
assert "parsed_sql" in obs, data
print(json.dumps({
    "tool_url": tool_url,
    "db_path": extra["db_path"],
    "db_id": extra["db_id"],
    "valid": data["valids"][0],
    "done": data["dones"][0],
    "obs_prefix": obs_text[:500],
}, ensure_ascii=False, indent=2))
PY

tail -120 "$server_log" || true
find "$server_log_dir" -maxdepth 1 -type f -print -exec tail -n 80 {} \; || true
date
