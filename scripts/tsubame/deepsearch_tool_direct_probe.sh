#!/bin/bash
#$ -cwd
#$ -N ds_tool_direct
#$ -l cpu_4=1
#$ -l h_rt=0:30:00
#$ -j y
#$ -o /gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/deepsearch_tool_direct.$JOB_ID.log

set -euo pipefail

module purge
module load miniconda/24.1.2
eval "$(/apps/t4/rhel9/free/miniconda/24.1.2/bin/conda shell.bash hook)"

export PROJECT_NAME=selective-agentRL
export WORK=/work/1/ua04001
export REPO_ROOT=$WORK/projects/$PROJECT_NAME
export BS_ROOT=/gs/bs/tga-digitaltwin/sasya/$PROJECT_NAME
export LOG_ROOT=$BS_ROOT/logs
export HF_HOME=/gs/bs/tga-digitaltwin/sasya/hf-cache
export HF_HUB_CACHE=$HF_HOME/hub
export HF_DATASETS_CACHE=$HF_HOME/datasets
export TRANSFORMERS_CACHE=$HF_HOME/transformers
export CONDA_ENVS_PATH=$WORK/conda/envs
export PYTHONNOUSERSITE=1
export SERPER_API_KEY="${SERPER_API_KEY:-cache-only-dummy}"
export DEEPSEARCH_TOOL_PRESET="${DEEPSEARCH_TOOL_PRESET:-}"
export DEEPSEARCH_TOOL_TYPE="${DEEPSEARCH_TOOL_TYPE:-google_search}"
export DEEPSEARCH_TOOL_USE_RAY="${DEEPSEARCH_TOOL_USE_RAY:-False}"
export JOB_TMP="${T4TMPDIR:-/tmp}"
export TMPDIR="$JOB_TMP"
export RAY_TMPDIR="$JOB_TMP/ray"
export RAY_ENABLE_UV_RUN_RUNTIME_ENV=0
export VERLTOOL_RAY_HIDEPID_COMPAT=1
export PYTHONPATH="$REPO_ROOT/scripts/ray_hidepid_compat:$REPO_ROOT:${PYTHONPATH:-}"
export DEEPSEARCH_PRESTART_RAY="${DEEPSEARCH_PRESTART_RAY:-0}"
export DEEPSEARCH_RAY_NUM_CPUS="${DEEPSEARCH_RAY_NUM_CPUS:-4}"

mkdir -p "$LOG_ROOT" "$BS_ROOT/tmp/deepsearch_tool_direct" "$RAY_TMPDIR" "$HOME/.verl_cache"

cd "$REPO_ROOT"

case "$DEEPSEARCH_TOOL_PRESET" in
  "")
    ;;
  google_ipython)
    export DEEPSEARCH_TOOL_TYPE="google_search,ipython_code"
    ;;
  google_python)
    export DEEPSEARCH_TOOL_TYPE="google_search,python_code"
    ;;
  *)
    echo "Unknown DEEPSEARCH_TOOL_PRESET=$DEEPSEARCH_TOOL_PRESET" >&2
    exit 2
    ;;
esac

echo "JOB_ID=${JOB_ID:-manual}"
hostname
date
git rev-parse HEAD 2>/dev/null || true
echo "DEEPSEARCH_TOOL_PRESET=$DEEPSEARCH_TOOL_PRESET"
echo "DEEPSEARCH_TOOL_TYPE=$DEEPSEARCH_TOOL_TYPE"
echo "DEEPSEARCH_TOOL_USE_RAY=$DEEPSEARCH_TOOL_USE_RAY"
echo "DEEPSEARCH_PRESTART_RAY=$DEEPSEARCH_PRESTART_RAY"
echo "DEEPSEARCH_RAY_NUM_CPUS=$DEEPSEARCH_RAY_NUM_CPUS"
"$CONDA_ENVS_PATH/verltool/bin/python" --version
"$CONDA_ENVS_PATH/verltool/bin/python" - <<'PY'
import ray, requests, fastapi, uvicorn
print("ray", ray.__version__)
print("requests", requests.__version__)
print("fastapi", fastapi.__version__)
print("uvicorn", uvicorn.__version__)
PY

CACHE_FILE="$HOME/.verl_cache/google_search_basic_cache.jsonl"
if [[ "$DEEPSEARCH_TOOL_TYPE" == *google_search* ]] && [ ! -s "$CACHE_FILE" ]; then
  echo "Missing cache file: $CACHE_FILE" >&2
  exit 2
fi

QUERY="$("$CONDA_ENVS_PATH/verltool/bin/python" - <<'PY'
import json
from pathlib import Path

path = Path.home() / ".verl_cache" / "google_search_basic_cache.jsonl"
if not path.exists():
    print("")
    raise SystemExit
last = None
with path.open("r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if line:
            last = line
print(json.loads(last)["query"] if last else "")
PY
)"
echo "Probe query: $QUERY"

PORT="$("$CONDA_ENVS_PATH/verltool/bin/python" - <<'PY'
import socket
with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
    s.bind(("127.0.0.1", 0))
    print(s.getsockname()[1])
PY
)"
URL="http://127.0.0.1:${PORT}"
TOOL_URL="${URL}/get_observation"
SERVER_LOG="$BS_ROOT/tmp/deepsearch_tool_direct/${JOB_ID:-manual}.server.log"
RAY_STARTED=0

cleanup() {
  if [ -n "${SERVER_PID:-}" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "Stopping direct tool server pid=$SERVER_PID"
    kill -TERM "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
  if [ "${RAY_STARTED:-0}" = "1" ]; then
    echo "Stopping prestarted Ray at ${RAY_ADDRESS:-}"
    # Session-scoped: only kills Ray whose cmdline embeds this job's RAY_TMPDIR.
    pkill -TERM -u "$USER" -f "$RAY_TMPDIR" >/dev/null 2>&1 || true
    sleep 2
    pkill -KILL -u "$USER" -f "$RAY_TMPDIR" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT

if [ "$DEEPSEARCH_PRESTART_RAY" = "1" ]; then
  RAY_PORT="$("$CONDA_ENVS_PATH/verltool/bin/python" - <<'PY'
import socket
with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
    s.bind(("127.0.0.1", 0))
    print(s.getsockname()[1])
PY
)"
  export RAY_ADDRESS="127.0.0.1:${RAY_PORT}"
  echo "Prestarting Ray at $RAY_ADDRESS"
  # No global 'ray stop': it matches every same-user Ray on this (possibly shared) host.
  "$CONDA_ENVS_PATH/verltool/bin/ray" start \
    --head \
    --node-ip-address=127.0.0.1 \
    --port="$RAY_PORT" \
    --num-cpus="$DEEPSEARCH_RAY_NUM_CPUS" \
    --include-dashboard=false \
    --disable-usage-stats \
    --temp-dir="$RAY_TMPDIR"
  RAY_STARTED=1
  "$CONDA_ENVS_PATH/verltool/bin/python" - <<'PY'
import os
import ray

ray.init(address=os.environ["RAY_ADDRESS"], ignore_reinit_error=True)
print("prestarted_ray_resources", ray.cluster_resources())
ray.shutdown()
PY
fi

"$CONDA_ENVS_PATH/verltool/bin/python" -m verl_tool.servers.tool_server \
  --host 127.0.0.1 \
  --port "$PORT" \
  --tool_type "$DEEPSEARCH_TOOL_TYPE" \
  --workers_per_tool 4 \
  --max_concurrent_requests 4 \
  --thread_pool_size 16 \
  --use_ray "$DEEPSEARCH_TOOL_USE_RAY" \
  --log_level info \
  --log_interval 30 \
  > "$SERVER_LOG" 2>&1 &
SERVER_PID=$!

echo "Direct server pid=$SERVER_PID url=$TOOL_URL server_log=$SERVER_LOG"

"$CONDA_ENVS_PATH/verltool/bin/python" - "$URL" "$TOOL_URL" "$QUERY" "$DEEPSEARCH_TOOL_TYPE" "$SERVER_LOG" <<'PY'
import json
import sys
import time

import requests

base_url, tool_url, query, tool_type, server_log = sys.argv[1:6]

deadline = time.time() + 300
last_error = None
while time.time() < deadline:
    try:
        response = requests.get(f"{base_url}/health", timeout=3)
        if response.status_code == 200:
            print("health", response.text)
            break
    except Exception as exc:
        last_error = exc
    time.sleep(2)
else:
    try:
        print(open(server_log, "r", encoding="utf-8", errors="replace").read()[-4000:])
    except Exception:
        pass
    raise SystemExit(f"direct tool server health check timed out: {last_error}")

def post(payload):
    response = requests.post(tool_url, json=payload, timeout=180)
    print("status", response.status_code)
    print(response.text[:4000])
    response.raise_for_status()
    return response.json()

summary = {"tool_type": tool_type}

if "google_search" in tool_type:
    search = post({
        "trajectory_ids": ["deepsearch-direct-probe-search"],
        "actions": [f"<search>{query}</search>"],
        "extra_fields": [{"timeout": 5}],
    })
    obs = search["observations"][0]
    if isinstance(obs, dict):
        obs = obs.get("obs", str(obs))
    assert search["valids"][0] is True, search
    assert "Search failed" not in obs and "API error" not in obs, obs
    assert "Search results for" in obs and ("**Page" in obs or "Title:" in obs), obs
    summary["search_valid"] = search["valids"][0]
    summary["query"] = query

if "ipython_code" in tool_type or "python_code" in tool_type:
    python_probe = post({
        "trajectory_ids": ["deepsearch-direct-probe-python"],
        "actions": ["<python>print(2 + 2)</python>"],
        "extra_fields": [{}],
    })
    py_obs = python_probe["observations"][0]
    if isinstance(py_obs, dict):
        py_obs = py_obs.get("obs", str(py_obs))
    assert python_probe["valids"][0] is True, python_probe
    assert "4" in py_obs, py_obs
    summary["python_valid"] = python_probe["valids"][0]

print(json.dumps(summary, ensure_ascii=False))
PY

tail -n 160 "$SERVER_LOG" || true
date
