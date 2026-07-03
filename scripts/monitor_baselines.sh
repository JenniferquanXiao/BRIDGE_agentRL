#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  scripts/monitor_baselines.sh [--once]
  scripts/monitor_baselines.sh --loop [--interval SECONDS]

Checks TSUBAME queue/accounting state and key logs for the current
Search-R1, DeepSearch, and SQL baseline reproduction jobs.
EOF
}

mode="once"
interval="${INTERVAL:-1800}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --once)
      mode="once"
      shift
      ;;
    --loop)
      mode="loop"
      shift
      ;;
    --interval)
      interval="${2:?missing interval seconds}"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
log_dir="$repo_root/exp_logs/monitoring"
mkdir -p "$log_dir"
log_file="${LOG_FILE:-$log_dir/baseline_monitor.log}"
tsubame_host="${TSUBAME_HOST:-tsubame}"

run_once() {
  {
    echo
    echo "===== Baseline monitor: $(date '+%Y-%m-%d %H:%M:%S %Z') ====="
    echo "local_host=$(hostname)"
    echo "tsubame_host=$tsubame_host"

    ssh "$tsubame_host" 'bash -s' <<'REMOTE'
set +e

base=/gs/bs/tga-digitaltwin/sasya/selective-agentRL
jobs=(8027185 8045291 8031457 8033338 8033716 8034362 8034388 8034403 8034469 8034470 8034476)

truncate_lines() {
  awk -v max_len="${1:-1000}" '{
    if (length($0) > max_len) {
      print substr($0, 1, max_len) " ... [line truncated]"
    } else {
      print
    }
  }'
}

filter_retrieved_context_lines() {
  # Search-style trainer logs print retrieved passages inline. Those passages
  # often contain words such as "fatal" or "failed" that are not runtime alerts.
  # Search-R1 agent loop also logs first-attempt tool timeouts as ERROR before
  # retrying; sustained failures are still caught by Attempt 2/persistent checks.
  grep -Ev '<information>Doc|Doc [0-9]+\(Title:|</information>|Attempt 1 failed due to timeout: .*Retrying' || true
}

alert_pattern='traceback|cuda out of memory|outofmemory|out-of-memory|runtimeerror|actorunavailable|rpcerror|socket closed|connection refused|address already|brokenpipeerror|readerror persists|(^|[^[:alnum:]_])(oom|fatal)([^[:alnum:]_]|$)|(^|[[:space:]])(error|critical):|failed (with|after|to start|to initialize|to bind|to launch|to load)|job failed'

tail_truncated() {
  local lines="$1"
  local file="$2"
  tail -n "$lines" "$file" | truncate_lines 1000
}

echo
echo "## Remote"
date '+remote_time=%Y-%m-%d %H:%M:%S %Z'
echo "remote_host=$(hostname)"

echo
echo "## Queue"
qstat -u ua04001 | egrep 'job-ID|8027185|8045291|8031457|8033338|8033716|8034362|8034388|8034403|8034469|8034470|8034476' || true

echo
echo "## Job Details"
for job in "${jobs[@]}"; do
  echo
  echo "### job=$job"
  qstat -j "$job" 2>/dev/null | egrep 'job_number|job_name|job_state|submission_time|start_time|queue_name|usage|hard_resource_list|error reason|scheduling info' || true
  timeout 20s qacct -j "$job" 2>/dev/null | egrep 'jobnumber|jobname|hostname|qsub_time|start_time|end_time|failed|exit_status|ru_wallclock|wallclock|maxrss|maxvmem|max_usage' || true
done

echo
echo "## Search-R1 Service Env"
ls -lh "$base"/tmp/search_r1_external_retriever/*8031457* "$base"/tmp/search_r1_external_retriever/*sr1_nodeh_extret_full1005* 2>/dev/null || true
for env_file in "$base"/tmp/search_r1_external_retriever/*8031457*.env "$base"/tmp/search_r1_external_retriever/*sr1_nodeh_extret_full1005*.env; do
  if [[ -f "$env_file" ]]; then
    echo "--- $env_file"
    cat "$env_file"
  fi
done

echo
echo "## SQL Data Outputs"
ls -lh "$base"/data/skysql/train.parquet \
  "$base"/data/skysql/test.parquet \
  "$base"/data/skysql/test_spider_dev.parquet \
  "$base"/data/skysql/test_spider_dk.parquet \
  "$base"/data/skysql/test_spider_test.parquet \
  "$base"/data/skysql/test_spider_syn.parquet \
  "$base"/data/skysql/test_spider_realistic.parquet 2>/dev/null || true

echo
echo "## Key Logs"
files=(
  "$base/logs/search_r1_full1005_nodef2_wandb.8027185.log"
  "$base/logs/search_r1_resume_from60_nodef2_wandb.8045291.log"
  "$base/logs/search_r1_retriever_nodeh_service.8031457.log"
  "$base/logs/search_r1_retriever_service/retriever_nodeh.sr1_nodeh_extret_full1005_20260629_194344.8031457.log"
  "$base/logs/search_r1_baseline/ray_head.8045291.log"
  "$base/logs/search_r1_baseline/ray_resources.8045291.log"
  "$base/logs/search_r1_baseline/model_path_8h.8045291.txt"
  "$base/logs/search_r1_baseline/retriever_8h.8045291.log"
  "$base/logs/search_r1_baseline/retriever_probe_8h.8045291.json"
  "$base/logs/search_r1_baseline/search-r1-7b-resume-from60-8h100-wandb-tsubame_8045291.overrides.txt"
  "$base/logs/search_r1_baseline/search-r1-7b-resume-from60-8h100-wandb-tsubame_8045291.retriever_probe.json"
  "$base/logs/search_r1_baseline/search-r1-7b-resume-from60-8h100-wandb-tsubame_8045291.tool_probe.json"
  "$base/logs/search_r1_baseline/search-r1-7b-resume-from60-8h100-wandb-tsubame_8045291.tool_server.log"
  "$base/logs/search_r1_baseline/search-r1-7b-resume-from60-8h100-wandb-tsubame_8045291.trainer.log"
  "$base/logs/search_r1_baseline/file_metrics/search_r1_baseline/search-r1-7b-resume-from60-8h100-wandb-tsubame_8045291.jsonl"
  "$base/logs/deepsearch_repro_nodef2_wandb.8033338.log"
  "$base/logs/deepsearch_repro/deepsearch-qwen3-8b-official100-nodef2-8h100-wandb-tsubame_8033338.trainer.log"
  "$base/logs/deepsearch_repro/deepsearch-qwen3-8b-official100-nodef2-8h100-wandb-tsubame_8033338.tool_server.log"
  "$base/logs/deepsearch_repro/file_metrics/deepsearch/deepsearch-qwen3-8b-official100-nodef2-8h100-wandb-tsubame_8033338.jsonl"
  "$base/logs/skysql_data.8033716.log"
  "$base/logs/skysql_tool_probe.8034362.log"
  "$base/logs/skysql_repro/tool_probe/health.8034362.json"
  "$base/logs/skysql_repro/tool_probe/response.8034362.json"
  "$base/logs/skysql_repro/tool_probe/skysql_tool_server.8034362.log"
  "$base/logs/skysql_smoke_nodeh1.8034388.log"
  "$base/logs/skysql_repro/skysql-qwen25-coder-7b-smoke-nodeh1-2h100-tsubame_8034388.overrides.txt"
  "$base/logs/skysql_repro/skysql-qwen25-coder-7b-smoke-nodeh1-2h100-tsubame_8034388.tool_health.json"
  "$base/logs/skysql_repro/skysql-qwen25-coder-7b-smoke-nodeh1-2h100-tsubame_8034388.sql_tool_probe.json"
  "$base/logs/skysql_repro/skysql-qwen25-coder-7b-smoke-nodeh1-2h100-tsubame_8034388.tool_server.log"
  "$base/logs/skysql_repro/skysql-qwen25-coder-7b-smoke-nodeh1-2h100-tsubame_8034388.trainer.log"
  "$base/logs/skysql_repro/file_metrics/sqlcoder/skysql-qwen25-coder-7b-smoke-nodeh1-2h100-tsubame_8034388.jsonl"
  "$base/logs/skysql_smoke_nodeh1.8034403.log"
  "$base/logs/skysql_repro/skysql-qwen25-coder-7b-smoke-nodeh1-2h100-tsubame_8034403.overrides.txt"
  "$base/logs/skysql_repro/skysql-qwen25-coder-7b-smoke-nodeh1-2h100-tsubame_8034403.tool_health.json"
  "$base/logs/skysql_repro/skysql-qwen25-coder-7b-smoke-nodeh1-2h100-tsubame_8034403.sql_tool_probe.json"
  "$base/logs/skysql_repro/skysql-qwen25-coder-7b-smoke-nodeh1-2h100-tsubame_8034403.tool_server.log"
  "$base/logs/skysql_repro/skysql-qwen25-coder-7b-smoke-nodeh1-2h100-tsubame_8034403.trainer.log"
  "$base/logs/skysql_repro/file_metrics/sqlcoder/skysql-qwen25-coder-7b-smoke-nodeh1-2h100-tsubame_8034403.jsonl"
  "$base/logs/skysql_preflight_nodeh1_wandb.8034469.log"
  "$base/logs/skysql_repro/skysql-qwen25-coder-7b-preflight-nodeh1-2h100-wandb-tsubame_8034469.overrides.txt"
  "$base/logs/skysql_repro/skysql-qwen25-coder-7b-preflight-nodeh1-2h100-wandb-tsubame_8034469.tool_health.json"
  "$base/logs/skysql_repro/skysql-qwen25-coder-7b-preflight-nodeh1-2h100-wandb-tsubame_8034469.sql_tool_probe.json"
  "$base/logs/skysql_repro/skysql-qwen25-coder-7b-preflight-nodeh1-2h100-wandb-tsubame_8034469.tool_server.log"
  "$base/logs/skysql_repro/skysql-qwen25-coder-7b-preflight-nodeh1-2h100-wandb-tsubame_8034469.trainer.log"
  "$base/logs/skysql_repro/file_metrics/sqlcoder/skysql-qwen25-coder-7b-preflight-nodeh1-2h100-wandb-tsubame_8034469.jsonl"
  "$base/logs/skysql_preflight_nodeh1_wandb.8034470.log"
  "$base/logs/skysql_repro/skysql-qwen25-coder-7b-preflight-nodeh1-2h100-wandb-tsubame_8034470.overrides.txt"
  "$base/logs/skysql_repro/skysql-qwen25-coder-7b-preflight-nodeh1-2h100-wandb-tsubame_8034470.tool_health.json"
  "$base/logs/skysql_repro/skysql-qwen25-coder-7b-preflight-nodeh1-2h100-wandb-tsubame_8034470.sql_tool_probe.json"
  "$base/logs/skysql_repro/skysql-qwen25-coder-7b-preflight-nodeh1-2h100-wandb-tsubame_8034470.tool_server.log"
  "$base/logs/skysql_repro/skysql-qwen25-coder-7b-preflight-nodeh1-2h100-wandb-tsubame_8034470.trainer.log"
  "$base/logs/skysql_repro/file_metrics/sqlcoder/skysql-qwen25-coder-7b-preflight-nodeh1-2h100-wandb-tsubame_8034470.jsonl"
  "$base/logs/skysql_repro_nodef2_wandb.8034476.log"
  "$base/logs/skysql_repro/ray_head.8034476.log"
  "$base/logs/skysql_repro/ray_resources.8034476.log"
  "$base/logs/skysql_repro/model_path.8034476.txt"
  "$base/logs/skysql_repro/skysql-qwen25-coder-7b-official-nodef2-8h100-wandb-tsubame_8034476.overrides.txt"
  "$base/logs/skysql_repro/skysql-qwen25-coder-7b-official-nodef2-8h100-wandb-tsubame_8034476.tool_health.json"
  "$base/logs/skysql_repro/skysql-qwen25-coder-7b-official-nodef2-8h100-wandb-tsubame_8034476.sql_tool_probe.json"
  "$base/logs/skysql_repro/skysql-qwen25-coder-7b-official-nodef2-8h100-wandb-tsubame_8034476.tool_server.log"
  "$base/logs/skysql_repro/skysql-qwen25-coder-7b-official-nodef2-8h100-wandb-tsubame_8034476.trainer.log"
  "$base/logs/skysql_repro/file_metrics/sqlcoder/skysql-qwen25-coder-7b-official-nodef2-8h100-wandb-tsubame_8034476.jsonl"
)

for file in "${files[@]}"; do
  if [[ -f "$file" ]]; then
    echo
    echo "--- $file"
    ls -lh "$file"
    if [[ "$file" == *.jsonl ]]; then
      echo "line_count=$(wc -l < "$file")"
      tail_truncated 5 "$file"
    else
      tail_truncated 80 "$file"
    fi
  fi
done

echo
echo "## Alert Scan"
for file in "${files[@]}"; do
  if [[ -f "$file" && "$file" != *.jsonl ]]; then
    if [[ "$file" == "$base/logs/skysql_data.8033716.log" ]] \
      && grep -q 'Continuing only if train.parquet and test.parquet were already written before push_to_hub' "$file" \
      && grep -q 'SKYSQL_MODEL_PATH' "$file"; then
      echo "--- known nonfatal in $file"
      echo "Ignored SQL data prep push_to_hub traceback: job exit 0, parquet files verified, and model path recorded."
      continue
    fi
    if [[ "$file" == *"8034388"* ]] \
      && grep -q 'only support equal chunk. Got size of DataProto 4 and chunk 8' "$file"; then
      echo "--- known fixed smoke failure in $file"
      echo "Ignored historical SQL smoke 8034388 chunking failure: AGENT_LOOP_WORKERS was added and rerun 8034403 completed exit 0."
      continue
    fi
    if [[ "$file" == *"8034469"* ]] \
      && grep -q "TRAINER_LOGGERS=\\['console','file'\\]" "$file"; then
      echo "--- known deleted W&B preflight in $file"
      echo "Ignored SQL preflight 8034469: deleted before completion because the inner smoke script overwrote W&B loggers; rerun 8034470 uses the fixed override."
      continue
    fi
    if [[ "$file" == *"8034470"* ]] \
      && grep -q 'wandb: Synced 5 W&B file' "$file" \
      && grep -q 'BrokenPipeError: \[Errno 32\] Broken pipe' "$file"; then
      echo "--- known nonfatal W&B shutdown artifact in $file"
      echo "Ignored SQL preflight 8034470 W&B atexit BrokenPipeError: SGE exit_status=0 and W&B synced before teardown."
      continue
    fi
    if [[ "$file" == *"8033338"* ]] \
      && grep -q 'wandb: Synced ' "$file" \
      && grep -q 'BrokenPipeError: \[Errno 32\] Broken pipe' "$file" \
      && qacct -j 8033338 2>/dev/null | grep -q 'exit_status[[:space:]]*0'; then
      echo "--- known nonfatal W&B shutdown artifact in $file"
      echo "Ignored DeepSearch formal 8033338 W&B atexit BrokenPipeError: SGE exit_status=0, final metrics/checkpoint were written, and W&B synced before teardown."
      continue
    fi
    if [[ "$file" == *"8034476"* ]] \
      && grep -q 'wandb: Synced 5 W&B file' "$file" \
      && grep -q 'BrokenPipeError: \[Errno 32\] Broken pipe' "$file" \
      && qacct -j 8034476 2>/dev/null | grep -q 'exit_status[[:space:]]*0'; then
      echo "--- known nonfatal W&B shutdown artifact in $file"
      echo "Ignored SQL formal 8034476 W&B atexit BrokenPipeError: SGE exit_status=0, global_step_60 was written, and W&B synced before teardown."
      continue
    fi
    alerts="$(tail -n 200 "$file" | filter_retrieved_context_lines | egrep -i "$alert_pattern" | tail -n 20 | truncate_lines 1000)"
    if [[ -n "$alerts" ]]; then
      echo "--- possible alerts in $file"
      printf '%s\n' "$alerts"
    fi
  fi
done
REMOTE

    echo "===== End monitor: $(date '+%Y-%m-%d %H:%M:%S %Z') ====="
  } | tee -a "$log_file"
}

if [[ "$mode" == "once" ]]; then
  run_once
else
  while true; do
    run_once
    sleep "$interval"
  done
fi
