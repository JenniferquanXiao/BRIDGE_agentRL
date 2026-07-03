#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  scripts/monitor_bridge_formal.sh [--once]
  scripts/monitor_bridge_formal.sh --loop [--interval SECONDS]

Checks TSUBAME queue/accounting state and key logs for the BRIDGE/Search-R1
formal 200-step job. Defaults target job 8059932. Use --job-log when
monitoring wrappers whose SGE stdout path is not the formal default.
EOF
}

mode="once"
interval="${INTERVAL:-1800}"
job_id="${BRIDGE_JOB_ID:-8059932}"
run_name="${BRIDGE_RUN_NAME:-bridge-search-r1-7b-formal200-nodef2-wandb-tsubame_${job_id}}"
job_log="${BRIDGE_JOB_LOG:-}"
tsubame_host="${TSUBAME_HOST:-tsubame}"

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
    --job-id)
      job_id="${2:?missing job id}"
      run_name="${BRIDGE_RUN_NAME:-bridge-search-r1-7b-formal200-nodef2-wandb-tsubame_${job_id}}"
      shift 2
      ;;
    --run-name)
      run_name="${2:?missing run name}"
      shift 2
      ;;
    --job-log)
      job_log="${2:?missing job log path}"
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
log_file="${LOG_FILE:-$log_dir/bridge_formal_monitor.log}"

run_once() {
  {
    echo
    echo "===== BRIDGE formal monitor: $(date '+%Y-%m-%d %H:%M:%S %Z') ====="
    echo "local_host=$(hostname)"
    echo "tsubame_host=$tsubame_host"
    echo "job_id=$job_id"
    echo "run_name=$run_name"
    echo "job_log=${job_log:-default}"

    remote_payload="$(mktemp)"
    cat > "$remote_payload" <<'REMOTE'
set +e

job_id="$1"
run_name="$2"
job_log="$3"
base=/gs/bs/tga-digitaltwin/sasya/selective-agentRL
if [[ -n "$job_log" ]]; then
  formal_log="$job_log"
else
  formal_log="$base/logs/bridge_search_r1_formal200_nodef2_wandb.${job_id}.log"
fi
checkpoint_root="$base/checkpoints/bridge_search_r1/$run_name"
audit_root="$base/logs/bridge_search_r1/trajectory_dumps/$run_name/retrieval_audit"
validation_root="$base/logs/bridge_search_r1/trajectory_dumps/$run_name/validation"

truncate_lines() {
  awk -v max_len="${1:-1200}" '{
    if (length($0) > max_len) {
      print substr($0, 1, max_len) " ... [line truncated]"
    } else {
      print
    }
  }'
}

echo
echo "## Remote"
date '+remote_time=%Y-%m-%d %H:%M:%S %Z'
echo "remote_host=$(hostname)"

echo
echo "## Queue"
qstat -u ua04001 | egrep "job-ID|${job_id}|bridge" || true

echo
echo "## Job Detail"
qstat -j "$job_id" 2>/dev/null | egrep 'job_number|job_name|job_state|submission_time|start_time|queue_name|usage|hard_resource_list|error reason|scheduling info' || true
timeout 20s qacct -j "$job_id" 2>/dev/null | egrep 'jobnumber|jobname|hostname|qsub_time|start_time|end_time|failed|exit_status|ru_wallclock|wallclock|maxrss|maxvmem|max_usage' || true

echo
echo "## Formal Log"
if [[ -f "$formal_log" ]]; then
  ls -lh "$formal_log"
  stat -c 'mtime=%y size=%s' "$formal_log"
  echo
  echo "### Key Markers"
  grep -E -n 'READY|faiss|health|retrieve|get_observation|wandb|Training Progress|global_step|validation|Wrote bilevel|step:|Traceback|RuntimeError|OutOfMemory|No available memory|CUDA out|Killed|BrokenPipeError' "$formal_log" | tail -120 | truncate_lines 1400 || true
  echo
  echo "### Tail"
  tail -120 "$formal_log" | truncate_lines 1400
else
  echo "formal_log_missing=$formal_log"
fi

echo
echo "## Checkpoint"
if [[ -d "$checkpoint_root" ]]; then
  ls -lah "$checkpoint_root" | tail -30
  if [[ -f "$checkpoint_root/latest_checkpointed_iteration.txt" ]]; then
    latest_step="$(tr -d '[:space:]' < "$checkpoint_root/latest_checkpointed_iteration.txt")"
    echo "latest_checkpointed_iteration=$latest_step"
    if [[ -d "$checkpoint_root/global_step_${latest_step}" ]]; then
      echo "global_step_${latest_step}_files=$(find "$checkpoint_root/global_step_${latest_step}" -maxdepth 2 -type f | wc -l)"
      find "$checkpoint_root/global_step_${latest_step}" -maxdepth 2 -type f | sed -n '1,60p'
    fi
  else
    echo "latest_checkpointed_iteration=missing"
  fi
else
  echo "checkpoint_root_missing=$checkpoint_root"
fi

echo
echo "## Retrieval Audit"
if [[ -d "$audit_root" ]]; then
  find "$audit_root" -maxdepth 1 -type f -name 'global_step_*.jsonl' -printf '%TY-%Tm-%Td %TH:%TM %s %p\n' | sort | tail -20
else
  echo "audit_root_missing=$audit_root"
fi

echo
echo "## Validation Dumps"
if [[ -d "$validation_root" ]]; then
  find "$validation_root" -maxdepth 1 -type f -printf '%TY-%Tm-%Td %TH:%TM %s %p\n' | sort | tail -20
else
  echo "validation_root_missing=$validation_root"
fi
REMOTE
    if [[ "$tsubame_host" == "local" || "$tsubame_host" == "localhost" || "$(hostname -s)" =~ ^login[0-9]+$ ]]; then
      bash "$remote_payload" "$job_id" "$run_name" "$job_log"
    else
      ssh "$tsubame_host" 'bash -s' -- "$job_id" "$run_name" "$job_log" < "$remote_payload"
    fi
    rm -f "$remote_payload"
    echo "===== End BRIDGE formal monitor: $(date '+%Y-%m-%d %H:%M:%S %Z') ====="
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
