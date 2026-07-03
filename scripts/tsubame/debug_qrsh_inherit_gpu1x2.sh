#!/bin/bash
#$ -cwd
#$ -N qrsh_inherit_dbg
#$ -l gpu_1=2
#$ -l h_rt=0:10:00
#$ -j y
#$ -o /gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/qrsh_inherit_debug.$JOB_ID.log

set -euo pipefail
set -x

export PROJECT_NAME=selective-agentRL
export WORK=/work/1/ua04001
export REPO_ROOT=$WORK/projects/$PROJECT_NAME
export BS_ROOT=/gs/bs/tga-digitaltwin/sasya/$PROJECT_NAME
export LOG_ROOT=$BS_ROOT/logs
export QRSH_BIN="${QRSH_BIN:-/apps/t4/rhel9/uge/latest/bin/lx-amd64/qrsh}"

mkdir -p "$LOG_ROOT/search_r1_baseline"
cd "$REPO_ROOT"

echo "JOB_ID=${JOB_ID:-}"
echo "HOST=$(hostname)"
echo "PATH=$PATH"
echo "SGE_QMASTER_PORT=${SGE_QMASTER_PORT:-}"
echo "PE_HOSTFILE=${PE_HOSTFILE:-}"
test -n "${PE_HOSTFILE:-}" && cat "$PE_HOSTFILE"
nvidia-smi -L || true

mapfile -t hosts < <(awk '{print $1}' "$PE_HOSTFILE" | awk '!seen[$0]++')
current_short="$(hostname -s)"
target_host=""
for host in "${hosts[@]}"; do
  if [[ "${host%%.*}" != "$current_short" ]]; then
    target_host="$host"
    break
  fi
done

if [[ -z "$target_host" ]]; then
  echo "No remote host found in PE_HOSTFILE" >&2
  exit 1
fi

remote_cmd='echo REMOTE_START; hostname; echo SGE_PE_TASK_ID=${SGE_PE_TASK_ID:-}; echo SGE_PE_TASK_CONTAINER_ID=${SGE_PE_TASK_CONTAINER_ID:-}; nvidia-smi -L || true; sleep 5; echo REMOTE_DONE'

for mode in base nostdin nostdin_noshell; do
  log="$LOG_ROOT/search_r1_baseline/qrsh_debug.${JOB_ID:-manual}.${mode}.log"
  case "$mode" in
    base)
      timeout 60 "$QRSH_BIN" -inherit -verbose -V -v PWD="$REPO_ROOT" \
        "$target_host" /bin/bash -lc "$remote_cmd" > "$log" 2>&1 || true
      ;;
    nostdin)
      timeout 60 "$QRSH_BIN" -inherit -verbose -nostdin -V -v PWD="$REPO_ROOT" \
        "$target_host" /bin/bash -lc "$remote_cmd" > "$log" 2>&1 || true
      ;;
    nostdin_noshell)
      timeout 60 "$QRSH_BIN" -inherit -verbose -nostdin -noshell -V -v PWD="$REPO_ROOT" \
        "$target_host" /bin/bash -lc "$remote_cmd" > "$log" 2>&1 || true
      ;;
  esac
  echo "===== $mode ====="
  cat "$log"
done
