#!/usr/bin/env bash
set -euo pipefail

# Baseline: start from the README-selected Search-R1 RL checkpoint and train eta
# with RAG only for 20 additional steps while theta stays frozen.

search_r1_checkpoint=${SEARCH_R1_CHECKPOINT:-/ephemeral/verl-tool/bilevel-rag/best-checkpoints/search-r1-reproduction-step250-timeout120/theta_global_step_250}
search_r1_step=${SEARCH_R1_STEP:-250}
rag_steps=${RAG_STEPS:-20}
total_training_steps=${TOTAL_TRAINING_STEPS:-$((search_r1_step + rag_steps))}
run_stamp=${RUN_STAMP:-$(date +%Y%m%d_%H%M%S)}
baseline_name=${BASELINE_NAME:-rl-before-rag-step${search_r1_step}-rag${rag_steps}-${run_stamp}}
baseline_root=${BILEVEL_BASELINE_ROOT:-/ephemeral/verl-tool/bilevel-rag/baselines/${baseline_name}}
log_root=${LOG_ROOT:-/ephemeral/quan/logs}
mkdir -p "${baseline_root}" "${log_root}"

experiment_name=${EXPERIMENT_NAME:-${baseline_name}}
runtime_root=${BILEVEL_RUNTIME_ROOT:-${baseline_root}/rag${rag_steps}}
default_local_dir=${DEFAULT_LOCAL_DIR:-/ephemeral/quan/checkpoints/bilevel_rag/${experiment_name}}
log_path=${LOG_PATH:-${log_root}/${experiment_name}.log}
trainer_logger=${TRAINER_LOGGER:-["console","wandb"]}
rollout_n=${ROLLOUT_N:-8}
eta_lr=${ETA_LR:-5e-5}

if [[ ! -d "${search_r1_checkpoint}" ]]; then
  echo "Search-R1 checkpoint not found: ${search_r1_checkpoint}" >&2
  exit 1
fi

printf 'Starting RL-before-RAG baseline from %s; RAG-only eta updates: %s steps; ETA_LR=%s; ROLLOUT_N=%s; target global step %s\n' \
  "${search_r1_checkpoint}" "${rag_steps}" "${eta_lr}" "${rollout_n}" "${total_training_steps}"

env \
  EXPERIMENT_NAME="${experiment_name}" \
  DEFAULT_LOCAL_DIR="${default_local_dir}" \
  BILEVEL_RUNTIME_ROOT="${runtime_root}" \
  PROJECT_NAME="${PROJECT_NAME:-search_r1_rl_before_rag}" \
  TOTAL_TRAINING_STEPS="${total_training_steps}" \
  SAVE_FREQ="${SAVE_FREQ:-20}" \
  TEST_FREQ="${TEST_FREQ:-20}" \
  ADAPTER_SAVE_FREQ="${ADAPTER_SAVE_FREQ:-20}" \
  ETA_LR="${eta_lr}" \
  ETA_RL_WEIGHT=0.0 \
  ETA_UPDATE_STAGE_STEPS='[]' \
  ETA_UPDATE_INTERVALS='[1]' \
  FREEZE_THETA=true \
  DISABLE_ETA_UPDATES=false \
  ALLOW_MISSING_ETA_CHECKPOINT=true \
  RESUME_MODE=resume_path \
  RESUME_FROM_PATH="${search_r1_checkpoint}" \
  VAL_BEFORE_TRAIN="${VAL_BEFORE_TRAIN:-False}" \
  ROLLOUT_N="${rollout_n}" \
  TRAINER_LOGGER="${trainer_logger}" \
  bash verl_tool/bilevel_rag/scripts/train_search_r1_3b_bilevel.sh "$@" \
  > "${log_path}" 2>&1

printf 'RL-before-RAG baseline complete.\nLog: %s\nEta runtime adapter: %s\n' \
  "${log_path}" "${runtime_root}/runtime/eta_latest"
