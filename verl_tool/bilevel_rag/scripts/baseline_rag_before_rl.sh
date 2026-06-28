#!/usr/bin/env bash
set -euo pipefail

# Baseline: train eta with RAG only for 20 steps, then train theta with RL for 250 steps
# using the learned eta adapter as a fixed retriever.

run_stamp=${RUN_STAMP:-$(date +%Y%m%d_%H%M%S)}
baseline_name=${BASELINE_NAME:-rag-before-rl-rag20-rl250-${run_stamp}}
baseline_root=${BILEVEL_BASELINE_ROOT:-/ephemeral/verl-tool/bilevel-rag/baselines/${baseline_name}}
log_root=${LOG_ROOT:-/ephemeral/quan/logs}
mkdir -p "${baseline_root}" "${log_root}"

rag_steps=${RAG_STEPS:-20}
rl_steps=${RL_STEPS:-250}
rag_port=${RAG_RETRIEVER_PORT:-${RETRIEVER_PORT:-8000}}
rl_port=${RL_RETRIEVER_PORT:-${RETRIEVER_PORT:-8000}}
trainer_logger=${TRAINER_LOGGER:-["console","wandb"]}
rollout_n=${ROLLOUT_N:-8}
eta_lr=${ETA_LR:-5e-5}

phase1_name=${PHASE1_EXPERIMENT_NAME:-${baseline_name}-phase1-rag${rag_steps}}
phase1_runtime=${PHASE1_RUNTIME_ROOT:-${baseline_root}/phase1_rag${rag_steps}}
phase1_ckpt=${PHASE1_DEFAULT_LOCAL_DIR:-/ephemeral/quan/checkpoints/bilevel_rag/${phase1_name}}
phase1_log=${PHASE1_LOG:-${log_root}/${phase1_name}.log}

printf 'Starting RAG-before-RL phase 1: RAG-only eta updates (%s steps, ETA_LR=%s, ROLLOUT_N=%s)\n' \
  "${rag_steps}" "${eta_lr}" "${rollout_n}"
env \
  EXPERIMENT_NAME="${phase1_name}" \
  DEFAULT_LOCAL_DIR="${phase1_ckpt}" \
  BILEVEL_RUNTIME_ROOT="${phase1_runtime}" \
  PROJECT_NAME="${PROJECT_NAME:-search_r1_rag_before_rl}" \
  TOTAL_TRAINING_STEPS="${rag_steps}" \
  SAVE_FREQ="${RAG_SAVE_FREQ:-${rag_steps}}" \
  TEST_FREQ="${RAG_TEST_FREQ:-${rag_steps}}" \
  ADAPTER_SAVE_FREQ="${RAG_ADAPTER_SAVE_FREQ:-${rag_steps}}" \
  ETA_LR="${eta_lr}" \
  ETA_RL_WEIGHT=0.0 \
  ETA_UPDATE_STAGE_STEPS='[]' \
  ETA_UPDATE_INTERVALS='[1]' \
  FREEZE_THETA=true \
  DISABLE_ETA_UPDATES=false \
  ALLOW_MISSING_ETA_CHECKPOINT=false \
  RESUME_MODE=disable \
  RESUME_FROM_PATH=null \
  VAL_BEFORE_TRAIN="${RAG_VAL_BEFORE_TRAIN:-False}" \
  ROLLOUT_N="${rollout_n}" \
  TRAINER_LOGGER="${trainer_logger}" \
  RETRIEVER_PORT="${rag_port}" \
  bash verl_tool/bilevel_rag/scripts/train_search_r1_3b_bilevel.sh "$@" \
  > "${phase1_log}" 2>&1

phase1_eta="${phase1_runtime}/runtime/eta_latest"
if [[ ! -d "${phase1_eta}" ]]; then
  echo "Expected phase-1 eta adapter not found: ${phase1_eta}" >&2
  exit 1
fi

phase2_name=${PHASE2_EXPERIMENT_NAME:-${baseline_name}-phase2-rl${rl_steps}}
phase2_runtime=${PHASE2_RUNTIME_ROOT:-${baseline_root}/phase2_rl${rl_steps}}
phase2_ckpt=${PHASE2_DEFAULT_LOCAL_DIR:-/ephemeral/quan/checkpoints/bilevel_rag/${phase2_name}}
phase2_log=${PHASE2_LOG:-${log_root}/${phase2_name}.log}

printf 'Starting RAG-before-RL phase 2: fixed-eta RL (%s steps, ROLLOUT_N=%s)\n' \
  "${rl_steps}" "${rollout_n}"
env \
  EXPERIMENT_NAME="${phase2_name}" \
  DEFAULT_LOCAL_DIR="${phase2_ckpt}" \
  BILEVEL_RUNTIME_ROOT="${phase2_runtime}" \
  PROJECT_NAME="${PROJECT_NAME:-search_r1_rag_before_rl}" \
  TOTAL_TRAINING_STEPS="${rl_steps}" \
  SAVE_FREQ="${RL_SAVE_FREQ:-50}" \
  TEST_FREQ="${RL_TEST_FREQ:-50}" \
  INITIAL_ETA_ADAPTER_PATH="${phase1_eta}" \
  FREEZE_THETA=false \
  DISABLE_ETA_UPDATES=true \
  ALLOW_MISSING_ETA_CHECKPOINT=false \
  RESUME_MODE=disable \
  RESUME_FROM_PATH=null \
  VAL_BEFORE_TRAIN="${RL_VAL_BEFORE_TRAIN:-False}" \
  ROLLOUT_N="${rollout_n}" \
  TRAINER_LOGGER="${trainer_logger}" \
  RETRIEVER_PORT="${rl_port}" \
  bash verl_tool/bilevel_rag/scripts/train_search_r1_3b_bilevel.sh "$@" \
  > "${phase2_log}" 2>&1

printf 'RAG-before-RL baseline complete.\nPhase 1 log: %s\nPhase 2 log: %s\nFixed eta adapter: %s\n' \
  "${phase1_log}" "${phase2_log}" "${phase1_eta}"
