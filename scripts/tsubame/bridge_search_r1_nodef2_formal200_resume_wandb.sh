#!/bin/bash
#$ -cwd
#$ -N bridge_200_r
#$ -l node_f=2
#$ -l h_rt=24:00:00
#$ -j y
#$ -o /gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/bridge_search_r1_formal200_resume_nodef2_wandb.$JOB_ID.log

set -euo pipefail

export PROJECT_NAME=selective-agentRL
export WORK=/work/1/ua04001
export BS_ROOT=/gs/bs/tga-digitaltwin/sasya/$PROJECT_NAME
export REPO_ROOT=$WORK/projects/$PROJECT_NAME

export SOURCE_JOB_ID="${SOURCE_JOB_ID:-8070039}"
export SOURCE_RUN_NAME="${SOURCE_RUN_NAME:-bridge-search-r1-7b-formal200-nodef2-wandb-tsubame_${SOURCE_JOB_ID}}"
export RUN_NAME="${RUN_NAME:-$SOURCE_RUN_NAME}"
export TOTAL_TRAINING_STEPS="${TOTAL_TRAINING_STEPS:-200}"

checkpoint_root="$BS_ROOT/checkpoints/bridge_search_r1/$RUN_NAME"
tracker="$checkpoint_root/latest_checkpointed_iteration.txt"

if qstat -j "$SOURCE_JOB_ID" >/dev/null 2>&1; then
  echo "Source BRIDGE formal job $SOURCE_JOB_ID is still active; refusing to start a concurrent resume." >&2
  exit 1
fi

if [[ ! -f "$tracker" ]]; then
  echo "Missing checkpoint tracker: $tracker" >&2
  exit 1
fi

latest_step="$(tr -d '[:space:]' < "$tracker")"
if [[ ! "$latest_step" =~ ^[0-9]+$ || "$latest_step" -le 0 ]]; then
  echo "Invalid latest checkpoint step '$latest_step' in $tracker" >&2
  exit 1
fi

if [[ "$latest_step" -ge "$TOTAL_TRAINING_STEPS" ]]; then
  echo "Latest checkpoint step $latest_step already reached TOTAL_TRAINING_STEPS=$TOTAL_TRAINING_STEPS." >&2
  exit 1
fi

if [[ ! -f "$checkpoint_root/global_step_${latest_step}/data.pt" ]]; then
  echo "Missing dataloader checkpoint: $checkpoint_root/global_step_${latest_step}/data.pt" >&2
  exit 1
fi

if [[ ! -d "$checkpoint_root/global_step_${latest_step}/actor" ]]; then
  echo "Missing actor checkpoint dir: $checkpoint_root/global_step_${latest_step}/actor" >&2
  exit 1
fi

echo "Resuming BRIDGE formal run $RUN_NAME from global_step_${latest_step}"

export EXPECTED_RAY_GPUS=8
export EXPECTED_RAY_HOSTS=2
export RAY_GPUS_PER_HOST=4
export RAY_NUM_GPUS_PER_NODE=4
export RAY_NUM_CPUS_PER_NODE="${RAY_NUM_CPUS_PER_NODE:-32}"

export RUN_PROFILE="${RUN_PROFILE:-formal200-nodef2-wandb-resume-from-${SOURCE_JOB_ID}}"
export TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-512}"
export VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-2048}"
export VAL_MAX_SAMPLES="${VAL_MAX_SAMPLES:--1}"
export VAL_BEFORE_TRAIN="${VAL_BEFORE_TRAIN:-False}"
export ROLLOUT_N="${ROLLOUT_N:-16}"
export TOPK="${TOPK:-3}"
export INTERNAL_TOPK_STAGE_STEPS="${INTERNAL_TOPK_STAGE_STEPS:-[100]}"
export INTERNAL_TOPK_VALUES="${INTERNAL_TOPK_VALUES:-[10,20]}"
export ETA_RL_WEIGHT="${ETA_RL_WEIGHT:-0.8}"
export ETA_RL_WEIGHT_STAGE_STEPS="${ETA_RL_WEIGHT_STAGE_STEPS:-[]}"
export ETA_RL_WEIGHT_VALUES="${ETA_RL_WEIGHT_VALUES:-[0.8]}"
export ETA_LR="${ETA_LR:-5e-5}"
export Q_TEMPERATURE="${Q_TEMPERATURE:-0.4}"
export Q_TEMPERATURE_STAGE_STEPS="${Q_TEMPERATURE_STAGE_STEPS:-[]}"
export Q_TEMPERATURE_VALUES="${Q_TEMPERATURE_VALUES:-[0.4]}"
export POSTERIOR_TEMPERATURE="${POSTERIOR_TEMPERATURE:-0.5}"
export POSTERIOR_TEMPERATURE_STAGE_STEPS="${POSTERIOR_TEMPERATURE_STAGE_STEPS:-[]}"
export POSTERIOR_TEMPERATURE_VALUES="${POSTERIOR_TEMPERATURE_VALUES:-[0.5]}"
export RETRIEVER_RL_CREDIT="${RETRIEVER_RL_CREDIT:-posterior_topk}"
export ETA_UPDATE_STAGE_STEPS="${ETA_UPDATE_STAGE_STEPS:-[25,100]}"
export ETA_UPDATE_INTERVALS="${ETA_UPDATE_INTERVALS:-[2,4,8]}"
export BILEVEL_RETRIEVER_FAISS_GPU="${BILEVEL_RETRIEVER_FAISS_GPU:-1}"
export GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.25}"
export MAX_NUM_SEQS="${MAX_NUM_SEQS:-256}"
# 32 workers measured worse than 8 (153.6s vs 114s mean tool call, 1.9% timeouts) in 8067139.
export BILEVEL_TOOL_WORKERS="${BILEVEL_TOOL_WORKERS:-8}"
# GPU eta via the dedicated leaf actor (B-lite): verified by the two-leg
# cross-mode rehearsal 8070467 -> 8070530 (resume onto GPU actor, chunked
# update 9.9s, workers unharmed). Requires ETA_REMOTE_ACTOR=1 — never enable
# BILEVEL_ETA_GPU without it (TaskRunner inheritance kills workers, 8069798).
export ETA_REMOTE_ACTOR="${ETA_REMOTE_ACTOR:-1}"
export BILEVEL_ETA_GPU="${BILEVEL_ETA_GPU:-1}"
export SAVE_FREQ="${SAVE_FREQ:-5}"
export TEST_FREQ="${TEST_FREQ:-20}"
export RETRIEVAL_AUDIT_FREQ="${RETRIEVAL_AUDIT_FREQ:-20}"
export RESUME_MODE="${RESUME_MODE:-auto}"
export RESUME_FROM_PATH="${RESUME_FROM_PATH:-null}"
export WANDB_MODE="${WANDB_MODE:-online}"
export WANDB_ENTITY="${WANDB_ENTITY:-team-sasya}"
export WANDB_PROJECT="${WANDB_PROJECT:-bridge_search_r1}"

export BRIDGE_RETRIEVER_ENV="${BRIDGE_RETRIEVER_ENV:-$BS_ROOT/envs/bridge-retriever-faissgpu18}"
export RETRIEVER_PYTHON="${RETRIEVER_PYTHON:-$BRIDGE_RETRIEVER_ENV/bin/python}"

exec bash "$REPO_ROOT/scripts/tsubame/bridge_search_r1_gpu1x8_wandb.sh"
