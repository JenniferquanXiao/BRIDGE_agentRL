#!/bin/bash
#$ -cwd
#$ -N search_r1_r120
#$ -l node_f=2
#$ -l h_rt=24:00:00
#$ -j y
#$ -o /gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/search_r1_resume_from120_nodef2_wandb.$JOB_ID.log

set -euo pipefail

export EXPECTED_RAY_GPUS=8
export EXPECTED_RAY_HOSTS=2
export RAY_GPUS_PER_HOST=4
export RAY_NUM_GPUS_PER_NODE=4
export RAY_NUM_CPUS_PER_NODE="${RAY_NUM_CPUS_PER_NODE:-32}"

export RUN_PROFILE="${RUN_PROFILE:-resume-from120-8h100-wandb}"
export RUN_NAME="${RUN_NAME:-search-r1-7b-resume-from120-8h100-wandb-tsubame_${JOB_ID:-manual}}"
export TRAIN_STEPS="${TRAIN_STEPS:-200}"
export TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-512}"
export VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-2048}"
export VAL_MAX_SAMPLES="${VAL_MAX_SAMPLES:--1}"
export VAL_BEFORE_TRAIN="${VAL_BEFORE_TRAIN:-False}"
export N_SAMPLES="${N_SAMPLES:-16}"
export RETRIEVER_FAISS_GPU="${RETRIEVER_FAISS_GPU:-1}"
export GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.4}"
export MAX_NUM_SEQS="${MAX_NUM_SEQS:-512}"
export MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-8192}"
export SAVE_FREQ="${SAVE_FREQ:-10}"
export TEST_FREQ="${TEST_FREQ:-20}"
export RESUME_MODE="${RESUME_MODE:-auto}"
export WANDB_MODE="${WANDB_MODE:-online}"
export WANDB_ENTITY="${WANDB_ENTITY:-team-sasya}"
export WANDB_PROJECT="${WANDB_PROJECT:-search_r1_baseline}"
export TRAINER_LOGGERS="${TRAINER_LOGGERS:-['console','file','wandb']}"

export PROJECT_NAME=selective-agentRL
export WORK=/work/1/ua04001
export REPO_ROOT=$WORK/projects/$PROJECT_NAME
export BS_ROOT=/gs/bs/tga-digitaltwin/sasya/selective-agentRL

export DEFAULT_LOCAL_DIR="${DEFAULT_LOCAL_DIR:-$BS_ROOT/checkpoints/search_r1_baseline/search-r1-7b-full1005-8h100-wandb-tsubame_8027185}"

tracker="$DEFAULT_LOCAL_DIR/latest_checkpointed_iteration.txt"
if [[ ! -f "$tracker" ]]; then
  echo "Missing checkpoint tracker: $tracker" >&2
  exit 1
fi

latest_step="$(cat "$tracker")"
if [[ "$latest_step" != "120" ]]; then
  echo "Expected to resume from checkpoint step 120, found latest_step=$latest_step in $tracker" >&2
  exit 1
fi

if [[ ! -f "$DEFAULT_LOCAL_DIR/global_step_120/data.pt" ]]; then
  echo "Missing dataloader checkpoint: $DEFAULT_LOCAL_DIR/global_step_120/data.pt" >&2
  exit 1
fi

exec bash "$REPO_ROOT/scripts/tsubame/search_r1_baseline_gpu1x8_wandb.sh"
