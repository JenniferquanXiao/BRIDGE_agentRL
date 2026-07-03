#!/bin/bash
#$ -cwd
#$ -N sr1_g1x8_ext1005
#$ -l gpu_1=8
#$ -l h_rt=24:00:00
#$ -j y
#$ -o /gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/search_r1_full1005_gpu1x8_external_retriever.$JOB_ID.log

set -euo pipefail

export SERVICE_TAG="${SERVICE_TAG:?SERVICE_TAG is required}"
export SERVICE_DIR="${SERVICE_DIR:-/gs/bs/tga-digitaltwin/sasya/selective-agentRL/tmp/search_r1_external_retriever}"
ready_env="$SERVICE_DIR/${SERVICE_TAG}.ready.env"

for _ in $(seq 1 360); do
  if [[ -f "$ready_env" ]]; then
    break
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

export EXTERNAL_RETRIEVER_URL="$retriever_url"
export RUN_PROFILE="${RUN_PROFILE:-full1005-gpu1x8-external-nodeh-faiss-wandb}"
export TRAIN_STEPS="${TRAIN_STEPS:-1005}"
export TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-512}"
export VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-2048}"
export VAL_MAX_SAMPLES="${VAL_MAX_SAMPLES:--1}"
export VAL_BEFORE_TRAIN="${VAL_BEFORE_TRAIN:-True}"
export N_SAMPLES="${N_SAMPLES:-16}"
export RETRIEVER_FAISS_GPU=0
export MAX_NUM_SEQS="${MAX_NUM_SEQS:-512}"
export MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-8192}"
export SAVE_FREQ="${SAVE_FREQ:-10}"
export TEST_FREQ="${TEST_FREQ:-20}"
export WANDB_MODE="${WANDB_MODE:-online}"
export WANDB_ENTITY="${WANDB_ENTITY:-team-sasya}"
export WANDB_PROJECT="${WANDB_PROJECT:-search_r1_baseline}"
export TRAINER_LOGGERS="${TRAINER_LOGGERS:-['console','file','wandb']}"

export PROJECT_NAME=selective-agentRL
export WORK=/work/1/ua04001
export REPO_ROOT=$WORK/projects/$PROJECT_NAME

exec bash "$REPO_ROOT/scripts/tsubame/search_r1_baseline_gpu1x8_wandb.sh"
