#!/bin/bash
#$ -cwd
#$ -N search_r1_g1x9
#$ -l gpu_1=9
#$ -l h_rt=24:00:00
#$ -j y
#$ -o /gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/search_r1_full1005_gpu1x9_faiss_wandb.$JOB_ID.log

set -euo pipefail

if [[ "${ALLOW_KNOWN_SINGLE_GPU_FAISS_OOM:-0}" != "1" ]]; then
  cat >&2 <<'EOF'
Blocked by default: gpu_1=1 probe job 8030629 showed the full Search-R1 FAISS index OOMs on one isolated H100 with the official --faiss_gpu path.
Set ALLOW_KNOWN_SINGLE_GPU_FAISS_OOM=1 only if the index, FAISS placement, or retriever implementation has changed and you intentionally want to retest.
EOF
  exit 2
fi

export EXPECTED_RAY_GPUS=8
export EXPECTED_RAY_HOSTS=8
export RAY_GPUS_PER_HOST=1
export RAY_NUM_GPUS_PER_NODE=1
export RAY_NUM_CPUS_PER_NODE="${RAY_NUM_CPUS_PER_NODE:-8}"
export RETRIEVER_DEDICATED_HOST=1
export EXPECTED_RETRIEVER_HOSTS=1

export RUN_PROFILE="${RUN_PROFILE:-full1005-gpu1x8-plus-dedicated-faiss-wandb}"
export TRAIN_STEPS="${TRAIN_STEPS:-1005}"
export TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-512}"
export VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-2048}"
export VAL_MAX_SAMPLES="${VAL_MAX_SAMPLES:--1}"
export N_SAMPLES="${N_SAMPLES:-16}"
export RETRIEVER_FAISS_GPU="${RETRIEVER_FAISS_GPU:-1}"
export GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.4}"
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
