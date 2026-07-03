#!/bin/bash
#$ -cwd
#$ -N sr1_g1x9_pre1
#$ -l gpu_1=9
#$ -l h_rt=4:00:00
#$ -j y
#$ -o /gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/search_r1_preflight_gpu1x9_faiss_wandb.$JOB_ID.log

set -euo pipefail

export RUN_PROFILE="${RUN_PROFILE:-preflight-train1-gpu1x8-plus-dedicated-faiss-wandb}"
export TRAIN_STEPS="${TRAIN_STEPS:-1}"
export TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-128}"
export VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-64}"
export VAL_MAX_SAMPLES="${VAL_MAX_SAMPLES:-64}"
export VAL_BEFORE_TRAIN="${VAL_BEFORE_TRAIN:-False}"
export MAX_NUM_SEQS="${MAX_NUM_SEQS:-128}"
export SAVE_FREQ="${SAVE_FREQ:-1000}"
export TEST_FREQ="${TEST_FREQ:-1000}"

export PROJECT_NAME=selective-agentRL
export WORK=/work/1/ua04001
export REPO_ROOT=$WORK/projects/$PROJECT_NAME

exec bash "$REPO_ROOT/scripts/tsubame/search_r1_baseline_gpu1x9_dedicated_faiss_wandb.sh"
