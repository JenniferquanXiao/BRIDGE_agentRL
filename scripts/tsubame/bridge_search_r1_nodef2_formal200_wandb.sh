#!/bin/bash
#$ -cwd
#$ -N bridge_200
#$ -l node_f=2
#$ -l h_rt=24:00:00
#$ -j y
#$ -o /gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/bridge_search_r1_formal200_nodef2_wandb.$JOB_ID.log

set -euo pipefail

export EXPECTED_RAY_GPUS=8
export EXPECTED_RAY_HOSTS=2
export RAY_GPUS_PER_HOST=4
export RAY_NUM_GPUS_PER_NODE=4
export RAY_NUM_CPUS_PER_NODE="${RAY_NUM_CPUS_PER_NODE:-32}"

export RUN_PROFILE="${RUN_PROFILE:-formal200-nodef2-wandb}"
export TOTAL_TRAINING_STEPS="${TOTAL_TRAINING_STEPS:-200}"
export TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-512}"
export VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-2048}"
export VAL_MAX_SAMPLES="${VAL_MAX_SAMPLES:--1}"
export VAL_BEFORE_TRAIN="${VAL_BEFORE_TRAIN:-True}"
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
# BILEVEL_ETA_GPU=1 is BROKEN as-is: TaskRunner runtime_env inherits to child
# actors and clobbers their GPU assignment (smoke 8069798). Keep 0 until the
# dedicated eta-actor rework lands.
export BILEVEL_ETA_GPU="${BILEVEL_ETA_GPU:-0}"
export SAVE_FREQ="${SAVE_FREQ:-5}"
export TEST_FREQ="${TEST_FREQ:-20}"
export RETRIEVAL_AUDIT_FREQ="${RETRIEVAL_AUDIT_FREQ:-20}"
export WANDB_MODE="${WANDB_MODE:-online}"
export WANDB_ENTITY="${WANDB_ENTITY:-team-sasya}"
export WANDB_PROJECT="${WANDB_PROJECT:-bridge_search_r1}"

export PROJECT_NAME=selective-agentRL
export WORK=/work/1/ua04001
export BS_ROOT=/gs/bs/tga-digitaltwin/sasya/$PROJECT_NAME
export REPO_ROOT=$WORK/projects/$PROJECT_NAME
export BRIDGE_RETRIEVER_ENV="${BRIDGE_RETRIEVER_ENV:-$BS_ROOT/envs/bridge-retriever-faissgpu18}"
export RETRIEVER_PYTHON="${RETRIEVER_PYTHON:-$BRIDGE_RETRIEVER_ENV/bin/python}"

exec bash "$REPO_ROOT/scripts/tsubame/bridge_search_r1_gpu1x8_wandb.sh"
