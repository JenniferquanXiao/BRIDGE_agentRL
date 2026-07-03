#!/bin/bash
#$ -cwd
#$ -N ds8b_100_n2
#$ -l node_f=2
#$ -l h_rt=24:00:00
#$ -j y
#$ -o /gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/deepsearch_repro_nodef2_wandb.$JOB_ID.log

set -euo pipefail

export EXPECTED_RAY_GPUS=8
export EXPECTED_RAY_HOSTS=2
export RAY_GPUS_PER_HOST=4
export RAY_NUM_GPUS_PER_NODE=4
export RAY_NUM_CPUS_PER_NODE="${RAY_NUM_CPUS_PER_NODE:-32}"

export RUN_PROFILE="${RUN_PROFILE:-official100-nodef2-8h100-wandb}"
export TRAIN_STEPS="${TRAIN_STEPS:-100}"
export TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-128}"
export VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-1024}"
export TRAIN_MAX_SAMPLES="${TRAIN_MAX_SAMPLES:--1}"
export VAL_MAX_SAMPLES="${VAL_MAX_SAMPLES:--1}"
export PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE:-128}"
export N_SAMPLES="${N_SAMPLES:-16}"
export MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-2048}"
export MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-8196}"
export MAX_ACTION_LENGTH="${MAX_ACTION_LENGTH:-8196}"
export MAX_OBS_LENGTH="${MAX_OBS_LENGTH:-4096}"
export MAX_TURNS="${MAX_TURNS:-5}"
export VAL_MAX_TURNS="${VAL_MAX_TURNS:-0}"
export GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.6}"
export MAX_NUM_SEQS="${MAX_NUM_SEQS:-512}"
export MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-16384}"
export TOOL_WORKERS="${TOOL_WORKERS:-512}"
export TOOL_MAX_CONCURRENT_REQUESTS="${TOOL_MAX_CONCURRENT_REQUESTS:-1024}"
export SAVE_FREQ="${SAVE_FREQ:-10}"
export TEST_FREQ="${TEST_FREQ:-10}"
export VAL_BEFORE_TRAIN="${VAL_BEFORE_TRAIN:-True}"
export WANDB_MODE="${WANDB_MODE:-online}"
export WANDB_ENTITY="${WANDB_ENTITY:-team-sasya}"
export WANDB_PROJECT="${WANDB_PROJECT:-deepsearch}"
export TRAINER_LOGGERS="${TRAINER_LOGGERS:-['console','file','wandb']}"

export PROJECT_NAME=selective-agentRL
export WORK=/work/1/ua04001
export REPO_ROOT=$WORK/projects/$PROJECT_NAME

exec bash "$REPO_ROOT/scripts/tsubame/deepsearch_repro_gpu1x8_wandb.sh"
