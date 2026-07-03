#!/bin/bash
#$ -cwd
#$ -N ds8b_pre_nh1
#$ -l node_h=1
#$ -l h_rt=4:00:00
#$ -j y
#$ -o /gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/deepsearch_preflight_nodeh1_wandb.$JOB_ID.log

set -euo pipefail

export EXPECTED_RAY_GPUS=2
export EXPECTED_RAY_HOSTS=1
export RAY_GPUS_PER_HOST=2
export RAY_NUM_GPUS_PER_NODE=2
export RAY_NUM_CPUS_PER_NODE="${RAY_NUM_CPUS_PER_NODE:-16}"

export RUN_PROFILE="${RUN_PROFILE:-preflight-nodeh1-wandb}"
export TRAIN_STEPS="${TRAIN_STEPS:-1}"
export TOTAL_EPOCHS="${TOTAL_EPOCHS:-1}"
export TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-2}"
export VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-2}"
export TRAIN_MAX_SAMPLES="${TRAIN_MAX_SAMPLES:-2}"
export VAL_MAX_SAMPLES="${VAL_MAX_SAMPLES:-2}"
export PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE:-4}"
export LOG_PROB_MICRO_BATCH_SIZE_PER_GPU="${LOG_PROB_MICRO_BATCH_SIZE_PER_GPU:-1}"
export N_SAMPLES="${N_SAMPLES:-2}"
export MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-768}"
export MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-256}"
export MAX_ACTION_LENGTH="${MAX_ACTION_LENGTH:-256}"
export MAX_OBS_LENGTH="${MAX_OBS_LENGTH:-768}"
export MAX_TURNS="${MAX_TURNS:-2}"
export VAL_MAX_TURNS="${VAL_MAX_TURNS:-2}"
export GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.18}"
export ENFORCE_EAGER="${ENFORCE_EAGER:-True}"
export MAX_NUM_SEQS="${MAX_NUM_SEQS:-8}"
export MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-1024}"
export AGENT_LOOP_WORKERS="${AGENT_LOOP_WORKERS:-2}"
export TOOL_WORKERS="${TOOL_WORKERS:-512}"
export TOOL_MAX_CONCURRENT_REQUESTS="${TOOL_MAX_CONCURRENT_REQUESTS:-1024}"
export SAVE_FREQ="${SAVE_FREQ:--1}"
export TEST_FREQ="${TEST_FREQ:--1}"
export VAL_BEFORE_TRAIN="${VAL_BEFORE_TRAIN:-False}"
export WANDB_MODE="${WANDB_MODE:-online}"
export WANDB_ENTITY="${WANDB_ENTITY:-team-sasya}"
export WANDB_PROJECT="${WANDB_PROJECT:-deepsearch}"
export TRAINER_LOGGERS="${TRAINER_LOGGERS:-['console','file','wandb']}"

export PROJECT_NAME=selective-agentRL
export WORK=/work/1/ua04001
export REPO_ROOT=$WORK/projects/$PROJECT_NAME

exec bash "$REPO_ROOT/scripts/tsubame/deepsearch_repro_gpu1x8_wandb.sh"
