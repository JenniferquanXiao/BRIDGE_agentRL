#!/bin/bash
#$ -cwd
#$ -N sql7b_n5
#$ -l node_f=2
#$ -l h_rt=24:00:00
#$ -j y
#$ -o /gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/skysql_repro_nodef2_wandb.$JOB_ID.log

set -euo pipefail

export EXPECTED_RAY_GPUS=8
export EXPECTED_RAY_HOSTS=2
export RAY_GPUS_PER_HOST=4
export RAY_NUM_GPUS_PER_NODE=4
export RAY_NUM_CPUS_PER_NODE="${RAY_NUM_CPUS_PER_NODE:-32}"

export RUN_PROFILE="${RUN_PROFILE:-official-nodef2-8h100-wandb}"
export WANDB_MODE="${WANDB_MODE:-online}"
export WANDB_ENTITY="${WANDB_ENTITY:-team-sasya}"
export WANDB_PROJECT="${WANDB_PROJECT:-sqlcoder}"
export TRAINER_LOGGERS="${TRAINER_LOGGERS:-['console','file','wandb']}"
export TOOL_USE_RAY="${TOOL_USE_RAY:-False}"

export PROJECT_NAME=selective-agentRL
export WORK=/work/1/ua04001
export REPO_ROOT=$WORK/projects/$PROJECT_NAME

exec bash "$REPO_ROOT/scripts/tsubame/skysql_repro_gpu1x8_wandb.sh"
