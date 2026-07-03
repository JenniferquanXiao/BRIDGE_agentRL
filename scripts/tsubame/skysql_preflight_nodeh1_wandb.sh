#!/bin/bash
#$ -cwd
#$ -N skysql_wb_pf
#$ -l node_h=1
#$ -l h_rt=4:00:00
#$ -j y
#$ -o /gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/skysql_preflight_nodeh1_wandb.$JOB_ID.log

set -euo pipefail

export PROJECT_NAME=selective-agentRL
export WORK=/work/1/ua04001
export REPO_ROOT=$WORK/projects/$PROJECT_NAME

export RUN_PROFILE="${RUN_PROFILE:-preflight-nodeh1-2h100-wandb}"
export WANDB_MODE="${WANDB_MODE:-online}"
export WANDB_ENTITY="${WANDB_ENTITY:-team-sasya}"
export WANDB_PROJECT="${WANDB_PROJECT:-sqlcoder}"
export TRAINER_LOGGERS="${TRAINER_LOGGERS:-['console','file','wandb']}"

exec bash "$REPO_ROOT/scripts/tsubame/skysql_smoke_nodeh1.sh"
