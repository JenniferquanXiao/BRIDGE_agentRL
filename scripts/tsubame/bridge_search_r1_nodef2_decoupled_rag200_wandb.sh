#!/bin/bash
#$ -cwd
#$ -N bridge_rag
#$ -l node_f=2
#$ -l h_rt=24:00:00
#$ -j y
#$ -o /gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/bridge_search_r1_decoupled_rag200_nodef2_wandb.$JOB_ID.log

set -euo pipefail

export RUN_PROFILE="${RUN_PROFILE:-decoupled-rag200-nodef2-wandb}"
export ETA_RL_WEIGHT="${ETA_RL_WEIGHT:-0.0}"
export ETA_RL_WEIGHT_STAGE_STEPS="${ETA_RL_WEIGHT_STAGE_STEPS:-[]}"
export ETA_RL_WEIGHT_VALUES="${ETA_RL_WEIGHT_VALUES:-[0.0]}"
export RETRIEVER_RL_CREDIT="${RETRIEVER_RL_CREDIT:-posterior_topk}"

export PROJECT_NAME=selective-agentRL
export WORK=/work/1/ua04001
export REPO_ROOT=$WORK/projects/$PROJECT_NAME

exec bash "$REPO_ROOT/scripts/tsubame/bridge_search_r1_nodef2_formal200_wandb.sh"
