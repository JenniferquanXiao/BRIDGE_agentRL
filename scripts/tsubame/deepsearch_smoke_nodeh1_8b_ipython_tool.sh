#!/bin/bash
#$ -cwd
#$ -N ds8b_smoke_nh1
#$ -l node_h=1
#$ -l h_rt=4:00:00
#$ -j y
#$ -o /gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/deepsearch_smoke8b_nodeh1.$JOB_ID.log

set -euo pipefail

export EXPECTED_RAY_GPUS=2
export EXPECTED_RAY_HOSTS=1
export RAY_GPUS_PER_HOST=2
export RAY_NUM_GPUS_PER_NODE=2
export RAY_NUM_CPUS_PER_NODE="${RAY_NUM_CPUS_PER_NODE:-16}"
export DEEPSEARCH_RESOURCE_LABEL="${DEEPSEARCH_RESOURCE_LABEL:-nodeh1}"

export PROJECT_NAME=selective-agentRL
export WORK=/work/1/ua04001
export REPO_ROOT=$WORK/projects/$PROJECT_NAME

exec bash "$REPO_ROOT/scripts/tsubame/deepsearch_smoke_gpu1x2_8b_ipython_tool.sh"
