#!/bin/bash
#$ -cwd
#$ -N bridge_adocS150
#$ -l node_f=2
#$ -l h_rt=24:00:00
#$ -j y
#$ -o /gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/branch_adocS150.$JOB_ID.log
set -euo pipefail
# Switch-point ablation branch: resume from the fixed-10 R0 checkpoint at step 150
# with internal candidate pool [20] from there on. History (steps 1-150) was pool 10,
# so effective schedule = 10 until 50, then 20 (late switch) — the boss-requested cheap branching.
export EXPECTED_RAY_GPUS=8
export EXPECTED_RAY_HOSTS=2
export RAY_GPUS_PER_HOST=4
export RAY_NUM_GPUS_PER_NODE=4
export RAY_NUM_CPUS_PER_NODE=32
export RUN_PROFILE=adocS150-etalr2e4-nodef2-wandb
export TOTAL_TRAINING_STEPS=200
export RESUME_MODE=resume_path
export RESUME_FROM_PATH=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/checkpoints/bridge_search_r1/bridge-search-r1-7b-adocR0-fix10-etalr2e4-nodef2-wandb-tsubame_8190955/global_step_150
export VAL_BEFORE_TRAIN=False
export TRAIN_BATCH_SIZE=512
export VAL_BATCH_SIZE=2048
export VAL_MAX_SAMPLES=-1
export ROLLOUT_N=16
export TOPK=3
export INTERNAL_TOPK_STAGE_STEPS=[]
export INTERNAL_TOPK_VALUES=[20]
export ETA_RL_WEIGHT=0.8
export ETA_RL_WEIGHT_STAGE_STEPS=[]
export ETA_RL_WEIGHT_VALUES=[0.8]
export ETA_LR=2e-4
export Q_TEMPERATURE=0.4
export Q_TEMPERATURE_STAGE_STEPS=[]
export Q_TEMPERATURE_VALUES=[0.4]
export POSTERIOR_TEMPERATURE=0.5
export POSTERIOR_TEMPERATURE_STAGE_STEPS=[]
export POSTERIOR_TEMPERATURE_VALUES=[0.5]
export RETRIEVER_RL_CREDIT=posterior_topk
export ETA_UPDATE_STAGE_STEPS=[25,100]
export ETA_UPDATE_INTERVALS=[2,4,8]
export BILEVEL_RETRIEVER_FAISS_GPU=1
export GPU_MEMORY_UTILIZATION=0.25
export MAX_NUM_SEQS=256
export BILEVEL_TOOL_WORKERS=8
export ETA_REMOTE_ACTOR=1
export BILEVEL_ETA_GPU=1
export SAVE_FREQ=5
export TEST_FREQ=20
export RETRIEVAL_AUDIT_FREQ=20
export WANDB_MODE=online
export WANDB_ENTITY=team-sasya
export WANDB_PROJECT=bridge_search_r1
export PROJECT_NAME=selective-agentRL
export WORK=/work/1/ua04001
export BS_ROOT=/gs/bs/tga-digitaltwin/sasya/$PROJECT_NAME
export REPO_ROOT=$WORK/projects/$PROJECT_NAME
export BRIDGE_RETRIEVER_ENV=$BS_ROOT/envs/bridge-retriever-faissgpu18
export RETRIEVER_PYTHON=$BRIDGE_RETRIEVER_ENV/bin/python
exec bash $REPO_ROOT/scripts/tsubame/bridge_search_r1_gpu1x8_wandb.sh
