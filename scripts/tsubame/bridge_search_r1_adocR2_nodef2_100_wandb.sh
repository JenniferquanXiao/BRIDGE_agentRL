#!/bin/bash
#$ -cwd
#$ -N bridge_adocR2
#$ -l node_f=2
#$ -l h_rt=24:00:00
#$ -j y
#$ -o /gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/bridge_search_r1_adocR2_nodef2_100_wandb.$JOB_ID.log

set -euo pipefail

# Adaptive-doc-size experiment, arm R0 (control): internal candidate pool fixed
# at 10 for the whole run. Single manipulated variable across R0/R1/R2 is the
# INTERNAL_TOPK schedule; everything else matches the formal200 recipe except:
#  - ETA_LR=2e-4: geometric midpoint of the characterized window (5e-5 frozen
#    for 110+ steps / 5e-4 overshoots after ~60). Untested interpolation, so R0
#    doubles as the activation probe: drift-check its adapters at step 20/40
#    before submitting R1/R2.
#  - 100 steps: probe horizon from the plan doc (decision gate at ~80 for the
#    slower LR); needs a second 24h segment to finish, resume via the existing
#    relay pattern with ETA_LR/INTERNAL_TOPK_* carried explicitly.

export EXPECTED_RAY_GPUS=8
export EXPECTED_RAY_HOSTS=2
export RAY_GPUS_PER_HOST=4
export RAY_NUM_GPUS_PER_NODE=4
export RAY_NUM_CPUS_PER_NODE="${RAY_NUM_CPUS_PER_NODE:-32}"

export RUN_PROFILE="${RUN_PROFILE:-adocR2-cur10to20at25-etalr2e4-nodef2-wandb}"
export TOTAL_TRAINING_STEPS="${TOTAL_TRAINING_STEPS:-100}"
export TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-512}"
export VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-2048}"
export VAL_MAX_SAMPLES="${VAL_MAX_SAMPLES:--1}"
export VAL_BEFORE_TRAIN="${VAL_BEFORE_TRAIN:-True}"
export ROLLOUT_N="${ROLLOUT_N:-16}"
export TOPK="${TOPK:-3}"
export INTERNAL_TOPK_STAGE_STEPS="${INTERNAL_TOPK_STAGE_STEPS:-[25]}"
export INTERNAL_TOPK_VALUES="${INTERNAL_TOPK_VALUES:-[10,20]}"
export ETA_RL_WEIGHT="${ETA_RL_WEIGHT:-0.8}"
export ETA_RL_WEIGHT_STAGE_STEPS="${ETA_RL_WEIGHT_STAGE_STEPS:-[]}"
export ETA_RL_WEIGHT_VALUES="${ETA_RL_WEIGHT_VALUES:-[0.8]}"
export ETA_LR="${ETA_LR:-2e-4}"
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
# Worker count is not the dominant tool-latency variable (8 vs 32 differences
# were environment noise; see tool_call_latency_analysis.md). Keep 8.
export BILEVEL_TOOL_WORKERS="${BILEVEL_TOOL_WORKERS:-8}"
# GPU eta via the dedicated leaf actor (B-lite): verified at formal scale in
# segment-2 job 8075696 (10,974-event chunked update, workers unharmed) after
# smoke 8070083 and rehearsal 8070467->8070530. Requires ETA_REMOTE_ACTOR=1 —
# never enable BILEVEL_ETA_GPU without it (TaskRunner runtime_env inherits to
# child actors and clobbers their GPU assignment, smoke 8069798).
export ETA_REMOTE_ACTOR="${ETA_REMOTE_ACTOR:-1}"
export BILEVEL_ETA_GPU="${BILEVEL_ETA_GPU:-1}"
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
