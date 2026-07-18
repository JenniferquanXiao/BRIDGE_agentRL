#!/bin/bash
#$ -cwd
#$ -N bridge14b_pre
#$ -l node_f=2
#$ -l h_rt=3:00:00
#$ -j y
#$ -o /gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/bridge_search_r1_14b_nodef2_preflight1_wandb.$JOB_ID.log

set -euo pipefail

export EXPECTED_RAY_GPUS=8
export EXPECTED_RAY_HOSTS=2
export RAY_GPUS_PER_HOST=4
export RAY_NUM_GPUS_PER_NODE=4
export RAY_NUM_CPUS_PER_NODE="${RAY_NUM_CPUS_PER_NODE:-32}"

export MODEL_NAME="${MODEL_NAME:-Qwen/Qwen3-14B-Base}"
# 14B bf16 weights are ~28GB: a single GPU cannot hold them inside the 7B
# preflight's 0.25x94GB vLLM budget, so shard rollout across 2 GPUs (intra-node)
# and raise the vLLM budget to fit weights (~14GB/GPU) plus KV cache.
export TP_SIZE="${TP_SIZE:-2}"
export GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.35}"
# Halve non-vLLM forward micro batches vs 7B: activations scale with the
# 5120-hidden/40-layer model and FSDP already offloads params+optimizer.
export LOGPROB_MICRO_BATCH_SIZE_PER_GPU="${LOGPROB_MICRO_BATCH_SIZE_PER_GPU:-4}"
export THETA_LIKELIHOOD_MICRO_BATCH_SIZE="${THETA_LIKELIHOOD_MICRO_BATCH_SIZE:-4}"

export RUN_PROFILE="${RUN_PROFILE:-14b-preflight-train3-nodef2-wandb}"
export TOTAL_TRAINING_STEPS="${TOTAL_TRAINING_STEPS:-3}"
export TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-512}"
export VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-64}"
export VAL_MAX_SAMPLES="${VAL_MAX_SAMPLES:-64}"
export VAL_BEFORE_TRAIN="${VAL_BEFORE_TRAIN:-False}"
export ROLLOUT_N="${ROLLOUT_N:-16}"
export TOPK="${TOPK:-3}"
export INTERNAL_TOPK_STAGE_STEPS="${INTERNAL_TOPK_STAGE_STEPS:-[100]}"
export INTERNAL_TOPK_VALUES="${INTERNAL_TOPK_VALUES:-[10,20]}"
export BILEVEL_RETRIEVER_FAISS_GPU="${BILEVEL_RETRIEVER_FAISS_GPU:-1}"
export MAX_NUM_SEQS="${MAX_NUM_SEQS:-256}"
# 32 workers measured worse than 8 (153.6s vs 114s mean tool call, 1.9% timeouts) in 8067139.
export BILEVEL_TOOL_WORKERS="${BILEVEL_TOOL_WORKERS:-8}"
# BILEVEL_ETA_GPU=1 is BROKEN as-is: TaskRunner runtime_env inherits to child
# actors and clobbers their GPU assignment (smoke 8069798). Keep 0 until the
# dedicated eta-actor rework lands.
export BILEVEL_ETA_GPU="${BILEVEL_ETA_GPU:-0}"
export SAVE_FREQ="${SAVE_FREQ:-20}"
export TEST_FREQ="${TEST_FREQ:--1}"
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
