#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv/bin/python}"
DATA_DIR="${DATA_DIR:-$ROOT_DIR/data/skysql}"
MODEL_PATH="${MODEL_PATH:-Qwen/Qwen2.5-Coder-7B-Instruct}"
TRAIN_DATA="${TRAIN_DATA:-$DATA_DIR/train.parquet}"
VAL_DATA="${VAL_DATA:-[$DATA_DIR/test_spider_dev.parquet,$DATA_DIR/test_spider_dk.parquet,$DATA_DIR/test_spider_test.parquet,$DATA_DIR/test_spider_syn.parquet,$DATA_DIR/test_spider_realistic.parquet]}"
LOG_DIR="${LOG_DIR:-$ROOT_DIR/exp_logs/skysql_repro/runs}"
CKPT_DIR="${CKPT_DIR:-$LOG_DIR/checkpoints}"
RUN_PROFILE="${RUN_PROFILE:-official}"
RUN_STAMP="${RUN_STAMP:-$(date +%Y%m%d_%H%M%S)}"
RUN_NAME="${RUN_NAME:-skysql-qwen25-coder-7b-${RUN_PROFILE}-${RUN_STAMP}}"

TOOL_HOST="${TOOL_HOST:-127.0.0.1}"
TOOL_PORT="${TOOL_PORT:-$(shuf -i 32000-32999 -n 1)}"
TOOL_WORKERS="${TOOL_WORKERS:-256}"
TOOL_MAX_CONCURRENT_REQUESTS="${TOOL_MAX_CONCURRENT_REQUESTS:-1024}"
TOOL_THREAD_POOL_SIZE="${TOOL_THREAD_POOL_SIZE:-}"
TOOL_USE_RAY="${TOOL_USE_RAY:-False}"
TOOL_LOG_INTERVAL="${TOOL_LOG_INTERVAL:-30}"
PROBE_TOOL_SERVER="${PROBE_TOOL_SERVER:-1}"

RL_ALG="${RL_ALG:-grpo}"
TOTAL_EPOCHS="${TOTAL_EPOCHS:-30}"
TRAIN_STEPS="${TRAIN_STEPS:-}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-256}"
VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-1024}"
TRAIN_MAX_SAMPLES="${TRAIN_MAX_SAMPLES:-}"
VAL_MAX_SAMPLES="${VAL_MAX_SAMPLES:-}"
PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE:-$TRAIN_BATCH_SIZE}"
PPO_MICRO_BATCH_SIZE_PER_GPU="${PPO_MICRO_BATCH_SIZE_PER_GPU:-1}"
LOG_PROB_MICRO_BATCH_SIZE_PER_GPU="${LOG_PROB_MICRO_BATCH_SIZE_PER_GPU:-8}"
N_SAMPLES="${N_SAMPLES:-5}"
MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-4096}"
MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-4096}"
MAX_ACTION_LENGTH="${MAX_ACTION_LENGTH:-2048}"
MAX_OBS_LENGTH="${MAX_OBS_LENGTH:-1024}"
MAX_TURNS="${MAX_TURNS:-5}"
VAL_MAX_TURNS="${VAL_MAX_TURNS:-5}"
MIN_TURNS="${MIN_TURNS:-0}"
TEMPERATURE="${TEMPERATURE:-0.6}"
TOP_P="${TOP_P:-0.95}"
TOP_K="${TOP_K:--1}"
VAL_TEMPERATURE="${VAL_TEMPERATURE:-0.0}"
VAL_TOP_P="${VAL_TOP_P:-0.95}"
TENSOR_MODEL_PARALLEL_SIZE="${TENSOR_MODEL_PARALLEL_SIZE:-1}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.8}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-512}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-8192}"
ENFORCE_EAGER="${ENFORCE_EAGER:-False}"
ENABLE_PREFIX_CACHING="${ENABLE_PREFIX_CACHING:-False}"
AGENT_LOOP_WORKERS="${AGENT_LOOP_WORKERS:-8}"
LR="${LR:-1e-6}"
KL_LOSS_COEF="${KL_LOSS_COEF:-0.0}"
KL_COEF="${KL_COEF:-0}"
ENTROPY_COEFF="${ENTROPY_COEFF:-0}"
KL_LOSS_TYPE="${KL_LOSS_TYPE:-low_var_kl}"
DO_OFFLOAD="${DO_OFFLOAD:-False}"
USE_DYNAMIC_BSZ="${USE_DYNAMIC_BSZ:-True}"
ULYSSES_SEQUENCE_PARALLEL_SIZE="${ULYSSES_SEQUENCE_PARALLEL_SIZE:-1}"
FSDP_SIZE="${FSDP_SIZE:--1}"
MASK_OBSERVATIONS="${MASK_OBSERVATIONS:-True}"
ENABLE_MTRL="${ENABLE_MTRL:-False}"
RETOKENIZATION="${RETOKENIZATION:-False}"
ROLLOUT_MODE="${ROLLOUT_MODE:-async}"
N_GPUS_PER_NODE="${N_GPUS_PER_NODE:-8}"
N_NODES="${N_NODES:-1}"
SAVE_FREQ="${SAVE_FREQ:-5}"
TEST_FREQ="${TEST_FREQ:-10}"
VAL_BEFORE_TRAIN="${VAL_BEFORE_TRAIN:-True}"
RESUME_MODE="${RESUME_MODE:-auto}"
TRAINER_LOGGERS="${TRAINER_LOGGERS:-['console','file']}"
PROJECT_NAME_WANDB="${PROJECT_NAME_WANDB:-sqlcoder}"
LOG_VAL_GENERATIONS="${LOG_VAL_GENERATIONS:-16}"
ROLLOUT_DATA_DIR="${ROLLOUT_DATA_DIR:-$LOG_DIR/trajectory_dumps/$RUN_NAME/rollout}"
VALIDATION_DATA_DIR="${VALIDATION_DATA_DIR:-$LOG_DIR/trajectory_dumps/$RUN_NAME/validation}"
DEFAULT_LOCAL_DIR="${DEFAULT_LOCAL_DIR:-$CKPT_DIR/$RUN_NAME}"
PRINT_CONFIG_ONLY="${PRINT_CONFIG_ONLY:-0}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export HF_HOME="${HF_HOME:-/data1/sasya/huggingface}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME/transformers}"
export WANDB_MODE="${WANDB_MODE:-offline}"
export WANDB_DIR="${WANDB_DIR:-$LOG_DIR/wandb}"
export WANDB_CACHE_DIR="${WANDB_CACHE_DIR:-$LOG_DIR/wandb-cache}"
export WANDB_DATA_DIR="${WANDB_DATA_DIR:-$LOG_DIR/wandb-data}"
export WANDB_ARTIFACT_DIR="${WANDB_ARTIFACT_DIR:-$LOG_DIR/wandb-artifacts}"
export VERL_FILE_LOGGER_ROOT="${VERL_FILE_LOGGER_ROOT:-$LOG_DIR/file_metrics}"
export TENSORBOARD_DIR="${TENSORBOARD_DIR:-$LOG_DIR/tensorboard/$RUN_NAME}"
export NCCL_DEBUG="${NCCL_DEBUG:-INFO}"
export VLLM_USE_V1="${VLLM_USE_V1:-1}"
export VERL_RUN_ID="$RUN_NAME"

mkdir -p "$LOG_DIR" "$CKPT_DIR" "$WANDB_DIR" "$WANDB_CACHE_DIR" "$WANDB_DATA_DIR" \
  "$WANDB_ARTIFACT_DIR" "$VERL_FILE_LOGGER_ROOT" "$DEFAULT_LOCAL_DIR" \
  "$LOG_DIR/trajectory_dumps/$RUN_NAME" "$LOG_DIR/profile" "$LOG_DIR/tool_server_logs/$RUN_NAME"

if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Missing executable PYTHON_BIN=$PYTHON_BIN" >&2
  exit 1
fi

if [[ ! -f "$TRAIN_DATA" ]]; then
  echo "Missing TRAIN_DATA=$TRAIN_DATA" >&2
  exit 1
fi

if [[ "$VAL_DATA" != \[*\] ]]; then
  if [[ ! -f "$VAL_DATA" ]]; then
    echo "Missing VAL_DATA=$VAL_DATA" >&2
    exit 1
  fi
fi

if [[ ! -d "$MODEL_PATH" && "$MODEL_PATH" != */* ]]; then
  echo "MODEL_PATH must be an existing path or a Hugging Face repo id: $MODEL_PATH" >&2
  exit 1
fi

tool_server_url="http://${TOOL_HOST}:${TOOL_PORT}/get_observation"
tool_log="$LOG_DIR/${RUN_NAME}.tool_server.log"
server_pid=""
action_stop_tokens_file="$(mktemp "$LOG_DIR/${RUN_NAME}.action_stop_tokens.XXXXXX")"

cleanup() {
  set +e
  if [[ -n "${server_pid:-}" ]]; then
    pkill -9 -P "$server_pid" 2>/dev/null || true
    kill -9 "$server_pid" 2>/dev/null || true
  fi
  rm -f "$action_stop_tokens_file"
}
trap cleanup EXIT

printf '%s' '</sql>' > "$action_stop_tokens_file"

if [[ "$PRINT_CONFIG_ONLY" != "1" ]]; then
  tool_args=(
    -m verl_tool.servers.serve
    --host "$TOOL_HOST"
    --port "$TOOL_PORT"
    --tool_type sql
    --workers_per_tool "$TOOL_WORKERS"
    --max_concurrent_requests "$TOOL_MAX_CONCURRENT_REQUESTS"
    --use_ray "$TOOL_USE_RAY"
    --log_level info
    --log_interval "$TOOL_LOG_INTERVAL"
    --log_directory "$LOG_DIR/tool_server_logs/$RUN_NAME"
  )
  if [[ -n "$TOOL_THREAD_POOL_SIZE" ]]; then
    tool_args+=(--thread_pool_size "$TOOL_THREAD_POOL_SIZE")
  fi

  "$PYTHON_BIN" "${tool_args[@]}" > "$tool_log" 2>&1 &
  server_pid=$!

  for _ in $(seq 1 180); do
    if curl -fsS --max-time 5 "http://${TOOL_HOST}:${TOOL_PORT}/health" >/dev/null 2>&1; then
      break
    fi
    sleep 2
  done
  curl -fsS --max-time 10 "http://${TOOL_HOST}:${TOOL_PORT}/health" > "$LOG_DIR/${RUN_NAME}.tool_health.json"

  if [[ "$PROBE_TOOL_SERVER" == "1" ]]; then
    "$PYTHON_BIN" - "$tool_server_url" "$TRAIN_DATA" "$LOG_DIR" "$RUN_NAME" <<'PY'
import json
import sys
from pathlib import Path

import pandas as pd
import requests

tool_url = sys.argv[1]
train_path = sys.argv[2]
log_dir = Path(sys.argv[3])
run_name = sys.argv[4]

row = pd.read_parquet(train_path).iloc[0]
extra = dict(row["extra_info"])
gold_sql = extra["gt_sql"]
extra.update({"current_step": 1, "max_turns": 5, "turns_left": 4})
payload = {
    "trajectory_ids": [f"{run_name}-probe-sql"],
    "actions": [f"<sql>{gold_sql}</sql>"],
    "extra_fields": [extra],
}
response = requests.post(tool_url, json=payload, timeout=60)
log_dir.joinpath(f"{run_name}.sql_tool_probe.json").write_text(response.text, encoding="utf-8")
response.raise_for_status()
data = response.json()
assert data["valids"][0] is True, data
print(json.dumps({"sql_valid": True, "db_path": extra["db_path"], "db_id": extra["db_id"]}, ensure_ascii=False))
PY
  fi
fi

overrides=(
  "algorithm.adv_estimator=$RL_ALG"
  "data.train_files=$TRAIN_DATA"
  "data.val_files=$VAL_DATA"
  "data.train_batch_size=$TRAIN_BATCH_SIZE"
  "data.val_batch_size=$VAL_BATCH_SIZE"
  "data.max_prompt_length=$MAX_PROMPT_LENGTH"
  "data.max_response_length=$MAX_RESPONSE_LENGTH"
  "data.truncation=right"
  "reward_model.reward_manager=sqlcoder"
  "reward_model.launch_reward_fn_async=True"
  "actor_rollout_ref.model.path=$MODEL_PATH"
  "actor_rollout_ref.model.enable_gradient_checkpointing=True"
  "actor_rollout_ref.actor.optim.lr=$LR"
  "actor_rollout_ref.actor.optim.lr_warmup_steps=10"
  "actor_rollout_ref.model.use_remove_padding=True"
  "actor_rollout_ref.model.trust_remote_code=True"
  "actor_rollout_ref.actor.checkpoint.save_contents=['model','optimizer','extra','hf_model']"
  "actor_rollout_ref.actor.ppo_mini_batch_size=$PPO_MINI_BATCH_SIZE"
  "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=$PPO_MICRO_BATCH_SIZE_PER_GPU"
  "actor_rollout_ref.actor.use_dynamic_bsz=$USE_DYNAMIC_BSZ"
  "actor_rollout_ref.actor.use_kl_loss=False"
  "actor_rollout_ref.actor.strategy=fsdp"
  "actor_rollout_ref.actor.kl_loss_coef=$KL_LOSS_COEF"
  "actor_rollout_ref.actor.kl_loss_type=$KL_LOSS_TYPE"
  "actor_rollout_ref.actor.entropy_coeff=$ENTROPY_COEFF"
  "actor_rollout_ref.actor.fsdp_config.param_offload=$DO_OFFLOAD"
  "actor_rollout_ref.actor.fsdp_config.optimizer_offload=$DO_OFFLOAD"
  "actor_rollout_ref.actor.fsdp_config.fsdp_size=$FSDP_SIZE"
  "actor_rollout_ref.actor.ulysses_sequence_parallel_size=$ULYSSES_SEQUENCE_PARALLEL_SIZE"
  "actor_rollout_ref.actor.ppo_max_token_len_per_gpu=8196"
  "actor_rollout_ref.agent.tool_server_url=$tool_server_url"
  "actor_rollout_ref.agent.max_prompt_length=$MAX_PROMPT_LENGTH"
  "actor_rollout_ref.agent.max_response_length=$MAX_RESPONSE_LENGTH"
  "actor_rollout_ref.agent.max_start_length=$MAX_PROMPT_LENGTH"
  "actor_rollout_ref.agent.max_obs_length=$MAX_OBS_LENGTH"
  "actor_rollout_ref.agent.max_turns=$MAX_TURNS"
  "actor_rollout_ref.agent.val_max_turns=$VAL_MAX_TURNS"
  "actor_rollout_ref.agent.mask_observations=$MASK_OBSERVATIONS"
  "actor_rollout_ref.agent.action_stop_tokens=$action_stop_tokens_file"
  "actor_rollout_ref.agent.enable_mtrl=$ENABLE_MTRL"
  "actor_rollout_ref.agent.min_turns=$MIN_TURNS"
  "actor_rollout_ref.agent.max_action_length=$MAX_ACTION_LENGTH"
  "+actor_rollout_ref.agent.retokenization=$RETOKENIZATION"
  "actor_rollout_ref.rollout.tensor_model_parallel_size=$TENSOR_MODEL_PARALLEL_SIZE"
  "actor_rollout_ref.rollout.max_num_batched_tokens=$MAX_NUM_BATCHED_TOKENS"
  "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=$LOG_PROB_MICRO_BATCH_SIZE_PER_GPU"
  "actor_rollout_ref.rollout.enforce_eager=$ENFORCE_EAGER"
  "actor_rollout_ref.rollout.free_cache_engine=True"
  "actor_rollout_ref.rollout.name=vllm"
  "actor_rollout_ref.rollout.gpu_memory_utilization=$GPU_MEMORY_UTILIZATION"
  "actor_rollout_ref.rollout.temperature=$TEMPERATURE"
  "actor_rollout_ref.rollout.top_p=$TOP_P"
  "actor_rollout_ref.rollout.top_k=$TOP_K"
  "actor_rollout_ref.rollout.n=$N_SAMPLES"
  "actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=$USE_DYNAMIC_BSZ"
  "actor_rollout_ref.rollout.max_num_seqs=$MAX_NUM_SEQS"
  "actor_rollout_ref.rollout.mode=$ROLLOUT_MODE"
  "actor_rollout_ref.rollout.enable_prefix_caching=$ENABLE_PREFIX_CACHING"
  "actor_rollout_ref.rollout.agent.num_workers=$AGENT_LOOP_WORKERS"
  "actor_rollout_ref.rollout.val_kwargs.temperature=$VAL_TEMPERATURE"
  "actor_rollout_ref.rollout.val_kwargs.top_p=$VAL_TOP_P"
  "actor_rollout_ref.ref.log_prob_use_dynamic_bsz=$USE_DYNAMIC_BSZ"
  "actor_rollout_ref.ref.fsdp_config.param_offload=$DO_OFFLOAD"
  "actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=$LOG_PROB_MICRO_BATCH_SIZE_PER_GPU"
  "actor_rollout_ref.ref.ulysses_sequence_parallel_size=$ULYSSES_SEQUENCE_PARALLEL_SIZE"
  "critic.optim.lr=1e-5"
  "critic.strategy=fsdp"
  "critic.model.path=$MODEL_PATH"
  "critic.model.fsdp_config.fsdp_size=$FSDP_SIZE"
  "critic.ppo_micro_batch_size_per_gpu=$PPO_MICRO_BATCH_SIZE_PER_GPU"
  "critic.ulysses_sequence_parallel_size=$ULYSSES_SEQUENCE_PARALLEL_SIZE"
  "algorithm.kl_ctrl.kl_coef=$KL_COEF"
  "trainer.logger=$TRAINER_LOGGERS"
  "trainer.project_name=$PROJECT_NAME_WANDB"
  "trainer.experiment_name=$RUN_NAME"
  "trainer.val_before_train=$VAL_BEFORE_TRAIN"
  "trainer.resume_mode=$RESUME_MODE"
  "trainer.default_hdfs_dir=null"
  "trainer.default_local_dir=$DEFAULT_LOCAL_DIR"
  "trainer.rollout_data_dir=$ROLLOUT_DATA_DIR"
  "trainer.validation_data_dir=$VALIDATION_DATA_DIR"
  "trainer.log_val_generations=$LOG_VAL_GENERATIONS"
  "trainer.n_gpus_per_node=$N_GPUS_PER_NODE"
  "trainer.nnodes=$N_NODES"
  "+trainer.remove_previous_ckpt_in_save=True"
  "trainer.max_actor_ckpt_to_keep=2"
  "trainer.max_critic_ckpt_to_keep=2"
  "trainer.save_freq=$SAVE_FREQ"
  "trainer.test_freq=$TEST_FREQ"
  "trainer.total_epochs=$TOTAL_EPOCHS"
  "global_profiler.save_path=$LOG_DIR/profile/$RUN_NAME"
  "+ray_kwargs.ray_init.include_dashboard=False"
  "+ray_kwargs.ray_init._temp_dir=${RAY_TMPDIR:-$LOG_DIR/ray}"
)

if [[ -n "$TRAIN_STEPS" ]]; then
  overrides+=("trainer.total_training_steps=$TRAIN_STEPS")
fi
if [[ -n "$TRAIN_MAX_SAMPLES" ]]; then
  overrides+=("data.train_max_samples=$TRAIN_MAX_SAMPLES")
fi
if [[ -n "$VAL_MAX_SAMPLES" ]]; then
  overrides+=("data.val_max_samples=$VAL_MAX_SAMPLES")
fi
if [[ -n "${RAY_INIT_ADDRESS:-}" ]]; then
  overrides+=("+ray_kwargs.ray_init.address=$RAY_INIT_ADDRESS")
fi

{
  echo "RUN_NAME=$RUN_NAME"
  echo "MODEL_PATH=$MODEL_PATH"
  echo "TRAIN_DATA=$TRAIN_DATA"
  echo "VAL_DATA=$VAL_DATA"
  echo "TOOL_SERVER_URL=$tool_server_url"
  echo "TOOL_WORKERS=$TOOL_WORKERS"
  echo "TOOL_MAX_CONCURRENT_REQUESTS=$TOOL_MAX_CONCURRENT_REQUESTS"
  echo "TOOL_USE_RAY=$TOOL_USE_RAY"
  echo "ENABLE_PREFIX_CACHING=$ENABLE_PREFIX_CACHING"
  echo "CKPT_DIR=$DEFAULT_LOCAL_DIR"
  printf '%s\n' "${overrides[@]}"
} > "$LOG_DIR/${RUN_NAME}.overrides.txt"

if [[ "$PRINT_CONFIG_ONLY" == "1" ]]; then
  cat "$LOG_DIR/${RUN_NAME}.overrides.txt"
  exit 0
fi

trainer_log="$LOG_DIR/${RUN_NAME}.trainer.log"
PYTHONUNBUFFERED=1 "$PYTHON_BIN" -m verl_tool.trainer.main_ppo "${overrides[@]}" 2>&1 | tee "$trainer_log"
