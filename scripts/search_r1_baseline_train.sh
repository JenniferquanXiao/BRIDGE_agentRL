#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv/bin/python}"
MODEL_PATH="${MODEL_PATH:-/data1/sasya/EasyEdit/hugging_cache/Qwen2.5-7B}"
TRAIN_DATA="${TRAIN_DATA:-$ROOT_DIR/data/search_r1/training_data/train.parquet}"
VAL_DATA="${VAL_DATA:-$ROOT_DIR/data/search_r1/training_data/test.parquet}"
LOG_DIR="${LOG_DIR:-$ROOT_DIR/exp_logs/search_r1_repro/baseline}"
CKPT_DIR="${CKPT_DIR:-$LOG_DIR/checkpoints}"
RUN_PROFILE="${RUN_PROFILE:-pilot40}"
RUN_STAMP="${RUN_STAMP:-$(date +%Y%m%d_%H%M%S)}"
RUN_NAME="${RUN_NAME:-search-r1-7b-${RUN_PROFILE}-${RUN_STAMP}}"
DEFAULT_LOCAL_DIR="${DEFAULT_LOCAL_DIR:-$CKPT_DIR/$RUN_NAME}"

RETRIEVER_URL="${RETRIEVER_URL:-http://127.0.0.1:8001/retrieve}"
RETRIEVER_TOPK="${RETRIEVER_TOPK:-3}"
RETRIEVER_TIMEOUT="${RETRIEVER_TIMEOUT:-120}"
TOOL_HOST="${TOOL_HOST:-127.0.0.1}"
TOOL_PORT="${TOOL_PORT:-$(shuf -i 30000-31000 -n 1)}"
TOOL_WORKERS="${TOOL_WORKERS:-8}"
TOOL_MAX_CONCURRENT_REQUESTS="${TOOL_MAX_CONCURRENT_REQUESTS:-256}"
TOOL_REQUEST_TIMEOUT="${TOOL_REQUEST_TIMEOUT:-180}"

TOTAL_EPOCHS="${TOTAL_EPOCHS:-15}"
TRAIN_STEPS="${TRAIN_STEPS:-40}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-256}"
VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-256}"
TRAIN_MAX_SAMPLES="${TRAIN_MAX_SAMPLES:--1}"
VAL_MAX_SAMPLES="${VAL_MAX_SAMPLES:-2048}"
PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE:-64}"
PPO_MICRO_BATCH_SIZE_PER_GPU="${PPO_MICRO_BATCH_SIZE_PER_GPU:-1}"
LOG_PROB_MICRO_BATCH_SIZE_PER_GPU="${LOG_PROB_MICRO_BATCH_SIZE_PER_GPU:-8}"
N_SAMPLES="${N_SAMPLES:-16}"
MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-4096}"
MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-4096}"
MAX_ACTION_LENGTH="${MAX_ACTION_LENGTH:-2048}"
MAX_OBS_LENGTH="${MAX_OBS_LENGTH:-1024}"
PPO_MAX_TOKEN_LEN_PER_GPU="${PPO_MAX_TOKEN_LEN_PER_GPU:-8196}"
TEMPERATURE="${TEMPERATURE:-1.0}"
TOP_P="${TOP_P:-1.0}"
TENSOR_MODEL_PARALLEL_SIZE="${TENSOR_MODEL_PARALLEL_SIZE:-1}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.4}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-256}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-8192}"
AGENT_LOOP_WORKERS="${AGENT_LOOP_WORKERS:-8}"
AGENT_MAX_CONCURRENT_TRAJECTORIES="${AGENT_MAX_CONCURRENT_TRAJECTORIES:-1024}"
AGENT_TOOL_CALL_TIMEOUT="${AGENT_TOOL_CALL_TIMEOUT:-180}"
N_GPUS_PER_NODE="${N_GPUS_PER_NODE:-4}"
N_NODES="${N_NODES:-1}"
SAVE_FREQ="${SAVE_FREQ:-10}"
TEST_FREQ="${TEST_FREQ:-20}"
VAL_BEFORE_TRAIN="${VAL_BEFORE_TRAIN:-True}"
RESUME_MODE="${RESUME_MODE:-auto}"
TRAINER_LOGGERS="${TRAINER_LOGGERS:-['console','file']}"
LOG_VAL_GENERATIONS="${LOG_VAL_GENERATIONS:-16}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export HF_HOME="${HF_HOME:-/data1/sasya/huggingface}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME/transformers}"
export WANDB_MODE="${WANDB_MODE:-offline}"
export WANDB_DIR="${WANDB_DIR:-$LOG_DIR/wandb}"
export WANDB_CACHE_DIR="${WANDB_CACHE_DIR:-$LOG_DIR/wandb-cache}"
export VERL_FILE_LOGGER_ROOT="${VERL_FILE_LOGGER_ROOT:-$LOG_DIR/file_metrics}"
export TENSORBOARD_DIR="${TENSORBOARD_DIR:-$LOG_DIR/tensorboard/$RUN_NAME}"
export NCCL_DEBUG="${NCCL_DEBUG:-INFO}"
export VLLM_USE_V1="${VLLM_USE_V1:-1}"
export RETRIEVER_URL
export RETRIEVER_TOPK
export RETRIEVER_TIMEOUT
export VERL_RUN_ID="$RUN_NAME"

mkdir -p "$LOG_DIR" "$CKPT_DIR" "$WANDB_DIR" "$WANDB_CACHE_DIR" "$VERL_FILE_LOGGER_ROOT"

if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Missing executable PYTHON_BIN=$PYTHON_BIN" >&2
  exit 1
fi

if [[ ! -f "$TRAIN_DATA" ]]; then
  echo "Missing TRAIN_DATA=$TRAIN_DATA" >&2
  exit 1
fi

if [[ ! -f "$VAL_DATA" ]]; then
  echo "Missing VAL_DATA=$VAL_DATA" >&2
  exit 1
fi

if [[ ! -d "$MODEL_PATH" ]]; then
  echo "Missing MODEL_PATH=$MODEL_PATH" >&2
  exit 1
fi

tool_server_url="http://${TOOL_HOST}:${TOOL_PORT}/get_observation"
tool_log="$LOG_DIR/${RUN_NAME}.tool_server.log"
server_pid=""
action_stop_tokens_file="$(mktemp "$LOG_DIR/${RUN_NAME}.action_stop_tokens.XXXXXX")"
print_config_only="${PRINT_CONFIG_ONLY:-0}"

cleanup() {
  if [[ -n "${server_pid:-}" ]]; then
    pkill -9 -P "$server_pid" 2>/dev/null || true
    kill -9 "$server_pid" 2>/dev/null || true
  fi
  rm -f "$action_stop_tokens_file"
}
trap cleanup EXIT

printf '%s' '</search>,</answer>' > "$action_stop_tokens_file"

if [[ "$print_config_only" != "1" ]]; then
  retriever_probe="$LOG_DIR/${RUN_NAME}.retriever_probe.json"
  curl -fsS --max-time 30 -X POST "$RETRIEVER_URL" \
    -H 'Content-Type: application/json' \
    -d '{"queries":["baseline readiness probe"],"topk":1,"return_scores":true}' \
    -o "$retriever_probe"

  "$PYTHON_BIN" -m verl_tool.servers.serve \
    --host "$TOOL_HOST" \
    --port "$TOOL_PORT" \
    --tool_type search_retrieval \
    --workers_per_tool "$TOOL_WORKERS" \
    --max_concurrent_requests "$TOOL_MAX_CONCURRENT_REQUESTS" \
    --request_timeout "$TOOL_REQUEST_TIMEOUT" \
    --log_level info \
    --uvi_workers 1 \
    --router_workers 1 \
    --log_directory "$LOG_DIR/${RUN_NAME}.tool_logs" \
    > "$tool_log" 2>&1 &
  server_pid=$!

  for _ in $(seq 1 60); do
    if curl -fsS --max-time 5 "http://${TOOL_HOST}:${TOOL_PORT}/health" >/dev/null 2>&1; then
      break
    fi
    sleep 2
  done

  curl -fsS --max-time 10 "http://${TOOL_HOST}:${TOOL_PORT}/health" >/dev/null

  tool_probe="$LOG_DIR/${RUN_NAME}.tool_probe.json"
  curl -fsS --max-time 60 -X POST "$tool_server_url" \
    -H 'Content-Type: application/json' \
    -d '{"trajectory_ids":["baseline-probe"],"actions":["<search>Who wrote the novel 1984?</search>"],"extra_fields":[{}]}' \
    -o "$tool_probe"
fi

overrides=(
  "algorithm.adv_estimator=grpo"
  "data.train_files=$TRAIN_DATA"
  "data.val_files=$VAL_DATA"
  "data.train_max_samples=$TRAIN_MAX_SAMPLES"
  "data.val_max_samples=$VAL_MAX_SAMPLES"
  "data.train_batch_size=$TRAIN_BATCH_SIZE"
  "data.val_batch_size=$VAL_BATCH_SIZE"
  "data.max_prompt_length=$MAX_PROMPT_LENGTH"
  "data.max_response_length=$MAX_RESPONSE_LENGTH"
  "data.truncation=right"
  "data.shuffle=True"
  "data.validation_shuffle=False"
  "data.seed=1"
  "reward_model.reward_manager=search_r1_qa_em"
  "reward_model.launch_reward_fn_async=True"
  "actor_rollout_ref.model.path=$MODEL_PATH"
  "actor_rollout_ref.model.enable_gradient_checkpointing=True"
  "actor_rollout_ref.model.use_remove_padding=True"
  "actor_rollout_ref.model.trust_remote_code=True"
  "actor_rollout_ref.actor.optim.lr=1e-6"
  "actor_rollout_ref.actor.optim.lr_warmup_steps=10"
  "actor_rollout_ref.actor.checkpoint.save_contents=['model','optimizer','extra','hf_model']"
  "actor_rollout_ref.actor.ppo_mini_batch_size=$PPO_MINI_BATCH_SIZE"
  "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=$PPO_MICRO_BATCH_SIZE_PER_GPU"
  "actor_rollout_ref.actor.use_dynamic_bsz=True"
  "actor_rollout_ref.actor.use_kl_loss=True"
  "actor_rollout_ref.actor.strategy=fsdp"
  "actor_rollout_ref.actor.kl_loss_coef=0.0001"
  "actor_rollout_ref.actor.kl_loss_type=low_var_kl"
  "actor_rollout_ref.actor.entropy_coeff=0"
  "actor_rollout_ref.actor.fsdp_config.param_offload=True"
  "actor_rollout_ref.actor.fsdp_config.optimizer_offload=True"
  "actor_rollout_ref.actor.fsdp_config.fsdp_size=-1"
  "actor_rollout_ref.actor.ulysses_sequence_parallel_size=1"
  "actor_rollout_ref.actor.ppo_max_token_len_per_gpu=$PPO_MAX_TOKEN_LEN_PER_GPU"
  "actor_rollout_ref.agent.enable_agent=True"
  "actor_rollout_ref.agent.tool_server_url=$tool_server_url"
  "actor_rollout_ref.agent.max_prompt_length=$MAX_PROMPT_LENGTH"
  "actor_rollout_ref.agent.max_response_length=$MAX_RESPONSE_LENGTH"
  "actor_rollout_ref.agent.max_start_length=$MAX_PROMPT_LENGTH"
  "actor_rollout_ref.agent.max_obs_length=$MAX_OBS_LENGTH"
  "actor_rollout_ref.agent.max_turns=2"
  "actor_rollout_ref.agent.val_max_turns=2"
  "actor_rollout_ref.agent.additional_eos_token_ids=[151645]"
  "actor_rollout_ref.agent.mask_observations=True"
  "actor_rollout_ref.agent.action_stop_tokens=$action_stop_tokens_file"
  "actor_rollout_ref.agent.enable_mtrl=False"
  "actor_rollout_ref.agent.max_action_length=$MAX_ACTION_LENGTH"
  "actor_rollout_ref.agent.tool_call_timeout=$AGENT_TOOL_CALL_TIMEOUT"
  "actor_rollout_ref.agent.max_concurrent_trajectories=$AGENT_MAX_CONCURRENT_TRAJECTORIES"
  "actor_rollout_ref.rollout.tensor_model_parallel_size=$TENSOR_MODEL_PARALLEL_SIZE"
  "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=$LOG_PROB_MICRO_BATCH_SIZE_PER_GPU"
  "actor_rollout_ref.rollout.enforce_eager=False"
  "actor_rollout_ref.rollout.free_cache_engine=True"
  "actor_rollout_ref.rollout.name=vllm"
  "actor_rollout_ref.rollout.gpu_memory_utilization=$GPU_MEMORY_UTILIZATION"
  "actor_rollout_ref.rollout.temperature=$TEMPERATURE"
  "actor_rollout_ref.rollout.top_p=$TOP_P"
  "actor_rollout_ref.rollout.top_k=-1"
  "actor_rollout_ref.rollout.n=$N_SAMPLES"
  "actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True"
  "actor_rollout_ref.rollout.max_num_seqs=$MAX_NUM_SEQS"
  "actor_rollout_ref.rollout.max_num_batched_tokens=$MAX_NUM_BATCHED_TOKENS"
  "actor_rollout_ref.rollout.mode=async"
  "actor_rollout_ref.rollout.agent.num_workers=$AGENT_LOOP_WORKERS"
  "actor_rollout_ref.rollout.val_kwargs.temperature=0.0"
  "actor_rollout_ref.rollout.val_kwargs.top_p=1.0"
  "actor_rollout_ref.rollout.val_kwargs.top_k=-1"
  "actor_rollout_ref.rollout.val_kwargs.n=1"
  "actor_rollout_ref.rollout.val_kwargs.do_sample=False"
  "actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True"
  "actor_rollout_ref.ref.fsdp_config.param_offload=True"
  "actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=$LOG_PROB_MICRO_BATCH_SIZE_PER_GPU"
  "actor_rollout_ref.ref.ulysses_sequence_parallel_size=1"
  "critic.optim.lr=1e-5"
  "critic.strategy=fsdp"
  "critic.model.path=$MODEL_PATH"
  "critic.model.fsdp_config.fsdp_size=-1"
  "critic.ppo_micro_batch_size_per_gpu=$PPO_MICRO_BATCH_SIZE_PER_GPU"
  "critic.ulysses_sequence_parallel_size=1"
  "algorithm.kl_ctrl.kl_coef=0"
  "trainer.logger=$TRAINER_LOGGERS"
  "trainer.project_name=search_r1_baseline"
  "trainer.experiment_name=$RUN_NAME"
  "trainer.val_before_train=$VAL_BEFORE_TRAIN"
  "trainer.resume_mode=$RESUME_MODE"
  "trainer.default_hdfs_dir=null"
  "trainer.default_local_dir=$DEFAULT_LOCAL_DIR"
  "trainer.validation_data_dir=$LOG_DIR/trajectory_dumps/$RUN_NAME/validation"
  "trainer.log_val_generations=$LOG_VAL_GENERATIONS"
  "trainer.n_gpus_per_node=$N_GPUS_PER_NODE"
  "trainer.nnodes=$N_NODES"
  "+trainer.remove_previous_ckpt_in_save=True"
  "trainer.max_actor_ckpt_to_keep=2"
  "trainer.max_critic_ckpt_to_keep=2"
  "trainer.esi_redundant_time=1800"
  "trainer.save_freq=$SAVE_FREQ"
  "trainer.test_freq=$TEST_FREQ"
  "trainer.total_epochs=$TOTAL_EPOCHS"
  "trainer.total_training_steps=$TRAIN_STEPS"
  "global_profiler.save_path=$LOG_DIR/profile/$RUN_NAME"
  "+ray_kwargs.ray_init.include_dashboard=False"
  "+ray_kwargs.ray_init._temp_dir=${RAY_TMPDIR:-$LOG_DIR/ray}"
)

if [[ -n "${RAY_INIT_ADDRESS:-}" ]]; then
  overrides+=("+ray_kwargs.ray_init.address=$RAY_INIT_ADDRESS")
fi

{
  echo "RUN_NAME=$RUN_NAME"
  echo "MODEL_PATH=$MODEL_PATH"
  echo "TRAIN_DATA=$TRAIN_DATA"
  echo "VAL_DATA=$VAL_DATA"
  echo "RETRIEVER_URL=$RETRIEVER_URL"
  echo "TOOL_SERVER_URL=$tool_server_url"
  echo "CKPT_DIR=$DEFAULT_LOCAL_DIR"
  printf '%s\n' "${overrides[@]}"
} > "$LOG_DIR/${RUN_NAME}.overrides.txt"

if [[ "$print_config_only" == "1" ]]; then
  cat "$LOG_DIR/${RUN_NAME}.overrides.txt"
  exit 0
fi

trainer_log="$LOG_DIR/${RUN_NAME}.trainer.log"
PYTHONUNBUFFERED=1 "$PYTHON_BIN" -m verl_tool.trainer.main_ppo "${overrides[@]}" 2>&1 | tee "$trainer_log"
