#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv/bin/python}"
MODEL_PATH="${MODEL_PATH:-/data1/sasya/EasyEdit/hugging_cache/Qwen2.5-7B}"
TRAIN_DATA="${TRAIN_DATA:-$ROOT_DIR/data/search_r1/training_data/train.parquet}"
VAL_DATA="${VAL_DATA:-$ROOT_DIR/data/search_r1/training_data/test.parquet}"
LOG_DIR="${LOG_DIR:-$ROOT_DIR/exp_logs/search_r1_repro}"
RUN_STAMP="${RUN_STAMP:-$(date +%Y%m%d_%H%M%S)}"
RUN_NAME="${RUN_NAME:-local-smoke-search-r1-7b-${RUN_STAMP}}"

RETRIEVER_URL="${RETRIEVER_URL:-http://127.0.0.1:8001/retrieve}"
RETRIEVER_TOPK="${RETRIEVER_TOPK:-3}"
RETRIEVER_TIMEOUT="${RETRIEVER_TIMEOUT:-120}"
TOOL_HOST="${TOOL_HOST:-127.0.0.1}"
TOOL_PORT="${TOOL_PORT:-$(shuf -i 30000-31000 -n 1)}"
TOOL_WORKERS="${TOOL_WORKERS:-2}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export HF_HOME="${HF_HOME:-/data1/sasya/huggingface}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME/transformers}"
export WANDB_MODE="${WANDB_MODE:-offline}"
export WANDB_DIR="${WANDB_DIR:-$LOG_DIR/wandb}"
export WANDB_CACHE_DIR="${WANDB_CACHE_DIR:-$LOG_DIR/wandb-cache}"
export NCCL_DEBUG="${NCCL_DEBUG:-INFO}"
export VLLM_USE_V1="${VLLM_USE_V1:-1}"
export RETRIEVER_URL
export RETRIEVER_TOPK
export RETRIEVER_TIMEOUT
export VERL_RUN_ID="$RUN_NAME"

mkdir -p "$LOG_DIR" "$WANDB_DIR" "$WANDB_CACHE_DIR"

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

retriever_probe="$LOG_DIR/${RUN_NAME}.retriever_probe.json"
curl -sS --max-time 30 -X POST "$RETRIEVER_URL" \
  -H 'Content-Type: application/json' \
  -d '{"queries":["smoke test query"],"topk":1,"return_scores":true}' \
  -o "$retriever_probe"

tool_server_url="http://${TOOL_HOST}:${TOOL_PORT}/get_observation"
tool_log="$LOG_DIR/${RUN_NAME}.tool_server.log"
server_pid=""
action_stop_tokens_file="$(mktemp "$LOG_DIR/${RUN_NAME}.action_stop_tokens.XXXXXX")"

cleanup() {
  if [[ -n "${server_pid:-}" ]]; then
    pkill -9 -P "$server_pid" 2>/dev/null || true
    kill -9 "$server_pid" 2>/dev/null || true
  fi
  rm -f "$action_stop_tokens_file"
}
trap cleanup EXIT

printf '%s' '</search>,</answer>' > "$action_stop_tokens_file"

"$PYTHON_BIN" -m verl_tool.servers.serve \
  --host "$TOOL_HOST" \
  --port "$TOOL_PORT" \
  --tool_type search_retrieval \
  --workers_per_tool "$TOOL_WORKERS" \
  --max_concurrent_requests 32 \
  --request_timeout 180 \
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
curl -sS --max-time 60 -X POST "$tool_server_url" \
  -H 'Content-Type: application/json' \
  -d '{"trajectory_ids":["local-smoke-probe"],"actions":["<search>Who wrote the novel 1984?</search>"],"extra_fields":[{}]}' \
  -o "$tool_probe"

overrides=(
  "algorithm.adv_estimator=grpo"
  "data.train_files=$TRAIN_DATA"
  "data.val_files=$VAL_DATA"
  "data.train_batch_size=4"
  "data.val_batch_size=4"
  "data.max_prompt_length=2048"
  "data.max_response_length=512"
  "data.truncation=right"
  "reward_model.reward_manager=search_r1_qa_em"
  "reward_model.launch_reward_fn_async=True"
  "actor_rollout_ref.model.path=$MODEL_PATH"
  "actor_rollout_ref.model.enable_gradient_checkpointing=True"
  "actor_rollout_ref.model.use_remove_padding=True"
  "actor_rollout_ref.model.trust_remote_code=True"
  "actor_rollout_ref.actor.optim.lr=1e-6"
  "actor_rollout_ref.actor.optim.lr_warmup_steps=1"
  "actor_rollout_ref.actor.checkpoint.save_contents=['model','optimizer','extra','hf_model']"
  "actor_rollout_ref.actor.ppo_mini_batch_size=4"
  "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1"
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
  "actor_rollout_ref.actor.ppo_max_token_len_per_gpu=4096"
  "actor_rollout_ref.agent.enable_agent=True"
  "actor_rollout_ref.agent.tool_server_url=$tool_server_url"
  "actor_rollout_ref.agent.max_prompt_length=2048"
  "actor_rollout_ref.agent.max_response_length=512"
  "actor_rollout_ref.agent.max_start_length=2048"
  "actor_rollout_ref.agent.max_obs_length=512"
  "actor_rollout_ref.agent.max_turns=2"
  "actor_rollout_ref.agent.additional_eos_token_ids=[151645]"
  "actor_rollout_ref.agent.mask_observations=True"
  "actor_rollout_ref.agent.action_stop_tokens=$action_stop_tokens_file"
  "actor_rollout_ref.agent.enable_mtrl=False"
  "actor_rollout_ref.agent.max_action_length=512"
  "actor_rollout_ref.rollout.tensor_model_parallel_size=1"
  "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1"
  "actor_rollout_ref.rollout.enforce_eager=False"
  "actor_rollout_ref.rollout.free_cache_engine=True"
  "actor_rollout_ref.rollout.name=vllm"
  "actor_rollout_ref.rollout.gpu_memory_utilization=0.4"
  "actor_rollout_ref.rollout.temperature=1.0"
  "actor_rollout_ref.rollout.top_p=1.0"
  "actor_rollout_ref.rollout.top_k=-1"
  "actor_rollout_ref.rollout.n=2"
  "actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True"
  "actor_rollout_ref.rollout.max_num_seqs=16"
  "actor_rollout_ref.rollout.mode=async"
  "actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True"
  "actor_rollout_ref.ref.fsdp_config.param_offload=True"
  "actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1"
  "actor_rollout_ref.ref.ulysses_sequence_parallel_size=1"
  "critic.optim.lr=1e-5"
  "critic.strategy=fsdp"
  "critic.model.path=$MODEL_PATH"
  "critic.model.fsdp_config.fsdp_size=-1"
  "critic.ppo_micro_batch_size_per_gpu=1"
  "critic.ulysses_sequence_parallel_size=1"
  "algorithm.kl_ctrl.kl_coef=0"
  "trainer.logger=['console']"
  "trainer.project_name=search_r1_smoke"
  "trainer.experiment_name=$RUN_NAME"
  "trainer.val_before_train=False"
  "trainer.resume_mode=disable"
  "trainer.default_hdfs_dir=null"
  "trainer.default_local_dir=$LOG_DIR/local_smoke_ckpt/$RUN_NAME"
  "global_profiler.save_path=$LOG_DIR/profile/$RUN_NAME"
  "trainer.validation_data_dir=$LOG_DIR/trajectory_dumps/$RUN_NAME/validation"
  "trainer.n_gpus_per_node=4"
  "trainer.nnodes=1"
  "+trainer.remove_previous_ckpt_in_save=True"
  "trainer.save_freq=-1"
  "trainer.test_freq=-1"
  "trainer.total_epochs=1"
  "trainer.total_training_steps=1"
  "+ray_kwargs.ray_init.include_dashboard=False"
  "+ray_kwargs.ray_init._temp_dir=${RAY_TMPDIR:-$LOG_DIR/ray}"
)

PYTHONUNBUFFERED=1 "$PYTHON_BIN" -m verl_tool.trainer.main_ppo "${overrides[@]}"
