#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv/bin/python}"
DATA_DIR="${DATA_DIR:-$ROOT_DIR/data/deepsearch}"
MODEL_PATH="${MODEL_PATH:-Qwen/Qwen3-8B}"
TRAIN_DATA="${TRAIN_DATA:-$DATA_DIR/hard_search_1k.parquet}"
VAL_DATA="${VAL_DATA:-[$DATA_DIR/gaia_test.parquet,$DATA_DIR/hle_test.parquet,$DATA_DIR/webwalker_test.parquet,$DATA_DIR/xbench_test.parquet]}"
LOG_DIR="${LOG_DIR:-$ROOT_DIR/exp_logs/deepsearch_repro/runs}"
CKPT_DIR="${CKPT_DIR:-$LOG_DIR/checkpoints}"
RUN_PROFILE="${RUN_PROFILE:-official100}"
RUN_STAMP="${RUN_STAMP:-$(date +%Y%m%d_%H%M%S)}"
RUN_NAME="${RUN_NAME:-deepsearch-qwen3-8b-${RUN_PROFILE}-${RUN_STAMP}}"

TOOL_HOST="${TOOL_HOST:-127.0.0.1}"
TOOL_PORT="${TOOL_PORT:-$(shuf -i 30000-31000 -n 1)}"
TOOL_TYPE="${TOOL_TYPE:-google_search,ipython_code}"
TOOL_WORKERS="${TOOL_WORKERS:-512}"
TOOL_MAX_CONCURRENT_REQUESTS="${TOOL_MAX_CONCURRENT_REQUESTS:-1024}"
TOOL_THREAD_POOL_SIZE="${TOOL_THREAD_POOL_SIZE:-}"
TOOL_REQUEST_TIMEOUT="${TOOL_REQUEST_TIMEOUT:-}"
TOOL_USE_RAY="${TOOL_USE_RAY:-False}"
TOOL_RAY_ADDRESS="${TOOL_RAY_ADDRESS:-}"
TOOL_LOG_INTERVAL="${TOOL_LOG_INTERVAL:-30}"
PROBE_TOOL_SERVER="${PROBE_TOOL_SERVER:-1}"
DEEPSEARCH_REQUIRE_LIVE_SERPER="${DEEPSEARCH_REQUIRE_LIVE_SERPER:-0}"
DEEPSEARCH_PROBE_LIVE_SERPER="${DEEPSEARCH_PROBE_LIVE_SERPER:-$DEEPSEARCH_REQUIRE_LIVE_SERPER}"

TOTAL_EPOCHS="${TOTAL_EPOCHS:-10}"
TRAIN_STEPS="${TRAIN_STEPS:-100}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-128}"
VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-1024}"
TRAIN_MAX_SAMPLES="${TRAIN_MAX_SAMPLES:--1}"
VAL_MAX_SAMPLES="${VAL_MAX_SAMPLES:--1}"
PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE:-128}"
PPO_MICRO_BATCH_SIZE_PER_GPU="${PPO_MICRO_BATCH_SIZE_PER_GPU:-1}"
LOG_PROB_MICRO_BATCH_SIZE_PER_GPU="${LOG_PROB_MICRO_BATCH_SIZE_PER_GPU:-8}"
N_SAMPLES="${N_SAMPLES:-16}"
MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-2048}"
MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-8196}"
MAX_ACTION_LENGTH="${MAX_ACTION_LENGTH:-8196}"
MAX_OBS_LENGTH="${MAX_OBS_LENGTH:-4096}"
MAX_TURNS="${MAX_TURNS:-5}"
VAL_MAX_TURNS="${VAL_MAX_TURNS:-0}"
TEMPERATURE="${TEMPERATURE:-1.0}"
TOP_P="${TOP_P:-1.0}"
TOP_K="${TOP_K:--1}"
TENSOR_MODEL_PARALLEL_SIZE="${TENSOR_MODEL_PARALLEL_SIZE:-1}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.6}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-512}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-16384}"
ENFORCE_EAGER="${ENFORCE_EAGER:-False}"
AGENT_LOOP_WORKERS="${AGENT_LOOP_WORKERS:-8}"
AGENT_MAX_CONCURRENT_TRAJECTORIES="${AGENT_MAX_CONCURRENT_TRAJECTORIES:-1024}"
AGENT_TOOL_CALL_TIMEOUT="${AGENT_TOOL_CALL_TIMEOUT:-120}"
LR="${LR:-1e-6}"
KL_LOSS_COEF="${KL_LOSS_COEF:-0.0}"
KL_COEF="${KL_COEF:-0}"
ENTROPY_COEFF="${ENTROPY_COEFF:-0}"
KL_LOSS_TYPE="${KL_LOSS_TYPE:-low_var_kl}"
DO_OFFLOAD="${DO_OFFLOAD:-True}"
USE_DYNAMIC_BSZ="${USE_DYNAMIC_BSZ:-True}"
ULYSSES_SEQUENCE_PARALLEL_SIZE="${ULYSSES_SEQUENCE_PARALLEL_SIZE:-1}"
FSDP_SIZE="${FSDP_SIZE:--1}"
MASK_OBSERVATIONS="${MASK_OBSERVATIONS:-True}"
ENABLE_MTRL="${ENABLE_MTRL:-False}"
N_GPUS_PER_NODE="${N_GPUS_PER_NODE:-8}"
N_NODES="${N_NODES:-1}"
SAVE_FREQ="${SAVE_FREQ:-10}"
TEST_FREQ="${TEST_FREQ:-10}"
VAL_BEFORE_TRAIN="${VAL_BEFORE_TRAIN:-True}"
RESUME_MODE="${RESUME_MODE:-auto}"
TRAINER_LOGGERS="${TRAINER_LOGGERS:-['console','file','wandb']}"
PROJECT_NAME_WANDB="${PROJECT_NAME_WANDB:-deepsearch}"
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
export SERPER_API_KEY="${SERPER_API_KEY:-cache-only-dummy}"
export GOOGLE_SEARCH_CACHE_FILE="${GOOGLE_SEARCH_CACHE_FILE:-$HOME/.verl_cache/google_search_basic_cache.jsonl}"
export GOOGLE_SEARCH_CACHE_SIZE="${GOOGLE_SEARCH_CACHE_SIZE:-250000}"
export GOOGLE_SEARCH_CACHE_TTL="${GOOGLE_SEARCH_CACHE_TTL:-0}"
export VERL_RUN_ID="$RUN_NAME"

mkdir -p "$LOG_DIR" "$CKPT_DIR" "$WANDB_DIR" "$WANDB_CACHE_DIR" "$WANDB_DATA_DIR" \
  "$WANDB_ARTIFACT_DIR" "$VERL_FILE_LOGGER_ROOT" "$DEFAULT_LOCAL_DIR" \
  "$LOG_DIR/trajectory_dumps/$RUN_NAME" "$LOG_DIR/profile"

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

if [[ "$DEEPSEARCH_REQUIRE_LIVE_SERPER" == "1" && "$SERPER_API_KEY" == "cache-only-dummy" ]]; then
  echo "DeepSearch formal runs require a real SERPER_API_KEY; cache-only-dummy would turn cache misses into 403 Unauthorized search results." >&2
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

printf '%s' '</python>,</search>' > "$action_stop_tokens_file"

if [[ "$PRINT_CONFIG_ONLY" != "1" ]]; then
  if [[ "$DEEPSEARCH_PROBE_LIVE_SERPER" == "1" ]]; then
    "$PYTHON_BIN" - <<'PY'
import os
import requests

api_key = os.environ.get("SERPER_API_KEY")
if not api_key or api_key == "cache-only-dummy":
    raise SystemExit("SERPER_API_KEY is missing or cache-only-dummy")

response = requests.post(
    "https://google.serper.dev/search",
    headers={"X-API-KEY": api_key, "Content-Type": "application/json"},
    json={"q": "OpenAI official website", "num": 3},
    timeout=30,
)
if response.status_code != 200:
    raise SystemExit(f"Serper live probe failed: HTTP {response.status_code}: {response.text[:200]}")
data = response.json()
if not data.get("organic"):
    raise SystemExit(f"Serper live probe returned no organic results: {response.text[:200]}")
print("Serper live probe ok")
PY
  fi

  tool_args=(
    -m verl_tool.servers.tool_server
    --host "$TOOL_HOST"
    --port "$TOOL_PORT"
    --tool_type "$TOOL_TYPE"
    --workers_per_tool "$TOOL_WORKERS"
    --max_concurrent_requests "$TOOL_MAX_CONCURRENT_REQUESTS"
    --use_ray "$TOOL_USE_RAY"
    --log_level info
    --log_interval "$TOOL_LOG_INTERVAL"
  )
  if [[ -n "$TOOL_THREAD_POOL_SIZE" ]]; then
    tool_args+=(--thread_pool_size "$TOOL_THREAD_POOL_SIZE")
  fi
  if [[ -n "$TOOL_REQUEST_TIMEOUT" ]]; then
    tool_args+=(--request_timeout "$TOOL_REQUEST_TIMEOUT")
  fi

  if [[ -n "$TOOL_RAY_ADDRESS" ]]; then
    RAY_ADDRESS="$TOOL_RAY_ADDRESS" "$PYTHON_BIN" "${tool_args[@]}" > "$tool_log" 2>&1 &
  else
    "$PYTHON_BIN" "${tool_args[@]}" > "$tool_log" 2>&1 &
  fi
  server_pid=$!

  for _ in $(seq 1 180); do
    if curl -fsS --max-time 5 "http://${TOOL_HOST}:${TOOL_PORT}/health" >/dev/null 2>&1; then
      break
    fi
    sleep 2
  done
  curl -fsS --max-time 10 "http://${TOOL_HOST}:${TOOL_PORT}/health" > "$LOG_DIR/${RUN_NAME}.tool_health.json"

  if [[ "$PROBE_TOOL_SERVER" == "1" ]]; then
    "$PYTHON_BIN" - "$tool_server_url" "$GOOGLE_SEARCH_CACHE_FILE" "$LOG_DIR" "$RUN_NAME" <<'PY'
import json
import sys
from pathlib import Path

import requests

tool_url = sys.argv[1]
cache_path = Path(sys.argv[2])
log_dir = Path(sys.argv[3])
run_name = sys.argv[4]

cache_items = []
with cache_path.open("r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if line:
            cache_items.append(json.loads(line))
if not cache_items:
    raise SystemExit(f"empty search cache: {cache_path}")

indices = sorted({0, len(cache_items) // 2, len(cache_items) - 1})
queries = [cache_items[i]["query"] for i in indices]

search_payload = {
    "trajectory_ids": [f"{run_name}-probe-search-{i}" for i, _ in enumerate(queries)],
    "actions": [f"<search>{query}</search>" for query in queries],
    "extra_fields": [{"timeout": 10} for _ in queries],
}
search_response = requests.post(tool_url, json=search_payload, timeout=180)
log_dir.joinpath(f"{run_name}.search_tool_probe.json").write_text(search_response.text, encoding="utf-8")
search_response.raise_for_status()
search_data = search_response.json()
for query, valid, observation in zip(queries, search_data["valids"], search_data["observations"]):
    assert valid is True, search_data
    assert "Search failed" not in observation, {"query": query, "observation": observation[:500]}
    assert "**Page" in observation or "**Web Page" in observation, {"query": query, "observation": observation[:500]}

python_payload = {
    "trajectory_ids": [f"{run_name}-probe-python"],
    "actions": ["<python>print(2+2)</python>"],
    "extra_fields": [{}],
}
python_response = requests.post(tool_url, json=python_payload, timeout=180)
log_dir.joinpath(f"{run_name}.ipython_tool_probe.json").write_text(python_response.text, encoding="utf-8")
python_response.raise_for_status()
python_data = python_response.json()
assert python_data["valids"][0] is True, python_data
assert "4" in str(python_data["observations"][0]), python_data
print(json.dumps({"queries": queries, "search_valid": True, "python_valid": True}, ensure_ascii=False))
PY
  fi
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
  "reward_model.reward_manager=deepsearch"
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
  "actor_rollout_ref.actor.use_kl_loss=True"
  "actor_rollout_ref.actor.strategy=fsdp"
  "actor_rollout_ref.actor.kl_loss_coef=$KL_LOSS_COEF"
  "actor_rollout_ref.actor.kl_loss_type=$KL_LOSS_TYPE"
  "actor_rollout_ref.actor.entropy_coeff=$ENTROPY_COEFF"
  "actor_rollout_ref.actor.fsdp_config.param_offload=$DO_OFFLOAD"
  "actor_rollout_ref.actor.fsdp_config.optimizer_offload=$DO_OFFLOAD"
  "actor_rollout_ref.actor.fsdp_config.fsdp_size=$FSDP_SIZE"
  "actor_rollout_ref.actor.ulysses_sequence_parallel_size=$ULYSSES_SEQUENCE_PARALLEL_SIZE"
  "actor_rollout_ref.agent.enable_agent=True"
  "actor_rollout_ref.agent.tool_server_url=$tool_server_url"
  "actor_rollout_ref.agent.max_prompt_length=$MAX_PROMPT_LENGTH"
  "actor_rollout_ref.agent.max_response_length=$MAX_RESPONSE_LENGTH"
  "actor_rollout_ref.agent.max_start_length=$MAX_PROMPT_LENGTH"
  "actor_rollout_ref.agent.max_obs_length=$MAX_OBS_LENGTH"
  "actor_rollout_ref.agent.max_turns=$MAX_TURNS"
  "actor_rollout_ref.agent.val_max_turns=$VAL_MAX_TURNS"
  "actor_rollout_ref.agent.additional_eos_token_ids=[151645]"
  "actor_rollout_ref.agent.mask_observations=$MASK_OBSERVATIONS"
  "actor_rollout_ref.agent.action_stop_tokens=$action_stop_tokens_file"
  "actor_rollout_ref.agent.enable_mtrl=$ENABLE_MTRL"
  "actor_rollout_ref.agent.max_action_length=$MAX_ACTION_LENGTH"
  "actor_rollout_ref.agent.tool_call_timeout=$AGENT_TOOL_CALL_TIMEOUT"
  "actor_rollout_ref.agent.max_concurrent_trajectories=$AGENT_MAX_CONCURRENT_TRAJECTORIES"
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
  "actor_rollout_ref.rollout.mode=async"
  "actor_rollout_ref.rollout.agent.num_workers=$AGENT_LOOP_WORKERS"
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
  echo "TOOL_SERVER_URL=$tool_server_url"
  echo "TOOL_TYPE=$TOOL_TYPE"
  echo "TOOL_WORKERS=$TOOL_WORKERS"
  echo "TOOL_MAX_CONCURRENT_REQUESTS=$TOOL_MAX_CONCURRENT_REQUESTS"
  echo "TOOL_USE_RAY=$TOOL_USE_RAY"
  echo "TOOL_RAY_ADDRESS=$TOOL_RAY_ADDRESS"
  echo "DEEPSEARCH_REQUIRE_LIVE_SERPER=$DEEPSEARCH_REQUIRE_LIVE_SERPER"
  echo "DEEPSEARCH_PROBE_LIVE_SERPER=$DEEPSEARCH_PROBE_LIVE_SERPER"
  echo "GOOGLE_SEARCH_CACHE_FILE=$GOOGLE_SEARCH_CACHE_FILE"
  echo "GOOGLE_SEARCH_CACHE_SIZE=$GOOGLE_SEARCH_CACHE_SIZE"
  echo "GOOGLE_SEARCH_CACHE_TTL=$GOOGLE_SEARCH_CACHE_TTL"
  echo "CKPT_DIR=$DEFAULT_LOCAL_DIR"
  printf '%s\n' "${overrides[@]}"
} > "$LOG_DIR/${RUN_NAME}.overrides.txt"

if [[ "$PRINT_CONFIG_ONLY" == "1" ]]; then
  cat "$LOG_DIR/${RUN_NAME}.overrides.txt"
  exit 0
fi

trainer_log="$LOG_DIR/${RUN_NAME}.trainer.log"
PYTHONUNBUFFERED=1 "$PYTHON_BIN" -m verl_tool.trainer.main_ppo "${overrides[@]}" 2>&1 | tee "$trainer_log"
