#!/bin/bash
#$ -cwd
#$ -N ds8b_smoke_g1
#$ -l gpu_1=1
#$ -l h_rt=4:00:00
#$ -j y
#$ -o /gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/deepsearch_smoke8b_gpu1.$JOB_ID.log

set -euo pipefail
set -x

module purge
module load cuda/12.8.0
module load nccl/2.29.3
module load miniconda/24.1.2
eval "$(/apps/t4/rhel9/free/miniconda/24.1.2/bin/conda shell.bash hook)"

export PROJECT_NAME=selective-agentRL
export WORK=/work/1/ua04001
export REPO_ROOT=$WORK/projects/$PROJECT_NAME
export BS_ROOT=/gs/bs/tga-digitaltwin/sasya/$PROJECT_NAME
export LOG_ROOT=$BS_ROOT/logs
export OUT_ROOT=$BS_ROOT/outputs
export DATA_ROOT=$BS_ROOT/data
export CKPT_ROOT=$BS_ROOT/checkpoints
export HF_HOME=/gs/bs/tga-digitaltwin/sasya/hf-cache
export HF_HUB_CACHE=$HF_HOME/hub
export HF_DATASETS_CACHE=$HF_HOME/datasets
export TRANSFORMERS_CACHE=$HF_HOME/transformers
export TORCH_HOME=$HF_HOME/torch
export HF_HUB_DOWNLOAD_TIMEOUT="${HF_HUB_DOWNLOAD_TIMEOUT:-120}"
export CONDA_ENVS_PATH=$WORK/conda/envs
export CONDA_PKGS_DIRS=$WORK/conda/pkgs
export PIP_CACHE_DIR=$WORK/pip-cache
export JOB_TMP=${T4TMPDIR:-/tmp}
export TMPDIR=$JOB_TMP
export RAY_TMPDIR=$JOB_TMP/train_ray
export TOOL_RAY_TMPDIR=$JOB_TMP/tool_ray
export PYTHONNOUSERSITE=1
export RAY_ENABLE_UV_RUN_RUNTIME_ENV=0
export WANDB_MODE="${WANDB_MODE:-offline}"
export WANDB_DIR="$BS_ROOT/wandb"
export WANDB_CACHE_DIR="$BS_ROOT/wandb-cache"
export VERL_FILE_LOGGER_ROOT="$LOG_ROOT/deepsearch_smoke8b/file_metrics"
export NCCL_DEBUG="${NCCL_DEBUG:-INFO}"
export VLLM_USE_V1=1
export SERPER_API_KEY="${SERPER_API_KEY:-cache-only-dummy}"
export HYDRA_FULL_ERROR=1

mkdir -p \
  "$LOG_ROOT/deepsearch_smoke8b" "$OUT_ROOT" "$DATA_ROOT/deepsearch" "$CKPT_ROOT/deepsearch_smoke8b" \
  "$HF_HOME" "$HF_HUB_CACHE" "$HF_DATASETS_CACHE" "$TRANSFORMERS_CACHE" "$TORCH_HOME" \
  "$CONDA_ENVS_PATH" "$CONDA_PKGS_DIRS" "$PIP_CACHE_DIR" "$RAY_TMPDIR" "$TOOL_RAY_TMPDIR" \
  "$WANDB_DIR" "$WANDB_CACHE_DIR" "$VERL_FILE_LOGGER_ROOT" "$HOME/.verl_cache" "$REPO_ROOT/data"

cd "$REPO_ROOT"

echo "JOB_ID=${JOB_ID:-manual}"
hostname
date
echo "PE_HOSTFILE=${PE_HOSTFILE:-}"
test -n "${PE_HOSTFILE:-}" && cat "$PE_HOSTFILE"
echo "T4TMPDIR=${T4TMPDIR:-}"
nvidia-smi
git rev-parse HEAD 2>/dev/null || true

ln -sfn "$DATA_ROOT/deepsearch" "$REPO_ROOT/data/deepsearch"

train_data="$DATA_ROOT/deepsearch/hard_search_1k.parquet"
val_data="$DATA_ROOT/deepsearch/gaia_test.parquet"
test -f "$train_data"
test -f "$val_data"
test -s "$HOME/.verl_cache/google_search_basic_cache.jsonl"

conda activate "$CONDA_ENVS_PATH/verltool"
export VERLTOOL_RAY_HIDEPID_COMPAT="${VERLTOOL_RAY_HIDEPID_COMPAT:-1}"
export PYTHONPATH="$REPO_ROOT/scripts/ray_hidepid_compat:$REPO_ROOT:${PYTHONPATH:-}"

python - <<'PY'
import torch, transformers, ray, vllm
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.device_count())
print("transformers", transformers.__version__)
print("ray", ray.__version__)
print("vllm", vllm.__version__)
PY

model_input="${MODEL_ID:-Qwen/Qwen3-8B}"
model_slug="$(echo "$model_input" | tr '/[:upper:]' '_[:lower:]')"
model_path_record="$LOG_ROOT/deepsearch_smoke8b/model_path.${JOB_ID:-manual}.txt"
MODEL_ID="$model_input" python - <<'PY' > "$model_path_record"
import os
from huggingface_hub import snapshot_download

repo_id = os.environ["MODEL_ID"]
revision = os.environ.get("MODEL_REVISION") or None
cache_dir = os.environ.get("HF_HUB_CACHE")
path = snapshot_download(repo_id=repo_id, revision=revision, cache_dir=cache_dir)
print(path)
PY
model_path="$(tail -n 1 "$model_path_record")"
test -d "$model_path"
echo "MODEL_INPUT=$model_input"
echo "MODEL_PATH=$model_path"

run_name="deepsearch-${model_slug}-gpu1-smoke-ipython-tool-tsubame_${JOB_ID:-manual}"
export VERL_RUN_ID="$run_name"
run_log_dir="$LOG_ROOT/deepsearch_smoke8b/$run_name"
mkdir -p "$run_log_dir"
smoke_rollout_data_dir="${DEEPSEARCH_ROLLOUT_DATA_DIR:-null}"
smoke_validation_data_dir="${DEEPSEARCH_VALIDATION_DATA_DIR:-null}"
echo "DEEPSEARCH_ROLLOUT_DATA_DIR=$smoke_rollout_data_dir"
echo "DEEPSEARCH_VALIDATION_DATA_DIR=$smoke_validation_data_dir"

action_stop_tokens='</python>,</search>'
action_stop_tokens_file="$(mktemp "$run_log_dir/action_stop_tokens.XXXXXX")"
printf '%s' "$action_stop_tokens" > "$action_stop_tokens_file"
echo "action_stop_tokens_file=$action_stop_tokens_file"

host=$(hostname -i | awk '{print $1}')
tool_port=$(shuf -i 30000-31000 -n 1)
tool_server_url="http://$host:$tool_port/get_observation"
tool_log="$run_log_dir/tool_server.log"
tool_ray_port="$(python - <<'PY'
import socket
with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
    s.bind(("127.0.0.1", 0))
    print(s.getsockname()[1])
PY
)"
tool_ray_address="127.0.0.1:$tool_ray_port"
server_pid=""
tool_ray_started=0

cleanup() {
  if [[ -n "${server_pid:-}" ]]; then
    pkill -9 -P "$server_pid" 2>/dev/null || true
    kill -9 "$server_pid" 2>/dev/null || true
  fi
  if [[ "${tool_ray_started:-0}" == "1" ]]; then
    pkill -TERM -u "${USER:-$(id -un)}" -f "$TOOL_RAY_TMPDIR" 2>/dev/null || true
    sleep 2
    pkill -KILL -u "${USER:-$(id -un)}" -f "$TOOL_RAY_TMPDIR" 2>/dev/null || true
  fi
  rm -f "$action_stop_tokens_file"
}
trap cleanup EXIT

ray start \
  --head \
  --node-ip-address=127.0.0.1 \
  --port="$tool_ray_port" \
  --num-cpus="${DEEPSEARCH_TOOL_RAY_NUM_CPUS:-4}" \
  --num-gpus=0 \
  --object-store-memory="${DEEPSEARCH_TOOL_RAY_OBJECT_STORE_MEMORY:-2000000000}" \
  --include-dashboard=false \
  --disable-usage-stats \
  --temp-dir="$TOOL_RAY_TMPDIR"
tool_ray_started=1

RAY_ADDRESS="$tool_ray_address" python - <<'PY'
import os
import ray

ray.init(address=os.environ["RAY_ADDRESS"], ignore_reinit_error=True)
print("tool_ray_resources", ray.cluster_resources())
ray.shutdown()
PY

RAY_ADDRESS="$tool_ray_address" python -m verl_tool.servers.tool_server \
  --host "$host" \
  --port "$tool_port" \
  --tool_type "google_search,ipython_code" \
  --workers_per_tool 4 \
  --max_concurrent_requests 4 \
  --thread_pool_size 16 \
  --use_ray False \
  --log_level info \
  --log_interval 30 \
  > "$tool_log" 2>&1 &
server_pid=$!

echo "Tool server pid=$server_pid url=$tool_server_url ray=$tool_ray_address"
for _ in $(seq 1 180); do
  if curl -fsS --max-time 5 "http://$host:$tool_port/health" >/dev/null 2>&1; then
    break
  fi
  sleep 2
done
curl -fsS --max-time 10 "http://$host:$tool_port/health"

python - "$tool_server_url" "$HOME/.verl_cache/google_search_basic_cache.jsonl" "$run_log_dir" <<'PY'
import json
import sys
from pathlib import Path

import requests

tool_url = sys.argv[1]
cache_path = Path(sys.argv[2])
run_log_dir = Path(sys.argv[3])

last = None
with cache_path.open("r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if line:
            last = line
query = json.loads(last)["query"]

search_payload = {
    "trajectory_ids": ["deepsearch-8b-smoke-tool-probe-search"],
    "actions": [f"<search>{query}</search>"],
    "extra_fields": [{"timeout": 5}],
}
search_response = requests.post(tool_url, json=search_payload, timeout=180)
run_log_dir.joinpath("search_tool_probe.json").write_text(search_response.text, encoding="utf-8")
search_response.raise_for_status()
search_data = search_response.json()
assert search_data["valids"][0] is True, search_data

python_payload = {
    "trajectory_ids": ["deepsearch-8b-smoke-tool-probe-python"],
    "actions": ["<python>print(2+2)</python>"],
    "extra_fields": [{}],
}
python_response = requests.post(tool_url, json=python_payload, timeout=180)
run_log_dir.joinpath("ipython_tool_probe.json").write_text(python_response.text, encoding="utf-8")
python_response.raise_for_status()
python_data = python_response.json()
assert python_data["valids"][0] is True, python_data
assert "4" in str(python_data["observations"][0]), python_data
print(json.dumps({"query": query, "search_valid": True, "python_valid": True}, ensure_ascii=False))
PY

unset RAY_ADDRESS

trainer_log="$run_log_dir/trainer.log"
overrides_file="$run_log_dir/overrides.txt"

max_prompt_length="${DEEPSEARCH_MAX_PROMPT_LENGTH:-768}"
max_response_length="${DEEPSEARCH_MAX_RESPONSE_LENGTH:-256}"
max_action_length="${DEEPSEARCH_MAX_ACTION_LENGTH:-256}"
max_obs_length="${DEEPSEARCH_MAX_OBS_LENGTH:-768}"
rollout_n="${DEEPSEARCH_ROLLOUT_N:-2}"
ppo_mini_batch_size="${DEEPSEARCH_PPO_MINI_BATCH_SIZE:-2}"
gpu_memory_utilization="${DEEPSEARCH_GPU_MEMORY_UTILIZATION:-0.18}"
max_num_batched_tokens="${DEEPSEARCH_MAX_NUM_BATCHED_TOKENS:-1024}"
max_num_seqs="${DEEPSEARCH_MAX_NUM_SEQS:-8}"
agent_num_workers="${DEEPSEARCH_AGENT_NUM_WORKERS:-2}"

overrides=(
  "algorithm.adv_estimator=grpo"
  "data.train_files=$train_data"
  "data.val_files=$val_data"
  "data.train_max_samples=1"
  "data.val_max_samples=1"
  "data.train_batch_size=1"
  "data.val_batch_size=1"
  "data.max_prompt_length=$max_prompt_length"
  "data.max_response_length=$max_response_length"
  "data.truncation=right"
  "data.shuffle=False"
  "data.validation_shuffle=False"
  "data.seed=1"
  "reward_model.reward_manager=deepsearch"
  "reward_model.launch_reward_fn_async=True"
  "actor_rollout_ref.model.path=$model_path"
  "actor_rollout_ref.model.enable_gradient_checkpointing=True"
  "actor_rollout_ref.actor.optim.lr=1e-6"
  "actor_rollout_ref.actor.optim.lr_warmup_steps=1"
  "actor_rollout_ref.model.use_remove_padding=True"
  "actor_rollout_ref.model.trust_remote_code=True"
  "actor_rollout_ref.actor.checkpoint.save_contents=['model','optimizer','extra','hf_model']"
  "actor_rollout_ref.actor.ppo_mini_batch_size=$ppo_mini_batch_size"
  "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1"
  "actor_rollout_ref.actor.use_dynamic_bsz=True"
  "actor_rollout_ref.actor.use_kl_loss=True"
  "actor_rollout_ref.actor.strategy=fsdp"
  "actor_rollout_ref.actor.kl_loss_coef=0.0"
  "actor_rollout_ref.actor.kl_loss_type=low_var_kl"
  "actor_rollout_ref.actor.entropy_coeff=0"
  "actor_rollout_ref.actor.fsdp_config.param_offload=True"
  "actor_rollout_ref.actor.fsdp_config.optimizer_offload=True"
  "actor_rollout_ref.actor.fsdp_config.fsdp_size=-1"
  "actor_rollout_ref.actor.ulysses_sequence_parallel_size=1"
  "actor_rollout_ref.agent.enable_agent=True"
  "actor_rollout_ref.agent.tool_server_url=$tool_server_url"
  "actor_rollout_ref.agent.max_prompt_length=$max_prompt_length"
  "actor_rollout_ref.agent.max_response_length=$max_response_length"
  "actor_rollout_ref.agent.max_start_length=$max_prompt_length"
  "actor_rollout_ref.agent.max_obs_length=$max_obs_length"
  "actor_rollout_ref.agent.max_turns=2"
  "actor_rollout_ref.agent.val_max_turns=2"
  "actor_rollout_ref.agent.additional_eos_token_ids=[151645]"
  "actor_rollout_ref.agent.mask_observations=True"
  "actor_rollout_ref.agent.action_stop_tokens=$action_stop_tokens_file"
  "actor_rollout_ref.agent.enable_mtrl=False"
  "actor_rollout_ref.agent.max_action_length=$max_action_length"
  "actor_rollout_ref.rollout.tensor_model_parallel_size=1"
  "actor_rollout_ref.rollout.max_num_batched_tokens=$max_num_batched_tokens"
  "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1"
  "actor_rollout_ref.rollout.enforce_eager=True"
  "actor_rollout_ref.rollout.free_cache_engine=True"
  "actor_rollout_ref.rollout.name=vllm"
  "actor_rollout_ref.rollout.gpu_memory_utilization=$gpu_memory_utilization"
  "actor_rollout_ref.rollout.temperature=1.0"
  "actor_rollout_ref.rollout.top_p=1.0"
  "actor_rollout_ref.rollout.top_k=-1"
  "actor_rollout_ref.rollout.n=$rollout_n"
  "actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True"
  "actor_rollout_ref.rollout.max_num_seqs=$max_num_seqs"
  "actor_rollout_ref.rollout.mode=async"
  "actor_rollout_ref.rollout.agent.num_workers=$agent_num_workers"
  "actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True"
  "actor_rollout_ref.ref.fsdp_config.param_offload=True"
  "actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1"
  "actor_rollout_ref.ref.ulysses_sequence_parallel_size=1"
  "critic.optim.lr=1e-5"
  "critic.strategy=fsdp"
  "critic.model.path=$model_path"
  "critic.model.fsdp_config.fsdp_size=-1"
  "critic.ppo_micro_batch_size_per_gpu=1"
  "critic.ulysses_sequence_parallel_size=1"
  "algorithm.kl_ctrl.kl_coef=0"
  "trainer.logger=['console','file']"
  "trainer.project_name=deepsearch_smoke8b"
  "trainer.experiment_name=$run_name"
  "trainer.val_before_train=False"
  "trainer.resume_mode=disable"
  "trainer.default_hdfs_dir=null"
  "trainer.default_local_dir=$CKPT_ROOT/deepsearch_smoke8b/$run_name"
  "trainer.rollout_data_dir=$smoke_rollout_data_dir"
  "trainer.validation_data_dir=$smoke_validation_data_dir"
  "trainer.n_gpus_per_node=1"
  "trainer.nnodes=1"
  "+trainer.remove_previous_ckpt_in_save=True"
  "trainer.save_freq=-1"
  "trainer.test_freq=-1"
  "trainer.total_epochs=1"
  "trainer.total_training_steps=1"
  "global_profiler.save_path=$run_log_dir/profile"
  "+ray_kwargs.ray_init.include_dashboard=False"
  "+ray_kwargs.ray_init._temp_dir=$RAY_TMPDIR"
  "+ray_kwargs.ray_init.num_cpus=8"
)

printf '%s\n' "${overrides[@]}" > "$overrides_file"
cat "$overrides_file"

PYTHONUNBUFFERED=1 python -m verl_tool.trainer.main_ppo "${overrides[@]}" 2>&1 | tee "$trainer_log"

date
