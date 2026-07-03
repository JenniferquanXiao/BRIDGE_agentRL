#!/bin/bash
#$ -cwd
#$ -N ds_smoke_g1
#$ -l gpu_1=1
#$ -l h_rt=4:00:00
#$ -j y
#$ -o /gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/deepsearch_smoke_gpu1.$JOB_ID.log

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
export RAY_TMPDIR=$JOB_TMP/ray
export PYTHONNOUSERSITE=1
export RAY_ENABLE_UV_RUN_RUNTIME_ENV=0
export WANDB_MODE="${WANDB_MODE:-offline}"
export WANDB_DIR="$BS_ROOT/wandb"
export WANDB_CACHE_DIR="$BS_ROOT/wandb-cache"
export VERL_FILE_LOGGER_ROOT="$LOG_ROOT/deepsearch_smoke/file_metrics"
export NCCL_DEBUG="${NCCL_DEBUG:-INFO}"
export VLLM_USE_V1=1
export SERPER_API_KEY="${SERPER_API_KEY:-cache-only-dummy}"
export HYDRA_FULL_ERROR=1

mkdir -p \
  "$LOG_ROOT/deepsearch_smoke" "$OUT_ROOT" "$DATA_ROOT/deepsearch" "$CKPT_ROOT/deepsearch_smoke" \
  "$HF_HOME" "$HF_HUB_CACHE" "$HF_DATASETS_CACHE" "$TRANSFORMERS_CACHE" "$TORCH_HOME" \
  "$CONDA_ENVS_PATH" "$CONDA_PKGS_DIRS" "$PIP_CACHE_DIR" "$RAY_TMPDIR" \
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

model_input="${MODEL_ID:-Qwen/Qwen3-4B}"
model_slug="$(echo "$model_input" | tr '/[:upper:]' '_[:lower:]')"
model_path_record="$LOG_ROOT/deepsearch_smoke/model_path.${JOB_ID:-manual}.txt"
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

run_name="deepsearch-${model_slug}-gpu1-smoke-python-tool-tsubame_${JOB_ID:-manual}"
export VERL_RUN_ID="$run_name"
run_log_dir="$LOG_ROOT/deepsearch_smoke/$run_name"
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
port=$(shuf -i 30000-31000 -n 1)
tool_server_url="http://$host:$port/get_observation"
tool_log="$run_log_dir/tool_server.log"
tool_log_dir="$run_log_dir/tool_server_backend"
server_pid=""

cleanup() {
  if [[ -n "${server_pid:-}" ]]; then
    pkill -9 -P "$server_pid" 2>/dev/null || true
    kill -9 "$server_pid" 2>/dev/null || true
  fi
  rm -f "$action_stop_tokens_file"
}
trap cleanup EXIT

python -m verl_tool.servers.serve \
  --host "$host" \
  --port "$port" \
  --tool_type '"google_search,python_code"' \
  --workers_per_tool 4 \
  --max_concurrent_requests 4 \
  --thread_pool_size 16 \
  --use_ray False \
  --uvi_workers 1 \
  --router_workers 1 \
  --log_directory "$tool_log_dir" \
  --log_level info \
  > "$tool_log" 2>&1 &
server_pid=$!

echo "Tool server pid=$server_pid url=$tool_server_url"
for _ in $(seq 1 90); do
  if curl -fsS --max-time 5 "http://$host:$port/health" >/dev/null 2>&1; then
    break
  fi
  sleep 2
done
curl -fsS --max-time 10 "http://$host:$port/health"

curl -fsS --max-time 60 -X POST "$tool_server_url" \
  -H 'Content-Type: application/json' \
  -d '{"trajectory_ids":["deepsearch-smoke-tool-probe"],"actions":["<python>print(2+2)</python>"],"extra_fields":[{}]}' \
  -o "$run_log_dir/python_tool_probe.json"

trainer_log="$run_log_dir/trainer.log"
overrides_file="$run_log_dir/overrides.txt"

overrides=(
  "algorithm.adv_estimator=grpo"
  "data.train_files=$train_data"
  "data.val_files=$val_data"
  "data.train_max_samples=1"
  "data.val_max_samples=1"
  "data.train_batch_size=1"
  "data.val_batch_size=1"
  "data.max_prompt_length=1024"
  "data.max_response_length=512"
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
  "actor_rollout_ref.actor.ppo_mini_batch_size=2"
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
  "actor_rollout_ref.agent.max_prompt_length=1024"
  "actor_rollout_ref.agent.max_response_length=512"
  "actor_rollout_ref.agent.max_start_length=1024"
  "actor_rollout_ref.agent.max_obs_length=1024"
  "actor_rollout_ref.agent.max_turns=2"
  "actor_rollout_ref.agent.val_max_turns=2"
  "actor_rollout_ref.agent.additional_eos_token_ids=[151645]"
  "actor_rollout_ref.agent.mask_observations=True"
  "actor_rollout_ref.agent.action_stop_tokens=$action_stop_tokens_file"
  "actor_rollout_ref.agent.enable_mtrl=False"
  "actor_rollout_ref.agent.max_action_length=512"
  "actor_rollout_ref.rollout.tensor_model_parallel_size=1"
  "actor_rollout_ref.rollout.max_num_batched_tokens=2048"
  "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1"
  "actor_rollout_ref.rollout.enforce_eager=True"
  "actor_rollout_ref.rollout.free_cache_engine=True"
  "actor_rollout_ref.rollout.name=vllm"
  "actor_rollout_ref.rollout.gpu_memory_utilization=0.35"
  "actor_rollout_ref.rollout.temperature=1.0"
  "actor_rollout_ref.rollout.top_p=1.0"
  "actor_rollout_ref.rollout.top_k=-1"
  "actor_rollout_ref.rollout.n=2"
  "actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True"
  "actor_rollout_ref.rollout.max_num_seqs=16"
  "actor_rollout_ref.rollout.mode=async"
  "actor_rollout_ref.rollout.agent.num_workers=2"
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
  "trainer.project_name=deepsearch_smoke"
  "trainer.experiment_name=$run_name"
  "trainer.val_before_train=False"
  "trainer.resume_mode=disable"
  "trainer.default_hdfs_dir=null"
  "trainer.default_local_dir=$CKPT_ROOT/deepsearch_smoke/$run_name"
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
