#!/bin/bash
#$ -cwd
#$ -N ds8b_smoke_g1x2
#$ -l gpu_1=2
#$ -l h_rt=4:00:00
#$ -j y
#$ -o /gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/deepsearch_smoke8b_gpu1x2.$JOB_ID.log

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
export QRSH_BIN="${QRSH_BIN:-/apps/t4/rhel9/uge/latest/bin/lx-amd64/qrsh}"

mkdir -p \
  "$LOG_ROOT/deepsearch_smoke8b" "$LOG_ROOT/env" "$OUT_ROOT" "$DATA_ROOT/deepsearch" "$CKPT_ROOT/deepsearch_smoke8b" \
  "$HF_HOME" "$HF_HUB_CACHE" "$HF_DATASETS_CACHE" "$TRANSFORMERS_CACHE" "$TORCH_HOME" \
  "$CONDA_ENVS_PATH" "$CONDA_PKGS_DIRS" "$PIP_CACHE_DIR" "$RAY_TMPDIR" \
  "$WANDB_DIR" "$WANDB_CACHE_DIR" "$VERL_FILE_LOGGER_ROOT" "$HOME/.verl_cache" "$REPO_ROOT/data" \
  "$BS_ROOT/tmp/job_scripts/${JOB_ID:-manual}"

cd "$REPO_ROOT"

echo "JOB_ID=${JOB_ID:-manual}"
hostname
hostname -f || true
date
echo "PE_HOSTFILE=${PE_HOSTFILE:-}"
test -n "${PE_HOSTFILE:-}" && cat "$PE_HOSTFILE"
echo "T4TMPDIR=${T4TMPDIR:-}"
nvidia-smi
git rev-parse HEAD 2>/dev/null || true

if [[ -z "${PE_HOSTFILE:-}" || ! -f "$PE_HOSTFILE" ]]; then
  echo "This run requires PE_HOSTFILE so Ray workers can be launched on allocated hosts." >&2
  exit 1
fi

mapfile -t allocated_hosts < <(awk '{print $1}' "$PE_HOSTFILE" | awk '!seen[$0]++')
expected_ray_gpus="${EXPECTED_RAY_GPUS:-2}"
ray_gpus_per_host="${RAY_GPUS_PER_HOST:-1}"
expected_ray_hosts="${EXPECTED_RAY_HOSTS:-$expected_ray_gpus}"
if (( ${#allocated_hosts[@]} < expected_ray_hosts )); then
  echo "Expected at least ${expected_ray_hosts} hosts, got ${#allocated_hosts[@]}." >&2
  printf 'allocated_hosts: %s\n' "${allocated_hosts[@]}" >&2
  exit 1
fi

current_short="$(hostname -s)"
current_fqdn="$(hostname -f 2>/dev/null || hostname)"
current_host=""
for host in "${allocated_hosts[@]}"; do
  if [[ "$host" == "$current_short" || "$host" == "$current_fqdn" || "${host%%.*}" == "$current_short" ]]; then
    current_host="$host"
    break
  fi
done
if [[ -z "$current_host" ]]; then
  echo "Current host ${current_short}/${current_fqdn} is not listed in PE_HOSTFILE." >&2
  exit 1
fi

ordered_hosts=("$current_host")
for host in "${allocated_hosts[@]}"; do
  if [[ "$host" != "$current_host" && "${#ordered_hosts[@]}" -lt "$expected_ray_hosts" ]]; then
    ordered_hosts+=("$host")
  fi
done
if (( ${#ordered_hosts[@]} != expected_ray_hosts )); then
  echo "Could not select ${expected_ray_hosts} Ray hosts from allocation." >&2
  printf 'allocated_hosts: %s\n' "${allocated_hosts[@]}" >&2
  printf 'ordered_hosts: %s\n' "${ordered_hosts[@]}" >&2
  exit 1
fi

head_host="$current_host"
head_ip="$(hostname -I | awk '{print $1}')"
ray_port="${RAY_PORT:-6379}"
ray_num_cpus_per_node="${RAY_NUM_CPUS_PER_NODE:-8}"
ray_num_gpus_per_node="${RAY_NUM_GPUS_PER_NODE:-$ray_gpus_per_host}"
default_cuda_visible="$(seq -s, 0 $((ray_num_gpus_per_node - 1)))"
job_script_dir="$BS_ROOT/tmp/job_scripts/${JOB_ID:-manual}"

echo "HEAD_HOST=$head_host"
echo "HEAD_IP=$head_ip"
echo "RAY_PORT=$ray_port"
echo "RAY_NUM_GPUS_PER_NODE=$ray_num_gpus_per_node"
printf 'ORDERED_RAY_HOSTS=%s\n' "${ordered_hosts[*]}"

worker_launcher="$job_script_dir/start_deepsearch_ray_worker.sh"
cat > "$worker_launcher" <<'EOS'
#!/bin/bash
set -euo pipefail

head_ip="$1"
ray_port="$2"
ray_num_cpus="$3"
host_label="$4"
ray_num_gpus="$5"

echo "worker_host=$host_label"
hostname
hostname -f || true

export WORK=/work/1/ua04001
export REPO_ROOT=$WORK/projects/selective-agentRL
export CONDA_ENVS_PATH=$WORK/conda/envs
export RAY_ENABLE_UV_RUN_RUNTIME_ENV=0
export VERLTOOL_RAY_HIDEPID_COMPAT=1
export PYTHONNOUSERSITE=1
export PYTHONPATH="$REPO_ROOT/scripts/ray_hidepid_compat:$REPO_ROOT:${PYTHONPATH:-}"
export CUDA_PATH=/apps/t4/rhel9/cuda/12.8.0
export LD_LIBRARY_PATH="/apps/t4/rhel9/free/nccl/2.29.3/cuda13.1.1/lib:/apps/t4/rhel9/cuda/12.8.0/lib64:/apps/t4/rhel9/cuda/12.8.0/extras/CUPTI/lib64:${LD_LIBRARY_PATH:-}"
export JOB_TMP=${T4TMPDIR:-/tmp}
export TMPDIR=$JOB_TMP
export RAY_TMPDIR=$JOB_TMP/train_ray
mkdir -p "$RAY_TMPDIR"

nvidia-smi -L || true
# No global 'ray stop': it matches every same-user Ray on this (possibly shared) host.
exec "$CONDA_ENVS_PATH/verltool/bin/ray" start \
  --address="$head_ip:$ray_port" \
  --num-cpus="$ray_num_cpus" \
  --num-gpus="$ray_num_gpus" \
  --temp-dir="$RAY_TMPDIR" \
  --block
EOS
chmod +x "$worker_launcher"

ray_head_pid=""
tool_server_pid=""
worker_ssh_pids=()

cleanup() {
  set +e
  if [[ -n "${tool_server_pid:-}" ]]; then
    pkill -9 -P "$tool_server_pid" 2>/dev/null || true
    kill -9 "$tool_server_pid" 2>/dev/null || true
  fi
  for pid in "${worker_ssh_pids[@]:-}"; do
    kill "$pid" 2>/dev/null || true
  done
  for host in "${ordered_hosts[@]:-}"; do
    # Session-scoped cleanup: Ray processes embed this job's RAY_TMPDIR in their
    # cmdline; a global 'ray stop --force' would kill same-user Ray sessions from
    # other projects co-scheduled on shared hosts.
    if [[ "$host" == "$current_host" ]]; then
      pkill -TERM -u "$USER" -f "$RAY_TMPDIR" >/dev/null 2>&1 || true
      sleep 2
      pkill -KILL -u "$USER" -f "$RAY_TMPDIR" >/dev/null 2>&1 || true
    else
      timeout 30 "$QRSH_BIN" -inherit -verbose -nostdin -noshell -V "$host" \
        bash -lc 'ray_tmpdir="$1"; pkill -TERM -u "$USER" -f "$ray_tmpdir" >/dev/null 2>&1 || true; sleep 2; pkill -KILL -u "$USER" -f "$ray_tmpdir" >/dev/null 2>&1 || true' bash "$RAY_TMPDIR" >/dev/null 2>&1 || true
    fi
  done
  if [[ -n "${ray_head_pid:-}" ]]; then
    kill "$ray_head_pid" 2>/dev/null || true
  fi
  rm -f "${action_stop_tokens_file:-}"
}
trap cleanup EXIT

conda activate "$CONDA_ENVS_PATH/verltool"
export VERLTOOL_RAY_HIDEPID_COMPAT="${VERLTOOL_RAY_HIDEPID_COMPAT:-1}"
export PYTHONPATH="$REPO_ROOT/scripts/ray_hidepid_compat:$REPO_ROOT:${PYTHONPATH:-}"
# No global 'ray stop': it matches every same-user Ray on this (possibly shared) host.

ray_head_log="$LOG_ROOT/deepsearch_smoke8b/ray_head.${JOB_ID:-manual}.log"
ray start \
  --head \
  --node-ip-address="$head_ip" \
  --port="$ray_port" \
  --num-cpus="$ray_num_cpus_per_node" \
  --num-gpus="$ray_num_gpus_per_node" \
  --include-dashboard=false \
  --disable-usage-stats \
  --temp-dir="$RAY_TMPDIR" \
  --block \
  > "$ray_head_log" 2>&1 &
ray_head_pid=$!
sleep 10

for host in "${ordered_hosts[@]:1}"; do
  worker_log="$LOG_ROOT/deepsearch_smoke8b/ray_worker.${JOB_ID:-manual}.${host}.log"
  "$QRSH_BIN" -inherit -verbose -nostdin -noshell -V -v PWD="$REPO_ROOT" "$host" \
    bash "$worker_launcher" "$head_ip" "$ray_port" "$ray_num_cpus_per_node" "$host" "$ray_num_gpus_per_node" \
    > "$worker_log" 2>&1 &
  worker_ssh_pids+=("$!")
  sleep 1
done

ray_resources_log="$LOG_ROOT/deepsearch_smoke8b/ray_resources.${JOB_ID:-manual}.log"
ray_ready=0
for attempt in $(seq 1 180); do
  if python - "$head_ip:$ray_port" "$expected_ray_gpus" > "$ray_resources_log.tmp" 2>&1 <<'PY'
import json
import sys
import ray

address = sys.argv[1]
expected = float(sys.argv[2])
ray.init(address=address, ignore_reinit_error=True)
resources = ray.cluster_resources()
print(json.dumps(resources, sort_keys=True))
gpus = float(resources.get("GPU", 0))
print(("READY" if gpus >= expected else "WAIT"), gpus)
ray.shutdown()
PY
  then
    cat "$ray_resources_log.tmp" | tee -a "$ray_resources_log"
    if grep -q "^READY " "$ray_resources_log.tmp"; then
      ray_ready=1
      break
    fi
  else
    cat "$ray_resources_log.tmp" | tee -a "$ray_resources_log" || true
  fi
  sleep 5
done
rm -f "$ray_resources_log.tmp"

if [[ "$ray_ready" != "1" ]]; then
  echo "Ray cluster did not report ${expected_ray_gpus} GPUs." >&2
  tail -200 "$ray_head_log" >&2 || true
  for host in "${ordered_hosts[@]:1}"; do
    tail -80 "$LOG_ROOT/deepsearch_smoke8b/ray_worker.${JOB_ID:-manual}.${host}.log" >&2 || true
  done
  exit 1
fi

ln -sfn "$DATA_ROOT/deepsearch" "$REPO_ROOT/data/deepsearch"
train_data="$DATA_ROOT/deepsearch/hard_search_1k.parquet"
val_data="$DATA_ROOT/deepsearch/gaia_test.parquet"
test -f "$train_data"
test -f "$val_data"
test -s "$HOME/.verl_cache/google_search_basic_cache.jsonl"

python - <<'PY'
import torch, transformers, ray, vllm
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.device_count())
print("transformers", transformers.__version__)
print("ray", ray.__version__)
print("vllm", vllm.__version__)
PY

python -m pip freeze > "$LOG_ROOT/env/pip_freeze_verltool.deepsearch_8b_gpu1x2_smoke.${JOB_ID:-manual}.txt"

model_input="${MODEL_ID:-Qwen/Qwen3-8B}"
model_slug="$(echo "$model_input" | tr '/[:upper:]' '_[:lower:]')"
model_path_record="$LOG_ROOT/deepsearch_smoke8b/model_path.gpu1x2.${JOB_ID:-manual}.txt"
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

resource_label="${DEEPSEARCH_RESOURCE_LABEL:-gpu1x${expected_ray_gpus}}"
run_name="deepsearch-${model_slug}-${resource_label}-smoke-ipython-tool-tsubame_${JOB_ID:-manual}"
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

tool_port=$(shuf -i 30000-31000 -n 1)
tool_server_url="http://$head_ip:$tool_port/get_observation"
tool_log="$run_log_dir/tool_server.log"

RAY_ADDRESS="$head_ip:$ray_port" python -m verl_tool.servers.tool_server \
  --host "$head_ip" \
  --port "$tool_port" \
  --tool_type "google_search,ipython_code" \
  --workers_per_tool 4 \
  --max_concurrent_requests 4 \
  --thread_pool_size 16 \
  --use_ray False \
  --log_level info \
  --log_interval 30 \
  > "$tool_log" 2>&1 &
tool_server_pid=$!

echo "Tool server pid=$tool_server_pid url=$tool_server_url ray=$head_ip:$ray_port"
for _ in $(seq 1 180); do
  if curl -fsS --max-time 5 "http://$head_ip:$tool_port/health" >/dev/null 2>&1; then
    break
  fi
  sleep 2
done
curl -fsS --max-time 10 "http://$head_ip:$tool_port/health"

RAY_ADDRESS="$head_ip:$ray_port" python - "$tool_server_url" "$HOME/.verl_cache/google_search_basic_cache.jsonl" "$run_log_dir" <<'PY'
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
    "trajectory_ids": ["deepsearch-8b-gpu1x2-tool-probe-search"],
    "actions": [f"<search>{query}</search>"],
    "extra_fields": [{"timeout": 5}],
}
search_response = requests.post(tool_url, json=search_payload, timeout=180)
run_log_dir.joinpath("search_tool_probe.json").write_text(search_response.text, encoding="utf-8")
search_response.raise_for_status()
search_data = search_response.json()
assert search_data["valids"][0] is True, search_data

python_payload = {
    "trajectory_ids": ["deepsearch-8b-gpu1x2-tool-probe-python"],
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

train_batch_size="${DEEPSEARCH_TRAIN_BATCH_SIZE:-2}"
val_batch_size="${DEEPSEARCH_VAL_BATCH_SIZE:-2}"
ppo_mini_batch_size="${DEEPSEARCH_PPO_MINI_BATCH_SIZE:-4}"
max_prompt_length="${DEEPSEARCH_MAX_PROMPT_LENGTH:-768}"
max_response_length="${DEEPSEARCH_MAX_RESPONSE_LENGTH:-256}"
max_action_length="${DEEPSEARCH_MAX_ACTION_LENGTH:-256}"
max_obs_length="${DEEPSEARCH_MAX_OBS_LENGTH:-768}"
rollout_n="${DEEPSEARCH_ROLLOUT_N:-2}"
gpu_memory_utilization="${DEEPSEARCH_GPU_MEMORY_UTILIZATION:-0.18}"
max_num_batched_tokens="${DEEPSEARCH_MAX_NUM_BATCHED_TOKENS:-1024}"
max_num_seqs="${DEEPSEARCH_MAX_NUM_SEQS:-8}"
agent_num_workers="${DEEPSEARCH_AGENT_NUM_WORKERS:-2}"

overrides=(
  "algorithm.adv_estimator=grpo"
  "data.train_files=$train_data"
  "data.val_files=$val_data"
  "data.train_max_samples=$train_batch_size"
  "data.val_max_samples=$val_batch_size"
  "data.train_batch_size=$train_batch_size"
  "data.val_batch_size=$val_batch_size"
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
  "trainer.n_gpus_per_node=$ray_num_gpus_per_node"
  "trainer.nnodes=${#ordered_hosts[@]}"
  "+trainer.remove_previous_ckpt_in_save=True"
  "trainer.save_freq=-1"
  "trainer.test_freq=-1"
  "trainer.total_epochs=1"
  "trainer.total_training_steps=1"
  "global_profiler.save_path=$run_log_dir/profile"
  "+ray_kwargs.ray_init.include_dashboard=False"
  "+ray_kwargs.ray_init._temp_dir=$RAY_TMPDIR"
  "+ray_kwargs.ray_init.address=$head_ip:$ray_port"
)

printf '%s\n' "${overrides[@]}" > "$overrides_file"
cat "$overrides_file"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-$default_cuda_visible}" \
PYTHONUNBUFFERED=1 python -m verl_tool.trainer.main_ppo "${overrides[@]}" 2>&1 | tee "$trainer_log"

date
