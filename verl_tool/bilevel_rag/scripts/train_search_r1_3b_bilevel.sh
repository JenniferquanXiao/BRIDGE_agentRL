#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3}
export PYTHONUNBUFFERED=1
export NCCL_DEBUG=${NCCL_DEBUG:-INFO}
export VLLM_USE_V1=${VLLM_USE_V1:-1}

ephemeral_root=${EPHEMERAL_ROOT:-/ephemeral/quan}
export TMPDIR=${TMPDIR:-${ephemeral_root}/tmp}
export TMP=${TMP:-${TMPDIR}}
export TEMP=${TEMP:-${TMPDIR}}
export RAY_TMPDIR=${RAY_TMPDIR:-${ephemeral_root}/ray}
export HF_HOME=${HF_HOME:-${ephemeral_root}/hf}
export HF_DATASETS_CACHE=${HF_DATASETS_CACHE:-${HF_HOME}/datasets}
export HF_HUB_CACHE=${HF_HUB_CACHE:-${HF_HOME}/hub}
export WANDB_DIR=${WANDB_DIR:-${ephemeral_root}/wandb}
export WANDB_CACHE_DIR=${WANDB_CACHE_DIR:-${WANDB_DIR}/cache}
export WANDB_DATA_DIR=${WANDB_DATA_DIR:-${WANDB_DIR}/data}
export WANDB_ARTIFACT_DIR=${WANDB_ARTIFACT_DIR:-${WANDB_DIR}/artifacts}
export XDG_CACHE_HOME=${XDG_CACHE_HOME:-${ephemeral_root}/cache}
export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-${XDG_CACHE_HOME}/torchinductor}
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-${XDG_CACHE_HOME}/triton}
mkdir -p \
  "${TMPDIR}" \
  "${RAY_TMPDIR}" \
  "${HF_HOME}" \
  "${HF_DATASETS_CACHE}" \
  "${HF_HUB_CACHE}" \
  "${WANDB_DIR}" \
  "${WANDB_CACHE_DIR}" \
  "${WANDB_DATA_DIR}" \
  "${WANDB_ARTIFACT_DIR}" \
  "${XDG_CACHE_HOME}" \
  "${TORCHINDUCTOR_CACHE_DIR}" \
  "${TRITON_CACHE_DIR}"

model_name=${MODEL_NAME:-/ephemeral/quan/models/Qwen2.5-3B}
train_data=${TRAIN_DATA:-./data/search_r1/training_data/train.parquet}
val_data=${VAL_DATA:-./data/search_r1/training_data/test.parquet}
index_file=${INDEX_FILE:-./data/search_r1/retriever_index/e5_Flat.index}
corpus_file=${CORPUS_FILE:-./data/search_r1/retriever_index/wiki-18.jsonl}
retriever_model=${RETRIEVER_MODEL:-/ephemeral/quan/models/e5-base-v2}
runtime_root=${BILEVEL_RUNTIME_ROOT:-/ephemeral/verl-tool/bilevel-rag}
topk=${TOPK:-3}
internal_topk=${INTERNAL_TOPK:-10}
internal_topk_stage_steps=${INTERNAL_TOPK_STAGE_STEPS:-[150]}
internal_topk_values=${INTERNAL_TOPK_VALUES:-[${internal_topk},20]}
rl_alg=${RL_ALG:-grpo}
rollout_n=${ROLLOUT_N:-16}
train_batch_size=${TRAIN_BATCH_SIZE:-512}
val_batch_size=${VAL_BATCH_SIZE:-2048}
train_max_samples=${TRAIN_MAX_SAMPLES:--1}
val_max_samples=${VAL_MAX_SAMPLES:--1}
ppo_mini_batch_size=${PPO_MINI_BATCH_SIZE:-64}
ppo_micro_batch_size_per_gpu=${PPO_MICRO_BATCH_SIZE_PER_GPU:-1}
logprob_micro_batch_size_per_gpu=${LOGPROB_MICRO_BATCH_SIZE_PER_GPU:-8}
max_prompt_length=${MAX_PROMPT_LENGTH:-4096}
max_response_length=${MAX_RESPONSE_LENGTH:-4096}
max_obs_length=${MAX_OBS_LENGTH:-1024}
max_action_length=${MAX_ACTION_LENGTH:-2048}
max_turns=${MAX_TURNS:-2}
tool_call_timeout=${TOOL_CALL_TIMEOUT:-120}
max_num_seqs=${MAX_NUM_SEQS:-512}
agent_num_workers=${AGENT_NUM_WORKERS:-8}
total_epochs=${TOTAL_EPOCHS:-15}
total_training_steps=${TOTAL_TRAINING_STEPS:-50}
resume_mode=${RESUME_MODE:-auto}
resume_from_path=${RESUME_FROM_PATH:-null}
val_before_train=${VAL_BEFORE_TRAIN:-False}
trainer_logger=${TRAINER_LOGGER:-["console","wandb"]}
save_freq=${SAVE_FREQ:-50}
test_freq=${TEST_FREQ:-50}
adapter_save_freq=${ADAPTER_SAVE_FREQ:-20}
gpu_memory_utilization=${GPU_MEMORY_UTILIZATION:-0.6}
actor_lr=${ACTOR_LR:-1e-6}
critic_lr=${CRITIC_LR:-1e-5}
eta_lr=${ETA_LR:-1e-5}
eta_rl_weight=${ETA_RL_WEIGHT:-0.8}
eta_rl_weight_stage_steps=${ETA_RL_WEIGHT_STAGE_STEPS:-[150]}
eta_rl_weight_values=${ETA_RL_WEIGHT_VALUES:-[${eta_rl_weight},${eta_rl_weight}]}
eta_loss_normalization=${ETA_LOSS_NORMALIZATION:-none}
eta_loss_norm_ema_beta=${ETA_LOSS_NORM_EMA_BETA:-0.95}
eta_loss_norm_eps=${ETA_LOSS_NORM_EPS:-1e-8}
eta_loss_norm_clip=${ETA_LOSS_NORM_CLIP:-100.0}
retriever_rl_credit=${RETRIEVER_RL_CREDIT:-posterior_topk}
posterior_temperature=${POSTERIOR_TEMPERATURE:-0.5}
posterior_temperature_stage_steps=${POSTERIOR_TEMPERATURE_STAGE_STEPS:-[150]}
posterior_temperature_values=${POSTERIOR_TEMPERATURE_VALUES:-[${posterior_temperature},${posterior_temperature}]}
q_temperature=${Q_TEMPERATURE:-0.4}
q_temperature_stage_steps=${Q_TEMPERATURE_STAGE_STEPS:-[150]}
q_temperature_values=${Q_TEMPERATURE_VALUES:-[${q_temperature},${q_temperature}]}
if [[ -z "${Q_TEMPERATURE:-}" ]]; then
  q_temperature=$(python - "${q_temperature_values}" <<'PY_QTEMP'
import sys
text = sys.argv[1].strip()
if text.startswith("[") and text.endswith("]"):
    text = text[1:-1]
values = [float(part.strip()) for part in text.split(",") if part.strip()]
if not values:
    raise SystemExit("Q_TEMPERATURE_VALUES must contain at least one value")
print(values[0])
PY_QTEMP
)
fi
eta_update_stage_steps=${ETA_UPDATE_STAGE_STEPS:-[25,100]}
eta_update_intervals=${ETA_UPDATE_INTERVALS:-[2,4,8]}
kl_loss_coef=${KL_LOSS_COEF:-0.0001}
kl_coef=${KL_COEF:-0}
temperature=${TEMPERATURE:-1.0}
top_p=${TOP_P:-1.0}
additional_eos_token_ids=${ADDITIONAL_EOS_TOKEN_IDS:-[151645]}
enable_mtrl=${ENABLE_MTRL:-False}
project_name=${PROJECT_NAME:-search_r1_qa_em_bilevel}
experiment_name=${EXPERIMENT_NAME:-bilevel-searchr1-scale-${rl_alg}-n${rollout_n}-b${train_batch_size}-topk${topk}}
default_local_dir=${DEFAULT_LOCAL_DIR:-/ephemeral/quan/checkpoints/bilevel_rag/${experiment_name}}
validation_data_dir=${VALIDATION_DATA_DIR:-/ephemeral/quan/trajectory_dumps/bilevel_rag/${experiment_name}/validation}
retrieval_audit_dir=${RETRIEVAL_AUDIT_DIR:-/ephemeral/quan/trajectory_dumps/bilevel_rag/${experiment_name}/retrieval_audit}
retrieval_audit_freq=${RETRIEVAL_AUDIT_FREQ:-25}
retrieval_audit_max_events=${RETRIEVAL_AUDIT_MAX_EVENTS:-0}
retrieval_audit_content_chars=${RETRIEVAL_AUDIT_CONTENT_CHARS:-2048}
retrieval_audit_prefix_chars=${RETRIEVAL_AUDIT_PREFIX_CHARS:-1024}
ray_tmpdir=${RAY_TMPDIR:-/ephemeral/quan/tmp/ray}
retrieval_use_fp16=${BILEVEL_RETRIEVAL_USE_FP16:-false}
doc_vector_mmap=${BILEVEL_DOC_VECTOR_MMAP:-true}
theta_likelihood_micro_batch_size=${THETA_LIKELIHOOD_MICRO_BATCH_SIZE:-8}
theta_likelihood_use_dynamic_bsz=${THETA_LIKELIHOOD_USE_DYNAMIC_BSZ:-true}
theta_likelihood_sort_rows=${THETA_LIKELIHOOD_SORT_ROWS:-true}
theta_likelihood_max_token_len_per_gpu=${THETA_LIKELIHOOD_MAX_TOKEN_LEN_PER_GPU:-8192}
theta_likelihood_adaptive_bsz=${THETA_LIKELIHOOD_ADAPTIVE_BSZ:-false}
max_likelihood_length=${MAX_LIKELIHOOD_LENGTH:-512}
eta_query_batch_size=${ETA_QUERY_BATCH_SIZE:-256}
eta_update_chunk_size=${ETA_UPDATE_CHUNK_SIZE:-512}
eta_cpu_threads=${ETA_CPU_THREADS:-0}
eta_remote_actor=${ETA_REMOTE_ACTOR:-false}
eta_actor_num_cpus=${ETA_ACTOR_NUM_CPUS:-4}
post_update_eta_metrics=${POST_UPDATE_ETA_METRICS:-true}
post_update_eta_metric_max_events=${POST_UPDATE_ETA_METRIC_MAX_EVENTS:-512}
freeze_theta=${FREEZE_THETA:-false}
disable_eta_updates=${DISABLE_ETA_UPDATES:-false}
allow_missing_eta_checkpoint=${ALLOW_MISSING_ETA_CHECKPOINT:-false}
initial_eta_adapter_path=${INITIAL_ETA_ADAPTER_PATH:-null}
bilevel_retriever_faiss_gpu=${BILEVEL_RETRIEVER_FAISS_GPU:-1}
bilevel_tool_workers=${BILEVEL_TOOL_WORKERS:-${TOOL_WORKERS:-8}}
retriever_python=${RETRIEVER_PYTHON:-python}
server_eta_adapter_path="${runtime_root}/runtime/eta_latest"
if [[ -n "${initial_eta_adapter_path}" && "${initial_eta_adapter_path}" != "null" && "${initial_eta_adapter_path}" != "None" ]]; then
  if [[ ! -d "${initial_eta_adapter_path}" ]]; then
    echo "INITIAL_ETA_ADAPTER_PATH does not exist or is not a directory: ${initial_eta_adapter_path}" >&2
    exit 1
  fi
  server_eta_adapter_path="${initial_eta_adapter_path}"
fi
server_internal_topk=$(python - "${internal_topk_values}" <<'PY_TOPK'
import sys
text = sys.argv[1].strip()
if text.startswith("[") and text.endswith("]"):
    text = text[1:-1]
values = [int(part.strip()) for part in text.split(",") if part.strip()]
if not values:
    raise SystemExit("INTERNAL_TOPK_VALUES must contain at least one integer")
print(max(values))
PY_TOPK
)

if (( server_internal_topk < topk )); then
  echo "max(INTERNAL_TOPK_VALUES) must be >= TOPK, got ${server_internal_topk}, TOPK=${topk}" >&2
  exit 1
fi

if [[ -z "${N_GPUS_PER_NODE:-}" ]]; then
  if [[ "${CUDA_VISIBLE_DEVICES}" == *","* ]]; then
    n_gpus_per_node=$(python - <<'PY_COUNT'
import os
visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
print(len([x for x in visible.split(",") if x.strip()]))
PY_COUNT
)
  elif [[ -n "${CUDA_VISIBLE_DEVICES}" ]]; then
    n_gpus_per_node=1
  else
    n_gpus_per_node=4
  fi
else
  n_gpus_per_node=${N_GPUS_PER_NODE}
fi


retriever_host=${RETRIEVER_HOST:-0.0.0.0}
retriever_port=${RETRIEVER_PORT:-8000}
retriever_url=http://127.0.0.1:${retriever_port}/retrieve
reload_url=http://127.0.0.1:${retriever_port}/reload_adapter

tool_host=$(hostname -i | awk '{print $1}')
tool_port=${TOOL_PORT:-$(shuf -i 30000-31000 -n 1)}
tool_server_url=http://${tool_host}:${tool_port}/get_observation

action_stop_tokens=${ACTION_STOP_TOKENS:-"</search>,</answer>"}
action_stop_tokens_file_owned=0
if [[ -n "${ACTION_STOP_TOKENS_FILE:-}" ]]; then
  action_stop_tokens_file="${ACTION_STOP_TOKENS_FILE}"
  mkdir -p "$(dirname "${action_stop_tokens_file}")"
else
  action_stop_tokens_dir=${ACTION_STOP_TOKENS_DIR:-"${runtime_root}/runtime"}
  mkdir -p "${action_stop_tokens_dir}"
  action_stop_tokens_file="$(mktemp "${action_stop_tokens_dir}/action_stop_tokens.XXXXXX")"
  action_stop_tokens_file_owned=1
fi
echo -e -n "${action_stop_tokens}" > "${action_stop_tokens_file}"

retriever_args=(
  -m verl_tool.bilevel_rag.retrieval.server
  --index_path "${index_file}" \
  --corpus_path "${corpus_file}" \
  --retriever_model "${retriever_model}" \
  --eta_adapter_path "${server_eta_adapter_path}" \
  --topk "${server_internal_topk}" \
  --q_temperature "${q_temperature}" \
  --host "${retriever_host}" \
  --port "${retriever_port}"
)
if [[ "${bilevel_retriever_faiss_gpu}" == "1" || "${bilevel_retriever_faiss_gpu}" == "true" || "${bilevel_retriever_faiss_gpu}" == "True" ]]; then
  retriever_args+=(--faiss_gpu)
fi

"${retriever_python}" "${retriever_args[@]}" &
retriever_pid=$!

python -m verl_tool.bilevel_rag.tool_server.server \
  --host "${tool_host}" \
  --port "${tool_port}" \
  --workers_per_tool "${bilevel_tool_workers}" \
  --retriever_url "${retriever_url}" \
  --topk "${topk}" \
  --internal_topk "${server_internal_topk}" &
tool_pid=$!

cleanup() {
  kill "${tool_pid}" "${retriever_pid}" 2>/dev/null || true
  if [[ "${action_stop_tokens_file_owned}" == "1" ]]; then
    rm -f "${action_stop_tokens_file}"
  fi
}
trap cleanup EXIT

for _ in $(seq 1 120); do
  if curl -fsS --max-time 10 "http://127.0.0.1:${retriever_port}/health" >/dev/null 2>&1; then
    break
  fi
  sleep 5
done

curl -fsS --max-time 30 "http://127.0.0.1:${retriever_port}/health" >/dev/null
curl -fsS --max-time 30 -X POST "${retriever_url}" \
  -H 'Content-Type: application/json' \
  -d '{"queries":["bilevel retriever readiness probe"],"topk":1,"return_scores":true}' >/dev/null

for _ in $(seq 1 60); do
  if curl -fsS --max-time 5 "http://${tool_host}:${tool_port}/health" >/dev/null 2>&1; then
    break
  fi
  sleep 2
done

curl -fsS --max-time 10 "http://${tool_host}:${tool_port}/health" >/dev/null
curl -fsS --max-time 60 -X POST "${tool_server_url}" \
  -H 'Content-Type: application/json' \
  -d '{"trajectory_ids":["bilevel-probe"],"actions":["<search>Who wrote the novel 1984?</search>"],"extra_fields":[{"question":"Who wrote the novel 1984?","ground_truth":["George Orwell"],"bilevel_prefix_text":"Question: Who wrote the novel 1984?\n"}]}' >/dev/null

python -m verl_tool.bilevel_rag.trainer.main_ppo \
  algorithm.adv_estimator=${rl_alg} \
  data.train_files="${train_data}" \
  data.val_files="${val_data}" \
  data.train_batch_size=${train_batch_size} \
  data.val_batch_size=${val_batch_size} \
  data.train_max_samples=${train_max_samples} \
  data.val_max_samples=${val_max_samples} \
  data.max_prompt_length=${max_prompt_length} \
  data.max_response_length=${max_response_length} \
  data.truncation=right \
  reward_model.reward_manager=search_r1_qa_em \
  reward_model.launch_reward_fn_async=True \
  actor_rollout_ref.model.path="${model_name}" \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  actor_rollout_ref.model.use_remove_padding=True \
  actor_rollout_ref.model.trust_remote_code=True \
  actor_rollout_ref.actor.strategy=fsdp \
  actor_rollout_ref.actor.optim.lr=${actor_lr} \
  actor_rollout_ref.actor.optim.lr_warmup_steps=10 \
  actor_rollout_ref.actor.ppo_mini_batch_size=${ppo_mini_batch_size} \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=${ppo_micro_batch_size_per_gpu} \
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu=8196 \
  actor_rollout_ref.actor.use_dynamic_bsz=True \
  actor_rollout_ref.actor.use_kl_loss=True \
  actor_rollout_ref.actor.kl_loss_coef=${kl_loss_coef} \
  actor_rollout_ref.actor.kl_loss_type=low_var_kl \
  actor_rollout_ref.actor.entropy_coeff=0 \
  actor_rollout_ref.actor.fsdp_config.param_offload=True \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
  actor_rollout_ref.actor.fsdp_config.fsdp_size=-1 \
  actor_rollout_ref.agent.enable_agent=True \
  actor_rollout_ref.agent.tool_server_url="${tool_server_url}" \
  actor_rollout_ref.agent.max_prompt_length=${max_prompt_length} \
  actor_rollout_ref.agent.max_response_length=${max_response_length} \
  actor_rollout_ref.agent.max_start_length=${max_prompt_length} \
  actor_rollout_ref.agent.max_obs_length=${max_obs_length} \
  actor_rollout_ref.agent.max_turns=${max_turns} \
  actor_rollout_ref.agent.tool_call_timeout=${tool_call_timeout} \
  actor_rollout_ref.agent.max_action_length=${max_action_length} \
  "actor_rollout_ref.agent.additional_eos_token_ids=${additional_eos_token_ids}" \
  actor_rollout_ref.agent.mask_observations=True \
  actor_rollout_ref.agent.action_stop_tokens="${action_stop_tokens_file}" \
  actor_rollout_ref.agent.enable_mtrl=${enable_mtrl} \
  actor_rollout_ref.rollout.agent.default_agent_loop=bilevel_verltool_agent \
  actor_rollout_ref.rollout.agent.num_workers=${agent_num_workers} \
  actor_rollout_ref.rollout.tensor_model_parallel_size=${TP_SIZE:-1} \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=${logprob_micro_batch_size_per_gpu} \
  actor_rollout_ref.rollout.enforce_eager=False \
  actor_rollout_ref.rollout.free_cache_engine=True \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.gpu_memory_utilization=${gpu_memory_utilization} \
  actor_rollout_ref.rollout.temperature=${temperature} \
  actor_rollout_ref.rollout.top_p=${top_p} \
  actor_rollout_ref.rollout.top_k=-1 \
  actor_rollout_ref.rollout.n=${rollout_n} \
  actor_rollout_ref.rollout.max_num_seqs=${max_num_seqs} \
  actor_rollout_ref.rollout.mode=async \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=${logprob_micro_batch_size_per_gpu} \
  actor_rollout_ref.ref.fsdp_config.param_offload=True \
  critic.strategy=fsdp \
  critic.model.path="${model_name}" \
  critic.optim.lr=${critic_lr} \
  critic.ppo_micro_batch_size_per_gpu=${ppo_micro_batch_size_per_gpu} \
  critic.model.fsdp_config.fsdp_size=-1 \
  algorithm.kl_ctrl.kl_coef=${kl_coef} \
  trainer.project_name=${project_name} \
  trainer.experiment_name=${experiment_name} \
  trainer.n_gpus_per_node=${n_gpus_per_node} \
  trainer.nnodes=${NNODES:-1} \
  trainer.total_epochs=${total_epochs} \
  trainer.total_training_steps=${total_training_steps} \
  trainer.resume_mode=${resume_mode} \
  trainer.resume_from_path=${resume_from_path} \
  trainer.val_before_train=${val_before_train} \
  "trainer.logger=${trainer_logger}" \
  trainer.save_freq=${save_freq} \
  trainer.test_freq=${test_freq} \
  trainer.default_local_dir="${default_local_dir}" \
  trainer.validation_data_dir="${validation_data_dir}" \
  +ray_kwargs.ray_init._temp_dir="${ray_tmpdir}" \
  +bilevel_rag.retrieval_audit_dir="${retrieval_audit_dir}" \
  +bilevel_rag.retrieval_audit_freq=${retrieval_audit_freq} \
  +bilevel_rag.retrieval_audit_max_events=${retrieval_audit_max_events} \
  +bilevel_rag.retrieval_audit_content_chars=${retrieval_audit_content_chars} \
  +bilevel_rag.retrieval_audit_prefix_chars=${retrieval_audit_prefix_chars} \
  +bilevel_rag.require_fsdp=true \
  +bilevel_rag.index_path="${index_file}" \
  +bilevel_rag.retriever_model="${retriever_model}" \
  +bilevel_rag.runtime_dir="${runtime_root}/runtime" \
  +bilevel_rag.checkpoint_dir="${runtime_root}/checkpoints" \
  +bilevel_rag.reload_url="${reload_url}" \
  +bilevel_rag.initial_eta_adapter_path="${initial_eta_adapter_path}" \
  +bilevel_rag.freeze_theta=${freeze_theta} \
  +bilevel_rag.disable_eta_updates=${disable_eta_updates} \
  +bilevel_rag.allow_missing_eta_checkpoint=${allow_missing_eta_checkpoint} \
  +bilevel_rag.eta_lr=${eta_lr} \
  +bilevel_rag.eta_weight_decay=0.0 \
  +bilevel_rag.internal_topk=${internal_topk} \
  "+bilevel_rag.internal_topk_stage_steps=${internal_topk_stage_steps}" \
  "+bilevel_rag.internal_topk_values=${internal_topk_values}" \
  +bilevel_rag.eta_rl_weight=${eta_rl_weight} \
  "+bilevel_rag.eta_rl_weight_stage_steps=${eta_rl_weight_stage_steps}" \
  "+bilevel_rag.eta_rl_weight_values=${eta_rl_weight_values}" \
  +bilevel_rag.eta_loss_normalization=${eta_loss_normalization} \
  +bilevel_rag.eta_loss_norm_ema_beta=${eta_loss_norm_ema_beta} \
  +bilevel_rag.eta_loss_norm_eps=${eta_loss_norm_eps} \
  +bilevel_rag.eta_loss_norm_clip=${eta_loss_norm_clip} \
  +bilevel_rag.retriever_rl_credit=${retriever_rl_credit} \
  +bilevel_rag.posterior_temperature=${posterior_temperature} \
  "+bilevel_rag.posterior_temperature_stage_steps=${posterior_temperature_stage_steps}" \
  "+bilevel_rag.posterior_temperature_values=${posterior_temperature_values}" \
  +bilevel_rag.q_temperature=${q_temperature} \
  "+bilevel_rag.q_temperature_stage_steps=${q_temperature_stage_steps}" \
  "+bilevel_rag.q_temperature_values=${q_temperature_values}" \
  "+bilevel_rag.eta_update_stage_steps=${eta_update_stage_steps}" \
  "+bilevel_rag.eta_update_intervals=${eta_update_intervals}" \
  +bilevel_rag.adapter_save_freq=${adapter_save_freq} \
  +bilevel_rag.retrieval_use_fp16=${retrieval_use_fp16} \
  +bilevel_rag.doc_vector_mmap=${doc_vector_mmap} \
  +bilevel_rag.theta_likelihood_micro_batch_size=${theta_likelihood_micro_batch_size} \
  +bilevel_rag.theta_likelihood_use_dynamic_bsz=${theta_likelihood_use_dynamic_bsz} \
  +bilevel_rag.theta_likelihood_sort_rows=${theta_likelihood_sort_rows} \
  +bilevel_rag.theta_likelihood_max_token_len_per_gpu=${theta_likelihood_max_token_len_per_gpu} \
  +bilevel_rag.theta_likelihood_adaptive_bsz=${theta_likelihood_adaptive_bsz} \
  +bilevel_rag.max_likelihood_length=${max_likelihood_length} \
  +bilevel_rag.eta_query_batch_size=${eta_query_batch_size} \
  +bilevel_rag.eta_update_chunk_size=${eta_update_chunk_size} \
  +bilevel_rag.eta_cpu_threads=${eta_cpu_threads} \
  +bilevel_rag.eta_remote_actor=${eta_remote_actor} \
  +bilevel_rag.eta_actor_num_cpus=${eta_actor_num_cpus} \
  +bilevel_rag.post_update_eta_metrics=${post_update_eta_metrics} \
  +bilevel_rag.post_update_eta_metric_max_events=${post_update_eta_metric_max_events} \
  "$@"
