# BRIDGE Search-R1 Formal 200-Step Run Manifest

Last updated: 2026-07-03 15:00 JST.

This manifest records the intended formal BRIDGE/Search-R1 7B run submitted as
TSUBAME job `8059932`. The job is still queued at the time of writing.

## Job

```text
job_id=8059932
job_name=bridge_200
state=qw
submitted_at=2026-07-03 13:23:44 JST
script=scripts/tsubame/bridge_search_r1_nodef2_formal200_wandb.sh
stdout=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/bridge_search_r1_formal200_nodef2_wandb.$JOB_ID.log
resource=node_f=2
h_rt=24:00:00
expected_ray_hosts=2
expected_ray_gpus=8
ray_gpus_per_host=4
ray_num_cpus_per_node=32
```

Do not submit a duplicate formal job while `8059932` is active in `qstat`.

## Script Chain

Formal wrapper:

```text
scripts/tsubame/bridge_search_r1_nodef2_formal200_wandb.sh
```

Shared TSUBAME Ray launcher:

```text
scripts/tsubame/bridge_search_r1_gpu1x8_wandb.sh
```

Training entry copied into the job temp script directory at runtime:

```text
verl_tool/bilevel_rag/scripts/train_search_r1_3b_bilevel.sh
```

Trainer entry:

```text
python -m verl_tool.bilevel_rag.trainer.main_ppo
```

## Environment

```text
module cuda=12.8.0
module nccl=2.29.3
module miniconda=24.1.2
training_env=/work/1/ua04001/venvs/verltool-bridge
retriever_env=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/envs/bridge-retriever-faissgpu18
retriever_python=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/envs/bridge-retriever-faissgpu18/bin/python
hf_home=/gs/bs/tga-digitaltwin/sasya/hf-cache
wandb_mode=online
wandb_entity=team-sasya
wandb_project=bridge_search_r1
```

The retriever env is intentionally separate from the training env so FAISS GPU
packages do not mutate the shared training stack.

## Model And Data

Resolved model/cache paths are written at runtime under
`logs/bridge_search_r1/model_path.$JOB_ID.txt` and
`logs/bridge_search_r1/retriever_model_path.$JOB_ID.txt`.

Expected logical identifiers and data paths:

```text
policy_model=Qwen/Qwen2.5-7B
retriever_model=intfloat/e5-base-v2
train_data=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/data/search_r1/training_data/train.parquet
val_data=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/data/search_r1/training_data/test.parquet
faiss_index=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/data/search_r1/retriever_index/e5_Flat.index
corpus=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/data/search_r1/retriever_index/wiki-18.jsonl
```

## Output Paths

Runtime run name:

```text
bridge-search-r1-7b-formal200-nodef2-wandb-tsubame_8059932
```

Expected output roots:

```text
checkpoint_root=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/checkpoints/bridge_search_r1/bridge-search-r1-7b-formal200-nodef2-wandb-tsubame_8059932
runtime_root=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/outputs/bridge_search_r1/bridge-search-r1-7b-formal200-nodef2-wandb-tsubame_8059932
validation_dumps=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/bridge_search_r1/trajectory_dumps/bridge-search-r1-7b-formal200-nodef2-wandb-tsubame_8059932/validation
retrieval_audit=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/bridge_search_r1/trajectory_dumps/bridge-search-r1-7b-formal200-nodef2-wandb-tsubame_8059932/retrieval_audit
overrides_record=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/bridge_search_r1/bridge-search-r1-7b-formal200-nodef2-wandb-tsubame_8059932.overrides.txt
pip_freeze=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/env/pip_freeze_verltool.bridge_search_r1.8059932.txt
```

These files do not exist until the job starts.

## Training Hyperparameters

```text
algorithm=grpo
total_training_steps=200
total_epochs=15
train_batch_size=512
val_batch_size=2048
train_max_samples=-1
val_max_samples=-1
val_before_train=True
save_freq=10
test_freq=20
resume_mode=disable
resume_from_path=null
trainer_logger=["console","wandb"]
```

Actor/Rollout:

```text
actor_strategy=fsdp
actor_lr=1e-6
actor_lr_warmup_steps=10
ppo_mini_batch_size=64
ppo_micro_batch_size_per_gpu=1
logprob_micro_batch_size_per_gpu=8
actor_ppo_max_token_len_per_gpu=8196
actor_use_dynamic_bsz=True
actor_use_kl_loss=True
actor_kl_loss_coef=0.0001
actor_kl_loss_type=low_var_kl
actor_entropy_coeff=0
actor_fsdp_param_offload=True
actor_fsdp_optimizer_offload=True
actor_fsdp_size=-1
rollout_engine=vllm
rollout_mode=async
rollout_n=16
tensor_model_parallel_size=1
gpu_memory_utilization=0.25
max_num_seqs=256
temperature=1.0
top_p=1.0
top_k=-1
free_cache_engine=True
enforce_eager=False
```

Agent/tool interaction:

```text
agent_loop=bilevel_verltool_agent
agent_num_workers=8
max_prompt_length=4096
max_response_length=4096
max_obs_length=1024
max_action_length=2048
max_turns=2
tool_call_timeout=120
action_stop_tokens=</search>,</answer>
additional_eos_token_ids=[151645]
mask_observations=True
enable_mtrl=False
topk_visible_to_policy=3
tool_workers=8
```

## Retriever And Bilevel Hyperparameters

Retriever:

```text
faiss_gpu=1
retriever_port=8002
retriever_timeout=120
retriever_host=0.0.0.0
retrieval_use_fp16=false
topk_visible_to_policy=3
server_internal_topk=max(INTERNAL_TOPK_VALUES)=20
```

Eta schedule and objective:

```text
eta_lr=5e-5
eta_weight_decay=0.0
eta_rl_weight=0.8
eta_rl_weight_stage_steps=[]
eta_rl_weight_values=[0.8]
eta_loss_normalization=none
eta_loss_norm_ema_beta=0.95
eta_loss_norm_eps=1e-8
eta_loss_norm_clip=100.0
retriever_rl_credit=posterior_topk
posterior_temperature=0.5
posterior_temperature_stage_steps=[]
posterior_temperature_values=[0.5]
q_temperature=0.4
q_temperature_stage_steps=[]
q_temperature_values=[0.4]
internal_topk_stage_steps=[100]
internal_topk_values=[10,20]
eta_update_stage_steps=[25,100]
eta_update_intervals=[2,4,8]
adapter_save_freq=20
```

Theta-likelihood and eta diagnostics:

```text
theta_likelihood_micro_batch_size=8
theta_likelihood_use_dynamic_bsz=true
theta_likelihood_sort_rows=true
theta_likelihood_max_token_len_per_gpu=8192
theta_likelihood_adaptive_bsz=false
max_likelihood_length=512
eta_query_batch_size=256
post_update_eta_metrics=true
post_update_eta_metric_max_events=512
freeze_theta=false
disable_eta_updates=false
allow_missing_eta_checkpoint=false
initial_eta_adapter_path=null
```

Retrieval audit:

```text
retrieval_audit_freq=20
retrieval_audit_max_events=0
retrieval_audit_content_chars=2048
retrieval_audit_prefix_chars=1024
```

## First Runtime Gates

When `8059932` enters `r`, verify these in order:

```text
Ray READY 8.0
training env imports and pip freeze written
retriever env: faiss 1.8.0, gpus >= 1
retriever /health 200
retriever /retrieve 200
tool server /health 200
tool server /get_observation 200
W&B online run appears under team-sasya/bridge_search_r1
initial full validation starts because val_before_train=True
first train step emits bilevel/* metrics
global_step_10 checkpoint appears if step 10 is reached
```

Primary W&B metric guide:

```text
exp_logs/bridge_search_r1/wandb_metrics_catalog.md
```

## Resume Plan

Prepared but not submitted:

```text
scripts/tsubame/bridge_search_r1_nodef2_formal200_resume_wandb.sh
```

Resume safeguards:

```text
refuses if source job 8059932 is still active
requires latest_checkpointed_iteration.txt
requires global_step_N/data.pt
requires global_step_N/actor/
refuses if N >= 200
```

Resume intentionally changes:

```text
val_before_train=False
run_name=bridge-search-r1-7b-formal200-nodef2-wandb-tsubame_8059932
resume_mode=auto
resume_from_path=null
```

All other formal hyperparameters stay aligned with this manifest.
