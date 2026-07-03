# Search-R1 8xH100 W&B Baseline Log

Date: 2026-06-29 JST

Goal: run the Search-R1 / VT-Search reproduction baseline with the official 8-GPU global batch shape where possible, attach W&B to entity `team-sasya`, and keep the run algorithmically unchanged from the Search-R1 recipe.

## Sources Reviewed

- Paper: `docs/papers/verltool_2509.01055v1.pdf`
  - Appendix A.2 describes VT-Search as knowledge QA with a FAISS search retriever.
  - Appendix A.7 Table 9 lists VT-Search training/eval settings.
- Local Search-R1 plan: `docs/plans/plans_1.md`
  - First milestone is to run the unmodified Search-R1 / VT-Search reproduction pipeline and collect a trusted baseline curve.
  - Do not add bilevel RAG, LoRA, reweighting, reward changes, or algorithm changes in this phase.
- Official/local recipe notes captured in `exp_logs/search_r1_repro/stage3_baseline_plan.md`
  - Base model: `Qwen/Qwen2.5-7B`
  - Algorithm: GRPO
  - Official recipe resource shape: `trainer.n_gpus_per_node=8`
  - Official recipe run length: `trainer.total_training_steps=1005`
  - Pilot run length: `trainer.total_training_steps=40`
- TSUBAME runbook: `docs/tsubame_runbook.md`
  - Use `/gs/bs/tga-digitaltwin/sasya/selective-agentRL` for large data, logs, checkpoints, W&B cache, and output.
  - Do not run Ray, vLLM, model loading, or training on login nodes.
  - `gpu_1=N` is treated as multi-host single-GPU allocation; same-process multi-GPU visibility should use `node_f` / `node_h`.

## Scripts And Code Used

- Main TSUBAME wrapper: `scripts/tsubame/search_r1_baseline_gpu1x8_wandb.sh`
- Training runner: `scripts/search_r1_baseline_train.sh`
- Ray hidepid compatibility:
  - `verl_tool/trainer/ray_compat.py`
  - `scripts/ray_hidepid_compat/sitecustomize.py`
- TSUBAME qrsh debug helper: `scripts/tsubame/debug_qrsh_inherit_gpu1x2.sh`

Relevant implementation notes:

- `scripts/search_r1_baseline_train.sh` accepts external Ray through:

```bash
RAY_INIT_ADDRESS="$head_ip:$ray_port"
```

- The 8H wrapper launches one Ray head plus seven Ray workers through `qrsh -inherit`.
- `VERLTOOL_RAY_HIDEPID_COMPAT=1` is enabled because TSUBAME hides cross-user process details, and Ray's resource isolation probes otherwise hit `psutil.AccessDenied`.

## Resource Shape

Requested TSUBAME resource:

```bash
#$ -l gpu_1=8
#$ -l h_rt=24:00:00
```

Observed allocation for current run:

```text
r10n6:8, r14n4:8, r16n2:8, r17n1:8, r18n5:8, r22n4:8, r22n5:8, r9n8:8
```

Interpretation:

- This is 8 hosts with 1 full H100 visible on each host.
- It is not a single 8-GPU node.
- Ray cluster resources reached:

```text
{"CPU": 64.0, "GPU": 8.0, "accelerator_type:H100": 8.0, ...}
READY 8.0
```

## Data And Model

Data:

```text
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/data/search_r1/training_data/train.parquet
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/data/search_r1/training_data/test.parquet
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/data/search_r1/retriever_index/e5_Flat.index
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/data/search_r1/retriever_index/wiki-18.jsonl
```

Model snapshot:

```text
/gs/bs/tga-digitaltwin/sasya/hf-cache/hub/models--Qwen--Qwen2.5-7B/snapshots/d149729398750b98c0af14eb82c78cfe92750796
```

## Current Submitted Runs

4xH100 pilot, still queued at 2026-06-29 07:34 JST:

```bash
ssh tsubame 'cd /work/1/ua04001/projects/selective-agentRL && qsub -g tga-digitaltwin scripts/tsubame/search_r1_baseline_node_f.sh'
```

- Job ID: `8026554`
- Resource: `node_f=1`
- State: `qw`

8xH100 W&B pilot, currently running at 2026-06-29 07:34 JST:

```bash
ssh tsubame 'cd /work/1/ua04001/projects/selective-agentRL && qsub -g tga-digitaltwin scripts/tsubame/search_r1_baseline_gpu1x8_wandb.sh'
```

- Job ID: `8026586`
- Resource: `gpu_1=8`
- State: `r`
- Queue: `all.q@r14n4`
- Slots: `64`
- W&B entity: `team-sasya`
- W&B project: `search_r1_baseline`
- W&B run id: `2a7ru38c`
- W&B run name: `search-r1-7b-pilot40-8h100-wandb-tsubame_8026586`
- W&B URL: `https://wandb.ai/team-sasya/search_r1_baseline/runs/2a7ru38c`

## Hyperparameters For Job 8026586

Core recipe:

```text
algorithm.adv_estimator=grpo
reward_model.reward_manager=search_r1_qa_em
reward_model.launch_reward_fn_async=True
actor_rollout_ref.model.path=/gs/bs/tga-digitaltwin/sasya/hf-cache/hub/models--Qwen--Qwen2.5-7B/snapshots/d149729398750b98c0af14eb82c78cfe92750796
actor_rollout_ref.actor.optim.lr=1e-6
actor_rollout_ref.actor.optim.lr_warmup_steps=10
actor_rollout_ref.actor.ppo_mini_batch_size=64
actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1
actor_rollout_ref.actor.use_kl_loss=True
actor_rollout_ref.actor.kl_loss_coef=0.0001
algorithm.kl_ctrl.kl_coef=0
actor_rollout_ref.rollout.name=vllm
actor_rollout_ref.rollout.mode=async
actor_rollout_ref.rollout.n=16
actor_rollout_ref.rollout.temperature=1.0
actor_rollout_ref.rollout.top_p=1.0
actor_rollout_ref.rollout.top_k=-1
actor_rollout_ref.rollout.val_kwargs.temperature=0.0
actor_rollout_ref.rollout.val_kwargs.top_p=1.0
actor_rollout_ref.rollout.val_kwargs.n=1
```

Batch and length settings:

```text
data.train_batch_size=512
data.val_batch_size=512
data.train_max_samples=-1
data.val_max_samples=2048
data.max_prompt_length=4096
data.max_response_length=4096
actor_rollout_ref.agent.max_prompt_length=4096
actor_rollout_ref.agent.max_response_length=4096
actor_rollout_ref.agent.max_start_length=4096
actor_rollout_ref.agent.max_obs_length=1024
actor_rollout_ref.agent.max_turns=2
actor_rollout_ref.agent.val_max_turns=2
actor_rollout_ref.agent.max_action_length=2048
actor_rollout_ref.agent.mask_observations=True
actor_rollout_ref.agent.tool_call_timeout=180
actor_rollout_ref.agent.max_concurrent_trajectories=1024
```

8H resource/config adaptation:

```text
trainer.n_gpus_per_node=1
trainer.nnodes=8
+ray_kwargs.ray_init.address=10.30.2.142:6379
+ray_kwargs.ray_init.include_dashboard=False
+ray_kwargs.ray_init._temp_dir=/local/8026586/ray
actor_rollout_ref.rollout.tensor_model_parallel_size=1
actor_rollout_ref.rollout.gpu_memory_utilization=0.4
actor_rollout_ref.rollout.max_num_seqs=512
actor_rollout_ref.rollout.max_num_batched_tokens=8192
actor_rollout_ref.rollout.agent.num_workers=8
```

Trainer/logging:

```text
trainer.logger=['console','file','wandb']
trainer.project_name=search_r1_baseline
trainer.experiment_name=search-r1-7b-pilot40-8h100-wandb-tsubame_8026586
trainer.val_before_train=True
trainer.resume_mode=auto
trainer.save_freq=10
trainer.test_freq=20
trainer.total_epochs=15
trainer.total_training_steps=40
trainer.log_val_generations=16
+trainer.remove_previous_ckpt_in_save=True
trainer.max_actor_ckpt_to_keep=2
trainer.max_critic_ckpt_to_keep=2
```

Retriever and tool:

```text
RETRIEVER_URL=http://10.30.2.142:8001/retrieve
RETRIEVER_TOPK=3
RETRIEVER_TIMEOUT=120
TOOL_SERVER_URL=http://10.30.2.142:30918/get_observation
TOOL_WORKERS=8
TOOL_MAX_CONCURRENT_REQUESTS=256
TOOL_REQUEST_TIMEOUT=180
```

## Known Deviation From Official Search-R1 Recipe

The 8H run uses CPU FAISS for the retriever:

```text
RETRIEVER_FAISS_GPU=0
```

Reason:

- The official Search-R1 recipe uses GPU FAISS.
- On TSUBAME `gpu_1=8`, the retriever runs on the Ray head host and sees only the head host's single H100.
- Loading the full `e5_Flat.index` into GPU FAISS on that one H100 failed with FAISS `cudaMalloc` out-of-memory while allocating roughly 32 GB `FlatData`.
- CPU FAISS passed the retriever readiness probe and keeps the training algorithm, data, reward, and rollout setup unchanged.

This should be treated as a resource-layout deviation, not an algorithmic change. A closer official-resource reproduction would need a same-host 8-GPU allocation or a retriever setup whose GPU index is distributed/sharded in a supported way.

## Parameter Differences Versus Paper / Official Recipe

As of job `8026586`, this is an 8-GPU pilot baseline. It is not yet a full-length final paper reproduction.

Matched VT-Search / Search-R1 settings:

- GRPO: `algorithm.adv_estimator=grpo`
- Model: `Qwen/Qwen2.5-7B`
- Rollout batch size: `data.train_batch_size=512`
- Rollout samples: `actor_rollout_ref.rollout.n=16`
- Gradient / PPO mini batch size: `actor_rollout_ref.actor.ppo_mini_batch_size=64`
- Train temperature/top-p: `1.0 / 1.0`
- Eval temperature/top-p: `0.0 / 1.0`
- Learning rate: `1e-6`
- KL: `actor_rollout_ref.actor.kl_loss_coef=0.0001`, `algorithm.kl_ctrl.kl_coef=0`
- Max turns: train/eval `2`
- MTRL: disabled
- Lengths: prompt `4096`, response `4096`, action `2048`, observation `1024`
- Action stop tokens: `</search>,</answer>`
- Reward manager: `search_r1_qa_em`
- E5 retriever, `topk=3`, Search-R1 train/test parquet generated from the local recipe.

Known differences:

| Item | Paper / official recipe | Current job `8026586` | Reason / impact |
| --- | --- | --- | --- |
| Training length | Official `train_7b.sh`: `total_training_steps=1005` | `trainer.total_training_steps=40` | Pilot curve and systems validation only; not final full reproduction. |
| GPU layout | Official recipe: `trainer.n_gpus_per_node=8`, `trainer.nnodes=1` | `trainer.n_gpus_per_node=1`, `trainer.nnodes=8` | TSUBAME `gpu_1=8` allocated 8 hosts with 1 H100 each. Same total GPU count, different communication/resource layout. |
| FAISS backend | README/recipe starts retriever with `--faiss_gpu` | `RETRIEVER_FAISS_GPU=0`, CPU FAISS | GPU FAISS OOMed on the head host's single H100 under `gpu_1=8`. This affects latency/resource behavior, not intended algorithm. |
| Validation size | Official recipe does not set `data.val_max_samples`; `test.parquet` has 51,713 rows | `data.val_max_samples=2048` | Pilot validation cap to control startup cost; final paper-score eval needs full validation. |
| Validation batch size | Official `train_7b.sh`: `data.val_batch_size=2048` | `data.val_batch_size=512` | Pilot memory/scheduling setting; current verl logs warn validation batch size is deprecated and whole validation datasets are scheduled by inference engine. |
| vLLM GPU memory utilization | Official script variable defaults to `0.8`, with comment recommending lower `0.4/0.5` if OOM/stuck | `actor_rollout_ref.rollout.gpu_memory_utilization=0.4` | Stability setting inherited from successful smoke and official script comment. |
| Runtime plumbing | Not in paper | External Ray address, Ray hidepid patch, W&B entity, file logger, checkpoint retention, TSUBAME paths | Infrastructure only; recorded for reproducibility. |

## Logs And Output Paths

Main job log:

```text
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/search_r1_baseline_8h_wandb.8026586.log
```

Trainer log:

```text
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/search_r1_baseline/search-r1-7b-pilot40-8h100-wandb-tsubame_8026586.trainer.log
```

Overrides:

```text
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/search_r1_baseline/search-r1-7b-pilot40-8h100-wandb-tsubame_8026586.overrides.txt
```

Retriever log:

```text
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/search_r1_baseline/retriever_8h.8026586.log
```

Ray logs:

```text
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/search_r1_baseline/ray_head.8026586.log
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/search_r1_baseline/ray_worker.8026586.*.log
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/search_r1_baseline/ray_resources.8026586.log
```

Environment freezes:

```text
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/env/pip_freeze_verltool.baseline_8h.8026586.txt
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/env/pip_freeze_search_retriever.baseline_8h.8026586.txt
```

Checkpoint root:

```text
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/checkpoints/search_r1_baseline/search-r1-7b-pilot40-8h100-wandb-tsubame_8026586
```

W&B local directory:

```text
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/wandb/wandb/run-20260629_073330-2a7ru38c
```

## Status At 2026-06-29 07:34 JST

Confirmed:

- Ray reached 8 GPUs.
- Retriever readiness probe passed.
- Tool server probe passed.
- `verltool` and `search-retriever` pip freeze files were written.
- W&B online logging initialized under `team-sasya/search_r1_baseline`.
- Trainer config validation passed.
- Train dataloader size: `331`.
- Val dataloader size: `102`.
- Total training steps: `40`.
- vLLM HTTP servers started across the 8 Ray nodes.
- Initial validation at `global_steps=0` began and reward-manager sample output appeared.

Not yet confirmed at this timestamp:

- First training-step metric after initial validation.
- First checkpoint.
- Final 40-step completion.

## Status Update At 2026-06-29 07:37 JST

The job is still running:

```text
job_state=r
wallclock=00:15:38
exec_host_list=r10n6:8, r14n4:8, r16n2:8, r17n1:8, r18n5:8, r22n4:8, r22n5:8, r9n8:8
cgroups failcnt=0
```

Initial validation is still in progress. The trainer log shows multiple reward-manager examples and no fatal traceback/OOM/killed message. It also shows repeated agent-loop retry messages:

```text
Attempt 1 failed due to timeout: . traj_id: [...]. Retrying...
```

Interpretation at this point:

- This is not a failed TSUBAME job.
- It means some validation trajectories exceeded the agent-loop attempt timeout and are being retried.
- The current run uses `RETRIEVER_TIMEOUT=120`, `AGENT_TOOL_CALL_TIMEOUT=180`, and `TOOL_REQUEST_TIMEOUT=180`.
- If these retries persist or prevent the run from reaching the first training step, the next safe intervention is to inspect tool-server/retriever latency logs and consider reducing `VAL_MAX_SAMPLES` for the pilot validation, rather than changing the algorithm.

## Failed Attempts Before Current Run

- `8026571`: Ray head failed under TSUBAME hidepid / `psutil.AccessDenied`.
- `8026572`: Ray head fixed, plain SSH workers did not stay alive.
- `8026573`: `qrsh` not found in default PATH.
- `8026575`: `qrsh -inherit` tasks hung without the final working flags.
- `8026579`: short 2-GPU debug job confirmed `qrsh -inherit -verbose -nostdin -noshell -V` works.
- `8026580`: worker startup hung due module/conda initialization in worker shell.
- `8026581`: Ray worker rejected `--include-dashboard=False`; that flag is head-only.
- `8026583`: 8-GPU Ray cluster reached ready state, but GPU FAISS retriever OOMed on the head's single H100.
- `8026584`: CPU retriever probe passed, then script exited 127 due batch shell/conda hook issue.
- `8026586`: current running job after switching to CPU FAISS and absolute Python paths.

## Monitoring Commands

```bash
ssh tsubame 'qstat -u ua04001'
ssh tsubame 'tail -240 /gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/search_r1_baseline/search-r1-7b-pilot40-8h100-wandb-tsubame_8026586.trainer.log'
ssh tsubame 'grep -i -E "wandb|global_steps|step|val|validation|reward|ERROR|Traceback|OOM|out of memory|Killed" /gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/search_r1_baseline/search-r1-7b-pilot40-8h100-wandb-tsubame_8026586.trainer.log | tail -160'
ssh tsubame 'qstat -j 8026586 | grep -E "job_state|usage|hard resource_list|queue_name|exec_host_list|error reason|failed"'
```
