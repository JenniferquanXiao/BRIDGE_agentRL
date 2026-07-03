# DeepSearch / VT-DeepSearch Stage 2 GPU Smoke

Goal: run a minimal GPU smoke before any formal DeepSearch reproduction run.

Grounding:

- Paper target in Appendix A.5 uses Qwen3-8B and Google Search through SERPER/cache.
- Official local 8B recipe: `examples/train/deepsearch/train_8b.sh`.
- Local 4B recipe: `examples/train/deepsearch/train_4b.sh`.
- Stage 1 tool probes: `exp_logs/deepsearch_repro/stage1_plan_and_data.md`.
- TSUBAME runbook: `docs/tsubame_runbook.md`.

## Why This Smoke Is Not The Formal Reproduction

This smoke deliberately changes the official 8B recipe to reduce resource risk:

```text
model: Qwen/Qwen3-4B instead of Qwen/Qwen3-8B
tool_type: google_search,python_code instead of google_search,ipython_code
resource: gpu_1=1 instead of 8 GPUs
train_batch_size: 1 instead of 128
rollout.n: 2 instead of 16
max_prompt_length: 1024 instead of 2048
max_response_length: 512 instead of 8196/8192
max_action_length: 512 instead of 8196/2048
max_turns: 2 instead of 5 for 8B or 3 for 4B
trainer.val_before_train: False instead of True
trainer.save_freq/test_freq: -1 instead of 10
trainer.total_training_steps: 1 instead of 100
logger: ['console','file'] instead of ['console','wandb']
```

Reason for the tool change:

- Stage 1 verified `google_search,python_code` through `serve.py` router in job `8031592`.
- Stage 1 did not verify `ipython_code`; job `8031563` timed out during Ray core worker registration.
- Exact 8B recipe reproduction remains blocked on `ipython_code` until we check official/upstream guidance or make a justified minimal code/launcher change.

## Script

Added:

```text
scripts/tsubame/deepsearch_smoke_gpu1_python_tool.sh
```

Resource request:

```text
gpu_1=1
h_rt=4:00:00
```

Key environment:

```text
conda env: /work/1/ua04001/conda/envs/verltool
HF_HOME=/gs/bs/tga-digitaltwin/sasya/hf-cache
DATA_ROOT=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/data
WANDB_MODE=offline
VERLTOOL_RAY_HIDEPID_COMPAT=1
PYTHONPATH includes scripts/ray_hidepid_compat and repo root
SERPER_API_KEY defaults to cache-only-dummy
```

The script:

- Symlinks `$REPO_ROOT/data/deepsearch` to the prepared TSUBAME dataset directory.
- Uses `huggingface_hub.snapshot_download` for `Qwen/Qwen3-4B` inside the compute job.
- Starts `verl_tool.servers.serve` with `google_search,python_code`, `use_ray=False`, and the Fire-safe quoted `tool_type` argument.
- Probes the tool server before training.
- Runs `verl_tool.trainer.main_ppo` for one training step with small data and no checkpoint save.

Submit command:

```bash
qsub -g tga-digitaltwin scripts/tsubame/deepsearch_smoke_gpu1_python_tool.sh
```

Status:

```text
job_id=8031601
status=failed early
exit_status=127
resource=gpu_1=1
host=r21n4
log=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/deepsearch_smoke_gpu1.8031601.log
reason=job exited before model/tool/trainer startup with shell command-not-found around VERLTOOL_RAY_HIDEPID_COMPAT; GPU memory was still unused.
action=add shell tracing and align VERLTOOL_RAY_HIDEPID_COMPAT export style with Search-R1 scripts before resubmission.

job_id=8031626
status=failed early
exit_status=127
resource=gpu_1=1
host=r21n4
log=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/deepsearch_smoke_gpu1.8031626.log
reason=PYTHONPATH included scripts/ray_hidepid_compat before conda activate; conda shell.posix imported sitecustomize.py and its diagnostic output was evaled as shell code.
action=move VERLTOOL_RAY_HIDEPID_COMPAT/PYTHONPATH setup after conda activate.

job_id=8031629
status=failed during actor update
exit_status=1
resource=gpu_1=1
host=r13n2
log=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/deepsearch_smoke_gpu1.8031629.log
run_dir=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/deepsearch_smoke/deepsearch-qwen3-4b-gpu1-smoke-python-tool-tsubame_8031629
model=Qwen/Qwen3-4B
model_snapshot=/gs/bs/tga-digitaltwin/sasya/hf-cache/hub/models--Qwen--Qwen3-4B/snapshots/1cfa9a7208912126459214e8b04321603b3df60c
what_worked=environment import, model snapshot, tool server, tool probe, Ray trainer config validation, dataset loading, FSDP/model load, vLLM startup, agent rollout dispatch, reward async startup
failure=WorkerDict actor died during update_actor; Ray reported worker SYSTEM_ERROR / connection error code 2.
interpretation=single-H100 Qwen3-4B smoke reached the update stage but is not reliable enough; likely resource/process crash during actor update rather than data/tool failure.
next_action=run same pipeline with MODEL_ID=Qwen/Qwen3-1.7B to get a complete end-to-end 1GPU pipeline smoke before escalating resources.

job_id=8031915
status=failed after rollout/reward, before actor update
exit_status=1
resource=gpu_1=1
host=r11n7
wallclock=368.847s
maxvmem=4.547T
log=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/deepsearch_smoke_gpu1.8031915.log
run_dir=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/deepsearch_smoke/deepsearch-qwen_qwen3-1.7b-gpu1-smoke-python-tool-tsubame_8031915
model=Qwen/Qwen3-1.7B
model_snapshot=/gs/bs/tga-digitaltwin/sasya/hf-cache/hub/models--Qwen--Qwen3-1.7B/snapshots/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e
what_worked=environment import, model snapshot, tool server, tool probe, Ray trainer config validation, dataset loading, FSDP/model load, vLLM startup, agent rollout dispatch, reward async startup
failure=trainer rollout dump failed in verl/verl/trainer/ppo/ray_trainer.py:_dump_generations with TypeError: Object of type int64 is not JSON serializable.
interpretation=1.7B smoke got past the point where the 4B run died; the current failure is in optional rollout JSON dumping, not in tool service, model loading, rollout, or reward.
next_action=rerun MODEL_ID=Qwen/Qwen3-1.7B with trainer.rollout_data_dir=null and trainer.validation_data_dir=null, matching the framework default config, before considering any framework code change.

job_id=8032653
status=passed
exit_status=0
resource=gpu_1=1
host=r14n6
wallclock=372.351s
maxvmem=4.446T
log=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/deepsearch_smoke_gpu1.8032653.log
run_dir=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/deepsearch_smoke/deepsearch-qwen_qwen3-1.7b-gpu1-smoke-python-tool-tsubame_8032653
metrics=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/deepsearch_smoke/file_metrics/deepsearch_smoke/deepsearch-qwen_qwen3-1.7b-gpu1-smoke-python-tool-tsubame_8032653.jsonl
model=Qwen/Qwen3-1.7B
model_snapshot=/gs/bs/tga-digitaltwin/sasya/hf-cache/hub/models--Qwen--Qwen3-1.7B/snapshots/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e
config_change=trainer.rollout_data_dir=null and trainer.validation_data_dir=null, matching framework defaults, to bypass optional rollout JSON dumping.
what_worked=environment import, model snapshot, tool server, tool probe, Ray trainer config validation, dataset loading, FSDP/model load, vLLM startup, agent rollout, reward async, old/ref logprob, actor update, file metrics logging.
key_metrics=global_step=1; reward_mean=0.05; tool_call_success_mean=1.0; valid_traj_mean=1.0; update_actor=12.744s; step=59.515s; max_memory_allocated=64.482GiB; cpu_memory_used=228.477GiB.
interpretation=DeepSearch minimal 1GPU pipeline is now end-to-end healthy with google_search,python_code and Qwen3-1.7B. This is still not a formal VT-DeepSearch reproduction because official 8B uses Qwen3-8B, n=16, batch=128, max_turns=5, 100 steps, and google_search,ipython_code.
```
