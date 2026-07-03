# DeepSearch / VT-DeepSearch Stage 3 8B Smoke

Goal: run the smallest practical Qwen3-8B smoke with the official DeepSearch tool pair before submitting any formal 100-step reproduction.

Grounding:

- Paper Appendix A.5: Qwen3-8B, Google Search through SERPER/cache, DeepSearch reward.
- Official recipe: `examples/train/deepsearch/train_8b.sh`.
- Tool probes: `exp_logs/deepsearch_repro/stage1_plan_and_data.md`.
- Previous GPU smoke: `exp_logs/deepsearch_repro/stage2_gpu_smoke.md`.
- Ray startup guidance checked before changing launcher behavior: use explicit Ray startup/addressing instead of relying on implicit local `ray.init()` when local startup is unstable.

## Script

Added:

```text
scripts/tsubame/deepsearch_smoke_gpu1_8b_ipython_tool.sh
```

Resource request:

```text
gpu_1=1
h_rt=4:00:00
```

Important launcher behavior:

- Uses `Qwen/Qwen3-8B` by default.
- Uses the official DeepSearch tool pair: `google_search,ipython_code`.
- Starts a separate local Ray runtime for `ipython_code` before launching `tool_server.py`.
- Passes `RAY_ADDRESS` only to the tool-server process, then unsets it before trainer startup so the trainer can start its own Ray runtime.
- Uses `tool_server.py` direct mode instead of `serve.py` router to avoid the previously observed 60s backend health timeout.
- Keeps `trainer.rollout_data_dir=null` and `trainer.validation_data_dir=null`, matching framework defaults, to avoid optional rollout JSON dumping in smoke.

## Why This Smoke Is Not The Formal Reproduction

This smoke deliberately changes the official 8B recipe:

```text
resource: gpu_1=1 instead of 8 GPUs
train_batch_size: 1 instead of 128
rollout.n: 2 instead of 16
max_prompt_length: 768 instead of 2048
max_response_length: 256 instead of 8196
max_action_length: 256 instead of 8196
max_obs_length: 768 instead of 4096
max_turns: 2 instead of 5
gpu_memory_utilization: 0.18 instead of 0.6
trainer.val_before_train: False instead of True
trainer.save_freq/test_freq: -1 instead of 10
trainer.total_training_steps: 1 instead of 100
logger: ['console','file'] instead of ['console','wandb']
launcher: direct tool_server.py with prestarted Ray instead of serve.py --use_ray True
```

Reason: Qwen3-4B failed on single H100 during actor update, while Qwen3-1.7B passed. The 8B single-H100 smoke may OOM; this run is a low-cost diagnostic to classify the next failure mode before asking for larger resources.

## Submission

Submitted:

```text
ssh tsubame 'cd /work/1/ua04001/projects/selective-agentRL && qsub -g tga-digitaltwin scripts/tsubame/deepsearch_smoke_gpu1_8b_ipython_tool.sh'
```

Job:

```text
job_id: 8032982
host: r14n3
start_time: 2026-06-29 22:19:52 JST
end_time: 2026-06-29 22:29:12 JST
exit_status: 1
wallclock: 560.640s
maxvmem: 2.489T
maxrss: 89.626G
```

Logs:

```text
main log: /gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/deepsearch_smoke8b_gpu1.8032982.log
run dir: /gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/deepsearch_smoke8b/deepsearch-qwen_qwen3-8b-gpu1-smoke-ipython-tool-tsubame_8032982
trainer metrics jsonl: /gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/deepsearch_smoke8b/file_metrics/deepsearch_smoke8b/deepsearch-qwen_qwen3-8b-gpu1-smoke-ipython-tool-tsubame_8032982.jsonl
checkpoint dir: /gs/bs/tga-digitaltwin/sasya/selective-agentRL/checkpoints/deepsearch_smoke8b/deepsearch-qwen_qwen3-8b-gpu1-smoke-ipython-tool-tsubame_8032982
```

## Result

This run failed before finishing the first training step, but it passed the tool/server and trainer initialization checks:

- `Qwen/Qwen3-8B` snapshot resolved at `/gs/bs/tga-digitaltwin/sasya/hf-cache/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218`.
- The separately prestarted tool Ray runtime worked.
- `google_search,ipython_code` tool server became healthy.
- Both direct probes succeeded before trainer launch: Google cache/search request and `<python>print(2+2)</python>`.
- Dataset/config validation passed.
- Qwen3-8B FSDP actor/ref initialization passed.
- vLLM server initialized with `max_model_len=1024`, `tensor_parallel_size=1`, `max_num_seqs=8`, `max_num_batched_tokens=1024`, `gpu_memory_utilization=0.18`.

Failure point:

```text
ray::TaskRunner.run()
  trainer.fit()
  async_rollout_manager.generate_sequences()
  self.wake_up()
  ray::VerlToolvLLMHttpServer.wake_up()
  ray::WorkerDict.wake_up()
  fsdp_workers.py:657 rollout_mode()
  fsdp_utils.py:192 load_fsdp_model_to_gpu(self.actor_module_fsdp)
torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 738.00 MiB.
GPU 0 total: 93.09 GiB
free at failure: 54.81 MiB
process memory in use: 92.94 GiB
```

Interpretation: the official DeepSearch tool pair and direct tool-server workaround are viable. A single H100 is not enough for a Qwen3-8B VerlTool rollout/training smoke even with very small batch/sequence settings and `gpu_memory_utilization=0.18`, because the actor FSDP parameter transfer during rollout wake-up exhausts GPU memory.

Next step: run the same minimal 8B smoke on more than one GPU, preferably following the existing TSUBAME multi-host Ray pattern used by Search-R1 for `gpu_1=N`. This should keep all non-resource parameters aligned with this smoke while changing only the Ray/TSUBAME resource layout.

## Follow-up: 2-GPU Multi-host Smoke

Added:

```text
scripts/tsubame/deepsearch_smoke_gpu1x2_8b_ipython_tool.sh
```

Purpose: check whether the single-H100 OOM is relieved by FSDP sharding across two H100s, while still using the fast-starting `gpu_1` queue before requesting larger resources.

Resource request:

```text
gpu_1=2
h_rt=4:00:00
```

Launcher behavior:

- Parses `$PE_HOSTFILE` and starts a Ray head plus one Ray worker, following the Search-R1 `gpu_1=N` wrapper pattern.
- Treats `gpu_1=2` as two Ray nodes with one GPU each: `trainer.n_gpus_per_node=1`, `trainer.nnodes=2`.
- Starts `tool_server.py` on the Ray head with `RAY_ADDRESS=$HEAD_IP:$RAY_PORT`, so `ipython_code` attaches to the prestarted Ray cluster instead of relying on implicit local `ray.init()`.
- Keeps direct `tool_server.py` rather than `serve.py` to avoid the known 60s router health timeout.

Differences from the single-H100 8B smoke:

```text
resource: gpu_1=2 instead of gpu_1=1
trainer.n_gpus_per_node: 1
trainer.nnodes: 2
train_batch_size: 2 instead of 1
val_batch_size: 2 instead of 1
ppo_mini_batch_size: 4 instead of 2
ray init: connect to prestarted multi-host Ray via +ray_kwargs.ray_init.address
```

Parameters intentionally kept the same as the single-H100 smoke:

```text
model: Qwen/Qwen3-8B
tool_type: google_search,ipython_code
rollout.n: 2
max_prompt_length: 768
max_response_length: 256
max_action_length: 256
max_obs_length: 768
max_turns: 2
gpu_memory_utilization: 0.18
max_num_batched_tokens: 1024
max_num_seqs: 8
trainer.total_training_steps: 1
trainer.val_before_train: False
trainer.save_freq/test_freq: -1
logger: ['console','file']
```

Submitted:

```text
ssh tsubame 'cd /work/1/ua04001/projects/selective-agentRL && qsub -g tga-digitaltwin scripts/tsubame/deepsearch_smoke_gpu1x2_8b_ipython_tool.sh'
```

Job:

```text
job_id: 8033094
status: deleted after launcher failure; superseded by fixed script
main log: /gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/deepsearch_smoke8b_gpu1x2.8033094.log
```

Outcome:

```text
failed before Ray/trainer startup
reason: launcher exported PYTHONPATH before conda activate, causing the repo Ray hidepid compatibility hook to run under conda's base Python and pollute the shell activation output
fix: move VERLTOOL_RAY_HIDEPID_COMPAT and PYTHONPATH exports after conda activate, matching the passing single-GPU smoke script
```

Resubmitted fixed launcher:

```text
job_id: 8033100
main log: /gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/deepsearch_smoke8b_gpu1x2.8033100.log
status: failed during actor update
run dir: /gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/deepsearch_smoke8b/deepsearch-qwen_qwen3-8b-gpu1x2-smoke-ipython-tool-tsubame_8033100
trainer log: /gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/deepsearch_smoke8b/deepsearch-qwen_qwen3-8b-gpu1x2-smoke-ipython-tool-tsubame_8033100/trainer.log
metrics jsonl: /gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/deepsearch_smoke8b/file_metrics/deepsearch_smoke8b/deepsearch-qwen_qwen3-8b-gpu1x2-smoke-ipython-tool-tsubame_8033100.jsonl
qacct: exit_status=1, wallclock=594.007s, maxvmem=8.563T, maxrss=105.829G, max_usage_in_bytes=96.001G
```

What passed:

- TSUBAME `gpu_1=2` allocation started on two one-GPU hosts: `r7n7` and `r19n2`.
- Multi-host Ray cluster reached `READY 2.0` GPUs.
- `Qwen/Qwen3-8B` resolved to the cached snapshot.
- `google_search,ipython_code` tool server initialized on the Ray head and both pre-trainer probes completed.
- Trainer config validation, dataset sampling, Qwen3-8B FSDP initialization, NCCL two-rank setup, and vLLM initialization passed.
- Rollout started: 4 prompts were dispatched to 2 agent loop workers, and both workers finished their 2 tasks.
- Async reward computation started.

Failure:

```text
ray.exceptions.RayTaskError(ActorDiedError)
  trainer.fit()
  ray_trainer.py:1259 actor_output = self.actor_rollout_wg.update_actor(batch)
  RayWorkerGroup.update_actor(batch)

dead actor:
  class_name: WorkerDict
  actor_id: 9218f8f10e30ee73a20ec9b906000000
  pid: 447117
  name: JJgfnHWorkerDict_1:0
  ip: 10.28.10.71

Ray detail:
  Worker unexpectedly exits with connection error code 2 / End of file.
```

Interpretation: `gpu_1=2` avoids the single-H100 CUDA OOM at rollout wake-up, but the `gpu_1` host memory/cgroup is still too tight for Qwen3-8B actor update. There is no `torch.OutOfMemoryError: CUDA out of memory` in this run; the qacct memory numbers hit the `gpu_1` slice shape (`max_usage_in_bytes=96.001G`, `maxrss=105.829G`), so this is most likely host RAM/cgroup OOM on the head worker during actor update.

Next resource check: try a 2-GPU same-host smoke on `node_h=1` before moving to 4/8 GPUs. This keeps the same model and smoke hyperparameters but gives a single 2-H100 allocation with more host RAM and avoids multi-host `gpu_1` CPU-memory pressure.

## Follow-up: 2-GPU Same-host Smoke

Added:

```text
scripts/tsubame/deepsearch_smoke_nodeh1_8b_ipython_tool.sh
```

Purpose: rerun the same 2-GPU Qwen3-8B smoke on one `node_h=1` allocation after `gpu_1=2` failed at actor update with host memory/cgroup pressure.

Resource request:

```text
node_h=1
h_rt=4:00:00
```

Launcher behavior:

- Reuses `scripts/tsubame/deepsearch_smoke_gpu1x2_8b_ipython_tool.sh`.
- Overrides the Ray layout to one host with two GPUs: `EXPECTED_RAY_HOSTS=1`, `RAY_GPUS_PER_HOST=2`, `RAY_NUM_GPUS_PER_NODE=2`, `trainer.n_gpus_per_node=2`, `trainer.nnodes=1`.
- Keeps the same smoke hyperparameters as job `8033100`.
- Sets `DEEPSEARCH_RESOURCE_LABEL=nodeh1` so log/run directories are not confused with the `gpu_1=2` run.

Submitted:

```text
ssh tsubame 'cd /work/1/ua04001/projects/selective-agentRL && qsub -g tga-digitaltwin scripts/tsubame/deepsearch_smoke_nodeh1_8b_ipython_tool.sh'
```

Job:

```text
job_id: 8033124
main log: /gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/deepsearch_smoke8b_nodeh1.8033124.log
host: r18n9
start_time: 2026-06-29 22:55:20 JST
end_time: 2026-06-29 23:03:00 JST
exit_status: 0
wallclock: 494.298s
maxvmem: 8.635T
maxrss: 275.293G
max_usage_in_bytes: 260.607G
```

Logs:

```text
main log: /gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/deepsearch_smoke8b_nodeh1.8033124.log
run dir: /gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/deepsearch_smoke8b/deepsearch-qwen_qwen3-8b-nodeh1-smoke-ipython-tool-tsubame_8033124
trainer log: /gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/deepsearch_smoke8b/deepsearch-qwen_qwen3-8b-nodeh1-smoke-ipython-tool-tsubame_8033124/trainer.log
metrics jsonl: /gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/deepsearch_smoke8b/file_metrics/deepsearch_smoke8b/deepsearch-qwen_qwen3-8b-nodeh1-smoke-ipython-tool-tsubame_8033124.jsonl
tool log: /gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/deepsearch_smoke8b/deepsearch-qwen_qwen3-8b-nodeh1-smoke-ipython-tool-tsubame_8033124/tool_server.log
```

Result:

- Passed end-to-end: tool server probes, trainer init, rollout, async reward, old log prob/ref, actor update, and final cleanup.
- The metrics jsonl contains 1 record for `training/global_step=1`.
- `verl_tool/valid_traj/mean=1.0`.
- `verl_tool/tool_call_success/mean=1.0`.
- `critic/score/mean=0.05000000074505806`.
- `response_length/mean=256.0`, `response_length/clip_ratio=1.0`.
- `num_turns/mean=1.5`.
- `timing_s/gen=16.90838088747114`.
- `timing_s/reward=0.101940693333745`.
- `timing_s/old_log_prob=4.926137630827725`.
- `timing_s/ref=24.860049359500408`.
- `timing_s/update_actor=24.6308948174119`.
- `timing_s/step=71.44443336687982`.
- `perf/max_memory_allocated_gb=92.95680952072144`.
- `perf/max_memory_reserved_gb=108.02734375`.
- `perf/cpu_memory_used_gb=260.0749931335449`.
- `perf/total_num_tokens=2070`.
- `perf/throughput=14.486782961593265`.

Interpretation: the earlier 8B failures were resource-layout issues, not a fundamental DeepSearch tool or trainer startup issue. Single-H100 fails on CUDA memory during rollout wake-up; multi-host `gpu_1=2` fails under the small `gpu_1` host-memory/cgroup shape during actor update; same-host `node_h=1` with two H100s and larger host memory completes the full 1-step smoke.

Remaining deviation from the official DeepSearch reproduction: this is still a smoke, not the paper run. It uses reduced batch/sequence/turn settings and `total_training_steps=1`; the official 8B recipe uses 8 GPUs, `train_batch_size=128`, `rollout.n=16`, `max_prompt_length=2048`, `max_response_length=8196`, `max_action_length=8196`, `max_obs_length=4096`, `max_turns=5`, `gpu_memory_utilization=0.6`, and `total_training_steps=100`.
