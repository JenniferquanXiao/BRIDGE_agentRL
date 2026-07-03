# Search-R1 Full 1005-Step 8xH100 W&B Run

Date: 2026-06-29 JST

Goal: submit the full Search-R1 / VT-Search 7B reproduction run with `trainer.total_training_steps=1005`, W&B online logging under `team-sasya`, and the closest practical TSUBAME resource shape for GPU FAISS.

## Correction From Previous Pilot

The previous 8H job was submitted as a 40-step pilot:

- Job: `8026586`
- Resource: `gpu_1=8`
- Run name: `search-r1-7b-pilot40-8h100-wandb-tsubame_8026586`
- It reached W&B and validation, but it was not the requested full 1005-step reproduction.
- It was deleted at 2026-06-29 07:56 JST before entering training steps.

The old 4xH100 queued pilot was also deleted:

- Job: `8026554`
- Resource: `node_f=1`
- State before deletion: queued

## What FAISS Means Here

FAISS is the vector search library used by the Search-R1 retriever. The Search-R1 / VT-Search pipeline works roughly as:

```text
question -> LLM emits <search> query -> E5 encoder embeds query -> FAISS searches Wikipedia index -> top-k docs returned -> LLM answers -> exact-match reward
```

In this repo, `--faiss_gpu` triggers:

```python
co = faiss.GpuMultipleClonerOptions()
co.useFloat16 = True
co.shard = True
self.index = faiss.index_cpu_to_all_gpus(self.index, co=co)
```

So GPU FAISS shards the dense Wikipedia index across all GPUs visible to the retriever process.

The deleted `gpu_1=8` job exposed only one H100 to the retriever head process, so GPU FAISS OOMed. The new job uses `node_f=2`: two full nodes, each with four visible H100s. The retriever on the head node should see four H100s and shard the FAISS index across them, which is closer to the official Search-R1 recipe than CPU FAISS on one head GPU.

## Submitted Full Run

Submit command:

```bash
ssh tsubame 'cd /work/1/ua04001/projects/selective-agentRL && qsub -g tga-digitaltwin scripts/tsubame/search_r1_baseline_nodef2_full1005_wandb.sh'
```

Result:

- Job ID: `8026647`
- Job name: `search_r1_1005`
- Submitted: `2026-06-29 07:58:28 JST`
- State at submit check: `qw`
- Resource: `node_f=2`
- Slots: `384`
- qstat hard resources: `gn_mig=8,h_rt=86400,m_mem_free=3.9G,njobs=1`
- TSUBAME env shows `NVIDIA_VISIBLE_DEVICES=0,1,2,3` per full node.
- Main log once started:

```text
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/search_r1_full1005_nodef2_wandb.$JOB_ID.log
```

Update:

- `8026647` was deleted while still queued after deciding to run additional preflight checks before spending `node_f=2`.
- Deletion time: approximately `2026-06-29 08:00 JST`.
- The full-run script is retained, but should be resubmitted only after preflight checks pass.

## Preflight Before Resubmitting Full Run

Planned lower-cost checks:

1. `scripts/tsubame/search_r1_retriever_gpu_nodeh_probe.sh`
   - Resource: `node_h=1`
   - Purpose: verify GPU FAISS retriever loads the full Search-R1 index and returns top-k docs when more than one same-host GPU is visible.
2. `scripts/tsubame/search_r1_baseline_nodef2_preflight1_wandb.sh`
   - Resource: `node_f=2`
   - Purpose: short 1-step integration check of two-node Ray, GPU FAISS retriever, tool server, W&B, and trainer before a 1005-step run.
   - This still uses `node_f=2`, so it should be submitted only after the `node_h=1` retriever probe and script/config checks pass.

Preflight status:

- `node_h=1` GPU FAISS retriever probe passed.
  - Job ID: `8026695`
  - Runtime: `2026-06-29 08:03:25` to `08:06:40 JST`
  - Exit status: `0`
  - Observed: `faiss 1.8.0 gpus 2`, `torch cuda True devices 2`
  - Probe output: `/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/search_r1_preflight/retriever_gpu_nodeh_probe.8026695.json`
  - This validates that GPU FAISS can load and query the full Search-R1 index when multiple same-host H100s are visible.
- `node_f=2` 1-step integration preflight submitted.
  - Job ID: `8026699`
  - Submitted: `2026-06-29 08:08:35 JST`
  - Script: `scripts/tsubame/search_r1_baseline_nodef2_preflight1_wandb.sh`
  - Initial state: `qw`
  - Purpose: verify two-node Ray, GPU FAISS retriever, tool server, W&B, and trainer before resubmitting `1005` steps.
  - Deleted while still queued after about 10 minutes, to avoid spending scarce `node_f` resources before cheaper multi-node checks.
- Added `scripts/tsubame/search_r1_baseline_nodeh2_preflight1_wandb.sh`.
  - Resource: `node_h=2`
  - Purpose: cheaper 2-host integration check with 2 GPUs per host, GPU FAISS, Ray, tool server, W&B, and trainer.
  - It does not replace the final `node_f=2` run, but it validates the multi-host/multi-GPU wrapper path before submitting the expensive full run.
- Added `scripts/tsubame/search_r1_baseline_nodeh1_preflight1_wandb.sh`.
  - Resource: `node_h=1`
  - Purpose: even cheaper single-host integration check of the updated generic wrapper with 2 visible H100s, GPU FAISS, Ray, tool server, W&B, and trainer.
  - It does not validate multi-node scheduling, but complements the earlier `gpu_1=8` multi-node Ray run and the `node_h=1` GPU FAISS retriever probe.
- `node_h=1` trainer preflight with initial validation enabled started but was stopped.
  - Job ID: `8026760`
  - Resource: `node_h=1`
  - It passed Ray startup, GPU FAISS retriever readiness, tool-server probe, W&B initialization, vLLM startup, config validation, and entered `global_steps=0` validation.
  - Observed config: `trainer.total_training_steps=1`, `trainer.val_before_train=True`, `data.val_max_samples=64`.
  - Unexpected observation: trainer printed `Size of train dataloader: 1325, Size of val dataloader: 809`, so `data.val_max_samples=64` did not reduce validation length in this run.
  - At approximately `2026-06-29 09:33 JST`, only 32 validation batches had completed; the job was registered for deletion to avoid spending hours on validation before testing a training step.
  - Stop command:

```bash
ssh tsubame 'qdel 8026760 2>&1 || true'
```

- The queued `node_h=2` preflight with the same initial-validation behavior was deleted before start.
  - Job ID: `8026753`
  - Delete command:

```bash
ssh tsubame 'qdel 8026753 2>&1 || true'
```

- Preflight scripts were adjusted so training-step preflights skip initial validation while the full 1005-step script keeps the official `trainer.val_before_train=True` path.
  - `scripts/tsubame/search_r1_baseline_nodeh1_preflight1_wandb.sh`: `VAL_BEFORE_TRAIN=False`, `RUN_PROFILE=preflight-train1-nodeh1-wandb`
  - `scripts/tsubame/search_r1_baseline_nodeh2_preflight1_wandb.sh`: `VAL_BEFORE_TRAIN=False`, `RUN_PROFILE=preflight-train1-nodeh2-wandb`
  - `scripts/tsubame/search_r1_baseline_nodef2_preflight1_wandb.sh`: `VAL_BEFORE_TRAIN=False`, `RUN_PROFILE=preflight-train1-nodef2-wandb`
  - `scripts/tsubame/search_r1_baseline_gpu1x8_wandb.sh` now explicitly forwards `VAL_BEFORE_TRAIN` into `scripts/search_r1_baseline_train.sh`.
  - Rationale: `trainer.val_before_train` is a native VerlTool/verl config key, documented in `verl_tool/trainer/config/ppo_trainer.yaml`; several local example scripts use `trainer.val_before_train=False` for training-path smoke runs. This is a preflight-only systems check, not the formal reproduction setting.
  - Verification:

```bash
bash -n scripts/tsubame/search_r1_baseline_gpu1x8_wandb.sh \
  scripts/tsubame/search_r1_baseline_nodeh1_preflight1_wandb.sh \
  scripts/tsubame/search_r1_baseline_nodeh2_preflight1_wandb.sh \
  scripts/tsubame/search_r1_baseline_nodef2_preflight1_wandb.sh \
  scripts/tsubame/search_r1_baseline_nodef2_full1005_wandb.sh \
  scripts/search_r1_baseline_train.sh
```

- Submitted replacement training-step preflights:

```bash
ssh tsubame 'cd /work/1/ua04001/projects/selective-agentRL && qsub -g tga-digitaltwin scripts/tsubame/search_r1_baseline_nodeh1_preflight1_wandb.sh'
ssh tsubame 'cd /work/1/ua04001/projects/selective-agentRL && qsub -g tga-digitaltwin scripts/tsubame/search_r1_baseline_nodeh2_preflight1_wandb.sh'
```

  - `node_h=1` job ID: `8027145`, submitted `2026-06-29 09:35:22 JST`, initial state `qw`.
  - `node_h=2` job ID: `8027147`, submitted `2026-06-29 09:35:35 JST`, initial state `qw`.
- Both replacement preflights remained queued and were deleted before start after the accumulated evidence was judged sufficient for the formal submission.
  - Delete command:

```bash
ssh tsubame 'cd /work/1/ua04001/projects/selective-agentRL && qdel 8027145 8027147 2>&1 || true'
```

## Formal Resubmission

Confidence basis before resubmitting:

- Job `8026540` completed a `node_f=1` Search-R1 smoke with 4x H100, GPU FAISS (`--faiss_gpu`), retriever probe, tool server, FSDP/vLLM rollout, reward computation, and one training step. `qacct` exit status was `0`, and the trainer logged `training/global_step:1`.
- Job `8026695` completed a `node_h=1` retriever-only GPU FAISS probe with `faiss 1.8.0 gpus 2` and a successful query result.
- Job `8026760` validated the updated generic TSUBAME wrapper on `node_h=1` through Ray startup, GPU FAISS retriever readiness, tool-server probe, W&B initialization, vLLM startup, and validation generation before it was stopped due to long initial validation.
- Job `8026586` previously validated the multi-host Ray/W&B/tool-server path on `gpu_1=8`, though it was a pilot and used CPU FAISS after one-head-GPU FAISS OOM.
- A no-GPU config dry run for the formal settings produced:

```text
data.train_batch_size=512
data.val_batch_size=2048
data.val_max_samples=-1
actor_rollout_ref.rollout.n=16
actor_rollout_ref.actor.optim.lr=1e-6
actor_rollout_ref.agent.max_turns=2
reward_model.reward_manager=search_r1_qa_em
trainer.logger=["console","file","wandb"]
trainer.val_before_train=True
trainer.n_gpus_per_node=4
trainer.nnodes=2
trainer.save_freq=10
trainer.test_freq=20
trainer.total_training_steps=1005
```

Formal resubmission command:

```bash
ssh tsubame 'cd /work/1/ua04001/projects/selective-agentRL && qsub -g tga-digitaltwin scripts/tsubame/search_r1_baseline_nodef2_full1005_wandb.sh'
```

Result:

- Job ID: `8027185`
- Job name: `search_r1_1005`
- Submitted: `2026-06-29 09:44:22 JST`
- Initial state: `qw`
- Resource: `node_f=2`
- Slots: `384`
- Hard resources: `gn_mig=8,h_rt=86400,m_mem_free=3.9G,njobs=1`
- Script: `scripts/tsubame/search_r1_baseline_nodef2_full1005_wandb.sh`
- Main log:

```text
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/search_r1_full1005_nodef2_wandb.8027185.log
```

## Fast `gpu_1=8` Startup Simulation

Question: can startup risks for the queued `node_f=2` run be simulated with faster-starting `gpu_1` resources?

Answer: partially.

- What `gpu_1=8` can simulate:
  - multi-host Ray head/worker startup;
  - `qrsh -inherit` worker launch;
  - shared filesystem paths, conda modules, and wrapper environment;
  - W&B online logging;
  - retriever process, tool server, trainer import/config, vLLM/FSDP worker startup;
  - one training-step path if `trainer.val_before_train=False`.
- What it cannot simulate:
  - `node_f=2` per-node 4 visible H100s;
  - head-node GPU FAISS sharding across 4 GPUs;
  - Ray/vLLM/FSDP behavior with `trainer.n_gpus_per_node=4`;
  - same-node 4-GPU NCCL topology.
- Important setting difference:
  - `gpu_1=8` exposes only one H100 on the head host, so GPU FAISS is expected to OOM on the full Search-R1 index. This fast simulation uses CPU FAISS intentionally.

Submitted fast startup simulation:

```bash
ssh tsubame 'cd /work/1/ua04001/projects/selective-agentRL && qsub -g tga-digitaltwin -N sr1_g1x8_pre1 -l h_rt=4:00:00 -v RUN_PROFILE=preflight-train1-gpu1x8-wandb,TRAIN_STEPS=1,TRAIN_BATCH_SIZE=128,VAL_BATCH_SIZE=64,VAL_MAX_SAMPLES=64,VAL_BEFORE_TRAIN=False,RETRIEVER_FAISS_GPU=0,GPU_MEMORY_UTILIZATION=0.4,MAX_NUM_SEQS=128,WANDB_MODE=online,WANDB_ENTITY=team-sasya,WANDB_PROJECT=search_r1_baseline scripts/tsubame/search_r1_baseline_gpu1x8_wandb.sh'
```

Result:

- Job ID: `8030274`
- Job name: `sr1_g1x8_pre1`
- Submitted: `2026-06-29 16:31:17 JST`
- Initial state: `qw`
- Resource: `gpu_1=8`
- Slots: `64`
- Purpose: quick multi-host startup/training-path simulation while formal `node_f=2` job `8027185` remains queued.

Status update:

- Started at `2026-06-29 16:31:21 JST`.
- Allocated hosts: `r14n4 r8n3 r2n2 r19n5 r5n3 r3n7 r8n4 r10n2`.
- Ray cluster startup passed:

```text
READY 8.0
```

- CPU FAISS retriever probe passed and wrote:

```text
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/search_r1_baseline/retriever_probe_8h.8030274.json
```

- Tool server and tool probe passed:

```text
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/search_r1_baseline/search-r1-7b-preflight-train1-gpu1x8-wandb-tsubame_8030274.tool_probe.json
```

- Trainer config passed:

```text
trainer.val_before_train=False
trainer.n_gpus_per_node=1
trainer.nnodes=8
trainer.total_training_steps=1
```

- W&B online logging initialized:

```text
https://wandb.ai/team-sasya/search_r1_baseline/runs/lu15jhz4
```

- vLLM HTTP servers started across the 8 hosts and CUDA graph capture began/completed on visible replicas.
- Training rollout started:

```text
Training Progress: 0/1
Agent Worker agent_loop_worker_* launching 256 tasks...
```

- Under CPU FAISS, the high-concurrency rollout began reporting tool-call retries/timeouts:

```text
Attempt 1 failed with error: Can not write request body for http://10.30.2.142:30505/get_observation
Attempt 1 failed due to timeout
```

- The job was stopped after the startup simulation had reached the useful boundary:

```bash
ssh tsubame 'qdel 8030274 2>&1 || true'
```

  - Stop time: approximately `2026-06-29 16:55 JST`.
  - State after stop request: `dr`.
  - Reason: the remaining workload was no longer a clean `node_f=2` startup proxy. It was stress-testing one head-node CPU FAISS retriever with `TRAIN_BATCH_SIZE=128` and `N_SAMPLES=16`, i.e. `2048` rollout trajectories. That bottleneck is a known topology difference from the formal `node_f=2` GPU FAISS plan.

Interpretation:

- This validates the faster `gpu_1=8` multi-host startup path through Ray, retriever, tool server, trainer config, W&B, vLLM startup, and agent-loop rollout.
- It still does not validate `node_f=2` head-node 4-GPU FAISS sharding or `n_gpus_per_node=4` behavior.
- This preflight uses `TRAIN_BATCH_SIZE=128` and `N_SAMPLES=16`, so the single training step dispatches `2048` trajectories. It is expected to take materially longer than a pure startup check.
- Because CPU FAISS saturation produced tool-call retries, this run should not be used as a final training-throughput or stability signal. Its useful result is startup-path validation only.

## Dedicated Ninth-GPU FAISS Experiment

Question: can `gpu_1=9` keep all Search-R1 / VT-Search training parameters aligned with the full-run reproduction while placing GPU FAISS on a ninth H100 host that is not part of Ray/FSDP/vLLM training?

Grounding:

- Official Search-R1 recipe starts `retrieval_server.py` with `--faiss_gpu`.
- `SearchRetrievalTool` reads `RETRIEVER_URL`, so retriever placement is already HTTP-decoupled from the trainer/tool server.
- `retrieval_server.py` binds `0.0.0.0:$RETRIEVER_PORT`, so a retriever process on a non-Ray host can serve the training head host over the allocated network.
- TSUBAME runbook says `gpu_1=N` should be treated as N one-GPU hosts, so a ninth `gpu_1` host is the natural way to isolate FAISS without changing core `verl` / `verl_tool` logic.

Implementation scope:

- Core trainer/rollout/reward/tool code unchanged.
- `scripts/tsubame/search_r1_baseline_gpu1x8_wandb.sh` now supports `RETRIEVER_DEDICATED_HOST=1`:
  - selects `EXPECTED_RAY_HOSTS` hosts for Ray/training;
  - reserves one non-Ray host for `retrieval_server.py`;
  - starts the retriever with `qrsh -inherit`;
  - points `RETRIEVER_URL` to the retriever host IP.
- Added `scripts/tsubame/search_r1_retriever_gpu1_probe.sh` to test whether one isolated H100 can load/query the full GPU FAISS index.
- Added `scripts/tsubame/search_r1_baseline_gpu1x9_preflight1_dedicated_faiss_wandb.sh` for a cheaper one-step integration check.
- Added `scripts/tsubame/search_r1_baseline_gpu1x9_dedicated_faiss_wandb.sh` for the full 1005-step run.

Parameter policy:

- Full `gpu_1=9` run keeps the same algorithm/data/reward/model/rollout hparams as the `node_f=2` formal reproduction:

```text
TRAIN_STEPS=1005
TRAIN_BATCH_SIZE=512
VAL_BATCH_SIZE=2048
VAL_MAX_SAMPLES=-1
N_SAMPLES=16
RETRIEVER_FAISS_GPU=1
WANDB_ENTITY=team-sasya
WANDB_PROJECT=search_r1_baseline
```

- Intentional resource-topology differences:

```text
trainer.n_gpus_per_node=1
trainer.nnodes=8
RETRIEVER_DEDICATED_HOST=1
EXPECTED_RETRIEVER_HOSTS=1
```

Validation order:

1. Submit `gpu_1=1` FAISS probe:

```bash
ssh tsubame 'cd /work/1/ua04001/projects/selective-agentRL && qsub -g tga-digitaltwin scripts/tsubame/search_r1_retriever_gpu1_probe.sh'
```

2. If the probe passes, submit `gpu_1=9` one-step integration preflight:

```bash
ssh tsubame 'cd /work/1/ua04001/projects/selective-agentRL && qsub -g tga-digitaltwin scripts/tsubame/search_r1_baseline_gpu1x9_preflight1_dedicated_faiss_wandb.sh'
```

3. If the preflight passes through Ray startup, dedicated GPU FAISS readiness, tool-server probe, W&B, vLLM startup, rollout, reward, and one actor update, submit the full 1005-step `gpu_1=9` run:

```bash
ssh tsubame 'cd /work/1/ua04001/projects/selective-agentRL && qsub -g tga-digitaltwin scripts/tsubame/search_r1_baseline_gpu1x9_dedicated_faiss_wandb.sh'
```

Important caveat:

- This topology is not the official single-node 8-GPU Search-R1 recipe and is expected to be slower than same-node 8-GPU FSDP. It is an engineering experiment to isolate FAISS memory/latency from rollout/training on fast-starting `gpu_1` resources while keeping the training hparams unchanged.

Status:

- Submitted single-GPU FAISS probe:

```bash
ssh tsubame 'cd /work/1/ua04001/projects/selective-agentRL && qsub -g tga-digitaltwin scripts/tsubame/search_r1_retriever_gpu1_probe.sh'
```

  - Job ID: `8030629`
  - Job name: `sr1_faiss_g1`
  - Resource: `gpu_1=1`
  - Start: `2026-06-29 17:33:03 JST`
  - Host: `r7n10`
  - Log: `/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/search_r1_faiss_gpu1_probe.8030629.log`
  - Retriever log: `/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/search_r1_preflight/retriever_gpu1.8030629.log`

- Environment evidence:

```text
NVIDIA H100, 95830 MiB
faiss 1.8.0 gpus 1
torch 2.12.1+cu130 cuda True devices 1
```

- Size clarification:

```text
retriever_index directory total: 134G
e5_Flat.index: 61G
wiki-18.jsonl: 14G
part_aa + part_ab: 61G split/download remnants, not an additional live FAISS index
```

- Result: failed before retriever readiness. The retriever loaded the CPU index and then OOMed while cloning the full Search-R1 FAISS index to the single visible GPU:

```text
RuntimeError: StandardGpuResources: alloc fail type FlatData dev 0 ... size 32279537664 bytes (cudaMalloc error out of memory [2])
```

- The job was deleted after the OOM was observed to avoid waiting for the readiness loop timeout:

```bash
ssh tsubame 'qdel 8030629 2>&1 || true'
```

  - `qacct` end time: `2026-06-29 17:41:48 JST`
  - `exit_status=137` because it was manually deleted after the OOM evidence was captured.
  - `maxrss=61.195G`, `maxvmem=142.874G`, `io=120.527G`

Decision:

- Do not submit the `gpu_1=9` preflight/full run for this full Search-R1 index. It would fail when the ninth host starts `retrieval_server.py --faiss_gpu`.
- The `gpu_1x9` wrapper is blocked by default with `ALLOW_KNOWN_SINGLE_GPU_FAISS_OOM=0` so it is not accidentally submitted. It should only be unblocked if the index, retriever implementation, or FAISS placement changes.
- A dedicated FAISS service still appears technically viable only when the retriever process can see multiple same-host H100s, as already validated by `node_h=1` job `8026695`. TSUBAME runbook says not to mix resource types in one job, so combining `gpu_1=8` training hosts with a `node_h=1` retriever host would need a separately managed service job, not the simple `gpu_1=9` single-job layout.

## External `node_h=1` Retriever Service For `gpu_1` Training

Question: can a separate `node_h=1` job host GPU FAISS retriever while `gpu_1=8` runs training in another job?

Grounding:

- TSUBAME runbook says not to mix resource types in one job request, so this must be two jobs, not one `qsub` requesting both `gpu_1=8` and `node_h=1`.
- `SearchRetrievalTool` uses `RETRIEVER_URL`, so cross-job placement is conceptually supported by the framework as long as compute nodes can reach each other over HTTP.
- Earlier `node_h=1` retriever probe `8026695` validated that two same-host H100s can load/query the full GPU FAISS index.

Implementation scope:

- Core trainer/rollout/reward/tool code unchanged.
- Added `scripts/tsubame/search_r1_retriever_nodeh_service.sh`:
  - requests `node_h=1`;
  - starts `retrieval_server.py --faiss_gpu`;
  - waits for readiness;
  - writes `$BS_ROOT/tmp/search_r1_external_retriever/$SERVICE_TAG.ready.env` containing `RETRIEVER_URL`;
  - keeps the retriever process alive until the job is deleted or walltime expires.
- Added `scripts/tsubame/search_r1_external_retriever_probe_gpu1.sh`:
  - requests `gpu_1=1`;
  - waits for the ready env file;
  - curls the retriever from a separate job to verify cross-job HTTP reachability.
- Added `scripts/tsubame/search_r1_baseline_gpu1x8_external_retriever_preflight1_wandb.sh`:
  - requests `gpu_1=8`;
  - reads the ready env file;
  - passes `EXTERNAL_RETRIEVER_URL` into the existing `gpu_1x8` wrapper.
- Updated `scripts/tsubame/search_r1_baseline_gpu1x8_wandb.sh`:
  - if `EXTERNAL_RETRIEVER_URL` is set, it skips local `retrieval_server.py` startup and probes the external URL instead.

Validation order:

1. Submit `node_h=1` retriever service with a unique `SERVICE_TAG`.
2. After it writes `*.ready.env`, submit `gpu_1=1` external retriever probe.
3. If cross-job HTTP probe passes, submit `gpu_1=8` one-step preflight with external retriever.

Expected tradeoff:

- This keeps GPU FAISS off the `gpu_1=8` training hosts and avoids CPU FAISS saturation.
- It still uses 8 one-GPU training hosts, so FSDP remains slower than same-node multi-GPU training.
- It costs an extra persistent `node_h=1` allocation for the lifetime of the training job.

## Script

Wrapper:

```text
scripts/tsubame/search_r1_baseline_nodef2_full1005_wandb.sh
```

It reuses:

```text
scripts/tsubame/search_r1_baseline_gpu1x8_wandb.sh
scripts/search_r1_baseline_train.sh
```

The shared Ray wrapper was updated to support multiple GPUs per host:

```text
EXPECTED_RAY_GPUS=8
EXPECTED_RAY_HOSTS=2
RAY_GPUS_PER_HOST=4
RAY_NUM_GPUS_PER_NODE=4
```

## Full-Run Parameters

Core settings aligned with the paper Table 9 and `examples/train/search_r1/train_7b.sh`:

```text
algorithm.adv_estimator=grpo
actor_rollout_ref.model.path=Qwen/Qwen2.5-7B snapshot
data.train_batch_size=512
actor_rollout_ref.rollout.n=16
actor_rollout_ref.actor.ppo_mini_batch_size=64
actor_rollout_ref.rollout.temperature=1.0
actor_rollout_ref.rollout.top_p=1.0
actor_rollout_ref.rollout.val_kwargs.temperature=0.0
actor_rollout_ref.rollout.val_kwargs.top_p=1.0
actor_rollout_ref.actor.optim.lr=1e-6
actor_rollout_ref.agent.max_turns=2
actor_rollout_ref.agent.val_max_turns=2
actor_rollout_ref.agent.max_prompt_length=4096
actor_rollout_ref.agent.max_response_length=4096
actor_rollout_ref.agent.max_action_length=2048
actor_rollout_ref.agent.max_obs_length=1024
actor_rollout_ref.agent.action_stop_tokens=</search>,</answer>
reward_model.reward_manager=search_r1_qa_em
trainer.save_freq=10
trainer.test_freq=20
trainer.total_epochs=15
trainer.total_training_steps=1005
```

Full-run resource and logging settings:

```text
trainer.n_gpus_per_node=4
trainer.nnodes=2
RETRIEVER_FAISS_GPU=1
VAL_BATCH_SIZE=2048
VAL_MAX_SAMPLES=-1
WANDB_MODE=online
WANDB_ENTITY=team-sasya
WANDB_PROJECT=search_r1_baseline
TRAINER_LOGGERS=['console','file','wandb']
```

Known remaining resource difference from the official `train_7b.sh`:

- Official script uses `trainer.n_gpus_per_node=8`, `trainer.nnodes=1`.
- TSUBAME full nodes expose 4 H100 each, so this run uses `trainer.n_gpus_per_node=4`, `trainer.nnodes=2`.
- Total training GPU count is still 8.

Known stability setting:

- `GPU_MEMORY_UTILIZATION=0.4`.
- Official `train_7b.sh` defines `gpu_memory_utilization=0.8`, but its own comment says high utilization can OOM/stall and recommends lower values such as `0.4` or `0.5`.
- This is a vLLM capacity/stability setting, not a Search-R1 objective/reward/data change.

## Monitoring

```bash
ssh tsubame 'qstat -u ua04001'
ssh tsubame 'qstat -j 8026647'
ssh tsubame 'tail -240 /gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/search_r1_full1005_nodef2_wandb.8026647.log'
```

## External Retriever Execution Log

Timestamp: 2026-06-29 18:36 JST.

Service job:

```bash
SERVICE_TAG=sr1_nodeh_extret_20260629_175748
qsub -g tga-digitaltwin -v SERVICE_TAG=sr1_nodeh_extret_20260629_175748 \
  scripts/tsubame/search_r1_retriever_nodeh_service.sh
```

Result:

- Job `8031016` (`node_h=1`) started on `r13n3`.
- Ready env: `/gs/bs/tga-digitaltwin/sasya/selective-agentRL/tmp/search_r1_external_retriever/sr1_nodeh_extret_20260629_175748.ready.env`.
- External URL: `http://10.30.2.131:8001/retrieve`.
- Status at 2026-06-29 18:36 JST: still running.

Cross-job retriever probe:

```bash
qsub -g tga-digitaltwin -v SERVICE_TAG=sr1_nodeh_extret_20260629_175748 \
  scripts/tsubame/search_r1_external_retriever_probe_gpu1.sh
```

Result:

- Job `8031060` (`gpu_1=1`) passed with `exit_status=0`.
- Confirms a separate `gpu_1` allocation can query the persistent `node_h` retriever over HTTP.

Small-batch external retriever preflight:

```bash
qsub -g tga-digitaltwin \
  -v SERVICE_TAG=sr1_nodeh_extret_20260629_175748,TRAIN_BATCH_SIZE=32,VAL_BATCH_SIZE=64,VAL_MAX_SAMPLES=64,TRAIN_STEPS=1,VAL_BEFORE_TRAIN=False,MAX_NUM_SEQS=64 \
  scripts/tsubame/search_r1_baseline_gpu1x8_external_retriever_preflight1_wandb.sh
```

Result:

- Job `8031122` (`gpu_1=8`) started on 8 one-GPU hosts.
- External retriever probe and tool-server probe passed.
- W&B run initialized under `team-sasya/search_r1_baseline`, run id `o6mbez7a`.
- Training advanced to `global_steps=1` and entered final validation.
- Manually deleted at 2026-06-29 18:34 JST because final validation was running the full validation set despite `VAL_MAX_SAMPLES=64`; qacct shows `exit_status=137`, `deleted_by=ua04001@login1`.

Validation cap fix:

- Compared `verl_tool/trainer/main_ppo.py` against the vendored upstream `verl/verl/trainer/main_ppo.py`.
- `verl_tool` was not passing `max_samples` to `create_rl_dataset`, so `data.val_max_samples` was ignored.
- Updated `verl_tool/trainer/main_ppo.py` to pass `train_max_samples` and `val_max_samples` through, matching the upstream implementation.
- Verified with `python3 -m py_compile verl_tool/trainer/main_ppo.py`.
- Synced patched file to `/gs/bs/work/1/ua04001/projects/selective-agentRL/verl_tool/trainer/main_ppo.py`.

Full-batch external retriever preflight:

```bash
qsub -g tga-digitaltwin \
  -v SERVICE_TAG=sr1_nodeh_extret_20260629_175748,RUN_PROFILE=preflight-train1-gpu1x8-external-nodeh-faiss-b512-noval-wandb,TRAIN_STEPS=1,TRAIN_BATCH_SIZE=512,MAX_NUM_SEQS=512,VAL_BEFORE_TRAIN=False,TEST_FREQ=-1,SAVE_FREQ=-1,WANDB_ENTITY=team-sasya,WANDB_PROJECT=search_r1_baseline \
  scripts/tsubame/search_r1_baseline_gpu1x8_external_retriever_preflight1_wandb.sh
```

Status:

- Job `8031215` (`gpu_1=8`) submitted at 2026-06-29 18:36 JST.
- Uses paper-pressure batch settings for the 8-GPU baseline preflight: `TRAIN_BATCH_SIZE=512`, `N_SAMPLES=16`, `MAX_NUM_SEQS=512`.
- Disables final validation/checkpoint for this preflight only: `TEST_FREQ=-1`, `SAVE_FREQ=-1`.
- External retriever service remains job `8031016`.

Update at 2026-06-29 19:45 JST:

- Job `8031215` completed the full training path through rollout, reward, old log-prob, ref log-prob, and actor update, but exited `1` at file logger write.
- Root cause: `verl/verl/utils/tracking.py` `FileLogger` used plain `json.dumps(data)` and metrics contained `torch.Tensor` values.
- Evidence: trainer log showed `training/global_step:1`, W&B sync, then `TypeError: Object of type Tensor is not JSON serializable` at `verl/verl/utils/tracking.py`.
- This was not a retriever, vLLM, FSDP, or W&B connectivity failure.

File logger fix:

- Consulted the current upstream Verl `tracking.py`: file logging now uses `orjson.dumps(..., OPT_SERIALIZE_NUMPY)`.
- Verified in the TSUBAME `verltool` env that `orjson` serializes numpy scalars/arrays but still does not serialize `torch.Tensor`.
- Updated local vendored `verl/verl/utils/tracking.py` file logger to:
  - use `orjson` with `OPT_SERIALIZE_NUMPY` when available, matching upstream Verl;
  - fall back to stdlib `json` if `orjson` is unavailable;
  - convert tensor-like objects through `detach().cpu().item()` for scalars and `detach().cpu().tolist()` for non-scalars;
  - keep the conversion scoped to the file logger path.
- Verified locally with `python3 -m py_compile verl/verl/utils/tracking.py`.
- Verified on TSUBAME with real `torch.Tensor` values in `/work/1/ua04001/conda/envs/verltool/bin/python`; JSONL wrote scalar tensor as a JSON number and vector tensor as a JSON list.
- Synced patched `verl/verl/utils/tracking.py` to `/gs/bs/work/1/ua04001/projects/selective-agentRL/verl/verl/utils/tracking.py`.

Full-batch external retriever preflight after file logger fix:

```bash
qsub -g tga-digitaltwin \
  -v SERVICE_TAG=sr1_nodeh_extret_20260629_175748,RUN_PROFILE=preflight-train1-gpu1x8-external-nodeh-faiss-b512-noval-filefix-wandb,TRAIN_STEPS=1,TRAIN_BATCH_SIZE=512,MAX_NUM_SEQS=512,VAL_BEFORE_TRAIN=False,TEST_FREQ=-1,SAVE_FREQ=-1,WANDB_ENTITY=team-sasya,WANDB_PROJECT=search_r1_baseline \
  scripts/tsubame/search_r1_baseline_gpu1x8_external_retriever_preflight1_wandb.sh
```

Result:

- Job `8031369` (`gpu_1=8`) started at 2026-06-29 19:10 JST and ended at 2026-06-29 19:38 JST.
- qacct `exit_status=0`, `failed=0`, `failcnt=0`, `memsw.failcnt=0`.
- W&B run: `https://wandb.ai/team-sasya/search_r1_baseline/runs/phwxx3no`.
- File logger wrote one JSONL row at `/gs/bs/work/1/ua04001/projects/selective-agentRL/search_r1_baseline/search-r1-7b-preflight-train1-gpu1x8-external-nodeh-faiss-b512-noval-filefix-wandb-tsubame_8031369.jsonl`.
- Key metrics:
  - `training/global_step=1`
  - `critic/score/mean=0.1181640625`
  - `verl_tool/tool_call_success/mean=1.0`
  - `timing_s/gen=443.14148683007807`
  - `timing_s/reward=2.390680819749832`
  - `timing_s/old_log_prob=98.8449121452868`
  - `timing_s/ref=99.98551909904927`
  - `timing_s/update_actor=328.94127862062305`
  - `timing_s/step=975.6340214619413`
  - `perf/throughput=901.6605926491013`
- The final trainer log includes a W&B atexit `BrokenPipeError` under `Exception ignored in atexit callback`; qacct exit status is still `0`, and W&B/files were synced.

Formal external retriever 1005-step setup:

- Added `scripts/tsubame/search_r1_baseline_gpu1x8_external_retriever_full1005_wandb.sh`.
- Changed `scripts/tsubame/search_r1_retriever_nodeh_service.sh` default walltime from 6h to 24h for formal runs.
- Formal wrapper defaults match the recorded 7B Search-R1 full-run settings except for the external retriever topology:
  - `TRAIN_STEPS=1005`
  - `TRAIN_BATCH_SIZE=512`
  - `VAL_BATCH_SIZE=2048`
  - `VAL_MAX_SAMPLES=-1`
  - `VAL_BEFORE_TRAIN=True`
  - `N_SAMPLES=16`
  - `MAX_NUM_SEQS=512`
  - `MAX_NUM_BATCHED_TOKENS=8192`
  - `SAVE_FREQ=10`
  - `TEST_FREQ=20`
  - `TRAINER_LOGGERS=['console','file','wandb']`
  - `WANDB_ENTITY=team-sasya`
  - `WANDB_PROJECT=search_r1_baseline`
- TSUBAME runbook states normal maximum walltime is 24h, so a 1005-step `gpu_1=8` external-retriever run is expected to require checkpoint/resume chunks rather than completing in one allocation.
- Based on job `8031369`, one full training step took about `975.6s`; this topology is much slower than the queued `node_f=2` formal run is expected to be.

24h external retriever service for formal run:

```bash
SERVICE_TAG=sr1_nodeh_extret_full1005_20260629_194344
qsub -g tga-digitaltwin -v SERVICE_TAG=sr1_nodeh_extret_full1005_20260629_194344 \
  scripts/tsubame/search_r1_retriever_nodeh_service.sh
```

Status:

- Job `8031457` (`node_h=1`) submitted at 2026-06-29 19:44 JST.
- As of 2026-06-29 19:55 JST it is still `qw`.
- No ready env exists yet at `/gs/bs/tga-digitaltwin/sasya/selective-agentRL/tmp/search_r1_external_retriever/sr1_nodeh_extret_full1005_20260629_194344.ready.env`.
- The previous 6h preflight service job `8031016` was deleted after preflight completion to release `node_h`.
- The formal `gpu_1=8` 1005-step external-retriever training job has not been submitted yet, intentionally: submitting it before the retriever is ready would risk burning 8 `gpu_1` allocations while waiting for the service.

## 2026-07-01 Resume From Step 60

Status before resume:

- Original `node_f=2` formal job `8027185` ended due to TSUBAME walltime enforcement: qacct `failed=44`, `exit_status=137`, `ru_wallclock=86404.131`.
- Trainer metrics reached logged step 68, but checkpoint tracker is `latest_checkpointed_iteration.txt=60`; only `global_step_60` is a reliable resume point.
- Latest validation before walltime stop is step 60, average `44.32%` over 7 Search-R1 datasets, versus paper VT-Search GRPO avg `45.93%`.
- `global_step_60` contains actor FSDP model shards, optimizer shards, extra state, HF model export, and `data.pt`; directory size is about 114G.

Resume grounding:

- Official verl docs state `trainer.resume_mode=auto` resumes from the latest checkpoint in `trainer.default_local_dir`; `trainer.resume_path` is only needed for explicit path mode.
- Local `verl/verl/trainer/ppo/ray_trainer.py` confirms `_load_checkpoint()` calls `find_latest_ckpt_path(default_local_dir)`, sets `self.global_steps` from `global_step_*`, loads actor/critic checkpoints, and loads dataloader state from `data.pt` when present.
- Local `verl/verl/utils/checkpoint/checkpoint_manager.py` confirms `find_latest_ckpt_path()` reads `latest_checkpointed_iteration.txt`.

Launcher changes:

- Updated `scripts/search_r1_baseline_train.sh` to accept `DEFAULT_LOCAL_DIR`; default behavior remains unchanged as `$CKPT_DIR/$RUN_NAME`.
- Added `scripts/tsubame/search_r1_resume_from60_nodef2_wandb.sh`.
- Resume wrapper keeps training/model/data hyperparameters aligned with the formal run:
  - `TRAIN_STEPS=1005`
  - `TRAIN_BATCH_SIZE=512`
  - `VAL_BATCH_SIZE=2048`
  - `VAL_MAX_SAMPLES=-1`
  - `N_SAMPLES=16`
  - `RETRIEVER_FAISS_GPU=1`
  - `GPU_MEMORY_UTILIZATION=0.4`
  - `MAX_NUM_SEQS=512`
  - `MAX_NUM_BATCHED_TOKENS=8192`
  - `SAVE_FREQ=10`
  - `TEST_FREQ=20`
  - `RESUME_MODE=auto`
  - `WANDB_ENTITY=team-sasya`
  - `WANDB_PROJECT=search_r1_baseline`
- Resume wrapper sets `VAL_BEFORE_TRAIN=False` to avoid re-running the already completed step-60 validation before training step 61. This does not change training samples or optimization state.
- Resume wrapper sets `DEFAULT_LOCAL_DIR=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/checkpoints/search_r1_baseline/search-r1-7b-full1005-8h100-wandb-tsubame_8027185` so the new job writes checkpoints back into the original checkpoint lineage while using a new run/log name.
- Local and TSUBAME `bash -n` syntax checks passed.

Submission:

```bash
cd /work/1/ua04001/projects/selective-agentRL
qsub -g tga-digitaltwin scripts/tsubame/search_r1_resume_from60_nodef2_wandb.sh
```

Status:

- Job `8045291` (`search_r1_r60`) submitted at 2026-07-01 14:21:40 JST.
- As of 2026-07-01 14:24 JST it is `qw`, waiting for `node_f=2`.
- Expected outer log path once scheduled: `/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/search_r1_resume_from60_nodef2_wandb.8045291.log`.
- Startup checks still pending until allocation starts: checkpoint precheck, Ray/vLLM/tool server startup, `resume_mode=auto` load from `global_step_60`, W&B run creation, and first resumed train step.

Update at 2026-07-01 19:40 JST:

- Job `8045291` is still `qw`, waiting for `node_f=2`.
- No resume outer log, trainer log, or file metrics exist yet.
- `docs/reports/baseline_report_20260701.html` was refreshed to show the resume job as `queued (qw)` and the original job `8027185` as `stopped (exit 137)`.
- Report generator `scripts/generate_baseline_html_report.py` now records `search_resume` metadata and will merge parsed resume trainer metrics into Search-R1 curves after the job starts.
