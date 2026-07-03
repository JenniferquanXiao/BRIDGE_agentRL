# Search-R1 Baseline Plan

Date: 2026-06-29 JST

Goal: move from the completed 1-step TSUBAME smoke to a credible Search-R1 / VT-Search baseline curve, without adding bilevel RAG, LoRA changes, reward changes, or algorithm changes.

## Sources Reviewed

- Paper: `docs/papers/verltool_2509.01055v1.pdf`
  - Appendix A.2 describes VT-Search as knowledge QA with a FAISS search retriever.
  - It uses an E5 retriever over the 2018 Wikipedia dump and exact-match accuracy reward.
  - Evaluation targets: NQ, TriviaQA, PopQA, HotpotQA, 2Wiki, MuSiQue, Bamboogle.
  - Appendix A.7 Table 9 lists VT-Search training/eval settings.
- Official/local README: `examples/train/search_r1/README.md`
  - Retriever: `e5`, `intfloat/e5-base-v2`, `topk=3`, FAISS GPU.
  - Recommends `RETRIEVER_TIMEOUT=120` to avoid retrieval HTTP timeout issues.
  - Training data command: `examples/data_preprocess/search_r1.py --prefix_type search_r1`.
- Official/local recipe: `examples/train/search_r1/train_7b.sh`
  - Base model: `Qwen/Qwen2.5-7B`
  - Algorithm: GRPO
  - Official recipe resource shape: `n_gpus_per_node=8`
  - Official recipe run length: `total_training_steps=1005`
- Local plan: `docs/plans/plans_1.md`
  - First milestone is Search-R1 reproduction pipeline and a baseline curve.
  - Do not add bilevel RAG, LoRA, or reweighting parameters in this phase.
  - Because 1005 Search-R1 steps are costly, first collect a shorter baseline curve.
- TSUBAME runbook: `docs/tsubame_runbook.md`
  - Use `node_f=1` when the script assumes same-host 4-GPU visibility.
  - Do not run model loading, Ray, vLLM, or training on login nodes.
  - Use `/gs/bs/tga-digitaltwin/sasya/selective-agentRL` for logs, caches, checkpoints, and data.
- Completed smoke ledger: `exp_logs/search_r1_repro/stage2_tsubame_bootstrap.md`
  - TSUBAME smoke job `8026540` passed on 4x H100 with Ray hidepid compatibility enabled.

## Official VT-Search / Search-R1 Parameters

From the paper Table 9 and `examples/train/search_r1/train_7b.sh`:

- `algorithm.adv_estimator=grpo`
- `model_name=Qwen/Qwen2.5-7B`
- `n_gpus_per_node=8`
- `rollout batch size=512`
- `rollout.n=16`
- `gradient / PPO mini batch size=64`
- `temperature=1.0`
- `top_p=1.0`
- `max_turns=2`
- `max_prompt_length=4096`
- `max_response_length=4096`
- `max_action_length=2048`
- `max_obs_length=1024`
- `action_stop_tokens=</search>,</answer>`
- `reward_manager=search_r1_qa_em`
- `mask_observations=True`
- `lr=1e-6`
- `kl_loss_coef=0.0001`
- `kl_coef=0`
- `total_training_steps=1005`
- `save_freq=10`
- `test_freq=20`
- `val_before_train=True`
- Evaluation sampling: temperature `0.0`, top-p `1.0`, max turns `2`

## TSUBAME Pilot Baseline Choice

This is not the 1005-step full reproduction. It is the next baseline pilot after smoke.

Reasoning:

- TSUBAME allocation available now is a same-host 4-GPU `node_f=1`, while the official script assumes 8 GPUs.
- To keep the official per-GPU rollout prompt count roughly constant, use global train batch `256` instead of `512`:
  - official: `512 / 8 = 64` prompts/GPU
  - pilot: `256 / 4 = 64` prompts/GPU
- Keep core algorithm/tool parameters unchanged:
  - GRPO, `n=16`, Search-R1 reward, E5 FAISS retriever, max turns, lengths, KL settings, LR.
- Use `data.val_max_samples=2048` for the pilot validation curve, because full `test.parquet` has 51,713 rows and full validation before every run would dominate cost. Full validation can be run later by setting `VAL_MAX_SAMPLES=-1`.
- Use `gpu_memory_utilization=0.4` and `max_num_seqs=256`.
  - Basis: the official script itself warns high vLLM `gpu_memory_utilization` can OOM; TSUBAME smoke job `8026540` succeeded with `0.4`.

Default pilot run settings:

- Resource: `node_f=1`, 4x H100, `h_rt=24:00:00`
- Script: `scripts/tsubame/search_r1_baseline_node_f.sh`
- Runner: `scripts/search_r1_baseline_train.sh`
- `RUN_PROFILE=pilot40`
- `TRAIN_STEPS=40`
- `TRAIN_BATCH_SIZE=256`
- `VAL_BATCH_SIZE=256`
- `VAL_MAX_SAMPLES=2048`
- `N_SAMPLES=16`
- `MAX_PROMPT_LENGTH=4096`
- `MAX_RESPONSE_LENGTH=4096`
- `MAX_ACTION_LENGTH=2048`
- `MAX_OBS_LENGTH=1024`
- `GPU_MEMORY_UTILIZATION=0.4`
- `MAX_NUM_SEQS=256`
- `SAVE_FREQ=10`
- `TEST_FREQ=20`
- `VAL_BEFORE_TRAIN=True`
- `TRAINER_LOGGERS=['console','file']`
- `RESUME_MODE=auto`

## Paths

Remote repo:

```text
/work/1/ua04001/projects/selective-agentRL
```

Data:

```text
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/data/search_r1/training_data/train.parquet
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/data/search_r1/training_data/test.parquet
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/data/search_r1/retriever_index/e5_Flat.index
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/data/search_r1/retriever_index/wiki-18.jsonl
```

Model:

```text
Qwen/Qwen2.5-7B
/gs/bs/tga-digitaltwin/sasya/hf-cache/hub/models--Qwen--Qwen2.5-7B/snapshots/d149729398750b98c0af14eb82c78cfe92750796
```

Output roots:

```text
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/search_r1_baseline
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/checkpoints/search_r1_baseline
/gs/bs/tga-digitaltwin/sasya/selective-agentRL/tmp/job_scripts/$JOB_ID
```

## Resource And Cost Guardrails

- Current checked group point balance before preparing this run: `tga-digitaltwin` balance `1959.05`.
- Current checked group disk:
  - `/gs/fs/tga-digitaltwin`: `1893.67 / 2000.00 GB`, file count still over displayed quota.
  - `/gs/bs/tga-digitaltwin`: `90385.42 / 200000.00 GB`.
- Use `/gs/bs`, not `/gs/fs`, for this baseline.
- Requested wall time is 24 hours, but charge should follow actual runtime under TSUBAME accounting.
- Checkpoint retention is constrained with `+trainer.remove_previous_ckpt_in_save=True` and max actor/critic checkpoint counts set to `2`.

## Submit Command

```bash
rsync -az --delete \
  --exclude '.git' \
  --exclude '__pycache__' \
  --exclude '*.pyc' \
  --exclude '.venv' \
  --exclude '/wandb/' \
  --exclude '/outputs/' \
  --exclude '/checkpoints/' \
  --exclude '/verl_step_records/' \
  --exclude '/data/' \
  ./ tsubame:/work/1/ua04001/projects/selective-agentRL/

ssh tsubame 'cd /work/1/ua04001/projects/selective-agentRL && qsub -g tga-digitaltwin scripts/tsubame/search_r1_baseline_node_f.sh'
```

Submitted:

- Job ID: `8026554`
- Job name: `search_r1_base40`
- Resource: `node_f=1`
- Main log: `/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/search_r1_baseline.8026554.log`

Queue status:

- `2026-06-29 06:25:47 JST`: still queued as `qw`; no main log file yet.
- `qstat -j 8026554` shows the request was accepted with 192 slots and `h_rt=86400`.
- No failure record exists in `qacct` yet.

Do not submit the 1005-step reproduction until the 40-step pilot has been inspected.
