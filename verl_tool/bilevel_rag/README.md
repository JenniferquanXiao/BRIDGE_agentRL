# Bilevel RAG-RL

This directory contains an independent bilevel RAG-RL implementation for `verl-tool`.
It is intentionally isolated under `verl_tool/bilevel_rag/` so the original
Search-R1 and verl-tool training paths remain runnable.

The current implementation targets Search-R1-style retrieval QA first, while
keeping the retriever update path generic enough to be extended to math,
code-generation, SWE, and multi-tool tasks.

## Algorithm Summary

The method trains:

- `theta`: the LLM policy, updated by the original verl-tool RL path.
- `eta`: an E5 LoRA query encoder, updated by a weighted retriever objective.

Eta is updated with:

```text
L_eta = lambda * L_retriever_RL + (1 - lambda) * L_RAG
```

where:

- `L_retriever_RL` is a clipped policy-gradient loss over the retrieved
  document action.
- `L_RAG` is a marginal answer likelihood over the top-k retrieved candidates.
- `lambda` is configured by `ETA_RL_WEIGHT`.

Theta is updated by the standard verl-tool actor update. For Search-R1 this
supports GRPO-style training through `RL_ALG=grpo`, and can also use PPO/GAE
style training through `RL_ALG=gae` if the base verl-tool config supports it.

## Important Runtime Paths

Large outputs should go to `/ephemeral`.

Typical locations:

```text
/ephemeral/quan/checkpoints/bilevel_rag/<run_name>/          # theta checkpoints
/ephemeral/verl-tool/bilevel-rag/<run_name>/runtime/         # eta_latest runtime adapter
/ephemeral/verl-tool/bilevel-rag/<run_name>/checkpoints/     # eta durable checkpoints
/ephemeral/quan/trajectory_dumps/bilevel_rag/<run_name>/     # validation and retrieval audit
/ephemeral/quan/logs/<run_name>.log                          # launch log
```

Ray is configured with a short path:

```text
/tmp/raybp -> /ephemeral/quan/raybp
```

This keeps Ray Unix socket paths short while storing the actual files on
`/ephemeral`.

## Best Checkpoint Packages

The checkpoint packages below are not tracked by git, but they are the current
canonical artifact folders for reproduction and downstream analysis.

```text
/ephemeral/verl-tool/bilevel-rag/best-checkpoints/latest-best
```

Current best bilevel RAG package:

- Selected checkpoint: `global_step_225`
- Best average validation score: `40.3`
- Main model checkpoint: `theta_global_step_225/`
- Eta LoRA adapter: `eta_global_step_225/`
- Package README:
  `/ephemeral/verl-tool/bilevel-rag/best-checkpoints/latest-best/README.md`

```text
/ephemeral/verl-tool/bilevel-rag/best-checkpoints/search-r1-reproduction-step250-timeout120
```

Current Search-R1 reproduction package:

- Selected checkpoint: `global_step_250`
- Best average validation score in the package: `35.1`
- Main model checkpoint: `theta_global_step_250/`
- Package README:
  `/ephemeral/verl-tool/bilevel-rag/best-checkpoints/search-r1-reproduction-step250-timeout120/README.md`

The earlier Search-R1 step-150 package is also preserved at:

```text
/ephemeral/verl-tool/bilevel-rag/best-checkpoints/search-r1-reproduction-step150-timeout120
```

## Fresh Search-R1 Bilevel Run

This command runs a fresh 0-to-100 Search-R1-scale bilevel experiment on
physical GPUs `0,1,2,4`, while placing physical GPU `0` last in
`CUDA_VISIBLE_DEVICES` to reduce the chance that local rank 0 lands on a GPU
that already has another process.

```bash
RUN_NAME=bilevel-searchr1-posterior-topk-fresh-0to100-gpus0124-gpu0safe-$(date +%Y%m%d_%H%M%S)

mkdir -p \
  /ephemeral/quan/raybp \
  /ephemeral/quan/tmp \
  /ephemeral/quan/hf/datasets \
  /ephemeral/quan/hf/hub \
  /ephemeral/quan/hf/transformers \
  /ephemeral/quan/logs \
  /ephemeral/quan/wandb/cache \
  /ephemeral/quan/wandb/data \
  /ephemeral/quan/wandb/artifacts \
  /ephemeral/quan/cache/torchinductor \
  /ephemeral/quan/cache/triton

if [ ! -L /tmp/raybp ]; then
  rm -rf /tmp/raybp
  ln -sT /ephemeral/quan/raybp /tmp/raybp
fi

nohup env \
  CUDA_VISIBLE_DEVICES=1,2,4,0 \
  TMPDIR=/ephemeral/quan/tmp \
  RAY_TMPDIR=/tmp/raybp \
  HF_HOME=/ephemeral/quan/hf \
  HF_DATASETS_CACHE=/ephemeral/quan/hf/datasets \
  HF_HUB_CACHE=/ephemeral/quan/hf/hub \
  TRANSFORMERS_CACHE=/ephemeral/quan/hf/transformers \
  WANDB_DIR=/ephemeral/quan/wandb \
  WANDB_CACHE_DIR=/ephemeral/quan/wandb/cache \
  WANDB_DATA_DIR=/ephemeral/quan/wandb/data \
  WANDB_ARTIFACT_DIR=/ephemeral/quan/wandb/artifacts \
  XDG_CACHE_HOME=/ephemeral/quan/cache \
  TORCHINDUCTOR_CACHE_DIR=/ephemeral/quan/cache/torchinductor \
  TRITON_CACHE_DIR=/ephemeral/quan/cache/triton \
  N_GPUS_PER_NODE=4 \
  RETRIEVER_PORT=8002 \
  ROLLOUT_N=5 \
  TOPK=3 \
  TOTAL_TRAINING_STEPS=100 \
  SAVE_FREQ=25 \
  TEST_FREQ=25 \
  GPU_MEMORY_UTILIZATION=0.18 \
  MAX_NUM_SEQS=64 \
  RL_ALG=grpo \
  RESUME_MODE=disable \
  RESUME_FROM_PATH=null \
  EXPERIMENT_NAME="${RUN_NAME}" \
  DEFAULT_LOCAL_DIR="/ephemeral/quan/checkpoints/bilevel_rag/${RUN_NAME}" \
  BILEVEL_RUNTIME_ROOT="/ephemeral/verl-tool/bilevel-rag/${RUN_NAME}" \
  RETRIEVER_RL_CREDIT=posterior_topk \
  POSTERIOR_TEMPERATURE=1.0 \
  RETRIEVAL_AUDIT_FREQ=25 \
  RETRIEVER_TIMEOUT=120 \
  TOOL_CALL_TIMEOUT=120 \
  bash verl_tool/bilevel_rag/scripts/train_search_r1_3b_bilevel.sh \
    trainer.total_training_steps=100 \
    trainer.val_before_train=False \
    'trainer.logger=["console","wandb"]' \
  > "/ephemeral/quan/logs/${RUN_NAME}.log" 2>&1 &
```

Notes:

- `CUDA_VISIBLE_DEVICES=1,2,4,0` means physical GPU `0` is local CUDA device
  `3`.
- `GPU_MEMORY_UTILIZATION=0.18` and `MAX_NUM_SEQS=64` are conservative settings
  for a shared GPU. If all four GPUs are free, increase them carefully.
- `RETRIEVER_TIMEOUT=120` controls the inner retrieval HTTP timeout.
- `TOOL_CALL_TIMEOUT=120` controls the outer verl-tool agent-call timeout.

## Monitoring

```bash
LOG=$(ls -t /ephemeral/quan/logs/bilevel-searchr1-posterior-topk-fresh-0to100-gpus0124-gpu0safe-*.log | head -n 1)

while true; do
  clear
  date
  echo "Log: $LOG"
  echo
  grep -aE 'Training Progress|step:[0-9]+ -|training/global_step|bilevel/num_events|bilevel/eta_|POST /reload_adapter|Final validation metrics|Traceback|RuntimeError|AssertionError|CUDA out of memory|No space left' "$LOG" | tail -n 120
  sleep 30
done
```

To inspect retrieval activity:

```bash
grep -aE 'POST /retrieve|POST /get_observation|<information>Doc|timeout|Attempt [0-9]+ failed' "$LOG" | tail -n 120
```

## Resume Modes

The launch script follows the normal verl-tool resume style.

Fresh run:

```bash
RESUME_MODE=disable
RESUME_FROM_PATH=null
```

Resume from the latest checkpoint under `DEFAULT_LOCAL_DIR`:

```bash
RESUME_MODE=auto
RESUME_FROM_PATH=null
```

Resume from a specific checkpoint path:

```bash
RESUME_MODE=resume_path
RESUME_FROM_PATH=/ephemeral/quan/checkpoints/bilevel_rag/<run_name>/global_step_<N>
```

Eta checkpoints are saved next to the bilevel runtime root:

```text
/ephemeral/verl-tool/bilevel-rag/<run_name>/checkpoints/global_step_<N>/eta/
```

When resuming, keep `DEFAULT_LOCAL_DIR`, `BILEVEL_RUNTIME_ROOT`, and
`EXPERIMENT_NAME` consistent with the run being resumed.

## Main Hyperparameters

Common knobs:

```text
RL_ALG=grpo                         # grpo or gae
ETA_RL_WEIGHT=0.5                   # lambda in lambda RL + (1-lambda) RAG
ETA_LR=1e-5                         # LoRA eta learning rate
RETRIEVER_RL_CREDIT=posterior_topk  # document-credit rule
POSTERIOR_TEMPERATURE=1.0
ETA_UPDATE_STAGE_STEPS=[25,100]
ETA_UPDATE_INTERVALS=[2,4,8]
TOPK=3
ROLLOUT_N=5
SAVE_FREQ=25
TEST_FREQ=25
```

The staged eta update schedule means:

```text
global steps 1-25:   update eta every 2 steps
global steps 26-100: update eta every 4 steps
global steps 101+:   update eta every 8 steps
```

## Code Map

Important files:

```text
scripts/train_search_r1_3b_bilevel.sh        # Search-R1 launch script
retrieval/server.py                          # bilevel retrieval server
tool_server/search_retrieval.py              # Search-R1 retrieval tool wrapper
agent_loop/verltool_agent_loop.py            # copied agent loop with bilevel event capture
eta/query_encoder.py                         # frozen E5 + trainable LoRA eta
eta/updater.py                               # eta RL/RAG loss, update schedule, checkpointing
rag/theta_likelihood.py                      # detached theta likelihood for eta RAG loss
rag/retrieval_audit.py                       # saved retrieval examples for analysis
trainer/main_ppo.py                          # bilevel trainer entrypoint
trainer/ray_trainer.py                       # eta update insertion and audit hooks
workers/fsdp_workers.py                      # theta likelihood RPC helper
```

## Extending To Other Tasks

The intended extension pattern is to keep the bilevel framework unchanged and
replace only the task-specific edges.

For a new task, define:

1. A task launch script under `verl_tool/bilevel_rag/scripts/`.
2. A task tool server or copied tool wrapper that returns bilevel events.
3. A prompt/action parser that identifies the retrieval query or tool query.
4. A reward/gold-answer source compatible with the task.
5. A likelihood target for `L_RAG`.

For Search-R1 QA:

```text
query = parsed <search>...</search>
context h = rollout prefix before <information>
document action = retrieved document candidate
target y = gold answer rendered as <answer> ... </answer>
```

For math reasoning with retrieval:

```text
query = model-generated search/query/tool argument
context h = math prompt plus current reasoning prefix
document action = retrieved theorem/example/solution snippet
target y = final gold answer or boxed answer
```

If the math task does not use retrieval, bilevel eta training is not meaningful
until a retrieval or tool-selection action is added.

For SWE/code tasks:

```text
query = search query, codebase query, issue query, or tool argument
context h = issue prompt plus current trajectory prefix
document action = file chunk, API doc, test output, or retrieved code snippet
target y = patch, unit-test result, or task-specific success target
```

For multi-tool tasks, the retriever-action abstraction can be generalized from
`document id` to `tool result id` or `candidate evidence id`. The key
requirement is that each event records:

```text
trajectory id
turn id
query/tool argument
prefix before observation
candidate ids
candidate scores/logprobs
selected candidate/action
question/task input
gold answer or task target
```

Then `eta/updater.py` can reuse the same policy-gradient path and, if a target
likelihood can be computed, the same RAG marginal-likelihood path.

## Safety Notes

- Do not use broad `ray stop` on a shared machine. It can kill unrelated local
  Ray clusters.
- Prefer stopping a run by killing its specific shell/trainer/tool/retriever
  PIDs or its tmux session.
- Keep Ray temp on `/tmp/raybp` only if it is a symlink to `/ephemeral`.
- Keep large caches and W&B local files on `/ephemeral`.
