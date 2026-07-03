# RAG-then-RL TSUBAME Adaptation Notes

Last updated: 2026-07-03 15:06 JST.

Scope: Search-R1 7B BRIDGE baseline `RAG-then-RL` from `docs/plans/plans.md`.

## Current Upstream Entry

Upstream script:

```text
verl_tool/bilevel_rag/scripts/baseline_rag_before_rl.sh
```

Behavior:

1. Phase 1 runs RAG-only eta updates:

```text
ETA_RL_WEIGHT=0.0
ETA_UPDATE_STAGE_STEPS=[]
ETA_UPDATE_INTERVALS=[1]
FREEZE_THETA=true
DISABLE_ETA_UPDATES=false
RESUME_MODE=disable
```

2. Phase 2 runs fixed-eta RL:

```text
INITIAL_ETA_ADAPTER_PATH=<phase1_runtime>/runtime/eta_latest
FREEZE_THETA=false
DISABLE_ETA_UPDATES=true
RESUME_MODE=disable
```

The script forwards all extra arguments to
`verl_tool/bilevel_rag/scripts/train_search_r1_3b_bilevel.sh`, so a Ray address
can be passed through both phases.

## Why It Is Not Wrapped Yet

The validated TSUBAME launcher is:

```text
scripts/tsubame/bridge_search_r1_gpu1x8_wandb.sh
```

It currently:

1. starts the Ray cluster for the allocation;
2. resolves model/retriever/data paths;
3. writes one overrides record;
4. runs exactly one training entry:

```text
bash "$job_script_dir/train_search_r1_bilevel.sh" \
  "+ray_kwargs.ray_init.address=$head_ip:$ray_port"
```

RAG-then-RL needs a two-phase entry under the same Ray allocation. The smallest
launcher change would be adding a configurable training entry, for example:

```text
BRIDGE_ENTRY_SCRIPT=${BRIDGE_ENTRY_SCRIPT:-$job_script_dir/train_search_r1_bilevel.sh}
bash "$BRIDGE_ENTRY_SCRIPT" "+ray_kwargs.ray_init.address=$head_ip:$ray_port"
```

That change would be default-preserving, but `8059932` is still queued and will
call this same shared launcher when it starts. To avoid introducing any risk to
the already-submitted formal job, do not edit the shared launcher for
RAG-then-RL until one of these is true:

- `8059932` has started and staged its job-local scripts; or
- `8059932` has completed/failed and the next submit can use a reviewed
  launcher change.

## Required TSUBAME Overrides

When it is safe to wrap, the RAG-then-RL node_f=2 wrapper should set:

```text
RUN_PROFILE=rag-then-rl200-nodef2-wandb
RUN_NAME=bridge-search-r1-7b-rag-then-rl200-nodef2-wandb-tsubame_$JOB_ID
BRIDGE_ENTRY_SCRIPT=verl_tool/bilevel_rag/scripts/baseline_rag_before_rl.sh
RAG_STEPS=20
RL_STEPS=200
ROLLOUT_N=16
TRAIN_BATCH_SIZE=512
VAL_BATCH_SIZE=2048
VAL_MAX_SAMPLES=-1
VAL_BEFORE_TRAIN=True or phase-specific RAG/RL values below
RAG_VAL_BEFORE_TRAIN=False
RL_VAL_BEFORE_TRAIN=True
WANDB_ENTITY=team-sasya
WANDB_PROJECT=bridge_search_r1
```

Phase-specific persistent paths should be explicit so nothing falls back to
`/ephemeral/quan`:

```text
BILEVEL_BASELINE_ROOT=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/outputs/bridge_search_r1/$RUN_NAME/rag_then_rl
PHASE1_EXPERIMENT_NAME=${RUN_NAME}-phase1-rag20
PHASE2_EXPERIMENT_NAME=${RUN_NAME}-phase2-rl200
PHASE1_RUNTIME_ROOT=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/outputs/bridge_search_r1/$RUN_NAME/phase1_rag20
PHASE2_RUNTIME_ROOT=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/outputs/bridge_search_r1/$RUN_NAME/phase2_rl200
PHASE1_DEFAULT_LOCAL_DIR=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/checkpoints/bridge_search_r1/${RUN_NAME}_phase1_rag20
PHASE2_DEFAULT_LOCAL_DIR=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/checkpoints/bridge_search_r1/${RUN_NAME}_phase2_rl200
PHASE1_LOG=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/bridge_search_r1/${RUN_NAME}.phase1_rag20.log
PHASE2_LOG=/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/bridge_search_r1/${RUN_NAME}.phase2_rl200.log
```

## Open Semantics To Confirm Before Submit

`docs/plans/plans.md` says:

```text
RAG-only eta phase 20 steps, then fixed-eta RL phase to the same 200-step comparison window.
```

Before submitting this baseline, decide whether `RL_STEPS` should mean:

- `200` RL updates after the 20-step RAG-only eta phase, which gives a
  200-step RL comparison window but 220 total optimizer steps across both
  phases; or
- `180` RL updates after the 20-step RAG-only eta phase, which gives 200 total
  phase steps.

The upstream script default is older and says `RAG_STEPS=20`, `RL_STEPS=250`.
For the current Search-R1 7B plan, the likely default should be `RL_STEPS=200`,
but that is an experiment-design choice and should be confirmed before formal
submission.

## Current Decision

Do not edit the shared TSUBAME launcher while formal job `8059932` is queued.
Prepared decoupled-RAG and decoupled-RL wrappers only, because they reuse the
existing formal wrapper through environment overrides and do not require shared
launcher changes.
