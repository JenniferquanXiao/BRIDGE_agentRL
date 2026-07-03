# Experiment Plan

## 1. Search-R1 7B Tasks

**Priority:** High

Reproduce the VT-Search paper result, tune for **bilevel RAG (BRIDGE)**, and run the other three baselines a–c.

Use the best evaluation scores within **200 steps**.

### Grounding for the first BRIDGE batch

- Paper target: VerlTool `docs/papers/verltool_2509.01055v1.pdf`, Table 5 and Appendix A.2/A.7, Search-R1 / VT-Search with `Qwen2.5-7B`.
- Official recipe baseline: `examples/train/search_r1/README.md` and `examples/train/search_r1/train_7b.sh`.
- Bilevel implementation: `verl_tool/bilevel_rag/README.md` and `implementation-readmes/bilevel-rag-final-experiment-summary.md`.
- TSUBAME rules and paths: `docs/tsubame_runbook.md`.

Training-side settings should stay aligned with VT-Search 7B unless explicitly marked as a BRIDGE-specific or TSUBAME-resource setting:

| Setting | Value |
| --- | --- |
| Policy model | `Qwen/Qwen2.5-7B` |
| Data | Search-R1 train/test parquet under `$BS_ROOT/data/search_r1/training_data` |
| Retriever corpus/index | 2018 Wikipedia E5 FAISS index under `$BS_ROOT/data/search_r1/retriever_index` |
| Reward | `search_r1_qa_em` |
| Algorithm | `grpo` |
| Train batch / rollout n / PPO mini batch | `512 / 16 / 64` |
| Max turns | `2` |
| Prompt / response / action / observation | `4096 / 4096 / 2048 / 1024` |
| Actor LR / critic LR | `1e-6 / 1e-5` |
| Visible retrieval top-k | `TOPK=3` |
| Validation | `val_before_train=True`, deterministic val, `test_freq=20` |
| Formal comparison window | best validation average from step `0..200` |

BRIDGE-specific default for the first formal run:

| Setting | Value |
| --- | --- |
| `ETA_LR` | `5e-5` |
| `ETA_RL_WEIGHT` | `0.8` |
| `RETRIEVER_RL_CREDIT` | `posterior_topk` |
| `Q_TEMPERATURE` | `0.4` |
| `POSTERIOR_TEMPERATURE` | `0.5` |
| `INTERNAL_TOPK` schedule | `10 -> 20` at step `100` |
| Eta update schedule | steps `[25,100]`, intervals `[2,4,8]` |
| Theta likelihood micro batch / max length | `8 / 512` first, inspect truncation metrics in smoke |
| Resource target | `node_f=2`, 8 H100, GPU FAISS on head node |
| W&B | entity `team-sasya`, project `bridge_search_r1` |

Prepared TSUBAME entrypoints:

| Purpose | Script | Resource | Notes |
| --- | --- | --- | --- |
| Env/import check | `scripts/tsubame/bridge_search_r1_env_check.sh` | `gpu_1=1` | No model load/training; checks deps, data paths, syntax, py_compile. |
| Fast multi-host smoke | `scripts/tsubame/bridge_search_r1_gpu1x8_wandb.sh` | `gpu_1=8` | Defaults to CPU FAISS because `gpu_1` exposes one GPU per host. |
| Expensive integration preflight | `scripts/tsubame/bridge_search_r1_nodef2_preflight1_wandb.sh` | `node_f=2` | 1 step, GPU FAISS, reduced batch/n. Use before formal. |
| Main BRIDGE formal | `scripts/tsubame/bridge_search_r1_nodef2_formal200_wandb.sh` | `node_f=2` | 200 steps, paper-aligned Search-R1 7B training side. |

### Baselines

a. **Decoupled-RAG**  
RL for LLM, and RAG fine-tuning for retrieval eta.

- Set `eta_rl_weight=0`
- Use the same Search-R1 7B training-side settings as BRIDGE.
- Candidate command template: run BRIDGE formal wrapper with `ETA_RL_WEIGHT=0 ETA_RL_WEIGHT_VALUES='[0.0]'`.

b. **Decoupled-RL**  
RL for LLM, and same RL fine-tuning for retrieval eta.

- Set `eta_rl_weight=1`
- For the strict RL-only eta path in the current implementation, also set `RETRIEVER_RL_CREDIT=selected`; otherwise `posterior_topk` still uses theta likelihood to compute posterior credit.
- Candidate command template: run BRIDGE formal wrapper with `ETA_RL_WEIGHT=1 ETA_RL_WEIGHT_VALUES='[1.0]' RETRIEVER_RL_CREDIT=selected`.

c. **RAG-then-RL**

- Script: `verl_tool/bilevel_rag/scripts/baseline_rag_before_rl.sh`
- Remote upstream added this script, but it currently defaults to old `/ephemeral/quan` paths. It must be wrapped/adapted to TSUBAME paths before formal use.
- First-pass setting from upstream summary: RAG-only eta phase `20` steps, then fixed-eta RL phase to the same 200-step comparison window.

---

## 2. Ablation Study of Document Pools on the Retrieval Side for BRIDGE

As we keep the same top-K choices, `TOPK`, fed into the RL training, we can ablate the top-K choices for the retrieval side, `INTERNAL_TOPK`.

Usually, the internal top-K should be larger than the one fed to the RL side, because retrieval optimization needs to have both positive and negative documents.

### Things to ablate

1. **Fixed document pool**

   Keep top-5, top-10, or top-20 fixed during training, and study how the number of documents affects final performance.

2. **Gradually increase the document pool**

   Example:

   - Use top-10 at first
   - Use top-20 from step 100
   - Continue increasing as needed

   Note: This strategy is the best from prior experience.

---

## 3. Ablation Study of the Reweighting Parameter Effect on the Retrieval Side

### Things to ablate

1. **Fixed reweighting constant**

   Example:

   - Keep the reweighting constant at `0.6` during training

   Goal: determine whether a smaller or larger reweighting constant helps, or whether performance is relatively stable under different reweighting parameters.

2. **Gradually increase or decrease the reweighting parameter**

   Example:

   - Use `0.6` at first
   - Use `0.7` from step 100
   - Continue increasing or decreasing as needed
