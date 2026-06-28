# Bilevel RAG Final Experiment Summary

This file is a compact project memory for future Codex sessions and local
analysis. It summarizes the implemented bilevel RAG method, the best saved
checkpoints, main baseline results, and the artifacts needed for document
quality analysis.

## Implementation

The bilevel implementation lives under:

```text
verl_tool/bilevel_rag/
```

It is intentionally independent from the original Search-R1 and verl-tool
paths. The current algorithm uses one trainable E5 LoRA retriever query encoder
`eta` and the original verl-tool policy-gradient update for the LLM policy
`theta`.

Eta is updated by a weighted combination of retriever policy gradient and RAG
marginal likelihood:

```text
L_eta = lambda * L_retriever_RL + (1 - lambda) * L_RAG
```

Theta is updated by the standard verl-tool RL actor path. The current main
Search-R1 configuration uses GRPO-style training.

Key implementation files:

```text
verl_tool/bilevel_rag/scripts/train_search_r1_3b_bilevel.sh
verl_tool/bilevel_rag/trainer/ray_trainer.py
verl_tool/bilevel_rag/eta/updater.py
verl_tool/bilevel_rag/rag/losses.py
verl_tool/bilevel_rag/retrieval/server.py
verl_tool/bilevel_rag/tool_server/search_retrieval.py
verl_tool/bilevel_rag/workers/fsdp_workers.py
```

## Best Bilevel Run

Best packaged checkpoint:

```text
/ephemeral/verl-tool/bilevel-rag/best-checkpoints/latest-best
```

Selected checkpoint:

```text
global_step_225
```

Best bilevel average score:

```text
40.3
```

Important contents:

```text
theta_global_step_225/        # full verl theta checkpoint
eta_global_step_225/          # standalone eta LoRA adapter
validation/                   # full validation dumps, 51,713 rows per step
retrieval_audit/              # training retrieval audit JSONLs
logs/                         # segmented run logs
metadata/                     # git status/commit at packaging time
README.md                     # package details
```

Key hyperparameters at the best checkpoint:

```text
ROLLOUT_N=8
TOPK=3                         # visible to LLM
INTERNAL_TOPK=20               # internal retriever/RAG candidate set at step 225
ETA_LR=5e-5
ETA_RL_WEIGHT=0.8
Q_TEMPERATURE=0.4
POSTERIOR_TEMPERATURE=0.5
RETRIEVER_RL_CREDIT=posterior_topk
LoRA rank=16
LoRA alpha=16
ETA_UPDATE_STAGE_STEPS=[25,100]
ETA_UPDATE_INTERVALS=[2,4,8]
```

Best step 225 scores:

| Dataset | Bilevel Step 225 |
|---|---:|
| NQ | 47.3 |
| TriviaQA | 63.4 |
| PopQA | 46.0 |
| HotpotQA | 40.2 |
| 2Wiki | 40.1 |
| MuSiQue | 14.3 |
| Bamboogle | 30.4 |
| Average | 40.3 |

## Search-R1 Reproduction Baseline

Current Search-R1 reproduction package:

```text
/ephemeral/verl-tool/bilevel-rag/best-checkpoints/search-r1-reproduction-step250-timeout120
```

Earlier Search-R1 step-150 package:

```text
/ephemeral/verl-tool/bilevel-rag/best-checkpoints/search-r1-reproduction-step150-timeout120
```

Search-R1 step 250 scores:

| Dataset | Search-R1 Step 250 |
|---|---:|
| NQ | 46.2 |
| TriviaQA | 62.0 |
| PopQA | 44.8 |
| HotpotQA | 34.6 |
| 2Wiki | 29.1 |
| MuSiQue | 9.3 |
| Bamboogle | 20.0 |
| Average | 35.1 |

## Other Baselines

MOE/RAG-only eta baseline final available result:

| Dataset | MOE Step 250 |
|---|---:|
| NQ | 47.3 |
| TriviaQA | 63.9 |
| PopQA | 45.3 |
| HotpotQA | 33.9 |
| 2Wiki | 30.6 |
| MuSiQue | 8.9 |
| Bamboogle | 18.4 |
| Average | 35.5 |

RL-only eta baseline final available result:

| Dataset | RL-only Eta Step 250 |
|---|---:|
| NQ | 47.1 |
| TriviaQA | 62.0 |
| PopQA | 45.8 |
| HotpotQA | 34.2 |
| 2Wiki | 31.0 |
| MuSiQue | 8.8 |
| Bamboogle | 16.0 |
| Average | 35.0 |

RAG-on-Search-R1 checkpoint baseline:

```text
run: rl-before-rag-searchr1step250-rag20-rollout8-visible3-internal20-eta5e5-qtemp04-timeout120-gpu4567-20260627_144241
```

| Dataset | Step 260 | Step 270 |
|---|---:|---:|
| NQ | 46.2 | 46.0 |
| TriviaQA | 62.2 | 62.2 |
| PopQA | 45.0 | 45.3 |
| HotpotQA | 34.6 | 34.7 |
| 2Wiki | 29.2 | 29.2 |
| MuSiQue | 9.5 | 9.4 |
| Bamboogle | 20.0 | 20.8 |
| Average | 35.3 | 35.4 |

RAG-before-RL baseline:

```text
run prefix: rag-before-rl-rag20-rl250-rollout8-visible3-internal10to20-eta5e5-qtemp04-timeout120-gpu0123-20260626_144744
```

Available scores while this summary was written:

| Dataset | Phase1 Step 20 | Phase2 Step 50 | Phase2 Step 100 | Phase2 Step 150 |
|---|---:|---:|---:|---:|
| NQ | 17.9 | 44.0 | 45.7 | 46.0 |
| TriviaQA | 30.3 | 61.1 | 62.0 | 61.8 |
| PopQA | 20.4 | 45.0 | 45.8 | 43.6 |
| HotpotQA | 11.2 | 30.1 | 32.1 | 33.2 |
| 2Wiki | 11.7 | 28.2 | 29.3 | 28.8 |
| MuSiQue | 3.5 | 6.5 | 6.8 | 8.2 |
| Bamboogle | 6.4 | 12.8 | 10.4 | 15.2 |
| Average | 14.5 | 32.5 | 33.2 | 33.8 |

## Main Interpretation

Bilevel RAG is the strongest observed method so far. It improves especially on
multi-hop datasets:

```text
HotpotQA, 2Wiki, MuSiQue, Bamboogle
```

The simple baselines that update eta independently or sequentially do not match
the best bilevel result. This supports the value of coupling eta updates with
the RL training process instead of treating retrieval tuning as a separate
pretrain/posttrain step.

## Retrieval Audit And Document Quality

The latest-best package includes retrieval audits at:

```text
/ephemeral/verl-tool/bilevel-rag/best-checkpoints/latest-best/retrieval_audit/
```

Saved audit steps:

```text
25, 50, 75, 100, 125, 150, 175, 200, 225
```

These audits are from training rollouts, not validation. They contain ranked
candidate documents with:

```text
query
question
gold_answers
prefix_text
candidates[*].rank
candidates[*].doc_id
candidates[*].faiss_index
candidates[*].score
candidates[*].old_logprob
candidates[*].selected
candidates[*].title
candidates[*].contents
```

At step 225, the audit contains top-20 candidates per event. The visible top-3
documents are the first three candidates, ranks 0, 1, and 2. The LLM saw only
top-3 in `<information>...</information>`, while eta/RAG optimization used the
larger internal candidate set.

Important caveat: audit document text may be truncated. Full documents can be
recovered using `doc_id` or `faiss_index` from:

```text
data/search_r1/retriever_index/wiki-18.jsonl
```

This corpus file is about 14 GB.

## LLM-as-Judge Plan For Document Quality

Recommended support metrics:

```text
support@3
support@10
support@20
gain_10_minus_3
gain_20_minus_10
first_support_rank
noise_rate@k
single_doc_support@k
multi_doc_support@k
```

Judge prompt should ask whether the retrieved documents contain enough evidence
to support the gold answer, using only the provided documents and no outside
knowledge.

Recommended judge setup:

```text
main judge: gpt-5.4-mini
calibration judge: gpt-5.5 on 5-10% sample
temperature: 0
output: JSON schema
```

Approximate price estimates from the actual audit sizes:

```text
step 225 only: under $10
one large audit step: about $25-$60 with calibration
all latest-best audits: about $200-$450 with calibration
```

GPT-4o can be used for a pilot, but it is likely more expensive than
`gpt-5.4-mini` and not preferable for the final judge.

## Backup Notes

Important artifacts to back up before losing cluster access:

```text
/ephemeral/verl-tool/bilevel-rag/best-checkpoints/latest-best
/ephemeral/verl-tool/bilevel-rag/best-checkpoints/search-r1-reproduction-step250-timeout120
/home/quan/quan/verl-tool/data/search_r1/retriever_index/wiki-18.jsonl
/home/quan/.codex/
```

Suggested local destination:

```text
/Users/quan/Documents/E/cornell/research/agentic_RL/outputs/bilevel_rag/
```

Codex history backup is useful as an archive, but local Codex may not
automatically import remote sessions into its UI. For future Codex work, this
summary file and the package READMEs are the fastest context sources.

## Operational Notes

- Avoid broad `ray stop` on shared machines.
- Use specific tmux/session/PID cleanup for individual runs.
- Keep large outputs, Ray temp, caches, W&B data, checkpoints, and audits on
  `/ephemeral`.
- Retrieval ports used frequently:
  - `8002` for GPU 0-3 runs
  - `8003` for GPU 4-7 concurrent runs
- Search-R1 corpus/index are not included in the latest-best checkpoint package
  because they are large and reproducible, but the corpus is needed to recover
  full document text from audit `doc_id`/`faiss_index`.

