# Baseline Result Comparison - 2026-06-30 22:15 JST

Purpose: compare the three monitored baselines against the VerlTool paper / official recipe targets without changing reproduction code or hyperparameters.

Sources checked:
- Paper: `docs/papers/verltool_2509.01055v1.pdf`
- Search-R1 official local README: `examples/train/search_r1/README.md`
- DeepSearch official local README: `examples/train/deepsearch/README.md`
- SQL ledgers: `exp_logs/skysql_repro/stage1_plan_and_data.md`, `exp_logs/skysql_repro/stage4_formal_nodef2_wandb.md`
- Remote logs under `/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs`

## Search-R1 / VT-Search

Run: `8027185`, `search-r1-7b-full1005-8h100-wandb-tsubame`, `node_f=2`, running.

Current comparable validation: step 20. Latest training step observed: step 30. Validation has only run at steps 0 and 20 so far.

Paper target row used for VerlTool target: Table 5, `Qwen2.5-7b-Base/Instruct`, `VT-Search-base (GRPO)`.

| Dataset | Current step 20 | Paper VT-Search GRPO | Gap |
| --- | ---: | ---: | ---: |
| NQ | 43.05 | 49.30 | -6.25 |
| TriviaQA | 61.39 | 66.20 | -4.81 |
| PopQA | 42.01 | 50.20 | -8.19 |
| HotpotQA | 36.92 | 44.80 | -7.88 |
| 2Wiki | 35.82 | 45.30 | -9.48 |
| MuSiQue | 14.44 | 19.30 | -4.86 |
| Bamboogle | 38.40 | 46.40 | -8.00 |
| Average | 38.86 | 45.93 | -7.07 |

Reference comparison: current step 20 average is already +3.85 points above the paper's `Search-R1-base (GRPO)` 7B average of 35.01, but remains below the VerlTool `VT-Search-base (GRPO)` row.

Interpretation: too early for a final paper comparison. The run is at about 3% of 1005 training steps, and official README curves report substantial movement between 40 and 200 steps. It still has room to rise.

## VT-DeepSearch

Run: `8033338`, `deepsearch-qwen3-8b-official100-nodef2-8h100-wandb-tsubame`, `node_f=2`, running.

Current comparable validation: step 60. Latest metric record observed: step 67.

Paper target rows: Table 7, `VT-DeepSearch (Qwen3-8B Based)`, `+ Snippets-Only` and `+ QwQ-32B`. The current training validation is not fully equivalent to the paper eval mode: the local README says training uses `process_snippets=False`, while evaluation enables further snippet processing and optionally QwQ-32B summarization; README explicitly warns training validation can be lower than actual evaluation.

| Metric | Current step 60 | Best so far | Paper Snippets-Only | Gap vs Snippets-Only |
| --- | ---: | ---: | ---: | ---: |
| GAIA accuracy | 9.71 | 12.62 at step 50 | 32.00 | -22.29 current / -19.38 best |
| HLE accuracy | 2.58 | 2.58 at step 60 | 7.80 | -5.22 |
| Average | 6.14 | 7.60 | 19.90 | -13.76 current / -12.30 best |

Interpretation: raw training validation is far below paper eval, but this is known to be pessimistic for DeepSearch. The run has 33 steps remaining and should finish; the correct next comparison is official evaluation mode on checkpoints, not hyperparameter changes during the baseline.

## VT-SQL

Run: `8034476`, `skysql-qwen25-coder-7b-official-nodef2-8h100-wandb-tsubame`, completed successfully.

Current final validation: step 60. Paper target row: Table 6, `VT-SQL (Qwen-2.5-Coder-7B-Instruct based) + GRPO`.

| Dataset | Current step 60 | Paper VT-SQL GRPO | Gap |
| --- | ---: | ---: | ---: |
| Spider Dev | 83.08 | 83.90 | -0.82 |
| Spider Test | 83.28 | 83.40 | -0.12 |
| Spider Realistic | 79.33 | 81.30 | -1.97 |
| Spider-DK | 70.65 | 71.60 | -0.95 |
| Spider-Syn | 71.08 | 73.40 | -2.32 |
| Average | 77.48 | 78.72 | -1.24 |

Interpretation: this is close to paper, with the biggest gap on Spider-Syn and Spider Realistic. Within this completed run it cannot rise further, but checkpoint selection/evaluation may recover a small amount: step 50 was better than step 60 on Spider Test and Spider Realistic. Any rerun or longer training should only happen after checking the official recipe/paper basis for checkpoint selection or step count.
