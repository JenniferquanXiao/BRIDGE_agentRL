# Incident: BRIDGE formal `8059932` head-node memory OOM (2026-07-03)

Archived 2026-07-05 00:56 JST. Written for infra review. All log line numbers refer to
`/gs/bs/tga-digitaltwin/sasya/selective-agentRL/logs/bridge_search_r1_formal200_nodef2_wandb.8059932.log` (25 MB) on TSUBAME.

## 1. Summary

| Item | Value |
| --- | --- |
| Job | `8059932 bridge_200`, `node_f=2` (2 hosts x 4 H100), wrapper `scripts/tsubame/bridge_search_r1_nodef2_formal200_wandb.sh` |
| Timeline | start 2026-07-03 16:55:41 JST, dead 20:23:49 JST (`ru_wallclock=12488s`, ~3.5 h) |
| qacct | `failed=0 exit_status=1 maxvmem=15.264T maxrss=774.863G` |
| W&B | `https://wandb.ai/team-sasya/bridge_search_r1/runs/noykyim7` |
| Progress at death | full validation (step 0) + step 1 complete; died during step 2 |
| Checkpoints | **none** (`SAVE_FREQ=10`, died at step 2); no retrieval audit (`freq=20`); only `validation/0.jsonl` dump |
| Direct cause | Ray memory monitor killed `ray::TaskRunner.run` when head node `10.28.10.67` hit 717.31/755.03 GB (95.0%); vLLM `EngineDeadError` followed; launcher exit 1 |

Startup gates all passed before the crash: Ray `READY 8.0` (log L97), retriever `faiss 1.8.0 gpus 4`
(L113), tool/retrieve probes OK, W&B online (L1024), full validation completed with sane step-0 scores
(NQ 0.210 / TriviaQA 0.385 / PopQA 0.274 / HotpotQA 0.110 / 2Wiki 0.045 / Musique 0.037 / Bamboogle 0.216, L244710).

## 2. Evidence

Ray OOM kill (L310713): node `10.28.10.67` at `717.31GB / 755.03GB (0.950046)` >= threshold 0.95.
Top memory consumers reported by Ray at kill time:

```text
PID       MEM(GB)  COMMAND
3624777   596.99   ray::TaskRunner.run          <- trainer driver (killed)
3622167    62.95   bridge-retriever-faissgpu18 python -m verl_tool.bilevel_rag.retrieval.server
3615228     4.13   ray gcs_server
(vLLM EngineCore processes ~0.7 GB each)
```

Step-1 metrics line (L276726), key values:

```text
bilevel/num_events=7812        bilevel/raw_candidate_count=78120   bilevel/event_row_frac=0.677
bilevel/eta_update_skipped=1   (eta interval=2 -> first real eta update is step 2)
bilevel/old_logprob_selected_mean=-2.257   bilevel/retriever_score_top0_mean=0.851
perf/cpu_memory_used_gb=201.68 (driver RSS after step 1, before the step-2 eta update)
timing_s/step=1387 (23.1 min)  timing_s/gen=995  timing_s/update_actor=193  timing_s/bilevel_eta=58
verl_tool/tool_calls mean=114.0s/traj (max 208s), client_queued_time mean=38.2s (max 95.6s)
```

Driver RSS 201.7 GB after step 1 -> 597 GB during step 2. Step 2 is the first step where
`BilevelEtaManager.update()` actually runs at formal scale (7812 events; step 1 skipped, `1 % 2 != 0`).

## 3. Root-cause analysis

Three compounding factors, all on the head node:

**(a) Full FAISS index loaded inside the trainer driver.**
`BilevelEtaManager` -> `FaissDocVectorStore` (`verl_tool/bilevel_rag/eta/doc_store.py`) does
`faiss.read_index(index_path)` in the TaskRunner process to reconstruct candidate doc vectors for the
eta update. The Flat index vector data is ~32 GB (measured earlier: single-GPU
`index_cpu_to_all_gpus` requested ~32.3 GB FlatData, job `8057937`). The retriever server process on
the same host already holds its own full copy (62.95 GB RSS incl. corpus + model). Duplicate residency.

**(b) Single autograd graph over all 7812 events' E5 encodes.**
`BilevelEtaManager._event_logqs` (`verl_tool/bilevel_rag/eta/updater.py:448-476`) encodes all event
queries (batch size `eta_query_batch_size=256`, ~31 minibatches of 256 tokens each) and keeps **all**
resulting log-q tensors in one graph; `update()` calls a single `eta_loss.backward()`
(`updater.py:633-635`). All forward activations for 7812 x 256-token BERT-base passes stay resident on
CPU until that one backward. This is the prime suspect for the ~400 GB jump during step 2. (Exact
attribution between (a)+(b)+payload buffers should be confirmed with a small-scale repro during the fix.)

**(c) Head-node co-location.** The same 755 GB host runs: TaskRunner driver, Ray head/GCS, the
full-index GPU-FAISS retriever server (63 GB), the tool server, and 4 of the 8 GPU workers.

**Why smokes/preflights missed it:** eta updates run on even steps; the formal-scale `node_f=2`
preflight `8057776` ran exactly 1 step (no eta update); tiny smokes (`8057685`/`8057719`) did trigger
eta updates but with only 6-15 events. The formal-scale eta-update path had never executed before step 2
of the formal run. Lesson: **preflights must run >= 3 steps to cross an eta update.**

## 4. Secondary findings (would have hurt even without the OOM)

1. **Throughput:** 23.1 min/step measured -> 200 steps ~= 77 h >> 24 h walltime (prior estimate was
   already pessimistic; reality is ~3x worse). `gen` dominates (995 s), driven by tool-call latency
   (mean 114 s/trajectory, queueing 38 s mean / 96 s max): 8192 concurrent trajectories against a tool
   server with `workers_per_tool=8`. Retriever-side batching behavior unreviewed.
2. **PPO ratio normalization mismatch (pre-existing, now with measured evidence).** Server old_logprobs
   are normalized over `server_internal_topk=20` candidates; after trainer-side truncation to the
   scheduled `internal_topk=10`, new log q is renormalized over 10 while old stays over 20
   (`rag/events.py::truncate_bilevel_events` slices without renorm; `eta/updater.py::_old_logprob_for_rank`
   uses raw values). Step-1 `old_logprob_selected_mean=-2.257` => top-1 holds only ~10% of the
   20-candidate mass (flat retrieval distribution) => uniform ratio inflation est. 1.3-1.6x, above the
   PPO clip (1.2): positive-advantage credit largely clipped away, negative-advantage amplified, for
   steps 1-100. Affects RL term only (lambda-weighted); posterior credit and L_RAG are invariant.
   Fix: renormalize old log q over the kept prefix (one logsumexp) + unit test.
3. **Checkpoint blackout window:** first checkpoint at step 10 means any death before that loses the
   whole segment (3.5 h burned here). Disk allows `SAVE_FREQ=5` (86 GB/ckpt measured; /gs/bs group usage
   101.5/200 TB).

## 5. Proposed mitigations (not yet implemented; for review)

| # | Change | Where | Effect |
| --- | --- | --- | --- |
| M1 | Chunked backward / gradient accumulation for the eta loss (per-chunk `backward()`, single `optimizer.step()`), mathematically equivalent to the current single-graph backward | `eta/updater.py::update` / `update_rl_only` | Caps activation residency at one chunk; primary OOM fix |
| M2 | Per-update event cap with random subsampling (env-tunable, e.g. 2048) | trainer `_run_bilevel_updates` or updater | Bounds memory AND theta-likelihood forward cost; standard mini-batch SGD, unbiased |
| M3 | Do not fully load the index in the driver: FAISS mmap (`IO_FLAG_MMAP`) for reconstruct-only use, or fetch candidate vectors from the retriever service over HTTP | `eta/doc_store.py` | Removes ~32 GB duplicate residency; verify against FAISS official docs first |
| M4 | Move retriever server off the head node (launcher layout) | `bridge_search_r1_gpu1x8_wandb.sh` | Frees ~63 GB on head; palliative |
| M5 | `SAVE_FREQ=5` for formal segments | formal wrapper | Halves checkpoint blackout |
| M6 | Raise `BILEVEL_TOOL_WORKERS` (8 -> 32-64) + review retriever server batching | wrapper env / retrieval server | Attacks the 114 s/traj tool latency |
| M7 | Renormalize truncated old log q (finding 4.2) | `eta/updater.py` (+ test) | Removes systematic RL-term bias for steps 1-100 |

Validation plan: unit tests for M1 (chunked == single-graph grads) and M7; then a `node_f=2`
**3-step** preflight (crosses the step-2 eta update) watching `perf/cpu_memory_used_gb`,
`bilevel/theta_likelihood_*`, `timing_s/bilevel_eta`, step wall time; only then formal resubmission.
Ablations must be resubmitted with the fixed code (their prior queue entries are gone, see below).

### Mitigation status (updated 2026-07-05)

- **M1: IMPLEMENTED** (commit `8b4ca90`). `bilevel_rag.eta_update_chunk_size` (recipe env
  `ETA_UPDATE_CHUNK_SIZE`, default 512; 0 = off). Exact-equivalence guaranteed by
  chunk/global-denominator scaling; 6 new unit tests (elementwise grad match for
  posterior_topk/selected/rl_only), full suite 42 passed. Not yet synced to TSUBAME.
- **M2: DEFERRED (owner decision, 2026-07-05).** Unlike M1 (a pure engineering-equivalent
  transform), M2 changes how much data each eta update consumes and therefore touches training
  semantics. Held back for now; revisit only if M1+M3 leave memory/throughput insufficient at the
  3-step preflight. Full explanation preserved in Appendix A.
- **M3: IMPLEMENTED** (2026-07-05). `bilevel_rag.doc_vector_mmap` (recipe env
  `BILEVEL_DOC_VECTOR_MMAP`, recipe default true; code default false). Uses
  `faiss.IO_FLAG_MMAP_IFC`, NOT the legacy `IO_FLAG_MMAP` — empirically measured on
  faiss 1.14.3 with a 614 MB IndexFlatIP: legacy flag silently full-loads
  (open +587 MB RSS), `IO_FLAG_MMAP_IFC` opens at +1 MB with bytewise-identical
  reconstruct; touched pages are clean file-backed (OS-evictable). Removes the
  ~32 GB rigid driver residency of the e5_Flat.index copy. Fails loudly if the
  faiss build lacks the flag (needs >= 1.11; training env has 1.14.3).
  Fallback if Lustre cold reads measure slow at preflight: copy the index to
  job-local `$T4TMPDIR` and mmap there (launcher path change only).
- **M7: IMPLEMENTED** (2026-07-05). Truncated behavior-policy log q is now renormalized
  onto the kept candidate prefix (`old' = old[:k] - logsumexp(old[:k])`) at every use
  site (posterior input, topk PPO old, selected old_top1, chunked variants). Properties:
  exact no-op when the kept set already carries the full distribution (fixed-topk runs
  and steps past the internal_topk switch are unaffected); posterior credit numerically
  invariant (softmax shift-invariance, test-locked); only the PPO ratio changes — the
  defining property "unchanged policy => ratio 1" is restored. New diagnostics
  `bilevel/old_logq_renorm_offset_{mean,max}` expose the pre-fix inflation
  (exp(offset) = the spurious ratio factor; expected ~0.3-0.5 for steps 1-100, 0 after).
  7 new unit tests; chunked-equivalence tests now run with truncated old vectors;
  full suite 53 passed.
- M4 (retriever off head node), M5 (SAVE_FREQ), M6 (tool workers): pending; M2 deferred.

### Verification result (preflight 8069505, 2026-07-05): MEMORY FIXES PASS

3 formal-scale steps (512x16, full-index GPU FAISS, node_f=2) completed cleanly:
`failed=0 exit_status=0 ru_wallclock=6955s`, actor checkpoint + eta adapter saved,
W&B run `bridge-search-r1-7b-preflight-train3-nodef2-wandb-tsubame_8069505`.

- **M1+M3 VERIFIED at formal scale**: the step-2 eta update (7751 events, 16 chunks,
  81,490 theta-likelihood rows) completed with driver memory flat at 207 GB
  (crashed run: 597 GB and climbing at the same point). `eta_update_num_chunks=16`.
- **Thread fix partially effective**: 32 intra-op threads -> 4-5x speedup; chunk loop
  1019 s (~17 min; chunks 34-108 s, variance = co-tenant CPU contention), total
  `timing_s/bilevel_eta` 1313 s. Workable but a heavy tax (~5 h per 24 h segment in
  the every-2-steps phase); GPU-side eta (worker-RPC hosting) is the follow-up.
- **M7 measured an exact-zero offset — which exposed a live config bug** (below).
  The "1.3-1.6x ratio inflation" estimate in section 4.2 was WRONG in premise:
  deployed runs never had the mismatch because candidates were already served at 10.
- Tool-call latency: step-1 157.3 s / success 0.978 with 8 workers on 07-05 vs
  114 s / 1.000 on 07-03 => environment-sensitive, worker count not the driver
  (see tool_call_latency_analysis.md, corrected).

### New finding: INTERNAL_TOPK env var silently overrides --internal_topk (live bug)

`bridge_search_r1_gpu1x8_wandb.sh:485` invokes the recipe with `INTERNAL_TOPK=10`
as an environment prefix, which every child process inherits; the bilevel tool
(`tool_server/search_retrieval.py:35`) gives `os.getenv("INTERNAL_TOPK")` precedence
over its `--internal_topk` CLI arg. Net effect: the retriever has been serving
**10** candidates (normalized over 10) in every BRIDGE run, although the recipe
computes and passes `--internal_topk 20 = max(INTERNAL_TOPK_VALUES)`. Consequences:
the scheduled 10->20 switch at step 100 is silently inert; truncation was always a
no-op; the M7-target mismatch never materialized (hence offset = 0). Evidence:
`raw_candidates_per_raw_event=10.0` in every step-1 line; `old_logq_renorm_offset`
exactly 0. Fix direction: make the explicit CLI arg win (env only as fallback);
after the fix the server serves 20 from step 1, the trainer truncates to the
scheduled 10 pre-step-100, and M7's renormalization becomes load-bearing exactly
as designed (offset metric should read ~log(mass_20/mass_10) > 0). Decision on
fixing vs pinning formal to fixed topk=10 is with the owner.

## 6. Actions taken & decisions (2026-07-04 ~ 07-05)

- 2026-07-04 19:24 JST: crash recorded in AGENT.md/current_status by prior session; `qhold` placed on
  ablations `8061368`/`8061369` to prevent repeat failures.
- 2026-07-05 00:4x JST: per project owner's decision, **`qdel 8061368 8061369`** (supersedes the earlier
  "hold until mitigation" note — jobs are deleted, to be resubmitted only with fixed code). Queue now has
  no jobs from this project.
- **Search-R1 baseline concluded**: resume `8045291` finished its 24 h segment cleanly
  (`failed=44` = h_rt kill, expected), checkpoint advanced 60 -> **120**. Owner decision: reward
  saturates within ~100 steps; **no further resume segments**. Baseline closed at `global_step_120`.
- **Monitoring policy**: login-node daemon processes are not durable (all three died unnoticed).
  All future monitors run on the local workstation (this machine), polling via `ssh tsubame` with the
  existing read-only scripts (`scripts/monitor_bridge_formal.sh` already supports local execution).
- **Storage policy reaffirmed**: do not use `/gs/fs` (group file-count quota already exceeded:
  5.80 M / 4.00 M files, 1858/2000 GB); everything stays on `/gs/bs` + `/work`.
- Cleanup opportunity (not yet done): 511 GB of smoke/preflight checkpoints under
  `checkpoints/bridge_search_r1/` are deletable once no longer needed.

## Appendix A: M2（每次 η 更新的事件数上限）详细说明 — 已暂缓

Owner 于 2026-07-05 决定暂缓 M2：M1 是纯工程等价变换（梯度逐元素不变），而 M2 改变了每次
更新实际消费的数据量，属于训练语义层面的改动。以下解释保留供后续（如 M1+M3 之后 preflight
仍然内存/吞吐不足时）重新评估。

### η 更新一次的成本结构

每次 η 更新（step <= 25 时每 2 步一次）的流水线：

```
7812 个事件
  -> (1) θ 似然计算：事件 x 候选文档 x 标准答案 ~= 81,000 行，
        每行都是一次 7B 模型 512-token 前向（GPU worker 上），为 L_RAG 提供
        "哪篇文档垫底时 LLM 更容易生成出正确答案"的信号 —— η 更新中最贵的计算项
  -> (2) E5 编码：7812 个查询过小编码器，算新检索概率（driver CPU 上）
  -> (3) 算 loss、反向传播、更新 LoRA
```

M1 修的只是 (3) 的激活内存；(1) 的 81,000 次 7B 前向 M1 完全没有减少，它同时是
"23 分钟/步"的帮凶之一，其载荷（8 万行文本）也占 driver 内存。

### M2 的做法与统计依据

在流水线入口（(1) 之前）按 `global_step` 为种子随机抽 N 个事件（提议 N=2048），本次更新只用
它们，(1)(2)(3) 全部缩到约 1/4。统计安全性的三层理由：

1. 原理：均匀随机子集的梯度是全量梯度的无偏估计（mini-batch SGD 的标准依据）；
2. 常规性：θ（7B 模型）本身就是每步从 ~17 万训练问题中抽 512 个训练的，η 作为百万级
   LoRA 一直在用"全量事件"反而是特例；
3. 本项目数据高度冗余：每个问题被采样 16 次（rollout_n=16）导致查询高度相似，step 1 实测
   78,120 个文档引用仅 44% 不重复，且 η 更新频繁，单次抽样噪声在连续更新间相互抵消。

实现要点（若启用）：均匀抽样 + 保留事件原权重 = 无偏，无需补偿性重加权；种子绑定
`global_step` 保证 resume 精确可复现；代码默认 0=关闭；新增 `bilevel/events_subsampled`、
`bilevel/event_sample_frac` 观测指标。

### 与 M1 的关系

- M1：改"怎么算梯度" —— 同样数据、不爆内存、梯度精确等价（零语义代价）；
- M2：改"用多少数据" —— 统计等价的随机子集换 ~4x 计算与内存缩减（引入可控梯度噪声，
  被数据冗余与更新频率稀释）。

M2 暂缓期间，θ 似然的计算量与载荷不变；若 preflight 显示 (1) 仍是瓶颈，优先考虑的替代
手段是 M6（工具并发）与调低 η 更新频率（`ETA_UPDATE_INTERVALS`，同为语义改动需 owner 确认），
或重新评估本项。
