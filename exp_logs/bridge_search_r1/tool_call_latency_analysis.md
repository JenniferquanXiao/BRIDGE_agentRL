# BRIDGE 工具调用延迟问题分析（供 infra review）

归档 2026-07-05。问题：BRIDGE Search-R1 训练中，单次工具调用（`<search>` → 检索 → 返回文档）
端到端平均 **114 秒**，占单步 28 分钟里 `gen` 阶段（16.5 分钟）的绝对大头；把 tool worker 从
8 调到 32 反而恶化到 153.6 秒并出现 1.9% 超时失败。本文档给出实测数据、调用链、瓶颈判断、
候选方案和需要拍板的问题。

## 1. 实测数据

三次同规模（每步 512 题 × 16 采样 = 8192 条轨迹，~7500-7800 次检索调用/步）的 step-1 测量：

| 指标 | 8 workers（8059932，07-03） | 32 workers（8067139，07-05） | 8 workers（8069505，07-05） |
| --- | --- | --- | --- |
| 工具调用端到端均值 `session_request_time` | 114.0 s（max 208 s） | 153.6 s | 157.3 s |
| 客户端排队均值 `client_queued_time` | 38.2 s（max 95.6 s） | 44.6 s | — |
| **成功率 `tool_call_success`** | **1.000** | **0.981** | **0.978** |
| `timing_s/gen` | 995 s | 1328 s | — |
| 单步总耗时 | 23.1 min | 27.6 min | 28.3 min |

**重要订正（加入 07-05 第三列后）**：最初"32 workers 比 8 差"的归因不成立——07-05 当天
8 和 32 workers 几乎一样慢（157 vs 154s）且都有 ~2% 超时失败，而 07-03 的 8 workers 明显
更快（114s、零失败）。更合理的解释：**延迟对环境敏感**（节点分布/共享互联与存储的当日
负载——同账号其他项目的大作业在共享资源类型上运行），worker 数在 8-32 区间内不是主导
变量。这不改变第 3 节的瓶颈判断（batch=1 排队），反而说明该服务裕量太薄、对环境波动没有
抵抗力；同时意味着 **~2% 超时失败在当前架构下随时可能出现**（非某个 worker 配置独有），
对正式训练是常驻的语义污染源。

超时红线：`RETRIEVER_TIMEOUT=120s`、`TOOL_CALL_TIMEOUT=120s`。均值已贴线/越线。临时缓解
选项（需拍板）：两个超时放宽到 240s——用更长的 gen 换成功率回 1.0；根治仍是 D1 攒批。

## 2. 调用链与拓扑

```
8 x AgentLoopWorker（8192 条轨迹异步生成，遇 </search> 各自独立发请求）
  → tool server（verl_tool/bilevel_rag/tool_server/server.py，workers_per_tool=8）
      每个动作单独处理：conduct_action() 发一个【单条查询】的 HTTP POST
  → retriever 服务（verl_tool/bilevel_rag/retrieval/server.py，独立 conda env，
      uvicorn 单进程；faiss-gpu 1.8.0，e5_Flat.index ~32GB 分片在 head 节点 4 张 H100 上，
      与训练共享这 4 张卡——训练侧每卡已 reserve ~62GB/94GB）
      每个请求：E5 编码 1 条 → GPU FAISS 搜索（batch=1）→ 取 internal_topk=20 篇文档
      → log_softmax → 返回 JSON（20 篇全文，约 20-40KB）
```

拓扑：`node_f=2`（2 台 × 4 H100 独占），retriever 只在 head 节点。

## 3. 瓶颈判断：batch=1 的 GPU 服务在突发洪峰下排队

单条查询的**真实计算量**是几十毫秒级（E5 单条编码 + GPU FAISS 单条搜索 + 内存取文档）。
114 秒里 99% 是排队，机制：

- 8192 条轨迹的生成高度同步，到达 `</search>` 的时间扎堆，短窗口内数千请求涌向同一个
  单进程 retriever；
- 整条链路 batch=1：tool 逐条发、retriever 逐条编码/搜索。GPU 服务在 batch=1 下吞吐被
  单条往返时间钉死（量级估算：若有效吞吐 ~50 请求/s，7800 个请求排空需 ~156s，与实测
  100-200s 的延迟分布吻合）；
- **为什么加 worker 更糟**：瓶颈在 retriever 的单条吞吐，多开 tool worker 只是把队伍从
  tool server 门口挪到 retriever 门口，并发↑ → 在队时间↑ → 尾部破 120s 超时。教科书式的
  "瓶颈之前加并发无效"。

（旁证：η 更新慢的问题已另案确诊为 driver 单线程，与本问题无关；GPU FAISS 本身已启用。）

## 4. 候选方案

### D1（主推荐）：tool 侧动态攒批 dynamic batching

请求到达后不立刻发，等一个极短窗口（如 10-20ms）或攒满 N 条（如 128-256），合并为一个
批量 `/retrieve` 请求，返回后按序拆分、resolve 各自的 future。

- **retriever 服务端零改动**：`/retrieve` 本来就接受 `{"queries": [...], ...}` 列表
  （现有 readiness probe 的 curl 就是列表格式）；服务端对列表天然走批量编码 + 批量 FAISS
  搜索（需 review 服务端实现确认列表路径确实批量执行，而非内部循环）；
- 改动集中在 bilevel tool（约 100-150 行：asyncio 队列 + 后台攒批协程 + future 分发）；
- GPU 批量特性：一次算 256 条几乎与算 1 条同速 → 7800 条 ≈ 30-60 个批 ≈ GPU 总耗时秒级；
- 预期：工具调用从 ~114s 降到秒级，`gen` 显著缩短，单步有望 28min → ~18min
  （200 步从 ~4 个 24h 段降到 ~2.5 段）。

### D2（廉价补充）：带 adapter 版本号的查询缓存

GRPO 每题 16 采样产生大量重复查询（实测文档引用仅 44% 不重复）。tool 侧 LRU 缓存可直接
吃掉重复部分。**关键语义约束**：η（检索器 LoRA）每 2 步热更新一次、检索结果随之变化，
缓存键必须是 `(query, adapter_version)`，`/reload_adapter` 后旧版本条目自然失效。
仓库内 `verl_tool/servers/tools/google_search.py` 的 `AsyncLRUCache` 是现成模板。

### D3（不推荐）：多开 retriever 副本

每个副本需要自己的 ~32GB 索引 GPU 分片，而这 4 张卡同时承载训练（62GB/94GB 已用），
拿显存换吞吐性价比低；且多副本间 adapter 热更新一致性要额外处理。

### D0（动手前置）：retriever 服务端每请求耗时统计

在 `/retrieve` handler 加计时日志（收到时刻、编码耗时、搜索耗时、在队推断），用一次
preflight 实锤"排队占 99%"的推断再写攒批代码。几行改动。

## 5. 关键约束（改动必须满足）

1. **语义不变**：同一查询在同一 adapter 版本下必须返回相同文档集合与 log 概率
   （old_logprobs 进 PPO ratio，是训练语义的一部分）。D1/D2 均满足（只是运输/复用方式变化）。
2. **adapter 热更新**：η 每次更新后 POST `/reload_adapter`，缓存/攒批不得跨版本混用结果。
3. **超时预算**：攒批窗口（10-20ms）远小于 120s 超时，无风险；但批量请求的单次超时需
   按批放宽（一个 256 条的批在服务端峰值可能数百 ms-数秒）。
4. **切入时机零风险**：formal 计划分 3-4 个 24h 段 resume 接力；D1/D2 语义不变，
   可在段间边界切入，不影响已跑段的可比性。formal 第一段不等本优化。

## 6. 需要 infra 拍板/建议的问题

1. 攒批放在哪层：bilevel tool 内部（当前方案，改动最小）vs 独立 sidecar/代理进程？
2. 批量参数：max_wait（10-20ms?）与 max_batch（128/256?）的取值；
3. retriever uvicorn 是否值得同时开 async 并发或多 worker 线程（GIL 下对 GPU 调用的
   实际收益存疑）；
4. 是否有团队现成的 dynamic batching 组件/惯例可以复用，避免自造。

## 7. 相关文件

- tool：`verl_tool/bilevel_rag/tool_server/search_retrieval.py`（`conduct_action` 单条 POST 处）、
  `verl_tool/bilevel_rag/tool_server/server.py`
- retriever 服务：`verl_tool/bilevel_rag/retrieval/server.py`（`/retrieve`、`/reload_adapter`）
- 缓存模板：`verl_tool/servers/tools/google_search.py`（`AsyncLRUCache`）
- 实测数据出处：`logs/bridge_search_r1_formal200_nodef2_wandb.8059932.log`（8 workers step:1 行）、
  `logs/bridge_search_r1_nodef2_preflight1_wandb.8067139.log`（32 workers step:1 行），
  以及 `exp_logs/bridge_search_r1/incident_20260703_formal_8059932_oom.md`（背景）
