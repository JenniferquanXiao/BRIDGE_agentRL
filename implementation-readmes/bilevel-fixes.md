# Bilevel RAG — Two Correctness Fixes

Repo: `verl-tool`. Module under review: `verl_tool/bilevel_rag/`.
Context: a bilevel RL+RAG loop. `eta` is a LoRA-adapted E5 retriever; its loss is
`eta_loss = λ * retriever_PPO_loss + (1 - λ) * RAG_marginal_loss` (λ = `eta_rl_weight`).
Both fixes below affect ONLY the eta update. The theta/LLM PPO update is unaffected.

---

## Fix #1 — Double-weighting in the retriever PPO loss (HIGH)

### Where
- `verl_tool/bilevel_rag/rag/events.py` ~line 135-138 (`extract_bilevel_events`)
- `verl_tool/bilevel_rag/eta/updater.py` ~line 115-121 (`BilevelEtaManager.update`)

### Current code
`events.py`:
```python
counts = Counter(event.trajectory_id for event in events)
for event in events:
    event.weight = 1.0 / max(counts[event.trajectory_id], 1)
    event.advantage = event.advantage * event.weight   # <-- weight baked into advantage
```

`updater.py`:
```python
advantages = torch.tensor([event.advantage for event in events], ...)  # already * weight
retriever_rl_loss = clipped_retriever_ppo_loss(
    new_logprob=new_top1,
    old_logprob=old_top1,
    advantage=advantages,
    weights=event_weights(events, device=self.device),  # <-- weight applied AGAIN
)
```

`losses.py::clipped_retriever_ppo_loss` then does:
```python
loss = -torch.minimum(ratio * advantage, clipped * advantage)
return (loss * weights).sum() / weights.sum().clamp_min(1e-8)
```

### Why it's wrong
`event.weight` (= 1/num_retrieval_turns_in_trajectory) is applied twice: once baked
into `event.advantage` in events.py, then again via the `weights=` argument. Net effect
is each event is scaled by `w^2 / sum(w)` instead of `w / sum(w)`. This disproportionately
down-weights trajectories with more retrieval turns in the RL gradient.

The RAG-loss half does NOT have this bug — it applies the weight exactly once via
`_rag_weights` (which reads `event.weight`, not `event.advantage`). The two halves are
therefore weighted inconsistently.

### Fix (preferred: keep advantage raw, weight once via the loss arg)
In `events.py`, delete the in-place advantage scaling so `event.advantage` stays the raw
trajectory scalar:
```python
for event in events:
    event.weight = 1.0 / max(counts[event.trajectory_id], 1)
    # (removed) event.advantage = event.advantage * event.weight
```
Leave `updater.py` and `losses.py` unchanged. The `weights=event_weights(...)` arg now
applies the weight exactly once, and normalization (`/ weights.sum()`) matches the RAG
half.

### Verify
- Grep that `event.advantage` is not multiplied by `event.weight` anywhere.
- Confirm RL and RAG losses now apply `event.weight` exactly once each, with the same
  `sum(w_i * loss_i) / sum(w_i)` normalization.
- Existing test: `verl_tool/bilevel_rag/tests/test_events.py` — update/extend if it
  asserts the old pre-scaled advantage.

---

## Fix #3 — Answer-format mismatch in theta likelihood target (HIGH)

### Where
`verl_tool/bilevel_rag/rag/theta_payload.py` ~line 24-49 (`build_theta_payload_from_rows`)

### Current code
```python
def _doc_to_information(doc_text: str) -> str:
    title = doc_text.split("\n")[0] if doc_text else "No title"
    body = "\n".join(doc_text.split("\n")[1:]) if doc_text else "No content"
    return f"\n\n<information>Doc 1(Title: {title}) {body}</information>\n\n"

# ...
context = str(prefix) + _doc_to_information(str(doc))
target  = f"<answer> {gold} </answer>"          # <-- hardcoded format w/ spaces
context_ids = tokenizer.encode(context, add_special_tokens=False)
target_ids  = tokenizer.encode(target,  add_special_tokens=False)
```

This `target` is the sequence over which `log p(y | prefix, doc)` is computed (the
RAG marginal likelihood). `target_ids` are the tokens whose log-probs are summed.

### Why it's wrong
The RAG loss is supposed to measure "how likely is the policy to produce the gold answer
given this retrieved doc," so retrieval quality drives the signal. But the log-prob is
computed over the literal string `"<answer> {gold} </answer>"`. If the policy actually
emits a different surface form (e.g. `<answer>{gold}</answer>` without spaces, or a
`\boxed{}` template, or a different tag), the per-token log-probs are dominated by the
surprise of the *format tokens* rather than the retrieved content. The marginal loss
then ranks documents by format-fit, not relevance.

### Fix
1. Find the canonical answer surface form actually used in this project:
   - Reward manager: `search_r1_qa_em` (look at how it parses the answer from the
     generated text — search the repo for `search_r1_qa_em` and the `<answer>` regex).
   - The rollout/agent answer tag parsing:
     `verl_tool/bilevel_rag/tool_server/search_retrieval.py::_parse_answer_tags`
     uses `re.findall(r"<answer>(.*?)</answer>", ...)` then `.strip()`.
   - The prompt template the model is trained with (system/instruction prompt).
2. Make `target` reproduce the exact token sequence the policy generates for an answer
   — same tags, same spacing/newlines. Do NOT rely on the regex parser being
   whitespace-tolerant; tokenization is not.
3. Factor the format into a single shared constant/helper (e.g. an `answer_template(gold)`
   function or a module-level constant) so the rollout format and this likelihood target
   cannot drift apart in the future.

### Verify
- Manually: take one rollout where the model emitted an answer, decode its tokens, and
  confirm `target_ids` here reproduces the same answer-region token ids.
- Existing test: `verl_tool/bilevel_rag/tests/test_theta_payload.py` — add a case
  asserting `target` matches the canonical format constant.

### Scope note
Affects only `(1 - λ) * RAG_loss` in the eta update (λ = `bilevel_rag.eta_rl_weight`,
default 0.5). The retriever-PPO half and the theta/LLM PPO update do not use this target.

---

# Runtime Optimization — Bilevel Runner

The dominant bilevel-added cost is the theta likelihood forward pass
(`compute_bilevel_logp`) that feeds the RAG loss. It is currently configured
close to a worst case: rows are padded to ~8192 tokens AND processed one at a
time. The two changes below target that and are **config-only** (no code change
needed for the headline win — the config keys already exist and are read; the
training script just never sets them). Both affect ONLY the eta update's RAG
term; theta/LLM PPO is untouched.

Training script to edit: `verl_tool/bilevel_rag/scripts/train_search_r1_3b_bilevel.sh`
(the `python -m verl_tool.bilevel_rag.trainer.main_ppo ...` invocation).

Measurement: a `marked_timer("bilevel_eta", ...)` already exists at
`ray_trainer.py:255`. Compare the `bilevel_eta` timing before/after.

---

## Perf #1 — Batch the theta likelihood forward (HIGH, config-only)

### Where
- `verl_tool/bilevel_rag/trainer/ray_trainer.py` ~line 79 — reads
  `bilevel_rag.theta_likelihood_micro_batch_size`, **default 1**.
- `verl_tool/bilevel_rag/workers/fsdp_workers.py` ~line 33-38
  (`_payload_row_logps`) — loops `for start in range(0, N, micro_bsz)`.

### Problem
With the default of 1, the likelihood worker runs **one sequence per forward
pass**. The row count is `num_events × topk × num_gold_answers`, so this is
hundreds of single-sequence forwards per step.

### Fix
Set the micro-batch via the existing config key (no plumbing needed). Add to the
training script:
```bash
  +bilevel_rag.theta_likelihood_micro_batch_size=16 \
```
Tune `16` upward until the likelihood forward approaches the GPU memory ceiling.

### Verify
- `bilevel_eta` timer drops substantially.
- No OOM in `compute_bilevel_logp` at the chosen value.

---

## Perf #2 — Cap the theta likelihood length (HIGH, config-only)

### Where
- `verl_tool/bilevel_rag/trainer/ray_trainer.py` ~line 61 (`_bilevel_max_length`)
  — defaults to `max_model_len` or `prompt_length + response_length` (≈ 8192 in
  the Search-R1 script).
- `verl_tool/bilevel_rag/rag/theta_payload.py` (`build_theta_payload_from_rows`)
  — pads **every** row to `max_length`.

### Problem
Every likelihood row is padded to ~8192 tokens, but the real content is
`prefix_tail + one doc + <answer>gold</answer>`. For Search-R1 (single short QA
question, `max_turns=2`, `topk=3`, observations ≈ 400 tok) the realistic row is
~600–1500 tokens, so the majority of the forward's FLOPs are spent on padding.

### Fix
Set the cap via the existing config key. Add to the training script:
```bash
  +bilevel_rag.max_likelihood_length=2048 \
```

### Safety note (truncation behavior)
theta_payload.py reserves the answer first (never truncated) and appends the doc
at the tail, then **left-truncates** the context
(`context_ids = context_ids[-available_context:]`). Left-truncation keeps the
tail (doc + answer) but can drop the **front (the question)** if the prefix
exceeds the cap. For Search-R1 at 2048 this rarely fires (rows ≈ 600–1500 tok),
so quality impact is expected to be negligible. It would only bite if rollouts
routinely max out the 1024-token observation cap AND stack a long second turn.

### Optional hardening (code change — makes any cap safe)
Replace the pure left-truncation in theta_payload.py with **keep-head-and-tail**:
preserve the question region at the front + the doc/answer at the tail, drop the
middle (old reasoning / prior observations). This is analogous to the
`truncate_obs_side="middle"` strategy already used in the agent loop. With this,
an aggressive cap never drops the question.

### Verify
- Before committing the cap, log the pre-truncation length once in
  theta_payload.py: `full_len = len(context_ids) + len(target_ids)`, collect
  across a batch, inspect p50/p95/p99. If p99 < cap, truncation effectively never
  fires → zero quality impact, confirmed empirically.
- `bilevel_eta` timer drops ~4–5× from the length reduction alone.

---

## Scope note (both Perf items)
These tune ONLY the eta update's `(1 - λ) * RAG_loss` term (λ =
`bilevel_rag.eta_rl_weight`). The retriever-PPO half and the theta/LLM PPO update
are unaffected, so neither change alters theta training dynamics.
