# Bilevel RAG + Tool-Use RL Implementation Guide for `verl-tool`

This document is a self-contained handoff for a coding agent that has no prior
context about the algorithm. The goal is to implement a bilevel method on top of
`verl-tool` where a language-model policy and E5 query-encoder LoRA adapters are
optimized together.

The intended base codebase is `verl-tool`, a `verl`-based tool-agent RL framework.
Use the Search-R1-style example as the first target because it already has the
core tool-use pattern:

```text
<think>...</think>
<search>query</search>
<information>retrieved evidence</information>
<answer>...</answer>
```

The method should start from Search-R1-style retrieval, then add trainable LoRA
adapters on the E5 query encoder and a bilevel value-gap penalty.

Upstream target:

```text
https://github.com/TIGER-AI-Lab/verl-tool
```

This guide assumes the repo keeps the same broad architecture described in its
README: `verl` as the RL backend, a unified tool API, multi-turn tool
environments, async/sync rollout support, and Search-R1-style training recipes.

## 1. Goal

Train two components:

```text
theta = LLM policy parameters
eta   = LoRA/adaptor parameters on the E5 query encoder
```

The base E5 model, E5 document encoder, document embeddings, and FAISS index are
frozen. Only the query-side LoRA parameters are optimized. The LLM learns to
reason and answer using evidence retrieved or scored by the query-side adapters.

The key idea is:

1. The lower-level RAG objective trains query-side LoRA parameters `eta` to
   produce query embeddings that assign high probability to passages that
   maximize answer likelihood under the current or snapshot LLM.
2. The upper-level RL objective trains `theta` with GRPO-like tool-use RL.
3. A function-value-gap penalty couples the two objectives so the outer update
   accounts for how far the current query adapter is from the RAG-optimal query
   adapter.

## 2. Critical Implementation Principle

### 2.1 Exact Meaning Of `eta`

Throughout this implementation guide:

```text
eta = trainable LoRA/adaptor parameters inserted into the E5 query encoder
```

The following are frozen:

```text
base E5 query encoder weights
base E5 document encoder weights
precomputed document embeddings
FAISS index
```

For a retrieval state `h`, the query embedding is:

```math
q_\eta(h)
=
\operatorname{Normalize}
\left(
E5_{\mathrm{query}}
\left(
\texttt{"query: "} + h;
\phi_0,\eta
\right)
\right),
```

where:

```text
phi_0 = frozen base E5 parameters
eta   = trainable query-side LoRA/adaptor parameters
```

For each document:

```math
v_d
=
\operatorname{Normalize}
\left(
E5_{\mathrm{doc}}
\left(
\texttt{"passage: "} + d;
\phi_0
\right)
\right).
```

The document vectors `v_d` are precomputed and stored in FAISS. They are not
updated during training.

The retrieval score is:

```math
s_\eta(h,d)
=
q_\eta(h)^\top v_d.
```

The alternating method keeps two copies of the query-side LoRA parameters:

```text
eta_rag      = RAG-only E5-query LoRA adapter
eta_penalty  = penalized E5-query LoRA adapter deployed for rollout
```

Rollout retrieval uses Option B:

```text
The retrieval server/tool uses eta_penalty to encode the query state h.
The resulting query vector q_eta_penalty(h) is sent to FAISS.
FAISS returns the top-M fixed document vectors/doc ids.
The selected document and old log-prob under eta_penalty are logged.
```

The top-M operation is still non-differentiable. Gradients for `eta_rag` and
`eta_penalty` are computed later by surrogate losses over the logged candidate
set.

Do not interpret `eta` as:

```text
the whole E5 model
the document encoder
the FAISS index
all retrieval infrastructure
```

Those are fixed in the first implementation.

Do not try to backpropagate through rollout.

In `verl-tool`, the following are effectively non-differentiable:

```text
LLM rollout sampling
tool-server calls
FAISS/BM25 retrieval
HTTP JSON boundaries
reward computation
GRPO advantage computation
top-k candidate selection
```

Therefore, the implementation must use this pattern:

```text
1. Run rollout and log all retrieval events.
2. Build differentiable surrogate batches from logged events.
3. Recompute LLM log-likelihoods and retriever log-probabilities.
4. Backpropagate surrogate losses in the correct workers.
```

This is the most important engineering constraint.

## 3. General Bilevel Formulation

The generic bilevel optimization problem has an upper-level variable and a
lower-level variable:

```text
x = upper-level variable
z = lower-level variable
```

The standard form is:

```math
\min_{x,z}
\quad
F(x,z)
\qquad
\mathrm{s.t.}
\qquad
z \in \arg\min_{u} G(x,u).
```

Equivalently, define the lower-level solution set:

```math
\mathcal{S}(x)
=
\arg\min_u G(x,u).
```

Then the bilevel problem is:

```math
\min_{x,z}
\quad
F(x,z)
\qquad
\mathrm{s.t.}
\qquad
z \in \mathcal{S}(x).
```

For this project:

```text
x     maps to theta, the LLM policy
z     maps to eta, the E5 query-encoder LoRA parameters
F     maps to the negative RL objective
G     maps to the RAG likelihood objective
```

So the abstract variables become:

```math
x \equiv \theta,
\qquad
z \equiv \eta_{\mathrm{LoRA\text{-}query}},
\qquad
F(\theta,\eta) = -J_{\mathrm{GRPO}}(\theta,\eta),
\qquad
G(\theta,\eta) = \mathcal{L}_{\mathrm{RAG}}(\theta,\eta).
```

The exact constrained formulation is:

```math
\min_{\theta,\eta}
\quad
-J_{\mathrm{GRPO}}(\theta,\eta)
\qquad
\mathrm{s.t.}
\qquad
\eta
\in
\arg\min_{\eta'}
\mathcal{L}_{\mathrm{RAG}}(\theta,\eta').
```

Equivalently, in maximization form:

```math
\max_{\theta,\eta}
\quad
J_{\mathrm{GRPO}}(\theta,\eta)
\qquad
\mathrm{s.t.}
\qquad
\eta
\in
\arg\min_{\eta'}
\mathcal{L}_{\mathrm{RAG}}(\theta,\eta').
```

### 3.1 Value-Function Reformulation

Define the lower-level optimal value function:

```math
G^\star(x)
=
\min_u G(x,u).
```

In this project:

```math
\mathcal{L}_{\mathrm{RAG}}^\star(\theta)
=
\min_{\eta'}
\mathcal{L}_{\mathrm{RAG}}(\theta,\eta').
```

The condition

```math
\eta \in \arg\min_{\eta'} \mathcal{L}_{\mathrm{RAG}}(\theta,\eta')
```

is equivalent to the value-gap condition:

```math
\mathcal{L}_{\mathrm{RAG}}(\theta,\eta)
-
\mathcal{L}_{\mathrm{RAG}}^\star(\theta)
=
0.
```

Because the current retriever cannot do better than the optimal retriever:

```math
\mathcal{L}_{\mathrm{RAG}}(\theta,\eta)
\ge
\mathcal{L}_{\mathrm{RAG}}^\star(\theta).
```

Thus the bilevel constraint can be enforced with a function-value-gap penalty:

```math
\Phi_\lambda(\theta,\eta)
=
-J_{\mathrm{GRPO}}(\theta,\eta)
+
\lambda
\left[
\mathcal{L}_{\mathrm{RAG}}(\theta,\eta)
-
\mathcal{L}_{\mathrm{RAG}}^\star(\theta)
\right].
```

The equivalent maximization objective is:

```math
\mathcal{J}_\lambda(\theta,\eta)
=
J_{\mathrm{GRPO}}(\theta,\eta)
-
\lambda
\left[
\mathcal{L}_{\mathrm{RAG}}(\theta,\eta)
-
\mathcal{L}_{\mathrm{RAG}}^\star(\theta)
\right].
```

### 3.2 Danskin Gradient For The Value Term

If the lower-level solution is unique, or if a valid subgradient is selected
from the solution set, Danskin's theorem gives:

```math
\nabla_\theta
\mathcal{L}_{\mathrm{RAG}}^\star(\theta)
=
\nabla_\theta
\mathcal{L}_{\mathrm{RAG}}(\theta,\eta^\star(\theta)).
```

where:

```math
\eta^\star(\theta)
\in
\arg\min_{\eta'}
\mathcal{L}_{\mathrm{RAG}}(\theta,\eta').
```

Therefore, the penalized minimization gradients are:

```math
\nabla_\theta \Phi_\lambda(\theta,\eta)
=
-
\nabla_\theta J_{\mathrm{GRPO}}(\theta,\eta)
+
\lambda
\left[
\nabla_\theta \mathcal{L}_{\mathrm{RAG}}(\theta,\eta)
-
\nabla_\theta
\mathcal{L}_{\mathrm{RAG}}(\theta,\eta^\star)
\right],
```

and:

```math
\nabla_\eta \Phi_\lambda(\theta,\eta)
=
-
\nabla_\eta J_{\mathrm{GRPO}}(\theta,\eta)
+
\lambda
\nabla_\eta
\mathcal{L}_{\mathrm{RAG}}(\theta,\eta).
```

The optimal-value term contributes a gradient to `theta`, but not to the current
outer `eta`, because:

```math
\mathcal{L}_{\mathrm{RAG}}^\star(\theta)
```

is a function of `theta`, not a function of the current non-optimal `eta`.

### 3.3 Practical Approximation

In code, do not solve the lower-level problems exactly. Instead, approximate:

```math
\eta_{\mathrm{RAG}}(\theta)
\approx
\operatorname{InnerSolve}_K(\theta,\eta),
```

where `InnerSolve_K` means `K` gradient steps on the RAG objective. The
alternating method will also maintain a second retriever variable,
`eta_penalty`, optimized by the penalized retriever objective.

The approximate `eta_rag` should be treated as detached for the actor update:

```text
differentiate L_RAG(theta, eta_rag) with respect to theta
do not differentiate through the K inner optimization steps
do not deploy eta_rag as the tool policy
```

This is the implementation pattern used in the rest of this document.

### 3.4 Alternating Strategy With Two Retriever Variables

Use the alternating strategy as the default implementation. The method keeps two
explicit E5 query-LoRA variables with different meanings:

```text
eta_rag      = RAG-only E5 query-LoRA solution
eta_penalty  = penalized E5 query-LoRA solution used for tool-use rollout
```

The RAG-only query adapter estimates the lower-level value:

```math
\eta_{\mathrm{RAG}}^k
\approx
\arg\min_{\eta'}
\mathcal{L}_{\mathrm{RAG}}(\theta_k,\eta').
```

The penalized query adapter solves the retriever-side penalty problem:

```math
\eta_{\mathrm{pen}}^k
\approx
\arg\min_{\eta}
\left[
-J_{\mathrm{GRPO}}^\eta(\theta_k,\eta)
+
\lambda
\left(
\mathcal{L}_{\mathrm{RAG}}(\theta_k,\eta)
-
\mathcal{L}_{\mathrm{RAG}}(\theta_k,\eta_{\mathrm{RAG}}^k)
\right)
\right].
```

Since the second term

```math
\mathcal{L}_{\mathrm{RAG}}(\theta_k,\eta_{\mathrm{RAG}}^k)
```

does not depend on the current query-adapter variable, the practical retriever
solve is:

```math
\eta_{\mathrm{pen}}^k
\approx
\arg\min_{\eta}
\left[
-J_{\mathrm{GRPO}}^\eta(\theta_k,\eta)
+
\lambda
\mathcal{L}_{\mathrm{RAG}}(\theta_k,\eta)
\right].
```

Then update the upper variable `theta` with the value-gap proxy:

```math
\mathcal{L}_\theta^k
=
\mathcal{L}_{\mathrm{GRPO}}^\theta(\theta;\eta_{\mathrm{pen}}^k)
+
\lambda
\left[
\mathcal{L}_{\mathrm{RAG}}(\theta,\eta_{\mathrm{pen}}^k)
-
\mathcal{L}_{\mathrm{RAG}}(\theta,\eta_{\mathrm{RAG}}^k)
\right].
```

In code, both query-adapter variables should be detached inside the actor update.
Only `theta` receives gradients from this loss.

### 3.5 Why Alternating Is The Default Here

The alternating strategy is preferred for this project because it separates two
different scientific roles:

```text
eta_rag answers: what query encoder would optimize pure RAG likelihood?
eta_penalty answers: what query encoder balances RL reward and RAG likelihood?
```

That separation is important for studying tool-use conflict. If both roles are
collapsed into one online `eta`, then the method cannot cleanly measure the gap
between RAG-favorable evidence and RL-favorable tool use.

The resulting interpretation is cleaner:

```text
eta_rag is the lower-level query-adapter reference.
eta_penalty is the deployed query adapter/tool policy.
theta is trained against the gap between them.
```

Implementation still uses first-order surrogate losses. Rollouts, FAISS
retrieval, tool calls, and reward computation remain non-differentiable.

### 3.6 Exact Alternating Update To Implement

For each training iteration, implement:

```text
1. Roll out with current theta and deployed eta_penalty.
2. Compute rewards and GRPO advantages.
3. Build RagEventBatch from logged retrieval events.
4. Recompute detached LLM likelihoods over all candidate documents.
5. Solve/update eta_rag with RAG loss only.
6. Solve/update eta_penalty with retriever RL loss + RAG loss.
7. Update theta using GRPO loss + value gap between eta_penalty and eta_rag.
8. Deploy eta_penalty for the next rollout.
```

The retriever-side objectives are:

```math
\mathcal{L}_{\eta_{\mathrm{RAG}}}
=
\mathcal{L}_{\mathrm{RAG}}(\operatorname{sg}(\theta),\eta_{\mathrm{RAG}}),
```

and:

```math
\mathcal{L}_{\eta_{\mathrm{pen}}}
=
\alpha_{\mathrm{RL}}
\mathcal{L}_{\mathrm{GRPO}}^\eta(\eta_{\mathrm{pen}})
+
\alpha_{\mathrm{RAG}}
\mathcal{L}_{\mathrm{RAG}}(\operatorname{sg}(\theta),\eta_{\mathrm{pen}}).
```

The actor-side objective is:

```math
\mathcal{L}_{\theta}
=
\mathcal{L}_{\mathrm{GRPO}}^\theta
+
\lambda_\theta
\left[
\mathcal{L}_{\mathrm{RAG}}(\theta,\operatorname{sg}(\eta_{\mathrm{pen}}))
-
\mathcal{L}_{\mathrm{RAG}}(\theta,\operatorname{sg}(\eta_{\mathrm{RAG}}))
\right].
```

Recommended pseudocode:

```python
# ------------------------------------------------------------
# 1. Rollout and reward/advantage computation
# ------------------------------------------------------------
batch = rollout_with_current_theta_and_eta_penalty(prompts)
batch = compute_rewards_and_grpo_advantages(batch)

rag_batch = RagEventBatch.from_dataproto(batch)

if rag_batch.num_events == 0:
    update_theta_with_grpo_only(batch)
    return

# ------------------------------------------------------------
# 2. Detached LLM likelihoods for retriever-side solves
# ------------------------------------------------------------
with torch.no_grad():
    llm_loglik_detached = actor_worker.compute_rag_loglik(
        rag_batch,
        theta_snapshot="current_or_ema",
    )  # [num_events, M]

# ------------------------------------------------------------
# 3. RAG-only lower solve: eta_rag
# ------------------------------------------------------------
eta_rag = copy_e5_query_lora_adapter(eta_penalty)

for _ in range(K_rag):
    logq_rag = eta_rag.log_probs(rag_batch)
    rag_only_loss = -torch.logsumexp(
        logq_rag + llm_loglik_detached,
        dim=-1,
    ).mean()

    eta_rag_optimizer.zero_grad()
    rag_only_loss.backward()
    clip_grad_norm_(eta_rag.parameters(), eta_max_grad_norm)
    eta_rag_optimizer.step()

for p in eta_rag.parameters():
    p.requires_grad_(False)

# ------------------------------------------------------------
# 4. Penalized retriever solve: eta_penalty
# ------------------------------------------------------------
for _ in range(K_penalty):
    logq_pen = eta_penalty.log_probs(rag_batch)
    selected_logq_pen = gather(logq_pen, rag_batch.selected_indices)

    ratio_eta = torch.exp(
        selected_logq_pen - rag_batch.old_retriever_logprob
    )

    eta_adv = rag_batch.retrieval_advantage.detach()
    eta_pg_1 = ratio_eta * eta_adv
    eta_pg_2 = torch.clamp(ratio_eta, 1 - eps_eta, 1 + eps_eta) * eta_adv
    eta_rl_loss = -torch.minimum(eta_pg_1, eta_pg_2).mean()

    eta_rag_loss = -torch.logsumexp(
        logq_pen + llm_loglik_detached,
        dim=-1,
    ).mean()

    eta_penalty_loss = (
        eta_rl_coef * eta_rl_loss
        + eta_rag_coef * eta_rag_loss
    )

    eta_penalty_optimizer.zero_grad()
    eta_penalty_loss.backward()
    clip_grad_norm_(eta_penalty.parameters(), eta_max_grad_norm)
    eta_penalty_optimizer.step()

sync_eta_penalty_to_retrieval_server(eta_penalty)

# ------------------------------------------------------------
# 5. Build detached retriever tensors for actor-side value gap
# ------------------------------------------------------------
with torch.no_grad():
    rag_logq_penalty = eta_penalty.log_probs(rag_batch)
    rag_logq_rag = eta_rag.log_probs(rag_batch)

batch.non_tensor_batch["rag_event_batch"] = rag_batch.to_serializable()
batch.batch["rag_logq_penalty"] = rag_logq_penalty
batch.batch["rag_logq_rag"] = rag_logq_rag

# ------------------------------------------------------------
# 6. Theta update inside actor worker
# ------------------------------------------------------------
actor_output = actor_worker.update_actor(batch)
```

Inside the actor worker:

```python
pg_loss = existing_grpo_actor_loss(...)

if bilevel_rag_enabled and "rag_logq_penalty" in data:
    llm_loglik = compute_rag_loglik_theta_current_model(
        rag_input_ids=data["rag_input_ids"],
        rag_attention_mask=data["rag_attention_mask"],
        rag_answer_label_mask=data["rag_answer_label_mask"],
    )  # [num_events, M]

    rag_loss_penalty_theta = -torch.logsumexp(
        data["rag_logq_penalty"].detach() + llm_loglik,
        dim=-1,
    ).mean()

    rag_loss_rag_theta = -torch.logsumexp(
        data["rag_logq_rag"].detach() + llm_loglik,
        dim=-1,
    ).mean()

    theta_value_gap = rag_loss_penalty_theta - rag_loss_rag_theta
    actor_loss = pg_loss + theta_rag_coef * lambda_gap * theta_value_gap
else:
    actor_loss = pg_loss

actor_loss.backward()
```

Important stop-gradient rules:

```text
For eta_rag and eta_penalty updates:
  detach llm_loglik_theta.
  old_retriever_logprob is rollout data and must be detached.
  retrieval_advantage is rollout data and must be detached.

For theta update:
  detach rag_logq_penalty.
  detach rag_logq_rag.
  do not backprop through eta_rag or eta_penalty inside the actor worker.

For eta_rag:
  do not deploy eta_rag for rollout.
  use eta_rag only as the RAG-only lower-level reference.

For eta_penalty:
  deploy eta_penalty for the next rollout.
```

The first debug target is:

```text
K_rag > 0 should reduce RAG-only loss for eta_rag.
K_penalty > 0 should reduce eta_rl_coef * eta_rl_loss + eta_rag_coef * eta_rag_loss.
theta_rag_coef > 0 should change theta gradients relative to pure GRPO.
eta_penalty, not eta_rag, should be used by the next rollout.
```

## 4. Method-Specific Mathematical Objective

For a retrieval state `h_t`, build a candidate set by using the deployed
`eta_penalty` query adapter to produce the FAISS query vector:

```text
C_M(h_t) = FaissTopM(q_eta_penalty(h_t))
```

The FAISS index itself contains frozen document vectors:

```math
v_{d_i}
=
E5_{\mathrm{doc}}(\texttt{"passage: "} + d_i;\phi_0).
```

Only the query vector changes with `eta_penalty`; the document vectors and index
do not change.

Examples of `h_t`:

```text
question
current reasoning trace
previous tool observations
current search query
turn index
```

The trainable query-side LoRA adapter produces:

```math
q_\eta(h_t)
=
E5_{\mathrm{query}}(\texttt{"query: "} + h_t;\phi_0,\eta).
```

The score for a candidate document is:

```math
s_\eta(h_t, d_i)
=
\operatorname{Normalize}(q_\eta(h_t))^\top
\operatorname{Normalize}(v_{d_i}).
```

Then define:

```math
q_i
=
\pi_\eta(d_i \mid h_t)
=
\frac{\exp(s_\eta(h_t,d_i))}
{\sum_{d_j \in C_M(h_t)} \exp(s_\eta(h_t,d_j))}.
```

The RAG likelihood objective is:

```math
\mathcal{L}_{\mathrm{RAG}}(\theta,\eta)
=
-
\mathbb{E}_{(h,y)}
\log
\sum_{d_i \in C_M(h)}
\pi_\eta(d_i \mid h)
p_\theta(y \mid h,d_i).
```

Use the log-space implementation:

```math
\mathcal{L}_{\mathrm{RAG}}(\theta,\eta)
=
-
\mathbb{E}_{(h,y)}
\operatorname{logsumexp}_i
\left[
\log q_i
+
\log p_\theta(y \mid h,d_i)
\right].
```

The lower-level problem is:

```math
\eta^\star(\theta)
\in
\arg\min_{\eta'}
\mathcal{L}_{\mathrm{RAG}}(\theta,\eta').
```

The upper-level objective is GRPO-style tool-use RL with a value-gap penalty:

```math
\max_{\theta,\eta}
J_{\mathrm{GRPO}}(\theta,\eta)
-
\lambda
\left[
\mathcal{L}_{\mathrm{RAG}}(\theta,\eta)
-
\mathcal{L}_{\mathrm{RAG}}(\theta,\eta^\star(\theta))
\right].
```

Equivalently, in minimization form:

```math
\min_{\theta,\eta}
\mathcal{L}_{\mathrm{GRPO}}^\theta
+
\mathcal{L}_{\mathrm{GRPO}}^\eta
+
\lambda
\left[
\mathcal{L}_{\mathrm{RAG}}(\theta,\eta)
-
\mathcal{L}_{\mathrm{RAG}}(\theta,\eta^\star)
\right].
```

In the alternating implementation, read this as:

```text
eta in the penalized term       -> eta_penalty
eta^star / lower-level optimum -> eta_rag
```

## 5. Gradients To Implement

The alternating method implements three gradient targets.

First, the RAG-only retriever variable:

```math
\nabla_{\eta_{\mathrm{RAG}}}
\mathcal{L}_{\mathrm{RAG}}(\operatorname{sg}(\theta),\eta_{\mathrm{RAG}}).
```

Second, the penalized retriever variable:

```math
\nabla_{\eta_{\mathrm{pen}}}
\left[
-J_{\mathrm{GRPO}}^\eta(\operatorname{sg}(\theta),\eta_{\mathrm{pen}})
+
\lambda
\mathcal{L}_{\mathrm{RAG}}(\operatorname{sg}(\theta),\eta_{\mathrm{pen}})
\right].
```

Third, the actor variable:

```math
\nabla_\theta
\left[
\mathcal{L}_{\mathrm{GRPO}}^\theta(\theta)
+
\lambda
\left(
\mathcal{L}_{\mathrm{RAG}}(\theta,\operatorname{sg}(\eta_{\mathrm{pen}}))
-
\mathcal{L}_{\mathrm{RAG}}(\theta,\operatorname{sg}(\eta_{\mathrm{RAG}}))
\right)
\right].
```

The term with `eta_rag` is the Danskin/value-function correction:

```math
\nabla_\theta
\mathcal{L}_{\mathrm{RAG}}^\star(\theta)
=
\nabla_\theta
\mathcal{L}_{\mathrm{RAG}}(\theta,\eta_{\mathrm{RAG}}).
```

Do not backpropagate through the optimization path used to obtain `eta_rag` or
`eta_penalty`. They are treated as fixed retriever policies inside the actor
update.

### 5.1 PPO/GRPO-Style RL Gradients

The LLM policy gradient for `theta` uses the standard clipped GRPO/PPO surrogate
over generated action tokens. For trajectory `i` and action token `t`, define:

```math
r_{i,t}^{\theta}
=
\exp
\left(
\log \pi_\theta(a_{i,t}\mid h_{i,t})
-
\log \pi_{\theta_{\mathrm{old}}}(a_{i,t}\mid h_{i,t})
\right).
```

The old log-probability is stored or recomputed from the rollout policy. The
GRPO advantage is:

```math
\hat A_i
=
\frac{
R_i-\operatorname{mean}_{j\in G(x_i)} R_j
}{
\operatorname{std}_{j\in G(x_i)} R_j+\epsilon
},
```

or its token/turn-level variant. With action-token mask `m_{i,t}`, the
maximization objective is:

```math
J_{\mathrm{GRPO}}^\theta
=
\frac{1}{\sum_{i,t} m_{i,t}}
\sum_{i,t}
m_{i,t}
\min
\left[
r_{i,t}^{\theta}\hat A_{i,t},
\operatorname{clip}
\left(
r_{i,t}^{\theta},
1-\epsilon_\theta,
1+\epsilon_\theta
\right)
\hat A_{i,t}
\right].
```

The actor worker minimizes:

```math
\mathcal{L}_{\mathrm{GRPO}}^\theta
=
-J_{\mathrm{GRPO}}^\theta.
```

Thus the RL part of the actor gradient is:

```math
\nabla_\theta
\mathcal{L}_{\mathrm{GRPO}}^\theta
=
-
\nabla_\theta
J_{\mathrm{GRPO}}^\theta.
```

For the query-LoRA retriever variable `eta_penalty`, the RL gradient is defined
over retrieval events rather than LLM tokens. For retrieval event `e`, with
selected document `d_e`, define:

```math
r_e^\eta
=
\exp
\left(
\log \pi_{\eta_{\mathrm{pen}}}(d_e\mid h_e)
-
\log \pi_{\eta_{\mathrm{old}}}(d_e\mid h_e)
\right).
```

Here:

```text
log pi_eta_old(d_e | h_e)
```

is logged during rollout. The retrieval advantage can reuse the trajectory-level
GRPO advantage:

```math
\hat A_e^{\mathrm{ret}}
=
\hat A_i
\qquad
\text{for retrieval event } e \text{ in trajectory } i.
```

The clipped retriever objective is:

```math
J_{\mathrm{GRPO}}^\eta
=
\frac{1}{|\mathcal{E}|}
\sum_{e\in\mathcal{E}}
\min
\left[
r_e^\eta \hat A_e^{\mathrm{ret}},
\operatorname{clip}
\left(
r_e^\eta,
1-\epsilon_\eta,
1+\epsilon_\eta
\right)
\hat A_e^{\mathrm{ret}}
\right],
```

where `E` is the set of retrieval events in the rollout batch. The retriever
worker minimizes:

```math
\mathcal{L}_{\mathrm{GRPO}}^\eta
=
-J_{\mathrm{GRPO}}^\eta.
```

Therefore:

```math
\nabla_{\eta_{\mathrm{pen}}}
\mathcal{L}_{\mathrm{GRPO}}^\eta
=
-
\nabla_{\eta_{\mathrm{pen}}}
J_{\mathrm{GRPO}}^\eta.
```

The RAG-only variable `eta_rag` has no RL gradient. It is updated only by:

```math
\nabla_{\eta_{\mathrm{RAG}}}
\mathcal{L}_{\mathrm{RAG}}(\operatorname{sg}(\theta),\eta_{\mathrm{RAG}}).
```

## 6. Partial Losses To Code

Implement three separate losses.

### 6.1 RAG-Only Retriever Loss

This loss updates `eta_rag` only:

```math
\mathcal{L}_{\eta_{\mathrm{RAG}}}
=
\mathcal{L}_{\mathrm{RAG}}(\operatorname{sg}(\theta),\eta_{\mathrm{RAG}}).
```

Pseudocode:

```python
logq_rag = eta_rag.log_probs(rag_batch)

eta_rag_loss = -torch.logsumexp(
    logq_rag + llm_loglik_theta.detach(),
    dim=-1,
).mean()

eta_rag_optimizer.zero_grad()
eta_rag_loss.backward()
eta_rag_optimizer.step()
```

### 6.2 Penalized Retriever Loss

This loss updates `eta_penalty` only:

```math
\mathcal{L}_{\eta_{\mathrm{pen}}}
=
\alpha_{\mathrm{RL}}
\mathcal{L}_{\mathrm{GRPO}}^\eta(\eta_{\mathrm{pen}})
+
\alpha_{\mathrm{RAG}}
\mathcal{L}_{\mathrm{RAG}}(\operatorname{sg}(\theta),\eta_{\mathrm{pen}}).
```

The retriever RL part uses logged selected documents from rollout:

```math
\mathcal{L}_{\mathrm{GRPO}}^\eta
=
-
\mathbb{E}
\left[
\min
\left(
r^\eta A,
\operatorname{clip}(r^\eta,1-\epsilon,1+\epsilon) A
\right)
\right],
```

where:

```math
r^\eta
=
\frac{\pi_{\eta_{\mathrm{pen}}}(d_{\mathrm{selected}} \mid h)}
{\pi_{\eta_{\mathrm{old}}}(d_{\mathrm{selected}} \mid h)}.
```

Pseudocode:

```python
logq_pen = eta_penalty.log_probs(rag_batch)
selected_logq = gather_selected_logprob(logq_pen, selected_indices)

ratio_eta = torch.exp(selected_logq - old_retriever_logprob)

eta_rl_loss = -torch.minimum(
    ratio_eta * retrieval_advantage,
    torch.clamp(ratio_eta, 1 - eps, 1 + eps) * retrieval_advantage,
).mean()

eta_rag_loss = -torch.logsumexp(
    logq_pen + llm_loglik_theta.detach(),
    dim=-1,
).mean()

eta_penalty_loss = eta_rl_coef * eta_rl_loss + eta_rag_coef * eta_rag_loss
eta_penalty_optimizer.zero_grad()
eta_penalty_loss.backward()
eta_penalty_optimizer.step()
```

### 6.3 LLM Actor Loss

This loss updates `theta` only:

```math
\mathcal{L}_\theta
=
\mathcal{L}_{\mathrm{GRPO}}^\theta
+
\lambda
\left[
\mathcal{L}_{\mathrm{RAG}}(\theta,\operatorname{sg}(\eta_{\mathrm{pen}}))
-
\mathcal{L}_{\mathrm{RAG}}(\theta,\operatorname{sg}(\eta_{\mathrm{RAG}}))
\right].
```

The actor worker receives fixed retriever log-probabilities:

```text
rag_logq_penalty = log pi_eta_penalty(d_i | h)
rag_logq_rag     = log pi_eta_rag(d_i | h)
```

Then it recomputes:

```text
log p_theta(y | h, d_i)
```

with teacher forcing.

Pseudocode:

```python
pg_loss = existing_grpo_actor_loss(...)

llm_loglik = compute_answer_loglik_theta(
    input_ids=rag_input_ids,
    attention_mask=rag_attention_mask,
    label_mask=rag_answer_label_mask,
).view(num_events, M)

rag_loss_penalty = -torch.logsumexp(
    rag_logq_penalty.detach() + llm_loglik,
    dim=-1,
).mean()

rag_loss_rag = -torch.logsumexp(
    rag_logq_rag.detach() + llm_loglik,
    dim=-1,
).mean()

theta_loss = pg_loss + lambda_gap * (rag_loss_penalty - rag_loss_rag)
theta_loss.backward()
```

## 7. RAG Gradient Details

For one retrieval event, define:

```math
q_i = \pi_\eta(d_i \mid h),
\qquad
\ell_i = p_\theta(y \mid h,d_i),
\qquad
Z = \sum_i q_i \ell_i.
```

Then:

```math
\mathcal{L}_{\mathrm{RAG}} = -\log Z.
```

The LLM gradient is:

```math
\nabla_\theta \mathcal{L}_{\mathrm{RAG}}
=
-
\sum_i
w_i
\nabla_\theta
\log p_\theta(y \mid h,d_i),
```

where:

```math
w_i
=
\frac{q_i \ell_i}{\sum_j q_j \ell_j}.
```

The retriever gradient is:

```math
\nabla_\eta \mathcal{L}_{\mathrm{RAG}}
=
\sum_i
(q_i-w_i)
\nabla_\eta s_\eta(h,d_i).
```

Interpretation:

```text
q_i = current retriever belief
w_i = posterior utility of document under answer likelihood
```

So the RAG objective pushes the retriever distribution toward documents that
actually help generation.

## 8. Required Rollout Metadata

Extend the search tool so each search event stores enough metadata to later
recompute differentiable losses.

Each retrieval event should contain:

```python
{
    "retrieval_state_text": str,       # h_t as text
    "query": str,
    "turn_index": int,
    "candidate_doc_ids": list[str],
    "candidate_texts": list[str],
    "candidate_titles": list[str],
    "candidate_base_scores": list[float],
    "selected_indices": list[int],
    "selected_doc_ids": list[str],
    "old_retriever_logprob": float,
    "old_retriever_scores": list[float],
    "eta_penalty_version": str,
    "query_lora_checkpoint": str | None,
    "observation_text": str,
}
```

If multiple documents are selected per search, store either:

```text
sum log-prob of selected docs
```

or store one event per selected document. The MVP should select one passage per
event because the RL estimator is cleaner.

The manager should preserve this metadata in `tool_interact_info`.

## 9. Modules To Add

Add a trainable E5 query-LoRA package:

```text
verl_tool/retrievers/
  __init__.py
  e5_query_lora_policy.py
  rag_event_batch.py
  alternating_retriever_solvers.py
```

### 9.1 `E5QueryLoRAPolicy`

Required methods:

```python
class E5QueryLoRAPolicy(nn.Module):
    def score(self, retrieval_states, candidate_doc_ids, candidate_texts):
        """Return q_eta(h)^T v_d for fixed document vectors, shape [num_events, M]."""

    def log_probs(self, retrieval_states, candidate_doc_ids, candidate_texts):
        """Return log softmax over candidates."""

    def select(self, retrieval_states, candidates, mode="sample"):
        """Used during rollout after FAISS top-M. Return selected docs and old log-probs."""

    def encode_query_for_faiss(self, retrieval_states):
        """Used during rollout by eta_penalty to produce q_eta_penalty(h)."""

    def compute_eta_rl_loss(self, rag_event_batch, advantages):
        """Retriever PPO/GRPO-style selected-document loss."""

    def compute_rag_loss(self, rag_event_batch, llm_loglik):
        """RAG marginal likelihood over fixed candidate set."""
```

Implementation details:

```text
Load frozen E5 query encoder weights phi_0.
Insert trainable LoRA/adaptor modules into the query encoder only.
Do not insert trainable LoRA into the document encoder.
Load candidate document vectors from the fixed FAISS/document-embedding store.
During rollout, eta_penalty.encode_query_for_faiss(h) produces the actual FAISS query vector.
During training, eta_rag and eta_penalty recompute log_probs over logged FAISS candidates.
```

The score is:

```math
s_\eta(h,d)
=
\operatorname{Normalize}
\left(
E5_{\mathrm{query}}(\texttt{"query: "}+h;\phi_0,\eta)
\right)^\top
v_d.
```

where:

```math
v_d
=
\operatorname{Normalize}
\left(
E5_{\mathrm{doc}}(\texttt{"passage: "}+d;\phi_0)
\right)
```

and `v_d` is precomputed. The MVP should not train document embeddings.

Optional later ablations:

```text
full query encoder fine-tuning
LoRA on both query and document encoder with periodic index refresh
LLM hidden-state reranker on top of fixed E5 candidates
```

### 9.2 `RagEventBatch`

This class should convert `tool_interact_info` into tensors:

```python
class RagEventBatch:
    retrieval_state_texts: list[str]
    candidate_doc_ids: list[list[str]]
    candidate_texts: list[list[str]]
    selected_indices: torch.LongTensor
    old_retriever_logprob: torch.Tensor
    retrieval_advantage: torch.Tensor
    answer_texts: list[str]
    prompt_ids: torch.Tensor | None
```

It should also build flattened LLM inputs:

```text
[event 0, doc 0]
[event 0, doc 1]
...
[event B-1, doc M-1]
```

for computing:

```math
\log p_\theta(y \mid h,d_i).
```

### 9.3 `AlternatingRetrieverSolvers`

This module creates and updates the two retriever variables:

```python
eta_rag = deepcopy(eta_penalty)

for _ in range(K_rag):
    logq_rag = eta_rag.log_probs(...)
    rag_only_loss = -torch.logsumexp(
        logq_rag + llm_loglik_theta.detach(),
        dim=-1,
    ).mean()
    eta_rag_optimizer.zero_grad()
    rag_only_loss.backward()
    eta_rag_optimizer.step()

for _ in range(K_penalty):
    logq_pen = eta_penalty.log_probs(...)
    eta_penalty_loss = compute_eta_rl_loss(...) + lambda_gap * compute_rag_loss(...)
    eta_penalty_optimizer.zero_grad()
    eta_penalty_loss.backward()
    eta_penalty_optimizer.step()
```

Important:

```text
eta_rag is the RAG-only reference.
eta_penalty is the deployed retriever/tool policy.
Do not deploy eta_rag.
Do not backprop through either solver path inside the actor update.
```

## 10. Files To Modify In `verl-tool`

Exact paths may differ by repo version, but the coding agent should look for
these components.

### 10.1 Search tool

Likely file:

```text
verl_tool/servers/tools/search_retrieval.py
```

Modify it so the observation can be either a string or a dictionary:

```python
{
    "obs": "\n\n<information>...</information>\n\n",
    "retrieval_events": [...],
}
```

The current manager already supports dictionary observations with `"obs"` and
extra keys. Preserve that pattern.

### 10.2 Retrieval server

Likely file:

```text
verl_tool/servers/tools/utils/retrieval_server.py
```

Modify this so query encoding can use the deployed `eta_penalty` E5 query-LoRA
adapter.

The server should:

```text
load frozen base E5 phi_0
load eta_penalty query-LoRA adapter
encode h_t with E5_query(phi_0, eta_penalty)
search the fixed FAISS document index
return top-M candidates, scores, doc ids, and old log-probs
```

Do not attempt to backprop through this server. The top-M FAISS search is
non-differentiable. It should log enough metadata so the trainer can recompute
surrogate gradients over the returned candidate set.

### 10.3 Agent loop / manager

Likely file:

```text
verl_tool/llm_agent/manager.py
```

Ensure `tool_interact_info` stores:

```text
retrieval_events
action text
observation text
turn index
trajectory id
```

The output `DataProto.non_tensor_batch` must keep this metadata until reward and
actor update.

### 10.4 PPO / GRPO trainer

Likely file:

```text
verl_tool/trainer/ppo/ray_trainer.py
```

After rollout and reward/advantage computation:

1. Build `RagEventBatch`.
2. Compute retrieval-event advantages.
3. Compute or request LLM candidate log-likelihoods.
4. Solve/update approximate `eta_rag` using RAG loss only.
5. Solve/update `eta_penalty` using retriever RL loss plus RAG loss.
6. Attach `rag_logq_penalty`, `rag_logq_rag`, and RAG LLM input tensors to the
   actor update batch.

### 10.5 Actor worker

Likely file:

```text
verl/workers/actor/dp_actor.py
```

or the corresponding FSDP actor worker.

Add the actor-side RAG value-gap loss next to the existing GRPO actor loss.

The actor update should stay responsible for all gradients into `theta`.

## 11. Training Loop

Recommended order per update step:

```text
1. Sample prompts.

2. Run rollout with current theta and deployed eta_penalty.
   Store retrieval events and old retriever log-probs.

3. Compute task reward and GRPO advantages.

4. Build RagEventBatch from logged retrieval events.

5. Recompute LLM answer log-likelihoods:
      llm_loglik_theta[event, candidate]

6. Build eta_rag:
      freeze theta or use theta_bar
      run K_rag RAG-only updates on eta_rag

7. Update eta_penalty:
      eta_penalty_loss = eta_rl_coef * eta_rl_loss
                         + eta_rag_coef * rag_loss_eta_penalty

8. Compute detached retriever log-probs:
      logq_eta_penalty
      logq_eta_rag

9. Update theta:
      theta_loss = existing_grpo_loss
                   + lambda_gap * (rag_loss_eta_penalty - rag_loss_eta_rag)

10. Sync the updated eta_penalty adapter to the retrieval server.

11. Deploy eta_penalty for the next rollout.

12. Log diagnostics and checkpoint theta, eta_penalty, and optionally eta_rag.
```

## 12. Retrieval Advantages

Use the same sequence-level reward/advantage assigned to the whole trajectory,
then map it to retrieval events.

For each trajectory `i` with GRPO group advantage:

```math
\hat A_i
=
\frac{R_i-\operatorname{mean}_{j \in G(x)} R_j}
{\operatorname{std}_{j \in G(x)} R_j+\epsilon}.
```

Assign:

```math
A_{i,t}^{\mathrm{ret}} = \hat A_i
```

for each retrieval event `t` in the trajectory.

Optional later improvement:

```math
A_{i,t}^{\mathrm{ret}} = \gamma^{T-t}\hat A_i
```

or use a turn-level credit assignment method if available.

## 13. LLM Candidate Log-Likelihood

For every retrieval event and every candidate document, construct:

```text
input = prompt/state h_t + candidate evidence d_i + answer y
```

Compute teacher-forced token log-probabilities only over answer tokens:

```math
\log p_\theta(y \mid h_t,d_i)
=
\sum_{\tau \in \mathrm{answer\ tokens}}
\log \pi_\theta(y_\tau \mid h_t,d_i,y_{<\tau}).
```

Use an answer-token mask:

```python
token_logprobs = gather_logprobs(logits[:, :-1], labels[:, 1:])
answer_loglik = (token_logprobs * answer_label_mask[:, 1:]).sum(dim=-1)
```

Do not include prompt, search query, or information tokens in this likelihood.

## 14. Observation Masking

Keep the existing `response_mask` behavior:

```text
GRPO loss should not train on <information> observation tokens.
```

But the RAG likelihood loss is separate and should use candidate evidence to
score the gold/final answer.

So:

```text
GRPO actor loss: mask observations
RAG likelihood loss: teacher-force answer tokens under candidate evidence
```

## 15. Checkpointing

Save both:

```text
LLM actor checkpoint
E5 query-LoRA eta_penalty checkpoint
```

If the query-LoRA adapters are stored separately, create a checkpoint folder like:

```text
global_step_XXXX/
  actor/
  e5_query_lora_eta_penalty/
  e5_query_lora_eta_rag_optional/
```

The E5 query-LoRA adapters should be loadable independently from the LLM actor.
The actor state dict should not silently absorb them unless the implementation
explicitly hosts the E5 query encoder inside the actor worker.

## 16. Metrics To Log

Required metrics:

```text
rag/loss_current
rag/loss_star
rag/value_gap
rag/llm_loglik_mean
rag/llm_loglik_max
retriever/eta_rl_loss
retriever/rag_loss
retriever/entropy
retriever/selected_logprob
retriever/ratio_mean
retriever/clipfrac
retriever/top1_base_score
retriever/num_events
tool/search_calls_per_traj
tool/valid_search_rate
```

Useful research metrics:

```text
retriever/doc_reward_correlation
retriever/oracle_doc_rank_by_llm_likelihood
retriever/selected_doc_rank_by_llm_likelihood
retriever/q_minus_w_l2
rag/posterior_entropy_w
```

## 17. MVP Scope

Implement this first:

```text
fixed FAISS/E5 document index
eta_penalty E5 query-LoRA used to produce rollout FAISS query vectors
temporary E5 query-LoRA eta_rag RAG-only reference over the same document vectors
one selected passage per search event
separate eta_rag and eta_penalty optimizers
actor-side RAG gap loss using eta_penalty minus eta_rag
Search-R1 QA exact-match reward
GRPO for theta
PPO/GRPO-style selected-document loss for eta_penalty
```

Do not start with:

```text
training document embeddings
rebuilding FAISS online
multi-document subset sampling
multi-tool generalization
memory planner
LLM LoRA routing plus bilevel optimization
```

Those can be added after the MVP is stable.

## 18. Coding-Agent Task Breakdown

### Agent A: Retrieval metadata

Modify the search tool and retrieval server response so rollout logs all
candidate documents, selected document, old retriever scores, and old retriever
log-probability.

Acceptance criteria:

```text
tool_interact_info contains retrieval_events for each search call
rollout JSON dump contains candidate_doc_ids and selected_indices
existing Search-R1 behavior still runs when query-LoRA training is disabled
```

### Agent B: E5 query-LoRA policy

Implement `E5QueryLoRAPolicy`.

Acceptance criteria:

```text
score(...) returns [num_events, M] using q_eta(h)^T v_d
log_probs(...) matches torch.log_softmax(score)
select(...) returns selected index and old log-prob during rollout
eta_penalty query-LoRA checkpoint save/load works
```

### Agent C: RAG event batch

Implement conversion from rollout metadata to tensors and flattened LLM inputs.

Acceptance criteria:

```text
handles no-search trajectories
handles variable number of retrieval events
handles variable candidate count by padding/masking
produces answer_label_mask for LLM likelihood
```

### Agent D: Alternating retriever solvers

Implement the RAG-only solver for `eta_rag` and the penalized solver for
`eta_penalty`.

Acceptance criteria:

```text
eta_rag starts from eta_penalty or a configured initializer
K_rag RAG-only steps reduce inner RAG loss on a toy batch
K_penalty steps reduce eta_rl_coef * eta_rl_loss + eta_rag_coef * rag_loss
eta_rag updates do not mutate eta_penalty
eta_penalty is the only retriever deployed for rollout
no gradient flows through either solver path inside actor update
```

### Agent E: Penalized retriever update

Implement:

```text
eta_rl_loss
rag_loss_eta_penalty
eta_penalty_loss
eta_penalty optimizer step
metrics
```

Acceptance criteria:

```text
eta_penalty receives nonzero gradients from RL loss when advantages are nonzero
eta_penalty receives nonzero gradients from RAG loss when q != w
old_retriever_logprob is treated as detached rollout data
```

### Agent F: Actor RAG penalty

Modify actor update to add:

```text
lambda_gap * (rag_loss_eta_penalty - rag_loss_eta_rag)
```

Acceptance criteria:

```text
existing GRPO loss unchanged when lambda_gap = 0
theta receives nonzero RAG gradients when lambda_gap > 0
rag_logq_penalty and rag_logq_rag are detached in actor loss
```

### Agent G: End-to-end integration

Modify trainer flow to coordinate rollout, RAG event construction, eta_rag
solve, eta_penalty solve/update, and actor update.

Acceptance criteria:

```text
one small debug training step runs
metrics are logged
checkpoints save theta and eta_penalty
disable flag restores original Search-R1 behavior
```

## 19. Config Flags

Add config keys similar to:

```yaml
bilevel_rag:
  enable: true
  lambda_gap: 0.1
  candidate_top_m: 8
  selected_top_k: 1
  k_rag: 3
  k_penalty: 1
  eta_rag_lr: 1.0e-4
  eta_penalty_lr: 1.0e-5
  e5_query_lora_rank: 8
  e5_query_lora_alpha: 16
  e5_query_lora_dropout: 0.05
  eta_penalty_adapter_path: null
  sync_eta_penalty_to_retrieval_server_every: 1
  eta_rl_coef: 1.0
  eta_rag_coef: 1.0
  theta_rag_coef: 1.0
  use_theta_snapshot_for_inner: true
  detach_retriever_policies_in_actor: true
  eta_type: "e5_query_lora"
  selection_mode_train: "sample"
  selection_mode_eval: "top1"
  mask_observations_for_grpo: true
```

## 20. Debug Tests

Before running expensive training, implement small tests.

### 20.1 RAG loss sanity

Create two docs:

```text
d_good: contains the answer
d_bad: irrelevant
```

Mock LLM likelihoods:

```text
log p(y | h,d_good) = 0
log p(y | h,d_bad)  = -10
```

Expected:

```text
RAG gradient increases score of d_good
RAG gradient decreases score of d_bad
```

### 20.2 Eta RL sanity

Set:

```text
advantage > 0
selected_doc = d_good
```

Expected:

```text
eta RL loss increases probability of d_good
```

Set:

```text
advantage < 0
selected_doc = d_bad
```

Expected:

```text
eta RL loss decreases probability of d_bad
```

### 20.3 Theta RAG penalty sanity

With:

```text
lambda_gap > 0
rag_loss_eta_penalty > rag_loss_eta_rag
```

Expected:

```text
actor loss includes positive penalty
theta gradients change compared with pure GRPO
```

### 20.4 Disable path

With:

```yaml
bilevel_rag:
  enable: false
```

Expected:

```text
behavior matches original verl-tool Search-R1 training
```

## 21. Common Failure Modes

### Failure: Trying to backprop through retrieval server

Symptom:

```text
eta has no gradients
```

Fix:

```text
Treat retrieval server as non-differentiable rollout infrastructure.
Use eta_penalty there to produce FAISS query vectors.
Recompute differentiable eta_rag/eta_penalty scores inside training over logged candidates.
```

### Failure: Value gap is always zero

Cause:

```text
eta_penalty was overwritten by eta_rag, or both solvers point to the same object
```

Fix:

```text
Keep eta_penalty and eta_rag separate.
Deploy eta_penalty only.
Use eta_rag only as the RAG-only lower-level reference.
```

### Failure: Actor OOM from candidate likelihoods

Cause:

```text
num_events * top_m * sequence_length too large
```

Fix:

```text
microbatch RAG likelihood computation
reduce candidate_top_m
truncate candidate evidence
compute RAG penalty every N steps
```

### Failure: Retriever collapses to one document

Fixes:

```text
add entropy bonus
clip eta policy ratio
lower eta_penalty_lr
normalize retrieval advantages
mix base retriever score with trainable score
```

### Failure: RAG objective fights RL objective too strongly

Fixes:

```text
reduce lambda_gap
warm up eta_rag with RAG-only training
start theta RAG penalty after N steps
use theta snapshot for inner objective
```

## 22. Recommended First Experiment

Use Search-R1 QA setting:

```text
model: small Qwen 2.5 / 3B class model
retriever: fixed E5 document index + eta_penalty query-LoRA FAISS queries
candidate_top_m: 8
selected_top_k: 1
k_rag: 1 or 3
k_penalty: 1
lambda_gap: 0.01, 0.05, 0.1
eta_rag_lr: 1e-4
eta_penalty_lr: 1e-5
theta learning rate: same as original Search-R1 recipe
```

Compare:

```text
baseline: original verl-tool Search-R1
variant 1: eta_penalty RL only
variant 2: eta_rag RAG-only reference, no theta value-gap
variant 3: eta_penalty RL + RAG, no theta value-gap
variant 4: full alternating bilevel value-gap penalty
```

Main metrics:

```text
answer accuracy / exact match
number of searches
retriever selected-doc likelihood rank
RAG value gap
tool-use conflict indicators
```

## 23. Final Advice For Implementation

Build the method in this order:

```text
1. Metadata logging
2. RagEventBatch construction
3. Offline RAG loss test with fake LLM likelihoods
4. E5 query-LoRA eta_rag RAG-only update
5. E5 query-LoRA eta_penalty penalized update
6. LLM candidate likelihood recomputation
7. Actor-side theta RAG value-gap penalty
8. Full trainer integration
9. Metrics and ablations
```

Do not start with the full bilevel trainer. First make sure the logged retrieval
events can produce correct standalone RAG gradients for `eta_rag`. Then add the
penalized `eta_penalty` update, and only after that add the actor-side value-gap
gradient for `theta`.
