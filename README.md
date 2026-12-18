<h1 align="center">
  <a href="https://jenniferquanxiao.github.io/BRIDGE/"><img src="docs/bridge-icon.png" width="62" alt=""><img src="docs/bridge-wordmark.png" width="186" alt="BRIDGE"></a>
</h1>

<h2 align="center">Bilevel Retrieval-Credit-Aware Agentic Reinforcement Learning</h2>

<p align="center">
  Quan&nbsp;Xiao<sup>1</sup>, Mingda&nbsp;Liu<sup>2</sup>, Gaowen&nbsp;Liu<sup>3</sup>, Katsuki&nbsp;Fujisawa<sup>2</sup>, Tianyi&nbsp;Chen<sup>1</sup>
</p>

<p align="center">
  <sup>1</sup>Cornell&nbsp;University &nbsp;&nbsp; <sup>2</sup>Institute&nbsp;of&nbsp;Science&nbsp;Tokyo &nbsp;&nbsp; <sup>3</sup>Cisco&nbsp;Research
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2609.36505"><img src="docs/badges/arxiv.svg" height="20" alt="arXiv 2609.36505"></a>
  <a href="https://openreview.net/forum?id=qUEHP1ucAK"><img src="docs/badges/openreview.svg" height="20" alt="OpenReview ICLR 2027"></a>
  <a href="https://huggingface.co/papers/2609.36505"><img src="docs/badges/hf.svg" height="20" alt="Hugging Face Paper"></a>
  <a href="https://huggingface.co/quanx1808/BRIDGE-3B"><img src="docs/badges/checkpoints.svg" height="20" alt="Hugging Face Checkpoints"></a>
  <a href="https://jenniferquanxiao.github.io/BRIDGE/"><img src="docs/badges/site.svg" height="20" alt="BRIDGE website"></a>
  <a href="#quick-start"><img src="docs/badges/python.svg" height="20" alt="Python 3.11"></a>
</p>

<p align="center">
  <a href="#how-bridge-works">Method</a> &nbsp;·&nbsp;
  <a href="#results">Results</a> &nbsp;·&nbsp;
  <a href="#quick-start">Quick start</a> &nbsp;·&nbsp;
  <a href="#experiments">Experiments</a> &nbsp;·&nbsp;
  <a href="#resume-and-evaluate">Resume and evaluate</a> &nbsp;·&nbsp;
  <a href="#evaluation-toolkit">BRIDGE-Eval</a> &nbsp;·&nbsp;
  <a href="#repository-layout">Repository layout</a> &nbsp;·&nbsp;
  <a href="#citation">Citation</a>
</p>

**BRIDGE jointly trains a language model (the reasoner) and a retriever as a single search agent.** The retriever learns which passages best support the reasoner at each step. The reasoner learns when to search, how to turn a new clue into a more precise query, and when it has enough evidence to answer.

<p align="center">
  <picture>
    <source media="(max-width: 700px)" srcset="docs/qa-stacked.png">
    <img src="docs/qa-comparison.png" width="100%" alt="Overall and multi-hop exact match for seven methods. BRIDGE leads at both model sizes. Qwen2.5-3B Instruct scores 41.5% overall and 34.5% on multi-hop QA. Qwen2.5-7B Base scores 48.2% and 43.2%, respectively. The gray dashed line marks GPT-5.6 Luna without retrieval.">
  </picture>
</p>

BRIDGE improves overall exact match by **7.1 points at 3B** and **2.3 points at 7B** over VT-Search. On multi-hop QA, BRIDGE leads the strongest baseline by **9.6 points at 3B** (Search-R1) and **3.4 points at 7B** (Agentic-R). [Full comparison](https://arxiv.org/html/2609.36505v1#S3.T1)

<a name="how-bridge-works"></a>

## 🧠 How BRIDGE works

When a search agent gets an answer wrong, the final reward alone cannot tell us whether the agent reasoned poorly or lacked evidence. Training only the language model leaves the retriever without feedback about its choices.

For example, which company’s ads featured the actor who played Daryl in *Cherokee Rose*? The first passage identifies **Norman Reedus**. An early version of the agent stops there and guesses incorrectly. After further training, the reasoner uses his name to search for his advertising work and finds **Prada**. BRIDGE gives the retriever credit for finding the first clue because it enabled the successful follow-up search. [Watch the two searches](https://jenniferquanxiao.github.io/BRIDGE/#trajectory-credit-example).

BRIDGE uses **bilevel optimization** to train the reasoner with a retriever tailored to its current policy. A memory-efficient first-order approximation tracks a single retriever state as the policy changes.

<table>
  <tr>
    <td width="50%" align="center" valign="middle">
      <a href="docs/bridge-overview.png"><img src="docs/bridge-overview.png" width="100%" alt="The final answer reward trains the language model and retriever. The RAG objective also trains the retriever’s query adapter."></a>
    </td>
    <td width="50%" align="center" valign="middle">
      <a href="docs/bilevel-formulation.png"><img src="docs/bilevel-formulation.png" width="100%" alt="The retriever learns to favor passages that help the reasoner identify King Wu of Zhou as the founding monarch of the Zhou dynasty."></a>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top"><a href="docs/bridge-overview.png"><strong>(a) BRIDGE framework.</strong></a> The same rollouts train the retriever first and the reasoner second.</td>
    <td width="50%" valign="top"><a href="docs/bilevel-formulation.png"><strong>(b) Bilevel optimization.</strong></a> The lower-level RAG objective defines the retriever for the upper-level RL objective.</td>
  </tr>
</table>

1. **Update the retriever.** The final answer reward (RL) gives credit to evidence that enabled a successful search. The likelihood that the reasoner assigns to the reference answer given each passage (RAG) helps distinguish useful passages even when the agent answers incorrectly. A LoRA adapter updates how E5 encodes queries, so the passage vectors and FAISS index stay fixed.
2. **Update the reasoner.** GRPO uses the final answer reward to train the language model on the reasoning, queries and answers it generated. Retrieved text is masked from this update.

Compared with the two-state estimator, BRIDGE reduced mean peak memory by **49.7%** and time by **55.8%** per retriever update in the [paper’s cost comparison](https://arxiv.org/html/2609.36505v1#S2.F2). See [Algorithm 1](https://arxiv.org/html/2609.36505v1#alg1) and the [loss landscape analysis](visualization/loss_landscape/) for the update order and approximation.

<a name="results"></a>

## 📊 Benchmark results

We train on Natural Questions (NQ) and HotpotQA and evaluate on **51,713 questions across seven open-domain benchmarks**. Scores are exact match (EM) in percent. Overall EM weights all seven datasets equally. Multi-hop EM averages HotpotQA, 2WikiMultiHopQA, MuSiQue and Bamboogle.

| BRIDGE with E5-base-v2 | Overall EM | Multi-hop EM |
| --- | ---: | ---: |
| Qwen2.5-3B Base | 40.3 | 31.3 |
| Qwen2.5-3B Instruct | 41.5 | 34.5 |
| Qwen2.5-7B Base | **48.2** | **43.2** |

BRIDGE improves overall EM over VT-Search by **7.1 points with 3B Instruct** and **2.3 points with 7B Base**.

<details open>
<summary><strong>Compare all methods across the seven datasets</strong></summary>

![Exact match by dataset for 12 methods at each Qwen2.5 model size and three larger reference models. BRIDGE leads on all four multi-hop datasets at both sizes.](docs/qa-by-dataset.png)

[View the full-size table](docs/qa-by-dataset.png) · [Download CSV](docs/qa-by-dataset.csv) · [Table 1 in the paper](https://arxiv.org/html/2609.36505v1#S3.T1)

</details>

<details>
<summary>BRIDGE scores by backbone and dataset</summary>

| Qwen2.5 | NQ | TriviaQA | PopQA | HotpotQA | 2Wiki | MuSiQue | Bamboogle |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3B Base | 47.3 | 63.4 | 46.0 | 40.2 | 40.1 | 14.3 | 30.4 |
| 3B Instruct | 46.3 | 61.6 | 44.7 | 42.3 | 41.4 | 16.8 | 37.6 |
| 7B Base | 50.1 | 66.3 | 48.4 | 48.9 | 49.9 | 22.7 | 51.2 |

</details>

<a name="quick-start"></a>

## 🚀 Quick start

Each [BRIDGE-3B checkpoint on Hugging Face](https://huggingface.co/quanx1808/BRIDGE-3B) pairs a fine-tuned Qwen2.5-3B-Instruct reasoner with its matching LoRA adapter for the E5-base-v2 retriever. We recommend [`main`](https://huggingface.co/quanx1808/BRIDGE-3B/tree/main) for up to two searches.

<a name="install-on-one-eight-gpu-node"></a>

### 1. Set up an eight-GPU node

Use Linux x86-64, Python 3.11, a CUDA 12.6 toolchain and eight BF16-capable NVIDIA GPUs. Plan for about 300 GB of shared assets, host RAM for the index and optimizer offload, and space for ten full checkpoints per run. A 7B run with validation outputs can exceed 1 TB.

Run the following commands from the repository root.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip wheel
python -m pip install -r requirements.txt
python -m pip install flash-attn==2.7.4.post1 --no-build-isolation
python -m pip check
python - <<'PY'
import torch, faiss, flash_attn, vllm, verl
assert torch.cuda.device_count() == faiss.get_num_gpus() == 8
print("Eight GPUs visible to both PyTorch and FAISS.")
PY
```

<details>
<summary>Environment options and CPU tests</summary>

- The [requirements](requirements.txt) pin the upstream verl revision. If [GPU FAISS](https://github.com/facebookresearch/faiss/blob/main/INSTALL.md) needs a separate environment, install CPU FAISS in the trainer environment and point `BRIDGE_RETRIEVER_PYTHON` to the interpreter with GPU FAISS, PyTorch, Transformers, PEFT, datasets, FastAPI and Uvicorn. In that setup, check PyTorch and GPU FAISS in their respective environments.
- Set `CUDA_VISIBLE_DEVICES` to eight distinct GPU IDs to choose their order.
- To run the CPU tests after installation, use `python -m pip install pytest` followed by `python -m pytest -q tests`.

</details>

<a name="prepare-the-data"></a>

### 2. Prepare the data

These examples use Qwen2.5-3B-Instruct. By default, BRIDGE downloads models, data and the search index to `./assets` and writes checkpoints, predictions and logs to `./runs`.

To use your own storage, set these variables before preparing the data. For example, if you have enough space in your home directory, use the following paths. Keep the same settings in each terminal and when resuming a run.

```bash
export BRIDGE_ASSETS="$HOME/bridge/assets"
export BRIDGE_RUNS="$HOME/bridge/runs"
```

Preview the download paths, then prepare the assets.

```bash
python scripts/prepare.py 3b-instruct --dry-run
python scripts/prepare.py 3b-instruct
```

The [preparation script](scripts/prepare.py) downloads [pinned model and data revisions](configs/assets.json), assembles and verifies the Wikipedia corpus and E5 FAISS index, and prepares 169,615 training examples and the evaluation suite. It also writes memory-mapped passage vectors for BRIDGE. For VT-Search alone, add `--frozen-only` to skip that copy.

To prepare all three models together, run `python scripts/prepare.py 3b-base 3b-instruct 7b-base`. They share the data and index.

<a name="test-training-and-checkpoint-recovery"></a>

### 3. Test training and checkpoint recovery

Inspect the launch plan, train for one step, then restore the checkpoint and advance to step two. This test uses the real index, two evaluation questions per dataset and a retriever update at each step.

```bash
python scripts/train.py bridge-3b-instruct --dry-run
python scripts/train.py bridge-3b-instruct --smoke
python scripts/train.py bridge-3b-instruct --smoke --resume --steps 2
python scripts/score.py --smoke "${BRIDGE_RUNS:-./runs}/bridge-3b-instruct-smoke/validation/2.jsonl"
```

<a name="experiments"></a>

## 🧪 Training experiments

The examples use the pretrained weights from [Qwen2.5-3B Base](https://huggingface.co/Qwen/Qwen2.5-3B), [3B Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) or [7B Base](https://huggingface.co/Qwen/Qwen2.5-7B) with [E5-base-v2](https://huggingface.co/intfloat/e5-base-v2).

**BRIDGE** trains both components. **VT-Search** trains the reasoner with a frozen E5 retriever. Choose one command at a time. Each starts a fresh run from the selected Qwen2.5 weights in its own directory, separate from the smoke test.

| Qwen2.5 | BRIDGE | VT-Search |
| --- | --- | --- |
| 3B Base | `python scripts/train.py bridge-3b-base` | `python scripts/train.py vt-search-3b-base` |
| 3B Instruct | `python scripts/train.py bridge-3b-instruct` | `python scripts/train.py vt-search-3b-instruct` |
| 7B Base | `python scripts/train.py bridge-7b-base` | `python scripts/train.py vt-search-7b-base` |

The [launcher](scripts/train.py) starts the local services and stops them on exit. BRIDGE assigns four GPUs to the reasoner, one to retriever training and three to FAISS. VT-Search assigns four to the reasoner and four to FAISS.

<details>
<summary>Training settings</summary>

For new Qwen2.5-3B-Instruct runs with up to two searches, we recommend **0.1 RL + 0.9 RAG** for the retriever loss. This matches the recommended Hugging Face checkpoint. Set `eta_rl_weight=0.1` in [scripts/train.py](scripts/train.py#L154) before training. To reproduce the paper’s retriever weighting, keep the default **0.8 RL + 0.2 RAG**.

| Setting | Value |
| --- | --- |
| Policy training | 250 steps, 512 questions per batch, 8 rollouts per question, data seed 42 |
| Search budget | Up to 2 searches per rollout, 3 passages shown per search |
| Learning rates | Reasoner `1e-6`, retriever `1e-5` |
| BRIDGE retriever | E5-base-v2 with rank-16 LoRA |
| Evaluation | At initialization and every 25 steps, validation batch size 64 |

See [Appendix B.1](https://arxiv.org/html/2609.36505v1#A2.SS1) for the training setup. The short names `3b` and `7b` select 3B Instruct and 7B Base respectively.

</details>

<a name="resume-and-evaluate"></a>

## 🔄 Resume training and evaluate

Each run stores its launch settings in `plan.json` and `overrides.json`. Inspect progress in a second terminal with `tail -f "${BRIDGE_RUNS:-./runs}/bridge-3b-instruct/trainer.log"`.

**Resume an interrupted run** by repeating its command with `--resume`. If you used `--name`, supply the same name again. The launcher restores the latest checkpoint, skips the initial evaluation and continues toward the total number of steps. A new `--steps` value includes the steps already completed.

```bash
python scripts/train.py bridge-3b-instruct --resume
```

Keep the full `theta/global_step_N/` directory. It contains the reasoner, optimizer and data-loader state. BRIDGE also needs the matching retriever adapter and optimizer in `bilevel_eta/` inside that directory.

**Score saved predictions on CPU** without generating new answers.

```bash
python scripts/score.py "${BRIDGE_RUNS:-./runs}/bridge-3b-instruct/validation/"*.jsonl
```

The [scorer](scripts/score.py) takes the last complete `<answer>...</answer>`, normalizes it and checks it against all accepted answers. Missing answers score zero. It verifies the dataset counts before reporting per-dataset EM, `multi_hop` and `macro`.

**Generate fresh predictions** from a saved step on eight GPUs. The launcher writes the results to a separate directory.

```bash
python scripts/train.py bridge-3b-instruct --eval-step 225
python scripts/score.py "${BRIDGE_RUNS:-./runs}/bridge-3b-instruct/eval-step-225/validation/225.jsonl"
```

<a name="evaluation-toolkit"></a>

## 🔎 BRIDGE-Eval toolkit

**Did the next search uncover a missing clue?** [BRIDGE-Eval](bridge_eval/) measures which supporting documents a search agent finds, which ones it sees, and how often another search adds evidence. Run it on CPU with Python 3.11 or later. The core metrics and figures use only the standard library.

```bash
python -m pip install ./bridge_eval
bridge-eval --demo --output demo-results
```

Open **`demo-results/evidence.svg`** for the figure or **`demo-results/table.md`** for the table. To evaluate your own agent, use the [Search-R1 or VT-Search adapters](bridge_eval/#search-r1-and-vt-search), or [map your own fields and tags](bridge_eval/#adapt-your-own-format) in a JSON template. Supply matching supporting titles to measure evidence coverage.

[Example figure](bridge_eval/examples/bridge.svg) · [Metric definitions](bridge_eval/#metric-definitions) · [BRIDGE reference](bridge_eval/#bridge-reference)

<a name="repository-layout"></a>

## 📂 Repository layout

```text
BRIDGE_agentRL/
├── scripts/
│   ├── prepare.py                # Prepare models, QA data and the FAISS index
│   ├── train.py                  # Train, resume or evaluate either method
│   ├── score.py                  # Compute exact match from saved predictions
│   └── common.py                 # Model names and storage paths
├── bridge/                       # BRIDGE and VT-Search implementation
│   ├── trainer/                  # Coordinate reasoner and retriever updates
│   │   ├── bilevel.py            # Joint training loop and paired checkpoints
│   │   └── config/               # Trainer and rollout settings
│   ├── agent_loop/               # Alternate between reasoning and search
│   ├── tool_server/              # Handle search calls and format passages
│   ├── retrieval/                # Run E5 and FAISS search
│   ├── eta/                      # Train the E5 query adapter
│   ├── rag/                      # Assign credit to retrieved passages
│   ├── workers/                  # Run distributed training and generation
│   └── scoring.py                # Extract and normalize answers
├── bridge_eval/                  # Evaluate evidence and searches from saved trajectories
├── CITATION.cff                  # Cite BRIDGE
├── configs/assets.json           # Pin model and dataset revisions
├── visualization/loss_landscape/ # Plot objectives from checkpoints
├── tests/                        # Test training, retrieval and scoring
├── docs/                         # README figures and badges
└── requirements.txt              # Python dependencies
```

The [agent loop](bridge/agent_loop/verltool_agent_loop.py) sends each query through the [search tool](bridge/tool_server/search_retrieval.py) to the [retrieval service](bridge/retrieval/server.py). During joint training, the [bilevel trainer](bridge/trainer/bilevel.py) calls the [retriever updater](bridge/eta/updater.py), which combines the [RL and RAG losses](bridge/rag/losses.py) to train the query adapter.

<a name="citation"></a>

## 📖 Citation

If you find BRIDGE useful or use it in your research, please cite our paper.

```bibtex
@inproceedings{xiao2027bridge,
  title = {{BRIDGE}: Bilevel Retrieval-Credit-Aware Agentic Reinforcement Learning},
  author = {Quan Xiao and Mingda Liu and Gaowen Liu and Katsuki Fujisawa and Tianyi Chen},
  booktitle = {International Conference on Learning Representations},
  year = {2027}
}
```

<a name="acknowledgments-and-licenses"></a>

## 🤝 Acknowledgments and licenses

BRIDGE builds on [VerlTool](https://github.com/TIGER-AI-Lab/verl-tool) and [verl](https://github.com/verl-project/verl). [Search-R1](https://github.com/PeterGriffinJin/Search-R1) provides the QA data, Wikipedia corpus and retrieval index.

[BRIDGE and evaluation toolkit (MIT)](LICENSE) · [VerlTool (MIT)](licenses/VerlTool-MIT.txt) · [verl (Apache 2.0)](licenses/Apache-2.0.txt)
