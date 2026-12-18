<a name="bridge-eval"></a>

# 🔎 BRIDGE-Eval

**Did another search reveal a missing clue?** Evaluate a search agent from saved trajectories. The toolkit distinguishes what the retriever returned, what the agent could see, and which evidence it seems to have used.

[Quick&nbsp;start](#quick-start) · [Formats](#choose-an-input-format) · [Templates](#adapt-your-own-format) · [Metrics](#metric-definitions) · [BRIDGE&nbsp;results](#bridge-reference) · [Judge&nbsp;protocol](#judge-protocol)

<a name="quick-start"></a>

## 🚀 Quick start

Use Python 3.11 or later. Core metrics and figure generation run offline on CPU using the standard library. Install from the repository root and run the sample.

```bash
python -m pip install ./bridge_eval
bridge-eval --demo --output demo-results
```

The four synthetic questions give 75% first-search Hit@3, 75% any-search hit, 50% complete title coverage and 1.25 searches per question. Open `demo-results/evidence.svg` for the figure. In [example q2](examples/agent.jsonl), the retriever returns the right composer’s title, but the agent sees a different person’s birthplace.

If you received the private wheel, use `python -m pip install ./bridge_eval-0.2.0-py3-none-any.whl` from the folder containing it. For your own records, use the CLI or call Python directly.

```bash
bridge-eval --predictions my_agent.jsonl --dataset hotpotqa --output results
```

```python
from bridge_eval import evaluate

report, outcomes, examples = evaluate("my_agent.jsonl", dataset="hotpotqa")
print(report["macro"])
```

The CLI writes to a new or empty output directory.

| File | Contents |
| --- | --- |
| `table.md`, `evidence.svg` | A Markdown table and a scalable vector figure |
| `summary.json` | Per-dataset counts, percentages, equal-weight averages and available QA groups |
| `outcomes.jsonl` | One row per question, including newly visible supporting titles by turn |
| `examples.jsonl` | First ten questions with missing titles, an incorrect answer, a failed call or no search. These are inspection examples, not confirmed failures. Use `--examples 0` to omit traces. |

<a name="choose-an-input-format"></a>

## 🔌 Supported trajectory formats

Keep failed calls and direct answers. Search counts work without annotations. For title metrics, include supporting titles or supply a [separate annotation file](#separate-annotations) with matching IDs. No model or API key is required.

| Your saved predictions | Option | Working example |
| --- | --- | --- |
| Standard BRIDGE-Eval JSON | Default | [Records](examples/agent.jsonl) |
| Search-R1 text with search and information tags | `--format search-r1` | [Transcript](examples/search-r1.jsonl) |
| VT-Search output with optional tool events | `--format vt-search` | [Truncated results](examples/vt-search.jsonl) |
| A different JSON layout | `--format custom --template ...` | [Template](examples/custom.json) · [Records](examples/custom.jsonl) |
| A different text or tag convention | `--format custom --template ...` | [Template](examples/custom-tags.json) · [Transcripts](examples/custom-tags.jsonl) |
| Aligned BRIDGE logs with visibility metadata | `--format bridge` | [Required fields](#separate-annotations) |

Run these commands from any folder after installation. The first copies the packaged examples to a new folder.

```bash
bridge-eval --write-examples --output samples
bridge-eval --format search-r1 --predictions samples/search-r1.jsonl --dataset synthetic --output search-report
bridge-eval --format vt-search --predictions samples/vt-search.jsonl --save-normalized --output vt-report
```

### Search-R1 and VT-Search

Use `output`, `response` or `trajectory` for the generated text, excluding the input prompt. The [Search-R1 generator](https://github.com/PeterGriffinJin/Search-R1/blob/main/search_r1/llm_agent/generation.py) places numbered titles in the information block. A minimal record looks like this.

```json
{"id":"q1","output":"<search>Blue Lantern author</search><information>Doc 1(Title: Blue Lantern) Its author was born in Alder Bay.</information><answer>Mira Bell</answer>"}
```

The parser reads `<answer>` only from the final policy text. It never treats reward or F1 as a correctness label. Use `dataset`, `data_source` or `--dataset` and an `id`, `_id`, `question_id` or `qid`. Records without IDs receive local line IDs for standalone analysis. Joining annotations requires explicit IDs.

**What the log can establish.** When the returned list is unavailable, the parser uses the observed headers for first-search Hit@3. This can undercount returned titles after truncation. VT-Search can also read `tool_interact_info` containing the action and `obs` for each call. It checks the query and title order, uses the full returned list for Hit@3, and counts only headers in the transcript for visibility. In the VT example, the tool returns two titles, but the second never reaches the model.

Use complete search/observation pairs with up to three ranked documents. For an incomplete transcript, unrecognized failure message or different visibility convention, supply explicit structured records. For a direct answer, use the answer tags or an empty search list. Check `normalized.jsonl` before comparing methods. It may contain private question and passage text.

<a name="adapt-your-own-format"></a>

## 🛠️ Custom trajectory templates

Start with the example closest to your logs. Edit only the JSON template, leaving your predictions intact. Paths use dots to descend through nested objects. Every mapped path must exist. Remove unused mappings. Templates contain data only and run no code.

### Nested JSON

A record with the following fields can be scored using [custom.json](examples/custom.json).

```json
{
  "meta": {"key": "q1", "split": "synthetic"},
  "prompt": "Who wrote Blue Lantern?",
  "gold": {"titles": ["Blue Lantern"]},
  "trace": {"lookups": [
    {"request": "Blue Lantern author", "error": false, "hits": [
      {"page": {"name": "Blue Lantern"}, "shown": true, "snippet": "Mira Bell wrote Blue Lantern."}
    ]}
  ]},
  "prediction": "Mira Bell"
}
```

- `record` maps question-level fields, including a stable `id`. Supply the dataset inline or with `--dataset`.
- `searches` selects the ordered array of attempts. `turn` maps fields within each attempt. `results` selects its ranked results.
- `document` maps each result to `title`, `visible` and optional `text`. Only use literal `true` for visibility when every listed title reached the agent. Use `$` for the current object. For a list of visible title strings, use `{"title":"$", "visible":true}`.
- For external annotations, remove the `supporting_titles` mapping and supply `--annotations`.

```bash
bridge-eval --format custom --template samples/custom.json \
  --predictions samples/custom.jsonl --save-normalized --output custom-report
```

### Different tags

For text such as `[LOOKUP]query[/LOOKUP][HITS][PAGE]Title[/PAGE]passage[/HITS][FINAL]answer[/FINAL]`, set `transcript` to the field containing the generated text. Edit the opening and closing strings in [custom-tags.json](examples/custom-tags.json). Omit `title` to keep numbered Search-R1 headers. Choose distinct markers that do not occur in the passage text.

```bash
bridge-eval --format custom --template samples/custom-tags.json \
  --predictions samples/custom-tags.jsonl --save-normalized --output tagged-report
```

The two custom examples describe the same searches. Their per-question outcomes should match. Python callers can pass a mapping or template filename to `evaluate(path, fmt="custom", template=...)`.

<a name="input-format"></a>

## 📄 Standard JSON format

Supply one JSON object per question in a JSONL file, including questions with **zero** searches. The example below is expanded for readability. JSON arrays in `.json` and gzip-compressed files are also accepted.

```json
{
  "id": "q1",
  "dataset": "hotpotqa",
  "question": "Which river flows through the birthplace of the author of Blue Lantern?",
  "supporting_titles": ["Blue Lantern", "Alder Bay"],
  "searches": [
    {"query": "Blue Lantern author", "results": [
      {"title": "Blue Lantern", "visible": true, "text": "Blue Lantern was written by Lia Tan, born in Alder Bay."}
    ]},
    {"query": "Alder Bay river", "results": [
      {"title": "Alder Bay", "visible": true, "text": "The Beryl River runs through Alder Bay."}
    ]}
  ]
}
```

- Use a unique `id` within each dataset. Set `--dataset hotpotqa` for one split or supply `dataset` on each row for multiple datasets. The flag names the dataset. You supply the annotations.
- Record **attempted** searches in order. Use `"searches": []` for no search and `{"failed": true, "results": []}` for a failed search. A failed first call stays first.
- For each call, list up to three returned documents in rank order. Set `visible` to true only if the full title header reached a subsequent reasoning step after truncation. A returned but hidden document can earn first-search credit. A title merely mentioned in another passage does not count.
- Include `supporting_titles` for every question in a dataset to enable title metrics. Omit the field for an entire unannotated dataset to report search behavior alone. Partial annotations raise an error. Macro scores include only metrics shared by every dataset.
- `question` is required for the reference comparison and judging. `query` is useful for inspection. Passage text is required only for judging.

### Separate annotations

```bash
python -m bridge_eval --predictions my_agent.jsonl --dataset hotpotqa \
    --annotations gold.jsonl --output my_results/
```

Join predictions and annotations by exact dataset and ID. Supply the intended evaluation split. Duplicate keys, missing predictions, unmatched annotations and conflicting question text or titles are errors. Annotations can use `id` or `_id`, with one of the following representations.

| Source | Representation |
| --- | --- |
| Custom | `"supporting_titles": ["Title A", "Title B"]` |
| HotpotQA or 2WikiMultiHopQA | `"supporting_facts": [["Title A", 0], ["Title B", 3]]` or a `supporting_facts.title` array |
| MuSiQue | `paragraphs` with `title` and boolean `is_supporting` |

**BRIDGE runs.** The optional `--format bridge` adapter reads instrumented, aligned evaluation records with `identity`, `original_trace.tool_interact_info`, returned metadata and the actual next-generation context. It checks for complete numbered title headers. For judge export it also requires the chronological output, accepted answers and binary benchmark EM. Choose the adapter that matches your logs. A training retrieval audit alone can omit zero-search examples and include internal candidates never sent to the policy. The adapter cannot recover that information from the audit.

<a name="metric-definitions"></a>

## 📏 Metric definitions

Every percentage uses **all questions within a dataset** as its denominator. The macro average gives each dataset equal weight. A no-search question contributes zero to all three title metrics and zero turns. Title matching strips outer double quotes, decodes HTML entities, applies Unicode NFKC, treats underscores as spaces, collapses whitespace and case-folds. Duplicate titles count once. Redirects and aliases need explicit handling upstream.

| Metric | A question receives credit when… | Inputs beyond search logs |
| --- | --- | --- |
| First-search Hit@3 | At least one supporting title occurs in the first three returned documents of the first attempt. | Supporting titles |
| Any-search hit | At least one supporting title is visible in any turn. | Supporting titles |
| Complete title coverage | Every distinct supporting title is visible across the trajectory. | Supporting titles |
| Average search turns | Count all attempted searches, including failed calls, then average. | None |
| New support after turn 1 | A later search makes a supporting title visible for the first time. | Supporting titles |
| Missing evidence error | The answer is incorrect and the evidence judge labels the visible passages partial or none. | Fixed correctness and evidence judgment |
| Suspected misleading evidence error | The answer is incorrect and the attribution judge cites a retrieved cue and its adoption in a later policy passage. | Fixed correctness and attribution judgment |

Complete title coverage measures document relevance. Even a matching document can omit the fact needed to answer. A second search may add a fact from a previously seen title, which the new-title diagnostic will miss. No metric here establishes that another search caused an answer to improve.

<a name="bridge-reference"></a>

## 📊 BRIDGE reference results

The BRIDGE 3B Instruct policy at step 250 uses the trained E5 retriever and allows up to two searches, with three returned documents per search. The annotated sample includes 500 questions each from HotpotQA, 2WikiMultiHopQA and MuSiQue.

![BRIDGE results on 1,500 annotated questions](examples/bridge.svg)

| Dataset | First-search Hit@3 | Any-search hit | Complete title coverage | Mean turns |
| --- | ---: | ---: | ---: | ---: |
| HotpotQA | 77.20% | 82.80% | 48.60% | 1.826 |
| 2WikiMultiHopQA | 76.00% | 81.00% | 38.00% | 1.942 |
| MuSiQue | 55.00% | 65.00% | 13.20% | 1.992 |
| **Macro** | **69.40%** | **76.27%** | **33.27%** | **1.920** |

**Additional diagnostic.** A follow-up exposed a new supporting title on 533 of 1,500 questions (35.53%). This denominator includes questions without a follow-up. The figure separates this diagnostic from answer accuracy.

### Compare on the same questions

[cohort.csv](cohort.csv) contains zero-based row indices in the BRIDGE evaluation suite and SHA-256 fingerprints. Each fingerprint covers the exact question string and sorted unique normalized titles, encoded as a compact UTF-8 JSON array. [reference.json](reference.json) gives per-dataset counts and hashes of the sorted fingerprint lists.

1. Supply your local annotated benchmarks as one JSONL file with dataset names, question text, IDs and titles. Select the matching records with the first command below.
2. Give your agent **only the question and identifiers** from the resulting file. Keep supporting titles and reference answers hidden. Write one prediction for every selected question.
3. Match corpus, search budget, passage formatting, truncation and decoding settings. Run the second command to put BRIDGE and your agent side by side.

```bash
python -m bridge_eval.cohort --annotations benchmarks.jsonl --output selected.jsonl

python -m bridge_eval --predictions my_agent.jsonl --annotations selected.jsonl \
    --compare-bridge --output comparison/
```

The comparison checks the question and title fingerprints, dataset sizes and observed search limits. It cannot infer the configured budget or verify the corpus and decoding settings. On any other split or with a different protocol, omit `--compare-bridge`. A HotpotQA-only run reports its own scores without comparing them with a three-dataset average.

<a name="judge-protocol"></a>

## ⚖️ Optional judge protocol

The two optional analyses use the archived [evidence](prompts/evidence.txt) and [attribution](prompts/attribution.txt) instructions. The original failure analysis covers **3,125 questions across seven datasets**, a different sample from the title comparison. The original judge was GPT-6 Luna. Record your judge, revision, decoding settings and prompt versions when reporting results.

Supply `question`, `answers` (accepted answers), `answer` (extracted prediction or null), and a boolean `benchmark_correct` from your fixed benchmark scorer. For each visible result, supply the exact passage `text` the model received. Do not substitute full documents for truncated observations. Set `answer_valid` when your parser has a separate format check. For attribution include model-generated `policy_before` on each turn and `policy_final` after the last search. Without those fields, the judge can only check adoption in the final answer.

```bash
python -m bridge_eval --predictions bridge_eval/examples/agent.jsonl --dataset hotpotqa \
    --export-judge --output judge_input/

python -m pip install "jsonschema>=4.18"
python -m bridge_eval --predictions bridge_eval/examples/agent.jsonl --dataset hotpotqa \
    --judgments bridge_eval/examples/judgments.jsonl --output judged/
```

The example uses [hand-written responses](examples/judgments.jsonl). For your own data, run the judge of your choice on the records in `judge_input/requests.jsonl`. Send each record’s `instructions`, `input` and output `schema` independently. Keep the method name, correctness and the other judgment hidden. Save each response as one JSON object with the original `stage`, `case_id` and the structured model response under `result`. The toolkit never uploads data. Judge inputs and examples may contain sensitive passages.

1. **Evidence.** The judge sees the question, accepted answers and shuffled, deduplicated visible passages. It evaluates each required fact. A valid uncertain judgment is tracked separately from partial or absent evidence.
2. **Attribution.** For each benchmark error the judge sees the chronological policy and evidence text. It must link a specific cue to a later model statement using valid span IDs. A distractor alone is insufficient. Attribution is observational.
3. **Aggregation.** The flags can overlap. A correct answer contributes zero to both error rates, even if the retrieved evidence was incomplete. Missing responses give lower and upper bounds by counting unresolved errors as zero or one. These ranges are not confidence intervals. Invalid citations, duplicate case IDs or stale responses fail validation.

The full seven-dataset report includes equal-weight averages for General QA (NQ, TriviaQA, PopQA) and Multi-hop QA (HotpotQA, 2Wiki, MuSiQue, Bamboogle). The latter includes Bamboogle even though it has fewer questions.

<a name="validation-and-citation"></a>

## 📖 Validation and citation

```bash
python -m unittest discover -s bridge_eval/tests
```

Both transcript adapters matched the four saved metrics on all 1,500 annotated VT-Search questions. The Search-R1 input example is synthetic. The BRIDGE reference replay matched all four primary values per question on 1,500 BRIDGE trajectories. The adapter recreated the input hashes for 3,125 evidence judgments and 1,802 attribution judgments. Reaggregating saved judgment flags also reproduced all 14 dataset-level error ranges. The tests use synthetic examples and public summary counts. Raw research trajectories, benchmark text and private judge responses are excluded.

If you use the toolkit, please cite the [BRIDGE paper](https://openreview.net/forum?id=qUEHP1ucAK).
