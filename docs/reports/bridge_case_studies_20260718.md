# BRIDGE Case Studies — Real Trajectories Behind the Stage-Report Numbers

Companion to the stage report (`bridge_stage_report_20260715.html`), 2026-07-18.
Every example below is a verbatim validation trajectory (51,713-question suite, 7 QA benchmarks): the question, the search queries the model issued, the documents the retriever returned, and the final answer. Nothing is synthetic or paraphrased.

---

## 1. What "the 10× learning rate activates the retriever" looks like (+606 net fixes at step 40)

Same question, same training step (40), same search words — the only difference is the trained retriever's document ranking.

**"Where does Kevin's family go in Home Alone 2?"** (gold: *Florida*)

| | 10×-LR arm | default-LR arm |
|---|---|---|
| Search | where does kevins family go in home alone 2 | *(identical)* |
| Docs returned | ① Home Alone (franchise overview) ② **Home Alone 2 — plot summary (contains "Florida")** ③ Home Alone 2 — turtledoves scene | ① Home Alone (franchise overview) ② Home Alone 2 — turtledoves scene ③ Home Alone 2 — Central Park pigeons scene |
| Answer | **Florida ✓** | Paris ✗ |

The queries are character-for-character identical; the activated retriever ranks the plot-summary passage into the top-3, the stock ranking returns side-scene passages and the model guesses.

**"When was Catch Me If You Can made?"** (gold: *2002*)

| | 10×-LR arm | default-LR arm |
|---|---|---|
| Docs returned | ① 1989 film of the same name ② unrelated song ③ **2002 Spielberg film** | ① 1989 film ② 1989 film (production) ③ unrelated song |
| Answer | **2002 ✓** | 1989 ✗ |

The stock retriever is captured by an older same-title film; the trained one surfaces the intended one.

## 2. What "overshoot" looks like (net −2,003 by step 100)

By step 100 the 10× retriever has drifted past its sweet spot. Same protocol, roles reversed: the default arm keeps the evidence, the over-trained arm loses it.

**"What's the dog's name on Tom and Jerry?"** (gold: *Spike*)

| | default-LR arm | 10×-LR arm (overshot) |
|---|---|---|
| Docs returned | ① Dog Trouble (T&J cartoon) ② **Tom and Jerry (main article, names the dog)** ③ Jerry Mouse | ① Tom Cat ② Nibbles ③ Jerry Mouse — character pages only, the dog's page is gone |
| Answer | **Spike ✓** | Jinx ✗ |

**"Who designed the garden city of New Earswick?"** (gold: *Raymond Unwin / Barry Parker*)

| | default-LR arm | 10×-LR arm (overshot) |
|---|---|---|
| Docs returned | ① **New Earswick (names the commission)** ② Ebenezer Howard ③ **New Earswick ("architect Barry Parker … commissioned")** | ① Ebenezer Howard ② Welwyn Garden City ③ Patrick Abercrombie — generic garden-city pages, the village's own page is gone |
| Answer | **Raymond Unwin ✓** | Ebenezer Howard ✗ |

The drifted ranking replaces the entity's own page with thematically related but useless pages — the model then picks the most famous name in view.

## 3. The biggest untapped pool: evidence on the table, answer still wrong (19.8% of all questions)

At the final checkpoint, 10,254 of 51,713 questions (19.8%) have the gold answer string sitting inside the retrieved documents, yet the model answers incorrectly. Retrieval did its job; reading failed. Splitting this pool automatically:

| verdict | share of pool | share of all questions | meaning |
|---|---|---|---|
| True reading failure | 65.4% (6,706) | **13.0%** | model ignores or misreads visible evidence |
| Exact-match artifact | 34.6% (3,548) | 6.9% | answer is semantically right but not an exact string match |

**True reading failure** — "In which regions are most of Africa's petroleum and natural gas found?" (gold: *Nigeria*). Doc 2 states "Sudan and Nigeria are two of …" — the model answers *North Africa*.

**True reading failure, self-distraction** — "Where is the TV show The Curse of Oak Island filmed?" (gold: *Oak Island*). First search already returns the show's page; the model then issues a second search "where is Oak Island located" and answers with what the second hop returned: *Lunenburg County*.

**Exact-match artifact** — "Who got the first Nobel Prize in physics?" Model answers *Wilhelm Röntgen*; gold is *Wilhelm Conrad Röntgen*. Scored 0. Same pattern: *hit points* vs gold "hit points or health points". TriviaQA has the highest artifact share (~50% of its pool — its gold lists are long alias strings); PopQA has the highest true-failure share (~79% — long-tail entities the model genuinely cannot read out).

Two takeaways: the real "reading" ceiling is ~13 points of accuracy — larger than anything retrieval tuning can deliver — and ~7 further points are hidden by the strictness of exact-match scoring, which affects every EM leaderboard equally.

## 4. Wasted second hops: rewording nothing, retrieving the same documents (3.6%)

**"Who did Deion Sanders go in the Hall of Fame as?"** (gold: *Cornerback*). Both hops return the same three Deion Sanders passages in shuffled order; the model then answers the wrong question entirely: *Pro Football Hall of Fame*.

**"What is the weight of a Honda Fit?"** (gold: *1,020–1,080 kg*). Second search "what is the weight of a Honda Fit **car**" — identical documents back. Answer: *2,700 pounds* (unit mismatch, scored 0).

In 3.6% of all questions the second search is a near-verbatim restatement that returns the same top documents — pure token cost with no information gain. The same behavior exists at the same rate in the baseline, so it is a property of the base policy that RL training never penalized.

---

*Provenance: cases 1–2 from paired validation dumps of the 10×-LR arm (job 8135909) and default-LR re-evaluations (jobs 8092652/8092655) at steps 40/100; cases 3–4 from the final-model dump (job 8070039, step 200), pools mined over all 51,713 trajectories (jobs 8179287/8179345/8190792/8190794). Full transcripts: `logs/eta_sweep/case_studies.md` on TSUBAME.*
