"""Question-level denominators and equal-weight averages across datasets."""
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean

from .adapters import load_template
from .evidence_coverage import question_hash, score_searches
from .failure_analysis import flags, requests, validate
from .inputs import records

LABELS = {
    "first_hit_at_3": "First-search Hit@3 (%)",
    "any_search_hit": "Any-search hit (%)",
    "complete_coverage": "Complete title coverage (%)",
    "search_turns": "Average search turns",
    "later_new_support": "New support after turn 1 (%)",
    "missing_error": "Missing evidence error (%)",
    "misleading_error": "Suspected misleading evidence error (%)",
}


def summarize(rows, judging):
    annotated = sum("first_hit_at_3" in row for row in rows)
    if 0 < annotated < len(rows):
        raise ValueError("partly annotated dataset. Supply all titles or omit them for that dataset.")
    n = len(rows)
    counts = {"questions": n, "no_search": sum(r["search_turns"] == 0 for r in rows),
              "failed_searches": sum(r["failed_searches"] for r in rows)}
    values = {"search_turns": fmean(r["search_turns"] for r in rows)}
    if annotated:
        for k in ("first_hit_at_3", "any_search_hit", "complete_coverage", "later_new_support"):
            counts[k] = sum(r[k] for r in rows)
            values[k] = counts[k] * 100 / n
    if judging:
        counts["uncertain_evidence"] = sum(r["evidence_status"] == "uncertain" for r in rows)
        counts["uncertain_attribution"] = sum(r.get("attribution_uncertain") is True for r in rows)
        counts["benchmark_errors"] = sum(not r["benchmark_correct"] for r in rows)
        for k in ("missing_error", "misleading_error"):
            hits = counts[k] = sum(r[k] is True for r in rows)
            unknown = counts[k + "_unknown"] = sum(r[k] is None for r in rows)
            values[k] = [hits * 100 / n, (hits + unknown) * 100 / n]
    return {"counts": counts, "scores": values}


def macro(scores):
    common = set.intersection(*(set(v) for v in scores))
    return {k: ([fmean(v[k][i] for v in scores) for i in (0, 1)]
                if isinstance(scores[0][k], list) else fmean(v[k] for v in scores))
            for k in LABELS if k in common}


def qa_groups(per_dataset):
    """Only publish full QA groups. Bamboogle carries the same weight as a larger dataset."""
    groups = {"general": ("nq", "triviaqa", "popqa"),
              "multi_hop": ("hotpotqa", "2wiki", "musique", "bamboogle")}
    return {name: macro([per_dataset[d]["scores"] for d in datasets])
            for name, datasets in groups.items() if all(d in per_dataset for d in datasets)}


def reference_scores():
    reference = json.loads(Path(__file__).with_name("reference.json").read_text())
    return reference, macro([
        {k: count * (1 if k == "search_turns" else 100) / entry["n"]
         for k, count in entry["totals"].items()} for entry in reference.values()
    ])


def evaluate(path, *, dataset=None, annotations=None, fmt="jsonl", judgments=None,
             export=None, compare=False, example_limit=10, template=None, normalized=None):
    """Score an exact split. Keep compact outcomes and a bounded set of example traces."""
    if template is not None:
        template = load_template(template)
    groups, fingerprints = defaultdict(list), defaultdict(list)
    seen, examples = set(), []
    judging = judgments is not None or export is not None
    for (ds, qid), row, gold in records(path, dataset, annotations, fmt, judging, template):
        try:
            scores = score_searches(row["searches"], gold)
            if normalized is not None:
                record = dict(row, dataset=ds, id=qid)
                if gold and not any(k in row for k in ("supporting_titles", "supporting_facts", "paragraphs")):
                    record["supporting_titles"] = sorted(gold)
                normalized.write(json.dumps(record, ensure_ascii=False) + "\n")
            result = dict(dataset=ds, id=qid, **scores)
            if gold:
                if row.get("question"):
                    fingerprints[ds].append(question_hash(row["question"], gold))
                result["later_new_support"] = any(scores["new_support_by_turn"][1:])
            if "benchmark_correct" in row:
                if type(row["benchmark_correct"]) is not bool:
                    raise ValueError("benchmark_correct must be boolean")
                result["benchmark_correct"] = row["benchmark_correct"]
            if judging:
                responses = {}
                for req in requests(row):
                    key = (req["stage"], req["case_id"])
                    if export is not None and key not in seen:
                        export.write(json.dumps(req, ensure_ascii=False) + "\n")
                    seen.add(key)
                    result[req["stage"] + "_case"] = req["case_id"]
                    if judgments is not None and key in judgments:
                        validate(req, judgments[key])
                        responses[req["stage"]] = judgments[key]
                if judgments is not None:
                    result.update(flags(row["benchmark_correct"], responses))
            groups[ds].append(result)
            if len(examples) < example_limit and (
                result.get("benchmark_correct") is False or result.get("missing_titles")
                or scores["failed_searches"] or not scores["search_turns"]
            ):
                examples.append({"outcome": result, "trajectory": row})
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            raise ValueError(f"{ds}/{qid}: {exc}") from exc
    if judgments is not None and not judgments:
        raise ValueError("empty judgments")
    if judgments is not None and judgments.keys() - seen:
        raise ValueError("unmatched judge responses. Check the trajectory version and split.")
    per_dataset = {k: summarize(v, judgments is not None) for k, v in sorted(groups.items())}
    rows = [r for group in groups.values() for r in group]
    overall = macro([v["scores"] for v in per_dataset.values()])
    report = {"questions": len(rows), "datasets": per_dataset, "macro": overall,
              "aggregation": "Equal weight per dataset. Rates use all questions within each dataset."}
    report["qa_groups"] = qa_groups(per_dataset)
    if fmt in ("search-r1", "vt-search", "custom"):
        report["input_format"] = fmt
        if fmt in ("search-r1", "vt-search") or (template and "transcript" in template):
            report["visibility"] = ("Title visibility reconstructed from logged observations. "
                                    "Unlogged returns cannot be recovered.")
    if compare:
        reference, scores = reference_scores()
        if set(groups) != set(reference):
            raise ValueError("comparison requires exactly hotpotqa, 2wiki and musique. Omit --compare-bridge for other sets.")
        for ds, entry in reference.items():
            digest = hashlib.sha256("\n".join(sorted(fingerprints[ds])).encode()).hexdigest()
            if (len(groups[ds]) != entry["n"] or digest != entry["sha256"]
                    or any(r["search_turns"] > 2 for r in groups[ds])):
                raise ValueError(f"{ds}: expected the same 500 questions, annotations and up to two searches")
        report["bridge"] = scores
    if judgments is not None or export is not None:
        report["judge_cases"] = len(seen)
        report["responses"] = len(judgments or {})
    return report, rows, examples
