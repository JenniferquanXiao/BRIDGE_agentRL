"""Recompute strict exact match from a complete validation JSONL on CPU."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

from common import ROOT
from prepare import EVAL_COUNTS

sys.path.insert(0, str(ROOT))
from bridge.scoring import em_check, extract_solution

MULTIHOP = ["hotpotqa", "2wikimultihopqa", "musique", "bamboogle"]


def summarize(rows, expected):
    counts, hits = Counter(), Counter()
    for row in rows:
        task = row["data_source"]
        counts[task] += 1
        answer = extract_solution(row["output"])
        refs = row["gts"]
        if isinstance(refs, dict):
            refs = refs["target"]
        if not refs:
            raise ValueError("Missing reference answers")
        hits[task] += 0 if answer is None else em_check(answer, refs)
    if counts != expected:
        raise ValueError(f"Dataset counts do not match this evaluation suite: {dict(counts)}")
    scores = {task: 100 * hits[task] / counts[task] for task in expected}
    return {
        **scores,
        "multi_hop": sum(scores[t] for t in MULTIHOP) / len(MULTIHOP),
        "macro": sum(scores.values()) / len(scores),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--smoke", action="store_true", help="Expect two examples per dataset")
    args = parser.parse_args()
    expected = dict.fromkeys(EVAL_COUNTS, 2) if args.smoke else EVAL_COUNTS
    for path in args.files:
        with path.open() as handle:
            scores = summarize((json.loads(line) for line in handle), expected)
        print(path, json.dumps({k: round(v, 4) for k, v in scores.items()}))


if __name__ == "__main__":
    main()
