"""Select the BRIDGE reference questions from local title-annotated records."""
import argparse
import csv
import json
from pathlib import Path

from .evidence_coverage import annotation_titles, question_hash
from .inputs import key, read_json


def select(path, default=None):
    with Path(__file__).with_name("cohort.csv").open(encoding="utf-8") as f:
        needed = {(r["dataset"], r["sha256"]) for r in csv.DictReader(f)}
    found = {}
    for n, row in read_json(path):
        ds, qid = key(row, default)
        if ds not in {"2wiki", "hotpotqa", "musique"}:
            continue
        gold = annotation_titles(row)
        if not gold or not isinstance(row.get("question"), str):
            raise ValueError(f"missing question or support at record {n}")
        lookup = ds, question_hash(row["question"], gold)
        if lookup in needed:
            if lookup in found:
                raise ValueError(f"ambiguous cohort match at record {n}")
            found[lookup] = dict(id=qid, dataset=ds, question=row["question"],
                                 supporting_titles=sorted(gold))
    if needed - found.keys():
        raise ValueError(f"{len(needed) - len(found)} missing matches. Check the question text and titles.")
    return [found[k] for k in sorted(found)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    try:
        rows = select(args.annotations)
        with open(args.output, "x", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
