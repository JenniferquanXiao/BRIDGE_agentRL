"""Command line entry point for BRIDGE-Eval-Toolkit."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .failure_analysis import load_judgments
from .metrics import evaluate
from .visualization import figure, table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="new or empty directory")
    parser.add_argument("--dataset", help="dataset for a single split, unless in each record")
    parser.add_argument("--annotations", type=Path, help="matching annotated JSONL or JSON array")
    parser.add_argument("--format", choices=["jsonl", "bridge"], default="jsonl",
                        help="use bridge only for instrumented, aligned evaluation traces")
    parser.add_argument("--compare-bridge", action="store_true",
                        help="compare the verified three-dataset cohort under the same search settings")
    parser.add_argument("--examples", type=int, default=10, help="max example traces to save, 0 to disable")
    judge = parser.add_mutually_exclusive_group()
    judge.add_argument("--export-judge", action="store_true", help="prepare offline judge inputs")
    judge.add_argument("--judgments", type=Path, help="validate and score offline judge responses")
    args = parser.parse_args()
    if args.examples < 0:
        parser.error("--examples must be nonnegative")
    out = args.output
    try:
        if out.exists() and (not out.is_dir() or any(out.iterdir())):
            raise ValueError("choose a new or empty --output directory")
        out.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=out.parent) as work:
            staging = Path(work)
            if args.judgments:
                judgments = load_judgments(args.judgments)
            else:
                judgments = None
            with (staging / "requests.jsonl").open("w", encoding="utf-8") as stream:
                report, rows, examples = evaluate(
                    args.predictions, dataset=args.dataset, annotations=args.annotations,
                    fmt=args.format, judgments=judgments, export=stream if args.export_judge else None,
                    compare=args.compare_bridge, example_limit=args.examples,
                )
            if not args.export_judge:
                (staging / "requests.jsonl").unlink()
            summary = table(report)
            (staging / "table.md").write_text(summary, encoding="utf-8")
            (staging / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            (staging / "evidence.svg").write_text(figure(report), encoding="utf-8")
            for name, data in [("outcomes", rows), ("examples", examples)]:
                with (staging / (name + ".jsonl")).open("w", encoding="utf-8") as stream:
                    for item in data:
                        stream.write(json.dumps(item, ensure_ascii=False) + "\n")
            staging.replace(out)
        print(summary, end="")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
