"""Load trajectory JSONL, with optional annotations or aligned BRIDGE traces."""
import gzip
import json
import re
from pathlib import Path

from .adapters import FORMATS, custom_adapter, search_record
from .evidence_coverage import annotation_titles, title_key


def read_json(path):
    open_text = gzip.open if str(path).endswith(".gz") else open
    with open_text(path, "rt", encoding="utf-8") as stream:
        if str(path).removesuffix(".gz").endswith(".json"):
            data = json.load(stream)
            if not isinstance(data, list):
                raise ValueError(f"{path} must contain a JSON array")
            yield from enumerate(data, 1)
        else:
            for n, line in enumerate(stream, 1):
                if line.strip():
                    try:
                        yield n, json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise ValueError(f"{path}:{n}: {exc}") from exc


def dataset_name(name):
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError("supply a dataset name on every record or with --dataset")
    name = name.lower().removeprefix("searchr1_")
    return {"2wikimultihopqa": "2wiki"}.get(name, name)


def key(row, default):
    if not isinstance(row, dict):
        raise ValueError("expected a JSON object")
    ds = dataset_name(row.get("dataset", default))
    if default and ds != dataset_name(default):
        raise ValueError(f"dataset {ds} disagrees with --dataset {default}")
    qid = row.get("id", row.get("_id"))
    if type(qid) not in (int, str) or not str(qid).strip():
        raise ValueError("missing or invalid id")
    return ds, str(qid)


def load_annotations(path, default):
    if not path:
        return None
    result = {}
    for i, row in read_json(path):
        try:
            k = key(row, default)
            gold = annotation_titles(row)
            if k in result or not gold:
                raise ValueError(f"duplicate or unannotated key {k}")
            result[k] = gold, row.get("question")
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"{path}:{i}: {exc}") from exc
    if not result:
        raise ValueError("empty annotation file")
    return result


def add_consumed_text(turn, observation, output, cursor):
    """Recover verbatim snippets from the observation that preceded generation."""
    at = output.find(observation, cursor)
    if at < 0:
        raise ValueError("consumed observation missing from chronological trace")
    turn["policy_before"] = output[cursor:at].strip()
    body = re.sub(r"^\s*<information>", "", observation)
    body = re.sub(r"</information>\s*(?:\.\.\.\(truncated\))?\s*$", "", body)
    body = re.sub(r"\.\.\.\(truncated\)\s*$", "", body)
    passages = [p.strip() for p in re.split(r"(?:\A|\n)Doc [0-9]+\(", body) if p.strip()]
    visible = [doc for doc in turn["results"] if doc["visible"]]
    if len(visible) != len(passages):
        raise ValueError("cannot align the visible passages to complete headers for judging")
    for doc, passage in zip(visible, passages):
        doc["text"] = passage
    return at + len(observation)


def aligned(row, judging=False):
    """Read the instrumented BRIDGE evaluation format. Never infer exposure from candidates."""
    identity = row["identity"]
    trace = row["original_trace"]
    result = {"id": identity["question_id"], "dataset": identity["dataset"],
                  "question": identity["question"], "searches": []}
    if identity["gold_support_titles"]:
        result["supporting_titles"] = identity["gold_support_titles"]
    cursor = 0
    for event in trace["tool_interact_info"]:
        action = event.get("action") or ""
        if "<search>" not in action:
            continue
        failed = bool(event.get("error") or event.get("success") is False or event.get("valid_action") == 0)
        turn = {"results": [], "failed": failed}
        result["searches"].append(turn)
        if failed:
            continue
        queries = re.findall(r"<search>(.*?)</search>", action, re.DOTALL)
        meta, = event["bilevel_events"]
        if (not queries or not queries[-1].strip() or queries[-1].strip() != meta["query"]
                or meta.get("implicit_slate") or meta["visible_topk"] != 3 or len(meta["contents"]) < 3):
            raise ValueError("expected a deterministic top-three search with matching query")
        turn["query"] = meta["query"]
        if "rebuttal_visible_observation" not in event:
            raise ValueError("missing visibility metadata, supply standard JSONL instead")
        text = event["rebuttal_visible_observation"] or ""
        context = event.get("rebuttal_next_generation_context")
        if text and context and text not in context:
            raise ValueError("observation differs from next context")
        shown = title_key(text) if text.strip() and context else ""
        for rank, content in enumerate(meta["contents"][:3], 1):
            title = content.split("\n", 1)[0]
            header = title_key(f"Doc {rank}(Title: {title})")
            turn["results"].append({"title": title, "visible": header in shown})
        if judging and shown:
            cursor = add_consumed_text(turn, text, trace["output"], cursor)
    if judging:
        if trace["score"] not in (0, 1):
            raise ValueError("the aligned adapter requires binary benchmark EM")
        output = trace["output"]
        answers = re.findall(r"<answer>(.*?)</answer>", output, re.DOTALL)
        answer = answers[-1].strip() if answers else None
        tags = max(output.count("<answer>"), output.count("</answer>"))
        result.update(answers=identity["accepted_answers"], benchmark_correct=bool(trace["score"]),
                      answer=answer, answer_valid=bool(answer and 0 < tags <= 10),
                      policy_final=output[cursor:].strip())
    return result


def records(path, default=None, annotations=None, fmt="jsonl", judging=False, template=None):
    if fmt not in FORMATS:
        raise ValueError(f"unknown input format {fmt!r}")
    if (fmt == "custom") != (template is not None):
        raise ValueError("use --template and --format custom together")
    convert = custom_adapter(template) if fmt == "custom" else None
    lookup = load_annotations(annotations, default)
    seen = set()
    for n, row in read_json(path):
        try:
            if fmt == "bridge":
                row = aligned(row, judging)
            elif fmt in ("search-r1", "vt-search"):
                row = search_record(row, fmt)
                if "id" not in row:
                    if lookup is not None:
                        raise ValueError("add a stable question id before joining annotations")
                    row["id"] = f"line-{n}"
            elif convert:
                row = convert(row)
            k = key(row, default)
            if k in seen:
                raise ValueError(f"duplicate prediction {k}")
            seen.add(k)
            gold = annotation_titles(row)
            if lookup is not None:
                if k not in lookup:
                    raise ValueError(f"no annotation for {k}")
                expected, question = lookup[k]
                if gold is not None and gold != expected:
                    raise ValueError(f"conflicting annotations for {k}")
                if question is not None and "question" in row and row["question"] != question:
                    raise ValueError(f"question mismatch for {k}")
                if question is not None:
                    row["question"] = question
                gold = expected
            if "question" in row and not isinstance(row["question"], str):
                raise ValueError("question must be a string")
            yield k, row, gold
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            raise ValueError(f"{Path(path).name}:{n}: {exc}") from exc
    if not seen:
        raise ValueError("empty predictions")
    if lookup is not None and len(lookup) != len(seen):
        raise ValueError(f"{len(lookup) - len(seen)} annotations lack predictions. Supply the exact evaluation split.")
