"""Translate complete search traces to BRIDGE-Eval records without running user code."""

import json
import re
from pathlib import Path

from .evidence_coverage import title_key

FORMATS = ("jsonl", "bridge", "search-r1", "vt-search", "custom")
FIELDS = {
    "id",
    "dataset",
    "question",
    "supporting_titles",
    "supporting_facts",
    "paragraphs",
    "answer",
    "answers",
    "answer_valid",
    "benchmark_correct",
    "policy_final",
}
TAGS = {k: (f"<{k}>", f"</{k}>") for k in ("search", "information", "answer")}
HEADER = re.compile(r"(?m)^[ \t]*(?:Doc|Document)\s*(\d+)[ \t]*\(Title:[ \t]*")


def _passages(body, markers=None):
    """Read ranked headers, allowing parenthesized Wikipedia titles and quoted corpus titles."""
    body = body.strip()
    if not body:
        return []
    if markers:
        start, stop = markers
        parts = body.split(start)
        if len(parts) == 1:
            raise ValueError("no matching title marker in observation")
        docs = []
        for part in parts[1:]:
            title, sep, text = part.partition(stop)
            if not sep or stop in text:
                raise ValueError("incomplete title marker")
            docs.append({"title": title.strip(), "visible": True, "text": text.strip()})
        return docs
    headers = list(HEADER.finditer(body))
    if not headers or headers[0].start():
        raise ValueError("expected numbered Doc 1(Title: ...) headers, or use a custom template")
    docs = []
    for rank, header in enumerate(headers, 1):
        if int(header[1]) != rank:
            raise ValueError("document ranks must start at 1 and be consecutive")
        part = body[header.end() : headers[rank].start() if rank < len(headers) else None]
        end = part.find('")') + 1 if part.startswith('"') else -1
        if end == -1:
            depth = 0
            for pos, char in enumerate(part):
                if char == "\n":
                    break
                if char == ")" and not depth:
                    end = pos
                    break
                depth += (char == "(") - (char == ")")
        if end <= 0 or "\n" in part[:end]:
            raise ValueError("incomplete document title header")
        title = part[:end].strip().strip('"')
        docs.append({"title": title, "text": part[end + 1 :].strip(), "visible": True})
    return docs


def _tagged(output, tags, events=None):
    """Separate model text from observations before looking for queries or final answers."""
    if not isinstance(output, str) or not output.strip():
        raise ValueError("expected a nonempty generated transcript without the input prompt")
    start, stop = tags["information"]
    search, close = tags["search"]
    answer, finish = tags["answer"]
    turns = []
    if events is not None:
        if not isinstance(events, list):
            raise ValueError("tool_interact_info must be a list")
        # Remove known failed actions from policy text before aligning successful interactions.
        # Keep each failure in its original position for the search-count denominator.
        cursor = 0
        for event in events:
            if search not in (event.get("action") or ""):
                continue
            action = event["action"]
            pos = output.find(action, cursor)
            if pos < 0:
                if _failed(event):
                    raise ValueError("failed VT-Search action missing from output")
                continue
            cursor = pos + len(action)
            if _failed(event):
                output = output[:pos] + output[cursor:]
                cursor = pos
    while start in output:
        policy, _, remainder = output.partition(start)
        body, sep, output = remainder.partition(stop)
        if not sep or start in body or stop in policy:
            raise ValueError("unpaired information tags")
        before, op, tail = policy.partition(search)
        query, cl, after = tail.partition(close)
        if not op or not cl or search in tail or close in before + after or not query.strip():
            raise ValueError("each observation must follow exactly one search")
        turns.append(
            {
                "query": query.strip(),
                "policy_before": policy.strip(),
                "results": _passages(body, tags.get("title")),
            }
        )
    if stop in output or search in output or close in output:
        raise ValueError(
            "unpaired search or observation. Supply complete traces or explicit failed turns."
        )
    if not turns and answer not in output and not (events and any(_failed(e) for e in events)):
        raise ValueError("no recognized tags. Use a custom template or searches=[] for a direct answer.")
    last = output.rpartition(answer)[2]
    value, sep, _ = last.partition(finish)
    valid = output.count(answer) == output.count(finish) == 1 and bool(sep and value.strip())
    return {
        "searches": turns,
        "policy_final": output.strip(),
        "answer": value.strip() if valid else None,
        "answer_valid": valid,
    }


def _failed(event):
    return event.get("error") or event.get("success") == 0 or event.get("valid_action") == 0


def _vt_events(events, observed):
    """Use actual tool returns for Hit@3. Only count title headers present in the model trace as seen."""
    turns = []
    visible = iter(observed)
    for event in events:
        action = event.get("action") or ""
        if "<search>" not in action:
            continue
        queries = re.findall(r"<search>(.*?)</search>", action, re.DOTALL)
        if len(queries) != 1 or not queries[0].strip():
            raise ValueError("expected one query per VT-Search action")
        query = queries[0].strip()
        if _failed(event):
            turns.append({"query": query, "failed": True, "results": [], "policy_before": action})
            continue
        shown = next(visible, None)
        if shown is None or title_key(shown["query"]) != title_key(query):
            raise ValueError("VT-Search action and visible query differ")
        obs = event["obs"].strip()
        docs = _passages(obs.removeprefix("<information>").removesuffix("</information>"))
        if len(shown["results"]) > len(docs):
            raise ValueError("more visible documents than returned")
        for i, doc in enumerate(docs):
            if i >= len(shown["results"]):
                docs[i] = {"title": doc["title"], "visible": False}
            elif title_key(doc["title"]) != title_key(shown["results"][i]["title"]):
                raise ValueError("VT-Search returned and visible title ranks differ")
            else:
                docs[i] = shown["results"][i]
        turns.append(dict(shown, results=docs))
    if next(visible, None) is not None:
        raise ValueError("observation without a corresponding VT-Search action")
    return turns


def search_record(row, fmt):
    """Accept flat generation dumps or a VT export wrapped with question metadata."""
    trace = row.get("original_trace", row)
    identity = row.get("identity", {})
    item = {k: trace[k] for k in FIELDS if k in trace}
    for key, sources in {
        "id": ("question_id", "_id", "qid"),
        "dataset": ("data_source",),
        "supporting_titles": ("gold_support_titles",),
        "answers": ("accepted_answers",),
    }.items():
        for src in (identity, row, trace):
            for field in (key, *sources):
                if field == "gold_support_titles" and src.get(field) == []:
                    continue
                if field in src and src[field] is not None:
                    item[key] = src[field]
                    break
            else:
                continue
            break
    if "question" in identity:
        item["question"] = identity["question"]
    output = next((trace[k] for k in ("output", "response", "trajectory") if k in trace), None)
    if output is None:
        raise ValueError("expected an output, response or trajectory string")
    events = trace.get("tool_interact_info") if fmt == "vt-search" else None
    item.update(_tagged(output, TAGS, events))
    if events is not None:
        item["searches"] = _vt_events(events, item["searches"])
    return item


def _get(obj, path):
    if isinstance(path, bool):
        return path
    if path == "$":
        return obj
    for key in path.split("."):
        if not isinstance(obj, dict) or key not in obj:
            raise ValueError(f"missing template path {path!r} at {key!r}")
        obj = obj[key]
    return obj


def _array(obj, path):
    items = _get(obj, path)
    if not isinstance(items, list):
        raise ValueError(f"template path {path!r} must select an array")
    return items


def _fields(mapping, keys, required=()):
    if not isinstance(mapping, dict) or mapping.keys() - keys or set(required) - mapping.keys():
        raise ValueError(f"expected template fields from {sorted(keys)}, required {list(required)}")
    for key, path in mapping.items():
        if key == "visible" and type(path) is bool:
            continue
        if not isinstance(path, str) or not all(path.split(".")):
            raise ValueError(f"invalid field path for {key}")
    return lambda obj: {k: _get(obj, path) for k, path in mapping.items()}


def load_template(template):
    """Accept a JSON file or an in-memory template."""
    if isinstance(template, (str, Path)):
        template = json.loads(Path(template).read_text(encoding="utf-8"))
    if not isinstance(template, dict):
        raise ValueError("supply a JSON object for --template")
    return template


def custom_adapter(template):
    """Compile one JSON template, using paths relative to each record level."""
    template = load_template(template)
    record = _fields(template.get("record"), FIELDS, ("id",))
    if "transcript" in template:
        if template.keys() - {"record", "transcript", "tags"}:
            raise ValueError("use record, transcript and tags for a text template")
        text = _fields({"output": template["transcript"]}, {"output"})
        tags = template.get("tags", {})
        if not isinstance(tags, dict) or tags.keys() - (TAGS.keys() | {"title"}):
            raise ValueError("tags accepts search, information, answer and title")
        for pair in tags.values():
            if (
                not isinstance(pair, list)
                or len(pair) != 2
                or pair[0] == pair[1]
                or not all(isinstance(t, str) and t for t in pair)
            ):
                raise ValueError("each tag requires distinct opening and closing strings")
        markers = {**TAGS, **tags}
        if len({t for pair in markers.values() for t in pair}) != 2 * len(markers):
            raise ValueError("tag markers must be distinct")
        return lambda obj: {**record(obj), **_tagged(text(obj)["output"], markers)}

    if template.keys() - {"record", "searches", "turn", "results", "document"}:
        raise ValueError("use record, searches, turn, results and document for a structured template")
    _fields({k: template.get(k) for k in ("searches", "results")}, {"searches", "results"})
    turn = _fields(template.get("turn", {}), {"query", "failed", "policy_before"})
    document = _fields(template.get("document"), {"title", "visible", "text"}, ("title", "visible"))

    def convert(obj):
        item = record(obj)
        item["searches"] = [
            dict(turn(event), results=[document(doc) for doc in _array(event, template["results"])])
            for event in _array(obj, template["searches"])
        ]
        return item

    return convert
