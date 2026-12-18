"""Offline, two-stage evidence judgments. This module never calls a provider."""
import hashlib
import json
from functools import lru_cache
from pathlib import Path
import random

from .inputs import read_json


def digest(value):
    text = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


def source_spans(passages):
    for passage in passages:
        text = passage["text"]
        start = n = 0
        while start < len(text):
            end = min(len(text), start + 240)
            if end < len(text):
                cut = text.rfind(" ", start + 120, end)
                if cut > start:
                    end = cut
            piece = text[start:end].strip()
            if piece:
                n += 1
                pid = passage["passage_id"]
                yield dict(span_id=f"{pid}_S{n:03d}", passage_id=pid, text=piece)
            start = end


@lru_cache
def protocol(stage):
    root = Path(__file__).with_name("prompts")
    instructions = (root / (stage + ".txt")).read_text(encoding="utf-8")
    schema = json.loads((root / (stage + ".json")).read_text(encoding="utf-8"))
    return instructions, schema


def packet(stage, payload):
    instructions, schema = protocol(stage)
    return dict(stage=stage, case_id=digest(payload), instructions=instructions,
                input=dict(payload, source_spans=list(source_spans(payload["passages"]))),
                schema=schema)


def required_text(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("judging requires nonempty question, references and visible passage text")
    return value


def requests(row):
    question = required_text(row["question"])
    if not isinstance(row["answers"], list) or not row["answers"]:
        raise ValueError("answers must list the accepted references")
    answers = sorted({required_text(x) for x in row["answers"]})
    if type(row["benchmark_correct"]) is not bool:
        raise ValueError("benchmark_correct must be the fixed evaluator's boolean decision")
    history, texts = [], set()
    for i, turn in enumerate(row["searches"]):
        if turn.get("policy_before"):
            history.append(dict(passage_id=f"T{2*i}", source_kind="policy", event_order=2*i,
                                text=required_text(turn["policy_before"])))
        for rank, doc in enumerate(turn["results"], 1):
            if doc["visible"]:
                text = required_text(doc["text"])
                texts.add(text)
                history.append(dict(passage_id=f"E{2*i+1}D{rank}", source_kind="evidence",
                                    event_order=2*i+1, text=text))

    # Match the frozen evidence-only procedure. There is no method, rank or policy text here.
    texts = sorted(texts)
    seed = digest(dict(question=question, answers=answers, texts=texts))
    random.Random(int(seed, 16)).shuffle(texts)
    common = dict(original_question=question, accepted_answers=answers)
    evidence = [dict(passage_id=f"P{i}", text=t) for i, t in enumerate(texts, 1)]
    yield packet("evidence", dict(common, passages=evidence))
    if not row["benchmark_correct"]:
        answer = row["answer"]
        if answer is not None and not isinstance(answer, str):
            raise ValueError("answer must be a string or null")
        valid = row.get("answer_valid", bool(answer and answer.strip()))
        if type(valid) is not bool or (valid and not (answer and answer.strip())):
            raise ValueError("invalid answer_valid flag")
        last = row.get("policy_final", answer)
        if last:
            order = 2 * len(row["searches"])
            history.append(dict(passage_id=f"T{order}", source_kind="policy",
                                event_order=order, text=required_text(last)))
        yield packet("attribution", dict(common, passages=history, final_answer=answer,
                                         parser_final_answer_valid=valid))


def load_judgments(path):
    responses = {}
    for i, record in read_json(path):
        key = record["stage"], record["case_id"]
        if key in responses or not isinstance(record["result"], dict):
            raise ValueError(f"{path}:{i}: duplicate or malformed judgment")
        responses[key] = record["result"]
    return responses


@lru_cache
def validator(stage):
    try:
        from jsonschema import Draft202012Validator
    except ImportError as exc:
        raise ValueError("Install jsonschema to validate judge responses") from exc
    return Draft202012Validator(protocol(stage)[1])


def validate(req, result):
    stage, payload = req["stage"], req["input"]
    issue = next(validator(stage).iter_errors(result), None)
    if issue:
        raise ValueError(f"invalid {stage} result at {issue.json_path}: {issue.message}")
    passages = {p["passage_id"]: p for p in payload["passages"]}
    spans = {s["span_id"]: passages[s["passage_id"]] for s in payload["source_spans"]}

    def cited(citation):
        if citation["span_id"] not in spans:
            raise ValueError("unknown citation span")
        return spans[citation["span_id"]]

    if stage == "evidence":
        facts = result["required_facts"]
        status = result["evidence_status"]
        if not facts or any(f["status"] in ("supported", "conflicting") and not f["quotes"]
                            for f in facts):
            raise ValueError("required facts and supporting/conflicting citations are mandatory")
        for fact in facts:
            for quote in fact["quotes"]:
                cited(quote)
        for quote in result["conflict_quotes"] + result["potential_wrong_entity_quotes"]:
            cited(quote)
        supported = [f["status"] == "supported" for f in facts]
        conflict = result["has_answer_relevant_conflict"]
        if (conflict != bool(result["conflict_quotes"])
                or (result["annotation_issues"] and status != "uncertain")
                or (status == "sufficient" and (not all(supported) or conflict))
                or (status == "sufficient") == bool(result["missing_or_uncertain_reason"].strip())
                or (status == "partial" and not any(supported))
                or (status == "none" and any(supported))):
            raise ValueError("inconsistent evidence judgment")
        return
    misled = result["suspected_misleading"]
    uncertain = result["attribution_uncertain"]
    if (result["final_answer_valid"] != payload["parser_final_answer_valid"]
            or misled != bool(result["adoption_links"])
            or uncertain != bool(result["uncertainty_reason"].strip())
            or (result["reference_relation"] == "uncertain" and not uncertain)
            or (misled and result["reference_relation"] == "equivalent")):
        raise ValueError("inconsistent attribution judgment")
    for link in result["adoption_links"]:
        cue, use = cited(link["evidence_quote"]), cited(link["policy_quote"])
        if (cue["source_kind"] != "evidence" or use["source_kind"] != "policy"
                or cue["event_order"] >= use["event_order"] or not link["explanation"].strip()):
            raise ValueError("adoption requires a cited cue and a later policy passage")


def flags(correct, judgments):
    """Missing responses have unknown labels. Valid 'uncertain' is a distinct status."""
    status = judgments.get("evidence", {}).get("evidence_status")
    misled = judgments.get("attribution", {}).get("suspected_misleading")
    return {
        "evidence_status": status,
        "attribution_uncertain": judgments.get("attribution", {}).get("attribution_uncertain"),
        "missing_error": False if correct else (None if status is None else status in ("partial", "none")),
        "misleading_error": False if correct else misled,
    }
