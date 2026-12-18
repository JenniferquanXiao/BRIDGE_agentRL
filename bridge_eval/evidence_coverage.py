"""BRIDGE title metrics. Rank is the position in the returned list."""
import hashlib
import html
import json
import re
import unicodedata


def title_key(text):
    if not isinstance(text, str):
        raise ValueError("expected a title string")
    text = html.unescape(text.strip().strip('"'))
    key = unicodedata.normalize("NFKC", text).replace("_", " ")
    key = re.sub(r"\s+", " ", key).strip().casefold()
    if not key:
        raise ValueError("empty title")
    return key


def annotation_titles(row):
    """Accept a flat list, HotpotQA/2Wiki pairs, or MuSiQue paragraphs."""
    if "supporting_titles" in row:
        titles = row["supporting_titles"]
    elif "supporting_facts" in row:
        facts = row["supporting_facts"]
        if isinstance(facts, dict):
            titles = facts["title"]
        else:
            if not isinstance(facts, list) or any(
                not isinstance(pair, list) or len(pair) != 2 for pair in facts
            ):
                raise ValueError("expected supporting_facts as [title, sentence_index] pairs")
            titles = [pair[0] for pair in facts]
    elif "paragraphs" in row:
        paragraphs = row["paragraphs"]
        if not isinstance(paragraphs, list) or any(
            type(p["is_supporting"]) is not bool for p in paragraphs
        ):
            raise ValueError("each paragraph needs a boolean is_supporting")
        titles = [p["title"] for p in paragraphs if p["is_supporting"]]
    else:
        return None
    if not isinstance(titles, list) or not titles:
        raise ValueError("supporting titles must be a nonempty list")
    return {title_key(t) for t in titles}


def question_hash(question, gold):
    """Fingerprint the question and normalized annotation without distributing either."""
    payload = json.dumps([question, sorted(gold)], ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def score_searches(searches, gold):
    if not isinstance(searches, list):
        raise ValueError("searches must be a list, including [] for no search")
    first, seen, gains, failures = set(), set(), [], 0
    for i, turn in enumerate(searches):
        docs = turn["results"]
        if not isinstance(docs, list) or len(docs) > 3:
            raise ValueError("supply up to three returned results per search, in rank order")
        failed = turn.get("failed", False)
        if type(failed) is not bool or (failed and docs):
            raise ValueError("failed searches must have failed=true and empty results")
        failures += int(failed)
        visible = set()
        for doc in docs:
            key = title_key(doc["title"])
            if type(doc["visible"]) is not bool:
                raise ValueError("visible must be a boolean for each result")
            if i == 0:
                first.add(key)
            if doc["visible"]:
                visible.add(key)
        if gold:
            gains.append(sorted((visible - seen) & gold))
        seen.update(visible)

    result = {"search_turns": len(searches), "failed_searches": failures}
    if gold:
        result.update(
            first_hit_at_3=bool(first & gold),
            any_search_hit=bool(seen & gold),
            complete_coverage=gold <= seen,
            new_support_by_turn=gains,
            missing_titles=sorted(gold - seen),
        )
    return result
