"""MIRAGE multiple-choice validation helpers."""

from __future__ import annotations

import re
from collections.abc import Mapping

MIRAGE_SOURCE_PREFIX = "searchR1_mirage_"
_ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.IGNORECASE | re.DOTALL)


def is_mirage_source(data_source: object) -> bool:
    return str(data_source).startswith(MIRAGE_SOURCE_PREFIX)


def _normalize(text: object) -> str:
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", str(text).lower()).split())


def _targets(ground_truth: object) -> list[str]:
    if isinstance(ground_truth, Mapping):
        ground_truth = ground_truth.get("target", [])
    if isinstance(ground_truth, str):
        return [ground_truth]
    try:
        return [str(value) for value in ground_truth]
    except TypeError:
        return []


def _options(prompt: str) -> dict[str, str]:
    block = prompt.rsplit("\nOptions:\n", 1)[-1]
    return {
        match.group(1).upper(): match.group(2).strip()
        for match in re.finditer(r"(?m)^\s*([A-Z])\s*:\s*(.+?)\s*$", block)
    }


def _prediction(answer: str, options: dict[str, str]) -> str | None:
    patterns = (
        r"^\s*(?:option\s+)?([A-Z])(?:\s*[:.)-]|\s*$)",
        r"\b(?:correct\s+)?answer\s*(?:is|:)\s*(?:option\s+)?([A-Z])\b",
        r"\boption\s+([A-Z])\b",
    )
    for pattern in patterns:
        match = re.search(pattern, answer, re.IGNORECASE)
        if match and match.group(1).upper() in options:
            return match.group(1).upper()

    normalized_answer = _normalize(answer)
    matches = []
    for key, text in options.items():
        normalized_option = _normalize(text)
        if normalized_option and (
            normalized_answer == normalized_option
            or (len(normalized_option) >= 12 and normalized_option in normalized_answer)
        ):
            matches.append(key)
    return matches[0] if len(matches) == 1 else None


def mirage_choice_accuracy(output: str, prompt: str, ground_truth: object) -> float:
    """Score a MIRAGE response by option key; malformed responses score zero."""
    answers = _ANSWER_RE.findall(output)
    options = _options(prompt)
    gold = {
        match.group(1).upper()
        for target in _targets(ground_truth)
        if (match := re.match(r"\s*([A-Z])\s*:", target))
    }
    if not answers or not options or not gold:
        return 0.0
    return float(_prediction(answers[-1].strip(), options) in gold)
