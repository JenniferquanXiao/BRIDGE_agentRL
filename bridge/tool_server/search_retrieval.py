"""Bilevel VT-Search retrieval tool.

This is an independent copy of the VT-Search-style retrieval behavior. It returns
the same top-k `<information>` observation while preserving retriever metadata for
the bilevel trainer.
"""

from __future__ import annotations

import logging
import os
from typing import Any
from uuid import uuid4

import regex as re
import requests

logger = logging.getLogger(__name__)


class BilevelSearchRetrievalTool:
    tool_type = "bilevel_search_retrieval"

    def __init__(
        self,
        num_workers: int = 1,
        retriever_url: str = "http://127.0.0.1:8000/retrieve",
        topk: int = 3,
        internal_topk: int | None = None,
    ):
        self.num_workers = num_workers
        self.retriever_url = os.getenv("BILEVEL_RETRIEVER_URL", os.getenv("RETRIEVER_URL", retriever_url))
        self.topk = int(os.getenv("BILEVEL_RETRIEVER_TOPK", os.getenv("RETRIEVER_TOPK", str(topk))))
        # An explicit --internal_topk must win over the environment: the launcher
        # exports INTERNAL_TOPK (the trainer-side schedule base, e.g. 10) into every
        # child process, which used to silently override the recipe's
        # --internal_topk max(INTERNAL_TOPK_VALUES) and pin the candidate pool.
        internal_env = os.getenv("INTERNAL_TOPK", os.getenv("BILEVEL_RETRIEVER_INTERNAL_TOPK"))
        if internal_topk is not None:
            self.internal_topk = int(internal_topk)
            if internal_env is not None and int(internal_env) != self.internal_topk:
                logger.warning(
                    "Ignoring INTERNAL_TOPK env (%s): explicit internal_topk argument (%s) takes precedence",
                    internal_env,
                    self.internal_topk,
                )
        elif internal_env is not None:
            self.internal_topk = int(internal_env)
        else:
            self.internal_topk = self.topk
        if self.internal_topk < self.topk:
            raise ValueError(
                f"internal_topk must be >= topk, got internal_topk={self.internal_topk}, topk={self.topk}"
            )
        self.env_cache: dict[str, dict[str, Any]] = {}
        logger.info(
            "BilevelSearchRetrievalTool URL=%s visible_topk=%s internal_topk=%s",
            self.retriever_url,
            self.topk,
            self.internal_topk,
        )

    def get_usage_inst(self) -> str:
        return "You can search for information by putting your query between <search> and </search> tags."

    def _parse_search_query(self, action: str) -> tuple[str, bool]:
        if "</search>" not in action:
            return "", False
        matches = re.findall(r"<search>(.*?)</search>", action, re.DOTALL)
        if not matches:
            return "", False
        return matches[-1].strip(), True

    def _parse_answer_tags(self, action: str) -> tuple[str, bool]:
        if "</answer>" not in action:
            return "", False
        matches = re.findall(r"<answer>(.*?)</answer>", action, re.DOTALL)
        if not matches:
            return "", False
        return matches[-1].strip(), True

    def parse_action(self, action: str) -> tuple[str, bool]:
        query, valid = self._parse_search_query(action)
        if valid:
            return query, True
        answer, valid = self._parse_answer_tags(action)
        if valid:
            return answer, True
        return "", False

    def get_action_priority(self, action: str, extra_field: dict[str, Any]) -> int:
        if "</search>" in action:
            _, valid = self.parse_action(action)
            if valid:
                return 100
        _, valid = self.parse_action(action)
        return 0 if valid else -1

    def load_env(self, trajectory_id: str) -> dict[str, Any]:
        return self.env_cache.get(
            trajectory_id, {"trajectory_id": trajectory_id, "metadata": {"turns": 0}, "previous_obs": []}
        )

    def save_env(self, trajectory_id: str, env: dict[str, Any]) -> None:
        self.env_cache[trajectory_id] = env

    def update_env(
        self,
        trajectory_id: str,
        env: dict[str, Any],
        action: str,
        is_valid: bool,
        extra_field: dict[str, Any],
        observation: Any,
    ) -> None:
        env["metadata"]["turns"] += 1
        env["previous_obs"].append(
            {"action": action, "is_valid": is_valid, "observation": observation, "extra_field": extra_field}
        )

    def maybe_cleanup_env(self, trajectory_ids, actions, extra_fields) -> None:
        for trajectory_id, extra_field in zip(trajectory_ids, extra_fields, strict=True):
            if extra_field.get("is_last_step", False):
                self.env_cache.pop(trajectory_id, None)

    def get_observations(self, trajectory_ids, actions, extra_fields):
        results = [
            self.conduct_action(tid, action, extra)
            for tid, action, extra in zip(trajectory_ids, actions, extra_fields, strict=True)
        ]
        observations, dones, valids = zip(*results, strict=True)
        self.maybe_cleanup_env(trajectory_ids, actions, extra_fields)
        return list(observations), list(dones), list(valids)

    def conduct_action(self, trajectory_id: str, action: str, extra_field: dict[str, Any]):
        parsed_query, is_valid = self._parse_search_query(action)
        env = self.load_env(trajectory_id)
        if not is_valid:
            _, is_answer = self._parse_answer_tags(action)
            observation = {"obs": "", "reward": None, "bilevel_events": []}
            done = bool(is_answer)
            valid = False
        else:
            try:
                search_results = self._batch_search([parsed_query])[0]
                visible_results = search_results[: self.topk]
                formatted_results = self._passages2string(visible_results)
                obs_text = f"\n\n<information>{formatted_results.strip()}</information>\n\n"
                event = self._build_event(
                    trajectory_id=trajectory_id,
                    query=parsed_query,
                    action=action,
                    extra_field=extra_field,
                    retrieval_result=search_results,
                    turn_id=env["metadata"]["turns"],
                )
                observation = {"obs": obs_text, "reward": None, "bilevel_events": [event]}
                done = False
                valid = True
            except Exception as exc:
                logger.error("Bilevel search error for trajectory %s: %s", trajectory_id, exc)
                observation = {
                    "obs": "\n\n<information>Search temporarily unavailable</information>\n\n",
                    "reward": None,
                    "bilevel_events": [],
                    "error": str(exc),
                }
                done = False
                valid = False
        self.update_env(trajectory_id, env, parsed_query, is_valid, extra_field, observation)
        self.save_env(trajectory_id, env)
        return observation, done, valid

    def _batch_search(self, queries: list[str]) -> list[list[dict[str, Any]]]:
        payload = {"queries": queries, "topk": self.internal_topk, "return_scores": True}
        timeout = int(os.getenv("RETRIEVER_TIMEOUT", "120"))
        response = requests.post(self.retriever_url, json=payload, timeout=timeout)
        response.raise_for_status()
        return response.json()["result"]

    def _passages2string(self, retrieval_result: list[dict[str, Any]]) -> str:
        output = ""
        for idx, item in enumerate(retrieval_result):
            doc = item.get("document", item)
            content = str(item.get("contents", doc.get("contents", "")))
            title = content.split("\n")[0] if content else "No title"
            text = "\n".join(content.split("\n")[1:]) if content else "No content"
            output += f"Doc {idx + 1}(Title: {title}) {text}\n"
        return output

    def _build_event(
        self,
        *,
        trajectory_id: str,
        query: str,
        action: str,
        extra_field: dict[str, Any],
        retrieval_result: list[dict[str, Any]],
        turn_id: int,
    ) -> dict[str, Any]:
        contents = [
            str(item.get("contents", item.get("document", {}).get("contents", "")))
            for item in retrieval_result
        ]
        question = extra_field.get("question", "")
        if not question and isinstance(extra_field.get("tools_kwargs"), dict):
            question = (
                extra_field["tools_kwargs"].get("search", {}).get("create_kwargs", {}).get("question", "")
            )
        gold_answers = extra_field.get("ground_truth")
        if gold_answers is None and isinstance(extra_field.get("tools_kwargs"), dict):
            gold_answers = (
                extra_field["tools_kwargs"].get("search", {}).get("create_kwargs", {}).get("ground_truth")
            )
        return {
            "event_id": f"{trajectory_id}:{turn_id}:{uuid4().hex[:8]}",
            "trajectory_id": trajectory_id,
            "turn_id": turn_id,
            "query": query,
            "action": action,
            "prefix_text": extra_field.get("bilevel_prefix_text", ""),
            "question": question,
            "gold_answers": gold_answers,
            "selected_rank": 0,
            "visible_topk": self.topk,
            "internal_topk": self.internal_topk,
            "doc_ids": [str(item.get("doc_id", f"rank:{idx}")) for idx, item in enumerate(retrieval_result)],
            "faiss_indices": [int(item.get("faiss_index", idx)) for idx, item in enumerate(retrieval_result)],
            "contents": contents,
            "scores": [float(item.get("score", 0.0)) for item in retrieval_result],
            "old_logprobs": [float(item.get("retriever_logprob", 0.0)) for item in retrieval_result],
        }
