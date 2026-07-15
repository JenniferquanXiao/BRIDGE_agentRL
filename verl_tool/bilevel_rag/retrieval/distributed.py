"""Exact fan-out and merge for distributed FAISS retrieval shards."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import requests


def merge_shard_results(
    shard_results: list[tuple[np.ndarray, np.ndarray]], topk: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return global top-k from per-shard ``(scores, global_ids)`` arrays."""
    if not shard_results:
        raise ValueError("at least one shard result is required")
    scores = np.concatenate([np.asarray(item[0], dtype=np.float32) for item in shard_results], axis=1)
    indices = np.concatenate([np.asarray(item[1], dtype=np.int64) for item in shard_results], axis=1)
    if scores.shape != indices.shape or scores.ndim != 2:
        raise ValueError(f"invalid shard result shapes: scores={scores.shape}, indices={indices.shape}")

    merged_scores = np.full((scores.shape[0], topk), -np.inf, dtype=np.float32)
    merged_indices = np.full((scores.shape[0], topk), -1, dtype=np.int64)
    for row in range(scores.shape[0]):
        valid = (indices[row] >= 0) & np.isfinite(scores[row])
        row_scores = scores[row, valid]
        row_indices = indices[row, valid]
        # Score descending, then global ID ascending gives deterministic tie handling.
        order = np.lexsort((row_indices, -row_scores))[:topk]
        count = len(order)
        merged_scores[row, :count] = row_scores[order]
        merged_indices[row, :count] = row_indices[order]
    return merged_scores, merged_indices


class ShardSearchClient:
    """Send one embedding batch to every shard concurrently and merge exactly."""

    def __init__(self, urls: list[str], *, timeout: float = 300.0):
        self.urls = [url.rstrip("/") for url in urls]
        if len(self.urls) < 2:
            raise ValueError("distributed retrieval requires at least two shard URLs")
        self.timeout = float(timeout)
        self._executor = ThreadPoolExecutor(max_workers=len(self.urls), thread_name_prefix="faiss-shard")

    def _search_one(self, url: str, payload: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        response = requests.post(f"{url}/search", json=payload, timeout=self.timeout)
        response.raise_for_status()
        result = response.json()
        return np.asarray(result["scores"], dtype=np.float32), np.asarray(result["indices"], dtype=np.int64)

    def search(self, embeddings: np.ndarray, topk: int) -> tuple[np.ndarray, np.ndarray]:
        payload = {"embeddings": np.asarray(embeddings, dtype=np.float32).tolist(), "topk": int(topk)}
        futures = [self._executor.submit(self._search_one, url, payload) for url in self.urls]
        results = [future.result() for future in futures]
        expected_rows = len(embeddings)
        for scores, indices in results:
            if scores.shape != (expected_rows, topk) or indices.shape != scores.shape:
                raise RuntimeError(
                    f"shard returned invalid shapes: scores={scores.shape}, indices={indices.shape}, "
                    f"expected=({expected_rows}, {topk})"
                )
        return merge_shard_results(results, topk)

    def health(self) -> list[dict[str, Any]]:
        def get(url: str) -> dict[str, Any]:
            response = requests.get(f"{url}/health", timeout=self.timeout)
            response.raise_for_status()
            return response.json()

        futures = [self._executor.submit(get, url) for url in self.urls]
        return [future.result() for future in futures]
