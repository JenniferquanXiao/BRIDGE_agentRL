"""Frozen FAISS document-vector cache used by eta updates."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

try:
    import faiss
except ModuleNotFoundError:  # pragma: no cover - required for real retrieval runs
    faiss = None
import numpy as np
import torch
import torch.nn.functional as F


class FaissDocVectorStore:
    def __init__(self, index_path: str):
        self.index_path = str(index_path)
        if faiss is None:
            raise RuntimeError("faiss is required for bilevel eta document vector reconstruction")
        if not Path(index_path).exists():
            raise FileNotFoundError(f"FAISS index not found: {index_path}")
        self.index = faiss.read_index(self.index_path)

    @lru_cache(maxsize=200_000)
    def _reconstruct_one(self, faiss_index: int) -> np.ndarray:
        vec = self.index.reconstruct(int(faiss_index))
        return np.asarray(vec, dtype=np.float32)

    def get(self, faiss_indices: list[int], device: torch.device | None = None) -> torch.Tensor:
        vecs = np.stack([self._reconstruct_one(int(idx)) for idx in faiss_indices], axis=0)
        tensor = torch.from_numpy(vecs)
        if device is not None:
            tensor = tensor.to(device)
        return F.normalize(tensor.float(), dim=-1)

    def get_many(self, faiss_indices: list[list[int]], device: torch.device | None = None) -> torch.Tensor:
        if not faiss_indices:
            return torch.empty(0, 0, 0, device=device) if device is not None else torch.empty(0, 0, 0)
        topk = len(faiss_indices[0])
        if topk == 0 or any(len(row) != topk for row in faiss_indices):
            raise ValueError("faiss_indices must be a non-empty rectangular list")
        flat = [int(idx) for row in faiss_indices for idx in row]
        vecs = np.stack([self._reconstruct_one(idx) for idx in flat], axis=0)
        vecs = vecs.reshape(len(faiss_indices), topk, -1)
        tensor = torch.from_numpy(vecs)
        if device is not None:
            tensor = tensor.to(device)
        return F.normalize(tensor.float(), dim=-1)

