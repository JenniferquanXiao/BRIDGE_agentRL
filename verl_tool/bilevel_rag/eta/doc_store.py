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
    def __init__(self, index_path: str, *, use_mmap: bool = False):
        self.index_path = str(index_path)
        self.use_mmap = bool(use_mmap)
        if faiss is None:
            raise RuntimeError("faiss is required for bilevel eta document vector reconstruction")
        if not Path(index_path).exists():
            raise FileNotFoundError(f"FAISS index not found: {index_path}")
        if self.use_mmap:
            # IO_FLAG_MMAP_IFC (faiss >= 1.11) memory-maps the flat storage so only
            # reconstructed pages become resident; the legacy IO_FLAG_MMAP silently
            # full-loads IndexFlat (measured on faiss 1.14.3: open cost +587MB vs +1MB).
            if not hasattr(faiss, "IO_FLAG_MMAP_IFC"):
                raise RuntimeError(
                    "bilevel_rag.doc_vector_mmap=true requires faiss >= 1.11 with IO_FLAG_MMAP_IFC; "
                    "upgrade faiss or set doc_vector_mmap=false"
                )
            self.index = faiss.read_index(self.index_path, faiss.IO_FLAG_MMAP_IFC)
        else:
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

