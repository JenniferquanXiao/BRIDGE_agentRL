"""Frozen document-vector stores used by eta updates."""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

try:
    import faiss
except ModuleNotFoundError:  # pragma: no cover - required for real retrieval runs
    faiss = None
import numpy as np
import torch
import torch.nn.functional as F


SIDECAR_FORMAT = "bilevel-doc-vectors-f32-v1"
SIDECAR_SCHEMA_VERSION = 1
SIDECAR_DTYPE = np.dtype("<f4")
QUICK_FINGERPRINT_BLOCK_BYTES = 1 << 20
QUICK_FINGERPRINT_BLOCKS = 16


def _optional_path(value: str | Path | None) -> Path | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() in {"none", "null"}:
        return None
    return Path(text)


def quick_file_fingerprint(
    path: str | Path,
    *,
    block_bytes: int = QUICK_FINGERPRINT_BLOCK_BYTES,
    blocks: int = QUICK_FINGERPRINT_BLOCKS,
) -> dict[str, Any]:
    """Hash deterministic blocks across a file for cheap runtime pairing checks.

    Full SHA-256 hashes are computed during sidecar preparation. Re-reading a
    60+ GiB index at every trainer start is unnecessary, so runtime validates
    the file size plus evenly spaced head/interior/tail blocks instead.
    """

    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"artifact file not found: {file_path}")
    if block_bytes <= 0 or blocks <= 0:
        raise ValueError("quick fingerprint block_bytes and blocks must be positive")
    size = file_path.stat().st_size
    read_size = min(block_bytes, size)
    if size == 0:
        offsets = [0]
    elif size <= read_size:
        offsets = [0]
    else:
        max_offset = size - read_size
        offsets = sorted({(max_offset * index) // max(1, blocks - 1) for index in range(blocks)})

    digest = hashlib.sha256()
    digest.update(b"bilevel-quick-file-fingerprint-v1\0")
    digest.update(int(size).to_bytes(8, byteorder="little", signed=False))
    digest.update(int(read_size).to_bytes(8, byteorder="little", signed=False))
    with file_path.open("rb") as handle:
        for offset in offsets:
            handle.seek(offset)
            payload = handle.read(read_size)
            if len(payload) != read_size:
                raise OSError(f"short read while fingerprinting {file_path} at offset {offset}")
            digest.update(int(offset).to_bytes(8, byteorder="little", signed=False))
            digest.update(payload)
    return {
        "algorithm": "sha256-sampled-v1",
        "sha256": digest.hexdigest(),
        "bytes": int(size),
        "block_bytes": int(read_size),
        "blocks": len(offsets),
    }


def _validate_quick_fingerprint(path: Path, expected: Any, *, label: str) -> None:
    if not isinstance(expected, dict) or not expected.get("sha256"):
        raise RuntimeError(f"sidecar metadata is missing the {label} quick fingerprint")
    actual = quick_file_fingerprint(
        path,
        block_bytes=int(expected.get("block_bytes", QUICK_FINGERPRINT_BLOCK_BYTES)),
        blocks=int(expected.get("blocks", QUICK_FINGERPRINT_BLOCKS)),
    )
    if int(actual["bytes"]) != int(expected.get("bytes", -1)):
        raise RuntimeError(
            f"{label} size does not match validated sidecar metadata: "
            f"{actual['bytes']} != {expected.get('bytes')}"
        )
    if actual["sha256"] != expected.get("sha256"):
        raise RuntimeError(f"{label} quick fingerprint does not match validated sidecar metadata: {path}")


class FaissDocVectorStore:
    """Read frozen document vectors from FAISS or an exact float32 sidecar."""

    def __init__(
        self,
        index_path: str,
        *,
        use_mmap: bool = False,
        vector_path: str | Path | None = None,
        metadata_path: str | Path | None = None,
        corpus_path: str | Path | None = None,
    ):
        self.index_path = str(index_path)
        self.use_mmap = bool(use_mmap)
        self.vector_path = _optional_path(vector_path)
        self.metadata_path = _optional_path(metadata_path)
        self.corpus_path = _optional_path(corpus_path)
        self.index = None
        self._vectors: np.memmap | None = None
        self._sidecar_metadata: dict[str, Any] | None = None
        self.backend = "faiss_full_load"
        self.rows = 0
        self.dimension = 0

        index_file = Path(index_path)
        if not index_file.is_file():
            raise FileNotFoundError(f"FAISS index not found: {index_path}")

        if self.use_mmap and self.vector_path is not None:
            self._open_sidecar(index_file)
        else:
            if faiss is None:
                raise RuntimeError("faiss is required for bilevel eta document vector reconstruction")
            if self.use_mmap:
                # IO_FLAG_MMAP_IFC (faiss >= 1.11) memory-maps IndexFlatCodes
                # storage. Legacy IO_FLAG_MMAP in faiss 1.10 only handles IVF
                # inverted lists and still full-loads IndexFlat vectors.
                if not hasattr(faiss, "IO_FLAG_MMAP_IFC"):
                    raise RuntimeError(
                        "bilevel_rag.doc_vector_mmap=true requires either a validated "
                        "doc_vector_path sidecar or faiss >= 1.11 with IO_FLAG_MMAP_IFC"
                    )
                self.index = faiss.read_index(self.index_path, faiss.IO_FLAG_MMAP_IFC)
                self.backend = "faiss_mmap_ifc"
            else:
                self.index = faiss.read_index(self.index_path)
            self.rows = int(self.index.ntotal)
            self.dimension = int(self.index.d)

        print(
            f"[bilevel_eta] doc vector store backend={self.backend} "
            f"rows={self.rows} dimension={self.dimension}",
            flush=True,
        )

    def _open_sidecar(self, index_file: Path) -> None:
        assert self.vector_path is not None
        metadata_file = self.metadata_path or Path(f"{self.vector_path}.json")
        if not self.vector_path.is_file():
            raise FileNotFoundError(f"document-vector sidecar not found: {self.vector_path}")
        if not metadata_file.is_file():
            raise FileNotFoundError(f"document-vector sidecar metadata not found: {metadata_file}")
        try:
            metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"failed to read document-vector sidecar metadata: {metadata_file}") from exc

        if metadata.get("schema_version") != SIDECAR_SCHEMA_VERSION:
            raise RuntimeError(
                f"unsupported document-vector sidecar schema: {metadata.get('schema_version')}"
            )
        if metadata.get("format") != SIDECAR_FORMAT:
            raise RuntimeError(f"unsupported document-vector sidecar format: {metadata.get('format')}")
        if metadata.get("dtype") != SIDECAR_DTYPE.str:
            raise RuntimeError(f"document-vector sidecar dtype must be {SIDECAR_DTYPE.str}")
        validation = metadata.get("validation", {})
        if not validation.get("exhaustive_bytewise_equal", False):
            raise RuntimeError("document-vector sidecar lacks exhaustive bytewise FAISS validation")

        rows = int(metadata.get("rows", 0))
        dimension = int(metadata.get("dimension", 0))
        if rows <= 0 or dimension <= 0:
            raise RuntimeError("document-vector sidecar rows and dimension must be positive")
        expected_bytes = rows * dimension * SIDECAR_DTYPE.itemsize
        if self.vector_path.stat().st_size != expected_bytes:
            raise RuntimeError(
                f"document-vector sidecar size mismatch: {self.vector_path.stat().st_size} != {expected_bytes}"
            )

        index_record = metadata.get("faiss_index", {})
        if int(index_record.get("ntotal", -1)) != rows or int(index_record.get("dimension", -1)) != dimension:
            raise RuntimeError("FAISS metadata rows/dimension do not match the document-vector sidecar")
        _validate_quick_fingerprint(index_file, index_record.get("quick_fingerprint"), label="FAISS index")

        vector_record = metadata.get("vectors", {})
        _validate_quick_fingerprint(
            self.vector_path,
            vector_record.get("quick_fingerprint"),
            label="document-vector sidecar",
        )

        corpus_record = metadata.get("corpus")
        if corpus_record is not None:
            if self.corpus_path is None:
                raise RuntimeError(
                    "validated sidecar metadata includes a corpus, but bilevel_rag.corpus_path is unset"
                )
            if int(corpus_record.get("lines", -1)) != rows:
                raise RuntimeError("corpus line count does not match document-vector sidecar rows")
            _validate_quick_fingerprint(
                self.corpus_path,
                corpus_record.get("quick_fingerprint"),
                label="corpus",
            )

        self.metadata_path = metadata_file
        self._sidecar_metadata = metadata
        self._vectors = np.memmap(
            self.vector_path,
            mode="r",
            dtype=SIDECAR_DTYPE,
            shape=(rows, dimension),
        )
        self.backend = "numpy_f32_mmap_sidecar"
        self.rows = rows
        self.dimension = dimension

    def describe(self) -> dict[str, Any]:
        metadata = self._sidecar_metadata or {}
        corpus_metadata = metadata.get("corpus") or {}
        return {
            "backend": self.backend,
            "use_mmap": self.use_mmap,
            "index_path": self.index_path,
            "vector_path": None if self.vector_path is None else str(self.vector_path),
            "metadata_path": None if self.metadata_path is None else str(self.metadata_path),
            "rows": self.rows,
            "dimension": self.dimension,
            "index_sha256": metadata.get("faiss_index", {}).get("sha256"),
            "vector_sha256": metadata.get("vectors", {}).get("sha256"),
            "corpus_sha256": corpus_metadata.get("sha256"),
        }

    @lru_cache(maxsize=200_000)
    def _reconstruct_one(self, faiss_index: int) -> np.ndarray:
        if self.index is None:
            raise RuntimeError("FAISS reconstruction is unavailable for the sidecar backend")
        vec = self.index.reconstruct(int(faiss_index))
        return np.asarray(vec, dtype=np.float32)

    def _gather(self, faiss_indices: list[int]) -> np.ndarray:
        indices = np.asarray(faiss_indices, dtype=np.int64)
        if indices.ndim != 1 or indices.size == 0:
            raise ValueError("faiss_indices must be a non-empty one-dimensional list")
        if np.any(indices < 0) or np.any(indices >= self.rows):
            raise IndexError(f"FAISS index is outside [0, {self.rows})")
        if self._vectors is not None:
            # Advanced indexing returns a writable, contiguous copy. That keeps
            # torch.from_numpy away from the read-only mapping while allocating
            # only the rows needed by the current eta query batch.
            return np.array(self._vectors[indices], dtype=np.float32, order="C", copy=True)
        return np.stack([self._reconstruct_one(int(index)) for index in indices], axis=0)

    def get(self, faiss_indices: list[int], device: torch.device | None = None) -> torch.Tensor:
        tensor = torch.from_numpy(self._gather(faiss_indices))
        if device is not None:
            tensor = tensor.to(device)
        return F.normalize(tensor.float(), dim=-1)

    def get_many(self, faiss_indices: list[list[int]], device: torch.device | None = None) -> torch.Tensor:
        if not faiss_indices:
            return torch.empty(0, 0, 0, device=device) if device is not None else torch.empty(0, 0, 0)
        topk = len(faiss_indices[0])
        if topk == 0 or any(len(row) != topk for row in faiss_indices):
            raise ValueError("faiss_indices must be a non-empty rectangular list")
        flat = [int(index) for row in faiss_indices for index in row]
        vecs = self._gather(flat).reshape(len(faiss_indices), topk, self.dimension)
        tensor = torch.from_numpy(vecs)
        if device is not None:
            tensor = tensor.to(device)
        return F.normalize(tensor.float(), dim=-1)
