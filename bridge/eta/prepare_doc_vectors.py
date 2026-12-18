"""Build and exhaustively validate an exact float32 mmap sidecar for eta.

The sidecar is derived from the vectors returned by the source FAISS index,
not by re-embedding the corpus. Metadata is published atomically only after
every reconstructed vector is bytewise identical to the persisted sidecar.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np

from bridge.eta.doc_store import (
    SIDECAR_DTYPE,
    SIDECAR_FORMAT,
    SIDECAR_SCHEMA_VERSION,
    faiss,
    quick_file_fingerprint,
)


def _sha256_file(path: Path, *, chunk_bytes: int = 8 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_bytes)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _hash_and_count_lines(path: Path, *, chunk_bytes: int = 8 << 20) -> tuple[str, int]:
    digest = hashlib.sha256()
    lines = 0
    last_byte = b""
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_bytes)
            if not chunk:
                break
            digest.update(chunk)
            lines += chunk.count(b"\n")
            last_byte = chunk[-1:]
    if path.stat().st_size > 0 and last_byte != b"\n":
        lines += 1
    return digest.hexdigest(), lines


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    partial = path.with_name(f".{path.name}.partial-{os.getpid()}")
    try:
        with partial.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(partial, path)
    finally:
        partial.unlink(missing_ok=True)


def _progress(label: str, completed: int, total: int, started: float) -> None:
    elapsed = max(time.perf_counter() - started, 1e-9)
    rate = completed / elapsed
    remaining = max(total - completed, 0) / max(rate, 1e-9)
    print(
        f"[doc_vector_sidecar] {label}: {completed}/{total} "
        f"({100.0 * completed / total:.1f}%) elapsed={elapsed:.1f}s remaining={remaining:.1f}s",
        flush=True,
    )


def _reconstruct_chunk(index: Any, start: int, count: int, dimension: int) -> np.ndarray:
    try:
        chunk = index.reconstruct_n(int(start), int(count))
    except Exception as exc:  # faiss uses several generated exception types
        raise RuntimeError(
            f"FAISS index {type(index).__name__} cannot reconstruct rows {start}:{start + count}; "
            "build the sidecar from the original embedding matrix instead"
        ) from exc
    chunk = np.asarray(chunk, dtype=SIDECAR_DTYPE, order="C")
    if chunk.shape != (count, dimension):
        raise RuntimeError(f"FAISS reconstruct_n returned {chunk.shape}, expected {(count, dimension)}")
    return chunk


def build_and_validate_sidecar(
    *,
    index_path: str | Path,
    vector_path: str | Path,
    metadata_path: str | Path | None = None,
    corpus_path: str | Path | None = None,
    chunk_rows: int = 8192,
    overwrite: bool = False,
) -> dict[str, Any]:
    if faiss is None:
        raise RuntimeError("faiss is required to prepare a document-vector sidecar")
    if chunk_rows <= 0:
        raise ValueError("chunk_rows must be positive")

    index_file = Path(index_path).resolve()
    vector_file = Path(vector_path).resolve()
    metadata_file = (
        Path(metadata_path).resolve() if metadata_path is not None else Path(f"{vector_file}.json")
    )
    corpus_file = Path(corpus_path).resolve() if corpus_path is not None else None
    if not index_file.is_file():
        raise FileNotFoundError(f"FAISS index not found: {index_file}")
    if corpus_file is not None and not corpus_file.is_file():
        raise FileNotFoundError(f"corpus not found: {corpus_file}")
    if not overwrite:
        for output in (vector_file, metadata_file):
            if output.exists():
                raise FileExistsError(f"refusing to overwrite existing validated artifact: {output}")

    vector_file.parent.mkdir(parents=True, exist_ok=True)
    metadata_file.parent.mkdir(parents=True, exist_ok=True)
    partial = vector_file.with_name(f".{vector_file.name}.partial-{os.getpid()}")
    partial.unlink(missing_ok=True)

    total_started = time.perf_counter()
    print(f"[doc_vector_sidecar] hashing FAISS index: {index_file}", flush=True)
    index_sha256 = _sha256_file(index_file)
    index_quick = quick_file_fingerprint(index_file)

    corpus_record = None
    if corpus_file is not None:
        print(f"[doc_vector_sidecar] hashing and counting corpus: {corpus_file}", flush=True)
        corpus_sha256, corpus_lines = _hash_and_count_lines(corpus_file)
        corpus_record = {
            "path": str(corpus_file),
            "bytes": corpus_file.stat().st_size,
            "sha256": corpus_sha256,
            "lines": corpus_lines,
            "quick_fingerprint": quick_file_fingerprint(corpus_file),
        }

    print(f"[doc_vector_sidecar] loading full CPU FAISS index: {index_file}", flush=True)
    index = faiss.read_index(str(index_file))
    rows = int(index.ntotal)
    dimension = int(index.d)
    if rows <= 0 or dimension <= 0 or not bool(index.is_trained):
        raise RuntimeError(
            f"invalid FAISS index: trained={index.is_trained} rows={rows} dimension={dimension}"
        )
    if corpus_record is not None and int(corpus_record["lines"]) != rows:
        raise RuntimeError(f"corpus lines {corpus_record['lines']} do not match FAISS ntotal {rows}")

    expected_bytes = rows * dimension * SIDECAR_DTYPE.itemsize
    write_hash = hashlib.sha256()
    progress_rows = max(chunk_rows, 1_000_000)
    next_progress = progress_rows
    write_started = time.perf_counter()
    try:
        with partial.open("wb") as handle:
            for start in range(0, rows, chunk_rows):
                count = min(chunk_rows, rows - start)
                chunk = _reconstruct_chunk(index, start, count, dimension)
                payload = memoryview(chunk).cast("B")
                written = handle.write(payload)
                if written != len(payload):
                    raise OSError(
                        f"short write for sidecar chunk at row {start}: {written} != {len(payload)}"
                    )
                write_hash.update(payload)
                completed = start + count
                if completed >= next_progress or completed == rows:
                    _progress("write", completed, rows, write_started)
                    next_progress = completed + progress_rows
            handle.flush()
            os.fsync(handle.fileno())
        if partial.stat().st_size != expected_bytes:
            raise RuntimeError(
                f"sidecar size {partial.stat().st_size} does not match expected {expected_bytes}"
            )

        print("[doc_vector_sidecar] starting exhaustive bytewise validation", flush=True)
        mapped = np.memmap(partial, mode="r", dtype=SIDECAR_DTYPE, shape=(rows, dimension))
        verify_hash = hashlib.sha256()
        validation_started = time.perf_counter()
        next_progress = progress_rows
        validation_chunks = 0
        try:
            for start in range(0, rows, chunk_rows):
                count = min(chunk_rows, rows - start)
                expected = _reconstruct_chunk(index, start, count, dimension)
                actual = np.asarray(mapped[start : start + count])
                # Compare uint32 bit patterns so identical NaN payloads also pass.
                if not np.array_equal(expected.view(np.uint32), actual.view(np.uint32)):
                    mismatch = np.argwhere(expected.view(np.uint32) != actual.view(np.uint32))[0]
                    raise RuntimeError(
                        "sidecar bytewise validation failed at "
                        f"row={start + int(mismatch[0])} column={int(mismatch[1])}"
                    )
                verify_hash.update(memoryview(actual).cast("B"))
                validation_chunks += 1
                completed = start + count
                if completed >= next_progress or completed == rows:
                    _progress("validate", completed, rows, validation_started)
                    next_progress = completed + progress_rows
        finally:
            del mapped

        vector_sha256 = verify_hash.hexdigest()
        if vector_sha256 != write_hash.hexdigest():
            raise RuntimeError("sidecar SHA-256 changed between write and exhaustive validation")
        vector_quick = quick_file_fingerprint(partial)
        os.replace(partial, vector_file)

        metadata = {
            "schema_version": SIDECAR_SCHEMA_VERSION,
            "format": SIDECAR_FORMAT,
            "dtype": SIDECAR_DTYPE.str,
            "rows": rows,
            "dimension": dimension,
            "faiss_index": {
                "path": str(index_file),
                "bytes": index_file.stat().st_size,
                "sha256": index_sha256,
                "quick_fingerprint": index_quick,
                "class": type(index).__name__,
                "metric_type": int(index.metric_type),
                "ntotal": rows,
                "dimension": dimension,
            },
            "vectors": {
                "path": str(vector_file),
                "bytes": expected_bytes,
                "sha256": vector_sha256,
                "quick_fingerprint": vector_quick,
            },
            "corpus": corpus_record,
            "validation": {
                "exhaustive_bytewise_equal": True,
                "chunk_rows": chunk_rows,
                "chunks": validation_chunks,
                "validated_at": datetime.now(ZoneInfo("America/New_York")).isoformat(),
                "elapsed_seconds": time.perf_counter() - total_started,
            },
        }
        _atomic_json(metadata_file, metadata)
        print(
            f"[doc_vector_sidecar] PASS vectors={vector_file} metadata={metadata_file} "
            f"elapsed={time.perf_counter() - total_started:.1f}s",
            flush=True,
        )
        return metadata
    finally:
        partial.unlink(missing_ok=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index-path", required=True, type=Path)
    parser.add_argument("--vector-path", required=True, type=Path)
    parser.add_argument("--metadata-path", type=Path)
    parser.add_argument("--corpus-path", type=Path)
    parser.add_argument("--chunk-rows", type=int, default=8192)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    build_and_validate_sidecar(
        index_path=args.index_path,
        vector_path=args.vector_path,
        metadata_path=args.metadata_path,
        corpus_path=args.corpus_path,
        chunk_rows=args.chunk_rows,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
