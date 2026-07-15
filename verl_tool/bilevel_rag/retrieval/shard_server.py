"""Node-local FAISS shard server for two-node bilevel retrieval."""

from __future__ import annotations

import argparse
import json
import logging
import threading
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

logger = logging.getLogger(__name__)
app = FastAPI(title="Bilevel RAG FAISS Shard")
shard: "FaissVectorShard | None" = None


class SearchRequest(BaseModel):
    embeddings: list[list[float]]
    topk: int


class FaissVectorShard:
    def __init__(
        self,
        vector_path: str,
        metadata_path: str,
        row_start: int,
        row_end: int,
        *,
        faiss_gpu: bool = False,
        add_chunk_rows: int = 65536,
    ):
        metadata = json.loads(Path(metadata_path).read_text())
        self.dimension = int(metadata["dimension"])
        self.total_rows = int(metadata["rows"])
        self.row_start = int(row_start)
        self.row_end = int(row_end)
        if not 0 <= self.row_start < self.row_end <= self.total_rows:
            raise ValueError(
                f"invalid shard range [{self.row_start}, {self.row_end}) for {self.total_rows} rows"
            )
        vectors = np.memmap(
            vector_path,
            mode="r",
            dtype=np.dtype(metadata["dtype"]),
            shape=(self.total_rows, self.dimension),
        )
        cpu_index = faiss.IndexFlatIP(self.dimension)
        for start in range(self.row_start, self.row_end, int(add_chunk_rows)):
            stop = min(start + int(add_chunk_rows), self.row_end)
            cpu_index.add(np.ascontiguousarray(vectors[start:stop], dtype=np.float32))
            logger.info("loaded shard rows [%s, %s) of [%s, %s)", start, stop, self.row_start, self.row_end)
        del vectors

        self.faiss_gpu = bool(faiss_gpu)
        self.visible_gpus = int(faiss.get_num_gpus())
        self.index = cpu_index
        if self.faiss_gpu:
            if self.visible_gpus < 1:
                raise RuntimeError("--faiss_gpu requested but FAISS sees no GPUs")
            options = faiss.GpuMultipleClonerOptions()
            options.useFloat16 = True
            options.shard = True
            self.index = faiss.index_cpu_to_all_gpus(cpu_index, co=options)
            del cpu_index
        self._lock = threading.Lock()
        self.search_calls = 0
        self.query_count = 0

    def search(self, embeddings: np.ndarray, topk: int) -> tuple[np.ndarray, np.ndarray]:
        embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)
        if embeddings.ndim != 2 or embeddings.shape[1] != self.dimension:
            raise ValueError(f"expected embeddings with shape (n, {self.dimension}), got {embeddings.shape}")
        with self._lock:
            scores, local_indices = self.index.search(embeddings, int(topk))
            self.search_calls += 1
            self.query_count += len(embeddings)
        global_indices = np.where(local_indices >= 0, local_indices + self.row_start, -1)
        return scores, global_indices

    def health(self) -> dict[str, Any]:
        return {
            "status": "healthy",
            "mode": "gpu_sharded" if self.faiss_gpu else "cpu",
            "visible_gpus": self.visible_gpus,
            "gpu_shard_count": self.visible_gpus if self.faiss_gpu else 0,
            "row_start": self.row_start,
            "row_end": self.row_end,
            "rows": self.row_end - self.row_start,
            "dimension": self.dimension,
            "search_calls": self.search_calls,
            "query_count": self.query_count,
        }


@app.get("/health")
def health():
    return shard.health() if shard is not None else {"status": "starting"}


@app.post("/search")
def search(request: SearchRequest):
    if shard is None:
        raise HTTPException(status_code=503, detail="shard is not initialized")
    try:
        scores, indices = shard.search(np.asarray(request.embeddings, dtype=np.float32), request.topk)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return {"scores": scores.tolist(), "indices": indices.tolist()}


def main():
    global shard
    parser = argparse.ArgumentParser(description="Launch one node-local FAISS vector shard.")
    parser.add_argument("--vector_path", required=True)
    parser.add_argument("--metadata_path", required=True)
    parser.add_argument("--row_start", type=int, required=True)
    parser.add_argument("--row_end", type=int, required=True)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--add_chunk_rows", type=int, default=65536)
    parser.add_argument("--faiss_gpu", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    shard = FaissVectorShard(
        args.vector_path,
        args.metadata_path,
        args.row_start,
        args.row_end,
        faiss_gpu=args.faiss_gpu,
        add_chunk_rows=args.add_chunk_rows,
    )
    logger.info("FAISS shard ready: %s", json.dumps(shard.health(), sort_keys=True))
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
