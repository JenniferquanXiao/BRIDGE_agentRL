"""Independent Search-R1-compatible retrieval server with eta LoRA reloads."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import warnings
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from functools import partial
from pathlib import Path
from typing import Any

import datasets
try:
    import faiss
except ModuleNotFoundError:  # pragma: no cover - required for real retrieval runs
    faiss = None
import numpy as np
import torch
import torch.nn.functional as F
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from verl_tool.bilevel_rag.eta.query_encoder import E5QueryEncoder, QueryEncoderConfig
from verl_tool.bilevel_rag.retrieval.distributed import ShardSearchClient
from verl_tool.bilevel_rag.retrieval.metadata import canonical_doc_id, content_from_doc

logger = logging.getLogger(__name__)
app = FastAPI(title="Bilevel RAG Retrieval Server")
retriever: "BilevelDenseRetriever | None" = None
server_config: "RetrievalConfig | None" = None


class QueryRequest(BaseModel):
    queries: list[str]
    topk: int | None = None
    return_scores: bool = False


class ReloadAdapterRequest(BaseModel):
    adapter_path: str
    version: str | None = None
    q_temperature: float | None = None


class RetrievalConfig:
    def __init__(
        self,
        *,
        index_path: str,
        corpus_path: str,
        retrieval_model_path: str,
        retrieval_topk: int = 3,
        faiss_gpu: bool = False,
        retrieval_query_max_length: int = 256,
        retrieval_use_fp16: bool = True,
        retrieval_batch_size: int = 512,
        eta_adapter_path: str | None = None,
        q_temperature: float = 1.0,
        shard_urls: list[str] | None = None,
        shard_timeout: float = 300.0,
    ):
        self.index_path = index_path
        self.corpus_path = corpus_path
        self.retrieval_model_path = retrieval_model_path
        self.retrieval_topk = retrieval_topk
        self.faiss_gpu = faiss_gpu
        self.retrieval_query_max_length = retrieval_query_max_length
        self.retrieval_use_fp16 = retrieval_use_fp16
        self.retrieval_batch_size = retrieval_batch_size
        self.eta_adapter_path = eta_adapter_path
        self.q_temperature = q_temperature
        self.shard_urls = list(shard_urls or [])
        self.shard_timeout = shard_timeout


def load_corpus(corpus_path: str):
    return datasets.load_dataset("json", data_files=corpus_path, split="train", num_proc=4)


def load_docs(corpus, doc_idxs: list[int]) -> list[dict[str, Any]]:
    if not doc_idxs:
        return []
    # One columnar gather instead of one Arrow random access per doc.
    batch = corpus[[int(idx) for idx in doc_idxs]]
    keys = list(batch.keys())
    return [dict(zip(keys, values, strict=True)) for values in zip(*(batch[key] for key in keys), strict=True)]



class BilevelDenseRetriever:
    def __init__(self, config: RetrievalConfig):
        self.config = config
        if faiss is None:
            raise RuntimeError("faiss is required to run the bilevel retrieval server")
        self.shard_client = ShardSearchClient(config.shard_urls, timeout=config.shard_timeout) if config.shard_urls else None
        self.cpu_index = None
        self.index = None
        if self.shard_client is None:
            self.cpu_index = faiss.read_index(config.index_path)
            self.index = self.cpu_index
            if config.faiss_gpu:
                co = faiss.GpuMultipleClonerOptions()
                co.useFloat16 = True
                co.shard = True
                self.index = faiss.index_cpu_to_all_gpus(self.cpu_index, co=co)
        self.corpus = load_corpus(config.corpus_path)
        self.adapter_version = "initial"
        self.query_cfg = QueryEncoderConfig(
            model_path=config.retrieval_model_path,
            max_length=config.retrieval_query_max_length,
            use_fp16=config.retrieval_use_fp16,
        )
        self.encoder = self._load_encoder(config.eta_adapter_path)
        self.topk = config.retrieval_topk
        self.batch_size = config.retrieval_batch_size

    def _load_encoder(self, adapter_path: str | None) -> E5QueryEncoder:
        path = adapter_path if adapter_path and Path(adapter_path).exists() else None
        if adapter_path and path is None:
            logger.warning("eta adapter path does not exist yet; using no-op fresh adapter: %s", adapter_path)
        encoder = E5QueryEncoder(self.query_cfg, adapter_path=path, trainable=False)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        encoder.eval().to(device)
        return encoder

    def reload_adapter(self, adapter_path: str, version: str | None = None, q_temperature: float | None = None) -> dict[str, Any]:
        if not Path(adapter_path).exists():
            raise FileNotFoundError(f"adapter_path does not exist: {adapter_path}")
        old_encoder = self.encoder
        self.encoder = self._load_encoder(adapter_path)
        if q_temperature is not None:
            if q_temperature <= 0.0:
                raise ValueError("q_temperature must be positive")
            self.config.q_temperature = float(q_temperature)
        self.adapter_version = version or str(Path(adapter_path).resolve())
        del old_encoder
        torch.cuda.empty_cache()
        return {
            "status": "ok",
            "adapter_path": adapter_path,
            "version": self.adapter_version,
            "q_temperature": self.config.q_temperature,
        }

    @torch.no_grad()
    def _encode(self, queries: list[str]) -> np.ndarray:
        emb = self.encoder.encode(queries)
        return emb.detach().cpu().numpy().astype(np.float32, order="C")

    def _format_candidates(self, docs: list[dict[str, Any]], idxs: list[int], scores: list[float]) -> list[dict[str, Any]]:
        score_tensor = torch.tensor(scores, dtype=torch.float32)
        logprobs = F.log_softmax(score_tensor / self.config.q_temperature, dim=-1).tolist()
        candidates = []
        for rank, (doc, faiss_index, score, logprob) in enumerate(zip(docs, idxs, scores, logprobs, strict=True)):
            contents = content_from_doc(doc)
            enriched_doc = dict(doc)
            enriched_doc.setdefault("contents", contents)
            candidates.append(
                {
                    "document": enriched_doc,
                    "contents": contents,
                    "score": float(score),
                    "rank": rank,
                    "doc_id": canonical_doc_id(enriched_doc, int(faiss_index)),
                    "faiss_index": int(faiss_index),
                    "retriever_logprob": float(logprob),
                }
            )
        return candidates

    def search(self, query: str, num: int | None = None) -> list[dict[str, Any]]:
        return self.batch_search([query], num=num)[0]

    def batch_search(self, query_list: list[str], num: int | None = None) -> list[list[dict[str, Any]]]:
        if isinstance(query_list, str):
            query_list = [query_list]
        if num is None:
            num = self.topk
        all_results: list[list[dict[str, Any]]] = []
        for start_idx in range(0, len(query_list), self.batch_size):
            query_batch = query_list[start_idx : start_idx + self.batch_size]
            query_emb = self._encode(query_batch)
            if self.shard_client is None:
                batch_scores, batch_idxs = self.index.search(query_emb, k=num)
            else:
                batch_scores, batch_idxs = self.shard_client.search(query_emb, num)
            batch_scores = batch_scores.tolist()
            batch_idxs = batch_idxs.tolist()
            flat_idxs = [int(idx) for row in batch_idxs for idx in row if int(idx) >= 0]
            if len(flat_idxs) != len(query_batch) * num:
                warnings.warn("Not enough documents retrieved!", stacklevel=2)
            flat_docs = load_docs(self.corpus, flat_idxs)
            offset = 0
            for idxs, scores in zip(batch_idxs, batch_scores, strict=True):
                valid = [(int(idx), float(score)) for idx, score in zip(idxs, scores, strict=True) if int(idx) >= 0]
                docs = flat_docs[offset : offset + len(valid)]
                offset += len(valid)
                all_results.append(
                    self._format_candidates(
                        docs=docs,
                        idxs=[idx for idx, _ in valid],
                        scores=[score for _, score in valid],
                    )
                )
        return all_results


class _PendingQuery:
    __slots__ = ("queries", "topk", "future")

    def __init__(self, queries: list[str], topk: int, future: asyncio.Future):
        self.queries = queries
        self.topk = topk
        self.future = future


class QueryBatcher:
    """Coalesce concurrent /retrieve requests into batched retriever calls.

    Requests arriving within ``window_ms`` of the first pending one are merged
    (grouped by topk) into a single ``batch_search``. All retriever work runs
    on one dedicated worker thread, so GPU access is serialized instead of
    GIL-thrashed across the FastAPI threadpool. Per-query results are sliced
    back to their originating requests, and ``log_softmax`` normalization stays
    per-query inside ``_format_candidates``, so batching does not change any
    returned value.
    """

    def __init__(self, retriever: "BilevelDenseRetriever", *, window_ms: float = 10.0, max_queries: int = 512):
        self.retriever = retriever
        self.window_s = max(float(window_ms), 0.0) / 1000.0
        self.max_queries = max(1, int(max_queries))
        self.queue: asyncio.Queue[_PendingQuery] = asyncio.Queue()
        self.stats = {"queries": 0, "batches": 0, "max_batch_queries": 0}
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="retriever-batch")
        self._task: asyncio.Task | None = None

    async def start(self) -> None:
        if self._task is None:
            self._task = asyncio.get_running_loop().create_task(self._run())

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            with suppress(asyncio.CancelledError):
                await self._task
            self._task = None
        self._executor.shutdown(wait=False)

    async def submit(self, queries: list[str], topk: int) -> list[list[dict[str, Any]]]:
        future: asyncio.Future = asyncio.get_running_loop().create_future()
        await self.queue.put(_PendingQuery(list(queries), int(topk), future))
        return await future

    async def run_serialized(self, fn):
        """Run fn on the batch worker thread (e.g. adapter reloads), so it never
        interleaves with an in-flight batch_search."""
        return await asyncio.get_running_loop().run_in_executor(self._executor, fn)

    async def _collect(self) -> list[_PendingQuery]:
        first = await self.queue.get()
        pending = [first]
        total = len(first.queries)
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.window_s
        while total < self.max_queries:
            remaining = deadline - loop.time()
            if remaining <= 0:
                try:
                    item = self.queue.get_nowait()
                except asyncio.QueueEmpty:
                    break
            else:
                try:
                    item = await asyncio.wait_for(self.queue.get(), timeout=remaining)
                except asyncio.TimeoutError:
                    break
            pending.append(item)
            total += len(item.queries)
        return pending

    async def _run(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            pending = await self._collect()
            groups: dict[int, list[_PendingQuery]] = {}
            for item in pending:
                groups.setdefault(item.topk, []).append(item)
            for topk, items in groups.items():
                flat = [query for item in items for query in item.queries]
                self.stats["queries"] += len(flat)
                self.stats["batches"] += 1
                self.stats["max_batch_queries"] = max(self.stats["max_batch_queries"], len(flat))
                try:
                    results = await loop.run_in_executor(
                        self._executor, partial(self.retriever.batch_search, flat, num=topk)
                    )
                except Exception as exc:  # surface the failure to every waiting request
                    for item in items:
                        if not item.future.done():
                            item.future.set_exception(exc)
                    continue
                offset = 0
                for item in items:
                    if not item.future.done():
                        item.future.set_result(results[offset : offset + len(item.queries)])
                    offset += len(item.queries)


batcher: QueryBatcher | None = None
batcher_settings: dict[str, float | int] = {"window_ms": 10.0, "max_queries": 512}
_batcher_lock = asyncio.Lock()


async def _ensure_batcher() -> QueryBatcher:
    global batcher
    if batcher is None:
        async with _batcher_lock:
            if batcher is None:
                fresh = QueryBatcher(retriever, **batcher_settings)
                await fresh.start()
                batcher = fresh
    return batcher


@app.get("/health")
def health():
    payload = {
        "status": "healthy",
        "adapter_version": retriever.adapter_version if retriever is not None else None,
    }
    if batcher is not None:
        payload["query_batcher"] = dict(batcher.stats)
    if retriever is not None and retriever.shard_client is not None:
        try:
            payload["retrieval_mode"] = "distributed"
            payload["shards"] = retriever.shard_client.health()
        except Exception as exc:
            payload["status"] = "degraded"
            payload["shard_error"] = str(exc)
    elif retriever is not None:
        payload["retrieval_mode"] = "local"
    return payload


@app.post("/reload_adapter")
async def reload_adapter(request: ReloadAdapterRequest):
    if retriever is None:
        raise HTTPException(status_code=503, detail="retriever not initialized")
    active = await _ensure_batcher()
    try:
        return await active.run_serialized(
            partial(retriever.reload_adapter, request.adapter_path, request.version, request.q_temperature)
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/retrieve")
async def retrieve_endpoint(request: QueryRequest):
    if retriever is None:
        raise HTTPException(status_code=503, detail="retriever not initialized")
    topk = request.topk or retriever.topk
    active = await _ensure_batcher()
    try:
        results = await active.submit(request.queries, topk)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    # Keep Search-R1-compatible "result" while always including enriched metadata.
    return {
        "result": results,
        "adapter_version": retriever.adapter_version,
        "topk": topk,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Launch the bilevel RAG local FAISS retriever.")
    parser.add_argument("--index_path", type=str, default="./data/search_r1/retriever_index/e5_Flat.index")
    parser.add_argument("--corpus_path", type=str, default="./data/search_r1/retriever_index/wiki-18.jsonl")
    parser.add_argument("--topk", type=int, default=3)
    parser.add_argument("--retriever_model", type=str, default="/ephemeral/quan/models/e5-base-v2")
    parser.add_argument("--eta_adapter_path", type=str, default="/ephemeral/verl-tool/bilevel-rag/runtime/eta_latest")
    parser.add_argument("--q_temperature", type=float, default=1.0)
    parser.add_argument("--faiss_gpu", action="store_true")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--batch_window_ms", type=float, default=10.0,
                        help="How long to wait after the first pending query to coalesce more into one batch.")
    parser.add_argument("--max_batch_queries", type=int, default=512,
                        help="Stop coalescing once this many queries are pending in one batch.")
    parser.add_argument("--shard_url", action="append", default=[],
                        help="FAISS shard base URL; pass once per shard to enable distributed mode.")
    parser.add_argument("--shard_timeout", type=float, default=300.0)
    return parser


def main():
    global retriever, server_config
    args = build_arg_parser().parse_args()
    batcher_settings["window_ms"] = args.batch_window_ms
    batcher_settings["max_queries"] = args.max_batch_queries
    logging.basicConfig(level=logging.INFO)
    server_config = RetrievalConfig(
        index_path=args.index_path,
        corpus_path=args.corpus_path,
        retrieval_model_path=args.retriever_model,
        retrieval_topk=args.topk,
        eta_adapter_path=args.eta_adapter_path,
        q_temperature=args.q_temperature,
        faiss_gpu=args.faiss_gpu,
        shard_urls=args.shard_url,
        shard_timeout=args.shard_timeout,
    )
    logger.info("Bilevel retrieval config: %s", json.dumps(vars(server_config), indent=2))
    retriever = BilevelDenseRetriever(server_config)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
