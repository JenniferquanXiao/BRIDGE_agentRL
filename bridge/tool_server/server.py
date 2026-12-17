"""Independent tool server for the bilevel retrieval tool."""

from __future__ import annotations

import argparse
import asyncio
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from bridge.tool_server.search_retrieval import BilevelSearchRetrievalTool

logger = logging.getLogger(__name__)


class ActionRequest(BaseModel):
    trajectory_ids: list[str] = Field(..., min_length=1)
    actions: list[str] = Field(..., min_length=1)
    extra_fields: list[dict[str, Any]] | None = None
    finish: list[bool] | None = None
    is_last_step: list[bool] | None = None


class BilevelToolServer:
    def __init__(
        self,
        *,
        workers_per_tool: int = 8,
        retriever_url: str,
        topk: int,
        internal_topk: int | None = None,
        executor_threads: int = 256,
    ):
        self.tool = BilevelSearchRetrievalTool(
            num_workers=workers_per_tool, retriever_url=retriever_url, topk=topk, internal_topk=internal_topk
        )
        self.start_time = time.time()
        # Dedicated pool: asyncio's default executor caps at ~32 threads, which
        # would bottleneck the batched retriever under ~1000 in-flight
        # trajectories (each get_observation blocks a thread on the HTTP call).
        self._executor = ThreadPoolExecutor(
            max_workers=max(1, executor_threads), thread_name_prefix="tool-dispatch"
        )
        self.app = FastAPI(title="Bilevel RAG Tool Server")
        self._setup_routes()

    def _setup_routes(self) -> None:
        @self.app.get("/health")
        async def health():
            return {
                "status": "healthy",
                "tools": [self.tool.tool_type],
                "uptime_seconds": time.time() - self.start_time,
            }

        @self.app.post("/get_observation")
        async def get_observation(request: ActionRequest):
            if len(request.actions) != len(request.trajectory_ids):
                raise HTTPException(status_code=400, detail="actions length must match trajectory_ids")
            extra_fields = request.extra_fields or [{} for _ in request.actions]
            if request.is_last_step:
                for extra, is_last in zip(extra_fields, request.is_last_step, strict=True):
                    extra["is_last_step"] = is_last
            start = time.time()
            observations, dones, valids = await asyncio.get_event_loop().run_in_executor(
                self._executor,
                self.tool.get_observations,
                request.trajectory_ids,
                request.actions,
                extra_fields,
            )
            return {
                "observations": observations,
                "dones": dones,
                "valids": valids,
                "processing_time_ms": (time.time() - start) * 1000.0,
                "success": True,
            }

        @self.app.get("/get_usage")
        async def get_usage():
            return {"usage": self.tool.get_usage_inst()}


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Launch the independent bilevel tool server.")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--workers_per_tool", type=int, default=8)
    parser.add_argument("--retriever_url", type=str, default="http://127.0.0.1:8000/retrieve")
    parser.add_argument("--topk", type=int, default=3)
    parser.add_argument("--internal_topk", type=int, default=None)
    parser.add_argument(
        "--executor_threads",
        type=int,
        default=256,
        help="Threads for dispatching concurrent get_observation requests.",
    )
    return parser


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    args = build_arg_parser().parse_args()
    server = BilevelToolServer(
        workers_per_tool=args.workers_per_tool,
        retriever_url=args.retriever_url,
        topk=args.topk,
        internal_topk=args.internal_topk,
        executor_threads=args.executor_threads,
    )
    uvicorn.run(server.app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
