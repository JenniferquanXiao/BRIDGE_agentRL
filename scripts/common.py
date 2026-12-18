"""Shared experiment definitions and storage."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "3b-base": "Qwen/Qwen2.5-3B",
    "3b-instruct": "Qwen/Qwen2.5-3B-Instruct",
    "7b-base": "Qwen/Qwen2.5-7B",
}
# Preserve the original commands, run directories and saved recipe names on resume.
MODELS.update({"3b": MODELS["3b-instruct"], "7b": MODELS["7b-base"]})
RETRIEVER = "intfloat/e5-base-v2"
ASSETS = Path(os.environ.get("BRIDGE_ASSETS", ROOT / "assets")).expanduser().resolve()
RUNS = Path(os.environ.get("BRIDGE_RUNS", ROOT / "runs")).expanduser().resolve()


def source_env():
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["PYTHONUNBUFFERED"] = "1"
    return env
