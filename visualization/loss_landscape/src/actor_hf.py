from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any


def has_hf_weights(path: str | Path) -> bool:
    root = Path(path)
    return any(root.glob("model*.safetensors")) or any(root.glob("pytorch_model*.bin"))


def center_by_id(config: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(center["id"]): dict(center) for center in config.get("centers", [])}


def actor_dir_for_center(center: dict[str, Any], config: dict[str, Any], actors_root: Path) -> Path:
    if center.get("kind") == "initialization":
        return Path(center.get("theta_path") or config["models"]["base_actor_model"])
    checkpoint_path = Path(center["checkpoint_path"])
    actor_dir = checkpoint_path / "actor"
    hf_in_checkpoint = actor_dir / "huggingface"
    if has_hf_weights(hf_in_checkpoint):
        return hf_in_checkpoint
    return actors_root / str(center["id"]) / "huggingface"


def ensure_actor_hf(
    center: dict[str, Any],
    config: dict[str, Any],
    actors_root: Path,
    *,
    merge_missing: bool,
) -> Path:
    target = actor_dir_for_center(center, config, actors_root)
    if has_hf_weights(target):
        return target
    if center.get("kind") == "initialization":
        raise FileNotFoundError(f"Base actor model has no HF weights: {target}")
    if not merge_missing:
        checkpoint_actor = Path(center["checkpoint_path"]) / "actor"
        raise FileNotFoundError(
            "Merged HF actor weights are missing. Run with --merge-missing-actors or merge manually with:\n"
            f"python -m verl.model_merger merge --backend fsdp --local_dir {checkpoint_actor} --target_dir {target}"
        )
    local_dir = Path(center["checkpoint_path"]) / "actor"
    target.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "verl.model_merger",
        "merge",
        "--backend",
        "fsdp",
        "--local_dir",
        str(local_dir),
        "--target_dir",
        str(target),
    ]
    env = os.environ.copy()
    repo_root = Path(__file__).resolve().parents[3]
    env["PYTHONPATH"] = str(repo_root) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    subprocess.run(cmd, check=True, env=env)
    if not has_hf_weights(target):
        raise RuntimeError(f"Model merger finished but no HF weights were found in {target}")
    return target
