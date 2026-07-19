"""Score-aware retention for complete bilevel checkpoints."""

from __future__ import annotations

import json
import math
import os
import shutil
from pathlib import Path
from typing import Mapping

_MANIFEST = "checkpoint_retention.json"
_GENERAL_SCORE_PARTS = ("/reward/mean@", "/acc/mean@")
_MIRAGE_PREFIX = "val-core/searchR1_mirage_"
_MIRAGE_SCORE_PART = "/choice_acc/mean@"


def _score_name(metrics: Mapping[str, object]) -> str:
    if any(str(key).startswith(_MIRAGE_PREFIX) for key in metrics):
        return "macro_mean(val-core/searchR1_mirage_*/choice_acc/mean@*)"
    return "macro_mean(val-core/*/{reward,acc}/mean@*)"


def _atomic_json(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(tmp, path)


def _atomic_text(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _checkpoint_complete(path: Path) -> bool:
    actor = path / "actor"
    config_path = actor / "fsdp_config.json"
    if not (path.is_dir() and (path / "data.pt").is_file() and config_path.is_file()):
        return False
    if not ((path / "bilevel_eta" / "eta_state.json").is_file()):
        return False
    try:
        world_size = int(json.loads(config_path.read_text(encoding="utf-8"))["world_size"])
    except (KeyError, TypeError, ValueError, json.JSONDecodeError):
        return False
    for kind in ("model", "optim"):
        files = list(actor.glob(f"{kind}_world_size_{world_size}_rank_*.pt"))
        if len(files) != world_size:
            return False
    return True


def _macro_score(metrics: Mapping[str, object], min_metrics: int) -> tuple[float, dict[str, float]]:
    medical = _score_name(metrics).startswith("macro_mean(val-core/searchR1_mirage_")
    selected = {}
    for key, value in metrics.items():
        key = str(key)
        if medical:
            keep = key.startswith(_MIRAGE_PREFIX) and _MIRAGE_SCORE_PART in key
        else:
            keep = key.startswith("val-core/") and any(part in key for part in _GENERAL_SCORE_PARTS)
        if not keep:
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(number):
            selected[key] = number
    if len(selected) < min_metrics:
        raise ValueError(f"found {len(selected)} validation core means; require {min_metrics}")
    return sum(selected.values()) / len(selected), dict(sorted(selected.items()))


def update_checkpoint_retention(
    checkpoint_root: str | Path,
    *,
    step: int,
    validation_metrics: Mapping[str, object] | None,
    keep_best: int = 2,
    final_step: int | None = None,
    min_metrics: int = 1,
) -> dict:
    """Record one saved checkpoint and retain the best-scoring checkpoints plus final."""
    if keep_best < 1 or min_metrics < 1:
        raise ValueError("keep_best and min_metrics must be positive")

    root = Path(checkpoint_root).resolve()
    checkpoint = root / f"global_step_{step}"
    latest = root / "latest_checkpointed_iteration.txt"
    if not _checkpoint_complete(checkpoint):
        raise RuntimeError(f"checkpoint is incomplete: {checkpoint}")
    try:
        latest_step = int(latest.read_text(encoding="utf-8").strip())
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"invalid latest checkpoint marker: {latest}") from exc
    if latest_step != step:
        raise RuntimeError(f"latest checkpoint marker is {latest_step}, expected {step}")

    manifest_path = root / _MANIFEST
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        manifest = {"version": 1, "checkpoints": {}}
    entries = manifest.setdefault("checkpoints", {})

    score = None
    score_metrics = {}
    score_error = None
    score_name = _score_name(validation_metrics or {})
    if validation_metrics:
        try:
            score, score_metrics = _macro_score(validation_metrics, min_metrics)
        except ValueError as exc:
            score_error = str(exc)

    entry = {
        "step": step,
        "complete": True,
        "verified": score is not None,
        "score": score,
        "score_name": score_name,
        "score_metrics": score_metrics,
        "final": final_step is not None and step == final_step,
        "deleted": False,
    }
    if score_error:
        entry["verification_error"] = score_error
    entries[str(step)] = entry
    if final_step is not None:
        for item in entries.values():
            item["final"] = int(item["step"]) == final_step

    verified = [
        item
        for item in entries.values()
        if item.get("verified")
        and not item.get("deleted")
        and _checkpoint_complete(root / f"global_step_{int(item['step'])}")
    ]
    best_steps = [
        int(item["step"])
        for item in sorted(verified, key=lambda item: (-float(item["score"]), -int(item["step"])))[:keep_best]
    ]
    final_steps = [
        int(item["step"])
        for item in entries.values()
        if item.get("final")
        and not item.get("deleted")
        and _checkpoint_complete(root / f"global_step_{int(item['step'])}")
    ]
    keep_steps = sorted(set(best_steps + final_steps))

    delete_steps = []
    if entry["verified"]:
        delete_steps = sorted(
            int(item["step"])
            for item in entries.values()
            if not item.get("deleted")
            and int(item["step"]) not in keep_steps
            and (root / f"global_step_{int(item['step'])}").is_dir()
        )
        resume_step = step if entry["final"] else max(keep_steps)
        _atomic_text(latest, str(resume_step))

    manifest.update(
        {
            "score_name": score_name,
            "keep_best": keep_best,
            "final_step": final_step,
            "best_steps": best_steps,
            "kept_steps": keep_steps,
            "pending_delete_steps": delete_steps,
        }
    )
    _atomic_json(manifest_path, manifest)

    for old_step in delete_steps:
        old_path = root / f"global_step_{old_step}"
        if old_path.parent == root and old_path.name == f"global_step_{old_step}":
            shutil.rmtree(old_path)
            entries[str(old_step)]["deleted"] = True
            entries[str(old_step)]["deleted_at_step"] = step

    manifest["pending_delete_steps"] = []
    manifest["kept_steps"] = sorted(
        int(item["step"])
        for item in entries.values()
        if not item.get("deleted") and (root / f"global_step_{int(item['step'])}").is_dir()
    )
    _atomic_json(manifest_path, manifest)
    return {
        "step": step,
        "verified": entry["verified"],
        "score": score,
        "score_name": score_name,
        "score_metrics": score_metrics,
        "best_steps": best_steps,
        "kept_steps": manifest["kept_steps"],
        "deleted_steps": delete_steps,
        "verification_error": score_error,
    }
