from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from visualization.loss_landscape.src.actor_hf import ensure_actor_hf
from visualization.loss_landscape.src.hf_weights import HfTensorStore


@dataclass(frozen=True)
class ThetaDirection:
    name: str
    base_dir: Path
    target_dir: Path
    metadata: dict[str, Any]


def _endpoint_to_center(
    endpoint: str, config: dict[str, Any], centers: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    endpoint = endpoint.lower()
    if endpoint in {"base", "init", "initial", "initialization", "step0"}:
        if "step0" in centers:
            return centers["step0"]
        return {
            "id": "step0",
            "kind": "initialization",
            "theta_path": config["models"]["base_actor_model"],
            "eta_path": "fresh_noop_adapter",
        }
    if endpoint in centers:
        return centers[endpoint]
    if endpoint.startswith("step"):
        step = int(endpoint[len("step") :])
        return {
            "id": f"step{step}",
            "kind": "checkpoint",
            "checkpoint_path": str(Path(config["run"]["checkpoint_root"]) / f"global_step_{step}"),
        }
    raise ValueError(f"Unsupported theta direction endpoint: {endpoint}")


def parse_theta_direction_name(name: str) -> tuple[str, str]:
    lowered = name.lower()
    if lowered == "base_to_step225":
        return "step0", "step225"
    if "_to_" in lowered:
        start, end = lowered.split("_to_", 1)
        return start, end
    raise ValueError(
        f"Unsupported theta direction name: {name}. "
        "Use names like step0_to_step100, step100_to_step225, or base_to_step225."
    )


def build_theta_directions(
    *,
    config: dict[str, Any],
    centers: dict[str, dict[str, Any]],
    actors_root: Path,
    names: list[str],
    merge_missing: bool,
) -> dict[str, ThetaDirection]:
    out: dict[str, ThetaDirection] = {}
    for name in names:
        if name in out:
            continue
        start, end = parse_theta_direction_name(name)
        start_center = _endpoint_to_center(start, config, centers)
        end_center = _endpoint_to_center(end, config, centers)
        base_dir = ensure_actor_hf(start_center, config, actors_root, merge_missing=merge_missing)
        target_dir = ensure_actor_hf(end_center, config, actors_root, merge_missing=merge_missing)
        out[name] = ThetaDirection(
            name=name,
            base_dir=Path(base_dir),
            target_dir=Path(target_dir),
            metadata={
                "kind": "checkpoint_difference",
                "start": start_center.get("id", start),
                "end": end_center.get("id", end),
                "base_dir": str(base_dir),
                "target_dir": str(target_dir),
            },
        )
    return out


def _tensor_store(cache: dict[str, HfTensorStore], path: str | Path) -> HfTensorStore:
    key = str(path)
    if key not in cache:
        cache[key] = HfTensorStore(path)
    return cache[key]


def apply_theta_directions(
    model: torch.nn.Module,
    *,
    center_dir: str | Path,
    directions: list[ThetaDirection],
    coefficients: list[float],
    store_cache: dict[str, HfTensorStore] | None = None,
    strict: bool = False,
) -> dict[str, int]:
    if len(directions) != len(coefficients):
        raise ValueError("directions and coefficients must have the same length")
    cache = store_cache if store_cache is not None else {}
    center = _tensor_store(cache, center_dir)
    direction_stores = [
        (_tensor_store(cache, direction.base_dir), _tensor_store(cache, direction.target_dir))
        for direction in directions
    ]
    applied = 0
    skipped = 0
    with torch.no_grad():
        for name, param in model.named_parameters():
            if not center.has(name):
                if strict:
                    raise KeyError(f"Missing center theta tensor: {name}")
                skipped += 1
                continue
            if any((not base.has(name)) or (not target.has(name)) for base, target in direction_stores):
                if strict:
                    raise KeyError(f"Missing theta direction tensor: {name}")
                skipped += 1
                continue
            center_tensor = center.get(name)
            if center_tensor.shape != param.shape:
                if strict:
                    raise ValueError(f"Shape mismatch for center theta tensor: {name}")
                skipped += 1
                continue
            value = center_tensor.float()
            ok = True
            for coefficient, (base, target) in zip(coefficients, direction_stores, strict=True):
                base_tensor = base.get(name)
                target_tensor = target.get(name)
                if base_tensor.shape != param.shape or target_tensor.shape != param.shape:
                    ok = False
                    break
                value = value + float(coefficient) * (target_tensor.float() - base_tensor.float())
            if not ok:
                if strict:
                    raise ValueError(f"Shape mismatch for theta direction tensor: {name}")
                skipped += 1
                continue
            param.copy_(value.to(device=param.device, dtype=param.dtype))
            applied += 1
    return {"applied": applied, "skipped": skipped}
