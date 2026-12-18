from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from visualization.loss_landscape.src.eta_eval import load_adapter_state


@dataclass(frozen=True)
class EtaDirection:
    name: str
    state: dict[str, torch.Tensor]
    metadata: dict[str, Any]


def dense_adapter_state(
    state: dict[str, torch.Tensor],
    reference_keys: list[str],
    template_state: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    dense: dict[str, torch.Tensor] = {}
    for key in reference_keys:
        value = state.get(key)
        if value is None or (value.numel() == 1 and value.shape == torch.Size([])):
            value = torch.zeros_like(template_state[key], dtype=torch.float32)
        dense[key] = value.detach().cpu().float().clone()
    return dense


def adapter_template_state(
    model_state: dict[str, torch.Tensor], reference_keys: list[str]
) -> dict[str, torch.Tensor]:
    return {key: model_state[key].detach().cpu().float().clone() for key in reference_keys}


def checkpoint_eta_paths(config: dict[str, Any]) -> list[tuple[int, Path]]:
    root = Path(config["run"]["checkpoint_root"])
    steps = config.get("projection", {}).get("checkpoint_steps_for_trajectory", [])
    paths: list[tuple[int, Path]] = []
    for raw_step in steps:
        step = int(raw_step)
        path = root / f"global_step_{step}" / "bilevel_eta" / "adapter"
        if (path / "adapter_model.safetensors").exists():
            paths.append((step, path))
    if not paths:
        raise FileNotFoundError(f"No eta adapter checkpoints found under {root}")
    return paths


def load_eta_trajectory(
    config: dict[str, Any],
    reference_keys: list[str],
    template_state: dict[str, torch.Tensor],
) -> tuple[list[int], list[dict[str, torch.Tensor]]]:
    steps = []
    states = []
    for step, path in checkpoint_eta_paths(config):
        steps.append(step)
        states.append(
            dense_adapter_state(load_adapter_state(path, reference_keys), reference_keys, template_state)
        )
    return steps, states


def _flatten_state(state: dict[str, torch.Tensor], reference_keys: list[str]) -> torch.Tensor:
    return torch.cat([state[key].reshape(-1).float() for key in reference_keys], dim=0)


def _unflatten_vector(
    vector: torch.Tensor,
    reference_keys: list[str],
    template_state: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    cursor = 0
    for key in reference_keys:
        numel = template_state[key].numel()
        out[key] = (
            vector[cursor : cursor + numel].reshape_as(template_state[key]).detach().cpu().float().clone()
        )
        cursor += numel
    if cursor != vector.numel():
        raise ValueError("Vector length does not match adapter template")
    return out


def _trajectory_tensor_norms(
    states: list[dict[str, torch.Tensor]], reference_keys: list[str]
) -> dict[str, float]:
    norms: dict[str, float] = {}
    for key in reference_keys:
        values = torch.tensor([float(state[key].norm().item()) for state in states], dtype=torch.float32)
        norms[key] = float(values.mean().item()) if values.numel() else 0.0
    return norms


def _center_tensor_norms(
    center_state: dict[str, torch.Tensor], reference_keys: list[str]
) -> dict[str, float]:
    return {key: float(center_state[key].norm().item()) for key in reference_keys}


def _normalize_direction(
    direction: dict[str, torch.Tensor],
    reference_keys: list[str],
    target_norms: dict[str, float],
    *,
    direction_scale: float,
    eps: float = 1e-12,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    out: dict[str, torch.Tensor] = {}
    skipped = 0
    scale_values = []
    for key in reference_keys:
        value = direction[key].detach().cpu().float()
        direction_norm = float(value.norm().item())
        target_norm = float(target_norms.get(key, 0.0)) * float(direction_scale)
        if direction_norm <= eps or target_norm <= eps:
            out[key] = torch.zeros_like(value)
            skipped += 1
            continue
        scale = target_norm / direction_norm
        out[key] = value * scale
        scale_values.append(scale)
    return out, {
        "direction_scale": float(direction_scale),
        "normalizer_skipped_tensors": int(skipped),
        "normalizer_scale_mean": float(torch.tensor(scale_values).mean().item()) if scale_values else 0.0,
        "normalizer_scale_min": float(min(scale_values)) if scale_values else 0.0,
        "normalizer_scale_max": float(max(scale_values)) if scale_values else 0.0,
    }


def _random_direction(
    reference_keys: list[str],
    template_state: dict[str, torch.Tensor],
    *,
    seed: int,
) -> dict[str, torch.Tensor]:
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    return {
        key: torch.randn(template_state[key].shape, generator=generator, dtype=torch.float32)
        for key in reference_keys
    }


def _parse_update_name(name: str, steps: list[int]) -> tuple[int, int]:
    if name == "update":
        return steps[0], steps[-1]
    for prefix in ("update_", "update"):
        if name.startswith(prefix):
            suffix = name[len(prefix) :]
            for sep in ("_to_", "_"):
                if sep in suffix:
                    start_s, end_s = suffix.split(sep, 1)
                    return int(start_s), int(end_s)
    raise ValueError(f"Unsupported update direction name: {name}")


def build_eta_directions(
    *,
    config: dict[str, Any],
    names: list[str],
    reference_keys: list[str],
    template_state: dict[str, torch.Tensor],
    center_state: dict[str, torch.Tensor],
    seed: int,
    normalization: str = "trajectory_tensor",
    direction_scale: float = 1.0,
) -> dict[str, EtaDirection]:
    steps, trajectory_states = load_eta_trajectory(config, reference_keys, template_state)
    dense_center = dense_adapter_state(center_state, reference_keys, template_state)
    if normalization == "trajectory_tensor":
        target_norms = _trajectory_tensor_norms(trajectory_states, reference_keys)
    elif normalization == "center_tensor":
        target_norms = _center_tensor_norms(dense_center, reference_keys)
    else:
        raise ValueError(f"Unsupported eta direction normalization: {normalization}")

    flat = torch.stack([_flatten_state(state, reference_keys) for state in trajectory_states], dim=0)
    centered = flat - flat.mean(dim=0, keepdim=True)
    _, singular_values, vh = torch.linalg.svd(centered, full_matrices=False)
    total_variance = float((singular_values.square()).sum().item())
    step_to_state = {step: state for step, state in zip(steps, trajectory_states, strict=True)}

    directions: dict[str, EtaDirection] = {}
    random_index = 0
    for raw_name in names:
        name = raw_name.lower()
        if name in directions:
            continue
        if name.startswith("pca"):
            component = int(name[3:] or "1") - 1
            if component < 0 or component >= vh.shape[0]:
                raise ValueError(f"Requested {raw_name}, but only {vh.shape[0]} PCA components are available")
            raw_state = _unflatten_vector(vh[component], reference_keys, template_state)
            state, norm_meta = _normalize_direction(
                raw_state,
                reference_keys,
                target_norms,
                direction_scale=direction_scale,
            )
            explained = (
                float(singular_values[component].square().item() / total_variance)
                if total_variance > 0.0
                else 0.0
            )
            directions[raw_name] = EtaDirection(
                name=raw_name,
                state=state,
                metadata={
                    "kind": "pca",
                    "component": component + 1,
                    "trajectory_steps": steps,
                    "normalization": normalization,
                    "explained_variance": explained,
                    **norm_meta,
                },
            )
        elif name.startswith("update"):
            start_step, end_step = _parse_update_name(name, steps)
            if start_step not in step_to_state or end_step not in step_to_state:
                raise KeyError(
                    f"Update direction {raw_name} requires steps {start_step} and {end_step}; have {steps}"
                )
            raw_state = {
                key: step_to_state[end_step][key] - step_to_state[start_step][key] for key in reference_keys
            }
            state, norm_meta = _normalize_direction(
                raw_state,
                reference_keys,
                target_norms,
                direction_scale=direction_scale,
            )
            directions[raw_name] = EtaDirection(
                name=raw_name,
                state=state,
                metadata={
                    "kind": "update",
                    "start_step": start_step,
                    "end_step": end_step,
                    "trajectory_steps": steps,
                    "normalization": normalization,
                    **norm_meta,
                },
            )
        elif name.startswith("random"):
            suffix = name[len("random") :]
            offset = int(suffix) if suffix else random_index
            random_index += 1
            raw_state = _random_direction(reference_keys, template_state, seed=int(seed) + offset)
            state, norm_meta = _normalize_direction(
                raw_state,
                reference_keys,
                target_norms,
                direction_scale=direction_scale,
            )
            directions[raw_name] = EtaDirection(
                name=raw_name,
                state=state,
                metadata={
                    "kind": "random",
                    "seed": int(seed) + offset,
                    "trajectory_steps": steps,
                    "normalization": normalization,
                    **norm_meta,
                },
            )
        else:
            raise ValueError(f"Unsupported eta direction name: {raw_name}")
    return directions
