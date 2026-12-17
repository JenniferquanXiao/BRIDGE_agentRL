from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors import safe_open


class HfTensorStore:
    def __init__(self, model_dir: str | Path):
        self.model_dir = Path(model_dir)
        self.weight_map = self._build_weight_map()

    def _build_weight_map(self) -> dict[str, Path]:
        index_path = self.model_dir / "model.safetensors.index.json"
        if index_path.exists():
            with index_path.open("r", encoding="utf-8") as f:
                index = json.load(f)
            return {name: self.model_dir / rel for name, rel in index["weight_map"].items()}
        files = sorted(self.model_dir.glob("model*.safetensors"))
        if len(files) == 1:
            out: dict[str, Path] = {}
            with safe_open(files[0], framework="pt", device="cpu") as f:
                for key in f.keys():
                    out[key] = files[0]
            return out
        raise FileNotFoundError(f"Could not find safetensors HF weights in {self.model_dir}")

    def has(self, name: str) -> bool:
        return name in self.weight_map

    def get(self, name: str) -> torch.Tensor:
        path = self.weight_map[name]
        with safe_open(path, framework="pt", device="cpu") as f:
            return f.get_tensor(name)


def apply_linear_theta_axis(
    model: torch.nn.Module,
    *,
    center_dir: str | Path,
    base_dir: str | Path,
    target_dir: str | Path,
    alpha: float,
    strict: bool = False,
) -> dict[str, int]:
    """Set model params to center + alpha * (target - base), streaming tensors from HF safetensors."""

    center = HfTensorStore(center_dir)
    base = HfTensorStore(base_dir)
    target = HfTensorStore(target_dir)
    applied = 0
    skipped = 0
    with torch.no_grad():
        for name, param in model.named_parameters():
            if not center.has(name) or not base.has(name) or not target.has(name):
                if strict:
                    raise KeyError(f"Missing tensor for theta axis: {name}")
                skipped += 1
                continue
            center_tensor = center.get(name)
            base_tensor = base.get(name)
            target_tensor = target.get(name)
            if (
                center_tensor.shape != param.shape
                or base_tensor.shape != param.shape
                or target_tensor.shape != param.shape
            ):
                if strict:
                    raise ValueError(f"Shape mismatch for theta axis tensor: {name}")
                skipped += 1
                continue
            updated = center_tensor.float().add(
                (target_tensor.float() - base_tensor.float()), alpha=float(alpha)
            )
            param.copy_(updated.to(device=param.device, dtype=param.dtype))
            applied += 1
    return {"applied": applied, "skipped": skipped}
