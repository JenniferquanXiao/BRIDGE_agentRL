from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def linspace_grid(size: int, min_value: float, max_value: float) -> np.ndarray:
    if size <= 0:
        raise ValueError("grid size must be positive")
    if size == 1:
        return np.asarray([(min_value + max_value) / 2.0], dtype=np.float32)
    return np.linspace(min_value, max_value, size, dtype=np.float32)


def save_surface(path: Path, *, arrays: dict[str, Any], metadata: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
    meta_path = path.with_suffix(path.suffix + ".json")
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, sort_keys=True)
