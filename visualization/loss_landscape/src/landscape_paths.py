from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


class PathConfigError(ValueError):
    """Raised when a visualization config would write to an unsafe location."""


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise PathConfigError(f"Config must be a mapping: {config_path}")
    return data


def output_root(config: dict[str, Any]) -> Path:
    try:
        raw_root = config["storage"]["output_root"]
    except KeyError as exc:
        raise PathConfigError("Missing storage.output_root") from exc
    root = Path(raw_root).expanduser()
    if not root.is_absolute():
        raise PathConfigError(f"storage.output_root must be absolute: {root}")
    return root


def validate_output_root(root: Path) -> None:
    resolved = root.resolve(strict=False)
    if not str(resolved).startswith("/ephemeral/"):
        raise PathConfigError(f"Large output root must be under /ephemeral: {resolved}")
    forbidden = {Path("/tmp"), Path("/home/quan/quan/verl-tool")}
    for base in forbidden:
        try:
            resolved.relative_to(base)
        except ValueError:
            continue
        raise PathConfigError(f"Large output root must not be under {base}: {resolved}")


def artifact_dirs(config: dict[str, Any]) -> dict[str, Path]:
    root = output_root(config)
    validate_output_root(root)
    dirs = config.get("storage", {}).get("directories", {})
    if not isinstance(dirs, dict):
        raise PathConfigError("storage.directories must be a mapping")
    return {name: root / str(relative) for name, relative in dirs.items()}


def create_artifact_dirs(config: dict[str, Any]) -> dict[str, Path]:
    dirs = artifact_dirs(config)
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs
