#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

from visualization.loss_landscape.src.landscape_paths import (  # noqa: E402
    artifact_dirs,
    create_artifact_dirs,
    load_config,
    output_root,
    validate_output_root,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Check loss-landscape artifact paths.")
    parser.add_argument("--config", required=True, help="Path to visualization YAML config.")
    parser.add_argument("--create", action="store_true", help="Create configured artifact dirs.")
    args = parser.parse_args()

    config = load_config(args.config)
    root = output_root(config)
    validate_output_root(root)
    dirs = create_artifact_dirs(config) if args.create else artifact_dirs(config)

    print(f"output_root={root}")
    for name, path in sorted(dirs.items()):
        print(f"{name}={path}")


if __name__ == "__main__":
    main()
