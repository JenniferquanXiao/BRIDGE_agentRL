"""Opt-in CUDA visibility for the childless bilevel eta Ray actor.

Ray hides CUDA devices from actors that claim no GPU.  The eta actor safely
uses an explicitly selected device outside Ray accounting because it is a leaf
actor and therefore cannot pass its runtime environment to training workers.
Enable this only inside an exclusive allocation.
"""

from __future__ import annotations

import os

_TRUTHY = {"1", "true", "yes", "on"}


def bilevel_eta_gpu_env_vars() -> dict[str, str] | None:
    """Return leaf-actor CUDA environment variables, or ``None`` when disabled."""
    if os.getenv("BILEVEL_ETA_GPU", "0").strip().lower() not in _TRUTHY:
        return None
    device = os.getenv("BILEVEL_ETA_GPU_DEVICE", "0").strip() or "0"
    return {
        "RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES": "1",
        "CUDA_VISIBLE_DEVICES": device,
    }
