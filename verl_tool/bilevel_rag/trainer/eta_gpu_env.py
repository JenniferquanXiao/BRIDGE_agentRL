"""Opt-in GPU visibility for the TaskRunner actor (bilevel eta update).

Ray blanks CUDA_VISIBLE_DEVICES for actors that claim no GPU, which forces the
eta encoder onto the thread-limited CPU (preflight 8069505: 17 min per update).
BILEVEL_ETA_GPU=1 injects the Ray-sanctioned NOSET flag plus an explicit device
so the eta update runs on GPU. The GPU is used outside Ray's resource
accounting; enable this only on nodes exclusively allocated to the job
(node_f/node_h), never on shared resource types.
"""

from __future__ import annotations

import os

_TRUTHY = {"1", "true", "yes", "on"}


def bilevel_eta_gpu_env_vars() -> dict[str, str] | None:
    """Return runtime-env vars for the TaskRunner actor, or None when disabled."""
    if os.getenv("BILEVEL_ETA_GPU", "0").strip().lower() not in _TRUTHY:
        return None
    device = os.getenv("BILEVEL_ETA_GPU_DEVICE", "0").strip()
    if not device:
        device = "0"
    return {
        "RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES": "1",
        "CUDA_VISIBLE_DEVICES": device,
    }
