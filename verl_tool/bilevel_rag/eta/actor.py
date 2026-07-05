"""Leaf Ray actor hosting the bilevel eta manager.

Why a dedicated leaf actor: per-actor runtime-env GPU visibility is safe only
on an actor with no descendants — Ray runtime envs inherit to children, which
is how injecting them into the TaskRunner clobbered the training workers'
GPU assignment (smoke 8069798). This actor creates no children, so the
unhidden GPU affects nothing else. The class is plain Python; the trainer
wraps it with ray.remote at creation time.

The retriever reload URL is head-node-local (127.0.0.1), so it is stripped
from the config here: this actor only writes adapter/checkpoint files to the
shared filesystem, and the driver performs the HTTP reload.
"""

from __future__ import annotations

from typing import Any, Callable


class BilevelEtaWorker:
    def __init__(self, config: dict, manager_factory: Callable[[dict], Any] | None = None):
        cfg = dict(config)
        bilevel_cfg = dict(cfg.get("bilevel_rag", {}) or {})
        bilevel_cfg.pop("reload_url", None)
        cfg["bilevel_rag"] = bilevel_cfg
        if manager_factory is None:
            from verl_tool.bilevel_rag.eta.updater import BilevelEtaManager

            self.manager = BilevelEtaManager(cfg)
        else:
            self.manager = manager_factory(cfg)

    def device(self) -> str:
        return str(self.manager.device)

    def update(self, events, theta_logp_rows, *, global_step: int, is_last_step: bool) -> dict:
        return self.manager.update(events, theta_logp_rows, global_step=global_step, is_last_step=is_last_step).metrics

    def update_rl_only(self, events, *, global_step: int, is_last_step: bool) -> dict:
        return self.manager.update_rl_only(events, global_step=global_step, is_last_step=is_last_step).metrics

    def save_checkpoint(self, global_step_dir: str, *, global_step: int) -> str:
        return str(self.manager.save_checkpoint(global_step_dir, global_step=global_step))

    def load_checkpoint(self, global_step_dir: str) -> dict:
        return self.manager.load_checkpoint(global_step_dir)

    def save_runtime(self, *, global_step: int, is_last_step: bool) -> str:
        self.manager.save_runtime_and_maybe_checkpoint(global_step=global_step, is_last_step=is_last_step)
        return str(self.manager.runtime_dir / "eta_latest")
