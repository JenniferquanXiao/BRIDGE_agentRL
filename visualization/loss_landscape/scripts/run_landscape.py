#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

from verl_tool.bilevel_rag.rag.losses import rag_loss_from_logps
from visualization.loss_landscape.src.actor_hf import center_by_id, ensure_actor_hf
from visualization.loss_landscape.src.audit_data import hydrate_event_docs_from_corpus, load_audit_events, load_validation_examples, write_subset_manifest
from visualization.loss_landscape.src.eta_directions import adapter_template_state, build_eta_directions, dense_adapter_state
from visualization.loss_landscape.src.eta_eval import EtaLandscapeEvaluator, eta_adapter_path_for_center, load_adapter_state
from visualization.loss_landscape.src.hf_weights import HfTensorStore
from visualization.loss_landscape.src.landscape_paths import create_artifact_dirs, load_config, output_root
from visualization.loss_landscape.src.surface import linspace_grid, save_surface
from visualization.loss_landscape.src.theta_directions import apply_theta_directions, build_theta_directions
from visualization.loss_landscape.src.theta_eval import CausalLmLandscapeEvaluator


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Measured bilevel RAG loss landscape runner.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--centers", nargs="+", default=["step0", "step100", "step225"])
    parser.add_argument("--objectives", nargs="+", default=None, choices=["rag_eta_loss", "rl_fixed_batch_surrogate"])
    parser.add_argument("--grid-size", type=int, default=None)
    parser.add_argument("--alpha-min", type=float, default=-1.0)
    parser.add_argument("--alpha-max", type=float, default=1.0)
    parser.add_argument("--beta-min", type=float, default=-1.0)
    parser.add_argument("--beta-max", type=float, default=1.0)
    parser.add_argument("--event-step", type=int, default=None)
    parser.add_argument("--validation-step", type=int, default=None)
    parser.add_argument("--max-events", type=int, default=None)
    parser.add_argument("--max-validation-examples", type=int, default=None)
    parser.add_argument("--merge-missing-actors", action="store_true")
    parser.add_argument("--skip-theta-perturbation", action="store_true", help="Use center theta for every alpha; mainly for eta-only debugging.")
    parser.add_argument("--surface-mode", default=None, choices=["joint", "eta2d", "theta2d"], help="Surface family to evaluate.")
    parser.add_argument("--eta-surface-mode", dest="legacy_surface_mode", default=None, choices=["joint", "eta2d", "theta2d"], help="Deprecated alias for --surface-mode.")
    parser.add_argument("--eta-dir-x", default="pca1", help="Eta x-axis: pca1, pca2, update, update_100_225, random1, ...")
    parser.add_argument("--eta-dir-y", default="pca2", help="Eta y-axis for --surface-mode eta2d.")
    parser.add_argument("--eta-direction-normalization", default="trajectory_tensor", choices=["trajectory_tensor", "center_tensor"], help="Per-tensor direction normalization, analogous to filter normalization for model landscapes.")
    parser.add_argument("--eta-direction-scale", type=float, default=1.0, help="Scale applied after per-tensor eta direction normalization.")
    parser.add_argument("--theta-dir-x", default="step0_to_step225", help="Theta x-axis: checkpoint difference such as step0_to_step100, step100_to_step225, or base_to_step225.")
    parser.add_argument("--theta-dir-y", default="step100_to_step225", help="Theta y-axis for --surface-mode theta2d.")
    parser.add_argument("--eta-device", default=None)
    parser.add_argument("--theta-dtype", default="bfloat16")
    parser.add_argument("--theta-device-map", default="auto")
    parser.add_argument("--hydrate-docs", action="store_true", help="Load full candidate text from the original corpus instead of audit-truncated text.")
    parser.add_argument("--dry-run", action="store_true", help="Load data and resolve paths, but do not load models/evaluate surfaces.")
    return parser.parse_args()


def _step225_center(centers: dict[str, dict[str, Any]]) -> dict[str, Any]:
    if "step225" not in centers:
        raise KeyError("Config must contain center id step225 for fixed projection axes")
    return centers["step225"]


def _center_eta_state(center: dict[str, Any], reference_keys: list[str]) -> dict[str, torch.Tensor]:
    return load_adapter_state(eta_adapter_path_for_center(center), reference_keys)


def _resolve_actor_dirs(
    config: dict[str, Any],
    centers: dict[str, dict[str, Any]],
    selected_centers: list[str],
    dirs: dict[str, Path],
    *,
    merge_missing: bool,
) -> dict[str, Path]:
    actors_root = dirs["actors"]
    center_dirs = {}
    for center_id in selected_centers:
        center_dirs[center_id] = ensure_actor_hf(centers[center_id], config, actors_root, merge_missing=merge_missing)
    return center_dirs


def _safe_axis_name(name: str) -> str:
    return "".join(ch if ch.isalnum() else "-" for ch in name)


def _method_name(config: dict[str, Any]) -> str:
    return str(config.get("run", {}).get("display_name") or "BRIDGE")


def _eta_direction_map(
    *,
    args: argparse.Namespace,
    config: dict[str, Any],
    eta_eval: EtaLandscapeEvaluator,
    center_eta: dict[str, torch.Tensor],
    names: list[str],
    seed: int,
) -> dict[str, Any]:
    template_state = adapter_template_state(eta_eval.encoder.model.state_dict(), eta_eval.adapter_keys)
    dense_center = dense_adapter_state(center_eta, eta_eval.adapter_keys, template_state)
    return build_eta_directions(
        config=config,
        names=names,
        reference_keys=eta_eval.adapter_keys,
        template_state=template_state,
        center_state=dense_center,
        seed=seed,
        normalization=args.eta_direction_normalization,
        direction_scale=args.eta_direction_scale,
    )


def _run_eta2d_surfaces(
    *,
    args: argparse.Namespace,
    config: dict[str, Any],
    dirs: dict[str, Path],
    centers: dict[str, dict[str, Any]],
    selected_centers: list[str],
    objectives: list[str],
    eta_eval: EtaLandscapeEvaluator,
    events: list[Any],
    events_meta: dict[str, Any],
    validation: list[Any],
    validation_meta: dict[str, Any],
    alphas: np.ndarray,
    betas: np.ndarray,
    actor_dirs: dict[str, Path],
    theta_max_length: int,
    theta_mbs: int,
    posterior_temperature: float,
    rl_policy_weight: float,
    rl_retriever_weight: float,
    rl_advantage_mode: str,
    seed: int,
) -> None:
    if args.eta_dir_x == args.eta_dir_y:
        raise ValueError("eta-dir-x and eta-dir-y must be different for eta2d surfaces")
    safe_x = _safe_axis_name(args.eta_dir_x)
    safe_y = _safe_axis_name(args.eta_dir_y)

    for center_id in selected_centers:
        center = centers[center_id]
        center_start = time.time()
        print(f"[landscape:eta2d] center={center_id} loading fixed theta={actor_dirs.get(center_id)}")
        theta_eval = CausalLmLandscapeEvaluator(
            model_path=str(actor_dirs[center_id]),
            torch_dtype=args.theta_dtype,
            device_map=args.theta_device_map,
        )
        center_eta = _center_eta_state(center, eta_eval.adapter_keys)
        eta_directions = _eta_direction_map(
            args=args,
            config=config,
            eta_eval=eta_eval,
            center_eta=center_eta,
            names=[args.eta_dir_x, args.eta_dir_y],
            seed=seed,
        )
        x_direction = eta_directions[args.eta_dir_x]
        y_direction = eta_directions[args.eta_dir_y]
        print("[landscape:eta2d] " f"x={args.eta_dir_x} meta={json.dumps(x_direction.metadata, sort_keys=True)}")
        print("[landscape:eta2d] " f"y={args.eta_dir_y} meta={json.dumps(y_direction.metadata, sort_keys=True)}")

        theta_logp_rows, theta_meta = theta_eval.row_logps_for_events(
            events,
            max_length=theta_max_length,
            micro_batch_size=theta_mbs,
        )
        policy = None
        if "rl_fixed_batch_surrogate" in objectives:
            policy = theta_eval.policy_loss(
                validation,
                max_length=theta_max_length,
                micro_batch_size=theta_mbs,
                advantage_mode=rl_advantage_mode,
            )

        rag_z = np.full((len(alphas), len(betas)), np.nan, dtype=np.float32)
        rl_z = np.full((len(alphas), len(betas)), np.nan, dtype=np.float32)
        for ai, alpha in enumerate(alphas):
            for bi, beta in enumerate(betas):
                eta_eval.set_adapter_from_directions(
                    center_state=center_eta,
                    direction_states=[x_direction.state, y_direction.state],
                    coefficients=[float(alpha), float(beta)],
                )
                per_event_logq = eta_eval.event_logqs(events)
                event_ids, ranks, logq_rows = eta_eval.flatten_event_logqs(per_event_logq, events)
                logq_rows = logq_rows.detach().cpu()
                if "rag_eta_loss" in objectives:
                    rag_out = rag_loss_from_logps(
                        event_ids=event_ids,
                        candidate_ranks=ranks,
                        log_q=logq_rows,
                        logp_y=theta_logp_rows.float(),
                        weights=eta_eval.rag_event_weights(events, theta_logp_rows.device),
                    )
                    rag_z[ai, bi] = float(rag_out.loss.detach().cpu())
                if "rl_fixed_batch_surrogate" in objectives:
                    eta_rl = eta_eval.retriever_rl_loss(
                        per_event_logq=per_event_logq,
                        events=events,
                        theta_logp_rows=theta_logp_rows,
                        posterior_temperature=posterior_temperature,
                        credit="posterior_topk",
                    )
                    if policy is None:
                        raise RuntimeError("policy loss was not computed for RL surrogate objective")
                    rl_z[ai, bi] = rl_policy_weight * float(policy.loss.detach().cpu()) + rl_retriever_weight * float(eta_rl.detach().cpu())
            print(f"[landscape:eta2d] center={center_id} eta-x={float(alpha):+.3f} row done")

        common_meta = {
            "center": center_id,
            "center_config": center,
            "method_name": _method_name(config),
            "surface_mode": "eta2d_fixed_theta",
            "objectives": objectives,
            "grid_size": int(len(alphas)),
            "alphas": [float(x) for x in alphas],
            "betas": [float(x) for x in betas],
            "x_axis_label": f"eta {args.eta_dir_x}",
            "y_axis_label": f"eta {args.eta_dir_y}",
            "eta_axis_x": args.eta_dir_x,
            "eta_axis_y": args.eta_dir_y,
            "eta_direction_normalization": args.eta_direction_normalization,
            "eta_direction_scale": float(args.eta_direction_scale),
            "eta_direction_metadata": {args.eta_dir_x: x_direction.metadata, args.eta_dir_y: y_direction.metadata},
            "event_subset": events_meta,
            "validation_subset": validation_meta,
            "theta_axis": "fixed_center_theta",
            "theta_row_meta": theta_meta,
            "policy_loss": float(policy.loss.detach().cpu()) if policy is not None else None,
            "elapsed_s": time.time() - center_start,
            "notes": [
                "Eta2d surfaces fix theta at the center and scan two measured eta-space directions.",
                "PCA/update/random eta directions are built from real LoRA adapter checkpoints and normalized per tensor, analogous to filter normalization in neural loss-landscape plots.",
                "RL surface is a fixed-batch surrogate: reward-weighted policy NLL plus retriever PPO fixed-event term.",
                "RAG surface uses full corpus text when --hydrate-docs is set; otherwise audit candidate text may be truncated. See event_subset metadata.",
            ],
        }
        if "rag_eta_loss" in objectives:
            save_surface(
                dirs["surfaces"] / f"rag_eta2d_fixed_theta_loss_{center_id}_{safe_x}_{safe_y}_{len(alphas)}x{len(betas)}.npz",
                arrays={"alphas": alphas, "betas": betas, "z": rag_z},
                metadata=common_meta,
            )
        if "rl_fixed_batch_surrogate" in objectives:
            save_surface(
                dirs["surfaces"] / f"rl_eta2d_fixed_theta_surrogate_{center_id}_{safe_x}_{safe_y}_{len(alphas)}x{len(betas)}.npz",
                arrays={"alphas": alphas, "betas": betas, "z": rl_z, "policy_loss": np.asarray([float(policy.loss.detach().cpu()) if policy is not None else np.nan], dtype=np.float32)},
                metadata=common_meta,
            )
        del theta_eval
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _run_theta2d_surfaces(
    *,
    args: argparse.Namespace,
    config: dict[str, Any],
    dirs: dict[str, Path],
    centers: dict[str, dict[str, Any]],
    selected_centers: list[str],
    objectives: list[str],
    eta_eval: EtaLandscapeEvaluator,
    events: list[Any],
    events_meta: dict[str, Any],
    validation: list[Any],
    validation_meta: dict[str, Any],
    alphas: np.ndarray,
    betas: np.ndarray,
    actor_dirs: dict[str, Path],
    theta_max_length: int,
    theta_mbs: int,
    posterior_temperature: float,
    rl_policy_weight: float,
    rl_retriever_weight: float,
    rl_advantage_mode: str,
) -> None:
    if args.theta_dir_x == args.theta_dir_y:
        raise ValueError("theta-dir-x and theta-dir-y must be different for theta2d surfaces")
    theta_directions = build_theta_directions(
        config=config,
        centers=centers,
        actors_root=dirs["actors"],
        names=[args.theta_dir_x, args.theta_dir_y],
        merge_missing=args.merge_missing_actors,
    )
    x_direction = theta_directions[args.theta_dir_x]
    y_direction = theta_directions[args.theta_dir_y]
    safe_x = _safe_axis_name(args.theta_dir_x)
    safe_y = _safe_axis_name(args.theta_dir_y)

    for center_id in selected_centers:
        center = centers[center_id]
        center_start = time.time()
        print(f"[landscape:theta2d] center={center_id} loading theta={actor_dirs.get(center_id)}")
        theta_eval = CausalLmLandscapeEvaluator(
            model_path=str(actor_dirs[center_id]),
            torch_dtype=args.theta_dtype,
            device_map=args.theta_device_map,
        )
        center_eta = _center_eta_state(center, eta_eval.adapter_keys)
        eta_eval.set_adapter_state(center_eta)
        fixed_per_event_logq = eta_eval.event_logqs(events)
        event_ids, ranks, fixed_logq_rows = eta_eval.flatten_event_logqs(fixed_per_event_logq, events)
        fixed_logq_rows = fixed_logq_rows.detach().cpu()

        rag_z = np.full((len(alphas), len(betas)), np.nan, dtype=np.float32)
        rl_z = np.full((len(alphas), len(betas)), np.nan, dtype=np.float32)
        policy_z = np.full((len(alphas), len(betas)), np.nan, dtype=np.float32)
        theta_row_meta_by_coord: list[dict[str, Any]] = []
        theta_apply_meta_by_coord: list[dict[str, Any]] = []
        theta_store_cache: dict[str, HfTensorStore] = {}

        for ai, alpha in enumerate(alphas):
            for bi, beta in enumerate(betas):
                if args.skip_theta_perturbation:
                    theta_apply_meta = {"applied": 0, "skipped": 0, "skipped_theta_perturbation": True}
                else:
                    theta_apply_meta = apply_theta_directions(
                        theta_eval.model,
                        center_dir=actor_dirs[center_id],
                        directions=[x_direction, y_direction],
                        coefficients=[float(alpha), float(beta)],
                        store_cache=theta_store_cache,
                    )
                theta_logp_rows, theta_meta = theta_eval.row_logps_for_events(
                    events,
                    max_length=theta_max_length,
                    micro_batch_size=theta_mbs,
                )
                theta_row_meta_by_coord.append({"alpha": float(alpha), "beta": float(beta), **theta_meta})
                theta_apply_meta_by_coord.append({"alpha": float(alpha), "beta": float(beta), **theta_apply_meta})
                if "rag_eta_loss" in objectives:
                    rag_out = rag_loss_from_logps(
                        event_ids=event_ids,
                        candidate_ranks=ranks,
                        log_q=fixed_logq_rows.to(theta_logp_rows.device),
                        logp_y=theta_logp_rows.float(),
                        weights=eta_eval.rag_event_weights(events, theta_logp_rows.device),
                    )
                    rag_z[ai, bi] = float(rag_out.loss.detach().cpu())
                if "rl_fixed_batch_surrogate" in objectives:
                    policy = theta_eval.policy_loss(
                        validation,
                        max_length=theta_max_length,
                        micro_batch_size=theta_mbs,
                        advantage_mode=rl_advantage_mode,
                    )
                    eta_rl = eta_eval.retriever_rl_loss(
                        per_event_logq=fixed_per_event_logq,
                        events=events,
                        theta_logp_rows=theta_logp_rows,
                        posterior_temperature=posterior_temperature,
                        credit="posterior_topk",
                    )
                    policy_z[ai, bi] = float(policy.loss.detach().cpu())
                    rl_z[ai, bi] = rl_policy_weight * float(policy.loss.detach().cpu()) + rl_retriever_weight * float(eta_rl.detach().cpu())
            print(f"[landscape:theta2d] center={center_id} theta-x={float(alpha):+.3f} row done")

        common_meta = {
            "center": center_id,
            "center_config": center,
            "method_name": _method_name(config),
            "surface_mode": "theta2d_fixed_eta",
            "objectives": objectives,
            "grid_size": int(len(alphas)),
            "alphas": [float(x) for x in alphas],
            "betas": [float(x) for x in betas],
            "x_axis_label": f"theta {args.theta_dir_x}",
            "y_axis_label": f"theta {args.theta_dir_y}",
            "theta_axis_x": args.theta_dir_x,
            "theta_axis_y": args.theta_dir_y,
            "theta_direction_metadata": {args.theta_dir_x: x_direction.metadata, args.theta_dir_y: y_direction.metadata},
            "eta_axis": "fixed_center_eta",
            "event_subset": events_meta,
            "validation_subset": validation_meta,
            "theta_apply_meta_by_coord": theta_apply_meta_by_coord,
            "theta_row_meta_by_coord": theta_row_meta_by_coord,
            "elapsed_s": time.time() - center_start,
            "notes": [
                "Theta2d surfaces fix eta at the center and scan two checkpoint-difference theta directions.",
                "Theta directions are streamed from HF safetensors; no dense 3B-parameter direction file is materialized.",
                "RL surface is a fixed-batch surrogate: reward-weighted policy NLL plus retriever PPO fixed-event term.",
            ],
        }
        if "rag_eta_loss" in objectives:
            save_surface(
                dirs["surfaces"] / f"rag_theta2d_fixed_eta_loss_{center_id}_{safe_x}_{safe_y}_{len(alphas)}x{len(betas)}.npz",
                arrays={"alphas": alphas, "betas": betas, "z": rag_z},
                metadata=common_meta,
            )
        if "rl_fixed_batch_surrogate" in objectives:
            save_surface(
                dirs["surfaces"] / f"rl_theta2d_fixed_eta_surrogate_{center_id}_{safe_x}_{safe_y}_{len(alphas)}x{len(betas)}.npz",
                arrays={"alphas": alphas, "betas": betas, "z": rl_z, "policy_loss_grid": policy_z},
                metadata=common_meta,
            )
        del theta_eval
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _run_joint_surfaces(
    *,
    args: argparse.Namespace,
    config: dict[str, Any],
    dirs: dict[str, Path],
    centers: dict[str, dict[str, Any]],
    selected_centers: list[str],
    objectives: list[str],
    eta_eval: EtaLandscapeEvaluator,
    events: list[Any],
    events_meta: dict[str, Any],
    validation: list[Any],
    validation_meta: dict[str, Any],
    alphas: np.ndarray,
    betas: np.ndarray,
    actor_dirs: dict[str, Path],
    theta_max_length: int,
    theta_mbs: int,
    posterior_temperature: float,
    rl_policy_weight: float,
    rl_retriever_weight: float,
    rl_advantage_mode: str,
    seed: int,
) -> None:
    theta_directions = build_theta_directions(
        config=config,
        centers=centers,
        actors_root=dirs["actors"],
        names=[args.theta_dir_x],
        merge_missing=args.merge_missing_actors,
    )
    theta_direction = theta_directions[args.theta_dir_x]
    safe_theta = _safe_axis_name(args.theta_dir_x)
    safe_eta = _safe_axis_name(args.eta_dir_x)

    for center_id in selected_centers:
        center = centers[center_id]
        center_start = time.time()
        print(f"[landscape:joint] center={center_id} loading theta={actor_dirs.get(center_id)}")
        theta_eval = CausalLmLandscapeEvaluator(
            model_path=str(actor_dirs[center_id]),
            torch_dtype=args.theta_dtype,
            device_map=args.theta_device_map,
        )
        center_eta = _center_eta_state(center, eta_eval.adapter_keys)
        eta_directions = _eta_direction_map(
            args=args,
            config=config,
            eta_eval=eta_eval,
            center_eta=center_eta,
            names=[args.eta_dir_x],
            seed=seed,
        )
        eta_direction = eta_directions[args.eta_dir_x]
        print("[landscape:joint] " f"theta={args.theta_dir_x} meta={json.dumps(theta_direction.metadata, sort_keys=True)}")
        print("[landscape:joint] " f"eta={args.eta_dir_x} meta={json.dumps(eta_direction.metadata, sort_keys=True)}")

        eta_logq_rows_by_beta = []
        for beta in betas:
            eta_eval.set_adapter_from_directions(
                center_state=center_eta,
                direction_states=[eta_direction.state],
                coefficients=[float(beta)],
            )
            per_event_logq = eta_eval.event_logqs(events)
            event_ids, ranks, logq_rows = eta_eval.flatten_event_logqs(per_event_logq, events)
            eta_logq_rows_by_beta.append((event_ids, ranks, logq_rows.detach().cpu(), per_event_logq))

        rag_z = np.full((len(alphas), len(betas)), np.nan, dtype=np.float32)
        rl_z = np.full((len(alphas), len(betas)), np.nan, dtype=np.float32)
        policy_loss_by_alpha = []
        theta_row_meta_by_alpha = []
        theta_apply_meta_by_alpha = []
        theta_store_cache: dict[str, HfTensorStore] = {}

        for ai, alpha in enumerate(alphas):
            if args.skip_theta_perturbation:
                theta_apply_meta = {"applied": 0, "skipped": 0, "skipped_theta_perturbation": True}
            else:
                theta_apply_meta = apply_theta_directions(
                    theta_eval.model,
                    center_dir=actor_dirs[center_id],
                    directions=[theta_direction],
                    coefficients=[float(alpha)],
                    store_cache=theta_store_cache,
                )
            theta_apply_meta_by_alpha.append(theta_apply_meta)
            theta_logp_rows, theta_meta = theta_eval.row_logps_for_events(
                events,
                max_length=theta_max_length,
                micro_batch_size=theta_mbs,
            )
            theta_row_meta_by_alpha.append(theta_meta)
            policy = None
            if "rl_fixed_batch_surrogate" in objectives:
                policy = theta_eval.policy_loss(
                    validation,
                    max_length=theta_max_length,
                    micro_batch_size=theta_mbs,
                    advantage_mode=rl_advantage_mode,
                )
                policy_loss_by_alpha.append(float(policy.loss.detach().cpu()))
            for bi, beta in enumerate(betas):
                event_ids, ranks, logq_rows_cpu, per_event_logq = eta_logq_rows_by_beta[bi]
                logq_rows = logq_rows_cpu.to(theta_logp_rows.device)
                if "rag_eta_loss" in objectives:
                    rag_out = rag_loss_from_logps(
                        event_ids=event_ids,
                        candidate_ranks=ranks,
                        log_q=logq_rows,
                        logp_y=theta_logp_rows.float(),
                        weights=eta_eval.rag_event_weights(events, theta_logp_rows.device),
                    )
                    rag_z[ai, bi] = float(rag_out.loss.detach().cpu())
                if "rl_fixed_batch_surrogate" in objectives:
                    eta_rl = eta_eval.retriever_rl_loss(
                        per_event_logq=per_event_logq,
                        events=events,
                        theta_logp_rows=theta_logp_rows,
                        posterior_temperature=posterior_temperature,
                        credit="posterior_topk",
                    )
                    if policy is None:
                        raise RuntimeError("policy loss was not computed for RL surrogate objective")
                    rl_z[ai, bi] = rl_policy_weight * float(policy.loss.detach().cpu()) + rl_retriever_weight * float(eta_rl.detach().cpu())
            print(f"[landscape:joint] center={center_id} theta-alpha={float(alpha):+.3f} row done")

        common_meta = {
            "center": center_id,
            "center_config": center,
            "method_name": _method_name(config),
            "surface_mode": "joint_theta_eta",
            "objectives": objectives,
            "grid_size": int(len(alphas)),
            "alphas": [float(x) for x in alphas],
            "betas": [float(x) for x in betas],
            "x_axis_label": f"theta {args.theta_dir_x}",
            "y_axis_label": f"eta {args.eta_dir_x}",
            "theta_axis": args.theta_dir_x,
            "theta_direction_metadata": {args.theta_dir_x: theta_direction.metadata},
            "eta_axis": args.eta_dir_x,
            "eta_direction_metadata": {args.eta_dir_x: eta_direction.metadata},
            "eta_direction_normalization": args.eta_direction_normalization,
            "eta_direction_scale": float(args.eta_direction_scale),
            "theta_apply_meta_by_alpha": theta_apply_meta_by_alpha,
            "theta_row_meta_by_alpha": theta_row_meta_by_alpha,
            "policy_loss_by_alpha": policy_loss_by_alpha,
            "event_subset": events_meta,
            "validation_subset": validation_meta,
            "elapsed_s": time.time() - center_start,
            "notes": [
                "Joint surfaces scan one theta checkpoint-difference direction and one measured eta trajectory direction.",
                "RL surface is a fixed-batch surrogate: reward-weighted policy NLL plus retriever PPO fixed-event term.",
                "RAG surface uses full corpus text when --hydrate-docs is set; otherwise audit candidate text may be truncated. See event_subset metadata.",
            ],
        }
        if "rag_eta_loss" in objectives:
            save_surface(
                dirs["surfaces"] / f"rag_joint_theta_eta_loss_{center_id}_{safe_theta}_{safe_eta}_{len(alphas)}x{len(betas)}.npz",
                arrays={"alphas": alphas, "betas": betas, "z": rag_z},
                metadata=common_meta,
            )
        if "rl_fixed_batch_surrogate" in objectives:
            save_surface(
                dirs["surfaces"] / f"rl_joint_theta_eta_surrogate_{center_id}_{safe_theta}_{safe_eta}_{len(alphas)}x{len(betas)}.npz",
                arrays={"alphas": alphas, "betas": betas, "z": rl_z, "policy_loss_by_alpha": np.asarray(policy_loss_by_alpha, dtype=np.float32)},
                metadata=common_meta,
            )
        del theta_eval
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def main() -> None:
    args = _parse_args()
    args.surface_mode = args.surface_mode or args.legacy_surface_mode or "joint"
    config = load_config(args.config)
    dirs = create_artifact_dirs(config)
    eval_cfg = config.get("eval", {})
    objectives = args.objectives or list(eval_cfg.get("objectives", ["rag_eta_loss", "rl_fixed_batch_surrogate"]))
    if args.surface_mode == "theta2d" and args.objectives is None:
        objectives = ["rl_fixed_batch_surrogate"]
    grid_size = int(args.grid_size or eval_cfg.get("dry_run_grid_size", 11))
    event_step = int(args.event_step or eval_cfg.get("fixed_event_step", 225))
    validation_step = int(args.validation_step or eval_cfg.get("fixed_validation_step", event_step))
    max_events = int(args.max_events if args.max_events is not None else eval_cfg.get("max_retrieval_events", 512))
    max_validation = int(args.max_validation_examples if args.max_validation_examples is not None else eval_cfg.get("max_validation_examples", 256))
    seed = int(eval_cfg.get("seed", 0))
    internal_topk = int(eval_cfg.get("internal_topk", 20))

    centers = center_by_id(config)
    missing = [center_id for center_id in args.centers if center_id not in centers]
    if missing:
        raise KeyError(f"Unknown center ids: {missing}")

    events, events_meta = load_audit_events(
        config,
        step=event_step,
        max_events=max_events,
        seed=seed,
        internal_topk=internal_topk,
    )
    if args.hydrate_docs:
        hydrate_meta = hydrate_event_docs_from_corpus(events, str(config["run"]["corpus_path"]))
        events_meta["hydration"] = hydrate_meta
        events_meta["candidate_truncated_fraction_after_hydration"] = 0.0
    validation, validation_meta = load_validation_examples(
        config,
        step=validation_step,
        max_examples=max_validation,
        seed=seed,
    )
    write_subset_manifest(
        dirs["eval_subsets"] / f"subset_events{event_step}_val{validation_step}.json",
        events_meta=events_meta,
        validation_meta=validation_meta,
    )

    print(json.dumps({"output_root": str(output_root(config)), "surface_mode": args.surface_mode, "objectives": objectives, "events": events_meta, "validation": validation_meta}, indent=2))
    if args.dry_run:
        return

    eta_device = args.eta_device or ("cuda" if torch.cuda.is_available() else "cpu")
    eta_eval = EtaLandscapeEvaluator(
        model_path=str(config["models"]["base_retriever_model"]),
        index_path=str(config["run"].get("index_path", "./data/search_r1/retriever_index/e5_Flat.index")),
        device=eta_device,
        query_batch_size=int(eval_cfg.get("eta_query_batch_size", 128)),
        q_temperature=float(eval_cfg.get("q_temperature", 1.0)),
        use_fp16=bool(eval_cfg.get("retrieval_use_fp16", True)),
    )

    actor_dirs = _resolve_actor_dirs(
        config,
        centers,
        args.centers,
        dirs,
        merge_missing=args.merge_missing_actors,
    )

    alphas = linspace_grid(grid_size, args.alpha_min, args.alpha_max)
    betas = linspace_grid(grid_size, args.beta_min, args.beta_max)
    theta_max_length = int(eval_cfg.get("theta_max_length", 512))
    theta_mbs = int(eval_cfg.get("theta_micro_batch_size", 4))
    posterior_temperature = float(eval_cfg.get("posterior_temperature", 1.0))
    rl_policy_weight = float(eval_cfg.get("rl_policy_weight", 1.0))
    rl_retriever_weight = float(eval_cfg.get("rl_retriever_weight", 1.0))
    rl_advantage_mode = str(eval_cfg.get("rl_advantage_mode", "reward_centered"))

    common = dict(
        args=args,
        config=config,
        dirs=dirs,
        centers=centers,
        selected_centers=args.centers,
        objectives=objectives,
        eta_eval=eta_eval,
        events=events,
        events_meta=events_meta,
        validation=validation,
        validation_meta=validation_meta,
        alphas=alphas,
        betas=betas,
        actor_dirs=actor_dirs,
        theta_max_length=theta_max_length,
        theta_mbs=theta_mbs,
        posterior_temperature=posterior_temperature,
        rl_policy_weight=rl_policy_weight,
        rl_retriever_weight=rl_retriever_weight,
        rl_advantage_mode=rl_advantage_mode,
    )
    if args.surface_mode == "eta2d":
        _run_eta2d_surfaces(**common, seed=seed)
    elif args.surface_mode == "theta2d":
        _run_theta2d_surfaces(**common)
    elif args.surface_mode == "joint":
        _run_joint_surfaces(**common, seed=seed)
    else:
        raise ValueError(f"Unknown surface_mode: {args.surface_mode}")


if __name__ == "__main__":
    main()
