"""Resolve the analysis from a completed BRIDGE run."""

import json
import os
from pathlib import Path


def load_config(run):
    root = Path(run).expanduser().resolve()
    plan = json.loads((root / "plan.json").read_text())
    if not plan["joint"] or plan["smoke"]:
        raise ValueError("Select a production BRIDGE run with policy and E5 adapter checkpoints")
    assets = Path(os.environ.get("BRIDGE_ASSETS", plan["assets"])).expanduser().resolve()
    models = assets / "models"
    actor = models / plan["model"].split("/")[-1]
    retrieval = assets / "data/retrieval"
    centers = [dict(id="step0", kind="initialization", theta_path=str(actor), eta_path="fresh_noop_adapter")]
    for step in (100, 225):
        centers.append(
            dict(
                id=f"step{step}",
                kind="checkpoint",
                checkpoint_path=str(root / "theta" / f"global_step_{step}"),
            )
        )
    return {
        "run": dict(
            display_name="BRIDGE",
            checkpoint_root=str(root / "theta"),
            validation_dump_dir=str(root / "validation"),
            retrieval_audit_dir=str(root / "retrieval_audit"),
            corpus_path=str(retrieval / "wiki-18.jsonl"),
            index_path=str(retrieval / "e5_Flat.index"),
        ),
        "models": dict(base_actor_model=str(actor), base_retriever_model=str(models / "e5-base-v2")),
        "centers": centers,
        "projection": dict(checkpoint_steps_for_trajectory=list(range(25, 251, 25))),
        "eval": dict(
            seed=42,
            fixed_event_step=225,
            fixed_validation_step=225,
            dry_run_grid_size=11,
            max_validation_examples=256,
            max_retrieval_events=64,
            theta_max_length=512,
            theta_micro_batch_size=4,
            eta_query_batch_size=64,
            q_temperature=0.4,
            posterior_temperature=0.5,
            eta_rl_weight=0.8,
            retrieval_use_fp16=False,
            internal_topk=40,
        ),
        "storage": dict(output_root=str(root / "landscape")),
    }


def output_root(config):
    return Path(config["storage"]["output_root"])


def create_artifact_dirs(config):
    paths = {
        d: output_root(config) / d for d in ("directions", "eval_subsets", "surfaces", "figures", "actors")
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths
