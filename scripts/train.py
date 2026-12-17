"""Run BRIDGE or VT-Search on one eight-GPU node."""

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from contextlib import ExitStack, closing
from pathlib import Path

from common import ASSETS, MODELS, RETRIEVER, RUNS, source_env

E5 = ASSETS / "models" / RETRIEVER.split("/")[-1]
INDEX = ASSETS / "data/retrieval"
RECIPES = {
    f"{method}-{variant}": model for method in ("bridge", "vt-search") for variant, model in MODELS.items()
}


def gpu_layout(visible, bridge):
    devices = [s.strip() for s in visible.split(",")]
    if len(devices) != 8 or not all(devices) or len(set(devices)) != 8:
        raise ValueError("CUDA_VISIBLE_DEVICES must list eight distinct devices")
    # Ray allocates its four policy ranks and, for BRIDGE, one retriever learner.
    # Only the lookup service sees the remaining GPUs.
    split = 5 if bridge else 4
    return {"ray": devices[:split], "policy_ranks": 4, "eta_ranks": int(bridge), "faiss": devices[split:]}


def overrides(plan, run, work, ports, ray_dir, eos, checkpoint=None, evaluate=False):
    """Compile the paper recipe to Hydra overrides for both methods."""
    retrieval, tool = ports
    smoke = plan["smoke"]
    freq = 1 if smoke else 25
    data = ASSETS / ("data/qa_smoke" if smoke else "data/qa")
    model = ASSETS / "models" / plan["model"].split("/")[-1]
    params = {
        "data": dict(
            train_files=data / "train.parquet",
            val_files=data / "test.parquet",
            seed=42,
            truncation="right",
            train_batch_size=8 if smoke else 512,
            val_batch_size=8 if smoke else 64,
            max_prompt_length=4096,
            max_response_length=4096,
        ),
        "algorithm": {"adv_estimator": "grpo", "kl_ctrl.kl_coef": 0},
        "reward_model": dict(reward_manager="qa_em", launch_reward_fn_async=True),
        "actor_rollout_ref.model": dict(
            path=model, enable_gradient_checkpointing=True, use_remove_padding=True
        ),
        "actor_rollout_ref.actor": {
            "strategy": "fsdp",
            "optim.lr": 1e-6,
            "optim.lr_warmup_steps": 10,
            "ppo_mini_batch_size": 4 if smoke else 64,
            "ppo_micro_batch_size_per_gpu": 1,
            "ppo_max_token_len_per_gpu": 8196,
            "use_dynamic_bsz": True,
            "use_kl_loss": True,
            "kl_loss_coef": 1e-4,
            "kl_loss_type": "low_var_kl",
            "clip_ratio": 0.2,
            "entropy_coeff": 0,
            "fsdp_config.param_offload": True,
            "fsdp_config.optimizer_offload": True,
            "fsdp_config.fsdp_size": -1,
            "checkpoint.save_contents": ["model", "optimizer", "extra", "hf_model"],
        },
        "actor_rollout_ref.ref": {"log_prob_micro_batch_size_per_gpu": 1, "fsdp_config.param_offload": True},
        "actor_rollout_ref.agent": dict(
            enable_agent=True,
            tool_server_url=f"http://127.0.0.1:{tool}/get_observation",
            max_prompt_length=4096,
            max_response_length=4096,
            max_start_length=4096,
            max_obs_length=1024,
            max_turns=2,
            tool_call_timeout=300,
            max_action_length=2048,
            additional_eos_token_ids=eos,
            mask_observations=True,
            force_finish_for_last_turn=False,
            action_stop_tokens=work / "stops.txt",
            enable_mtrl=False,
        ),
        "actor_rollout_ref.rollout": {
            "agent.default_agent_loop": "search_agent",
            "agent.num_workers": 8,
            "tensor_model_parallel_size": 1,
            "log_prob_micro_batch_size_per_gpu": 1,
            "enforce_eager": False,
            "free_cache_engine": False,
            "name": "vllm",
            "gpu_memory_utilization": 0.4,
            "temperature": 1.0,
            "top_p": 1.0,
            "top_k": -1,
            "n": 2 if smoke else 8,
            "max_num_seqs": 8 if smoke else 64,
            "mode": "async",
            "val_kwargs.n": 1,
            "val_kwargs.do_sample": False,
        },
        "+actor_rollout_ref.rollout.engine_kwargs.vllm": {"enable_sleep_mode": False},
        "critic": {"model.path": model, "ppo_micro_batch_size_per_gpu": 1},
        "trainer": dict(
            project_name="BRIDGE",
            experiment_name=run.name,
            n_gpus_per_node=4,
            nnodes=1,
            total_epochs=100,
            total_training_steps=plan["steps"],
            resume_mode="resume_path" if checkpoint else "disable",
            resume_from_path=checkpoint,
            val_only=evaluate,
            val_before_train=evaluate or not checkpoint,
            logger=["console"],
            save_freq=freq,
            test_freq=freq,
            default_local_dir=run / "theta",
            validation_data_dir=work / "validation",
        ),
        "+ray_kwargs.ray_init": {"_temp_dir": ray_dir},
    }
    if plan["joint"]:
        params["+bilevel_rag"] = dict(
            retrieval_audit_dir=work / "retrieval_audit",
            retrieval_audit_freq=freq,
            retrieval_audit_max_events=64,
            retrieval_audit_content_chars=2048,
            retrieval_audit_prefix_chars=1024,
            require_fsdp=True,
            index_path=INDEX / "e5_Flat.index",
            corpus_path=INDEX / "wiki-18.jsonl",
            retriever_model=E5,
            retrieval_embedding_dimension=768,
            runtime_dir=work / "eta/runtime",
            checkpoint_dir=work / "eta/checkpoints",
            reload_url=f"http://127.0.0.1:{retrieval}/reload_adapter",
            eta_lr=1e-5,
            eta_weight_decay=0.0,
            lora_rank=16,
            lora_alpha=16,
            internal_topk=10,
            internal_topk_stage_steps=[100, 150],
            internal_topk_values=[10, 20, 40],
            eta_rl_weight=0.8,
            eta_loss_normalization="none",
            retriever_rl_credit="posterior_topk",
            posterior_temperature=0.5,
            q_temperature=0.4,
            eta_update_stage_steps=[] if smoke else [25, 100],
            eta_update_intervals=[1] if smoke else [2, 4, 8],
            adapter_save_freq=freq,
            retrieval_use_fp16=False,
            doc_vector_mmap=True,
            doc_vector_path=INDEX / "doc_vectors.f32",
            doc_vector_metadata_path=INDEX / "doc_vectors.f32.json",
            theta_likelihood_micro_batch_size=1,
            theta_likelihood_use_dynamic_bsz=True,
            theta_likelihood_sort_rows=True,
            theta_likelihood_max_token_len_per_gpu=4096,
            theta_likelihood_adaptive_bsz=False,
            max_likelihood_length=512,
            eta_query_batch_size=64,
            eta_update_chunk_size=256,
            eta_remote_actor=True,
            eta_actor_num_cpus=4,
            post_update_eta_metrics=True,
            post_update_eta_metric_max_events=64,
        )
    return [
        f"{group}.{k}={json.dumps(v, default=str)}" for group, opts in params.items() for k, v in opts.items()
    ]


def find_checkpoint(run, step, joint):
    root = run / "theta"
    if step is None:
        step = int((root / "latest_checkpointed_iteration.txt").read_text().strip())
    checkpoint = root / f"global_step_{step}"
    required = ["actor", "data.pt"]
    if joint:
        required += ["bilevel_eta/optimizer.pt", "bilevel_eta/eta_state.json", "bilevel_eta/adapter"]
    for item in required:
        if not (checkpoint / item).exists():
            raise FileNotFoundError(checkpoint / item)
    if joint:
        meta = json.loads((checkpoint / "bilevel_eta/eta_state.json").read_text())
        if int(meta["global_step"]) != step:
            raise ValueError("Retriever and policy checkpoint steps disagree")
    return checkpoint


def free_ports():
    with closing(socket.socket()) as a, closing(socket.socket()) as b:
        for sock in (a, b):
            sock.bind(("127.0.0.1", 0))
        return a.getsockname()[1], b.getsockname()[1]


def stop(process):
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=20)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()
    except ProcessLookupError:
        pass


def wait_ready(process, port, log):
    deadline = time.monotonic() + 1800
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"Service failed. See {log}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as response:
                if json.load(response).get("status") == "healthy":
                    return
        except (OSError, ValueError):
            pass
        time.sleep(2)
    raise TimeoutError(f"Service startup timed out. See {log}")


def execute(plan, run, work, checkpoint, evaluate):
    model = ASSETS / "models" / plan["model"].split("/")[-1]
    data = ASSETS / ("data/qa_smoke" if plan["smoke"] else "data/qa")
    required = [
        model / "config.json",
        E5 / "config.json",
        INDEX / "e5_Flat.index",
        INDEX / "wiki-18.jsonl",
        data / "train.parquet",
        data / "test.parquet",
    ]
    if plan["joint"]:
        required.extend([INDEX / "doc_vectors.f32", INDEX / "doc_vectors.f32.json"])
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(f"Prepare this input first: {path}")
    eos = json.loads((model / "config.json").read_text())["eos_token_id"]
    if (model / "generation_config.json").exists():
        eos = json.loads((model / "generation_config.json").read_text()).get("eos_token_id", eos)
    layout = plan["gpu_layout"]
    env = source_env()
    for key in (
        "RAY_ADDRESS",
        "RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES",
        "BILEVEL_RETRIEVER_URL",
        "BILEVEL_RELOAD_URL",
    ):
        env.pop(key, None)
    env.update(
        HF_HUB_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        WANDB_MODE="disabled",
        VLLM_USE_V1="1",
        HYDRA_FULL_ERROR="1",
    )
    work.mkdir(parents=True, exist_ok=checkpoint is not None and not evaluate)
    (work / "stops.txt").write_text("</search>,</answer>")
    if not evaluate:
        (run / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    retriever_port, tool_port = free_ports()
    pool = 40 if plan["joint"] else 3
    with ExitStack() as stack:
        ray_dir = stack.enter_context(tempfile.TemporaryDirectory(prefix="br-", dir="/tmp"))
        args = overrides(
            plan,
            run,
            work,
            (retriever_port, tool_port),
            ray_dir,
            eos if isinstance(eos, list) else [eos],
            checkpoint,
            evaluate,
        )
        (work / "overrides.json").write_text(json.dumps(args, indent=2) + "\n")

        def launch(name, command, devices, port=None):
            log = work / f"{name}.log"
            handle = stack.enter_context(log.open("a"))
            process = subprocess.Popen(
                command,
                env=dict(env, CUDA_VISIBLE_DEVICES=",".join(devices)),
                cwd=work,
                stdout=handle,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            stack.callback(stop, process)
            if port:
                wait_ready(process, port, log)
            return process

        service = [
            os.environ.get("BRIDGE_RETRIEVER_PYTHON", sys.executable),
            "-m",
            "bridge.retrieval.server",
            "--index_path",
            str(INDEX / "e5_Flat.index"),
            "--corpus_path",
            str(INDEX / "wiki-18.jsonl"),
            "--retriever_model",
            str(E5),
            "--topk",
            str(pool),
            "--embedding_dim",
            "768",
            "--encoder_batch_size",
            "64",
            "--q_temperature",
            "0.4",
            "--host",
            "127.0.0.1",
            "--port",
            str(retriever_port),
            "--faiss_gpu",
        ]
        if checkpoint and plan["joint"]:
            service.extend(["--eta_adapter_path", str(checkpoint / "bilevel_eta/adapter")])
        retrieval = launch("retriever", service, layout["faiss"], retriever_port)
        tool = launch(
            "tool",
            [
                sys.executable,
                "-m",
                "bridge.tool_server.server",
                "--host",
                "127.0.0.1",
                "--port",
                str(tool_port),
                "--retriever_url",
                f"http://127.0.0.1:{retriever_port}/retrieve",
                "--topk",
                "3",
                "--internal_topk",
                str(pool),
            ],
            [],
            tool_port,
        )
        trainer = launch("trainer", [sys.executable, "-m", "bridge.trainer.main_ppo", *args], layout["ray"])
        print(f"Follow training in {work / 'trainer.log'}", flush=True)
        while trainer.poll() is None:
            if retrieval.poll() is not None or tool.poll() is not None:
                raise RuntimeError(f"A service exited. Check logs in {work}")
            time.sleep(2)
        if trainer.returncode:
            raise RuntimeError(f"Training failed. See {work / 'trainer.log'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", choices=RECIPES)
    parser.add_argument("--name", help="Output directory name under BRIDGE_RUNS")
    parser.add_argument("--smoke", action="store_true", help="Tiny batches and one step by default")
    parser.add_argument("--steps", type=int, help="Total policy steps, including any restored steps")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true", help="Restore the latest saved step")
    mode.add_argument("--eval-step", type=int, help="Evaluate this saved step in a separate directory")
    parser.add_argument(
        "--dry-run", action="store_true", help="Print the plan without writing or starting services"
    )
    args = parser.parse_args()
    name = args.name or (args.recipe + ("-smoke" if args.smoke else ""))
    if not name or name in (".", "..") or Path(name).name != name:
        parser.error("--name must be a single directory name")
    run = RUNS / name
    joint = args.recipe.startswith("bridge-")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7")
    layout = gpu_layout(visible, joint)
    model = RECIPES[args.recipe]
    steps = args.steps if args.steps is not None else (1 if args.smoke else 250)
    evaluate = args.eval_step is not None
    if steps <= 0 or (evaluate and args.eval_step <= 0):
        parser.error("Step counts must be positive")
    plan = dict(
        recipe=args.recipe,
        model=model,
        joint=joint,
        smoke=args.smoke,
        steps=steps,
        assets=str(ASSETS),
        gpu_layout=layout,
    )
    work = run / f"eval-step-{args.eval_step}" if evaluate else run
    if args.dry_run:
        preview = None
        if args.resume or evaluate:
            preview = run / "theta" / f"global_step_{args.eval_step or 'LATEST'}"
        print(
            json.dumps(
                dict(
                    plan,
                    output=str(work),
                    resume=args.resume,
                    eval_step=args.eval_step,
                    overrides=overrides(
                        plan, run, work, (18000, 18001), "/tmp/preview", [], preview, evaluate=evaluate
                    ),
                ),
                indent=2,
            )
        )
        return
    checkpoint = None
    if args.resume or evaluate:
        previous = json.loads((run / "plan.json").read_text())
        for key in ("recipe", "model", "smoke", "assets"):
            if previous[key] != plan[key]:
                parser.error(f"Original run differs in {key}")
        checkpoint = find_checkpoint(run, args.eval_step, joint)
        if args.steps is None:
            plan["steps"] = previous["steps"]
        if args.resume and int(checkpoint.name.split("_")[-1]) >= plan["steps"]:
            parser.error("The checkpoint already reached the requested total steps")
    if work.exists() and not args.resume:
        parser.error(f"Output exists at {work}. Use --resume or a new --name")
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    execute(plan, run, work, checkpoint, evaluate)


if __name__ == "__main__":
    main()
