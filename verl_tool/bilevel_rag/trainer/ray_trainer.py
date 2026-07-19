"""Independent PPO trainer with bilevel RAG eta updates inserted."""

from __future__ import annotations

import os
import uuid
from copy import deepcopy
from pprint import pprint

import numpy as np
import ray
import torch
from omegaconf import OmegaConf
from tqdm import tqdm

import verl.experimental.agent_loop
import verl.trainer.ppo.ray_trainer
import verl.workers.rollout.vllm_rollout.vllm_async_server
from verl import DataProto
from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto
from verl.trainer.ppo.core_algos import AdvantageEstimator, agg_loss
from verl.trainer.ppo.ray_trainer import (
    AbstractCurriculumSampler,
    Role,
    RolloutSkip,
    apply_kl_penalty,
    compute_advantage,
    compute_response_mask,
)
from verl.utils.checkpoint.checkpoint_manager import should_save_ckpt_esi
from verl.utils.debug import marked_timer
from verl.utils.metric import reduce_metrics
from verl.utils.tracking import Tracking

from verl_tool.agent_loop import AgentLoopManager as _DefaultAgentLoopManager
from verl_tool.bilevel_rag.agent_loop import AgentLoopManager as BilevelAgentLoopManager
from verl_tool.bilevel_rag.agent_loop import VerlToolAgentLoop as _BilevelLoopRegistration
from verl_tool.bilevel_rag.eta.actor import BilevelEtaWorker
from verl_tool.bilevel_rag.eta.updater import BilevelEtaManager, EtaSchedule, post_retriever_reload
from verl_tool.bilevel_rag.trainer.eta_gpu_env import bilevel_eta_gpu_env_vars
from verl_tool.bilevel_rag.rag.events import build_likelihood_rows, extract_bilevel_events, truncate_bilevel_events
from verl_tool.bilevel_rag.rag.retrieval_audit import write_retrieval_audit
from verl_tool.trainer.ppo.metric_util import compute_data_metrics, process_validation_metrics
from verl_tool.trainer.ppo.ray_trainer import AgentRayPPOTrainer
from verl_tool.trainer.ppo.reward import compute_reward, compute_reward_async
from verl_tool.workers.rollout.vllm_rollout.vllm_async_server import VerlToolvLLMHttpServer

_ = _BilevelLoopRegistration
verl.experimental.agent_loop.AgentLoopManager = BilevelAgentLoopManager
verl.trainer.ppo.ray_trainer.compute_reward = compute_reward
verl.trainer.ppo.ray_trainer.compute_reward_async = compute_reward_async
verl.trainer.ppo.ray_trainer.compute_data_metrics = compute_data_metrics
verl.trainer.ppo.ray_trainer.process_validation_metrics = process_validation_metrics
verl.workers.rollout.vllm_rollout.vllm_async_server.vLLMHttpServer = VerlToolvLLMHttpServer


class BilevelRayPPOTrainer(AgentRayPPOTrainer):
    """verl-tool PPO trainer plus a single LoRA eta update."""

    def _ensure_eta_manager(self) -> BilevelEtaManager:
        if not hasattr(self, "_bilevel_eta_manager"):
            self._bilevel_eta_manager = BilevelEtaManager(self.config)
        return self._bilevel_eta_manager

    def _eta_remote_actor_enabled(self) -> bool:
        return bool(self.config.get("bilevel_rag", {}).get("eta_remote_actor", False))

    def _ensure_eta_schedule(self) -> EtaSchedule:
        if not hasattr(self, "_bilevel_eta_schedule"):
            self._bilevel_eta_schedule = EtaSchedule(self.config)
        return self._bilevel_eta_schedule

    def _ensure_eta_actor(self):
        if getattr(self, "_bilevel_eta_actor", None) is None:
            cfg = self.config.get("bilevel_rag", {})
            options: dict = {"num_cpus": int(cfg.get("eta_actor_num_cpus", 4))}
            env_vars = bilevel_eta_gpu_env_vars(
                enabled=cfg.get("eta_actor_use_gpu"),
                device=cfg.get("eta_actor_gpu_device"),
            )
            if env_vars is not None:
                # Safe on a leaf actor only: runtime envs inherit to descendants,
                # and this actor has none (see eta/actor.py and smoke 8069798).
                options["runtime_env"] = {"env_vars": env_vars}
                print(f"[bilevel_eta] eta actor runtime env: {env_vars}", flush=True)
            config_container = OmegaConf.to_container(self.config, resolve=True)
            self._bilevel_eta_actor = ray.remote(BilevelEtaWorker).options(**options).remote(config_container)
            device = ray.get(self._bilevel_eta_actor.device.remote())
            print(f"[bilevel_eta] remote eta actor ready on device={device}", flush=True)
        return self._bilevel_eta_actor

    def _notify_retriever_reload(self, global_step: int) -> None:
        cfg = self.config.get("bilevel_rag", {})
        reload_url = cfg.get("reload_url")
        if not reload_url:
            return
        from pathlib import Path

        runtime_dir = Path(str(cfg.get("runtime_dir", "/ephemeral/verl-tool/bilevel-rag/runtime")))
        post_retriever_reload(
            str(reload_url),
            adapter_path=runtime_dir / "eta_latest",
            version=f"global_step_{global_step}",
            q_temperature=self._ensure_eta_schedule().q_temperature_at(global_step),
        )

    def _eta_update_dispatch(self, events, theta_logp_rows, global_step: int, is_last_step: bool, *, rl_only: bool) -> dict:
        if not self._eta_remote_actor_enabled():
            manager = self._ensure_eta_manager()
            if rl_only:
                return manager.update_rl_only(events, global_step=global_step, is_last_step=is_last_step).metrics
            return manager.update(events, theta_logp_rows, global_step=global_step, is_last_step=is_last_step).metrics
        if getattr(self, "_bilevel_eta_actor_failed", False):
            return {"bilevel/eta_update_failed": 1.0, "bilevel/eta_update_skipped": 1.0}
        try:
            actor = self._ensure_eta_actor()
            if rl_only:
                metrics = ray.get(actor.update_rl_only.remote(events, global_step=global_step, is_last_step=is_last_step))
            else:
                metrics = ray.get(
                    actor.update.remote(events, theta_logp_rows, global_step=global_step, is_last_step=is_last_step)
                )
            self._notify_retriever_reload(global_step)
            return metrics
        except Exception as exc:
            # Degrade instead of dying: theta training continues, eta updates stop loudly.
            print(
                f"[bilevel_eta] remote eta update failed at step {global_step}; "
                f"skipping all further eta updates: {exc}",
                flush=True,
            )
            self._bilevel_eta_actor_failed = True
            return {"bilevel/eta_update_failed": 1.0, "bilevel/eta_update_skipped": 1.0}

    def _bilevel_max_length(self) -> int:
        cfg = self.config.get("bilevel_rag", {})
        if cfg.get("max_likelihood_length") is not None:
            return int(cfg.max_likelihood_length)
        rollout = self.config.actor_rollout_ref.rollout
        max_model_len = rollout.get("max_model_len")
        return int(max_model_len or (rollout.prompt_length + rollout.response_length))

    def _compute_theta_logp_rows(self, events) -> tuple[torch.Tensor, dict[str, float]]:
        rows = build_likelihood_rows(events)
        if not rows["event_ids"]:
            return torch.empty(0), {"bilevel/theta_likelihood_rows": 0.0}
        cfg = self.config.get("bilevel_rag", {})
        proto = DataProto.from_dict(
            tensors={},
            non_tensors={key: np.array(value, dtype=object) for key, value in rows.items()},
            meta_info={
                "temperature": float(self.config.actor_rollout_ref.rollout.temperature),
                "max_length": self._bilevel_max_length(),
                "micro_batch_size": int(cfg.get("theta_likelihood_micro_batch_size", 1)),
                "use_dynamic_bsz": bool(cfg.get("theta_likelihood_use_dynamic_bsz", True)),
                "sort_rows": bool(cfg.get("theta_likelihood_sort_rows", True)),
                "adaptive_bsz": bool(cfg.get("theta_likelihood_adaptive_bsz", False)),
                "max_token_len_per_gpu": int(cfg.get("theta_likelihood_max_token_len_per_gpu", 8192)),
            },
        )
        proto, pad_size = pad_dataproto_to_divisor(proto, self.actor_rollout_wg.world_size)
        out = self.actor_rollout_wg.compute_bilevel_logp(proto)
        out = unpad_dataproto(out, pad_size)
        logp = out.batch["bilevel_logp"].detach().cpu().float()
        row_lengths = out.batch["bilevel_row_length"].detach().cpu().float()
        row_truncated = out.batch["bilevel_row_truncated"].detach().cpu().float()
        metrics = {
            "bilevel/theta_likelihood_rows": float(logp.numel()),
            "bilevel/theta_likelihood_seq_len_max": float(row_lengths.max()) if row_lengths.numel() else 0.0,
            "bilevel/theta_likelihood_seq_len_mean": float(row_lengths.mean()) if row_lengths.numel() else 0.0,
            "bilevel/theta_likelihood_truncation_frac": float(row_truncated.mean()) if row_truncated.numel() else 0.0,
        }
        if "bilevel_row_num_micro_batches" in out.batch:
            row_num_micro_batches = out.batch["bilevel_row_num_micro_batches"].detach().cpu().float()
            metrics["bilevel/theta_likelihood_num_micro_batches"] = (
                float(row_num_micro_batches.max()) if row_num_micro_batches.numel() else 0.0
            )
        if "bilevel_row_max_token_len_per_gpu" in out.batch:
            row_max_token_len = out.batch["bilevel_row_max_token_len_per_gpu"].detach().cpu().float()
            metrics["bilevel/theta_likelihood_max_token_len_per_gpu"] = (
                float(row_max_token_len.max()) if row_max_token_len.numel() else 0.0
            )
        timing_keys = {
            "bilevel_row_payload_s": "bilevel/theta_likelihood_payload_s",
            "bilevel_row_microbatch_prep_s": "bilevel/theta_likelihood_microbatch_prep_s",
            "bilevel_row_forward_s": "bilevel/theta_likelihood_forward_s",
        }
        for tensor_key, metric_key in timing_keys.items():
            if tensor_key in out.batch:
                value = out.batch[tensor_key].detach().cpu().float()
                metrics[metric_key] = float(value.max()) if value.numel() else 0.0
        return logp, metrics

    def _maybe_write_retrieval_audit(self, events, global_step: int, is_last_step: bool) -> dict[str, float]:
        cfg = self.config.get("bilevel_rag", {})
        audit_dir = cfg.get("retrieval_audit_dir")
        audit_freq = int(cfg.get("retrieval_audit_freq", 0) or 0)
        if not audit_dir or audit_freq <= 0:
            return {}
        if not (is_last_step or global_step % audit_freq == 0):
            return {}

        path = os.path.join(str(audit_dir), f"global_step_{global_step}.jsonl")
        try:
            written = write_retrieval_audit(
                events,
                path,
                global_step=global_step,
                max_events=int(cfg.get("retrieval_audit_max_events", 0) or 0),
                content_chars=int(cfg.get("retrieval_audit_content_chars", 2048)),
                prefix_chars=int(cfg.get("retrieval_audit_prefix_chars", 1024)),
            )
        except Exception as exc:
            print(f"Warning: failed to write bilevel retrieval audit at step {global_step}: {exc}")
            return {"bilevel/retrieval_audit_failed": 1.0}

        print(f"Wrote bilevel retrieval audit: {path} ({written} events)")
        return {"bilevel/retrieval_audit_events": float(written)}

    def _run_bilevel_updates(self, batch: DataProto, global_step: int, is_last_step: bool):
        events = extract_bilevel_events(
            batch,
            max_gold_answers=int(self.config.get("bilevel_rag", {}).get("max_gold_answers", 4)),
        )
        if not events:
            return {}, batch

        cfg = self.config.get("bilevel_rag", {})
        eta_updates_disabled = bool(cfg.get("disable_eta_updates", False))
        # Schedule queries are local either way: EtaSchedule for the remote-actor
        # mode (no model load in the driver), the manager itself otherwise.
        if eta_updates_disabled:
            eta_provider = None
        elif self._eta_remote_actor_enabled():
            eta_provider = self._ensure_eta_schedule()
        else:
            eta_provider = self._ensure_eta_manager()
        if eta_provider is None:
            internal_topk = int(cfg.get("internal_topk", 10))
            eta_rl_weight = float(cfg.get("eta_rl_weight", 0.0))
            q_temperature = float(cfg.get("q_temperature", 1.0))
            posterior_temperature = float(cfg.get("posterior_temperature", 1.0))
        else:
            internal_topk = eta_provider.internal_topk_at(global_step)
            eta_rl_weight = eta_provider.eta_rl_weight_at(global_step)
            q_temperature = eta_provider.q_temperature_at(global_step)
            posterior_temperature = eta_provider.posterior_temperature_at(global_step)
        raw_candidate_count = sum(len(event.faiss_indices) for event in events)
        events = truncate_bilevel_events(events, internal_topk)
        metrics = {
            "bilevel/internal_topk": float(internal_topk),
            "bilevel/eta_rl_weight": float(eta_rl_weight),
            "bilevel/q_temperature": float(q_temperature),
            "bilevel/posterior_temperature": float(posterior_temperature),
            "bilevel/raw_candidate_count": float(raw_candidate_count),
            "bilevel/candidate_count": float(sum(len(event.faiss_indices) for event in events)),
        }
        if not events:
            metrics["bilevel/num_events"] = 0.0
            return metrics, batch

        metrics.update(self._maybe_write_retrieval_audit(events, global_step, is_last_step))
        if eta_updates_disabled:
            metrics.update({
                "bilevel/num_events": float(len(events)),
                "bilevel/eta_update_skipped": 1.0,
                "bilevel/eta_updates_disabled": 1.0,
            })
            return metrics, batch

        if eta_provider is None:
            raise RuntimeError("eta provider missing while eta updates are enabled")
        interval = eta_provider.eta_update_interval(global_step)
        if not eta_provider.should_update(global_step):
            metrics.update({
                "bilevel/num_events": float(len(events)),
                "bilevel/eta_update_skipped": 1.0,
                "bilevel/eta_update_interval": float(interval),
            })
            return metrics, batch

        if not eta_provider.uses_theta_likelihood(global_step):
            metrics.update(self._eta_update_dispatch(events, None, global_step, is_last_step, rl_only=True))
            return metrics, batch

        theta_logp_rows, theta_metrics = self._compute_theta_logp_rows(events)
        metrics.update(theta_metrics)
        metrics.update(self._eta_update_dispatch(events, theta_logp_rows, global_step, is_last_step, rl_only=False))
        return metrics, batch


    def _checkpoint_root_dir(self) -> str:
        checkpoint_folder = self.config.trainer.default_local_dir
        if not os.path.isabs(checkpoint_folder):
            checkpoint_folder = os.path.join(os.getcwd(), checkpoint_folder)
        return checkpoint_folder

    def _global_step_checkpoint_dir(self, global_step: int | None = None) -> str:
        step = self.global_steps if global_step is None else global_step
        return os.path.join(self._checkpoint_root_dir(), f"global_step_{step}")

    def _loaded_global_step_checkpoint_dir(self) -> str:
        if self.config.trainer.resume_mode == "resume_path" and self.config.trainer.resume_from_path:
            checkpoint_folder = str(self.config.trainer.resume_from_path)
            if not os.path.isabs(checkpoint_folder):
                checkpoint_folder = os.path.join(os.getcwd(), checkpoint_folder)
            return checkpoint_folder
        return self._global_step_checkpoint_dir(self.global_steps)

    def _load_bilevel_eta_checkpoint_if_resumed(self) -> None:
        if self.global_steps <= 0:
            return
        global_step_dir = self._loaded_global_step_checkpoint_dir()
        remote = self._eta_remote_actor_enabled()
        try:
            if remote:
                metadata = ray.get(self._ensure_eta_actor().load_checkpoint.remote(global_step_dir))
            else:
                metadata = self._ensure_eta_manager().load_checkpoint(global_step_dir)
        except FileNotFoundError:
            if not bool(self.config.get("bilevel_rag", {}).get("allow_missing_eta_checkpoint", False)):
                raise
            metadata = {"global_step": self.global_steps, "adapter_path": "fresh_or_initial_eta"}
            print(
                "No bilevel eta checkpoint found in resumed theta checkpoint; "
                "initialized eta from bilevel_rag.initial_eta_adapter_path or a fresh adapter."
            )
        if metadata.get("global_step") is not None and int(metadata["global_step"]) != int(self.global_steps):
            raise ValueError(
                f"Bilevel eta checkpoint step {metadata['global_step']} does not match trainer step {self.global_steps}"
            )
        if remote:
            ray.get(self._ensure_eta_actor().save_runtime.remote(global_step=self.global_steps, is_last_step=False))
            self._notify_retriever_reload(self.global_steps)
        else:
            self._ensure_eta_manager().save_runtime_and_maybe_checkpoint(
                global_step=self.global_steps, is_last_step=False
            )
        print(f"Loaded bilevel eta checkpoint from {os.path.join(global_step_dir, 'bilevel_eta')}")

    def _save_checkpoint(self):
        from verl.utils.fs import local_mkdir_safe

        local_global_step_folder = self._global_step_checkpoint_dir(self.global_steps)
        print(f"local_global_step_folder: {local_global_step_folder}")

        actor_local_path = os.path.join(local_global_step_folder, "actor")
        actor_remote_path = (
            None
            if self.config.trainer.default_hdfs_dir is None
            else os.path.join(self.config.trainer.default_hdfs_dir, f"global_step_{self.global_steps}", "actor")
        )

        remove_previous_ckpt_in_save = self.config.trainer.get("remove_previous_ckpt_in_save", False)
        if remove_previous_ckpt_in_save:
            print(
                "Warning: remove_previous_ckpt_in_save is deprecated,"
                + " set max_actor_ckpt_to_keep=1 and max_critic_ckpt_to_keep=1 instead"
            )
        max_actor_ckpt_to_keep = (
            self.config.trainer.get("max_actor_ckpt_to_keep", None) if not remove_previous_ckpt_in_save else 1
        )
        max_critic_ckpt_to_keep = (
            self.config.trainer.get("max_critic_ckpt_to_keep", None) if not remove_previous_ckpt_in_save else 1
        )

        self.actor_rollout_wg.save_checkpoint(
            actor_local_path, actor_remote_path, self.global_steps, max_ckpt_to_keep=max_actor_ckpt_to_keep
        )

        if self.use_critic:
            critic_local_path = os.path.join(local_global_step_folder, str(Role.Critic))
            critic_remote_path = (
                None
                if self.config.trainer.default_hdfs_dir is None
                else os.path.join(self.config.trainer.default_hdfs_dir, f"global_step_{self.global_steps}", str(Role.Critic))
            )
            self.critic_wg.save_checkpoint(
                critic_local_path, critic_remote_path, self.global_steps, max_ckpt_to_keep=max_critic_ckpt_to_keep
            )

        local_mkdir_safe(local_global_step_folder)
        dataloader_local_path = os.path.join(local_global_step_folder, "data.pt")
        torch.save(self.train_dataloader.state_dict(), dataloader_local_path)

        if self._eta_remote_actor_enabled():
            eta_root = ray.get(
                self._ensure_eta_actor().save_checkpoint.remote(
                    local_global_step_folder, global_step=self.global_steps
                )
            )
        else:
            eta_root = self._ensure_eta_manager().save_checkpoint(
                local_global_step_folder, global_step=self.global_steps
            )
        print(f"bilevel_eta_checkpoint_folder: {eta_root}")

        latest_path = os.path.join(self._checkpoint_root_dir(), "latest_checkpointed_iteration.txt")
        tmp_latest_path = latest_path + ".tmp"
        with open(tmp_latest_path, "w", encoding="utf-8") as f:
            f.write(str(self.global_steps))
        os.replace(tmp_latest_path, latest_path)

    def _apply_checkpoint_retention(self, val_metrics) -> dict[str, float]:
        cfg = self.config.get("bilevel_rag", {})
        if not bool(cfg.get("checkpoint_retention_enabled", False)):
            return {}
        try:
            from verl_tool.bilevel_rag.trainer.checkpoint_retention import update_checkpoint_retention

            result = update_checkpoint_retention(
                self._checkpoint_root_dir(),
                step=self.global_steps,
                validation_metrics=val_metrics,
                keep_best=int(cfg.get("checkpoint_retention_keep_best", 2)),
                final_step=self.total_training_steps,
                min_metrics=int(cfg.get("checkpoint_retention_min_metrics", 1)),
            )
        except Exception as exc:
            print(f"Warning: checkpoint retention failed safely without deleting: {exc}", flush=True)
            return {"checkpoint_retention/error": 1.0}
        print(f"Checkpoint retention: {result}", flush=True)
        metrics = {
            "checkpoint_retention/verified": float(result["verified"]),
            "checkpoint_retention/kept": float(len(result["kept_steps"])),
            "checkpoint_retention/deleted": float(len(result["deleted_steps"])),
        }
        if result["score"] is not None:
            name = (
                "checkpoint_retention/mirage_choice_acc_macro"
                if "choice_acc" in result["score_name"]
                else "checkpoint_retention/qa_macro_score"
            )
            metrics[name] = float(result["score"])
        return metrics

    def fit(self):
        logger = Tracking(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
            default_backend=self.config.trainer.logger,
            config=OmegaConf.to_container(self.config, resolve=True),
        )

        self.global_steps = 0
        self._load_checkpoint()
        self._load_bilevel_eta_checkpoint_if_resumed()

        if self.val_reward_fn is not None and self.config.trainer.get("val_before_train", True):
            val_metrics = self._validate()
            assert val_metrics, f"{val_metrics=}"
            pprint(f"Initial validation metrics: {val_metrics}")
            logger.log(data=val_metrics, step=self.global_steps)
            if self.config.trainer.get("val_only", False):
                return

        if self.config.actor_rollout_ref.rollout.get("skip_rollout", False):
            rollout_skip = RolloutSkip(self.config, self.actor_rollout_wg)
            rollout_skip.wrap_generate_sequences()

        progress_bar = tqdm(total=self.total_training_steps, initial=self.global_steps, desc="Training Progress")
        self.global_steps += 1
        last_val_metrics = None
        self.max_steps_duration = 0
        prev_step_profile = False
        curr_step_profile = (
            self.global_steps in self.config.global_profiler.steps
            if self.config.global_profiler.steps is not None
            else False
        )
        next_step_profile = False

        for epoch in range(self.config.trainer.total_epochs):
            for batch_dict in self.train_dataloader:
                metrics = {}
                timing_raw = {}
                val_metrics = None

                with marked_timer("start_profile", timing_raw):
                    self._start_profiling(
                        not prev_step_profile and curr_step_profile
                        if self.config.global_profiler.profile_continuous_steps
                        else curr_step_profile
                    )
                batch: DataProto = DataProto.from_single_dict(batch_dict)
                batch.non_tensor_batch["uid"] = np.array([str(uuid.uuid4()) for _ in range(len(batch.batch))], dtype=object)
                gen_batch = self._get_gen_batch(batch)
                gen_batch.meta_info["global_steps"] = self.global_steps
                gen_batch_output = gen_batch.repeat(
                    repeat_times=self.config.actor_rollout_ref.rollout.n, interleave=True
                )
                is_last_step = self.global_steps >= self.total_training_steps

                with marked_timer("step", timing_raw):
                    with marked_timer("gen", timing_raw, color="red"):
                        if not self.async_rollout_mode:
                            gen_batch_output = self.actor_rollout_wg.generate_sequences(gen_batch_output)
                        else:
                            gen_batch_output = self.async_rollout_manager.generate_sequences(gen_batch_output)
                        timing_raw.update(gen_batch_output.meta_info["timing"])
                        gen_batch_output.meta_info.pop("timing", None)

                    if self.config.algorithm.adv_estimator == AdvantageEstimator.REMAX:
                        if self.reward_fn is None:
                            raise ValueError("A reward_fn is required for REMAX advantage estimation.")
                        with marked_timer("gen_max", timing_raw, color="purple"):
                            gen_baseline_batch = deepcopy(gen_batch)
                            gen_baseline_batch.meta_info["do_sample"] = False
                            if not self.async_rollout_mode:
                                gen_baseline_output = self.actor_rollout_wg.generate_sequences(gen_baseline_batch)
                            else:
                                gen_baseline_output = self.async_rollout_manager.generate_sequences(gen_baseline_batch)
                            batch = batch.union(gen_baseline_output)
                            rm_scores = None
                            if self.use_rm and "rm_scores" not in batch.batch.keys():
                                rm_scores = self.rm_wg.compute_rm_score(batch)
                                batch = batch.union(rm_scores)
                            reward_baseline_tensor, _ = compute_reward(batch, self.reward_fn)
                            reward_baseline_tensor = reward_baseline_tensor.sum(dim=-1)
                            keys_to_pop = set(gen_baseline_output.batch.keys())
                            if rm_scores is not None:
                                keys_to_pop.update(rm_scores.batch.keys())
                            batch.pop(batch_keys=list(keys_to_pop))
                            batch.batch["reward_baselines"] = reward_baseline_tensor
                            del rm_scores, gen_baseline_batch, gen_baseline_output

                    batch = batch.repeat(repeat_times=self.config.actor_rollout_ref.rollout.n, interleave=True)
                    batch = batch.union(gen_batch_output)
                    if "response_mask" not in batch.batch.keys():
                        batch.batch["response_mask"] = compute_response_mask(batch)
                    if self.config.trainer.balance_batch:
                        self._balance_batch(batch, metrics=metrics)
                    batch.meta_info["global_token_num"] = torch.sum(batch.batch["attention_mask"], dim=-1).tolist()

                    with marked_timer("reward", timing_raw, color="yellow"):
                        if self.use_rm and "rm_scores" not in batch.batch.keys():
                            reward_tensor = self.rm_wg.compute_rm_score(batch)
                            batch = batch.union(reward_tensor)
                        if self.config.reward_model.launch_reward_fn_async:
                            future_reward = compute_reward_async.remote(data=batch, config=self.config, tokenizer=self.tokenizer)
                        else:
                            reward_tensor, reward_extra_infos_dict = compute_reward(batch, self.reward_fn)

                    with marked_timer("old_log_prob", timing_raw, color="blue"):
                        old_log_prob = self.actor_rollout_wg.compute_log_prob(batch)
                        entropys = old_log_prob.batch["entropys"]
                        entropy_agg = agg_loss(
                            loss_mat=entropys,
                            loss_mask=batch.batch["response_mask"],
                            loss_agg_mode=self.config.actor_rollout_ref.actor.loss_agg_mode,
                        )
                        metrics.update({"actor/entropy": entropy_agg.detach().item()})
                        old_log_prob.batch.pop("entropys")
                        batch = batch.union(old_log_prob)

                    if self.use_reference_policy:
                        with marked_timer(str(Role.RefPolicy), timing_raw, color="olive"):
                            if not self.ref_in_actor:
                                ref_log_prob = self.ref_policy_wg.compute_ref_log_prob(batch)
                            else:
                                ref_log_prob = self.actor_rollout_wg.compute_ref_log_prob(batch)
                            batch = batch.union(ref_log_prob)

                    if self.use_critic:
                        with marked_timer("values", timing_raw, color="cyan"):
                            values = self.critic_wg.compute_values(batch)
                            batch = batch.union(values)

                    with marked_timer("adv", timing_raw, color="brown"):
                        if self.config.reward_model.launch_reward_fn_async:
                            reward_tensor, reward_extra_infos_dict = ray.get(future_reward)
                        batch.batch["token_level_scores"] = reward_tensor
                        if reward_extra_infos_dict:
                            batch.non_tensor_batch.update({k: np.array(v, dtype=object) for k, v in reward_extra_infos_dict.items()})
                        if self.config.algorithm.use_kl_in_reward:
                            batch, kl_metrics = apply_kl_penalty(
                                batch, kl_ctrl=self.kl_ctrl_in_reward, kl_penalty=self.config.algorithm.kl_penalty
                            )
                            metrics.update(kl_metrics)
                        else:
                            batch.batch["token_level_rewards"] = batch.batch["token_level_scores"]
                        batch, is_metrics = self.compute_rollout_importance_weights_and_add_to_batch(batch)
                        metrics.update(is_metrics)
                        batch = compute_advantage(
                            batch,
                            adv_estimator=self.config.algorithm.adv_estimator,
                            gamma=self.config.algorithm.gamma,
                            lam=self.config.algorithm.lam,
                            num_repeat=self.config.actor_rollout_ref.rollout.n,
                            norm_adv_by_std_in_grpo=self.config.algorithm.get("norm_adv_by_std_in_grpo", True),
                            config=self.config.algorithm,
                        )

                    with marked_timer("bilevel_eta", timing_raw, color="purple"):
                        bilevel_metrics, batch = self._run_bilevel_updates(batch, self.global_steps, is_last_step)
                        metrics.update(bilevel_metrics)

                    freeze_theta = bool(self.config.get("bilevel_rag", {}).get("freeze_theta", False))
                    if self.use_critic and not freeze_theta:
                        with marked_timer("update_critic", timing_raw, color="pink"):
                            critic_output = self.critic_wg.update_critic(batch)
                        metrics.update(reduce_metrics(critic_output.meta_info["metrics"]))
                    elif self.use_critic:
                        metrics["bilevel/critic_update_skipped_freeze_theta"] = 1.0

                    if self.config.trainer.critic_warmup <= self.global_steps and not freeze_theta:
                        with marked_timer("update_actor", timing_raw, color="red"):
                            batch.meta_info["multi_turn"] = self.config.actor_rollout_ref.rollout.multi_turn.enable
                            actor_output = self.actor_rollout_wg.update_actor(batch)
                        metrics.update(reduce_metrics(actor_output.meta_info["metrics"]))
                    elif freeze_theta:
                        metrics["bilevel/theta_update_skipped_freeze_theta"] = 1.0

                    rollout_data_dir = self.config.trainer.get("rollout_data_dir", None)
                    if rollout_data_dir:
                        self._log_rollout_data(batch, reward_extra_infos_dict, timing_raw, rollout_data_dir)

                if (
                    self.val_reward_fn is not None
                    and self.config.trainer.test_freq > 0
                    and (is_last_step or self.global_steps % self.config.trainer.test_freq == 0)
                ):
                    with marked_timer("testing", timing_raw, color="green"):
                        val_metrics: dict = self._validate()
                        if is_last_step:
                            last_val_metrics = val_metrics
                    metrics.update(val_metrics)

                esi_close_to_expiration = should_save_ckpt_esi(
                    max_steps_duration=self.max_steps_duration,
                    redundant_time=self.config.trainer.esi_redundant_time,
                )
                if self.config.trainer.save_freq > 0 and (
                    is_last_step or self.global_steps % self.config.trainer.save_freq == 0 or esi_close_to_expiration
                ):
                    if esi_close_to_expiration:
                        print("Force saving checkpoint: ESI instance expiration approaching.")
                    with marked_timer("save_checkpoint", timing_raw, color="green"):
                        self._save_checkpoint()
                    metrics.update(self._apply_checkpoint_retention(val_metrics))

                with marked_timer("stop_profile", timing_raw):
                    next_step_profile = (
                        self.global_steps + 1 in self.config.global_profiler.steps
                        if self.config.global_profiler.steps is not None
                        else False
                    )
                    self._stop_profiling(
                        curr_step_profile and not next_step_profile
                        if self.config.global_profiler.profile_continuous_steps
                        else curr_step_profile
                    )
                    prev_step_profile = curr_step_profile
                    curr_step_profile = next_step_profile

                steps_duration = timing_raw["step"]
                self.max_steps_duration = max(self.max_steps_duration, steps_duration)
                metrics.update({"training/global_step": self.global_steps, "training/epoch": epoch})
                metrics.update(compute_data_metrics(batch=batch, use_critic=self.use_critic))
                from verl.trainer.ppo.metric_utils import compute_throughout_metrics, compute_timing_metrics

                metrics.update(compute_timing_metrics(batch=batch, timing_raw=timing_raw))
                metrics.update(
                    compute_throughout_metrics(
                        batch=batch, timing_raw=timing_raw, n_gpus=self.resource_pool_manager.get_n_gpus()
                    )
                )
                if isinstance(self.train_dataloader.sampler, AbstractCurriculumSampler):
                    self.train_dataloader.sampler.update(batch=batch)
                logger.log(data=metrics, step=self.global_steps)
                progress_bar.update(1)
                self.global_steps += 1
                if is_last_step:
                    pprint(f"Final validation metrics: {last_val_metrics}")
                    progress_bar.close()
                    return
