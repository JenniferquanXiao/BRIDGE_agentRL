# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Modified for BRIDGE search training and evaluation.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""One-node FSDP training for BRIDGE and its frozen-retriever control."""

import hydra
import ray
from omegaconf import OmegaConf

from verl.trainer.constants_ppo import get_ppo_ray_runtime_env


@hydra.main(config_path="config", config_name="ppo_trainer", version_base=None)
def main(config):
    options = OmegaConf.to_container(config.ray_kwargs.ray_init, resolve=True)
    options["runtime_env"] = get_ppo_ray_runtime_env()
    # Let Ray assign GPUs to individual workers. The retriever learner is a
    # separate actor outside the four-rank policy pool.
    ray.init(**options)
    try:
        ray.get(run.remote(config))
    finally:
        ray.shutdown()


@ray.remote(num_cpus=1)
def run(config):
    from verl.single_controller.ray import RayWorkerGroup
    from verl.trainer.main_ppo import create_rl_dataset, create_rl_sampler
    from verl.trainer.ppo.ray_trainer import ResourcePoolManager, Role
    from verl.trainer.ppo.utils import need_critic
    from verl.utils import hf_tokenizer
    from verl.utils.config import validate_config
    from verl.utils.dataset.rl_dataset import collate_fn
    from bridge.trainer.ppo.reward import load_reward_manager

    OmegaConf.resolve(config)
    policy = config.actor_rollout_ref
    if policy.actor.strategy != "fsdp" or policy.rollout.mode != "async" or need_critic(config):
        raise ValueError("The search recipes use FSDP, async rollouts and GRPO without a critic")
    if config.get("bilevel_rag"):
        from bridge.trainer.bilevel import BilevelRayPPOTrainer as Trainer
        from bridge.workers.fsdp_workers import AsyncActorRolloutRefWorker as Worker
    else:
        from bridge.trainer.ppo.ray_trainer import AgentRayPPOTrainer as Trainer
        from verl.workers.fsdp_workers import AsyncActorRolloutRefWorker as Worker

    roles = {Role.ActorRollout: ray.remote(Worker)}
    if policy.actor.use_kl_loss or config.algorithm.use_kl_in_reward:
        roles[Role.RefPolicy] = ray.remote(Worker)
    validate_config(config, use_reference_policy=Role.RefPolicy in roles, use_critic=False)
    pools = ResourcePoolManager(
        resource_pool_spec={"policy": [config.trainer.n_gpus_per_node]},
        mapping={role: "policy" for role in roles},
    )
    tokenizer = hf_tokenizer(policy.model.path, trust_remote_code=False)
    train = create_rl_dataset(config.data.train_files, config.data, tokenizer, None, is_train=True)
    validation = create_rl_dataset(config.data.val_files, config.data, tokenizer, None, is_train=False)
    trainer = Trainer(
        config=config,
        tokenizer=tokenizer,
        processor=None,
        role_worker_mapping=roles,
        resource_pool_manager=pools,
        ray_worker_group_cls=RayWorkerGroup,
        reward_fn=load_reward_manager(config, tokenizer),
        val_reward_fn=load_reward_manager(config, tokenizer),
        train_dataset=train,
        val_dataset=validation,
        collate_fn=collate_fn,
        train_sampler=create_rl_sampler(config.data, train),
    )
    trainer.init_workers()
    trainer.fit()


if __name__ == "__main__":
    main()
