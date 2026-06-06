from omegaconf import OmegaConf


def guard_rejects(config, critic_enabled: bool) -> bool:
    if config.actor_rollout_ref.actor.strategy != "fsdp":
        return True
    if critic_enabled and config.critic.strategy != "fsdp":
        return True
    return False


def test_fsdp_guard_rejects_non_fsdp_actor():
    cfg = OmegaConf.create(
        {
            "bilevel_rag": {"require_fsdp": True},
            "actor_rollout_ref": {"actor": {"strategy": "fsdp2"}},
            "critic": {"strategy": "fsdp"},
        }
    )
    assert guard_rejects(cfg, critic_enabled=False)


def test_fsdp_guard_allows_grpo_style_critic_free_config():
    cfg = OmegaConf.create(
        {
            "bilevel_rag": {"require_fsdp": True},
            "actor_rollout_ref": {"actor": {"strategy": "fsdp"}},
            "critic": {"strategy": "megatron"},
        }
    )
    assert not guard_rejects(cfg, critic_enabled=False)


def test_fsdp_guard_requires_fsdp_critic_when_enabled():
    cfg = OmegaConf.create(
        {
            "bilevel_rag": {"require_fsdp": True},
            "actor_rollout_ref": {"actor": {"strategy": "fsdp"}},
            "critic": {"strategy": "megatron"},
        }
    )
    assert guard_rejects(cfg, critic_enabled=True)
