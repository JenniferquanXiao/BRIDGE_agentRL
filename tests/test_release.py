"""Small CPU checks for the public launch, evaluation and data paths."""

import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile
from types import SimpleNamespace

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import prepare
import score
import train


@pytest.mark.parametrize("recipe", train.RECIPES)
@pytest.mark.parametrize("smoke", [True, False])
def test_launch_settings(recipe, smoke, tmp_path):
    from bridge.eta.updater import EtaSchedule

    joint = recipe.startswith("bridge")
    layout = train.gpu_layout("0,1,2,3,4,5,6,7", joint)
    assert layout["policy_ranks"] == 4
    assert len(layout["ray"]) == 4 + int(joint)
    assert len(layout["faiss"]) == 4 - int(joint)
    assert set(layout["ray"]).isdisjoint(layout["faiss"])
    plan = dict(model=train.RECIPES[recipe], joint=joint, steps=1 if smoke else 250, smoke=smoke)
    params = train.overrides(plan, tmp_path, tmp_path, (8801, 8802), str(tmp_path), [151643])
    with initialize_config_dir(config_dir=str(ROOT / "bridge/trainer/config"), version_base=None):
        cfg = compose(config_name="ppo_trainer", overrides=params)
        OmegaConf.resolve(cfg)
    from verl.utils.config import validate_config

    validate_config(cfg, use_reference_policy=True, use_critic=False)
    assert Path(cfg.actor_rollout_ref.model.path).name == plan["model"].split("/")[-1]
    assert cfg.actor_rollout_ref.agent.max_turns == 2
    assert cfg.actor_rollout_ref.rollout.free_cache_engine is False
    assert cfg.actor_rollout_ref.rollout.engine_kwargs.vllm.enable_sleep_mode is False
    assert cfg.trainer.save_freq == cfg.trainer.test_freq == (1 if smoke else 25)
    assert ("bilevel_rag" in cfg) == joint
    if joint:
        schedule = EtaSchedule(cfg)
        assert [schedule.internal_topk_at(i) for i in (100, 101, 150, 151)] == [10, 20, 20, 40]
        assert schedule.eta_rl_weight_at(250) == 0.8
        assert schedule.eta_update_interval(101) == (1 if smoke else 8)


@pytest.mark.parametrize("method", ["bridge", "vt-search"])
def test_policy_selection(method, capsys, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7")
    expected = {
        "3b-base": "Qwen/Qwen2.5-3B",
        "3b-instruct": "Qwen/Qwen2.5-3B-Instruct",
        "7b-base": "Qwen/Qwen2.5-7B",
        "3b": "Qwen/Qwen2.5-3B-Instruct",
        "7b": "Qwen/Qwen2.5-7B",
    }
    for variant, model in expected.items():
        recipe = f"{method}-{variant}"
        monkeypatch.setattr(sys, "argv", ["train.py", recipe, "--dry-run"])
        train.main()
        plan = json.loads(capsys.readouterr().out)
        assert plan["model"] == model
        assert Path(plan["output"]).name == recipe
        assert plan["recipe"] == recipe


def test_prepare_both_3b_variants(capsys):
    prepare.acquire(["3b-base", "3b-instruct", "3b"], dry=True)
    requests = capsys.readouterr().out.splitlines()
    for model in ("Qwen/Qwen2.5-3B", "Qwen/Qwen2.5-3B-Instruct", "intfloat/e5-base-v2"):
        matches = [line for line in requests if line.startswith(model + "@")]
        assert len(matches) == 1
        assert matches[0].endswith("/models/" + model.split("/")[-1])


def test_mixed_checkpoints_rejected(tmp_path):
    root = tmp_path / "theta" / "global_step_25"
    eta = root / "bilevel_eta"
    (eta / "adapter").mkdir(parents=True)
    (eta / "optimizer.pt").touch()
    (root / "actor").mkdir()
    (root / "data.pt").touch()
    (root.parent / "latest_checkpointed_iteration.txt").write_text("25")
    metadata = eta / "eta_state.json"
    metadata.write_text(json.dumps({"global_step": 20}))
    with pytest.raises(ValueError, match="disagree"):
        train.find_checkpoint(tmp_path, None, True)
    metadata.write_text(json.dumps({"global_step": 25}))
    assert train.find_checkpoint(tmp_path, None, True) == root


def test_corpus_member_and_corruption(tmp_path):
    source = tmp_path / "wiki.jsonl.gz"
    payload = b'{"id":1}\n'
    with tarfile.open(source, "w:gz") as archive:
        entry = tarfile.TarInfo("../outside.jsonl")
        entry.size = len(payload)
        archive.addfile(entry, io.BytesIO(payload))
    target = tmp_path / "out"
    with pytest.raises(ValueError, match="SHA-256"):
        prepare.assemble(target, len(payload), "bad", prepare.jsonl_member(source))
    assert not target.exists()
    prepare.assemble(target, len(payload), hashlib.sha256(payload).hexdigest(), prepare.jsonl_member(source))
    assert target.read_bytes() == payload
    assert not (tmp_path.parent / "outside.jsonl").exists()


def test_seven_dataset_em():
    expected = dict.fromkeys(prepare.EVAL_COUNTS, 2)
    rows = [
        dict(data_source=name, output=answer, gts={"target": ["Paris", "Paris City"]})
        for name in expected
        for answer in ("<answer>Lyon</answer><answer>The Paris!</answer>", "Paris")
    ]
    assert score.summarize(rows, expected) == dict.fromkeys([*expected, "macro", "multi_hop"], 50)
    with pytest.raises(ValueError, match="counts"):
        score.summarize(rows[:-1], expected)


@pytest.mark.parametrize("fail", [True, False])
def test_hybrid_weight_sync_with_sleep_disabled(monkeypatch, fail):
    import bridge.agent_loop.agent_loop as loop

    events = []

    def generate(chunk):
        events.append("rollout")
        if fail:
            raise RuntimeError("fixture failure")
        return SimpleNamespace(meta_info={"metrics": []})

    class Batch:
        def __len__(self):
            return 1

        def chunk(self, n):
            return [self]

    worker = SimpleNamespace(generate_sequences=SimpleNamespace(remote=generate))
    manager = SimpleNamespace(
        rm_micro_batch_size=None,
        agent_loop_workers=[worker],
        wake_up=lambda: events.append("sync"),
        sleep=lambda: events.append("restore"),
        _performance_metrics=lambda *_: {},
    )
    monkeypatch.setattr(loop.ray, "get", lambda rows: rows)
    monkeypatch.setattr(loop.DataProto, "concat", staticmethod(lambda rows: rows[0]))
    if fail:
        with pytest.raises(RuntimeError, match="fixture failure"):
            loop.AgentLoopManager.generate_sequences(manager, Batch())
    else:
        loop.AgentLoopManager.generate_sequences(manager, Batch())
    assert events == ["sync", "rollout", "restore"]


def test_reward_uses_generated_answer_only():
    import torch
    from bridge.workers.reward_manager import VTSearchQAEMRewardManager

    class Tokenizer:
        def batch_decode(self, rows, **kwargs):
            assert [row.numel() for row in rows] == [2, 1]
            return ["<answer>Paris</answer>", "no answer"]

    data = SimpleNamespace(
        batch={
            "responses": torch.tensor([[1, 2], [3, 0]]),
            "attention_mask": torch.tensor([[1, 1, 1], [1, 1, 0]]),
        },
        non_tensor_batch={"reward_model": [{"ground_truth": {"target": ["Paris"]}}] * 2},
    )
    result = VTSearchQAEMRewardManager(Tokenizer())(data, return_dict=True)
    assert result["reward_tensor"].tolist() == [[0, 1], [0, 0]]
    assert result["reward_extra_info"]["score"] == [1, 0]
