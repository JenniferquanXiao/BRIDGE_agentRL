import json
import tempfile
import unittest
from pathlib import Path

from verl_tool.bilevel_rag.trainer.checkpoint_retention import update_checkpoint_retention


def _checkpoint(root: Path, step: int) -> None:
    actor = root / f"global_step_{step}" / "actor"
    eta = root / f"global_step_{step}" / "bilevel_eta"
    actor.mkdir(parents=True)
    eta.mkdir()
    (actor / "fsdp_config.json").write_text('{"world_size": 1}')
    (actor / "model_world_size_1_rank_0.pt").touch()
    (actor / "optim_world_size_1_rank_0.pt").touch()
    (eta / "eta_state.json").write_text("{}")
    (root / f"global_step_{step}" / "data.pt").touch()
    (root / "latest_checkpointed_iteration.txt").write_text(str(step))


def _metrics(score: float, count: int = 5) -> dict[str, float]:
    return {f"val-core/task-{i}/reward/mean@1": score for i in range(count)}


def _medical_metrics(choice_score: float, strict_score: float = 0.99) -> dict[str, float]:
    metrics = {}
    for task in ("medqa", "medmcqa", "pubmedqa", "bioasq", "mmlu"):
        prefix = f"val-core/searchR1_mirage_{task}"
        metrics[f"{prefix}/choice_acc/mean@1"] = choice_score
        metrics[f"{prefix}/reward/mean@1"] = strict_score
    return metrics


class CheckpointRetentionTest(unittest.TestCase):
    def test_keeps_two_best_and_final(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for step, score in ((20, 0.3), (40, 0.5), (60, 0.4), (80, 0.2)):
                _checkpoint(root, step)
                update_checkpoint_retention(
                    root, step=step, validation_metrics=_metrics(score), keep_best=2, final_step=100, min_metrics=5
                )

            self.assertEqual(
                {path.name for path in root.glob("global_step_*")}, {"global_step_40", "global_step_60"}
            )
            self.assertEqual((root / "latest_checkpointed_iteration.txt").read_text(), "60")

            _checkpoint(root, 100)
            result = update_checkpoint_retention(
                root, step=100, validation_metrics=_metrics(0.1), keep_best=2, final_step=100, min_metrics=5
            )
            self.assertEqual(result["best_steps"], [40, 60])
            self.assertEqual(result["kept_steps"], [40, 60, 100])
            self.assertEqual((root / "latest_checkpointed_iteration.txt").read_text(), "100")

    def test_incomplete_validation_never_prunes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _checkpoint(root, 20)
            result = update_checkpoint_retention(
                root, step=20, validation_metrics=_metrics(0.3, count=1), keep_best=2, final_step=100, min_metrics=5
            )
            self.assertFalse(result["verified"])
            self.assertTrue((root / "global_step_20").is_dir())
            manifest = json.loads((root / "checkpoint_retention.json").read_text())
            self.assertIn("require 5", manifest["checkpoints"]["20"]["verification_error"])

    def test_medical_retention_uses_choice_accuracy_only(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _checkpoint(root, 20)
            result = update_checkpoint_retention(
                root,
                step=20,
                validation_metrics=_medical_metrics(choice_score=0.6, strict_score=0.1),
                keep_best=2,
                final_step=40,
                min_metrics=5,
            )
            self.assertEqual(result["score"], 0.6)
            self.assertIn("choice_acc", result["score_name"])
            self.assertTrue(all("/choice_acc/" in key for key in result["score_metrics"]))
            manifest = json.loads((root / "checkpoint_retention.json").read_text())
            self.assertIn("choice_acc", manifest["score_name"])

    def test_medical_strict_em_cannot_verify_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _checkpoint(root, 20)
            strict_only = {
                f"val-core/searchR1_mirage_task-{i}/reward/mean@1": 0.9 for i in range(5)
            }
            result = update_checkpoint_retention(
                root, step=20, validation_metrics=strict_only, keep_best=2, final_step=40, min_metrics=5
            )
            self.assertFalse(result["verified"])
            self.assertTrue((root / "global_step_20").is_dir())


if __name__ == "__main__":
    unittest.main()
