import os
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class LauncherTest(unittest.TestCase):
    def test_train_launcher_dry_run_resolves_each_task(self):
        env = {**os.environ, "DRY_RUN": "1", "HHSD_RUN_ID": "test"}
        for task in ["sudoku", "calcudoku", "arrowmaze", "math"]:
            with self.subTest(task=task):
                result = subprocess.run(
                    [
                        "bash",
                        str(ROOT / "scripts" / "train_hhsd.sh"),
                        "--task",
                        task,
                        "--model-path",
                        "/models/qwen",
                        "--data-root",
                        "/tmp/hhsd-test-data",
                        "--output-root",
                        "/tmp/hhsd-test-output",
                        "--n-gpus",
                        "8",
                        "--override",
                        "trainer.total_training_steps=1",
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                    env=env,
                )

                self.assertIn(f"HHSD task: {task}", result.stdout)
                self.assertIn("--config-name=hhsd", result.stdout)
                self.assertIn("algorithm.rlsd.teacher_feedback_source=offline", result.stdout)
                self.assertIn("algorithm.rlsd.wrong_update_mode=reverse_kl", result.stdout)
                self.assertIn("algorithm.rlsd.correct_update_mode=rlsd", result.stdout)
                self.assertIn("reward_model.use_reward_loop=false", result.stdout)
                self.assertIn("trainer.total_training_steps=1", result.stdout)
                self.assertNotIn("api_enabled", result.stdout.lower())

    def test_evaluate_launcher_sets_validation_only(self):
        env = {**os.environ, "DRY_RUN": "1", "HHSD_RUN_ID": "test"}
        result = subprocess.run(
            [
                "bash",
                str(ROOT / "scripts" / "evaluate_hhsd.sh"),
                "--task",
                "calcudoku",
                "--model-path",
                "/models/qwen",
                "--data-root",
                "/tmp/hhsd-test-data",
                "--output-root",
                "/tmp/hhsd-test-output",
            ],
            check=True,
            capture_output=True,
            text=True,
            env=env,
        )
        self.assertIn("HHSD task: calcudoku", result.stdout)
        self.assertIn("trainer.val_only=true", result.stdout)
