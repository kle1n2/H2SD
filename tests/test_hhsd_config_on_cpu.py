import json
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
TASKS = {"sudoku", "calcudoku", "arrowmaze", "math"}


class HHSDConfigTest(unittest.TestCase):
    def test_public_task_configs_only_expose_four_tasks(self):
        config_dir = ROOT / "configs" / "hhsd"
        task_configs = {path.stem for path in config_dir.glob("*.yaml")} - {"common"}
        self.assertEqual(task_configs, TASKS)

        for task in TASKS:
            with self.subTest(task=task):
                payload = json.loads((config_dir / f"{task}.yaml").read_text(encoding="utf-8"))
                self.assertEqual(payload["task"], task)
                self.assertTrue(payload["rephrase_system_prompt"].startswith("hhsd/prompts/rephrase/"))
                self.assertTrue(payload["teacher_hint_system_prompt"].startswith("hhsd/prompts/self_teacher/"))

    def test_hhsd_defaults_match_the_offline_training_protocol(self):
        config = yaml.safe_load(
            (ROOT / "verl" / "trainer" / "config" / "hhsd.yaml").read_text(encoding="utf-8")
        )
        rlsd = config["algorithm"]["rlsd"]
        distillation = config["actor_rollout_ref"]["actor"]["self_distillation"]
        actor_fsdp = config["actor_rollout_ref"]["actor"]["fsdp_config"]
        ref_fsdp = config["actor_rollout_ref"]["ref"]["fsdp_config"]

        self.assertEqual(config["algorithm"]["adv_estimator"], "rlsd")
        self.assertFalse(config["data"]["use_processor"])
        self.assertEqual(rlsd["teacher_source"], "offline_hint")
        self.assertEqual(rlsd["teacher_feedback_source"], "offline")
        self.assertEqual(rlsd["privileged_mode_weights"], {"feedback": 0.0, "hint": 1.0, "gts": 0.0})
        self.assertTrue(rlsd["rephrase_correct_samples"])
        self.assertEqual(rlsd["wrong_update_mode"], "reverse_kl")
        self.assertEqual(rlsd["correct_update_mode"], "rlsd")
        self.assertEqual(rlsd["teacher_sync_steps"], 0)
        self.assertEqual(distillation["distillation_topk"], 100)
        self.assertTrue(distillation["distillation_add_tail"])
        for fsdp in (actor_fsdp, ref_fsdp):
            self.assertEqual(fsdp["model_dtype"], "bfloat16")
            self.assertEqual(
                fsdp["mixed_precision"],
                {"param_dtype": "bf16", "reduce_dtype": "fp32", "buffer_dtype": "fp32"},
            )
