import math
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from verl.trainer.config import AlgoConfig, RLSDConfig
from verl.trainer.ppo.core_algos import compute_rlsd_advantage, compute_self_distillation_loss


class HHSDCoreTest(unittest.TestCase):
    def test_wrong_samples_skip_pg_and_are_counted_for_reverse_kl(self):
        response_mask = torch.ones((4, 3), dtype=torch.float32)
        token_level_rewards = torch.tensor(
            [
                [0.0, 0.0, 1.0],
                [0.0, 0.0, 1.0],
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
            ],
            dtype=torch.float32,
        )
        correct_seq_mask = torch.tensor(
            [
                [1.0, 1.0, 1.0],
                [1.0, 1.0, 1.0],
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
            ],
            dtype=torch.float32,
        )
        old_log_probs = torch.full((4, 3), -0.7, dtype=torch.float32)
        teacher_log_probs = torch.tensor(
            [
                [-0.5, -0.6, -0.4],
                [-0.8, -0.5, -0.6],
                [-0.4, -0.5, -0.5],
                [-0.9, -0.8, -0.6],
            ],
            dtype=torch.float32,
        )
        config = AlgoConfig(
            adv_estimator="rlsd",
            rlsd=RLSDConfig(
                mixing_coef_init=1.0,
                mixing_coef_final=1.0,
                mixing_coef_decay_steps=1,
                wrong_update_mode="reverse_kl",
                correct_update_mode="rlsd",
            ),
        )

        advantages, _, metrics = compute_rlsd_advantage(
            token_level_rewards=token_level_rewards,
            response_mask=response_mask,
            index=np.array([0, 1, 0, 1], dtype=np.int64),
            config=config,
            old_log_probs=old_log_probs,
            teacher_log_probs=teacher_log_probs,
            correct_seq_mask=correct_seq_mask,
        )

        self.assertTrue(torch.all(advantages[2:] == 0))
        self.assertTrue(torch.any(advantages[:2] != 0))
        self.assertEqual(metrics["rlsd/wrong_update_mode_is_reverse_kl"], 1.0)
        self.assertGreater(metrics["rlsd/reverse_kl_wrong_token_frac"], 0.0)

    def test_top100_plus_tail_reverse_kl_is_finite(self):
        response_mask = torch.ones((2, 3), dtype=torch.float32)
        student_topk_log_probs = torch.full((2, 3, 100), math.log(0.005), dtype=torch.float32)
        teacher_topk_log_probs = torch.full((2, 3, 100), math.log(0.004), dtype=torch.float32)
        student_log_probs = torch.full((2, 3), -0.7, dtype=torch.float32)
        teacher_log_probs = torch.full((2, 3), -0.8, dtype=torch.float32)
        config = SimpleNamespace(
            full_logit_distillation=True,
            distillation_topk=100,
            distillation_add_tail=True,
            pointwise_kl_clip=None,
            alpha=1.0,
            is_clip=2.0,
        )

        loss, _ = compute_self_distillation_loss(
            student_log_probs=student_log_probs,
            teacher_log_probs=teacher_log_probs,
            response_mask=response_mask,
            self_distillation_config=config,
            old_log_probs=student_log_probs.clone(),
            student_topk_log_probs=student_topk_log_probs,
            teacher_topk_log_probs=teacher_topk_log_probs,
        )

        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(float(loss), 0.0)
