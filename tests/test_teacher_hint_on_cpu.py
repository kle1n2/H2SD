import inspect
import unittest

import numpy as np
import torch

from verl import DataProto
from verl.trainer.ppo import rlsd_teacher_helper


class TinyTokenizer:
    pad_token_id = 0

    def decode(self, token_ids, skip_special_tokens=True):
        del skip_special_tokens
        return "student response " + " ".join(str(int(value)) for value in token_ids)

    def apply_chat_template(self, messages, **kwargs):
        del kwargs
        return "\n".join(f"{message['role']}: {message['content']}" for message in messages)

    def __call__(self, text, return_tensors, add_special_tokens):
        del return_tensors, add_special_tokens
        token_ids = [min(ord(char), 255) for char in text][:48] or [1]
        ids = torch.tensor([token_ids], dtype=torch.long)
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}


def make_batch(hints):
    return DataProto.from_dict(
        tensors={
            "responses": torch.tensor([[11, 12, 0], [21, 22, 23]], dtype=torch.long),
            "response_mask": torch.tensor([[1, 1, 0], [1, 1, 1]], dtype=torch.long),
        },
        non_tensors={
            "raw_prompt": np.array(
                [
                    [{"role": "user", "content": "puzzle A"}],
                    [{"role": "user", "content": "puzzle B"}],
                ],
                dtype=object,
            ),
            "reward_model": np.array(
                [{"ground_truth": "SECRET_A"}, {"ground_truth": "SECRET_B"}],
                dtype=object,
            ),
            "hint": np.array(hints, dtype=object),
            "uid": np.array(["a", "b"], dtype=object),
            "exact_match": np.array([1.0, 0.0], dtype=object),
        },
    )


def build(batch):
    return rlsd_teacher_helper.build_rlsd_teacher_inputs(
        batch=batch,
        tokenizer=TinyTokenizer(),
        max_prompt_length=64,
        max_response_length=3,
        prompt_truncation="right",
        teacher_enable_thinking=True,
        rephrase_system_prompt="REPHRASE_SYSTEM",
        rephrase_user_template="Rewrite: {first_response}",
        teacher_hint_system_prompt="HINT_SYSTEM",
        teacher_hint_user_template="Puzzle: {prompt}\nHint: {hint_text}\nAttempt: {previous_attempt}",
        teacher_feedback_source="offline",
    )


class TeacherHintTest(unittest.TestCase):
    def test_mixed_sudoku_routes_teacher_prompts_by_size(self):
        batch = make_batch(["unused", "verified hint"])
        batch.non_tensor_batch["exact_match"] = np.array([1.0, 1.0], dtype=object)
        batch.non_tensor_batch["data_source"] = np.array(["sudoku", "sudoku"], dtype=object)
        batch.non_tensor_batch["raw_prompt"] = np.array(
            [[{"role": "user", "content": "Solve a 6x6 Sudoku"}],
             [{"role": "user", "content": "Solve an 8x8 Sudoku"}]], dtype=object,
        )
        teacher_batch, _, _ = build(batch)
        prompts = teacher_batch.non_tensor_batch["rlsd_teacher_system_prompt"].tolist()
        self.assertIn("36-character", prompts[0])
        self.assertIn("64", prompts[1])

    def test_teacher_uses_rephrase_for_success_and_hint_for_failure(self):
        teacher_batch, metrics, correct = build(make_batch(["unused", "<think>private</think> verified hint"]))

        self.assertEqual(correct, [True, False])
        system_prompts = teacher_batch.non_tensor_batch["rlsd_teacher_system_prompt"].tolist()
        user_prompts = teacher_batch.non_tensor_batch["rlsd_teacher_user_prompt"].tolist()
        self.assertEqual(system_prompts, ["REPHRASE_SYSTEM", "HINT_SYSTEM"])
        self.assertIn("verified hint", user_prompts[1])
        self.assertNotIn("private", user_prompts[1])
        self.assertNotIn("SECRET_A", user_prompts[0])
        self.assertNotIn("SECRET_B", user_prompts[1])
        self.assertEqual(metrics["rlsd/teacher_branch_correct_rephrase_fraction"], 0.5)
        self.assertEqual(metrics["rlsd/teacher_branch_incorrect_hint_fraction"], 0.5)
        self.assertEqual(metrics["rlsd/teacher_online_api_calls"], 0.0)

    def test_missing_hint_fails_with_sample_identity(self):
        with self.assertRaisesRegex(ValueError, r"top-level 'hint'.*uid='b'"):
            build(make_batch(["unused", ""]))

    def test_training_helper_contains_no_api_call_path(self):
        source = inspect.getsource(rlsd_teacher_helper)
        self.assertNotIn("request_kimi", source)
        self.assertNotIn("ARC_FEEDBACK_API", source)
