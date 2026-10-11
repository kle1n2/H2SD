from __future__ import annotations

from typing import Any

from hhsd.tasks.base import TaskAdapter


def score_math(solution_str: str, ground_truth: Any, extra_info: dict[str, Any] | None = None) -> dict[str, Any]:
    from hhsd.tasks.math_verifier import verify

    correct, pred = verify(solution_str, str(ground_truth))
    score = float(correct)
    return {"score": score, "acc": score, "exact_match": score,
            "pred": pred, "incorrect_format": int(not pred),
            "feedback": "Correct." if correct else "The final mathematical answer is incorrect."}


def _prepare_required(split: str, seed: int, count: int, seen: set[str]) -> list[dict[str, Any]]:
    raise ValueError("Use python -m hhsd.data.prepare_math to prepare mathematical datasets")


MATH = TaskAdapter(
    name="math", aliases=("math", "math_dapo", "dapo_math", "aime_2025", "aime_2026", "minerva_math"),
    default_train_count=0, default_test_count=332,
    generator=_prepare_required, scorer=score_math, hint_system_prompt="math_system.txt",
)
