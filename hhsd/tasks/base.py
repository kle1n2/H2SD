from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

GenerateRecords = Callable[[str, int, int, set[str]], list[dict[str, Any]]]
ScoreResponse = Callable[[str, Any, dict[str, Any] | None], dict[str, Any]]
PROMPT_ROOT = Path(__file__).resolve().parents[1] / "prompts"


def load_prompt(relative_path: str) -> str:
    return (PROMPT_ROOT / relative_path).read_text(encoding="utf-8").strip()


@dataclass(frozen=True)
class TaskAdapter:
    name: str
    aliases: tuple[str, ...]
    default_train_count: int
    default_test_count: int
    generator: GenerateRecords
    scorer: ScoreResponse
    student_system_prompt: str | None = None
    hint_system_prompt: str | None = None

    def generate_records(
        self,
        split: str,
        seed: int,
        count: int,
        seen: set[str],
    ) -> list[dict[str, Any]]:
        return self.generator(split, seed, count, seen)

    def score(
        self,
        solution_str: str,
        ground_truth: Any,
        extra_info: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return self.scorer(solution_str, ground_truth, extra_info)

    def student_messages(self, question: str) -> list[dict[str, str]]:
        messages: list[dict[str, str]] = []
        system_file = self.student_system_prompt
        if self.name == "sudoku":
            import re

            match = re.search(r"\b(6|8)x\1\b", question)
            if match is None:
                raise ValueError("Sudoku question must specify 6x6 or 8x8")
            system_file = f"sudoku{match[1]}x{match[1]}_system.txt"
        if system_file:
            messages.append(
                {
                    "role": "system",
                    "content": load_prompt(f"student/{system_file}"),
                }
            )
        user_template = load_prompt("hint_generator/user_template.txt")
        messages.append({"role": "user", "content": user_template.format(question=question).strip()})
        return messages

    def hint_messages(self, question: str) -> list[dict[str, str]]:
        if self.hint_system_prompt:
            return [
                {"role": "system", "content": load_prompt(f"hint_generator/{self.hint_system_prompt}")},
                {"role": "user", "content": question},
            ]
        messages = self.student_messages(question)
        instruction = load_prompt("hint_generator/system.txt")
        if messages[0]["role"] == "system":
            messages[0]["content"] += "\n\n" + instruction
        else:
            messages.insert(0, {"role": "system", "content": instruction})
        return messages
