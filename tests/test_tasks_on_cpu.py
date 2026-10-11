from __future__ import annotations

import json
from pathlib import Path

import pytest

import h2sd
from h2sd.tasks import compute_score, get_task
from h2sd.tasks.base import load_prompt


@pytest.mark.parametrize(
    ("task_name", "split", "count"),
    [
        ("sudoku6x6", "train", 1),
        ("sudoku8x8", "train", 1),
        ("calcudoku", "train", 2),
        ("arrowmaze", "train", 3),
    ],
)
def test_generated_ground_truth_passes_task_verifier(task_name: str, split: str, count: int) -> None:
    task = get_task(task_name)
    records = task.generate_records(split, seed=11, count=count, seen=set())
    assert len(records) == count
    for record in records:
        ground_truth = record["ground_truth"]
        if task_name.startswith("sudoku"):
            response = f"Reasoning\n<answer>{ground_truth}</answer>"
        elif task_name == "arrowmaze":
            response = f"Reasoning\n```python\n{ground_truth}\n```"
        else:
            response = f"Reasoning\n{ground_truth}"
        result = compute_score(
            task_name,
            response,
            ground_truth,
            {"metadata": record["metadata"]},
        )
        assert result["score"] == 1.0
        assert result["incorrect_format"] == 0


def test_calcudoku_name_uses_calcudoku_adapter() -> None:
    assert get_task("calcudoku").name == "calcudoku"


def test_arrow_maze_alias_uses_arrowmaze_adapter() -> None:
    assert get_task("arrow_maze").name == "arrowmaze"


def test_verifiers_reject_malformed_answers() -> None:
    for task_name, count in (("sudoku6x6", 1), ("calcudoku", 2), ("arrowmaze", 3)):
        record = get_task(task_name).generate_records("train", seed=13, count=count, seen=set())[0]
        result = compute_score(
            task_name,
            "This is not a valid final answer.",
            record["ground_truth"],
            {"metadata": record["metadata"]},
        )
        assert result["score"] == 0.0
        assert result["incorrect_format"] == 1


def test_sudoku_normalization_matches_training_reward_boundary() -> None:
    record = get_task("sudoku6x6").generate_records("test", seed=15, count=1, seen=set())[0]
    result = compute_score(
        "sudoku6x6",
        f"<answer>`{record['ground_truth']}`.</answer>",
        record["ground_truth"],
        {"metadata": record["metadata"]},
    )
    assert result["score"] == 1.0
    assert result["incorrect_format"] == 0


def test_arrowmaze_ground_truth_is_json_serializable() -> None:
    record = get_task("arrowmaze").generate_records("test", seed=17, count=5, seen=set())[0]
    grid = json.loads(record["ground_truth"])
    assert len(grid) == record["metadata"]["height"]


def test_arrowmaze_generator_uses_cardinal_and_diagonal_rays() -> None:
    records = get_task("arrowmaze").generate_records("test", seed=19, count=5, seen=set())
    arrows = {
        cell
        for record in records
        for row in json.loads(record["ground_truth"])
        for cell in row
        if not cell.isdigit()
    }
    assert arrows.issuperset({"↑", "↓", "←", "→", "↖", "↗", "↘", "↙"})


def test_task_prompts_are_file_backed_and_used_by_generators() -> None:
    sudoku = get_task("sudoku6x6").generate_records("test", seed=21, count=1, seen=set())[0]
    assert sudoku["question"] == load_prompt("task/sudoku.txt").format(
        size=6,
        puzzle=sudoku["metadata"]["puzzle"],
    )

    calcudoku = get_task("calcudoku").generate_records("test", seed=21, count=2, seen=set())[0]
    assert calcudoku["question"].startswith("Here is a Calcudoku puzzle.")
    assert "Please provide each element in order from left to right" in calcudoku["question"]

    arrowmaze = get_task("arrowmaze").generate_records("test", seed=21, count=5, seen=set())[0]
    assert len(load_prompt("task/arrowmaze_en.txt").split("\n\n---\n\n")) == 10
    assert load_prompt("task/arrowmaze_answer_format.txt") in arrowmaze["question"]


@pytest.mark.parametrize("task_name", ["sudoku6x6", "sudoku8x8", "calcudoku", "arrowmaze"])
def test_self_teacher_templates_render_the_hint_without_ground_truth(task_name: str) -> None:
    template_path = (
        Path(__file__).resolve().parents[1]
        / "h2sd"
        / "prompts"
        / "self_teacher"
        / f"{task_name}_user.txt"
    )
    template = template_path.read_text(encoding="utf-8")
    rendered = template.format(prompt="puzzle", hint_text="UNIQUE_HINT")
    assert "UNIQUE_HINT" in rendered
    assert "ground_truth" not in template


def test_h2sd_is_a_regular_versioned_package() -> None:
    assert h2sd.__file__
    assert h2sd.__version__ == "0.1.0"
