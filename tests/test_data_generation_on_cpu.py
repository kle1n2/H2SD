from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from h2sd.data.generate import generate_dataset
from h2sd.data.io import read_jsonl
from h2sd.data.schema import validate_raw_record


@pytest.mark.parametrize(
    ("task_name", "train_count", "test_count"),
    [
        ("sudoku", 6, 6),
        ("sudoku6x6", 2, 1),
        ("sudoku8x8", 1, 1),
        ("calcudoku", 4, 2),
        ("arrowmaze", 6, 5),
    ],
)
def test_data_generation_is_reproducible_and_uses_public_schema(
    tmp_path: Path,
    task_name: str,
    train_count: int,
    test_count: int,
) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    generate_dataset(task_name, first, seed=23, train_count=train_count, test_count=test_count)
    generate_dataset(task_name, second, seed=23, train_count=train_count, test_count=test_count)

    first_task_root = first / task_name
    second_task_root = second / task_name
    assert (first_task_root / "raw/train.jsonl").read_bytes() == (
        second_task_root / "raw/train.jsonl"
    ).read_bytes()
    assert (first_task_root / "raw/test.jsonl").read_bytes() == (
        second_task_root / "raw/test.jsonl"
    ).read_bytes()

    train_rows = read_jsonl(first_task_root / "raw/train.jsonl")
    test_rows = read_jsonl(first_task_root / "raw/test.jsonl")
    assert len(train_rows) == train_count
    assert len(test_rows) == test_count
    assert {row["id"] for row in train_rows}.isdisjoint(row["id"] for row in test_rows)
    for row in [*train_rows, *test_rows]:
        assert set(row) == {"id", "task", "question", "ground_truth", "metadata"}
        assert "answer" not in row

    test_frame = pd.read_parquet(first_task_root / "test.parquet")
    assert len(test_frame) == test_count
    assert "hint" not in test_frame.columns
    prompt_roles = [message["role"] for message in test_frame.iloc[0]["prompt"]]
    if task_name.startswith("sudoku"):
        assert prompt_roles == ["system", "user"]
    else:
        assert prompt_roles == ["user"]
    manifest = json.loads((first_task_root / "data_manifest.json").read_text(encoding="utf-8"))
    assert manifest["counts"] == {"train": train_count, "test": test_count}
    assert all(not value.startswith("/") for value in manifest["files"])


def test_default_difficulty_distributions_are_balanced_for_small_overrides(tmp_path: Path) -> None:
    generate_dataset("calcudoku", tmp_path, seed=29, train_count=4, test_count=2)
    calc_rows = read_jsonl(tmp_path / "calcudoku/raw/train.jsonl")
    assert [row["metadata"]["grid_size"] for row in calc_rows].count(5) == 2
    assert [row["metadata"]["grid_size"] for row in calc_rows].count(6) == 2

    generate_dataset("arrowmaze", tmp_path, seed=31, train_count=10, test_count=5)
    arrow_train = read_jsonl(tmp_path / "arrowmaze/raw/train.jsonl")
    arrow_test = read_jsonl(tmp_path / "arrowmaze/raw/test.jsonl")
    assert {size: [row["metadata"]["height"] for row in arrow_train].count(size) for size in (6, 7, 8, 9, 10)} == {
        6: 2,
        7: 2,
        8: 2,
        9: 2,
        10: 2,
    }
    assert {row["metadata"]["height"] for row in arrow_test} == {6, 7, 8, 9, 10}
    expected_fill_ranges = {
        6: (0.5, 0.6),
        7: (0.4, 0.5),
        8: (0.3, 0.4),
        9: (0.2, 0.3),
        10: (0.0, 0.1),
    }
    for row in [*arrow_train, *arrow_test]:
        size = row["metadata"]["height"]
        fill_rate = row["metadata"]["arrow_fill_rate"]
        low, high = expected_fill_ranges[size]
        assert low <= fill_rate <= high
        assert row["metadata"]["generation_config"] == {
            "width": size,
            "height": size,
            "arrow_fill_rate_min": low,
            "arrow_fill_rate_max": high,
        }


def test_sudoku_presets_use_expected_clue_counts(tmp_path: Path) -> None:
    generate_dataset("sudoku6x6", tmp_path, seed=37, train_count=2, test_count=1)
    generate_dataset("sudoku8x8", tmp_path, seed=37, train_count=8, test_count=2)
    sudoku6 = read_jsonl(tmp_path / "sudoku6x6/raw/train.jsonl")
    sudoku8_train = read_jsonl(tmp_path / "sudoku8x8/raw/train.jsonl")
    sudoku8_test = read_jsonl(tmp_path / "sudoku8x8/raw/test.jsonl")
    assert all(12 <= row["metadata"]["clue_count"] <= 18 for row in sudoku6)
    assert {row["metadata"]["clue_count"] for row in sudoku8_train} == {32, 28, 24}
    assert {row["metadata"]["clue_count"] for row in sudoku8_test} == {32, 28}


def test_generator_refuses_to_overwrite_without_force(tmp_path: Path) -> None:
    generate_dataset("sudoku6x6", tmp_path, seed=41, train_count=1, test_count=1)
    with pytest.raises(FileExistsError, match="--force"):
        generate_dataset("sudoku6x6", tmp_path, seed=41, train_count=1, test_count=1)


def test_raw_schema_rejects_legacy_answer_field() -> None:
    with pytest.raises(ValueError, match="ground_truth"):
        validate_raw_record(
            {
                "id": "legacy",
                "task": "sudoku6x6",
                "question": "question",
                "answer": "answer",
                "metadata": {},
            }
        )


def test_sudoku_family_balances_sizes_difficulties_and_answer_formats(tmp_path: Path) -> None:
    from collections import Counter

    generate_dataset("sudoku", tmp_path, seed=42, train_count=12, test_count=6)
    rows = read_jsonl(tmp_path / "sudoku/raw/train.jsonl")
    buckets = Counter((row["metadata"]["rows"], row["metadata"]["difficulty_level"]) for row in rows)
    assert buckets == {(size, level): 2 for size in (6, 8) for level in (1, 2, 3)}
    from h2sd.data.schema import build_parquet_row

    for row in rows:
        size = row["metadata"]["rows"]
        system = build_parquet_row(row)["prompt"][0]["content"]
        assert f"{size * size}-character" in system
        assert row["task"] == "sudoku"
