from __future__ import annotations

import ast
import json
import math
import random
import re
from typing import Any

from hhsd.tasks.base import TaskAdapter, load_prompt


def _make_latin_square(rng: random.Random, size: int) -> list[list[int]]:
    symbols = list(range(1, size + 1))
    rows = list(range(size))
    cols = list(range(size))
    rng.shuffle(symbols)
    rng.shuffle(rows)
    rng.shuffle(cols)
    return [[symbols[(rows[i] + cols[j]) % size] for j in range(size)] for i in range(size)]


def _neighbors(cell: tuple[int, int], size: int) -> list[tuple[int, int]]:
    row, col = cell
    return [
        (new_row, new_col)
        for row_delta, col_delta in ((0, 1), (0, -1), (1, 0), (-1, 0))
        if 0 <= (new_row := row + row_delta) < size and 0 <= (new_col := col + col_delta) < size
    ]


def _operator_and_target(rng: random.Random, values: list[int]) -> tuple[str, int]:
    if len(values) == 2:
        low, high = sorted(values)
        operators = ["-"]
        if high % low == 0:
            operators.append("÷")
        operator = rng.choice(operators)
        return (operator, high - low) if operator == "-" else (operator, high // low)
    operator = rng.choice(["+", "*"])
    return (operator, sum(values)) if operator == "+" else (operator, math.prod(values))


def _make_regions(
    rng: random.Random,
    grid: list[list[int]],
    max_attempts: int = 1000,
) -> list[dict[str, Any]]:
    size = len(grid)
    all_cells = {(row, col) for row in range(size) for col in range(size)}
    for _ in range(max_attempts):
        unused = set(all_cells)
        regions: list[dict[str, Any]] = []
        while unused:
            remaining = len(unused)
            possible_sizes = [value for value in range(2, min(4, remaining) + 1) if remaining - value != 1]
            if not possible_sizes:
                break
            target_size = rng.choice(possible_sizes)
            cage = [rng.choice(tuple(sorted(unused)))]
            cage_values = {grid[cage[0][0]][cage[0][1]]}
            for _ in range(target_size - 1):
                candidates = sorted(
                    {
                        candidate
                        for source in cage
                        for candidate in _neighbors(source, size)
                        if candidate in unused
                        and candidate not in cage
                        and grid[candidate[0]][candidate[1]] not in cage_values
                    }
                )
                if not candidates:
                    break
                candidate = rng.choice(candidates)
                cage.append(candidate)
                cage_values.add(grid[candidate[0]][candidate[1]])
            if len(cage) < 2:
                break
            for cell in cage:
                unused.remove(cell)
            ordered = sorted(cage)
            values = [grid[row][col] for row, col in ordered]
            operator, target = _operator_and_target(rng, values)
            regions.append(
                {
                    "cells": [f"({row + 1},{col + 1})" for row, col in ordered],
                    "target": target,
                    "operator": operator,
                }
            )
        else:
            return regions
    raise RuntimeError(f"Failed to partition a {size}x{size} Calcudoku grid")


def _answer_string(grid: list[list[int]]) -> str:
    return "[[" + ",".join(" ".join(str(value) for value in row) for row in grid) + "]]"


def _question(size: int, regions: list[dict[str, Any]]) -> str:
    regions_text = "\n".join(
        f"({','.join(region['cells'])}):{region['target']}{region['operator']}" for region in regions
    )
    return load_prompt("task/calcudoku.txt").format(size=size, regions=regions_text)


def _split_sizes(split: str) -> tuple[int, ...]:
    if split not in {"train", "test"}:
        raise ValueError(f"Unsupported split: {split}")
    return (5, 6)


def generate_calcudoku(split: str, seed: int, count: int, seen: set[str]) -> list[dict[str, Any]]:
    sizes = _split_sizes(split)
    base, remainder = divmod(count, len(sizes))
    records: list[dict[str, Any]] = []
    for size_index, size in enumerate(sizes):
        target = base + (1 if size_index < remainder else 0)
        rng = random.Random(seed + size * 1_000_003)
        accepted = 0
        attempts = 0
        while accepted < target:
            attempts += 1
            if attempts > max(100, target * 100):
                raise RuntimeError(f"Generated only {accepted}/{target} Calcudoku {size}x{size} records")
            grid = _make_latin_square(rng, size)
            regions = _make_regions(rng, grid)
            key = json.dumps(regions, ensure_ascii=False, sort_keys=True)
            if key in seen:
                continue
            seen.add(key)
            index = len(records)
            difficulty_level = size - 3
            difficulty_bucket = "medium" if size == 5 else "hard"
            records.append(
                {
                    "id": f"calcudoku-{split}-{index:06d}",
                    "task": "calcudoku",
                    "question": _question(size, regions),
                    "ground_truth": _answer_string(grid),
                    "metadata": {
                        "grid_size": size,
                        "solution_grid": grid,
                        "regions": regions,
                        "difficulty": difficulty_level,
                        "difficulty_level": difficulty_level,
                        "difficulty_bucket": difficulty_bucket,
                        "generation_config": {"grid_size": size},
                        "data_source": "calcudoku",
                        "label_method": "valid_latin_square_with_valid_cages",
                        "split": split,
                    },
                }
            )
            accepted += 1
    return records


def _extract_answer(text: str) -> str:
    tagged = re.findall(r"(?is)<answer>\s*(.*?)\s*</answer>", text.strip())
    if tagged:
        return tagged[-1].strip()
    blocks = re.findall(r"\[\[\s*([\s\S]*?)\s*\]\]", text.strip())
    if blocks:
        return f"[[{blocks[-1].strip()}]]"
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines[-1] if lines else text.strip()


def _matrix(value: Any, size: int | None = None) -> list[list[int]] | None:
    raw = str(value).strip()
    if not raw:
        return None
    candidate = raw if raw.startswith("[[") and raw.endswith("]]") else f"[[{raw}]]"
    try:
        parsed = ast.literal_eval(candidate)
    except (SyntaxError, ValueError):
        parsed = None
    if isinstance(parsed, list) and parsed and all(isinstance(row, list) and row for row in parsed):
        try:
            matrix = [[int(cell) for cell in row] for row in parsed]
        except (TypeError, ValueError):
            matrix = []
        if matrix and all(len(row) == len(matrix[0]) for row in matrix):
            return matrix

    blocks = re.findall(r"\[\[\s*([\s\S]*?)\s*\]\]", raw)
    inner = blocks[-1] if blocks else raw.strip("[]")
    rows = [[int(token) for token in re.findall(r"-?\d+", row)] for row in inner.split(",")]
    if rows and all(rows) and all(len(row) == len(rows[0]) for row in rows):
        return rows
    values = [int(token) for token in re.findall(r"-?\d+", inner)]
    inferred_size = size or math.isqrt(len(values))
    if inferred_size and len(values) == inferred_size * inferred_size:
        return [values[index : index + inferred_size] for index in range(0, len(values), inferred_size)]
    return None


def _metadata(extra_info: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(extra_info, dict):
        return {}
    nested = extra_info.get("metadata")
    return nested if isinstance(nested, dict) else extra_info


def _parse_cell(cell: Any) -> tuple[int, int] | None:
    match = re.fullmatch(r"\(\s*(\d+)\s*,\s*(\d+)\s*\)", str(cell).strip())
    return (int(match.group(1)), int(match.group(2))) if match else None


def _satisfies_constraints(grid: list[list[int]] | None, metadata: dict[str, Any]) -> bool:
    if grid is None:
        return False
    try:
        size = int(metadata["grid_size"])
        regions = metadata["regions"]
    except (KeyError, TypeError, ValueError):
        return False
    expected = set(range(1, size + 1))
    if len(grid) != size or any(len(row) != size or set(row) != expected for row in grid):
        return False
    if any({grid[row][col] for row in range(size)} != expected for col in range(size)):
        return False
    for region in regions:
        cells = [_parse_cell(cell) for cell in region.get("cells", [])]
        if not cells or any(cell is None for cell in cells):
            return False
        values = [grid[row - 1][col - 1] for row, col in cells if row is not None and col is not None]
        if len(set(values)) != len(values):
            return False
        target = int(region["target"])
        operator = region["operator"]
        if operator == "+":
            valid = sum(values) == target
        elif operator == "*":
            valid = math.prod(values) == target
        elif operator == "-":
            valid = len(values) == 2 and abs(values[0] - values[1]) == target
        elif operator in {"÷", "/"}:
            valid = (
                len(values) == 2
                and min(values) > 0
                and max(values) % min(values) == 0
                and max(values) // min(values) == target
            )
        else:
            valid = False
        if not valid:
            return False
    return True


def score_calcudoku(
    solution_str: str,
    ground_truth: Any,
    extra_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    metadata = _metadata(extra_info)
    size = int(metadata["grid_size"]) if metadata.get("grid_size") is not None else None
    raw_pred = _extract_answer(solution_str)
    pred = _matrix(raw_pred, size)
    expected = _matrix(ground_truth, size)
    canonical_match = pred is not None and pred == expected
    constraint_match = _satisfies_constraints(pred, metadata)
    correct = canonical_match or constraint_match
    score = 1.0 if correct else 0.0
    return {
        "score": score,
        "acc": score,
        "exact_match": score,
        "canonical_exact_match": 1.0 if canonical_match else 0.0,
        "constraint_match": 1.0 if constraint_match else 0.0,
        "incorrect_format": 0 if pred is not None else 1,
        "pred": pred,
        "feedback": "Correct." if correct else "The Calcudoku grid is invalid.",
    }


CALCUDOKU = TaskAdapter(
    name="calcudoku",
    aliases=("calcudoku",),
    default_train_count=1500,
    default_test_count=600,
    generator=generate_calcudoku,
    scorer=score_calcudoku,
)
