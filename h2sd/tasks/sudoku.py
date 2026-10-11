from __future__ import annotations

import random
import re
from typing import Any

from h2sd.tasks.base import TaskAdapter, load_prompt


def _pattern(row: int, col: int, size: int, box_rows: int, box_cols: int) -> int:
    return (box_cols * (row % box_rows) + row // box_rows + col) % size


def _shuffled(values: list[int], rng: random.Random) -> list[int]:
    result = list(values)
    rng.shuffle(result)
    return result


def _generate_solution(
    size: int,
    box_rows: int,
    box_cols: int,
    rng: random.Random,
) -> list[list[int]]:
    rows = [
        group * box_rows + offset
        for group in _shuffled(list(range(size // box_rows)), rng)
        for offset in _shuffled(list(range(box_rows)), rng)
    ]
    cols = [
        group * box_cols + offset
        for group in _shuffled(list(range(size // box_cols)), rng)
        for offset in _shuffled(list(range(box_cols)), rng)
    ]
    numbers = _shuffled(list(range(1, size + 1)), rng)
    return [[numbers[_pattern(row, col, size, box_rows, box_cols)] for col in cols] for row in rows]


def _candidates(
    board: list[list[int]],
    row: int,
    col: int,
    size: int,
    box_rows: int,
    box_cols: int,
) -> list[int]:
    used = set(board[row])
    used.update(board[index][col] for index in range(size))
    box_row = (row // box_rows) * box_rows
    box_col = (col // box_cols) * box_cols
    for i in range(box_row, box_row + box_rows):
        for j in range(box_col, box_col + box_cols):
            used.add(board[i][j])
    return [value for value in range(1, size + 1) if value not in used]


def _count_solutions(
    board: list[list[int]],
    size: int,
    box_rows: int,
    box_cols: int,
    limit: int = 2,
) -> int:
    best_cell: tuple[int, int] | None = None
    best_options: list[int] | None = None
    for row in range(size):
        for col in range(size):
            if board[row][col] != 0:
                continue
            options = _candidates(board, row, col, size, box_rows, box_cols)
            if not options:
                return 0
            if best_options is None or len(options) < len(best_options):
                best_cell = (row, col)
                best_options = options
                if len(options) == 1:
                    break
        if best_options is not None and len(best_options) == 1:
            break

    if best_cell is None:
        return 1

    row, col = best_cell
    total = 0
    for value in best_options or []:
        board[row][col] = value
        total += _count_solutions(board, size, box_rows, box_cols, limit)
        board[row][col] = 0
        if total >= limit:
            return total
    return total


def _carve_unique(
    solution: list[list[int]],
    size: int,
    box_rows: int,
    box_cols: int,
    target_clues: int,
    rng: random.Random,
) -> list[list[int]] | None:
    puzzle = [row[:] for row in solution]
    cells = [(row, col) for row in range(size) for col in range(size)]
    rng.shuffle(cells)
    clues_left = size * size
    for row, col in cells:
        if clues_left == target_clues:
            return puzzle
        old_value = puzzle[row][col]
        puzzle[row][col] = 0
        if _count_solutions([line[:] for line in puzzle], size, box_rows, box_cols) != 1:
            puzzle[row][col] = old_value
        else:
            clues_left -= 1
    return puzzle if clues_left == target_clues else None


def _puzzle_string(board: list[list[int]]) -> str:
    return "".join("." if value == 0 else str(value) for row in board for value in row)


def _answer_string(board: list[list[int]]) -> str:
    return "".join(str(value) for row in board for value in row)


def _build_question(puzzle: str, size: int) -> str:
    return load_prompt("task/sudoku.txt").format(size=size, puzzle=puzzle)


def _generate(
    *,
    name: str,
    size: int,
    box_rows: int,
    box_cols: int,
    split: str,
    seed: int,
    count: int,
    seen: set[str],
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    records: list[dict[str, Any]] = []
    attempts = 0
    max_attempts = max(100, count * 100)
    while len(records) < count and attempts < max_attempts:
        attempts += 1
        clue_levels = (18, 15, 12) if size == 6 else (32, 28, 24)
        difficulty_index = len(records) % len(clue_levels)
        target_clues = clue_levels[difficulty_index]
        solution = _generate_solution(size, box_rows, box_cols, rng)
        puzzle_grid = _carve_unique(solution, size, box_rows, box_cols, target_clues, rng)
        if puzzle_grid is None:
            continue
        puzzle = _puzzle_string(puzzle_grid)
        if puzzle in seen:
            continue
        seen.add(puzzle)
        index = len(records)
        records.append(
            {
                "id": f"{name}-{split}-{index:06d}",
                "task": name,
                "question": _build_question(puzzle, size),
                "ground_truth": _answer_string(solution),
                "metadata": {
                    "puzzle": puzzle,
                    "rows": size,
                    "cols": size,
                    "box_rows": box_rows,
                    "box_cols": box_cols,
                    "clue_count": target_clues,
                    "difficulty_level": difficulty_index + 1,
                    "difficulty_bucket": ("easy", "medium", "hard")[difficulty_index],
                    "split": split,
                },
            }
        )
    if len(records) != count:
        raise RuntimeError(f"Generated only {len(records)}/{count} unique {name} records")
    return records


def generate_sudoku6x6(split: str, seed: int, count: int, seen: set[str]) -> list[dict[str, Any]]:
    return _generate(
        name="sudoku6x6",
        size=6,
        box_rows=2,
        box_cols=3,
        split=split,
        seed=seed,
        count=count,
        seen=seen,
    )


def generate_sudoku8x8(split: str, seed: int, count: int, seen: set[str]) -> list[dict[str, Any]]:
    return _generate(
        name="sudoku8x8",
        size=8,
        box_rows=2,
        box_cols=4,
        split=split,
        seed=seed,
        count=count,
        seen=seen,
    )


def _extract_answer(response_text: str) -> tuple[str, bool]:
    tagged = re.findall(r"(?is)<answer>\s*(.*?)\s*</answer>", response_text.strip())
    if tagged:
        return tagged[-1].strip(), True
    boxed = re.findall(r"\\boxed\{([^{}]+)\}", response_text)
    if boxed:
        return boxed[-1].strip(), False
    answer_lines = re.findall(
        r"(?im)^\s*(?:final\s+answer|answer)\s*[:：]\s*(.+?)\s*$",
        response_text,
    )
    if answer_lines:
        return answer_lines[-1].strip(), False
    fenced = re.findall(r"```(?:\w+)?\s*(.*?)```", response_text, flags=re.S)
    if fenced:
        return fenced[-1].strip(), False
    lines = [line.strip() for line in response_text.splitlines() if line.strip()]
    return (lines[-1] if lines else response_text.strip()), False


def _normalize_text(value: Any) -> str:
    text = str(value).strip().lower().replace("`", "")
    text = re.sub(r"\s+", "", text)
    return text.strip(" \t\r\n.:;，。")


def score_sudoku(
    solution_str: str,
    ground_truth: Any,
    extra_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    del extra_info
    pred, tagged = _extract_answer(solution_str)
    normalized_pred = _normalize_text(pred)
    normalized_expected = _normalize_text(ground_truth)
    correct = normalized_pred == normalized_expected
    score = 1.0 if correct else 0.0
    return {
        "score": score,
        "acc": score,
        "exact_match": score,
        "incorrect_format": 0 if tagged else 1,
        "pred": pred,
        "feedback": "Correct." if correct else "The completed Sudoku string is incorrect.",
    }


SUDOKU6X6 = TaskAdapter(
    name="sudoku6x6",
    aliases=("sudoku6x6", "sudoku_6x6"),
    default_train_count=750,
    default_test_count=400,
    generator=generate_sudoku6x6,
    scorer=score_sudoku,
    student_system_prompt="sudoku6x6_system.txt",
    hint_system_prompt="sudoku_system.txt",
)

SUDOKU8X8 = TaskAdapter(
    name="sudoku8x8",
    aliases=("sudoku8x8", "sudoku_8x8"),
    default_train_count=750,
    default_test_count=400,
    generator=generate_sudoku8x8,
    scorer=score_sudoku,
    student_system_prompt="sudoku8x8_system.txt",
    hint_system_prompt="sudoku_system.txt",
)


def generate_sudoku(split: str, seed: int, count: int, seen: set[str]) -> list[dict[str, Any]]:
    records = []
    for index, size in enumerate((6, 8)):
        amount = count // 2 + (index < count % 2)
        rows = _generate(
            name="sudoku", size=size, box_rows=2, box_cols=size // 2,
            split=split, seed=seed + size * 1_000_003, count=amount, seen=seen,
        )
        for row in rows:
            row["id"] = f"sudoku-{split}-{size}x{size}-{len(records):06d}"
            records.append(row)
    random.Random(seed).shuffle(records)
    return records


SUDOKU = TaskAdapter(
    name="sudoku", aliases=("sudoku",), default_train_count=1500, default_test_count=800,
    generator=generate_sudoku, scorer=score_sudoku, hint_system_prompt="sudoku_system.txt",
)
