from __future__ import annotations

import ast
import json
import random
import re
from typing import Any

from h2sd.tasks.base import TaskAdapter, load_prompt

ARROW_DIRECTIONS = {
    "↑": (-1, 0),
    "↓": (1, 0),
    "←": (0, -1),
    "→": (0, 1),
    "↖": (-1, -1),
    "↗": (-1, 1),
    "↘": (1, 1),
    "↙": (1, -1),
}
VALID_ARROWS = set(ARROW_DIRECTIONS)
ARROW_BY_DELTA = {delta: arrow for arrow, delta in ARROW_DIRECTIONS.items()}

# Difficulty settings shared by training and evaluation.
DIFFICULTY_CONFIGS = {
    6: {"level": 1, "fill_min": 0.5, "fill_max": 0.6},
    7: {"level": 2, "fill_min": 0.4, "fill_max": 0.5},
    8: {"level": 3, "fill_min": 0.3, "fill_max": 0.4},
    9: {"level": 4, "fill_min": 0.2, "fill_max": 0.3},
    10: {"level": 5, "fill_min": 0.0, "fill_max": 0.1},
}


def _axis_chunks(size: int, rng: random.Random) -> list[range]:
    """Partition one axis into shuffled spans of length two or three."""

    candidates: list[list[int]] = []

    def visit(remaining: int, parts: list[int]) -> None:
        if remaining == 0:
            candidates.append(parts)
            return
        for width in (2, 3):
            if remaining >= width:
                visit(remaining - width, [*parts, width])

    visit(size, [])
    if not candidates:
        raise ValueError(f"Arrow Maze size {size} cannot be partitioned into 2/3-cell spans")
    widths = list(rng.choice(candidates))
    rng.shuffle(widths)
    chunks: list[range] = []
    start = 0
    for width in widths:
        chunks.append(range(start, start + width))
        start += width
    return chunks


def _number_offset(width: int, rng: random.Random) -> int:
    return 1 if width == 3 else rng.randrange(width)


def _make_solution(size: int, rng: random.Random) -> list[list[str]]:
    """Construct a valid maze using local rays in all eight directions.

    Each 2x2, 2x3, 3x2, or 3x3 block receives one number. Every other
    cell points directly away from that number. Number values are computed
    from the completed grid, so coincident rays that continue across a block
    boundary remain valid.
    """

    solution = [["" for _ in range(size)] for _ in range(size)]
    number_positions: list[tuple[int, int]] = []
    for row_chunk in _axis_chunks(size, rng):
        for col_chunk in _axis_chunks(size, rng):
            number_row = row_chunk.start + _number_offset(len(row_chunk), rng)
            number_col = col_chunk.start + _number_offset(len(col_chunk), rng)
            number_positions.append((number_row, number_col))
            solution[number_row][number_col] = "0"
            for row in row_chunk:
                for col in col_chunk:
                    if (row, col) == (number_row, number_col):
                        continue
                    row_delta = (row > number_row) - (row < number_row)
                    col_delta = (col > number_col) - (col < number_col)
                    solution[row][col] = ARROW_BY_DELTA[(row_delta, col_delta)]

    for row, col in number_positions:
        solution[row][col] = str(_count_arrow_rays(solution, row, col))
    return solution


def _mask_solution(
    solution: list[list[str]],
    fill_min: float,
    fill_max: float,
    rng: random.Random,
) -> tuple[list[list[str]], float]:
    maze = [[cell if cell.isdigit() else "X" for cell in row] for row in solution]
    arrow_cells = [
        (row, col)
        for row in range(len(solution))
        for col in range(len(solution[row]))
        if solution[row][col] in VALID_ARROWS
    ]
    fill_rate = round(rng.uniform(fill_min, fill_max), 1)
    rng.shuffle(arrow_cells)
    for row, col in arrow_cells[: int(len(arrow_cells) * fill_rate)]:
        maze[row][col] = solution[row][col]
    return maze, fill_rate


def _question(maze: list[list[str]], rng: random.Random) -> str:
    size = len(maze)
    maze_text = json.dumps(maze, ensure_ascii=False, indent=2)
    templates = load_prompt("task/arrowmaze_en.txt").split("\n\n---\n\n")
    prompt = rng.choice(templates).format(n=size, m=size, maze_str=maze_text)
    return f"{prompt}\n\n{load_prompt('task/arrowmaze_answer_format.txt')}"


def _sizes_for_split(split: str) -> tuple[int, ...]:
    if split in {"train", "test"}:
        return (6, 7, 8, 9, 10)
    raise ValueError(f"Unsupported split: {split}")


def generate_arrowmaze(split: str, seed: int, count: int, seen: set[str]) -> list[dict[str, Any]]:
    sizes = _sizes_for_split(split)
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
                raise RuntimeError(f"Generated only {accepted}/{target} Arrow Maze {size}x{size} records")
            config = DIFFICULTY_CONFIGS[size]
            solution = _make_solution(size, rng)
            maze, fill_rate = _mask_solution(
                solution,
                float(config["fill_min"]),
                float(config["fill_max"]),
                rng,
            )
            key = json.dumps(maze, ensure_ascii=False, sort_keys=True)
            if key in seen:
                continue
            seen.add(key)
            index = len(records)
            records.append(
                {
                    "id": f"arrowmaze-{split}-{index:06d}",
                    "task": "arrowmaze",
                    "question": _question(maze, rng),
                    "ground_truth": json.dumps(solution, ensure_ascii=False),
                    "metadata": {
                        "maze": maze,
                        "solution": solution,
                        "height": size,
                        "width": size,
                        "arrow_fill_rate": fill_rate,
                        "difficulty": int(config["level"]),
                        "difficulty_level": int(config["level"]),
                        "difficulty_bucket": f"difficulty_{config['level']}",
                        "data_source": "arrow_maze",
                        "generation_config": {
                            "width": size,
                            "height": size,
                            "arrow_fill_rate_min": config["fill_min"],
                            "arrow_fill_rate_max": config["fill_max"],
                        },
                        "split": split,
                    },
                }
            )
            accepted += 1
    return records


def _parse_grid(value: Any) -> list[list[str]] | None:
    if isinstance(value, list):
        grid = value
    else:
        raw = str(value).strip()
        candidates = re.findall(r"```(?:python|json)?\s*([\s\S]*?)```", raw, flags=re.I)
        candidates.extend(re.findall(r"(\[\s*\[[\s\S]*?\]\s*\])", raw))
        candidates.append(raw)
        grid = None
        for candidate in reversed(candidates):
            try:
                parsed = ast.literal_eval(candidate.strip())
            except (SyntaxError, ValueError):
                try:
                    parsed = json.loads(candidate.strip())
                except (json.JSONDecodeError, TypeError):
                    continue
            if isinstance(parsed, list):
                grid = parsed
                break
    if not isinstance(grid, list) or not grid or not all(isinstance(row, list) and row for row in grid):
        return None
    normalized = [[str(cell) for cell in row] for row in grid]
    width = len(normalized[0])
    return normalized if all(len(row) == width for row in normalized) else None


def _count_arrow_rays(grid: list[list[str]], row: int, col: int) -> int:
    height = len(grid)
    width = len(grid[0])
    count = 0
    for arrow, (row_delta, col_delta) in ARROW_DIRECTIONS.items():
        next_row, next_col = row + row_delta, col + col_delta
        while 0 <= next_row < height and 0 <= next_col < width and grid[next_row][next_col] == arrow:
            count += 1
            next_row += row_delta
            next_col += col_delta
    return count


def _verify_grid(answer: list[list[str]], maze: list[list[str]]) -> tuple[bool, str]:
    if len(answer) != len(maze) or any(len(row) != len(maze[index]) for index, row in enumerate(answer)):
        return False, "grid size mismatch"
    height, width = len(answer), len(answer[0])
    for row in range(height):
        for col in range(width):
            puzzle_cell = maze[row][col]
            answer_cell = answer[row][col]
            if puzzle_cell.isdigit() and answer_cell != puzzle_cell:
                return False, "number cell mismatch"
            if puzzle_cell == "X" and answer_cell == "X":
                return False, "blank cell was not filled"
            if puzzle_cell not in {"X"} and not puzzle_cell.isdigit() and answer_cell != puzzle_cell:
                return False, "prefilled arrow mismatch"
            if not answer_cell.isdigit() and answer_cell not in VALID_ARROWS:
                return False, "invalid arrow"

    covered = [[False for _ in range(width)] for _ in range(height)]
    for row in range(height):
        for col in range(width):
            if not answer[row][col].isdigit():
                continue
            covered[row][col] = True
            for arrow, (row_delta, col_delta) in ARROW_DIRECTIONS.items():
                next_row, next_col = row + row_delta, col + col_delta
                while 0 <= next_row < height and 0 <= next_col < width and answer[next_row][next_col] == arrow:
                    covered[next_row][next_col] = True
                    next_row += row_delta
                    next_col += col_delta

    for row in range(height):
        for col in range(width):
            if answer[row][col] in VALID_ARROWS and not covered[row][col]:
                return False, "arrow is not covered by a ray"
            if answer[row][col].isdigit() and _count_arrow_rays(answer, row, col) != int(answer[row][col]):
                return False, "number ray count mismatch"
    return True, "Correct."


def _metadata(extra_info: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(extra_info, dict):
        return {}
    nested = extra_info.get("metadata")
    return nested if isinstance(nested, dict) else extra_info


def score_arrowmaze(
    solution_str: str,
    ground_truth: Any,
    extra_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    pred = _parse_grid(solution_str)
    expected = _parse_grid(ground_truth)
    metadata = _metadata(extra_info)
    maze = _parse_grid(metadata.get("maze"))
    if pred is None:
        correct, feedback = False, "Could not parse a 2D Arrow Maze grid."
    elif maze is not None:
        correct, feedback = _verify_grid(pred, maze)
    else:
        correct, feedback = pred == expected, "Correct." if pred == expected else "Grid does not match the answer."
    score = 1.0 if correct else 0.0
    return {
        "score": score,
        "acc": score,
        "exact_match": score,
        "incorrect_format": 0 if pred is not None else 1,
        "pred": pred,
        "expected": expected,
        "feedback": feedback,
    }


ARROWMAZE = TaskAdapter(
    name="arrowmaze",
    aliases=("arrowmaze", "arrow_maze", "synlogic_arrow_maze"),
    default_train_count=1500,
    default_test_count=1000,
    generator=generate_arrowmaze,
    scorer=score_arrowmaze,
)
