from __future__ import annotations

from typing import Any

from hhsd.tasks.arrowmaze import ARROWMAZE
from hhsd.tasks.base import TaskAdapter
from hhsd.tasks.calcudoku import CALCUDOKU
from hhsd.tasks.sudoku import SUDOKU, SUDOKU6X6, SUDOKU8X8
from hhsd.tasks.math import MATH

TASKS = (SUDOKU, CALCUDOKU, ARROWMAZE, MATH)
_TASK_BY_ALIAS = {alias: task for task in (*TASKS, SUDOKU6X6, SUDOKU8X8) for alias in task.aliases}


def get_task(name: str) -> TaskAdapter:
    normalized = name.strip().lower().replace("-", "_")
    try:
        return _TASK_BY_ALIAS[normalized]
    except KeyError as error:
        supported = ", ".join(task.name for task in TASKS)
        raise ValueError(f"Unknown task {name!r}; choose one of: {supported}") from error


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: Any,
    extra_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return get_task(data_source).score(solution_str, ground_truth, extra_info)


__all__ = ["TASKS", "TaskAdapter", "compute_score", "get_task"]
