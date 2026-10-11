from __future__ import annotations

from pathlib import Path
from typing import Any

from hhsd.tasks import get_task

RAW_REQUIRED_FIELDS = ("id", "task", "question", "ground_truth", "metadata")


def validate_raw_record(record: dict[str, Any]) -> None:
    missing = [field for field in RAW_REQUIRED_FIELDS if field not in record]
    if missing:
        raise ValueError(f"Raw record is missing required fields: {', '.join(missing)}")
    if not str(record["id"]).strip():
        raise ValueError("Raw record id cannot be empty")
    task = get_task(str(record["task"]))
    if record["task"] != task.name:
        raise ValueError(f"Raw record task must use canonical name {task.name!r}")
    if not isinstance(record["question"], str) or not record["question"].strip():
        raise ValueError(f"Raw record {record['id']} has an empty question")
    if record["ground_truth"] is None or not str(record["ground_truth"]).strip():
        raise ValueError(f"Raw record {record['id']} has an empty ground_truth")
    if not isinstance(record["metadata"], dict):
        raise ValueError(f"Raw record {record['id']} metadata must be an object")
    if "answer" in record:
        raise ValueError("Use ground_truth, not the ambiguous raw field answer")


def build_parquet_row(record: dict[str, Any], hint: str | None = None) -> dict[str, Any]:
    validate_raw_record(record)
    adapter = get_task(record["task"])
    task = adapter.name
    extra_info = {
        "index": record["id"],
        "metadata": record["metadata"],
        "problem": record["question"],
        "split": record["metadata"].get("split"),
    }
    difficulty = record["metadata"].get("difficulty_level", record["metadata"].get("difficulty"))
    if difficulty is not None:
        extra_info["difficulty"] = str(difficulty)
    row = {
        "data_source": record["metadata"].get("benchmark", task),
        "prompt": adapter.student_messages(record["question"]),
        "ability": "math" if task == "math" else "logic",
        "reward_model": {
            "ground_truth": record["ground_truth"],
            "style": task,
        },
        "extra_info": extra_info,
    }
    if hint is not None:
        if not hint.strip():
            raise ValueError(f"Hint for sample {record['id']} cannot be empty")
        row["hint"] = hint
    return row


def write_parquet(path: Path, rows: list[dict[str, Any]]) -> None:
    try:
        import pandas as pd
    except ImportError as error:
        raise RuntimeError("pandas and pyarrow are required to write training data") from error
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(path, index=False)


def write_test_parquet(path: Path, records: list[dict[str, Any]]) -> None:
    write_parquet(path, [build_parquet_row(record) for record in records])


def write_train_parquet(
    path: Path,
    records: list[dict[str, Any]],
    hints_by_id: dict[str, str],
) -> int:
    rows = [
        build_parquet_row(record, hints_by_id[record["id"]])
        for record in records
        if record["id"] in hints_by_id
    ]
    if not rows:
        raise ValueError("No verifier-approved hints are available; train.parquet was not written")
    write_parquet(path, rows)
    return len(rows)
