"""Read-only checks for the Parquet files consumed by H²SD."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from h2sd.tasks import TASKS, get_task


def validate_dataset(
    task_name: str,
    data_root: Path,
    verify_hints: bool = False,
    require_hints: bool = True,
) -> dict[str, Any]:
    import pyarrow.parquet as pq

    task = get_task(task_name)
    counts: dict[str, int] = {}
    questions: dict[str, set[str]] = {}
    verified_hints = 0
    for split in ("train", "test"):
        path = data_root / task.name / f"{split}.parquet"
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}; generate problems, then generate verified training hints.")
        parquet = pq.ParquetFile(path)
        required = {"data_source", "prompt", "reward_model", "extra_info"}
        if split == "train" and require_hints:
            required.add("hint")
        missing = required - set(parquet.schema_arrow.names)
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        if parquet.metadata.num_rows == 0:
            raise ValueError(f"{path}: dataset is empty")
        counts[split] = parquet.metadata.num_rows
        questions[split] = set()
        row_index = 0
        for batch in parquet.iter_batches(batch_size=128):
            for row in batch.to_pylist():
                extra_info = row["extra_info"]
                identity = extra_info.get("index", row_index) if isinstance(extra_info, dict) else row_index
                location = f"{path}: sample {identity!r} (row {row_index})"
                row_index += 1
                if get_task(str(row["data_source"])).name != task.name:
                    raise ValueError(f"{location}: unexpected task {row['data_source']!r}")
                prompt = row["prompt"]
                if not isinstance(prompt, list) or not prompt or any(
                    not isinstance(message, dict)
                    or message.get("role") not in {"system", "user", "assistant"}
                    or not isinstance(message.get("content"), str)
                    or not message["content"].strip()
                    for message in prompt
                ):
                    raise ValueError(f"{location}: prompt must be a non-empty list of chat messages")
                user_text = "\n".join(message["content"] for message in prompt if message["role"] == "user")
                if not user_text.strip():
                    raise ValueError(f"{location}: prompt has no question")
                questions[split].add(user_text)
                reward_model = row["reward_model"]
                if not isinstance(reward_model, dict) or not str(reward_model.get("ground_truth") or "").strip():
                    raise ValueError(f"{location}: reward_model.ground_truth is missing or empty")
                if not isinstance(extra_info, dict):
                    raise ValueError(f"{location}: extra_info must be an object")
                if split == "train" and require_hints:
                    hint = row.get("hint")
                    if not isinstance(hint, str) or not hint.strip():
                        raise ValueError(f"{location}: non-empty top-level 'hint' is required")
                    if verify_hints:
                        verifier_info = {**extra_info, "problem": extra_info.get("problem") or user_text}
                        result = task.score(hint, reward_model["ground_truth"], verifier_info)
                        if float(result.get("score", 0.0)) < 1.0:
                            raise ValueError(f"{location}: stored hint does not pass the task verifier")
                        verified_hints += 1
        raw_path = path.parent / "raw" / f"{split}.jsonl"
        if raw_path.is_file():
            from h2sd.data.io import read_jsonl

            raw_questions = {record["question"] for record in read_jsonl(raw_path)}
            if not questions[split].issubset(raw_questions):
                raise ValueError(f"{path}: prompts do not match {raw_path}; rebuild the Parquet for these problems")
    overlap = questions["train"] & questions["test"]
    if overlap:
        raise ValueError(f"{task.name}: {len(overlap)} questions overlap between train.parquet and test.parquet")
    return {"task": task.name, "train": counts["train"], "validation": counts["test"],
            "verified_hints": verified_hints}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="all", help="all or sudoku, calcudoku, arrowmaze, math")
    parser.add_argument("--data-root", type=Path, default=Path("generated-data"))
    parser.add_argument("--verify-hints", action="store_true", help="locally verify stored hints; makes no API calls")
    parser.add_argument("--eval-only", action="store_true", help="allow training inputs without hints for evaluation")
    args = parser.parse_args(argv)
    task_names = [task.name for task in TASKS] if args.task == "all" else [args.task]
    try:
        for task_name in task_names:
            result = validate_dataset(task_name, args.data_root, args.verify_hints, not args.eval_only)
            print(json.dumps(result, ensure_ascii=False))
    except (ValueError, FileNotFoundError) as error:
        print(f"Data validation failed: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
