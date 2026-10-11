from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from h2sd.data.io import sha256_file, write_json, write_jsonl
from h2sd.data.schema import validate_raw_record, write_test_parquet
from h2sd.tasks import get_task


def _generator_settings(task: str) -> dict[str, Any]:
    if task == "sudoku":
        return {"train_sizes": [6, 8], "test_sizes": [6, 8],
                "clues_by_size": {"6": [18, 15, 12], "8": [32, 28, 24]},
                "difficulty_levels": ["easy", "medium", "hard"]}
    if task == "sudoku6x6":
        return {"size": 6, "box_rows": 2, "box_cols": 3, "clues": [18, 15, 12]}
    if task == "sudoku8x8":
        return {
            "size": 8,
            "box_rows": 2,
            "box_cols": 4,
            "train_clues": [32, 28, 24],
            "test_clues": [32, 28, 24],
        }
    if task == "calcudoku":
        return {"train_sizes": [5, 6], "test_sizes": [5, 6]}
    if task == "arrowmaze":
        return {
            "train_sizes": [6, 7, 8, 9, 10],
            "test_sizes": [6, 7, 8, 9, 10],
            "difficulty_by_size": {"6": 1, "7": 2, "8": 3, "9": 4, "10": 5},
            "arrow_fill_rate_by_size": {
                "6": [0.5, 0.6],
                "7": [0.4, 0.5],
                "8": [0.3, 0.4],
                "9": [0.2, 0.3],
                "10": [0.0, 0.1],
            },
        }
    raise AssertionError(f"Missing generator settings for {task}")


def generate_dataset(
    task_name: str,
    output_root: Path,
    seed: int,
    train_count: int | None = None,
    test_count: int | None = None,
    force: bool = False,
) -> dict[str, Any]:
    task = get_task(task_name)
    train_count = task.default_train_count if train_count is None else train_count
    test_count = task.default_test_count if test_count is None else test_count
    if train_count <= 0 or test_count <= 0:
        raise ValueError("train_count and test_count must both be positive")

    task_root = output_root / task.name
    raw_root = task_root / "raw"
    train_path = raw_root / "train.jsonl"
    test_path = raw_root / "test.jsonl"
    test_parquet_path = task_root / "test.parquet"
    manifest_path = task_root / "data_manifest.json"
    outputs = (train_path, test_path, test_parquet_path, manifest_path)
    existing = [path for path in outputs if path.exists()]
    if existing and not force:
        raise FileExistsError(f"Refusing to overwrite existing output: {existing[0]}. Pass --force to replace it.")

    seen: set[str] = set()
    train_records = task.generate_records("train", seed, train_count, seen)
    test_records = task.generate_records("test", seed + 17, test_count, seen)
    for record in [*train_records, *test_records]:
        validate_raw_record(record)

    write_jsonl(train_path, train_records)
    write_jsonl(test_path, test_records)
    write_test_parquet(test_parquet_path, test_records)
    manifest = {
        "schema_version": 1,
        "task": task.name,
        "seed": seed,
        "split_seeds": {"train": seed, "test": seed + 17},
        "counts": {"train": len(train_records), "test": len(test_records)},
        "generator": _generator_settings(task.name),
        "files": {
            "raw/train.jsonl": sha256_file(train_path),
            "raw/test.jsonl": sha256_file(test_path),
            "test.parquet": sha256_file(test_parquet_path),
        },
    }
    write_json(manifest_path, manifest)
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate deterministic H2SD raw and test data.")
    parser.add_argument("--task", required=True, choices=("sudoku", "calcudoku", "arrowmaze"))
    parser.add_argument("--output-root", type=Path, default=Path("generated-data"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-count", type=int)
    parser.add_argument("--test-count", type=int)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    manifest = generate_dataset(
        task_name=args.task,
        output_root=args.output_root,
        seed=args.seed,
        train_count=args.train_count,
        test_count=args.test_count,
        force=args.force,
    )
    task_root = args.output_root / manifest["task"]
    print(f"Generated {manifest['counts']} under {task_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
