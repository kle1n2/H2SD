"""Prepare DAPO-Math training and AIME/Minerva evaluation inputs."""
from __future__ import annotations

import argparse
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from hhsd.data.io import read_jsonl, sha256_text, write_json, write_jsonl
from hhsd.data.schema import write_test_parquet, write_train_parquet
from hhsd.tasks.math import score_math

SOURCES = {
    "math_dapo": ("BytedTsinghua-SIA/DAPO-Math-17k", None, "train"),
    "aime_2025": ("math-ai/aime25", None, "test"),
    "aime_2026": ("MathArena/aime_2026", None, "train"),
    "minerva_math": ("math-ai/minervamath", None, "test"),
}
BENCHMARK_COUNTS = {"aime_2025": 30, "aime_2026": 30, "minerva_math": 272}


def load_rows(source: Path | None, name: str, revision: str = "main") -> Iterable[dict[str, Any]]:
    if source is not None:
        if source.suffix == ".parquet":
            import pyarrow.parquet as pq

            return pq.read_table(source).to_pylist()
        if source.suffix == ".jsonl":
            return read_jsonl(source)
        raise ValueError("Local math sources must be .parquet or .jsonl files")
    from datasets import load_dataset

    dataset, config, split = SOURCES[name]
    return load_dataset(dataset, name=config, split=split, revision=revision)


def normalize_row(row: dict[str, Any], name: str, index: int) -> tuple[dict[str, Any], str | None]:
    training = name == "math_dapo"
    prompt = row.get("source_prompt", row.get("prompt"))
    if isinstance(prompt, list):
        question = "\n\n".join(message["content"] for message in prompt if message["role"] == "user")
    else:
        question = row.get("problem") or row.get("question") or prompt
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"{name} row {index} has no problem text")
        if training:
            question = (
                'Solve the following math problem step by step. The last line of your response should be '
                'of the form Answer: $Answer (without quotes) where $Answer is the answer to the problem.\n\n'
                + question + '\n\nRemember to put your answer on its own line after "Answer:".'
            )
        else:
            question += '\n\nAfter solving the problem, put only the final answer at the end in this exact format:\n\\boxed{<your answer>}'
    reward = row.get("reward_model") or {}
    answer = reward.get("ground_truth")
    if answer is None:
        answer = row.get("answer", row.get("solution"))
    if answer is None or not str(answer).strip():
        raise ValueError(f"{name} row {index} has no final answer")
    if isinstance(answer, list):
        if len(answer) != 1:
            raise ValueError(f"{name} row {index} must have one final answer")
        answer = answer[0]
    if isinstance(answer, float) and answer.is_integer():
        answer = int(answer)
    record = {
        "id": f"{name}-{index:06d}", "task": "math", "question": question,
        "ground_truth": str(answer),
        "metadata": {"split": "train" if training else "test", "benchmark": name},
    }
    hint = None
    if training:
        candidate = row.get("hint") or (row.get("answer") if reward else None)
        if isinstance(candidate, str) and score_math(candidate, answer)["score"] == 1.0:
            hint = candidate
        elif row.get("hint"):
            raise ValueError(f"{name} row {index} has an invalid supplied hint")
    return record, hint


def prepare_math(output_root: Path, sources: dict[str, Path | None], force: bool = False,
                 revision: str = "main", train_limit: int | None = None,
                 enforce_counts: bool = True) -> dict[str, Any]:
    root = output_root / "math"
    if root.exists() and any(root.iterdir()) and not force:
        raise FileExistsError(f"Refusing to overwrite {root}; use --force or a new output root")
    if train_limit is not None and train_limit <= 0:
        raise ValueError("--train-limit must be positive")
    groups = {}
    hints = {}
    for name in SOURCES:
        rows = load_rows(sources.get(name), name, revision)
        records = []
        seen = set()
        for index, row in enumerate(rows):
            record, hint = normalize_row(row, name, index)
            if record["question"] in seen:
                continue
            seen.add(record["question"])
            records.append(record)
            if hint is not None:
                hints[record["id"]] = hint
            if name == "math_dapo" and train_limit is not None and len(records) >= train_limit:
                break
        if not records:
            raise ValueError(f"{name} source is empty")
        if enforce_counts and name in BENCHMARK_COUNTS and len(records) != BENCHMARK_COUNTS[name]:
            raise ValueError(f"{name}: expected {BENCHMARK_COUNTS[name]} unique problems, got {len(records)}")
        groups[name] = records
    train = groups["math_dapo"]
    test = [record for name in BENCHMARK_COUNTS for record in groups[name]]
    if {r["question"] for r in train} & {r["question"] for r in test}:
        raise ValueError("Math training and evaluation sources overlap")
    if force:
        (root / "train.parquet").unlink(missing_ok=True)
        (root / "hint_manifest.json").unlink(missing_ok=True)
    write_jsonl(root / "raw/train.jsonl", train)
    write_jsonl(root / "raw/test.jsonl", test)
    write_test_parquet(root / "test.parquet", test)
    for name in BENCHMARK_COUNTS:
        write_test_parquet(root / "val_benchmarks" / f"{name}_val.parquet", groups[name])
    if len(hints) == len(train):
        write_train_parquet(root / "train.parquet", train, hints)
    manifest = {
        "schema_version": 1, "task": "math", "counts": {"train": len(train), "test": len(test)},
        "benchmarks": {name: len(groups[name]) for name in BENCHMARK_COUNTS},
        "verified_hints": len(hints), "train_parquet_ready": len(hints) == len(train),
        "revision": revision,
        "sources": {name: sources[name].name if sources.get(name) else SOURCES[name][0] for name in SOURCES},
        "question_sha256": sha256_text("\n".join(r["question"] for r in train)),
    }
    write_json(root / "data_manifest.json", manifest)
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=Path("generated-data"))
    parser.add_argument("--source-root", type=Path, help="Directory containing normalized math train and val_benchmarks files")
    for name in SOURCES:
        parser.add_argument(f"--{name.replace('_', '-')}-source", type=Path)
    parser.add_argument("--revision", default="main")
    parser.add_argument("--train-limit", type=int)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    sources = {name: getattr(args, f"{name}_source") for name in SOURCES}
    if args.source_root:
        for name in SOURCES:
            if sources[name] is None:
                candidates = ([args.source_root / "train.parquet", args.source_root / "train_kimi_k2_6_correct_feedback_answer.parquet"]
                              if name == "math_dapo" else [args.source_root / "val_benchmarks" / f"{name}_val.parquet"])
                sources[name] = next((p for p in candidates if p.is_file()), None)
                if sources[name] is None:
                    raise FileNotFoundError(f"No local source for {name} under {args.source_root}")
    result = prepare_math(args.output_root, sources, args.force, args.revision, args.train_limit)
    print(result)
    if not result["train_parquet_ready"]:
        print("Generate verified hints with python -m hhsd.hints.generate --task math --data-root OUTPUT_ROOT")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
