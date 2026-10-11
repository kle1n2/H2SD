from __future__ import annotations

import argparse
import asyncio
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from h2sd.data.io import append_jsonl, read_jsonl, sha256_file, sha256_text, write_json
from h2sd.data.schema import validate_raw_record, write_train_parquet
from h2sd.hints.client import OpenAIChatClient, OpenAIClientConfig
from h2sd.tasks import TaskAdapter, get_task


@dataclass(frozen=True)
class HintGenerationConfig:
    task_name: str
    data_root: Path
    base_url: str
    api_key: str
    model: str
    concurrency: int = 128
    attempts: int = 5
    max_tokens: int = 65536
    temperature: float = 0.1
    timeout: float = 3600.0
    max_retries: int = 0
    retry_backoff: float = 2.0
    enable_thinking: bool = False
    separate_reasoning: bool = False
    resume: bool = True
    limit: int | None = None
    allow_partial: bool = False


def _paths(config: HintGenerationConfig, task: TaskAdapter) -> dict[str, Path]:
    task_root = config.data_root / task.name
    hint_root = task_root / "hints"
    return {
        "input": task_root / "raw" / "train.jsonl",
        "all": hint_root / "all.jsonl",
        "correct": hint_root / "correct.jsonl",
        "incorrect": hint_root / "incorrect.jsonl",
        "failed": hint_root / "failed.jsonl",
        "train_parquet": task_root / "train.parquet",
        "manifest": task_root / "hint_manifest.json",
        "state": hint_root / "run_config.json",
    }


def _usage(raw_response: dict[str, Any]) -> dict[str, Any]:
    usage = raw_response.get("usage")
    return usage if isinstance(usage, dict) else {}


async def _process_record(
    record: dict[str, Any],
    task: TaskAdapter,
    client: Any,
    attempts: int,
) -> dict[str, Any]:
    messages = task.hint_messages(record["question"])
    attempt_records: list[dict[str, Any]] = []
    had_response = False
    for attempt_index in range(1, attempts + 1):
        try:
            generation = await client.complete(messages)
            response_text = str(generation["content"])
            raw_response = generation.get("raw_response")
            raw_response = raw_response if isinstance(raw_response, dict) else {}
            had_response = True
            score = task.score(
                response_text,
                record["ground_truth"],
                {
                    "question": record["question"],
                    "problem": record["question"],
                    "metadata": record["metadata"],
                },
            )
            attempt_records.append(
                {
                    "attempt": attempt_index,
                    "response_text": response_text,
                    "score": float(score.get("score", 0.0)),
                    "pred": score.get("pred"),
                    "incorrect_format": int(score.get("incorrect_format", 0)),
                    "usage": _usage(raw_response),
                }
            )
            if float(score.get("score", 0.0)) >= 1.0:
                return {
                    "sample_id": record["id"],
                    "status": "correct",
                    "hint": response_text,
                    "attempt_count": attempt_index,
                    "attempts": attempt_records,
                }
        except Exception as error:
            attempt_records.append({"attempt": attempt_index, "error": repr(error)})

    status = "incorrect" if had_response else "failed"
    return {
        "sample_id": record["id"],
        "status": status,
        "attempt_count": attempts,
        "attempts": attempt_records,
    }


def _load_terminal_records(path: Path) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        return {}
    return {
        str(record["sample_id"]): record
        for record in read_jsonl(path)
        if record.get("status") in {"correct", "incorrect"}
    }


def _prompt_hash(task: TaskAdapter) -> str:
    rendered = task.hint_messages("{question}")
    return sha256_text("\n".join(f"{message['role']}:{message['content']}" for message in rendered))


async def run_hint_generation(
    config: HintGenerationConfig,
    client: Any | None = None,
) -> dict[str, Any]:
    task = get_task(config.task_name)
    if config.concurrency <= 0 or config.attempts <= 0:
        raise ValueError("concurrency and attempts must both be positive")
    if client is None and (not config.base_url.strip() or not config.model.strip()):
        raise ValueError("HINT_API_BASE_URL and HINT_MODEL (or matching CLI flags) are required")
    paths = _paths(config, task)
    if not paths["input"].is_file():
        raise FileNotFoundError(f"Raw training data does not exist: {paths['input']}")
    raw_records = read_jsonl(paths["input"])
    for record in raw_records:
        validate_raw_record(record)
        if record["task"] != task.name:
            raise ValueError(f"Sample {record['id']} belongs to {record['task']}, not {task.name}")
    if config.limit is not None:
        if config.limit <= 0:
            raise ValueError("limit must be positive")
        raw_records = raw_records[: config.limit]

    selected_ids = {record["id"] for record in raw_records}
    if len(selected_ids) != len(raw_records):
        raise ValueError(f"Duplicate sample IDs in {paths['input']}")
    # Persist provenance before making requests, so interrupted runs can also
    # reject hints for regenerated problems whose IDs happen to be unchanged.
    run_state = {
        "input_sha256": sha256_file(paths["input"]),
        "prompt_sha256": _prompt_hash(task),
        "base_url": config.base_url,
        "model": config.model,
        "attempts": config.attempts,
        "max_tokens": config.max_tokens,
        "temperature": config.temperature,
        "enable_thinking": config.enable_thinking,
        "separate_reasoning": config.separate_reasoning,
    }
    existing_logs = any(paths[name].is_file() and paths[name].stat().st_size for name in ("all", "failed"))
    if config.resume and existing_logs:
        if not paths["state"].is_file() or json.loads(paths["state"].read_text(encoding="utf-8")) != run_state:
            raise ValueError(
                "Hint resume inputs, prompts, or generation settings have changed. "
                "Use a new data root or --no-resume to regenerate hints."
            )
    for path_name in ("all", "correct", "incorrect", "failed"):
        paths[path_name].parent.mkdir(parents=True, exist_ok=True)
        if not config.resume:
            paths[path_name].write_text("", encoding="utf-8")
    if not config.resume:
        # A failed replacement run must not leave the previous training set
        # looking like an output of the new hint configuration.
        paths["train_parquet"].unlink(missing_ok=True)
        paths["manifest"].unlink(missing_ok=True)
    write_json(paths["state"], run_state)
    terminal = _load_terminal_records(paths["all"]) if config.resume else {}
    terminal = {sample_id: record for sample_id, record in terminal.items() if sample_id in selected_ids}
    pending = [record for record in raw_records if record["id"] not in terminal]

    owned_client = client is None
    if client is None:
        client = OpenAIChatClient(
            OpenAIClientConfig(
                base_url=config.base_url,
                api_key=config.api_key,
                model=config.model,
                concurrency=config.concurrency,
                max_tokens=config.max_tokens,
                temperature=config.temperature,
                timeout=config.timeout,
                max_retries=config.max_retries,
                retry_backoff=config.retry_backoff,
                enable_thinking=config.enable_thinking,
                separate_reasoning=config.separate_reasoning,
            )
        )

    async def process_pending() -> None:
        for start in range(0, len(pending), config.concurrency):
            batch = pending[start : start + config.concurrency]
            results = await asyncio.gather(
                *(_process_record(record, task, client, config.attempts) for record in batch)
            )
            for result in results:
                status = result["status"]
                append_jsonl(paths[status], result)
                if status in {"correct", "incorrect"}:
                    append_jsonl(paths["all"], result)
                    terminal[result["sample_id"]] = result
            statuses = {status: sum(result["status"] == status for result in results)
                        for status in ("correct", "incorrect", "failed")}
            print(f"Hints processed {min(start + len(batch), len(pending))}/{len(pending)}: {statuses}", flush=True)

    if owned_client:
        async with client:
            await process_pending()
    else:
        await process_pending()

    successful = {
        sample_id: str(record["hint"])
        for sample_id, record in terminal.items()
        if record["status"] == "correct"
    }
    discarded = sorted(
        sample_id for sample_id, record in terminal.items() if record["status"] == "incorrect"
    )
    if not successful:
        raise ValueError(
            f"No hints passed the verifier; train.parquet was not written. "
            f"Inspect {paths['incorrect']} and {paths['failed']} for answers and API errors."
        )
    if not config.allow_partial and len(successful) != len(raw_records):
        paths["train_parquet"].unlink(missing_ok=True)
        paths["manifest"].unlink(missing_ok=True)
        raise ValueError(
            f"Only {len(successful)}/{len(raw_records)} hints passed verification; "
            "train.parquet was not written because that would change the requested counts and distribution. "
            "Inspect hint logs or use --allow-partial explicitly."
        )
    train_count = write_train_parquet(paths["train_parquet"], raw_records, successful)
    failed_ids = (
        {
            str(record["sample_id"])
            for record in read_jsonl(paths["failed"])
            if str(record["sample_id"]) in selected_ids
        }
        if paths["failed"].is_file()
        else set()
    )
    failed_ids = sorted(failed_ids - set(terminal))
    manifest = {
        "schema_version": 1,
        "task": task.name,
        "input": {
            "file": "raw/train.jsonl",
            "sha256": sha256_file(paths["input"]),
            "selected_count": len(raw_records),
        },
        "prompt_sha256": _prompt_hash(task),
        "request": {
            "base_url": config.base_url,
            "model": config.model,
            "concurrency": config.concurrency,
            "attempts": config.attempts,
            "max_tokens": config.max_tokens,
            "temperature": config.temperature,
            "max_retries": config.max_retries,
            "enable_thinking": config.enable_thinking,
            "separate_reasoning": config.separate_reasoning,
        },
        "success_ids": sorted(successful),
        "discarded_ids": discarded,
        "failed_ids": failed_ids,
        "counts": {
            "selected": len(raw_records),
            "success": len(successful),
            "discarded": len(discarded),
            "failed": len(failed_ids),
            "train_parquet": train_count,
        },
        "files": {
            "train.parquet": sha256_file(paths["train_parquet"]),
            "hints/all.jsonl": sha256_file(paths["all"]),
        },
    }
    write_json(paths["manifest"], manifest)
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate verifier-filtered, puzzle-only H2SD hints.")
    parser.add_argument("--task", required=True)
    parser.add_argument("--data-root", type=Path, default=Path("generated-data"))
    parser.add_argument("--base-url", default=os.environ.get("HINT_API_BASE_URL", ""))
    parser.add_argument("--api-key", default=os.environ.get("HINT_API_KEY", ""))
    parser.add_argument("--model", default=os.environ.get("HINT_MODEL", ""))
    parser.add_argument("--concurrency", type=int, default=128)
    parser.add_argument("--attempts", type=int, default=5)
    parser.add_argument("--max-tokens", type=int, default=65536)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--allow-partial", action="store_true", help="explicitly allow a smaller filtered training set")
    parser.add_argument("--timeout", type=float, default=3600.0)
    parser.add_argument("--max-retries", type=int, default=0)
    parser.add_argument("--retry-backoff", type=float, default=2.0)
    parser.add_argument("--enable-thinking", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--separate-reasoning", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--limit", type=int)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = HintGenerationConfig(
        task_name=args.task,
        data_root=args.data_root,
        base_url=args.base_url,
        api_key=args.api_key,
        model=args.model,
        concurrency=args.concurrency,
        attempts=args.attempts,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        timeout=args.timeout,
        max_retries=args.max_retries,
        retry_backoff=args.retry_backoff,
        enable_thinking=args.enable_thinking,
        separate_reasoning=args.separate_reasoning,
        resume=args.resume,
        limit=args.limit,
        allow_partial=args.allow_partial,
    )
    manifest = asyncio.run(run_hint_generation(config))
    print(f"Generated {manifest['counts']['success']} verified hints for {manifest['task']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
