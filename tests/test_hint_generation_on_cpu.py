from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import pytest

from hhsd.data.generate import generate_dataset
from hhsd.data.io import read_jsonl
from hhsd.hints.client import OpenAIChatClient, OpenAIClientConfig
from hhsd.hints.generate import HintGenerationConfig, run_hint_generation


class FakeHintClient:
    def __init__(self, answer_by_question: dict[str, str], incorrect_question: str):
        self.answer_by_question = answer_by_question
        self.incorrect_question = incorrect_question
        self.calls: list[list[dict[str, str]]] = []

    async def complete(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        self.calls.append(messages)
        question = messages[-1]["content"]
        answer = self.answer_by_question[question]
        if question == self.incorrect_question:
            answer = "0" * len(answer)
        content = f"Puzzle-only reasoning.\n<answer>{answer}</answer>"
        return {
            "content": content,
            "raw_response": {"usage": {"completion_tokens": 10}},
        }


def test_default_hint_generation_rejects_a_smaller_training_set(tmp_path: Path) -> None:
    generate_dataset("sudoku", tmp_path, seed=43, train_count=2, test_count=2)
    rows = read_jsonl(tmp_path / "sudoku/raw/train.jsonl")
    client = FakeHintClient({row["question"]: row["ground_truth"] for row in rows}, rows[1]["question"])
    config = HintGenerationConfig("sudoku", tmp_path, "https://unused.example/v1", "", "fake", attempts=1)
    with pytest.raises(ValueError, match="Only 1/2 hints passed"):
        asyncio.run(run_hint_generation(config, client=client))
    assert not (tmp_path / "sudoku/train.parquet").exists()


def test_hint_generation_filters_with_local_verifier_and_resumes(tmp_path: Path) -> None:
    generate_dataset("sudoku6x6", tmp_path, seed=43, train_count=2, test_count=1)
    raw_rows = read_jsonl(tmp_path / "sudoku6x6/raw/train.jsonl")
    answer_by_question = {row["question"]: row["ground_truth"] for row in raw_rows}
    incorrect_question = raw_rows[1]["question"]
    client = FakeHintClient(answer_by_question, incorrect_question)
    config = HintGenerationConfig(
        task_name="sudoku6x6",
        data_root=tmp_path,
        base_url="https://unused.example/v1",
        api_key="secret-key-that-must-not-be-written",
        model="fake-model",
        concurrency=2,
        attempts=1,
        allow_partial=True,
    )

    manifest = asyncio.run(run_hint_generation(config, client=client))
    assert manifest["counts"]["success"] == 1
    assert manifest["counts"]["discarded"] == 1
    assert len(manifest["prompt_sha256"]) == 64
    assert len(client.calls) == 2
    for messages, row in zip(client.calls, raw_rows, strict=True):
        serialized_messages = json.dumps(messages, ensure_ascii=False)
        assert row["ground_truth"] not in serialized_messages
        assert messages[-1] == {"role": "user", "content": row["question"]}

    train_frame = pd.read_parquet(tmp_path / "sudoku6x6/train.parquet")
    assert len(train_frame) == 1
    assert "hint" in train_frame.columns
    assert "answer" not in train_frame.columns
    assert train_frame.iloc[0]["reward_model"]["ground_truth"] == raw_rows[0]["ground_truth"]

    manifest_text = (tmp_path / "sudoku6x6/hint_manifest.json").read_text(encoding="utf-8")
    assert "secret-key-that-must-not-be-written" not in manifest_text
    asyncio.run(run_hint_generation(config, client=client))
    assert len(client.calls) == 2
    resumed_manifest = json.loads((tmp_path / "sudoku6x6/hint_manifest.json").read_text(encoding="utf-8"))
    assert resumed_manifest["prompt_sha256"] == manifest["prompt_sha256"]


def test_openai_client_uses_chat_completions_wire_format() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["authorization"] = request.headers.get("Authorization")
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "verified hint"}}]},
        )

    async def exercise() -> dict[str, Any]:
        config = OpenAIClientConfig(
            base_url="https://api.example/v1",
            api_key="token",
            model="model-name",
            enable_thinking=True,
        )
        async with OpenAIChatClient(config, transport=httpx.MockTransport(handler)) as client:
            return await client.complete([{"role": "user", "content": "puzzle only"}])

    response = asyncio.run(exercise())
    assert response["content"] == "verified hint"
    assert captured["url"] == "https://api.example/v1/chat/completions"
    assert captured["authorization"] == "Bearer token"
    assert captured["body"]["messages"] == [{"role": "user", "content": "puzzle only"}]
    assert captured["body"]["enable_thinking"] is True
