from __future__ import annotations

import asyncio
import json
import os
import shlex
import subprocess
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from hhsd.data.io import write_jsonl
from hhsd.data.schema import build_parquet_row, write_parquet
from hhsd.data.validate import validate_dataset
from hhsd.hints.client import OpenAIChatClient, OpenAIClientConfig
from hhsd.hints.generate import HintGenerationConfig, run_hint_generation
from hhsd.tasks import get_task

ROOT = Path(__file__).resolve().parents[1]
ANSWER = "123456456123234561561234345612612345"


def raw_record(split: str = "train") -> dict:
    return {
        "id": f"fixture-{split}",
        "task": "sudoku6x6",
        "question": f"{split} fixture: fill the 6x6 grid and return <answer>...</answer>.",
        "ground_truth": ANSWER,
        "metadata": {"split": split},
    }


def write_fixture_data(data_root: Path, hint: str = f"<answer>{ANSWER}</answer>") -> None:
    task_root = data_root / "sudoku6x6"
    write_parquet(task_root / "train.parquet", [build_parquet_row(raw_record(), hint)])
    write_parquet(task_root / "test.parquet", [build_parquet_row(raw_record("test"))])


def test_data_validation_checks_hint_answers_without_generation(tmp_path: Path) -> None:
    write_fixture_data(tmp_path)
    assert validate_dataset("sudoku6x6", tmp_path, verify_hints=True)["verified_hints"] == 1
    write_fixture_data(tmp_path, hint="<answer>incorrect</answer>")
    with pytest.raises(ValueError, match="stored hint does not pass"):
        validate_dataset("sudoku6x6", tmp_path, verify_hints=True)


def test_data_validation_rejects_missing_hints_and_split_overlap(tmp_path: Path) -> None:
    write_fixture_data(tmp_path)
    task_root = tmp_path / "sudoku6x6"
    write_parquet(task_root / "train.parquet", [build_parquet_row(raw_record())])
    with pytest.raises(ValueError, match="missing columns.*hint"):
        validate_dataset("sudoku6x6", tmp_path)
    write_fixture_data(tmp_path)
    write_parquet(task_root / "test.parquet", [build_parquet_row(raw_record())])
    with pytest.raises(ValueError, match="overlap"):
        validate_dataset("sudoku6x6", tmp_path)


def test_data_validation_detects_stale_parquet_after_problem_replacement(tmp_path: Path) -> None:
    write_fixture_data(tmp_path)
    changed = {**raw_record(), "question": "A replacement question with the same sample ID"}
    write_jsonl(tmp_path / "sudoku6x6/raw/train.jsonl", [changed])
    with pytest.raises(ValueError, match="prompts do not match"):
        validate_dataset("sudoku6x6", tmp_path)


def test_hint_instructions_are_not_added_to_student_inputs() -> None:
    task = get_task("sudoku6x6")
    assert "<hint>" in json.dumps(task.hint_messages("puzzle"))
    assert "<hint>" not in json.dumps(build_parquet_row(raw_record())["prompt"])


def test_default_chat_request_excludes_provider_extensions() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert "enable_thinking" not in body
        assert "separate_reasoning" not in body
        return httpx.Response(200, json={"choices": [{"message": {"content": "hint"}}]})

    async def exercise() -> None:
        config = OpenAIClientConfig("https://api.example/v1", "", "test-model")
        async with OpenAIChatClient(config, transport=httpx.MockTransport(handler)) as client:
            await client.complete([{"role": "user", "content": "question"}])

    asyncio.run(exercise())


class FixtureHintClient:
    def __init__(self):
        self.calls = 0

    async def complete(self, messages):
        self.calls += 1
        assert ANSWER not in json.dumps(messages)
        return {"content": f"<hint>Fixture reasoning. <answer>{ANSWER}</answer></hint>"}


@pytest.mark.parametrize("change", ["question", "model", "attempts"])
def test_hint_resume_rejects_changed_provenance(tmp_path: Path, change: str) -> None:
    raw_path = tmp_path / "sudoku6x6/raw/train.jsonl"
    write_jsonl(raw_path, [raw_record()])
    client = FixtureHintClient()
    config = HintGenerationConfig("sudoku6x6", tmp_path, "https://unused.example/v1", "", "fixture-model")
    asyncio.run(run_hint_generation(config, client))
    assert client.calls == 1
    if change == "question":
        write_jsonl(raw_path, [{**raw_record(), "question": "Replacement with the same ID"}])
    elif change == "model":
        config = replace(config, model="another-model")
    else:
        config = replace(config, attempts=6)
    with pytest.raises(ValueError, match="Hint resume inputs"):
        asyncio.run(run_hint_generation(config, client))
    assert client.calls == 1


def test_failed_hint_replacement_does_not_leave_an_old_training_set(tmp_path: Path) -> None:
    write_jsonl(tmp_path / "sudoku6x6/raw/train.jsonl", [raw_record()])
    config = HintGenerationConfig("sudoku6x6", tmp_path, "https://unused.example/v1", "", "fixture-model")
    asyncio.run(run_hint_generation(config, FixtureHintClient()))

    class IncorrectClient:
        async def complete(self, messages):
            return {"content": "No valid answer"}

    with pytest.raises(ValueError, match="No hints passed"):
        asyncio.run(run_hint_generation(replace(config, resume=False, attempts=1), IncorrectClient()))
    assert not (tmp_path / "sudoku6x6/train.parquet").exists()
    assert not (tmp_path / "sudoku6x6/hint_manifest.json").exists()


@pytest.mark.parametrize("task", ["sudoku", "calcudoku", "arrowmaze", "math"])
@pytest.mark.parametrize("evaluate", [False, True])
def test_launcher_arguments_compose_with_hydra(task: str, evaluate: bool) -> None:
    script = "evaluate_hhsd.sh" if evaluate else "train_hhsd.sh"
    data_root = "/datasets/fixture [data], with=spaces"
    model_path = "/models/fixture [model], with=spaces"
    arguments = [
        "bash", str(ROOT / "scripts" / script), "--task", task,
        "--model-path", model_path, "--data-root", data_root,
        "--output-root", "/outputs/fixture [output], with=spaces", "--dry-run",
    ]
    if evaluate:
        arguments += ["--resume-from", "/checkpoints/global_step_5"]
    result = subprocess.run(arguments, check=True, capture_output=True, text=True,
                            env={**os.environ, "HHSD_RUN_ID": "fixture"})
    command = shlex.split(result.stdout.splitlines()[-1])
    overrides = command[command.index("--config-name=hhsd") + 1:]
    with initialize_config_dir(config_dir=str(ROOT / "verl/trainer/config"), version_base=None):
        config = compose(config_name="hhsd", overrides=overrides)
        # Disabled reward-model backends deliberately retain unused `???`
        # placeholders. Check mandatory values only in the active H²SD nodes.
        for node in ("data", "actor_rollout_ref", "algorithm", "trainer", "reward_manager"):
            OmegaConf.to_container(config[node], resolve=True, throw_on_missing=True)
    assert config.data.train_files == [f"{data_root}/{task}/train.parquet"]
    assert config.actor_rollout_ref.model.path == model_path
    assert config.data.train_batch_size == (4 if task == "math" else 8)
    assert config.actor_rollout_ref.actor.optim.lr == (1e-6 if task == "math" else 5e-6)
    assert config.trainer.val_only == evaluate
    assert config.trainer.val_before_train == evaluate
    assert "{prompt}" in config.algorithm.rlsd.rephrase_user_template
    if evaluate:
        assert config.trainer.resume_from_path == "/checkpoints/global_step_5"
        assert config.actor_rollout_ref.actor.checkpoint.load_contents == ["model"]


def test_validation_only_exits_even_when_initial_validation_is_disabled() -> None:
    from verl.trainer.ppo.ray_trainer import RayPPOTrainer

    config = OmegaConf.create({
        "trainer": {"project_name": "fixture", "experiment_name": "fixture", "logger": ["console"],
                    "val_only": True, "val_before_train": False},
    })
    validate = Mock(return_value={"validation/accuracy": 1.0})
    trainer = SimpleNamespace(config=config, val_reward_fn=object(), train_dataloader=[{}],
                              _load_checkpoint=Mock(), _validate=validate)
    RayPPOTrainer.fit(trainer)
    validate.assert_called_once_with()
