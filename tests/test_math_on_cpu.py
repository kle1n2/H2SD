from pathlib import Path

import pandas as pd
import pytest

from h2sd.data.io import write_jsonl
from h2sd.data.prepare_math import normalize_row, prepare_math
from h2sd.data.validate import validate_dataset
from h2sd.tasks import compute_score


@pytest.mark.parametrize("response", ["Reasoning\nAnswer: 0.5", r"Reasoning \boxed{\frac{1}{2}}"])
def test_math_verifier_accepts_equivalent_answers_in_both_formats(response: str) -> None:
    assert compute_score("minerva_math", response, "0.5")["score"] == 1.0
    assert compute_score("aime_2025", "Answer: 11", "12")["score"] == 0.0


def test_local_math_preparation_preserves_prompts_and_verifies_hints(tmp_path: Path) -> None:
    sources = {}
    for index, name in enumerate(("math_dapo", "aime_2025", "aime_2026", "minerva_math")):
        path = tmp_path / f"{name}.jsonl"
        row = {"prompt": [{"role": "user", "content": f"Unique question {index}"}],
               "reward_model": {"ground_truth": str(index)}, "answer": f"Reasoning\nAnswer: {index}"}
        write_jsonl(path, [row])
        sources[name] = path
    output = tmp_path / "output"
    manifest = prepare_math(output, sources, enforce_counts=False)
    assert manifest["train_parquet_ready"]
    assert manifest["benchmarks"] == {"aime_2025": 1, "aime_2026": 1, "minerva_math": 1}
    result = validate_dataset("math", output, verify_hints=True)
    assert (result["train"], result["validation"], result["verified_hints"]) == (1, 3, 1)
    train = pd.read_parquet(output / "math/train.parquet")
    assert train.iloc[0]["prompt"][0]["content"] == "Unique question 0"
    assert train.iloc[0]["hint"] == "Reasoning\nAnswer: 0"
    for name in manifest["benchmarks"]:
        frame = pd.read_parquet(output / f"math/val_benchmarks/{name}_val.parquet")
        assert frame.iloc[0]["data_source"] == name


def test_math_sources_without_hints_still_prepare_raw_training_questions(tmp_path: Path) -> None:
    record, hint = normalize_row({"prompt": "What is 2+2?", "solution": "4"}, "math_dapo", 0)
    assert record["ground_truth"] == "4"
    assert 'Answer:' in record["question"]
    assert hint is None


def test_wrong_benchmark_sizes_are_rejected(tmp_path: Path) -> None:
    sources = {}
    for name in ("math_dapo", "aime_2025", "aime_2026", "minerva_math"):
        path = tmp_path / f"{name}.jsonl"
        write_jsonl(path, [{"question": name, "answer": "1"}])
        sources[name] = path
    with pytest.raises(ValueError, match="expected 30 unique problems"):
        prepare_math(tmp_path / "output", sources)
