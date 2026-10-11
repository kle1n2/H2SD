from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEXT_SUFFIXES = {
    ".cfg",
    ".cff",
    ".env",
    ".ini",
    ".json",
    ".md",
    ".py",
    ".sh",
    ".toml",
    ".txt",
    ".yaml",
    ".yml",
}
GENERATED_SUFFIXES = {".arrow", ".bin", ".ckpt", ".jsonl", ".parquet", ".pt", ".pth", ".safetensors"}
IGNORED_PARTS = {".git", ".pytest_cache", ".ruff_cache", "__pycache__"}
MAX_FILE_BYTES = 5 * 1024 * 1024
MAX_REPOSITORY_BYTES = 100 * 1024 * 1024


def repository_files() -> list[Path]:
    return [
        path
        for path in ROOT.rglob("*")
        if path.is_file() and not any(part in IGNORED_PARTS for part in path.relative_to(ROOT).parts)
    ]


def test_required_open_source_files_exist() -> None:
    required = {
        "README.md",
        "README_zh.md",
        "LICENSE",
        "NOTICE",
        "THIRD_PARTY_NOTICES.md",
        "CITATION.cff",
        "environment.yml",
        "requirements/base.txt",
        "requirements/gpu-cu128.txt",
        "requirements/flash-attn.txt",
    }
    missing = sorted(relative for relative in required if not (ROOT / relative).is_file())
    assert not missing, f"missing open-source files: {missing}"


def test_repository_contains_no_generated_datasets_hints_or_weights() -> None:
    artifacts = sorted(
        str(path.relative_to(ROOT)) for path in repository_files() if path.suffix.lower() in GENERATED_SUFFIXES
    )
    assert not artifacts, f"generated datasets, hints, or weights must not be included: {artifacts}"


def test_repository_stays_source_sized() -> None:
    files = repository_files()
    oversized = sorted(
        str(path.relative_to(ROOT))
        for path in files
        if path.stat().st_size > MAX_FILE_BYTES
    )
    assert not oversized, f"individual source files exceed 5 MiB: {oversized}"
    assert sum(path.stat().st_size for path in files) <= MAX_REPOSITORY_BYTES


def test_repository_contains_no_private_runtime_values() -> None:
    private_patterns = (
        r"/(?:mnt|home|Users)/[^\s\"'`<>]+",
        r"\b(?:10\.(?:\d{1,3}\.){2}\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|"
        r"172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b",
        r"https?://[^\s/]+\.(?:internal|local)(?:[/:]|\b)",
        r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----",
    )
    findings: list[str] = []
    for path in repository_files():
        if path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for pattern in private_patterns:
            if re.search(pattern, text):
                findings.append(f"{path.relative_to(ROOT)}: private path, address, or credential")
    assert not findings, "private runtime values found:\n" + "\n".join(findings)


def test_requirements_are_public_and_exclude_decord() -> None:
    requirement_text = "\n".join(
        path.read_text(encoding="utf-8") for path in sorted((ROOT / "requirements").glob("*.txt"))
    ).lower()
    assert "decord" not in requirement_text
    assert "file://" not in requirement_text
    assert ".whl" not in requirement_text


def test_readme_documents_environment_and_scripts() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "Hybrid Hindsight Self-Distillation" in readme
    assert "conda env create -f environment.yml" in readme
    assert "scripts/prepare_data.sh" in readme
    assert "scripts/train_hhsd.sh" in readme
    assert "scripts/evaluate_hhsd.sh" in readme
