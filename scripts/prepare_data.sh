#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TASK="${1:-all}"
OUTPUT_ROOT="${2:-${REPO_ROOT}/generated-data}"
SEED="${3:-42}"
OUTPUT_ROOT="$(python -c 'import os, sys; print(os.path.abspath(sys.argv[1]))' "${OUTPUT_ROOT}")"

cd "${REPO_ROOT}"

if [[ "${TASK}" == "all" ]]; then
    TASKS=(sudoku calcudoku arrowmaze math)
else
    TASKS=("${TASK}")
fi

for task_name in "${TASKS[@]}"; do
    if [[ "${task_name}" == "math" ]]; then
        python -m hhsd.data.prepare_math --output-root "${OUTPUT_ROOT}"
        continue
    fi
    python -m hhsd.data.generate \
        --task "${task_name}" \
        --output-root "${OUTPUT_ROOT}" \
        --seed "${SEED}"
done
