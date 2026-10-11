#!/usr/bin/env bash
set -euo pipefail

: "${IMAGE:?Set IMAGE to a public or locally available training image}"
: "${MODEL_PATH:?Set MODEL_PATH to the model checkpoint}"
: "${DATA_ROOT:?Set DATA_ROOT to the generated dataset root}"
: "${OUTPUT_ROOT:?Set OUTPUT_ROOT to a writable output directory}"
: "${TASK:?Set TASK to sudoku, calcudoku, arrowmaze, or math}"

N_NODES="${N_NODES:-1}"
N_GPUS_PER_NODE="${N_GPUS_PER_NODE:-8}"
REPO_MOUNT="${REPO_MOUNT:-/workspace/H2SD}"

# Adapt the resource flags below to your rjob installation.  No internal
# registry, namespace, mount, or credential is assumed by this public example.
rjob submit \
  --image "${IMAGE}" \
  --nodes "${N_NODES}" \
  --gpus-per-node "${N_GPUS_PER_NODE}" \
  -- \
  bash "${REPO_MOUNT}/scripts/train_h2sd.sh" \
    --task "${TASK}" \
    --model-path "${MODEL_PATH}" \
    --data-root "${DATA_ROOT}" \
    --output-root "${OUTPUT_ROOT}" \
    --n-nodes "${N_NODES}" \
    --n-gpus "${N_GPUS_PER_NODE}"
