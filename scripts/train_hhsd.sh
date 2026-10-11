#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

usage() {
  cat <<'EOF'
Usage:
  bash scripts/train_hhsd.sh \
    --task {sudoku|calcudoku|arrowmaze|math} \
    --model-path PATH \
    --data-root PATH \
    --output-root PATH \
    [--n-gpus 8] [--n-nodes 1] [--resume-from PATH] \
    [--override KEY=VALUE]... [--dry-run | --print-config]

The expected data files are DATA_ROOT/TASK/train.parquet and test.parquet.
Set DRY_RUN=1 instead of --dry-run to print the resolved command.
Use --override for explicit Hydra overrides, for example a one-step smoke test.
--print-config composes the actual Hydra configuration without starting Ray.
--resume-from expects a native global_step_N directory; --model-path remains
the initial Hugging Face model used to initialize the frozen self-teacher.
EOF
}

TASK=""
MODEL_PATH=""
DATA_ROOT=""
OUTPUT_ROOT=""
N_GPUS="8"
N_NODES="1"
EVAL_ONLY="false"
DRY_RUN_VALUE="${DRY_RUN:-0}"
PRINT_CONFIG="0"
RESUME_FROM=""
HYDRA_OVERRIDES=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --task)
      TASK="${2:?missing value for --task}"
      shift 2
      ;;
    --model-path)
      MODEL_PATH="${2:?missing value for --model-path}"
      shift 2
      ;;
    --data-root)
      DATA_ROOT="${2:?missing value for --data-root}"
      shift 2
      ;;
    --output-root)
      OUTPUT_ROOT="${2:?missing value for --output-root}"
      shift 2
      ;;
    --n-gpus)
      N_GPUS="${2:?missing value for --n-gpus}"
      shift 2
      ;;
    --n-nodes)
      N_NODES="${2:?missing value for --n-nodes}"
      shift 2
      ;;
    --dry-run)
      DRY_RUN_VALUE="1"
      shift
      ;;
    --print-config)
      PRINT_CONFIG="1"
      shift
      ;;
    --resume-from)
      RESUME_FROM="${2:?missing value for --resume-from}"
      shift 2
      ;;
    --override)
      HYDRA_OVERRIDES+=("${2:?missing value for --override}")
      shift 2
      ;;
    --eval-only)
      EVAL_ONLY="true"
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

case "${TASK}" in
  arrow_maze)
    TASK="arrowmaze"
    ;;
esac

if [[ -z "${TASK}" || -z "${MODEL_PATH}" || -z "${DATA_ROOT}" || -z "${OUTPUT_ROOT}" ]]; then
  echo "--task, --model-path, --data-root, and --output-root are required." >&2
  usage >&2
  exit 2
fi
case "${TASK}" in
  sudoku|calcudoku|arrowmaze|math) ;;
  *)
    echo "Unsupported task: ${TASK}" >&2
    exit 2
    ;;
esac
if ! [[ "${N_GPUS}" =~ ^[1-9][0-9]*$ && "${N_NODES}" =~ ^[1-9][0-9]*$ ]]; then
  echo "--n-gpus and --n-nodes must be positive integers." >&2
  exit 2
fi

COMMON_CONFIG="${PROJECT_ROOT}/configs/hhsd/common.yaml"
TASK_CONFIG="${PROJECT_ROOT}/configs/hhsd/${TASK}.yaml"

declare -A CFG
while IFS=$'\t' read -r key value; do
  CFG["${key}"]="${value}"
done < <(
  python - "${COMMON_CONFIG}" "${TASK_CONFIG}" <<'PY'
import json
import sys

merged = {}
for path in sys.argv[1:]:
    with open(path, encoding="utf-8") as handle:
        obj = json.load(handle)
    if not isinstance(obj, dict):
        raise TypeError(f"{path} must contain a mapping")
    merged.update(obj)

for key, value in merged.items():
    if isinstance(value, bool):
        value = str(value).lower()
    elif not isinstance(value, (str, int, float)):
        raise TypeError(f"{key} must be a scalar")
    print(f"{key}\t{value}")
PY
)

required_config_keys=(
  config_name train_batch_size ppo_mini_batch_size learning_rate rollout_n
  val_rollout_n max_prompt_length max_response_length max_model_length
  teacher_max_prompt_length teacher_max_response_length
  rephrase_system_prompt rephrase_user_template
  teacher_hint_system_prompt teacher_hint_user_template
)
for key in "${required_config_keys[@]}"; do
  if [[ -z "${CFG[${key}]:-}" ]]; then
    echo "Missing config key '${key}' in ${COMMON_CONFIG} or ${TASK_CONFIG}." >&2
    exit 2
  fi
done

resolve_repo_path() {
  local path="$1"
  if [[ "${path}" = /* ]]; then
    printf '%s' "${path}"
  else
    printf '%s/%s' "${PROJECT_ROOT}" "${path}"
  fi
}

REPHRASE_SYSTEM_FILE="$(resolve_repo_path "${CFG[rephrase_system_prompt]}")"
REPHRASE_USER_FILE="$(resolve_repo_path "${CFG[rephrase_user_template]}")"
TEACHER_HINT_SYSTEM_FILE="$(resolve_repo_path "${CFG[teacher_hint_system_prompt]}")"
TEACHER_HINT_USER_FILE="$(resolve_repo_path "${CFG[teacher_hint_user_template]}")"
for prompt_file in \
  "${REPHRASE_SYSTEM_FILE}" \
  "${REPHRASE_USER_FILE}" \
  "${TEACHER_HINT_SYSTEM_FILE}" \
  "${TEACHER_HINT_USER_FILE}"; do
  if [[ ! -f "${prompt_file}" ]]; then
    echo "Missing prompt file: ${prompt_file}" >&2
    exit 2
  fi
done

TRAIN_FILE="${DATA_ROOT%/}/${TASK}/train.parquet"
VAL_FILE="${DATA_ROOT%/}/${TASK}/test.parquet"
if [[ "${DRY_RUN_VALUE}" != "1" && "${PRINT_CONFIG}" != "1" ]]; then
  for data_file in "${TRAIN_FILE}" "${VAL_FILE}"; do
    if [[ ! -f "${data_file}" ]]; then
      echo "Missing generated data file: ${data_file}" >&2
      exit 2
    fi
  done
fi

json_quote() {
  python -c 'import json, sys; print(json.dumps(sys.argv[1], ensure_ascii=False))' "$1"
}

REPHRASE_SYSTEM_TEXT="$(<"${REPHRASE_SYSTEM_FILE}")"
REPHRASE_USER_TEXT="$(<"${REPHRASE_USER_FILE}")"
TEACHER_HINT_SYSTEM_TEXT="$(<"${TEACHER_HINT_SYSTEM_FILE}")"
TEACHER_HINT_USER_TEXT="$(<"${TEACHER_HINT_USER_FILE}")"

RUN_ID="${HHSD_RUN_ID:-$(date -u +%Y%m%d_%H%M%S)}"
EXPERIMENT_NAME="HHSD-${TASK}-${RUN_ID}"
RUN_ROOT="${OUTPUT_ROOT%/}/${TASK}/${RUN_ID}"

HYDRA_ARGS=(
  "data.train_files=[$(json_quote "${TRAIN_FILE}")]"
  "data.val_files=[$(json_quote "${VAL_FILE}")]"
  "data.train_batch_size=${CFG[train_batch_size]}"
  "data.max_prompt_length=${CFG[max_prompt_length]}"
  "data.max_response_length=${CFG[max_response_length]}"
  "data.apply_chat_template_kwargs.enable_thinking=${CFG[enable_thinking]}"
  "max_model_len=${CFG[max_model_length]}"
  "actor_rollout_ref.model.path=$(json_quote "${MODEL_PATH}")"
  "actor_rollout_ref.model.trust_remote_code=true"
  "critic.model.path=$(json_quote "${MODEL_PATH}")"
  "critic.model.trust_remote_code=true"
  "actor_rollout_ref.actor.optim.lr=${CFG[learning_rate]}"
  "actor_rollout_ref.actor.ppo_mini_batch_size=${CFG[ppo_mini_batch_size]}"
  "actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${CFG[ppo_max_token_len_per_gpu]}"
  "actor_rollout_ref.actor.ulysses_sequence_parallel_size=${CFG[sequence_parallel_size]}"
  "actor_rollout_ref.actor.self_distillation.teacher_enable_thinking=${CFG[teacher_enable_thinking]}"
  "actor_rollout_ref.rollout.name=${CFG[rollout_backend]}"
  "actor_rollout_ref.rollout.n=${CFG[rollout_n]}"
  "actor_rollout_ref.rollout.val_kwargs.n=${CFG[val_rollout_n]}"
  "actor_rollout_ref.rollout.prompt_length=${CFG[max_prompt_length]}"
  "actor_rollout_ref.rollout.response_length=${CFG[max_response_length]}"
  "actor_rollout_ref.rollout.max_model_len=${CFG[max_model_length]}"
  "actor_rollout_ref.rollout.tensor_model_parallel_size=${CFG[tensor_parallel_size]}"
  "actor_rollout_ref.rollout.gpu_memory_utilization=${CFG[rollout_gpu_memory_utilization]}"
  "actor_rollout_ref.rollout.max_num_batched_tokens=${CFG[rollout_max_batched_tokens]}"
  "actor_rollout_ref.rollout.max_num_seqs=${CFG[rollout_max_num_seqs]}"
  "actor_rollout_ref.rollout.agent.num_workers=${CFG[rollout_workers]}"
  "actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=${CFG[ppo_max_token_len_per_gpu]}"
  "algorithm.adv_estimator=rlsd"
  "algorithm.rlsd.teacher_feedback_source=offline"
  "algorithm.rlsd.wrong_update_mode=reverse_kl"
  "algorithm.rlsd.correct_update_mode=rlsd"
  "algorithm.rlsd.teacher_max_prompt_length=${CFG[teacher_max_prompt_length]}"
  "algorithm.rlsd.teacher_max_response_length=${CFG[teacher_max_response_length]}"
  "algorithm.rlsd.rephrase_system_prompt=$(json_quote "${REPHRASE_SYSTEM_TEXT}")"
  "algorithm.rlsd.rephrase_user_template=$(json_quote "${REPHRASE_USER_TEXT}")"
  "algorithm.rlsd.teacher_hint_system_prompt=$(json_quote "${TEACHER_HINT_SYSTEM_TEXT}")"
  "algorithm.rlsd.teacher_hint_user_template=$(json_quote "${TEACHER_HINT_USER_TEXT}")"
  "reward_manager.name=naive"
  "reward_model.use_reward_loop=false"
  "trainer.project_name=HHSD"
  "trainer.group_name=HHSD"
  "trainer.experiment_name=${EXPERIMENT_NAME}"
  "trainer.n_gpus_per_node=${N_GPUS}"
  "trainer.nnodes=${N_NODES}"
  "trainer.total_epochs=${CFG[total_epochs]}"
  "trainer.test_freq=${CFG[test_frequency]}"
  "trainer.save_freq=${CFG[save_frequency]}"
  "trainer.val_only=${EVAL_ONLY}"
  "trainer.val_before_train=${EVAL_ONLY}"
  "trainer.default_local_dir=$(json_quote "${RUN_ROOT}/checkpoints")"
  "trainer.rollout_data_dir=$(json_quote "${RUN_ROOT}/rollouts")"
  "trainer.validation_data_dir=$(json_quote "${RUN_ROOT}/validation")"
)

if [[ "${TASK}" == "math" ]]; then
  MATH_VAL_FILES=()
  for benchmark in aime_2025 aime_2026 minerva_math; do
    benchmark_file="${DATA_ROOT%/}/math/val_benchmarks/${benchmark}_val.parquet"
    if [[ "${DRY_RUN_VALUE}" != "1" && "${PRINT_CONFIG}" != "1" && ! -f "${benchmark_file}" ]]; then
      echo "Missing math evaluation file: ${benchmark_file}" >&2
      exit 2
    fi
    MATH_VAL_FILES+=("$(json_quote "${benchmark_file}")")
  done
  MATH_VAL_LIST="$(IFS=,; echo "${MATH_VAL_FILES[*]}")"
  MATH_REVERSE_KL_COEF="0.5"
  if [[ "${MODEL_PATH,,}" == *14b* ]]; then
    MATH_REVERSE_KL_COEF="1.0"
  fi
  HYDRA_ARGS+=(
    "data.val_files=[${MATH_VAL_LIST}]"
    "data.filter_overlong_prompts=false"
    "algorithm.norm_adv_by_std_in_grpo=false"
    "algorithm.rollout_correction.rollout_is=token"
    "algorithm.rlsd.reverse_kl_coef=${MATH_REVERSE_KL_COEF}"
  )
  if [[ "${EVAL_ONLY}" == "true" ]]; then
    HYDRA_ARGS+=(
      "actor_rollout_ref.rollout.val_kwargs.n=16"
      "actor_rollout_ref.rollout.val_kwargs.do_sample=true"
      "actor_rollout_ref.rollout.val_kwargs.temperature=1.0"
    )
  fi
fi

if [[ -n "${RESUME_FROM}" ]]; then
  if ! [[ "${RESUME_FROM%/}" =~ (^|/)global_step_[0-9]+$ ]]; then
    echo "--resume-from must name a global_step_N directory, not its actor subdirectory." >&2
    exit 2
  fi
  HYDRA_ARGS+=("trainer.resume_mode=resume_path" "trainer.resume_from_path=$(json_quote "${RESUME_FROM%/}")")
  if [[ "${EVAL_ONLY}" == "true" ]]; then
    HYDRA_ARGS+=("actor_rollout_ref.actor.checkpoint.load_contents=[model]")
  fi
fi

COMMAND=(
  python -m verl.trainer.main_ppo
  "--config-name=${CFG[config_name]}"
  "${HYDRA_ARGS[@]}"
  "${HYDRA_OVERRIDES[@]}"
)

echo "HHSD task: ${TASK}"
echo "Train data: ${TRAIN_FILE}"
echo "Validation data: ${VAL_FILE}"
echo "Output: ${RUN_ROOT}"
echo "Training hint source: offline top-level 'hint' field (API disabled)"
if [[ "${DRY_RUN_VALUE}" == "1" ]]; then
  printf 'PYTHONPATH=%q' "${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
  printf ' %q' "${COMMAND[@]}"
  printf '\n'
  exit 0
fi

export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
if [[ "${PRINT_CONFIG}" == "1" ]]; then
  exec "${COMMAND[@]}" --cfg job --resolve
fi
VALIDATION_ARGS=(--task "${TASK}" --data-root "${DATA_ROOT}")
if [[ "${EVAL_ONLY}" == "true" ]]; then
  VALIDATION_ARGS+=(--eval-only)
fi
python -m hhsd.data.validate "${VALIDATION_ARGS[@]}"
mkdir -p "${RUN_ROOT}"
exec "${COMMAND[@]}"
