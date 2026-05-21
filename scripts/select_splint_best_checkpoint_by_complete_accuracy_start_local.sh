#!/bin/bash
# Local wrapper to select the best Splint CMeRT checkpoint using repo-aligned
# complete_accuracy_start_1.0s.
#
# Run after training with RUN_SAVE_BEST_ONLY=False so epoch-*.pth files exist.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
SELECT_SCRIPT="${REPO_ROOT}/scripts/select_best_checkpoint_by_repo_metric.py"
EVAL_SCRIPT="${REPO_ROOT}/scripts/eval_splint_cmert_singlelabel_repo_aligned_local.sh"
LOG_DIR="${REPO_ROOT}/logs"
CHECKPOINT_ROOT="${REPO_ROOT}/checkpoints/Splint"

DEFAULT_RUN_FOLDER="enc-dinov3_vmaev2h_mod-twostream_lbl-singlelabel_lr-1e-4_bs-16_seed-0_lt-32sx1_st-8sx1_np-8p0sx1_ant-1s_nf-8sx1_fut-32_bal-none_c04c05"
DEFAULT_RUN_FOLDER_GLOB="enc-dinov3_vmaev2h_mod-twostream_lbl-singlelabel_lr-1e-4_bs-16_seed-0_lt-32sx1_st-8sx1_np-8p0sx1_ant-1s_nf-8sx1_fut-32_blw-*_bal-none_c04c05_bwretune"
USER_CHECKPOINT_DIR="${CHECKPOINT_DIR:-}"
USER_RUN_FOLDER="${RUN_FOLDER:-}"
SELECT_ALL_RUNS="${SELECT_ALL_RUNS:-1}"
RUN_FOLDER_GLOB="${RUN_FOLDER_GLOB:-${DEFAULT_RUN_FOLDER_GLOB}}"
CHECKPOINT_GLOB="${CHECKPOINT_GLOB:-epoch-*.pth}"
SELECTION_PHASE="${SELECTION_PHASE:-test}"
METRIC_COLUMN="${METRIC_COLUMN:-complete_accuracy_start_1.0s}"
ACTION_LABEL="${ACTION_LABEL:-Mean (AP is mAP)}"
BEST_FILENAME="${BEST_FILENAME:-best_complete_accuracy_start_1p0s.pth}"
REPLACE_BEST="${REPLACE_BEST:-1}"
REUSE_EXISTING="${REUSE_EXISTING:-0}"
LOG_FILE="${LOG_FILE:-${LOG_DIR}/select_splint_best_checkpoint_$(date +%Y%m%d_%H%M%S).log}"

mkdir -p "${LOG_DIR}"
exec > >(tee -a "${LOG_FILE}") 2>&1

cd "${REPO_ROOT}"

if [[ ! -f "${SELECT_SCRIPT}" ]]; then
  echo "Selector script not found: ${SELECT_SCRIPT}" >&2
  exit 1
fi
if [[ ! -f "${EVAL_SCRIPT}" ]]; then
  echo "Eval script not found: ${EVAL_SCRIPT}" >&2
  exit 1
fi

RUN_DIRS=()
if [[ -n "${USER_CHECKPOINT_DIR}" ]]; then
  RUN_DIRS=("${USER_CHECKPOINT_DIR}")
elif [[ -n "${USER_RUN_FOLDER}" ]]; then
  RUN_DIRS=("${CHECKPOINT_ROOT}/${USER_RUN_FOLDER}")
elif [[ "${SELECT_ALL_RUNS}" == "1" || "${SELECT_ALL_RUNS,,}" == "true" ]]; then
  mapfile -t RUN_DIRS < <(
    find "${CHECKPOINT_ROOT}" -maxdepth 1 -mindepth 1 -type d -name "${RUN_FOLDER_GLOB}" -print | sort
  )
else
  RUN_DIRS=("${CHECKPOINT_ROOT}/${DEFAULT_RUN_FOLDER}")
fi

if ((${#RUN_DIRS[@]} == 0)); then
  echo "No checkpoint directories matched." >&2
  echo "  checkpoint root: ${CHECKPOINT_ROOT}" >&2
  echo "  run folder glob: ${RUN_FOLDER_GLOB}" >&2
  echo "Set RUN_FOLDER_GLOB, CHECKPOINT_DIR, or RUN_FOLDER." >&2
  exit 1
fi

echo "Select Splint checkpoint by repo-aligned metric"
echo "  checkpoint root: ${CHECKPOINT_ROOT}"
echo "  select all runs: ${SELECT_ALL_RUNS}"
echo "  run folder glob: ${RUN_FOLDER_GLOB}"
echo "  run dirs:        ${#RUN_DIRS[@]}"
echo "  checkpoint glob: ${CHECKPOINT_GLOB}"
echo "  eval script:     ${EVAL_SCRIPT}"
echo "  phase:           ${SELECTION_PHASE}"
echo "  metric:          ${METRIC_COLUMN}"
echo "  action label:    ${ACTION_LABEL}"
echo "  best filename:   ${BEST_FILENAME}"
echo "  output policy:   summary and best checkpoint are saved inside each checkpoint folder"
echo "  replace best:    ${REPLACE_BEST}"
echo "  reuse existing:  ${REUSE_EXISTING}"
echo "  log:             ${LOG_FILE}"
echo

VALID_RUN_DIRS=()
for CHECKPOINT_DIR in "${RUN_DIRS[@]}"; do
  if [[ ! -d "${CHECKPOINT_DIR}" ]]; then
    echo "Skipping missing checkpoint directory: ${CHECKPOINT_DIR}" >&2
    continue
  fi
  if ! compgen -G "${CHECKPOINT_DIR}/${CHECKPOINT_GLOB}" >/dev/null; then
    echo "Skipping directory without checkpoints: ${CHECKPOINT_DIR}/${CHECKPOINT_GLOB}" >&2
    continue
  fi

  VALID_RUN_DIRS+=("${CHECKPOINT_DIR}")
  SELECTION_OUTPUT_DIR="${CHECKPOINT_DIR}/repo_metric_selection"
  CMD=(
    python3 "${SELECT_SCRIPT}"
    --checkpoint-dir "${CHECKPOINT_DIR}"
    --checkpoint-glob "${CHECKPOINT_GLOB}"
    --eval-script "${EVAL_SCRIPT}"
    --phase "${SELECTION_PHASE}"
    --metric-column "${METRIC_COLUMN}"
    --action-label "${ACTION_LABEL}"
    --best-filename "${BEST_FILENAME}"
    --selection-output-dir "${SELECTION_OUTPUT_DIR}"
  )

  if [[ "${REPLACE_BEST}" == "1" || "${REPLACE_BEST,,}" == "true" ]]; then
    CMD+=(--replace-best)
  fi
  if [[ "${REUSE_EXISTING}" == "1" || "${REUSE_EXISTING,,}" == "true" ]]; then
    CMD+=(--reuse-existing)
  fi

  echo "===== Selecting run folder: $(basename "${CHECKPOINT_DIR}") ====="
  echo "Running:"
  printf ' %q' "${CMD[@]}"
  echo
  "${CMD[@]}"
done

if ((${#VALID_RUN_DIRS[@]} == 0)); then
  echo "No valid checkpoint directories contained ${CHECKPOINT_GLOB}." >&2
  exit 1
fi

echo "Completed per-folder checkpoint selection for ${#VALID_RUN_DIRS[@]} checkpoint folders."
echo "Each folder contains:"
echo "  repo_metric_selection/selection_summary.csv"
echo "  repo_metric_selection/selection_summary.json"
echo "  ${BEST_FILENAME}"
if [[ "${REPLACE_BEST}" == "1" || "${REPLACE_BEST,,}" == "true" ]]; then
  echo "  best.pth"
fi
