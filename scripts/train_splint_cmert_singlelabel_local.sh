#!/bin/bash
# Local launcher for Splint CMeRT single-label training
# using DINOv3 spatial features + VideoMAEv2 temporal features.
#
# This script does not submit a Slurm job. Run it inside an interactive GPU
# allocation or another environment where `singularity --nv` can access a GPU.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
ORCHESTRATOR="${REPO_ROOT}/scripts/train_splint_cmert_singlelabel.sh"
LOG_DIR="${REPO_ROOT}/logs"
LOG_FILE="${LOG_FILE:-${LOG_DIR}/cmert_splint_singlelabel_dinov3_videomaev2_local_$(date +%Y%m%d_%H%M%S).log}"

if [[ ! -f "${ORCHESTRATOR}" ]]; then
  echo "Orchestrator not found: ${ORCHESTRATOR}" >&2
  exit 1
fi

mkdir -p "${LOG_DIR}"

export CONFIG_FILE_REL="${CONFIG_FILE_REL:-configs/Splint/cmert_dinov3_videomaev2_splint_singlelabel_1x.yaml}"
export TARGET_PERFRAME_DIR="${TARGET_PERFRAME_DIR:-target_perframe_singlelabel}"
export RUN_ENCODER="${RUN_ENCODER:-dinov3_vmaev2h}"
export RUN_MODALITY="${RUN_MODALITY:-twostream}"
export RUN_VISUAL_FEATURE="${RUN_VISUAL_FEATURE:-features/dinov3/local-dinov3_vith16plus-dinov3_vith16plus_pretrain_lvd1689m-7c1da9a5/rgb_splint_dinov3}"
export RUN_MOTION_FEATURE="${RUN_MOTION_FEATURE:-features/videomaev2/OpenGVLab--VideoMAEv2-Huge/flow_splint_videomaev2}"
export RUN_OBJECT_FEATURE="${RUN_OBJECT_FEATURE:-${RUN_MOTION_FEATURE}}"
export RUN_FPS="${RUN_FPS:-4}"
export RUN_BATCH_SIZE="${RUN_BATCH_SIZE:-16}"
export LR_VALUES="${LR_VALUES:-1e-4}"
export RUN_SEED="${RUN_SEED:-0}"
# Boundary-focused temporal sweep for improving repo start@1s.
# Override any variable at launch time to narrow/expand the grid.
export LONG_SEC_VALUES="${LONG_SEC_VALUES:-32}"
export RUN_LONG_SAMPLE_RATE="${RUN_LONG_SAMPLE_RATE:-1}"
export WORK_SEC_VALUES="${WORK_SEC_VALUES:-8}"
export RUN_WORK_SAMPLE_RATE="${RUN_WORK_SAMPLE_RATE:-1}"
export CONTEXT_SEC_VALUES="${CONTEXT_SEC_VALUES:-8.0}"
export RUN_CONTEXT_SAMPLE_RATE="${RUN_CONTEXT_SAMPLE_RATE:-1}"
export RUN_ANTICIPATION_SECONDS="${RUN_ANTICIPATION_SECONDS:-1}"
export FUTURE_SEC_VALUES="${FUTURE_SEC_VALUES:-8}"
export RUN_FUTURE_SAMPLE_RATE="${RUN_FUTURE_SAMPLE_RATE:-1}"
RUN_BOUNDARY_TUNING="${RUN_BOUNDARY_TUNING:-1}"
if [[ "${RUN_BOUNDARY_TUNING}" == "1" || "${RUN_BOUNDARY_TUNING,,}" == "true" ]]; then
  export RUN_SESSION_SUFFIX="${RUN_SESSION_SUFFIX:-_bal-none_c04c05_bwretune}"
else
  export RUN_SESSION_SUFFIX="${RUN_SESSION_SUFFIX:-_bal-none_c04c05}"
fi
# Keep epoch checkpoints by default so external repo-metric checkpoint
# selection can choose the best model by complete_accuracy_start_1.0s.
export RUN_SAVE_BEST_ONLY="${RUN_SAVE_BEST_ONLY:-False}"
export RUN_SAVE_START_EPOCH="${RUN_SAVE_START_EPOCH:-12}"
export LOG_FILE

# Boundary-loss retuning grid. The temporal/model setting above is fixed by
# default so each run isolates the boundary-weighting effect.
BOUNDARY_START_WINDOW_SEC_VALUES="${BOUNDARY_START_WINDOW_SEC_VALUES:-0.25 0.5 1.0}"
BOUNDARY_START_WEIGHT_VALUES="${BOUNDARY_START_WEIGHT_VALUES:-4.0 6.0 8.0}"
BOUNDARY_TRANSITION_WEIGHT_VALUES="${BOUNDARY_TRANSITION_WEIGHT_VALUES:-1.0 2.0}"
BOUNDARY_APPLY_TO_FUTURE_VALUES="${BOUNDARY_APPLY_TO_FUTURE_VALUES:-False}"

echo "Local CMeRT Splint single-label training"
echo "  host:           $(hostname)"
echo "  repo:           ${REPO_ROOT}"
echo "  fps:            ${RUN_FPS}"
echo "  encoder:        ${RUN_ENCODER}"
echo "  visual feature: ${RUN_VISUAL_FEATURE}"
echo "  motion feature: ${RUN_MOTION_FEATURE}"
echo "  target dir:     ${TARGET_PERFRAME_DIR}"
echo "  lr values:      ${LR_VALUES}"
echo "  temporal sweep: long=[${LONG_SEC_VALUES}] work=[${WORK_SEC_VALUES}] context=[${CONTEXT_SEC_VALUES}] future=[${FUTURE_SEC_VALUES}]"
echo "  sample rates:   long=${RUN_LONG_SAMPLE_RATE} work=${RUN_WORK_SAMPLE_RATE} context=${RUN_CONTEXT_SAMPLE_RATE} future=${RUN_FUTURE_SAMPLE_RATE}"
echo "  checkpointing:  save_best_only=${RUN_SAVE_BEST_ONLY:-False} save_start_epoch=${RUN_SAVE_START_EPOCH:-8}"
echo "  session suffix: ${RUN_SESSION_SUFFIX}"
echo "  boundary tune:  ${RUN_BOUNDARY_TUNING}"
if [[ "${RUN_BOUNDARY_TUNING}" == "1" || "${RUN_BOUNDARY_TUNING,,}" == "true" ]]; then
  echo "  boundary grid:  start_window=[${BOUNDARY_START_WINDOW_SEC_VALUES}] start_weight=[${BOUNDARY_START_WEIGHT_VALUES}] transition_weight=[${BOUNDARY_TRANSITION_WEIGHT_VALUES}] apply_to_future=[${BOUNDARY_APPLY_TO_FUTURE_VALUES}]"
else
  echo "  boundary loss:  enabled=${BOUNDARY_LOSS_ENABLED:-<from-config>} start_window=${BOUNDARY_START_WINDOW_SEC:-1.0} start_weight=${BOUNDARY_START_WEIGHT:-4.0} transition_weight=${BOUNDARY_TRANSITION_WEIGHT:-2.0} apply_to_future=${BOUNDARY_APPLY_TO_FUTURE:-False}"
fi
echo "  log:            ${LOG_FILE}"
echo

if [[ "${RUN_BOUNDARY_TUNING}" == "1" || "${RUN_BOUNDARY_TUNING,,}" == "true" ]]; then
  read -r -a BOUNDARY_START_WINDOWS <<< "${BOUNDARY_START_WINDOW_SEC_VALUES}"
  read -r -a BOUNDARY_START_WEIGHTS <<< "${BOUNDARY_START_WEIGHT_VALUES}"
  read -r -a BOUNDARY_TRANSITION_WEIGHTS <<< "${BOUNDARY_TRANSITION_WEIGHT_VALUES}"
  read -r -a BOUNDARY_FUTURE_FLAGS <<< "${BOUNDARY_APPLY_TO_FUTURE_VALUES}"

  TOTAL_BOUNDARY_RUNS=$(( ${#BOUNDARY_START_WINDOWS[@]} * ${#BOUNDARY_START_WEIGHTS[@]} * ${#BOUNDARY_TRANSITION_WEIGHTS[@]} * ${#BOUNDARY_FUTURE_FLAGS[@]} ))
  BOUNDARY_RUN_INDEX=0
  for WINDOW_SEC in "${BOUNDARY_START_WINDOWS[@]}"; do
    for START_WEIGHT in "${BOUNDARY_START_WEIGHTS[@]}"; do
      for TRANSITION_WEIGHT in "${BOUNDARY_TRANSITION_WEIGHTS[@]}"; do
        for APPLY_TO_FUTURE in "${BOUNDARY_FUTURE_FLAGS[@]}"; do
          BOUNDARY_RUN_INDEX=$((BOUNDARY_RUN_INDEX + 1))
          export BOUNDARY_LOSS_ENABLED=True
          export BOUNDARY_START_WINDOW_SEC="${WINDOW_SEC}"
          export BOUNDARY_START_WEIGHT="${START_WEIGHT}"
          export BOUNDARY_TRANSITION_WEIGHT="${TRANSITION_WEIGHT}"
          export BOUNDARY_APPLY_TO_FUTURE="${APPLY_TO_FUTURE}"

          echo "===== Boundary tune ${BOUNDARY_RUN_INDEX}/${TOTAL_BOUNDARY_RUNS} ====="
          echo "  start_window=${BOUNDARY_START_WINDOW_SEC}s start_weight=${BOUNDARY_START_WEIGHT} transition_weight=${BOUNDARY_TRANSITION_WEIGHT} apply_to_future=${BOUNDARY_APPLY_TO_FUTURE}"
          bash "${ORCHESTRATOR}" "$@"
        done
      done
    done
  done
else
  bash "${ORCHESTRATOR}" "$@"
fi
