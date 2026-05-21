#!/bin/bash
# Direct local runner for Splint CMeRT single-label training.
# Run from an interactive GPU allocation or a machine with visible GPUs:
#   bash scripts/train_splint_cmert_singlelabel.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
pwd; hostname; date

REPO_ROOT="${REPO_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
CONTAINER="${CONTAINER:-${PROJECT_ROOT}/demo/vllm-084}"
CONTAINER_PYTHON="/usr/bin/python3.12"
TRAIN_SCRIPT="${REPO_ROOT}/main.py"
CONFIG_FILE_REL="${CONFIG_FILE_REL:-configs/Splint/cmert_dinov3_videomaev2_splint_singlelabel_1x.yaml}"
CONFIG_FILE="${REPO_ROOT}/${CONFIG_FILE_REL}"
OUTPUT_DIR_OVERRIDE="${OUTPUT_DIR_OVERRIDE:-checkpoints/Splint}"

RUN_ENCODER="${RUN_ENCODER:-dinov3_vmaev2h}"
RUN_MODALITY="${RUN_MODALITY:-twostream}"
LABEL_MODE_TAG="singlelabel"
TARGET_PERFRAME_DIR="${TARGET_PERFRAME_DIR:-target_perframe_singlelabel}"
RUN_VISUAL_FEATURE="${RUN_VISUAL_FEATURE:-features/dinov3/local-dinov3_vith16plus-dinov3_vith16plus_pretrain_lvd1689m-7c1da9a5/rgb_splint_dinov3}"
RUN_MOTION_FEATURE="${RUN_MOTION_FEATURE:-features/videomaev2/OpenGVLab--VideoMAEv2-Huge/flow_splint_videomaev2}"
RUN_OBJECT_FEATURE="${RUN_OBJECT_FEATURE:-${RUN_MOTION_FEATURE}}"

LR_VALUES=(${LR_VALUES:-1e-4})
RUN_BATCH_SIZE="${RUN_BATCH_SIZE:-16}"
RUN_SEED="${RUN_SEED:-0}"
RUN_FPS="${RUN_FPS:-4}"
# Boundary-focused temporal sweep for improving repo start@1s.
# Override any variable at launch time to narrow/expand the grid.
LONG_SEC_VALUES=(${LONG_SEC_VALUES:-4 8})
RUN_LONG_SAMPLE_RATE="${RUN_LONG_SAMPLE_RATE:-1}"
WORK_SEC_VALUES=(${WORK_SEC_VALUES:-2 4})
RUN_WORK_SAMPLE_RATE="${RUN_WORK_SAMPLE_RATE:-1}"
CONTEXT_SEC_VALUES=(${CONTEXT_SEC_VALUES:-0.5 1.0})
RUN_CONTEXT_SAMPLE_RATE="${RUN_CONTEXT_SAMPLE_RATE:-1}"
RUN_ANTICIPATION_SECONDS="${RUN_ANTICIPATION_SECONDS:-1}"
FUTURE_SEC_VALUES=(${FUTURE_SEC_VALUES:-1 2})
RUN_FUTURE_SAMPLE_RATE="${RUN_FUTURE_SAMPLE_RATE:-1}"

RUN_SAVE_BEST_ONLY="${RUN_SAVE_BEST_ONLY:-True}"
RUN_SAVE_START_EPOCH="${RUN_SAVE_START_EPOCH:-8}"
RUN_BEST_METRIC="${RUN_BEST_METRIC:-det_map}"
RUN_BEST_MODE="${RUN_BEST_MODE:-max}"
RUN_BEST_START_EPOCH="${RUN_BEST_START_EPOCH:-1}"
RUN_BEST_FILENAME="${RUN_BEST_FILENAME:-best.pth}"
RUN_SESSION_SUFFIX="${RUN_SESSION_SUFFIX:-_bal-none}"
BOUNDARY_LOSS_ENABLED="${BOUNDARY_LOSS_ENABLED:-}"
BOUNDARY_START_WINDOW_SEC="${BOUNDARY_START_WINDOW_SEC:-1.0}"
BOUNDARY_START_WEIGHT="${BOUNDARY_START_WEIGHT:-4.0}"
BOUNDARY_TRANSITION_WEIGHT="${BOUNDARY_TRANSITION_WEIGHT:-2.0}"
BOUNDARY_APPLY_TO_FUTURE="${BOUNDARY_APPLY_TO_FUTURE:-False}"
CACHE_ROOT="${REPO_ROOT}/cache"

mkdir -p "${REPO_ROOT}/logs" "${CACHE_ROOT}"
LOG_FILE="${LOG_FILE:-${REPO_ROOT}/logs/cmert_splint_singlelabel_train_local_$(date +%Y%m%d_%H%M%S).log}"
exec > >(tee -a "${LOG_FILE}") 2>&1
echo "Log file: ${LOG_FILE}"
cd "${REPO_ROOT}"

if [[ ! -f "${TRAIN_SCRIPT}" ]]; then echo "Training script not found: ${TRAIN_SCRIPT}" >&2; exit 1; fi
if [[ ! -f "${CONFIG_FILE}" ]]; then echo "Config not found: ${CONFIG_FILE}" >&2; exit 1; fi
if [[ ! -f "${REPO_ROOT}/data/Splint/session_index.csv" ]]; then echo "Missing data/Splint/session_index.csv. Run prepare_splint_cmert_data.py first." >&2; exit 1; fi
if [[ ! -d "${REPO_ROOT}/data/Splint/${TARGET_PERFRAME_DIR}" ]]; then echo "Missing data/Splint/${TARGET_PERFRAME_DIR}. Run prepare_splint_cmert_data.py first." >&2; exit 1; fi
if [[ ! -d "${REPO_ROOT}/data/Splint/${RUN_VISUAL_FEATURE}" ]]; then echo "Missing visual features: ${REPO_ROOT}/data/Splint/${RUN_VISUAL_FEATURE}. Run extract_splint_dinov3_videomaev2_features.sh first." >&2; exit 1; fi
if [[ ! -d "${REPO_ROOT}/data/Splint/${RUN_MOTION_FEATURE}" ]]; then echo "Missing motion features: ${REPO_ROOT}/data/Splint/${RUN_MOTION_FEATURE}. Run extract_splint_dinov3_videomaev2_features.sh first." >&2; exit 1; fi
if [[ ! -d "${CONTAINER}" ]]; then echo "Container not found: ${CONTAINER}" >&2; exit 1; fi

export HF_HOME="${CACHE_ROOT}"
export TRANSFORMERS_CACHE="${CACHE_ROOT}/transformers"
export HUGGINGFACE_HUB_CACHE="${CACHE_ROOT}/huggingface_hub"
export HF_DATASETS_CACHE="${CACHE_ROOT}/datasets"
export TORCH_HOME="${CACHE_ROOT}/torch"
export XDG_CACHE_HOME="${CACHE_ROOT}/xdg"
export PYTHONUNBUFFERED=1
export SINGULARITYENV_HF_HOME="${HF_HOME}"
export SINGULARITYENV_TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE}"
export SINGULARITYENV_HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE}"
export SINGULARITYENV_HF_DATASETS_CACHE="${HF_DATASETS_CACHE}"
export SINGULARITYENV_TORCH_HOME="${TORCH_HOME}"
export SINGULARITYENV_XDG_CACHE_HOME="${XDG_CACHE_HOME}"
export SINGULARITYENV_PYTHONUNBUFFERED=1
export APPTAINERENV_HF_HOME="${HF_HOME}"
export APPTAINERENV_TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE}"
export APPTAINERENV_HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE}"
export APPTAINERENV_HF_DATASETS_CACHE="${HF_DATASETS_CACHE}"
export APPTAINERENV_TORCH_HOME="${TORCH_HOME}"
export APPTAINERENV_XDG_CACHE_HOME="${XDG_CACHE_HOME}"
export APPTAINERENV_PYTHONUNBUFFERED=1

fmt_tag_float() {
  local v="$1"
  v="${v//./p}"
  v="${v//-/_m_}"
  echo "${v}"
}

cfg_float_literal() {
  local v="$1"
  if [[ "${v}" =~ ^-?[0-9]+$ ]]; then
    printf '%s.0' "${v}"
  else
    printf '%s' "${v}"
  fi
}

SINGULARITY_ARGS=(--nv --bind /orange:/orange)
TOTAL_RUNS=$(( ${#LR_VALUES[@]} * ${#LONG_SEC_VALUES[@]} * ${#WORK_SEC_VALUES[@]} * ${#CONTEXT_SEC_VALUES[@]} * ${#FUTURE_SEC_VALUES[@]} ))
RUN_INDEX=0

for RUN_LR in "${LR_VALUES[@]}"; do
  for RUN_LONG_SECONDS in "${LONG_SEC_VALUES[@]}"; do
    for RUN_WORK_SECONDS in "${WORK_SEC_VALUES[@]}"; do
      for RUN_CONTEXT_SECONDS in "${CONTEXT_SEC_VALUES[@]}"; do
        for RUN_FUTURE_SECONDS in "${FUTURE_SEC_VALUES[@]}"; do
          RUN_INDEX=$((RUN_INDEX + 1))
          RUN_CONTEXT_SECONDS_TAG="$(fmt_tag_float "${RUN_CONTEXT_SECONDS}")"
          BOUNDARY_START_WINDOW_SEC_CFG="$(cfg_float_literal "${BOUNDARY_START_WINDOW_SEC}")"
          BOUNDARY_START_WEIGHT_CFG="$(cfg_float_literal "${BOUNDARY_START_WEIGHT}")"
          BOUNDARY_TRANSITION_WEIGHT_CFG="$(cfg_float_literal "${BOUNDARY_TRANSITION_WEIGHT}")"
          RUN_FUTURE_SAMPLES=$(( RUN_FUTURE_SECONDS * RUN_FPS / RUN_FUTURE_SAMPLE_RATE ))
          RUN_FUT_MODULE_OVERRIDE="[[${RUN_FUTURE_SAMPLES}, 1, True],]"
          BOUNDARY_TAG_LOCAL=""
          if [[ "${BOUNDARY_LOSS_ENABLED:-}" == "True" || "${BOUNDARY_LOSS_ENABLED:-}" == "true" || "${BOUNDARY_LOSS_ENABLED:-}" == "1" ]]; then
            BOUNDARY_TAG_LOCAL="_blw-sw$(fmt_tag_float "${BOUNDARY_START_WINDOW_SEC}")-w$(fmt_tag_float "${BOUNDARY_START_WEIGHT}")-tw$(fmt_tag_float "${BOUNDARY_TRANSITION_WEIGHT}")"
          fi
          RUN_SESSION="enc-${RUN_ENCODER}_mod-${RUN_MODALITY}_lbl-${LABEL_MODE_TAG}_lr-${RUN_LR}_bs-${RUN_BATCH_SIZE}_seed-${RUN_SEED}_lt-${RUN_LONG_SECONDS}sx${RUN_LONG_SAMPLE_RATE}_st-${RUN_WORK_SECONDS}sx${RUN_WORK_SAMPLE_RATE}_np-${RUN_CONTEXT_SECONDS_TAG}sx${RUN_CONTEXT_SAMPLE_RATE}_ant-${RUN_ANTICIPATION_SECONDS}s_nf-${RUN_FUTURE_SECONDS}sx${RUN_FUTURE_SAMPLE_RATE}_fut-${RUN_FUTURE_SAMPLES}${BOUNDARY_TAG_LOCAL}${RUN_SESSION_SUFFIX}"

          CMD=(
            "${CONTAINER_PYTHON}" "${TRAIN_SCRIPT}"
            --config_file "${CONFIG_FILE_REL}"
            OUTPUT_DIR "${OUTPUT_DIR_OVERRIDE}"
            OUTPUT_USE_CONFIG_PATH "False"
            SESSION "${RUN_SESSION}"
            DATA.DATA_NAME "Splint"
            DATA.DATA_ROOT "data/Splint"
            DATA.DATA_INFO "data/data_info.json"
            INPUT.MODALITY "${RUN_MODALITY}"
            INPUT.VISUAL_FEATURE "${RUN_VISUAL_FEATURE}"
            INPUT.MOTION_FEATURE "${RUN_MOTION_FEATURE}"
            INPUT.OBJECT_FEATURE "${RUN_OBJECT_FEATURE}"
            INPUT.TARGET_PERFRAME "${TARGET_PERFRAME_DIR}"
            DATA.FPS "${RUN_FPS}"
            DATA_LOADER.BATCH_SIZE "${RUN_BATCH_SIZE}"
            SOLVER.BASE_LR "${RUN_LR}"
            SEED "${RUN_SEED}"
            MODEL.MULTI_LABEL "False"
            MODEL.CRITERIONS "[['MCE', {}]]"
            MODEL.LSTR.LONG_MEMORY_SECONDS "${RUN_LONG_SECONDS}"
            MODEL.LSTR.LONG_MEMORY_SAMPLE_RATE "${RUN_LONG_SAMPLE_RATE}"
            MODEL.LSTR.WORK_MEMORY_SECONDS "${RUN_WORK_SECONDS}"
            MODEL.LSTR.WORK_MEMORY_SAMPLE_RATE "${RUN_WORK_SAMPLE_RATE}"
            MODEL.LSTR.CONTEXT_SECONDS "${RUN_CONTEXT_SECONDS}"
            MODEL.LSTR.CONTEXT_MEMORY_SAMPLE_RATE "${RUN_CONTEXT_SAMPLE_RATE}"
            MODEL.LSTR.ANTICIPATION_SECONDS "${RUN_ANTICIPATION_SECONDS}"
            MODEL.LSTR.FUTURE_SECONDS "${RUN_FUTURE_SECONDS}"
            MODEL.LSTR.FUTURE_SAMPLE_RATE "${RUN_FUTURE_SAMPLE_RATE}"
            MODEL.LSTR.FUT_MODULE "${RUN_FUT_MODULE_OVERRIDE}"
            SOLVER.SAVE_BEST_ONLY "${RUN_SAVE_BEST_ONLY}"
            SOLVER.SAVE_START_EPOCH "${RUN_SAVE_START_EPOCH}"
            SOLVER.BEST_METRIC "${RUN_BEST_METRIC}"
            SOLVER.BEST_MODE "${RUN_BEST_MODE}"
            SOLVER.BEST_START_EPOCH "${RUN_BEST_START_EPOCH}"
            SOLVER.BEST_FILENAME "${RUN_BEST_FILENAME}"
          )

          if [[ -n "${BOUNDARY_LOSS_ENABLED}" ]]; then
            CMD+=(
              SOLVER.BOUNDARY_LOSS.ENABLED "${BOUNDARY_LOSS_ENABLED}"
              SOLVER.BOUNDARY_LOSS.START_WINDOW_SEC "${BOUNDARY_START_WINDOW_SEC_CFG}"
              SOLVER.BOUNDARY_LOSS.START_WEIGHT "${BOUNDARY_START_WEIGHT_CFG}"
              SOLVER.BOUNDARY_LOSS.TRANSITION_WEIGHT "${BOUNDARY_TRANSITION_WEIGHT_CFG}"
              SOLVER.BOUNDARY_LOSS.APPLY_TO_FUTURE "${BOUNDARY_APPLY_TO_FUTURE}"
            )
          fi

          echo "===== Sweep run ${RUN_INDEX}/${TOTAL_RUNS} ====="
          echo "Session: ${RUN_SESSION}"
          echo "Boundary loss: enabled=${BOUNDARY_LOSS_ENABLED:-<from-config>} start_window=${BOUNDARY_START_WINDOW_SEC_CFG} start_weight=${BOUNDARY_START_WEIGHT_CFG} transition_weight=${BOUNDARY_TRANSITION_WEIGHT_CFG} apply_to_future=${BOUNDARY_APPLY_TO_FUTURE}"
          echo "Running:"
          printf ' %q' "${CMD[@]}"
          echo

          singularity exec "${SINGULARITY_ARGS[@]}" "${CONTAINER}" "${CMD[@]}"
        done
      done
    done
  done
done
