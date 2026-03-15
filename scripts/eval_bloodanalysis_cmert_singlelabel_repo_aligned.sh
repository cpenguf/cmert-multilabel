#!/bin/bash
#SBATCH --job-name=cmert_ba_sl_repo_eval
#SBATCH --mail-type=NONE
#SBATCH --mail-user=c.peng@ufl.edu
#SBATCH --output=/orange/yonghui.wu/chengpeng/red/PARADIAM/CMeRT/logs/cmert_bloodanalysis_singlelabel_repo_eval_%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128gb
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --partition=hpg-b200

set -euo pipefail

pwd; hostname; date

# -------- User-configurable block --------
REPO_ROOT="/orange/yonghui.wu/chengpeng/red/PARADIAM/CMeRT"
PROJECT_ROOT="/orange/yonghui.wu/chengpeng/red/PARADIAM"
CONTAINER="${CONTAINER:-${PROJECT_ROOT}/demo/vllm-084}"
CONTAINER_PYTHON="/usr/bin/python3.12"
EVAL_SCRIPT="${REPO_ROOT}/scripts/eval_cmert_with_repo_aligned_metrics.py"
CFG_FROM_LOG_SCRIPT="${REPO_ROOT}/scripts/extract_cmert_cfg_from_log.py"
LOCAL_PYTHON="${LOCAL_PYTHON:-python3}"

MULTITAGS_COLLAB_SRC="${MULTITAGS_COLLAB_SRC:-${PROJECT_ROOT}/multitags-collab/src}"
INFERENCE_CONFIG_NAME="${INFERENCE_CONFIG_NAME:-ba_inference_v1.yaml}"
TASK_MODEL_ID="${TASK_MODEL_ID:-}"
ACTION_LLM_BASE_URL="${ACTION_LLM_BASE_URL:-http://127.0.0.1:8000}"

CONFIG_FILE="${CONFIG_FILE:-${REPO_ROOT}/configs/BloodAnalysis/cmert_dinov3_videomaev2_bloodanalysis_singlelabel_1x.yaml}"
CHECKPOINT="${CHECKPOINT:-${REPO_ROOT}/checkpoints/BloodAnalysis/enc-dinov3_vmaev2h_mod-twostream_lbl-singlelabel_lr-1e-4_bs-16_seed-0_lt-8sx1_st-4sx1_np-1p0sx1_ant-1s_nf-4sx1_fut-16_bal-rc/best.pth}"
if [[ -n "${CHECKPOINT}" ]]; then
  CHECKPOINT_LOG="${CHECKPOINT_LOG:-$(dirname "${CHECKPOINT}")/log.txt}"
else
  CHECKPOINT_LOG="${CHECKPOINT_LOG:-}"
fi
AUTO_CFG_FROM_CHECKPOINT_LOG="${AUTO_CFG_FROM_CHECKPOINT_LOG:-1}"
AUTO_OVERRIDE_BATCH_AND_WORKERS="${AUTO_OVERRIDE_BATCH_AND_WORKERS:-1}"
AUTO_OVERRIDE_INPUT_FEATURES="${AUTO_OVERRIDE_INPUT_FEATURES:-1}"
AUTO_OVERRIDE_TEMPORAL="${AUTO_OVERRIDE_TEMPORAL:-1}"

DATASET_ROOT="/orange/yonghui.wu/chengpeng/red/PARADIAM/data/Blood-Analysis-Dataset-v0-1_2026-02-06/blood-analysis-dataset"
ANNOTATION_FILES="${DATASET_ROOT}/analysis-001--2026-01-06/annotations/annotations.json,${DATASET_ROOT}/analysis-002--2026-01-14/annotations/annotations.json,${DATASET_ROOT}/analysis-003--2026-02-04/annotations/annotations.json,${DATASET_ROOT}/analysis-004--2026-02-12/annotations/annotations.json,${DATASET_ROOT}/analysis-005--2026-02-24/annotations/annotations.json"
VIDEO_URL_MAPS="${DATASET_ROOT}/analysis-001--2026-01-06/annotations/video_url_to_path.json,${DATASET_ROOT}/analysis-002--2026-01-14/annotations/video_url_to_path.json,${DATASET_ROOT}/analysis-003--2026-02-04/annotations/video_url_to_path.json,${DATASET_ROOT}/analysis-004--2026-02-12/annotations/video_url_to_path.json,${DATASET_ROOT}/analysis-005--2026-02-24/annotations/video_url_to_path.json"
SESSION_INDEX_CSV="${REPO_ROOT}/data/BloodAnalysis/session_index.csv"
VIDEO_ROOT="${DATASET_ROOT}"
VIDEO_LIST="${VIDEO_LIST:-}"

SPLIT_PHASE="test"   # test | train
BATCH_SIZE="16"
NUM_WORKERS="4"
MAX_SESSIONS="0"     # 0 means evaluate all sessions in split
# Single-label CMeRT uses argmax; threshold is ignored in that mode.
SCORE_THRESHOLD="${SCORE_THRESHOLD:-0.5}"
MIN_RESTART_MARGIN="${MIN_RESTART_MARGIN:-1.0}"
ONLY_REQUIRED="${ONLY_REQUIRED:-true}"
TIME_THRESHOLDS="${TIME_THRESHOLDS:-1.0,3.0,5.0}"
ANNOTATION_ASSUMED_FPS="${ANNOTATION_ASSUMED_FPS:-30.0}"
INCLUDE_BACKGROUND="${INCLUDE_BACKGROUND:-0}"
ENABLE_DIRECT_FALLBACK_ON_SRUN_FAIL="${ENABLE_DIRECT_FALLBACK_ON_SRUN_FAIL:-0}"

RUN_TAG="${RUN_TAG:-$(basename "$(dirname "${CHECKPOINT:-ckpt}")")_repo_aligned_eval}"
OUTPUT_BASE_DIR="${OUTPUT_BASE_DIR:-${REPO_ROOT}/outputs/cmert_bloodanalysis_singlelabel_repo_eval}"
OUTPUT_DIR="${OUTPUT_BASE_DIR}/${RUN_TAG}"

# Cache root for all major caches during container execution.
CACHE_ROOT="${REPO_ROOT}/cache"
# ----------------------------------------

mkdir -p "${REPO_ROOT}/logs" "${CACHE_ROOT}" "${OUTPUT_DIR}"
cd "${REPO_ROOT}"

if [[ ! -f "${EVAL_SCRIPT}" ]]; then
  echo "Evaluation script not found: ${EVAL_SCRIPT}" >&2
  exit 1
fi
if [[ ! -f "${CFG_FROM_LOG_SCRIPT}" ]]; then
  echo "Cfg-from-log helper not found: ${CFG_FROM_LOG_SCRIPT}" >&2
  exit 1
fi
if [[ ! -f "${CONFIG_FILE}" ]]; then
  echo "Config not found: ${CONFIG_FILE}" >&2
  exit 1
fi
if [[ -z "${CHECKPOINT}" ]]; then
  echo "CHECKPOINT is empty. Set CHECKPOINT to a trained single-label .pth file." >&2
  exit 1
fi
if [[ ! -f "${CHECKPOINT}" ]]; then
  echo "Checkpoint not found: ${CHECKPOINT}" >&2
  exit 1
fi
if [[ ! -f "${SESSION_INDEX_CSV}" ]]; then
  echo "Session index not found: ${SESSION_INDEX_CSV}" >&2
  exit 1
fi
if [[ ! -d "${CONTAINER}" ]]; then
  echo "Container not found: ${CONTAINER}" >&2
  exit 1
fi
if [[ ! -d "${VIDEO_ROOT}" ]]; then
  echo "Video root not found: ${VIDEO_ROOT}" >&2
  exit 1
fi
if [[ ! -d "${MULTITAGS_COLLAB_SRC}" ]]; then
  echo "multitags-collab src not found: ${MULTITAGS_COLLAB_SRC}" >&2
  exit 1
fi
if ! command -v "${LOCAL_PYTHON}" >/dev/null 2>&1; then
  echo "Local python not found: ${LOCAL_PYTHON} (set LOCAL_PYTHON to a valid host python)" >&2
  exit 1
fi

IFS=',' read -ra ANN_LIST <<< "${ANNOTATION_FILES}"
for ann_path in "${ANN_LIST[@]}"; do
  ann_trim="$(echo "${ann_path}" | xargs)"
  if [[ -z "${ann_trim}" || ! -f "${ann_trim}" ]]; then
    echo "Annotation file missing: ${ann_trim}" >&2
    exit 1
  fi
done

IFS=',' read -ra MAP_LIST <<< "${VIDEO_URL_MAPS}"
for map_path in "${MAP_LIST[@]}"; do
  map_trim="$(echo "${map_path}" | xargs)"
  if [[ -z "${map_trim}" || ! -f "${map_trim}" ]]; then
    echo "Video URL map missing: ${map_trim}" >&2
    exit 1
  fi
done

if [[ -n "${VIDEO_LIST}" && ! -f "${VIDEO_LIST}" ]]; then
  echo "VIDEO_LIST file not found: ${VIDEO_LIST}" >&2
  exit 1
fi

# Cache settings: force all major caches into CMeRT/cache
export HF_HOME="${CACHE_ROOT}"
export TRANSFORMERS_CACHE="${CACHE_ROOT}/transformers"
export HUGGINGFACE_HUB_CACHE="${CACHE_ROOT}/huggingface_hub"
export HF_DATASETS_CACHE="${CACHE_ROOT}/datasets"
export TORCH_HOME="${CACHE_ROOT}/torch"
export XDG_CACHE_HOME="${CACHE_ROOT}/xdg"
export PYTHONUNBUFFERED=1

mkdir -p "${TRANSFORMERS_CACHE}" "${HUGGINGFACE_HUB_CACHE}" "${HF_DATASETS_CACHE}" "${TORCH_HOME}" "${XDG_CACHE_HOME}"

export SINGULARITYENV_HF_HOME="${HF_HOME}"
export SINGULARITYENV_TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE}"
export SINGULARITYENV_HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE}"
export SINGULARITYENV_HF_DATASETS_CACHE="${HF_DATASETS_CACHE}"
export SINGULARITYENV_TORCH_HOME="${TORCH_HOME}"
export SINGULARITYENV_XDG_CACHE_HOME="${XDG_CACHE_HOME}"
export SINGULARITYENV_PYTHONUNBUFFERED=1
export SINGULARITYENV_ACTION_LLM_SERVICE_URL="${ACTION_LLM_BASE_URL}"

# Avoid site-default CPU binding conflicts when launching a step via srun.
export SLURM_CPU_BIND=none

declare -A CKPT_CFG=()
CFG_OPTS_FROM_LOG=()
if [[ "${AUTO_CFG_FROM_CHECKPOINT_LOG}" == "1" ]]; then
  if [[ -n "${CHECKPOINT_LOG}" && -f "${CHECKPOINT_LOG}" ]]; then
    while IFS='=' read -r key value; do
      [[ -z "${key}" ]] && continue
      CKPT_CFG["${key}"]="${value}"
    done < <("${LOCAL_PYTHON}" "${CFG_FROM_LOG_SCRIPT}" --log-file "${CHECKPOINT_LOG}")

    if [[ "${AUTO_OVERRIDE_BATCH_AND_WORKERS}" == "1" ]]; then
      [[ -n "${CKPT_CFG[RUN_BATCH_SIZE]:-}" ]] && BATCH_SIZE="${CKPT_CFG[RUN_BATCH_SIZE]}"
      [[ -n "${CKPT_CFG[RUN_NUM_WORKERS]:-}" ]] && NUM_WORKERS="${CKPT_CFG[RUN_NUM_WORKERS]}"
    fi

    if [[ "${AUTO_OVERRIDE_INPUT_FEATURES}" == "1" ]]; then
      [[ -n "${CKPT_CFG[RUN_MODALITY]:-}" ]] && CFG_OPTS_FROM_LOG+=(INPUT.MODALITY "${CKPT_CFG[RUN_MODALITY]}")
      [[ -n "${CKPT_CFG[RUN_VISUAL_FEATURE]:-}" ]] && CFG_OPTS_FROM_LOG+=(INPUT.VISUAL_FEATURE "${CKPT_CFG[RUN_VISUAL_FEATURE]}")
      [[ -n "${CKPT_CFG[RUN_MOTION_FEATURE]:-}" ]] && CFG_OPTS_FROM_LOG+=(INPUT.MOTION_FEATURE "${CKPT_CFG[RUN_MOTION_FEATURE]}")
      [[ -n "${CKPT_CFG[RUN_OBJECT_FEATURE]:-}" ]] && CFG_OPTS_FROM_LOG+=(INPUT.OBJECT_FEATURE "${CKPT_CFG[RUN_OBJECT_FEATURE]}")
    fi

    if [[ "${AUTO_OVERRIDE_TEMPORAL}" == "1" ]]; then
      [[ -n "${CKPT_CFG[RUN_LONG_SECONDS]:-}" ]] && CFG_OPTS_FROM_LOG+=(MODEL.LSTR.LONG_MEMORY_SECONDS "${CKPT_CFG[RUN_LONG_SECONDS]}")
      [[ -n "${CKPT_CFG[RUN_LONG_SAMPLE_RATE]:-}" ]] && CFG_OPTS_FROM_LOG+=(MODEL.LSTR.LONG_MEMORY_SAMPLE_RATE "${CKPT_CFG[RUN_LONG_SAMPLE_RATE]}")
      [[ -n "${CKPT_CFG[RUN_WORK_SECONDS]:-}" ]] && CFG_OPTS_FROM_LOG+=(MODEL.LSTR.WORK_MEMORY_SECONDS "${CKPT_CFG[RUN_WORK_SECONDS]}")
      [[ -n "${CKPT_CFG[RUN_WORK_SAMPLE_RATE]:-}" ]] && CFG_OPTS_FROM_LOG+=(MODEL.LSTR.WORK_MEMORY_SAMPLE_RATE "${CKPT_CFG[RUN_WORK_SAMPLE_RATE]}")
      [[ -n "${CKPT_CFG[RUN_CONTEXT_SECONDS]:-}" ]] && CFG_OPTS_FROM_LOG+=(MODEL.LSTR.CONTEXT_SECONDS "${CKPT_CFG[RUN_CONTEXT_SECONDS]}")
      [[ -n "${CKPT_CFG[RUN_CONTEXT_SAMPLE_RATE]:-}" ]] && CFG_OPTS_FROM_LOG+=(MODEL.LSTR.CONTEXT_MEMORY_SAMPLE_RATE "${CKPT_CFG[RUN_CONTEXT_SAMPLE_RATE]}")
      [[ -n "${CKPT_CFG[RUN_ANTICIPATION_SECONDS]:-}" ]] && CFG_OPTS_FROM_LOG+=(MODEL.LSTR.ANTICIPATION_SECONDS "${CKPT_CFG[RUN_ANTICIPATION_SECONDS]}")
      [[ -n "${CKPT_CFG[RUN_FUTURE_SECONDS]:-}" ]] && CFG_OPTS_FROM_LOG+=(MODEL.LSTR.FUTURE_SECONDS "${CKPT_CFG[RUN_FUTURE_SECONDS]}")
      [[ -n "${CKPT_CFG[RUN_FUTURE_SAMPLE_RATE]:-}" ]] && CFG_OPTS_FROM_LOG+=(MODEL.LSTR.FUTURE_SAMPLE_RATE "${CKPT_CFG[RUN_FUTURE_SAMPLE_RATE]}")

      RUN_FPS_FROM_LOG="${CKPT_CFG[RUN_FPS]:-}"
      RUN_FUTURE_SECONDS_FROM_LOG="${CKPT_CFG[RUN_FUTURE_SECONDS]:-}"
      RUN_FUTURE_SAMPLE_RATE_FROM_LOG="${CKPT_CFG[RUN_FUTURE_SAMPLE_RATE]:-}"
      if [[ "${RUN_FPS_FROM_LOG}" =~ ^[0-9]+$ && "${RUN_FUTURE_SECONDS_FROM_LOG}" =~ ^[0-9]+$ && "${RUN_FUTURE_SAMPLE_RATE_FROM_LOG}" =~ ^[0-9]+$ ]]; then
        RUN_FUTURE_SAMPLES_FROM_LOG=$(( RUN_FUTURE_SECONDS_FROM_LOG * RUN_FPS_FROM_LOG / RUN_FUTURE_SAMPLE_RATE_FROM_LOG ))
        CFG_OPTS_FROM_LOG+=(MODEL.LSTR.FUT_MODULE "[[${RUN_FUTURE_SAMPLES_FROM_LOG}, 1, True],]")
      elif [[ -n "${CKPT_CFG[RUN_FUT_MODULE]:-}" ]]; then
        CFG_OPTS_FROM_LOG+=(MODEL.LSTR.FUT_MODULE "${CKPT_CFG[RUN_FUT_MODULE]}")
      fi
    fi
  else
    echo "Checkpoint log not found, skipping auto cfg extraction: ${CHECKPOINT_LOG}"
  fi
fi

echo "Host: $(hostname)"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
echo "Repo: ${REPO_ROOT}"
echo "Config: ${CONFIG_FILE}"
echo "Checkpoint: ${CHECKPOINT}"
echo "Checkpoint log: ${CHECKPOINT_LOG} (auto=${AUTO_CFG_FROM_CHECKPOINT_LOG})"
echo "Auto overrides: batch/workers=${AUTO_OVERRIDE_BATCH_AND_WORKERS}, input=${AUTO_OVERRIDE_INPUT_FEATURES}, temporal=${AUTO_OVERRIDE_TEMPORAL}"
echo "Inference config: ${INFERENCE_CONFIG_NAME} (task_model_id=${TASK_MODEL_ID:-<from-config>})"
echo "Output dir: ${OUTPUT_DIR}"
echo "Score threshold: ${SCORE_THRESHOLD} (single-label uses argmax)"
echo "Only required: ${ONLY_REQUIRED}"
echo "Time thresholds: ${TIME_THRESHOLDS}"
echo "Fallback behavior: ENABLE_DIRECT_FALLBACK_ON_SRUN_FAIL=${ENABLE_DIRECT_FALLBACK_ON_SRUN_FAIL}"
if [[ -n "${VIDEO_LIST}" ]]; then
  echo "Video list: ${VIDEO_LIST}"
fi
if ((${#CFG_OPTS_FROM_LOG[@]} > 0)); then
  echo "Cfg opts from checkpoint log:"
  printf ' %q' "${CFG_OPTS_FROM_LOG[@]}"
  echo
fi
echo "################# GPU Status #################"
nvidia-smi || true
echo "#############################################"

CMD=(
  "${CONTAINER_PYTHON}" "${EVAL_SCRIPT}"
  --config-file "${CONFIG_FILE}"
  --checkpoint "${CHECKPOINT}"
  --phase "${SPLIT_PHASE}"
  --batch-size "${BATCH_SIZE}"
  --num-workers "${NUM_WORKERS}"
  --max-sessions "${MAX_SESSIONS}"
  --score-threshold "${SCORE_THRESHOLD}"
  --multitags-collab-src "${MULTITAGS_COLLAB_SRC}"
  --inference-config-name "${INFERENCE_CONFIG_NAME}"
  --action-llm-base-url "${ACTION_LLM_BASE_URL}"
  --annotation-file "${ANNOTATION_FILES}"
  --video-url-map "${VIDEO_URL_MAPS}"
  --session-index-csv "${SESSION_INDEX_CSV}"
  --video-root "${VIDEO_ROOT}"
  --annotation-assumed-fps "${ANNOTATION_ASSUMED_FPS}"
  --time-thresholds "${TIME_THRESHOLDS}"
  --min-restart-margin "${MIN_RESTART_MARGIN}"
  --output-dir "${OUTPUT_DIR}"
)

if [[ -n "${TASK_MODEL_ID}" ]]; then
  CMD+=(--task-model-id "${TASK_MODEL_ID}")
fi
if [[ -n "${VIDEO_LIST}" ]]; then
  CMD+=(--video-list "${VIDEO_LIST}")
fi
if [[ "${INCLUDE_BACKGROUND}" == "1" ]]; then
  CMD+=(--include-background)
fi
if [[ "${ONLY_REQUIRED,,}" == "true" || "${ONLY_REQUIRED}" == "1" ]]; then
  CMD+=(--only-required)
else
  CMD+=(--no-only-required)
fi
if ((${#CFG_OPTS_FROM_LOG[@]} > 0)); then
  CMD+=(--cfg-opts "${CFG_OPTS_FROM_LOG[@]}")
fi

echo "Running:"
printf ' %q' "${CMD[@]}"
echo

SRUN_ARGS=(--cpu-bind=none)
SINGULARITY_ARGS=(--nv --bind /orange:/orange)
if ! srun "${SRUN_ARGS[@]}" singularity exec "${SINGULARITY_ARGS[@]}" "${CONTAINER}" "${CMD[@]}"; then
  if [[ "${ENABLE_DIRECT_FALLBACK_ON_SRUN_FAIL}" == "1" ]]; then
    echo "srun launch failed; retrying with direct singularity exec inside current allocation."
    singularity exec "${SINGULARITY_ARGS[@]}" "${CONTAINER}" "${CMD[@]}"
  else
    echo "srun command failed; stopping eval (set ENABLE_DIRECT_FALLBACK_ON_SRUN_FAIL=1 to enable fallback)."
    exit 1
  fi
fi
