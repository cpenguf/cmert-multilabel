#!/bin/bash
# Local launcher for Splint CMeRT single-label repo-aligned evaluation
# using precomputed DINOv3 + VideoMAEv2 features.
#
# This script does not submit a Slurm job. Run it inside an interactive GPU
# allocation or another environment where `singularity --nv` can access a GPU.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "${REPO_ROOT}/.." && pwd)}"
CONTAINER="${CONTAINER:-${PROJECT_ROOT}/demo/vllm-084}"
CONTAINER_PYTHON="/usr/bin/python3.12"
LOCAL_PYTHON="${LOCAL_PYTHON:-python3}"
EVAL_SCRIPT="${REPO_ROOT}/scripts/eval_cmert_with_repo_aligned_metrics.py"
CFG_FROM_LOG_SCRIPT="${REPO_ROOT}/scripts/extract_cmert_cfg_from_log.py"

CKPT_DIR="${REPO_ROOT}/checkpoints/Splint/enc-dinov3_vmaev2h_mod-twostream_lbl-singlelabel_lr-1e-4_bs-16_seed-0_lt-32sx1_st-8sx1_np-8p0sx1_ant-1s_nf-8sx1_fut-32_bal-none_c04c05"
CONFIG_FILE="${CONFIG_FILE:-${REPO_ROOT}/configs/Splint/cmert_dinov3_videomaev2_splint_singlelabel_1x.yaml}"
CHECKPOINT="${CHECKPOINT:-${CKPT_DIR}/best.pth}"
if [[ -n "${CHECKPOINT}" ]]; then
  CHECKPOINT_LOG="${CHECKPOINT_LOG:-$(dirname "${CHECKPOINT}")/log.txt}"
else
  CHECKPOINT_LOG="${CHECKPOINT_LOG:-}"
fi
AUTO_CFG_FROM_CHECKPOINT_LOG="${AUTO_CFG_FROM_CHECKPOINT_LOG:-1}"
AUTO_OVERRIDE_BATCH_AND_WORKERS="${AUTO_OVERRIDE_BATCH_AND_WORKERS:-1}"
AUTO_OVERRIDE_INPUT_FEATURES="${AUTO_OVERRIDE_INPUT_FEATURES:-1}"
AUTO_OVERRIDE_DATASET="${AUTO_OVERRIDE_DATASET:-1}"
AUTO_OVERRIDE_TEMPORAL="${AUTO_OVERRIDE_TEMPORAL:-1}"
REQUIRE_CHECKPOINT_LOG="${REQUIRE_CHECKPOINT_LOG:-1}"

MULTITAGS_COLLAB_SRC="${MULTITAGS_COLLAB_SRC:-${PROJECT_ROOT}/multitags-collab/src}"
INFERENCE_CONFIG_NAME="${INFERENCE_CONFIG_NAME:-inference_v1.yaml}"
TASK_MODEL_ID="${TASK_MODEL_ID:-${REPO_ROOT}/data/Splint/splint_model_v0.1.json}"
ACTION_LLM_BASE_URL="${ACTION_LLM_BASE_URL:-http://127.0.0.1:8000}"

DATA_ROOT="${DATA_ROOT:-${PROJECT_ROOT}/data}"
SPLINT_COLLECT04_ROOT="${SPLINT_COLLECT04_ROOT:-${DATA_ROOT}/Splint-mayo-collect-04}"
SPLINT_COLLECT05_ROOT="${SPLINT_COLLECT05_ROOT:-${DATA_ROOT}/Splint-mayo-collect-05}"
ANNOTATION_FILES="${ANNOTATION_FILES:-${ANNOTATION_FILE:-${SPLINT_COLLECT04_ROOT}/annotations/annotations.json,${SPLINT_COLLECT05_ROOT}/annotations/annotations.json}}"
SOURCE_VIDEO_URL_MAPS="${SOURCE_VIDEO_URL_MAPS:-${SOURCE_VIDEO_URL_MAP:-${SPLINT_COLLECT04_ROOT}/annotations/video_url_to_path.json,${SPLINT_COLLECT05_ROOT}/annotations/video_url_to_path.json}}"
NORMALIZED_VIDEO_URL_MAPS="${NORMALIZED_VIDEO_URL_MAPS:-${NORMALIZED_VIDEO_URL_MAP:-${REPO_ROOT}/data/Splint/video_url_to_path.mayo-collect-04.cmert_eval.json,${REPO_ROOT}/data/Splint/video_url_to_path.mayo-collect-05.cmert_eval.json}}"
SESSION_INDEX_CSV="${SESSION_INDEX_CSV:-${REPO_ROOT}/data/Splint/session_index.csv}"
VIDEO_ROOT="${VIDEO_ROOT:-${DATA_ROOT}}"
VIDEO_LIST="${VIDEO_LIST:-}"

SPLIT_PHASE="${SPLIT_PHASE:-test}"
BATCH_SIZE="${BATCH_SIZE:-16}"
NUM_WORKERS="${NUM_WORKERS:-4}"
MAX_SESSIONS="${MAX_SESSIONS:-0}"
# Single-label CMeRT uses argmax; this threshold is ignored by prediction selection.
SCORE_THRESHOLD="${SCORE_THRESHOLD:-0.5}"
MIN_RESTART_MARGIN="${MIN_RESTART_MARGIN:-0}"
SINGLE_LABEL_SMOOTHING_WINDOW="${SINGLE_LABEL_SMOOTHING_WINDOW:-1}"
SINGLE_LABEL_SWITCH_MARGIN="${SINGLE_LABEL_SWITCH_MARGIN:-0}"
MIN_SEGMENT_DURATION="${MIN_SEGMENT_DURATION:-0}"
MERGE_GAP="${MERGE_GAP:-0}"
ENFORCE_LABEL_ORDER="${ENFORCE_LABEL_ORDER:-0}"
ORDER_BACKTRACK_TOLERANCE="${ORDER_BACKTRACK_TOLERANCE:-0}"
ONLY_REQUIRED="${ONLY_REQUIRED:-false}"
TIME_THRESHOLDS="${TIME_THRESHOLDS:-1.0,3.0,5.0}"
ANNOTATION_ASSUMED_FPS="${ANNOTATION_ASSUMED_FPS:-30.0}"
INCLUDE_BACKGROUND="${INCLUDE_BACKGROUND:-0}"

tag_num() {
  printf '%s' "$1" | sed 's/\./p/g; s/-/m/g'
}

POSTPROCESS_TAG="pp-none"
if [[ "${MIN_RESTART_MARGIN}" != "0" || "${SINGLE_LABEL_SMOOTHING_WINDOW}" != "1" || "${SINGLE_LABEL_SWITCH_MARGIN}" != "0" || "${MIN_SEGMENT_DURATION}" != "0" || "${MERGE_GAP}" != "0" ]]; then
  POSTPROCESS_TAG="pp-r$(tag_num "${MIN_RESTART_MARGIN}")_sm${SINGLE_LABEL_SMOOTHING_WINDOW}_sw$(tag_num "${SINGLE_LABEL_SWITCH_MARGIN}")_md$(tag_num "${MIN_SEGMENT_DURATION}")_gap$(tag_num "${MERGE_GAP}")"
fi
if [[ "${ENFORCE_LABEL_ORDER,,}" == "true" || "${ENFORCE_LABEL_ORDER}" == "1" ]]; then
  POSTPROCESS_TAG="${POSTPROCESS_TAG}_ord${ORDER_BACKTRACK_TOLERANCE}"
fi
RUN_TAG="${RUN_TAG:-$(basename "$(dirname "${CHECKPOINT}")")_${POSTPROCESS_TAG}_repo_aligned_eval}"
OUTPUT_BASE_DIR="${OUTPUT_BASE_DIR:-${REPO_ROOT}/outputs/cmert_splint_singlelabel_repo_eval}"
OUTPUT_DIR="${OUTPUT_BASE_DIR}/${RUN_TAG}"
LOG_DIR="${REPO_ROOT}/logs"
LOG_FILE="${LOG_FILE:-${LOG_DIR}/cmert_splint_singlelabel_repo_eval_local_$(date +%Y%m%d_%H%M%S).log}"
CACHE_ROOT="${REPO_ROOT}/cache"

mkdir -p "${LOG_DIR}" "${CACHE_ROOT}" "${OUTPUT_DIR}"
exec > >(tee -a "${LOG_FILE}") 2>&1

cd "${REPO_ROOT}"

for required_path in \
  "${EVAL_SCRIPT}" \
  "${CFG_FROM_LOG_SCRIPT}" \
  "${CONFIG_FILE}" \
  "${CHECKPOINT}" \
  "${TASK_MODEL_ID}" \
  "${SESSION_INDEX_CSV}"; do
  if [[ ! -f "${required_path}" ]]; then
    echo "Required file not found: ${required_path}" >&2
    exit 1
  fi
done

IFS=',' read -r -a ANNOTATION_FILE_LIST <<< "${ANNOTATION_FILES}"
for annotation_file in "${ANNOTATION_FILE_LIST[@]}"; do
  annotation_file="${annotation_file//[[:space:]]/}"
  if [[ -z "${annotation_file}" ]]; then
    continue
  fi
  if [[ ! -f "${annotation_file}" ]]; then
    echo "Required annotation file not found: ${annotation_file}" >&2
    exit 1
  fi
done

IFS=',' read -r -a SOURCE_VIDEO_URL_MAP_LIST <<< "${SOURCE_VIDEO_URL_MAPS}"
for video_url_map in "${SOURCE_VIDEO_URL_MAP_LIST[@]}"; do
  video_url_map="${video_url_map//[[:space:]]/}"
  if [[ -z "${video_url_map}" ]]; then
    continue
  fi
  if [[ ! -f "${video_url_map}" ]]; then
    echo "Required video URL map not found: ${video_url_map}" >&2
    exit 1
  fi
done

if [[ ! -d "${CONTAINER}" ]]; then
  echo "Container not found: ${CONTAINER}" >&2
  exit 1
fi
if [[ ! -d "${MULTITAGS_COLLAB_SRC}" ]]; then
  echo "multitags-collab src not found: ${MULTITAGS_COLLAB_SRC}" >&2
  exit 1
fi
if [[ ! -d "${VIDEO_ROOT}" ]]; then
  echo "Video root not found: ${VIDEO_ROOT}" >&2
  exit 1
fi
if [[ -n "${VIDEO_LIST}" && ! -f "${VIDEO_LIST}" ]]; then
  echo "VIDEO_LIST file not found: ${VIDEO_LIST}" >&2
  exit 1
fi
if ! command -v "${LOCAL_PYTHON}" >/dev/null 2>&1; then
  echo "Local python not found: ${LOCAL_PYTHON}" >&2
  exit 1
fi

# The original Splint video_url_to_path maps include leading mayo-collect-04/
# or mayo-collect-05/ components, while CMeRT session_index now contains both
# data/Splint-mayo-collect-04 and data/Splint-mayo-collect-05 absolute paths.
# Normalize each map to paths relative to DATA_ROOT so multitags receives
# relative video_path values for both collects.
"${LOCAL_PYTHON}" - <<'PY' "${SOURCE_VIDEO_URL_MAPS}" "${NORMALIZED_VIDEO_URL_MAPS}"
import json
import sys
from pathlib import Path

source_paths = [Path(p.strip()) for p in sys.argv[1].split(",") if p.strip()]
dest_paths = [Path(p.strip()) for p in sys.argv[2].split(",") if p.strip()]
if len(source_paths) != len(dest_paths):
    raise SystemExit(
        f"SOURCE_VIDEO_URL_MAPS and NORMALIZED_VIDEO_URL_MAPS must have the same length: "
        f"{len(source_paths)} != {len(dest_paths)}"
    )

collect_to_dataset = {
    "mayo-collect-04": "Splint-mayo-collect-04",
    "mayo-collect-05": "Splint-mayo-collect-05",
}

for source, dest in zip(source_paths, dest_paths):
    raw = json.loads(source.read_text())
    dataset_dir = source.parents[1].name
    normalized = {}
    for key, value in raw.items():
        rel = str(value).replace("\\", "/").lstrip("/")
        first, sep, rest = rel.partition("/")
        if first in collect_to_dataset:
            rel = collect_to_dataset[first] + (sep + rest if sep else "")
        elif rel.startswith("videos/"):
            rel = f"{dataset_dir}/{rel}"
        elif rel.startswith(f"{dataset_dir}/"):
            pass
        normalized[key] = rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(normalized, indent=2) + "\n")
    print(f"Wrote normalized video URL map: {dest} ({len(normalized)} entries)")
PY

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
export SINGULARITYENV_ACTION_LLM_SERVICE_URL="${ACTION_LLM_BASE_URL}"

mkdir -p "${TRANSFORMERS_CACHE}" "${HUGGINGFACE_HUB_CACHE}" "${HF_DATASETS_CACHE}" "${TORCH_HOME}" "${XDG_CACHE_HOME}"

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

    if [[ "${AUTO_OVERRIDE_DATASET}" == "1" ]]; then
      [[ -n "${CKPT_CFG[RUN_DATA_NAME]:-}" ]] && CFG_OPTS_FROM_LOG+=(DATA.DATA_NAME "${CKPT_CFG[RUN_DATA_NAME]}")
      [[ -n "${CKPT_CFG[RUN_DATA_INFO]:-}" ]] && CFG_OPTS_FROM_LOG+=(DATA.DATA_INFO "${CKPT_CFG[RUN_DATA_INFO]}")
      [[ -n "${CKPT_CFG[RUN_TARGET_PERFRAME]:-}" ]] && CFG_OPTS_FROM_LOG+=(INPUT.TARGET_PERFRAME "${CKPT_CFG[RUN_TARGET_PERFRAME]}")
      [[ -n "${CKPT_CFG[RUN_MULTI_LABEL]:-}" ]] && CFG_OPTS_FROM_LOG+=(MODEL.MULTI_LABEL "${CKPT_CFG[RUN_MULTI_LABEL]}")
    fi

    if [[ "${AUTO_OVERRIDE_TEMPORAL}" == "1" ]]; then
      [[ -n "${CKPT_CFG[RUN_FPS]:-}" ]] && CFG_OPTS_FROM_LOG+=(DATA.FPS "${CKPT_CFG[RUN_FPS]}")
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
      if [[ "${RUN_FPS_FROM_LOG}" =~ ^[0-9]+([.][0-9]+)?$ && "${RUN_FUTURE_SECONDS_FROM_LOG}" =~ ^[0-9]+([.][0-9]+)?$ && "${RUN_FUTURE_SAMPLE_RATE_FROM_LOG}" =~ ^[0-9]+([.][0-9]+)?$ ]]; then
        RUN_FUTURE_SAMPLES_FROM_LOG="$(awk -v seconds="${RUN_FUTURE_SECONDS_FROM_LOG}" -v fps="${RUN_FPS_FROM_LOG}" -v rate="${RUN_FUTURE_SAMPLE_RATE_FROM_LOG}" 'BEGIN { printf "%d", seconds * fps / rate }')"
        CFG_OPTS_FROM_LOG+=(MODEL.LSTR.FUT_MODULE "[[${RUN_FUTURE_SAMPLES_FROM_LOG}, 1, True],]")
      elif [[ -n "${CKPT_CFG[RUN_FUT_MODULE]:-}" ]]; then
        CFG_OPTS_FROM_LOG+=(MODEL.LSTR.FUT_MODULE "${CKPT_CFG[RUN_FUT_MODULE]}")
      fi

      [[ -n "${CKPT_CFG[RUN_LONG_MEMORY_USE_PE]:-}" ]] && CFG_OPTS_FROM_LOG+=(MODEL.LSTR.LONG_MEMORY_USE_PE "${CKPT_CFG[RUN_LONG_MEMORY_USE_PE]}")
      [[ -n "${CKPT_CFG[RUN_LONG_MEMORY_INCLUDE_WORK]:-}" ]] && CFG_OPTS_FROM_LOG+=(MODEL.LSTR.LONG_MEMORY_INCLUDE_WORK "${CKPT_CFG[RUN_LONG_MEMORY_INCLUDE_WORK]}")
    fi
  else
    if [[ "${REQUIRE_CHECKPOINT_LOG}" == "1" ]]; then
      echo "Checkpoint log not found: ${CHECKPOINT_LOG}" >&2
      exit 1
    fi
    echo "Checkpoint log not found, skipping auto cfg extraction: ${CHECKPOINT_LOG}"
  fi
fi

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
  --task-model-id "${TASK_MODEL_ID}"
  --action-llm-base-url "${ACTION_LLM_BASE_URL}"
  --annotation-file "${ANNOTATION_FILES}"
  --video-url-map "${NORMALIZED_VIDEO_URL_MAPS}"
  --session-index-csv "${SESSION_INDEX_CSV}"
  --video-root "${VIDEO_ROOT}"
  --annotation-assumed-fps "${ANNOTATION_ASSUMED_FPS}"
  --time-thresholds "${TIME_THRESHOLDS}"
  --min-restart-margin "${MIN_RESTART_MARGIN}"
  --single-label-smoothing-window "${SINGLE_LABEL_SMOOTHING_WINDOW}"
  --single-label-switch-margin "${SINGLE_LABEL_SWITCH_MARGIN}"
  --min-segment-duration "${MIN_SEGMENT_DURATION}"
  --merge-gap "${MERGE_GAP}"
  --order-backtrack-tolerance "${ORDER_BACKTRACK_TOLERANCE}"
  --output-dir "${OUTPUT_DIR}"
)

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
if [[ "${ENFORCE_LABEL_ORDER,,}" == "true" || "${ENFORCE_LABEL_ORDER}" == "1" ]]; then
  CMD+=(--enforce-label-order)
else
  CMD+=(--no-enforce-label-order)
fi
if ((${#CFG_OPTS_FROM_LOG[@]} > 0)); then
  CMD+=(--cfg-opts "${CFG_OPTS_FROM_LOG[@]}")
fi

echo "Local CMeRT Splint single-label repo-aligned eval"
echo "  host:        $(hostname)"
echo "  repo:        ${REPO_ROOT}"
echo "  checkpoint:  ${CHECKPOINT}"
echo "  config:      ${CONFIG_FILE}"
echo "  task model:  ${TASK_MODEL_ID}"
echo "  annotations: ${ANNOTATION_FILES}"
echo "  video maps:  ${NORMALIZED_VIDEO_URL_MAPS}"
echo "  video root:  ${VIDEO_ROOT}"
echo "  split:       ${SPLIT_PHASE}"
echo "  only req:    ${ONLY_REQUIRED}"
echo "  checkpoint log: ${CHECKPOINT_LOG} (auto=${AUTO_CFG_FROM_CHECKPOINT_LOG})"
echo "  auto overrides: batch/workers=${AUTO_OVERRIDE_BATCH_AND_WORKERS}, input=${AUTO_OVERRIDE_INPUT_FEATURES}, dataset=${AUTO_OVERRIDE_DATASET}, temporal=${AUTO_OVERRIDE_TEMPORAL}"
echo "  postprocess: restart=${MIN_RESTART_MARGIN}s smooth=${SINGLE_LABEL_SMOOTHING_WINDOW} frames switch_margin=${SINGLE_LABEL_SWITCH_MARGIN} min_dur=${MIN_SEGMENT_DURATION}s merge_gap=${MERGE_GAP}s order=${ENFORCE_LABEL_ORDER}"
echo "  output:      ${OUTPUT_DIR}"
echo "  log:         ${LOG_FILE}"
if ((${#CFG_OPTS_FROM_LOG[@]} > 0)); then
  echo "  cfg opts from checkpoint log:"
  printf '   %q' "${CFG_OPTS_FROM_LOG[@]}"
  echo
fi
echo "Running:"
printf ' %q' "${CMD[@]}"
echo

singularity exec --nv --bind /orange:/orange "${CONTAINER}" "${CMD[@]}"
