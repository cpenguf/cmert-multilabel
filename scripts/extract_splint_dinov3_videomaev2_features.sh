#!/bin/bash
# Direct local runner for Splint DINOv3 + VideoMAEv2 feature extraction.
# Run from an interactive GPU allocation or a machine with visible GPUs:
#   bash scripts/extract_splint_dinov3_videomaev2_features.sh
#
# For manual sharding:
#   NUM_SHARDS=4 SHARD_INDEX=0 bash scripts/extract_splint_dinov3_videomaev2_features.sh
#
# For a new Splint collect, first create matching session_index.csv rows and
# target_perframe .npy files, then point this launcher at them while keeping
# OUT_DIR/MOTION_OUT_DIR unchanged to append features into data/Splint/features:
#   SESSION_INDEX_CSV=/path/to/session_index_collect05.csv \
#   TARGET_PERFRAME_DIR=/path/to/target_perframe_singlelabel_collect05 \
#   VIDEO_ROOT=/orange/yonghui.wu/chengpeng/red/PARADIAM/data/Splint-mayo-collect-05 \
#   COLLECT_FILTER=mayo-collect-05 \
#   OVERWRITE_EXISTING=0 \
#   bash scripts/extract_splint_dinov3_videomaev2_features.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
pwd; hostname; date

REPO_ROOT="${REPO_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
EXTRACT_SCRIPT="${REPO_ROOT}/scripts/extract_splint_dinov3_videomaev2_features.py"
CONTAINER="${CONTAINER:-${PROJECT_ROOT}/demo/vllm-084}"
CONTAINER_PYTHON="/usr/bin/python3.12"
CACHE_ROOT="${REPO_ROOT}/cache"

SESSION_INDEX_CSV="${SESSION_INDEX_CSV:-${REPO_ROOT}/data/Splint/session_index.csv}"
TARGET_PERFRAME_DIR="${TARGET_PERFRAME_DIR:-${REPO_ROOT}/data/Splint/target_perframe_singlelabel}"
VIDEO_ROOT="${VIDEO_ROOT:-${PROJECT_ROOT}/data/Splint-mayo-collect-04}"

TARGET_FPS="${TARGET_FPS:-4}"
SPLIT="${SPLIT:-all}"              # all|train|test|validation
VIEW="${VIEW:-pro1}"               # pro1|pro3|both
SINGLE_VIEW_OUTPUT_LAYOUT="${SINGLE_VIEW_OUTPUT_LAYOUT:-plain}"
BOTH_OUTPUT_LAYOUT="${BOTH_OUTPUT_LAYOUT:-subdirs}"
BOTH_REQUIRE_ALL="${BOTH_REQUIRE_ALL:-0}"
COLLECT_FILTER="${COLLECT_FILTER:-mayo-collect-04}" # optional collect name from session_index.csv
SESSIONS="${SESSIONS:-}"           # optional comma-separated session IDs
DRY_RUN="${DRY_RUN:-0}"
NUM_SHARDS="${NUM_SHARDS:-1}"
SHARD_INDEX="${SHARD_INDEX:-0}"
MAX_SESSIONS="${MAX_SESSIONS:-0}"

SPATIAL_BACKEND="${SPATIAL_BACKEND:-local_dinov3}"
DINO_MODEL_NAME="${DINO_MODEL_NAME:-facebook/dinov3-vitb16-pretrain-lvd1689m}"
DINO_FALLBACK_MODEL_NAME="${DINO_FALLBACK_MODEL_NAME:-facebook/dinov2-base}"
LOCAL_DINOV3_REPO="${LOCAL_DINOV3_REPO:-${PROJECT_ROOT}/dinov3}"
LOCAL_DINOV3_ARCH="${LOCAL_DINOV3_ARCH:-dinov3_vith16plus}"
LOCAL_DINOV3_WEIGHTS="${LOCAL_DINOV3_WEIGHTS:-${REPO_ROOT}/models/dinov3_vith16plus_pretrain_lvd1689m-7c1da9a5.pth}"
VIDEOMAE_MODEL_NAME="${VIDEOMAE_MODEL_NAME:-OpenGVLab/VideoMAEv2-Huge}"
TRUST_REMOTE_CODE="${TRUST_REMOTE_CODE:-1}"
HF_TOKEN="${HF_TOKEN:-}"

SPATIAL_BATCH_SIZE="${SPATIAL_BATCH_SIZE:-8}"
TEMPORAL_BATCH_SIZE="${TEMPORAL_BATCH_SIZE:-8}"
SPATIAL_RESIZE_SHORT="${SPATIAL_RESIZE_SHORT:-256}"
SPATIAL_CENTER_CROP="${SPATIAL_CENTER_CROP:-224}"
TEMPORAL_RESIZE_SHORT="${TEMPORAL_RESIZE_SHORT:-256}"
TEMPORAL_CENTER_CROP="${TEMPORAL_CENTER_CROP:-224}"
SPATIAL_POOLING="${SPATIAL_POOLING:-cls}"
TEMPORAL_POOLING="${TEMPORAL_POOLING:-mean_patch}"
TEMPORAL_CLIP_LEN="${TEMPORAL_CLIP_LEN:-16}"
TEMPORAL_CLIP_STEP="${TEMPORAL_CLIP_STEP:-2}"
TEMPORAL_LAYOUT="${TEMPORAL_LAYOUT:-bcthw}"
PRECISION="${PRECISION:-fp32}"

COPY_SPATIAL_TO_MOTION="${COPY_SPATIAL_TO_MOTION:-0}"
OVERWRITE_EXISTING="${OVERWRITE_EXISTING:-0}"

OUT_DIR="${OUT_DIR:-${REPO_ROOT}/data/Splint/features/dinov3/local-dinov3_vith16plus-dinov3_vith16plus_pretrain_lvd1689m-7c1da9a5/rgb_splint_dinov3}"
MOTION_OUT_DIR="${MOTION_OUT_DIR:-${REPO_ROOT}/data/Splint/features/videomaev2/OpenGVLab--VideoMAEv2-Huge/flow_splint_videomaev2}"
METADATA_JSON="${METADATA_JSON:-${REPO_ROOT}/data/Splint/features/splint_dinov3_videomaev2_metadata.json}"

mkdir -p "${REPO_ROOT}/logs" "${CACHE_ROOT}" "$(dirname "${METADATA_JSON}")"
LOG_FILE="${LOG_FILE:-${REPO_ROOT}/logs/dinov3_videomaev2_splint_extraction_local_$(date +%Y%m%d_%H%M%S).log}"
exec > >(tee -a "${LOG_FILE}") 2>&1
echo "Log file: ${LOG_FILE}"
cd "${REPO_ROOT}"

if [[ ! -f "${EXTRACT_SCRIPT}" ]]; then echo "Missing extractor: ${EXTRACT_SCRIPT}" >&2; exit 1; fi
if [[ ! -f "${SESSION_INDEX_CSV}" ]]; then echo "Missing session index: ${SESSION_INDEX_CSV}" >&2; exit 1; fi
if [[ ! -d "${TARGET_PERFRAME_DIR}" ]]; then echo "Missing target dir: ${TARGET_PERFRAME_DIR}" >&2; exit 1; fi
if [[ ! -d "${VIDEO_ROOT}" ]]; then echo "Missing video root: ${VIDEO_ROOT}" >&2; exit 1; fi
if [[ ! -d "${CONTAINER}" ]]; then echo "Missing container: ${CONTAINER}" >&2; exit 1; fi
if [[ "${SPATIAL_BACKEND}" == "local_dinov3" ]]; then
  if [[ ! -d "${LOCAL_DINOV3_REPO}" ]]; then echo "Missing DINOv3 repo: ${LOCAL_DINOV3_REPO}" >&2; exit 1; fi
  if [[ ! -s "${LOCAL_DINOV3_WEIGHTS}" ]]; then echo "Missing DINOv3 weights: ${LOCAL_DINOV3_WEIGHTS}" >&2; exit 1; fi
fi
if [[ "${NUM_SHARDS}" -lt 1 ]]; then
  echo "NUM_SHARDS must be >= 1" >&2
  exit 1
fi
if [[ "${SHARD_INDEX}" -lt 0 || "${SHARD_INDEX}" -ge "${NUM_SHARDS}" ]]; then
  echo "SHARD_INDEX (${SHARD_INDEX}) must satisfy 0 <= SHARD_INDEX < NUM_SHARDS (${NUM_SHARDS})" >&2
  exit 1
fi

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

if [[ -n "${COLLECT_FILTER}" && -z "${SESSIONS}" ]]; then
  SESSIONS="$(
    python3 - "${SESSION_INDEX_CSV}" "${COLLECT_FILTER}" "${SPLIT}" <<'PY'
import csv
import sys

session_index_csv, collect_filter, split = sys.argv[1:4]
sessions = []
with open(session_index_csv, newline="", encoding="utf-8") as handle:
    for row in csv.DictReader(handle):
        if row.get("collect") != collect_filter:
            continue
        if split != "all" and row.get("split") != split:
            continue
        sessions.append(row["session_id"])
print(",".join(sessions))
PY
  )"
  if [[ -z "${SESSIONS}" ]]; then
    echo "No sessions matched COLLECT_FILTER=${COLLECT_FILTER} SPLIT=${SPLIT} in ${SESSION_INDEX_CSV}" >&2
    exit 1
  fi
fi

CMD=(
  "${CONTAINER_PYTHON}" "${EXTRACT_SCRIPT}"
  --repo-root "${REPO_ROOT}"
  --session-index-csv "${SESSION_INDEX_CSV}"
  --target-perframe-dir "${TARGET_PERFRAME_DIR}"
  --video-root "${VIDEO_ROOT}"
  --split "${SPLIT}"
  --view "${VIEW}"
  --single-view-output-layout "${SINGLE_VIEW_OUTPUT_LAYOUT}"
  --both-output-layout "${BOTH_OUTPUT_LAYOUT}"
  --target-fps "${TARGET_FPS}"
  --spatial-backend "${SPATIAL_BACKEND}"
  --spatial-model-name "${DINO_MODEL_NAME}"
  --spatial-fallback-model-name "${DINO_FALLBACK_MODEL_NAME}"
  --local-dinov3-repo "${LOCAL_DINOV3_REPO}"
  --local-dinov3-arch "${LOCAL_DINOV3_ARCH}"
  --local-dinov3-weights "${LOCAL_DINOV3_WEIGHTS}"
  --temporal-model-name "${VIDEOMAE_MODEL_NAME}"
  --spatial-batch-size "${SPATIAL_BATCH_SIZE}"
  --temporal-batch-size "${TEMPORAL_BATCH_SIZE}"
  --spatial-resize-short "${SPATIAL_RESIZE_SHORT}"
  --spatial-center-crop "${SPATIAL_CENTER_CROP}"
  --temporal-resize-short "${TEMPORAL_RESIZE_SHORT}"
  --temporal-center-crop "${TEMPORAL_CENTER_CROP}"
  --spatial-pooling "${SPATIAL_POOLING}"
  --temporal-pooling "${TEMPORAL_POOLING}"
  --temporal-clip-len "${TEMPORAL_CLIP_LEN}"
  --temporal-clip-step "${TEMPORAL_CLIP_STEP}"
  --temporal-layout "${TEMPORAL_LAYOUT}"
  --precision "${PRECISION}"
  --out-dir "${OUT_DIR}"
  --motion-out-dir "${MOTION_OUT_DIR}"
  --num-shards "${NUM_SHARDS}"
  --shard-index "${SHARD_INDEX}"
  --max-sessions "${MAX_SESSIONS}"
  --metadata-json "${METADATA_JSON}"
)

if [[ "${TRUST_REMOTE_CODE}" == "1" ]]; then CMD+=(--trust-remote-code); fi
if [[ -n "${HF_TOKEN}" ]]; then CMD+=(--hf-token "${HF_TOKEN}"); fi
if [[ "${COPY_SPATIAL_TO_MOTION}" == "1" ]]; then CMD+=(--copy-spatial-to-motion); fi
if [[ "${OVERWRITE_EXISTING}" == "1" ]]; then CMD+=(--overwrite); fi
if [[ "${BOTH_REQUIRE_ALL}" == "1" ]]; then CMD+=(--both-require-all); fi
if [[ -n "${SESSIONS}" ]]; then CMD+=(--sessions "${SESSIONS}"); fi
if [[ "${DRY_RUN}" == "1" ]]; then CMD+=(--dry-run); fi

echo "Session index: ${SESSION_INDEX_CSV}"
echo "Target dir:    ${TARGET_PERFRAME_DIR}"
echo "Video root:    ${VIDEO_ROOT}"
echo "Split/view:    ${SPLIT}/${VIEW}"
if [[ -n "${COLLECT_FILTER}" ]]; then
  echo "Collect filter: ${COLLECT_FILTER}"
fi
if [[ -n "${SESSIONS}" ]]; then
  echo "Sessions:     $(python3 - <<'PY' "${SESSIONS}"
import sys
sessions = [s for s in sys.argv[1].split(",") if s]
print(f"{len(sessions)} selected")
PY
)"
fi
echo "Output spatial: ${OUT_DIR}"
echo "Output motion: ${MOTION_OUT_DIR}"
echo "Running:"
printf ' %q' "${CMD[@]}"
echo

SINGULARITY_ARGS=(--nv --bind /orange:/orange)
singularity exec "${SINGULARITY_ARGS[@]}" "${CONTAINER}" "${CMD[@]}"
