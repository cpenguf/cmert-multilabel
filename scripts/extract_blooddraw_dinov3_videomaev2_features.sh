#!/bin/bash
#SBATCH --job-name=bd_dino_vmae_feat
#SBATCH --mail-type=NONE
#SBATCH --mail-user=c.peng@ufl.edu
#SBATCH --output=/orange/yonghui.wu/chengpeng/red/PARADIAM/CMeRT/logs/dinov3_videomaev2_extraction_%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=200gb
#SBATCH --gres=gpu:1
#SBATCH --time=48:00:00
#SBATCH --partition=hpg-b200
##SBATCH --array=0-0

set -euo pipefail

pwd; hostname; date

# -------- User-configurable block --------
REPO_ROOT="/orange/yonghui.wu/chengpeng/red/PARADIAM/CMeRT"
EXTRACT_SCRIPT="${REPO_ROOT}/scripts/extract_blooddraw_dinov3_videomaev2_features.py"
CONTAINER="/orange/yonghui.wu/chengpeng/red/PARADIAM/demo/vllm-084"
CONTAINER_PYTHON="/usr/bin/python3.12"
CACHE_ROOT="${REPO_ROOT}/cache"

# Encoder models (update if your preferred checkpoints differ on HF)
SPATIAL_BACKEND="local_dinov3"  # hf|local_dinov3
DINO_MODEL_NAME="facebook/dinov3-vitb16-pretrain-lvd1689m"
DINO_FALLBACK_MODEL_NAME="facebook/dinov2-base"
LOCAL_DINOV3_REPO="/orange/yonghui.wu/chengpeng/red/PARADIAM/dinov3"
LOCAL_DINOV3_ARCH="dinov3_vith16plus"
LOCAL_DINOV3_WEIGHTS="/orange/yonghui.wu/chengpeng/red/PARADIAM/CMeRT/models/dinov3_vith16plus_pretrain_lvd1689m-7c1da9a5.pth"
VIDEOMAE_MODEL_NAME="OpenGVLab/VideoMAEv2-Huge"
TRUST_REMOTE_CODE="1"
HF_TOKEN="${HF_TOKEN:-}"

TARGET_FPS="4"
SPATIAL_BATCH_SIZE="64"
SPATIAL_RESIZE_SHORT="256"
SPATIAL_CENTER_CROP="224"
TEMPORAL_BATCH_SIZE="16"
SPATIAL_POOLING="cls"         # auto|cls|mean_patch|mean_all|pooler
TEMPORAL_POOLING="mean_patch" # auto|cls|mean_patch|mean_all|pooler
TEMPORAL_CLIP_LEN="16"
TEMPORAL_CLIP_STEP="2"      # 0 = auto round(video_fps/target_fps)
TEMPORAL_LAYOUT="bcthw"      # btchw|bcthw
TEMPORAL_RESIZE_SHORT="256"
TEMPORAL_CENTER_CROP="224"
PRECISION="fp16"

SPLIT="all"                  # all|train|test|validation
NUM_SHARDS="1"

# View/file naming policy
# VIEW_MODE: pro1|pro3|both
VIEW_MODE="pro3"
# For single-view extraction (pro1/pro3):
# - plain  => <session>.npy
# - suffix => <session>__<view>.npy
SINGLE_VIEW_OUTPUT_LAYOUT="suffix"
# For both-view extraction:
# - subdirs => <out>/<view>/<session>.npy
# - suffix  => <out>/<session>__<view>.npy
BOTH_OUTPUT_LAYOUT="subdirs"
# If VIEW_MODE=both and this is 1, fail session when either view missing.
BOTH_REQUIRE_ALL="0"

# Set to 1 to skip VideoMAE extraction and copy spatial features to motion output.
COPY_SPATIAL_TO_MOTION="0"
# Set to 1 to regenerate existing feature files.
OVERWRITE_EXISTING="1"
# If set to 1, retry direct singularity exec when srun fails.
ENABLE_DIRECT_FALLBACK_ON_SRUN_FAIL="0"

# Optional manual overrides. Leave empty to auto-build structured paths.
OUT_DIR=""
MOTION_OUT_DIR=""
# ----------------------------------------

SHARD_INDEX="${SLURM_ARRAY_TASK_ID:-0}"

mkdir -p "${REPO_ROOT}/logs" "${CACHE_ROOT}"
cd "${REPO_ROOT}"

if [[ ! -f "${EXTRACT_SCRIPT}" ]]; then
  echo "Extractor script not found: ${EXTRACT_SCRIPT}"
  exit 1
fi

if [[ ! -d "${CONTAINER}" ]]; then
  echo "Container not found: ${CONTAINER}"
  exit 1
fi

if [[ "${SPATIAL_BACKEND}" == "local_dinov3" ]]; then
  if [[ ! -d "${LOCAL_DINOV3_REPO}" ]]; then
    echo "Local DINOv3 repo not found: ${LOCAL_DINOV3_REPO}"
    exit 1
  fi
  if [[ ! -s "${LOCAL_DINOV3_WEIGHTS}" ]]; then
    echo "Local DINOv3 weights not found or empty: ${LOCAL_DINOV3_WEIGHTS}"
    exit 1
  fi
fi

# Local DINOv3 extraction in fp16 can produce NaN embeddings on some setups.
if [[ "${SPATIAL_BACKEND}" == "local_dinov3" && "${PRECISION}" == "fp16" ]]; then
  echo "Overriding PRECISION fp16 -> fp32 for local_dinov3 to avoid NaN features."
  PRECISION="fp32"
fi

if [[ "${NUM_SHARDS}" -lt 1 ]]; then
  echo "NUM_SHARDS must be >= 1"
  exit 1
fi

if [[ "${NUM_SHARDS}" -gt 1 && -z "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  echo "NUM_SHARDS=${NUM_SHARDS} requires an array job."
  echo "Use: sbatch --array=0-$((NUM_SHARDS-1)) scripts/extract_blooddraw_dinov3_videomaev2_features.sh"
  exit 1
fi

if [[ "${SHARD_INDEX}" -ge "${NUM_SHARDS}" ]]; then
  echo "SHARD_INDEX (${SHARD_INDEX}) must be < NUM_SHARDS (${NUM_SHARDS})"
  exit 1
fi

if [[ "${VIEW_MODE}" != "pro1" && "${VIEW_MODE}" != "pro3" && "${VIEW_MODE}" != "both" ]]; then
  echo "VIEW_MODE must be one of: pro1 | pro3 | both"
  exit 1
fi
if [[ "${SINGLE_VIEW_OUTPUT_LAYOUT}" != "plain" && "${SINGLE_VIEW_OUTPUT_LAYOUT}" != "suffix" ]]; then
  echo "SINGLE_VIEW_OUTPUT_LAYOUT must be: plain | suffix"
  exit 1
fi
if [[ "${BOTH_OUTPUT_LAYOUT}" != "subdirs" && "${BOTH_OUTPUT_LAYOUT}" != "suffix" ]]; then
  echo "BOTH_OUTPUT_LAYOUT must be: subdirs | suffix"
  exit 1
fi

if [[ "${SPATIAL_BACKEND}" == "local_dinov3" ]]; then
  LOCAL_CKPT_BASENAME="$(basename "${LOCAL_DINOV3_WEIGHTS}")"
  LOCAL_CKPT_STEM="${LOCAL_CKPT_BASENAME%.*}"
  SPATIAL_TAG="local-${LOCAL_DINOV3_ARCH}-${LOCAL_CKPT_STEM}"
else
  SPATIAL_TAG="${DINO_MODEL_NAME//\//--}"
fi
TEMPORAL_TAG="${VIDEOMAE_MODEL_NAME//\//--}"
SPATIAL_TAG_SAFE="${SPATIAL_TAG//[^a-zA-Z0-9._-]/_}"
TEMPORAL_TAG_SAFE="${TEMPORAL_TAG//[^a-zA-Z0-9._-]/_}"
VIEW_TAG_SAFE="${VIEW_MODE//[^a-zA-Z0-9._-]/_}"
SINGLE_LAYOUT_TAG_SAFE="${SINGLE_VIEW_OUTPUT_LAYOUT//[^a-zA-Z0-9._-]/_}"
BOTH_LAYOUT_TAG_SAFE="${BOTH_OUTPUT_LAYOUT//[^a-zA-Z0-9._-]/_}"

if [[ -z "${OUT_DIR}" ]]; then
  OUT_DIR="${REPO_ROOT}/data/BloodDraw/features/dinov3/${SPATIAL_TAG}/rgb_blooddraw_dinov3"
fi
if [[ -z "${MOTION_OUT_DIR}" ]]; then
  MOTION_OUT_DIR="${REPO_ROOT}/data/BloodDraw/features/videomaev2/${TEMPORAL_TAG}/flow_blooddraw_videomaev2"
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

# Avoid site-default CPU binding conflicts on UF cluster.
export SLURM_CPU_BIND=none

echo "Host: $(hostname)"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
echo "Shard ${SHARD_INDEX}/${NUM_SHARDS}"
echo "Spatial backend: ${SPATIAL_BACKEND}"
echo "DINO model: ${DINO_MODEL_NAME}"
echo "DINO fallback model: ${DINO_FALLBACK_MODEL_NAME}"
echo "Local DINOv3 repo: ${LOCAL_DINOV3_REPO}"
echo "Local DINOv3 arch: ${LOCAL_DINOV3_ARCH}"
echo "Local DINOv3 weights: ${LOCAL_DINOV3_WEIGHTS}"
echo "VideoMAE model: ${VIDEOMAE_MODEL_NAME}"
echo "Pooling: spatial=${SPATIAL_POOLING}, temporal=${TEMPORAL_POOLING}"
echo "View mode: ${VIEW_MODE}"
echo "Single-view output layout: ${SINGLE_VIEW_OUTPUT_LAYOUT}"
echo "Both-view output layout: ${BOTH_OUTPUT_LAYOUT}"
echo "Both-require-all: ${BOTH_REQUIRE_ALL}"
echo "Precision: ${PRECISION}"
echo "Output dir: ${OUT_DIR}"
echo "Motion dir: ${MOTION_OUT_DIR}"
echo "Overwrite existing: ${OVERWRITE_EXISTING}"
echo "Fallback behavior: ENABLE_DIRECT_FALLBACK_ON_SRUN_FAIL=${ENABLE_DIRECT_FALLBACK_ON_SRUN_FAIL}"
echo "Extractor script: ${EXTRACT_SCRIPT}"
echo "Container: ${CONTAINER}"
echo "################# GPU Status #################"
nvidia-smi || true
echo "#############################################"

CMD=(
  "${CONTAINER_PYTHON}" "${EXTRACT_SCRIPT}"
  --spatial-backend "${SPATIAL_BACKEND}"
  --spatial-model-name "${DINO_MODEL_NAME}"
  --spatial-fallback-model-name "${DINO_FALLBACK_MODEL_NAME}"
  --local-dinov3-repo "${LOCAL_DINOV3_REPO}"
  --local-dinov3-arch "${LOCAL_DINOV3_ARCH}"
  --local-dinov3-weights "${LOCAL_DINOV3_WEIGHTS}"
  --temporal-model-name "${VIDEOMAE_MODEL_NAME}"
  --device cuda
  --precision "${PRECISION}"
  --spatial-batch-size "${SPATIAL_BATCH_SIZE}"
  --spatial-resize-short "${SPATIAL_RESIZE_SHORT}"
  --spatial-center-crop "${SPATIAL_CENTER_CROP}"
  --temporal-batch-size "${TEMPORAL_BATCH_SIZE}"
  --spatial-pooling "${SPATIAL_POOLING}"
  --temporal-pooling "${TEMPORAL_POOLING}"
  --target-fps "${TARGET_FPS}"
  --temporal-clip-len "${TEMPORAL_CLIP_LEN}"
  --temporal-clip-step "${TEMPORAL_CLIP_STEP}"
  --temporal-layout "${TEMPORAL_LAYOUT}"
  --temporal-resize-short "${TEMPORAL_RESIZE_SHORT}"
  --temporal-center-crop "${TEMPORAL_CENTER_CROP}"
  --split "${SPLIT}"
  --view "${VIEW_MODE}"
  --single-view-output-layout "${SINGLE_VIEW_OUTPUT_LAYOUT}"
  --both-output-layout "${BOTH_OUTPUT_LAYOUT}"
  --num-shards "${NUM_SHARDS}"
  --shard-index "${SHARD_INDEX}"
  --out-dir "${OUT_DIR}"
  --motion-out-dir "${MOTION_OUT_DIR}"
  --metadata-json "logs/dinov3_videomaev2_${SPATIAL_TAG_SAFE}__${TEMPORAL_TAG_SAFE}__view-${VIEW_TAG_SAFE}__single-${SINGLE_LAYOUT_TAG_SAFE}__both-${BOTH_LAYOUT_TAG_SAFE}_extract_summary_shard${SHARD_INDEX}.json"
)

if [[ "${TRUST_REMOTE_CODE}" == "1" ]]; then
  CMD+=(--trust-remote-code)
fi

if [[ -n "${HF_TOKEN}" ]]; then
  CMD+=(--hf-token "${HF_TOKEN}")
fi

if [[ "${COPY_SPATIAL_TO_MOTION}" == "1" ]]; then
  CMD+=(--copy-spatial-to-motion)
fi
if [[ "${BOTH_REQUIRE_ALL}" == "1" ]]; then
  CMD+=(--both-require-all)
fi
if [[ "${OVERWRITE_EXISTING}" == "1" ]]; then
  CMD+=(--overwrite)
fi

echo "Running command:"
printf ' %q' "${CMD[@]}"
echo

SRUN_ARGS=(--cpu-bind=none)
SINGULARITY_ARGS=(--nv --bind /orange:/orange)

if ! srun "${SRUN_ARGS[@]}" singularity exec "${SINGULARITY_ARGS[@]}" "${CONTAINER}" "${CMD[@]}"; then
  if [[ "${ENABLE_DIRECT_FALLBACK_ON_SRUN_FAIL}" == "1" ]]; then
    echo "srun launch failed; retrying with direct singularity exec inside current allocation."
    singularity exec "${SINGULARITY_ARGS[@]}" "${CONTAINER}" "${CMD[@]}"
  else
    echo "srun command failed; exiting (set ENABLE_DIRECT_FALLBACK_ON_SRUN_FAIL=1 to enable fallback)."
    exit 1
  fi
fi
