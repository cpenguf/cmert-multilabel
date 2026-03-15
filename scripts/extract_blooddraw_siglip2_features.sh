#!/bin/bash
#SBATCH --job-name=bd_siglip2_feature
#SBATCH --mail-type=NONE
#SBATCH --mail-user=c.peng@ufl.edu
#SBATCH --output=/orange/yonghui.wu/chengpeng/red/PARADIAM/CMeRT/logs/siglip2_extraction_%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128gb
#SBATCH --gres=gpu:1
#SBATCH --time=48:00:00
#SBATCH --partition=hpg-b200
##SBATCH --exclude=c0900a-s5
##SBATCH --array=0-0


set -euo pipefail

pwd; hostname; date

# -------- User-configurable block --------
REPO_ROOT="/orange/yonghui.wu/chengpeng/red/PARADIAM/CMeRT"
EXTRACT_SCRIPT="/orange/yonghui.wu/chengpeng/red/PARADIAM/CMeRT/scripts/extract_blooddraw_siglip2_features.py"
CONTAINER="/orange/yonghui.wu/chengpeng/red/PARADIAM/demo/vllm-084"
CONTAINER_PYTHON="/usr/bin/python3.12"
CACHE_ROOT="${REPO_ROOT}/cache"
MODEL_NAME="google/siglip2-so400m-patch16-512"
TARGET_FPS="4"
BATCH_SIZE="128"
SPLIT="all"  # all|train|test|validation
NUM_SHARDS="1"

# Optional manual overrides. Leave empty to auto-build structured paths.
OUT_DIR=""
MOTION_OUT_DIR=""

# Set to 1 if you want identical motion features copied from RGB output.
COPY_TO_MOTION="1"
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

if [[ "${NUM_SHARDS}" -lt 1 ]]; then
  echo "NUM_SHARDS must be >= 1"
  exit 1
fi

if [[ "${NUM_SHARDS}" -gt 1 && -z "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  echo "NUM_SHARDS=${NUM_SHARDS} requires an array job."
  echo "Use: sbatch --array=0-$((NUM_SHARDS-1)) scripts/extract_blooddraw_siglip2_features.sh"
  exit 1
fi

if [[ "${SHARD_INDEX}" -ge "${NUM_SHARDS}" ]]; then
  echo "SHARD_INDEX (${SHARD_INDEX}) must be < NUM_SHARDS (${NUM_SHARDS})"
  exit 1
fi

MODEL_TAG="${MODEL_NAME//\//--}"
MODEL_TAG_SAFE="${MODEL_TAG//[^a-zA-Z0-9._-]/_}"
FEATURE_ROOT="${REPO_ROOT}/data/BloodDraw/features/siglip2/${MODEL_TAG}"
if [[ -z "${OUT_DIR}" ]]; then
  OUT_DIR="${FEATURE_ROOT}/rgb_blooddraw_siglip2"
fi
if [[ -z "${MOTION_OUT_DIR}" ]]; then
  MOTION_OUT_DIR="${FEATURE_ROOT}/flow_blooddraw_siglip2"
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

echo "Host: $(hostname)"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
echo "Shard ${SHARD_INDEX}/${NUM_SHARDS}"
echo "Model: ${MODEL_NAME}"
echo "Output dir: ${OUT_DIR}"
echo "Motion dir: ${MOTION_OUT_DIR}"
echo "Extractor script: ${EXTRACT_SCRIPT}"
echo "Container: ${CONTAINER}"
echo "################# GPU Status #################"
nvidia-smi || true
echo "#############################################"

CMD=(
  "${CONTAINER_PYTHON}" "${EXTRACT_SCRIPT}"
  --model-name "${MODEL_NAME}"
  --device cuda
  --precision fp16
  --batch-size "${BATCH_SIZE}"
  --target-fps "${TARGET_FPS}"
  --split "${SPLIT}"
  --num-shards "${NUM_SHARDS}"
  --shard-index "${SHARD_INDEX}"
  --out-dir "${OUT_DIR}"
  --motion-out-dir "${MOTION_OUT_DIR}"
  --metadata-json "logs/siglip2_${MODEL_TAG_SAFE}_extract_summary_shard${SHARD_INDEX}.json"
)

if [[ "${COPY_TO_MOTION}" == "1" ]]; then
  CMD+=(--copy-to-motion)
fi

echo "Running command:"
printf ' %q' "${CMD[@]}"
echo
srun singularity exec --nv \
  --bind /orange:/orange \
  "${CONTAINER}" \
  "${CMD[@]}"
