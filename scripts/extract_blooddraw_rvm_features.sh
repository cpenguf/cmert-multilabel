#!/bin/bash
#SBATCH --job-name=bd_rvm_feature
#SBATCH --mail-type=NONE
#SBATCH --mail-user=c.peng@ufl.edu
#SBATCH --output=/orange/yonghui.wu/chengpeng/red/PARADIAM/CMeRT/logs/rvm_extraction_%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128gb
#SBATCH --gres=gpu:1
#SBATCH --time=48:00:00
#SBATCH --partition=hpg-b200
##SBATCH --array=0-0

set -euo pipefail

pwd; hostname; date

# -------- User-configurable block --------
REPO_ROOT="/orange/yonghui.wu/chengpeng/red/PARADIAM/CMeRT"
EXTRACT_SCRIPT="${REPO_ROOT}/scripts/extract_blooddraw_rvm_features.py"
CONTAINER="/orange/yonghui.wu/chengpeng/red/PARADIAM/demo/vllm-084"
CONTAINER_PYTHON="/usr/bin/python3.12"
CACHE_ROOT="${REPO_ROOT}/cache"

# RVM checkpoint + variant
# small|base|large|huge
RVM_VARIANT="huge"
# Optional manual override. Leave empty to auto-select official checkpoint by variant.
RVM_CHECKPOINT_URL=""
POOLING="mean_patch"  # cls|mean_patch|mean_all

TARGET_FPS="4"
RESIZE="256"
CENTER_CROP="256"
SPLIT="all"  # all|train|test|validation
NUM_SHARDS="1"

# Optional manual overrides. Leave empty to auto-select folders by variant.
OUT_DIR=""
MOTION_OUT_DIR=""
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
  echo "Use: sbatch --array=0-$((NUM_SHARDS-1)) scripts/extract_blooddraw_rvm_features.sh"
  exit 1
fi

if [[ "${SHARD_INDEX}" -ge "${NUM_SHARDS}" ]]; then
  echo "SHARD_INDEX (${SHARD_INDEX}) must be < NUM_SHARDS (${NUM_SHARDS})"
  exit 1
fi

case "${RVM_VARIANT}" in
  small)
    RVM_TAG="s"
    DEFAULT_CKPT="https://storage.googleapis.com/representations4d/checkpoints/pretrain_rvm_small16_256_204031069.npz"
    ;;
  base)
    RVM_TAG="b"
    DEFAULT_CKPT="https://storage.googleapis.com/representations4d/checkpoints/pretrain_rvm_base16_256_203916225.npz"
    ;;
  large)
    RVM_TAG="l"
    DEFAULT_CKPT="https://storage.googleapis.com/representations4d/checkpoints/pretrain_rvm_large16_256_202497301.npz"
    ;;
  huge)
    RVM_TAG="h"
    DEFAULT_CKPT="https://storage.googleapis.com/representations4d/checkpoints/pretrain_rvm_huge16_256_203854202.npz"
    ;;
  *)
    echo "Unsupported RVM_VARIANT=${RVM_VARIANT}"
    exit 1
    ;;
esac
RVM_RUN_TAG="rvm-${RVM_VARIANT}_pool-${POOLING}"
RVM_RUN_TAG_SAFE="${RVM_RUN_TAG//[^a-zA-Z0-9._-]/_}"

if [[ -z "${RVM_CHECKPOINT_URL}" ]]; then
  RVM_CHECKPOINT_URL="${DEFAULT_CKPT}"
fi
if [[ -z "${OUT_DIR}" ]]; then
  OUT_DIR="${REPO_ROOT}/data/BloodDraw/features/rvm/rvm-${RVM_VARIANT}_pool-${POOLING}/rgb_blooddraw_rvm_${RVM_TAG}"
fi
if [[ -z "${MOTION_OUT_DIR}" ]]; then
  MOTION_OUT_DIR="${REPO_ROOT}/data/BloodDraw/features/rvm/rvm-${RVM_VARIANT}_pool-${POOLING}/flow_blooddraw_rvm_${RVM_TAG}"
fi

# Resolve checkpoint path before entering container to avoid container SSL issues.
mkdir -p "${CACHE_ROOT}/rvm_checkpoints"
if [[ "${RVM_CHECKPOINT_URL}" == http://* || "${RVM_CHECKPOINT_URL}" == https://* ]]; then
  CKPT_FILE="${CACHE_ROOT}/rvm_checkpoints/$(basename "${RVM_CHECKPOINT_URL}")"
  if [[ ! -s "${CKPT_FILE}" ]]; then
    echo "Downloading checkpoint to host cache: ${CKPT_FILE}"
    TMP_CKPT="${CKPT_FILE}.tmp"
    rm -f "${TMP_CKPT}"
    if command -v curl >/dev/null 2>&1; then
      # try normal TLS first; fall back to insecure if cluster cert chain is incomplete
      curl -L --retry 3 --retry-delay 2 "${RVM_CHECKPOINT_URL}" -o "${TMP_CKPT}" || \
      curl -L --retry 3 --retry-delay 2 -k "${RVM_CHECKPOINT_URL}" -o "${TMP_CKPT}"
    elif command -v wget >/dev/null 2>&1; then
      wget --tries=3 "${RVM_CHECKPOINT_URL}" -O "${TMP_CKPT}" || \
      wget --tries=3 --no-check-certificate "${RVM_CHECKPOINT_URL}" -O "${TMP_CKPT}"
    else
      echo "Neither curl nor wget is available for checkpoint download."
      exit 1
    fi
    if [[ ! -s "${TMP_CKPT}" ]]; then
      echo "Checkpoint download failed or empty temp file: ${TMP_CKPT}"
      rm -f "${TMP_CKPT}"
      exit 1
    fi
    mv -f "${TMP_CKPT}" "${CKPT_FILE}"
  fi
  if [[ ! -s "${CKPT_FILE}" ]]; then
    echo "Checkpoint download failed or empty file: ${CKPT_FILE}"
    exit 1
  fi
  RVM_CHECKPOINT_PATH="${CKPT_FILE}"
else
  RVM_CHECKPOINT_PATH="${RVM_CHECKPOINT_URL}"
  if [[ ! -s "${RVM_CHECKPOINT_PATH}" ]]; then
    echo "Local checkpoint not found or empty: ${RVM_CHECKPOINT_PATH}"
    exit 1
  fi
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
echo "RVM variant=${RVM_VARIANT} pooling=${POOLING}"
echo "RVM checkpoint=${RVM_CHECKPOINT_URL}"
echo "RVM checkpoint path=${RVM_CHECKPOINT_PATH}"
echo "Output dir=${OUT_DIR}"
echo "Motion dir=${MOTION_OUT_DIR}"
echo "Extractor script: ${EXTRACT_SCRIPT}"
echo "Container: ${CONTAINER}"
echo "################# GPU Status #################"
nvidia-smi || true
echo "#############################################"

CMD=(
  "${CONTAINER_PYTHON}" "${EXTRACT_SCRIPT}"
  --checkpoint "${RVM_CHECKPOINT_PATH}"
  --variant "${RVM_VARIANT}"
  --pooling "${POOLING}"
  --device cuda
  --target-fps "${TARGET_FPS}"
  --resize "${RESIZE}"
  --center-crop "${CENTER_CROP}"
  --split "${SPLIT}"
  --num-shards "${NUM_SHARDS}"
  --shard-index "${SHARD_INDEX}"
  --out-dir "${OUT_DIR}"
  --motion-out-dir "${MOTION_OUT_DIR}"
  --checkpoint-cache-dir "${CACHE_ROOT}/rvm_checkpoints"
  --metadata-json "logs/${RVM_RUN_TAG_SAFE}_extract_summary_shard${SHARD_INDEX}.json"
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
