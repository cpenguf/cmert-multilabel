#!/bin/bash
#SBATCH --job-name=cmert_bd_train_bal
#SBATCH --mail-type=NONE
#SBATCH --mail-user=c.peng@ufl.edu
#SBATCH --output=/orange/yonghui.wu/chengpeng/red/PARADIAM/CMeRT/logs/cmert_blooddraw_multilabel_balanced_train_%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128gb
#SBATCH --gres=gpu:1
#SBATCH --time=48:00:00
#SBATCH --partition=hpg-b200

set -euo pipefail

REPO_ROOT="/orange/yonghui.wu/chengpeng/red/PARADIAM/CMeRT"
BASE_SCRIPT="${REPO_ROOT}/scripts/train_blooddraw_cmert_multilabel.sh"
BUILD_BALANCE_SCRIPT="${REPO_ROOT}/scripts/build_blooddraw_balanced_data_info.py"
BUILD_SUBSET_SCRIPT="${REPO_ROOT}/scripts/build_data_info_train_subset.py"
BASE_DATA_INFO="${REPO_ROOT}/data/data_info.json"
BALANCED_DATA_INFO="${REPO_ROOT}/data/BloodDraw/data_info.blooddraw_multilabel_balanced.json"

if [[ ! -f "${BASE_SCRIPT}" ]]; then
  echo "Base training script not found: ${BASE_SCRIPT}"
  exit 1
fi
if [[ ! -f "${BUILD_BALANCE_SCRIPT}" ]]; then
  echo "Balance builder script not found: ${BUILD_BALANCE_SCRIPT}"
  exit 1
fi
if [[ ! -f "${BUILD_SUBSET_SCRIPT}" ]]; then
  echo "Subset builder script not found: ${BUILD_SUBSET_SCRIPT}"
  exit 1
fi
if [[ ! -f "${BASE_DATA_INFO}" ]]; then
  echo "Base data-info not found: ${BASE_DATA_INFO}"
  exit 1
fi

# Feature preset:
# - rvm: single-stream RGB RVM features
# - dinov3_videomaev2: two-stream DINOv3 + VideoMAEv2
FEATURE_PRESET="${FEATURE_PRESET:-dinov3_videomaev2}"
case "${FEATURE_PRESET}" in
  rvm)
    DEFAULT_CONFIG_FILE_REL="configs/BloodDraw/cmert_rvm_blooddraw_multilabel_balanced_1x.yaml"
    ;;
  dinov3_videomaev2|dinov3+videomaev2|twostream_dinov3_videomaev2)
    DEFAULT_CONFIG_FILE_REL="configs/BloodDraw/cmert_dinov3_videomaev2_blooddraw_multilabel_balanced_1x.yaml"
    ;;
  *)
    echo "Unsupported FEATURE_PRESET=${FEATURE_PRESET}. Use rvm | dinov3_videomaev2."
    exit 1
    ;;
esac

export FEATURE_PRESET
export CONFIG_FILE_REL="${CONFIG_FILE_REL:-${DEFAULT_CONFIG_FILE_REL}}"
BASE_RUN_SESSION_SUFFIX="${RUN_SESSION_SUFFIX:-_bal-rc}"

# Percentage sweep for unique train sessions (video/session-level).
# Example:
#   TRAIN_DATA_PCTS="2 4 6 10" sbatch train_blooddraw_cmert_multilabel_balanced.sh
TRAIN_DATA_PCTS="${TRAIN_DATA_PCTS:-10}"
SUBSET_SEED="${SUBSET_SEED:-0}"
REBUILD_SUBSET_DATA_INFO="${REBUILD_SUBSET_DATA_INFO:-1}"
REBUILD_BALANCED_DATA_INFO="${REBUILD_BALANCED_DATA_INFO:-1}"

echo "Launching BloodDraw multi-label balanced training sweep"
echo "FEATURE_PRESET=${FEATURE_PRESET}"
echo "Config: ${CONFIG_FILE_REL}"
echo "Train-data percentages: ${TRAIN_DATA_PCTS}"
echo "Subset seed: ${SUBSET_SEED}"
echo "Base session suffix: ${BASE_RUN_SESSION_SUFFIX}"

for TRAIN_PCT in ${TRAIN_DATA_PCTS}; do
  TRAIN_PCT_TAG="$(echo "${TRAIN_PCT}" | sed 's/%//g; s/\./p/g')"
  if [[ -z "${TRAIN_PCT_TAG}" ]]; then
    TRAIN_PCT_TAG="unknown"
  fi

  if [[ "${TRAIN_PCT}" == "100" || "${TRAIN_PCT}" == "100.0" ]]; then
    SUBSET_DATA_INFO="${BASE_DATA_INFO}"
  else
    SUBSET_DATA_INFO="${REPO_ROOT}/data/BloodDraw/data_info.blooddraw_subset_${TRAIN_PCT_TAG}pct_seed${SUBSET_SEED}.json"
    if [[ "${REBUILD_SUBSET_DATA_INFO}" == "1" || ! -f "${SUBSET_DATA_INFO}" ]]; then
      python3 "${BUILD_SUBSET_SCRIPT}" \
        --source-data-info "${BASE_DATA_INFO}" \
        --dataset-name "BloodDraw" \
        --train-pct "${TRAIN_PCT}" \
        --seed "${SUBSET_SEED}" \
        --output-data-info "${SUBSET_DATA_INFO}"
    fi
  fi

  if [[ ! -f "${SUBSET_DATA_INFO}" ]]; then
    echo "Subset data-info not found: ${SUBSET_DATA_INFO}"
    exit 1
  fi

  if [[ "${TRAIN_PCT}" == "100" || "${TRAIN_PCT}" == "100.0" ]]; then
    BALANCED_DATA_INFO_PCT="${BALANCED_DATA_INFO}"
  else
    BALANCED_DATA_INFO_PCT="${REPO_ROOT}/data/BloodDraw/data_info.blooddraw_multilabel_balanced_${TRAIN_PCT_TAG}pct_seed${SUBSET_SEED}.json"
  fi

  if [[ "${REBUILD_BALANCED_DATA_INFO}" == "1" || ! -f "${BALANCED_DATA_INFO_PCT}" ]]; then
    python3 "${BUILD_BALANCE_SCRIPT}" \
      --source-data-info "${SUBSET_DATA_INFO}" \
      --dataset-name "BloodDraw" \
      --output-data-info "${BALANCED_DATA_INFO_PCT}"
  fi

  if [[ ! -f "${BALANCED_DATA_INFO_PCT}" ]]; then
    echo "Balanced data-info not found: ${BALANCED_DATA_INFO_PCT}"
    exit 1
  fi

  export RUN_DATA_INFO="${BALANCED_DATA_INFO_PCT}"
  export RUN_SESSION_SUFFIX="${BASE_RUN_SESSION_SUFFIX}_tpct-${TRAIN_PCT_TAG}"

  echo
  echo "=== Train data pct: ${TRAIN_PCT}% ==="
  echo "Subset data-info: ${SUBSET_DATA_INFO}"
  echo "Balanced data-info: ${BALANCED_DATA_INFO_PCT}"
  echo "Session suffix: ${RUN_SESSION_SUFFIX}"

  bash "${BASE_SCRIPT}"
done
