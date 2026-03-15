#!/bin/bash
#SBATCH --job-name=cmert_bd_train_sl_bal
#SBATCH --mail-type=NONE
#SBATCH --mail-user=c.peng@ufl.edu
#SBATCH --output=/orange/yonghui.wu/chengpeng/red/PARADIAM/CMeRT/logs/cmert_blooddraw_singlelabel_balanced_train_%j.out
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
TARGET_PERFRAME_DIR="${REPO_ROOT}/data/BloodDraw/target_perframe_singlelabel"
BALANCED_DATA_INFO="${REPO_ROOT}/data/BloodDraw/data_info.blooddraw_singlelabel_balanced.json"

if [[ ! -f "${BASE_SCRIPT}" ]]; then
  echo "Base training script not found: ${BASE_SCRIPT}"
  exit 1
fi
if [[ ! -f "${BUILD_BALANCE_SCRIPT}" ]]; then
  echo "Balance builder script not found: ${BUILD_BALANCE_SCRIPT}"
  exit 1
fi
if [[ ! -d "${TARGET_PERFRAME_DIR}" ]]; then
  echo "Missing single-label targets: ${TARGET_PERFRAME_DIR}"
  echo "Run notebook to generate target_perframe_singlelabel first."
  exit 1
fi

# Optional: rebuild balanced data-info before each train run.
REBUILD_BALANCED_DATA_INFO="${REBUILD_BALANCED_DATA_INFO:-1}"
if [[ "${REBUILD_BALANCED_DATA_INFO}" == "1" ]]; then
  python3 "${BUILD_BALANCE_SCRIPT}" \
    --repo-root "${REPO_ROOT}" \
    --dataset-name "BloodDraw" \
    --target-perframe-dir "${TARGET_PERFRAME_DIR}" \
    --output-data-info "${BALANCED_DATA_INFO}"
fi
if [[ ! -f "${BALANCED_DATA_INFO}" ]]; then
  echo "Balanced data-info not found: ${BALANCED_DATA_INFO}"
  exit 1
fi

# Feature preset:
# - rvm: single-stream RGB RVM features
# - dinov3_videomaev2: two-stream DINOv3 + VideoMAEv2
FEATURE_PRESET="${FEATURE_PRESET:-dinov3_videomaev2}"
case "${FEATURE_PRESET}" in
  rvm)
    DEFAULT_CONFIG_FILE_REL="configs/BloodDraw/cmert_rvm_blooddraw_singlelabel_balanced_1x.yaml"
    ;;
  dinov3_videomaev2|dinov3+videomaev2|twostream_dinov3_videomaev2)
    DEFAULT_CONFIG_FILE_REL="configs/BloodDraw/cmert_dinov3_videomaev2_blooddraw_singlelabel_balanced_1x.yaml"
    ;;
  *)
    echo "Unsupported FEATURE_PRESET=${FEATURE_PRESET}. Use rvm | dinov3_videomaev2."
    exit 1
    ;;
esac

export FEATURE_PRESET
export CONFIG_FILE_REL="${CONFIG_FILE_REL:-${DEFAULT_CONFIG_FILE_REL}}"
export RUN_BEST_METRIC="${RUN_BEST_METRIC:-det_map}"
export RUN_BEST_MODE="${RUN_BEST_MODE:-max}"
export RUN_SESSION_SUFFIX="${RUN_SESSION_SUFFIX:-_lbl-single_bal-rc}"

echo "Launching BloodDraw single-label balanced training"
echo "FEATURE_PRESET=${FEATURE_PRESET}"
echo "Config: ${CONFIG_FILE_REL}"
echo "Balanced data-info: ${BALANCED_DATA_INFO}"
echo "Best metric: ${RUN_BEST_METRIC} (${RUN_BEST_MODE})"
echo "Session suffix: ${RUN_SESSION_SUFFIX}"

bash "${BASE_SCRIPT}"
